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

"""Native TileLang SSM-2 (Mamba-2 SSD) forward and backward kernels.

Implements three execution regimes over the exact Mamba-2 recurrence (with
optional native packed ``segment_ids`` isolation across all three regimes):

    dA_t        = exp(dt_t * A_h)
    h_t[p, n]   = dA_t * h_{t-1}[p, n] + dt_t * x_t[p] * B_t[n]
    y_t[p]      = sum_n h_t[p, n] * C_t[n] + D_h * x_t[p]

1. **Specialized Single-Step Decode (``S == 1``):**
   :func:`make_decode_fwd_prim_func` tiles ``head_dim`` across CTAs for high
   SM occupancy even at ``batch=1``, keeps register pressure low, and supports
   zero-copy in-place ``H0 -> Hf`` buffer aliasing.
2. **SOTA Tensor-Core Chunked Mamba-2 SSD (``S > 16, P >= 16, N >= 16``):**
   Decomposes sequences into ``NC = ceil(S / L)`` chunks of length ``L``
   (``32``, ``64``, or ``128`` for fp16/bf16 with swizzled SMEM layouts and
   spill-free register staging) and executes both forward and reverse-mode
   backward via ``T.gemm`` Tensor Core contractions plus ``O(NC)`` inter-chunk
   state passing. On datacenter Blackwell GPUs (``100 <= cc < 120``,
   ``bf16``/``fp16``, ``L == 128``, ``P % 64 == 0``, ``N % 64 == 0``), all
   five Tensor-Core GEMM stages dispatch to dedicated Blackwell TMEM +
   ``tcgen05.mma`` factories (``T.alloc_tmem`` accumulators with dedicated
   per-GEMM ``T.alloc_barrier(1)`` mbarriers and 1024-byte-aligned SMEM):

   * Forward:
     - :func:`make_chunk_cumsum_and_states_prim_func` /
       :func:`make_chunk_cumsum_and_states_sm100_tmem_prim_func` (chunk cumsum
       + ``State_c = X_scaled^T @ B`` via ``T.gemm``)
     - :func:`make_state_passing_prim_func` (``NC``-step inter-chunk scan)
     - :func:`make_chunk_output_prim_func` /
       :func:`make_chunk_output_sm100_tmem_prim_func` (fused intra-chunk
       ``CB @ X`` + inter-chunk ``C_scaled @ H_prev^T`` + skip via ``T.gemm``)
   * Backward (exact chunked adjoint, saving only ``PrevStates`` &
     ``dA_cumsum`` instead of ``(B, S, H, P, N)``):
     - :func:`make_chunk_bwd_dh_out_prim_func` /
       :func:`make_chunk_bwd_dh_out_sm100_tmem_prim_func`
       (``dH_out = dY_scaled^T @ C``)
     - :func:`make_bwd_state_passing_prim_func` (reverse ``NC``-step scan)
     - :func:`make_chunk_bwd_db_dc_prim_func` /
       :func:`make_chunk_bwd_db_dc_sm100_tmem_prim_func`
       (``dB``, ``dC``, ``ds1``, ``dS_inter`` via ``T.gemm``)
     - :func:`make_chunk_bwd_dx_ddt_prim_func` /
       :func:`make_chunk_bwd_dx_ddt_sm100_tmem_prim_func`
       (``dX``, ``dDt``, ``dA_bhc``, ``dD_bhc`` via ``T.gemm`` + reverse cumsum)
     - :func:`make_reduce_bhc_prim_func` &
       :func:`make_reduce_bhc_pair_prim_func` &
       :func:`make_reduce_bshn_to_bsgn_prim_func` (native reductions)
3. **Short-Sequence / Small-Dim Serial Fallback:**
   :func:`make_fwd_prim_func`, :func:`make_fwd_states_prim_func`, and
   :func:`make_bwd_prim_func` handle ``S <= 16`` or ``P < 16`` / ``N < 16``
   in a single fused kernel launch with zero chunking overhead.
"""

import math

import jax.numpy as jnp
import tilelang.language as T

_LOG2E: float = 1.4426950408889634
_EXP_CLAMP_MAX: float = 80.0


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
        raise TypeError(f"Unsupported dtype for SSM2: {dtype}")
    return mapping[canonical]


def _chunk_tile_dims(head_dim: int, ssm_state_size: int, ts: str) -> tuple[int, int]:
    """Select Tensor-Core-safe ``(BP, BN)`` SMEM tile sizes for chunked SSD.

    Keeps all ``T.gemm`` tile extents in ``{32, 64}`` so warp partitioning and
    WGMMA/MMA lowering succeed for any ``P >= 16, N >= 16`` while staying well
    inside shared-memory budgets across SM80-SM100 GPUs.

    Args:
        head_dim: Per-head feature dimension ``P``.
        ssm_state_size: SSM state dimension ``N``.
        ts: TileLang dtype string (``"float16"``, ``"bfloat16"``, ``"float32"``).

    Returns:
        Tuple ``(block_p, block_n)``.
    """
    if ts == "float32":
        return 32, 32
    bp = 32 if head_dim <= 32 else 64
    bn = 32 if ssm_state_size <= 32 else 64
    return bp, bn


def _can_swizzle_2d(rows: int, cols: int, ts: str) -> bool:
    """Return whether explicit row-major SMEM swizzle annotation should override LayoutInference.

    TileLang's ``LayoutInference`` automatically infers optimal swizzled SMEM
    layouts for every ``T.gemm`` operand (including ``transpose_A=True`` and
    non-transposed ``B`` operands where manual row-major ``make_swizzled_layout``
    fails with ``no available layout found`` on Blackwell SM100).
    """
    _ = rows, cols, ts
    return False


def _chunk_threads(chunk_size: int, threads: int | None = None) -> int:
    """Select CTA thread count for kernels holding ``(L, L)`` fragments."""
    if threads is not None:
        return int(threads)
    return 256 if int(chunk_size) >= 128 else 128


def make_decode_fwd_prim_func(
    *,
    batch: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    dtype,
    has_segment_ids: bool = False,
    threads: int = 128,
):
    """Build the specialized single-step (``S == 1``) SSM-2 decode kernel.

    Grid: ``(ceildiv(P, BP), H, B)`` with ``BP = min(P, 8)``. Tiling along
    ``head_dim`` exposes high SM occupancy even at ``B=1`` while keeping
    register usage low and supporting safe in-place ``H0 -> Hf`` buffer
    aliasing.

    Args:
        batch: Batch size ``B``.
        num_heads: Number of heads ``H`` (divisible by ``n_groups``).
        n_groups: Number of B/C groups ``G``.
        head_dim: Per-head feature dimension ``P``.
        ssm_state_size: SSM state size ``N``.
        dtype: Input/output activation dtype (float16 / bfloat16 / float32).
        has_segment_ids: When ``True``, accept ``SegIds (B, 1)`` int32 where
            negative ids freeze ``H0`` and emit zero output.
        threads: CUDA threads per CTA (unused; auto-sized for warp shuffle).

    Returns:
        ``@T.prim_func`` with signature ``(X, A, Bp, C, D, Dt, H0[, SegIds], Y, Hf)``.
    """
    del threads
    ts = _dtype_str(dtype)
    accum = "float32"
    B, H, G, P, N_ = batch, num_heads, n_groups, head_dim, ssm_state_size
    repeat = H // G
    N_PAD = max(32, 1 << (max(1, N_) - 1).bit_length())
    decode_threads = 128 if N_PAD >= 64 else 64
    BP = 8 if P >= 8 else (4 if P >= 4 else (2 if P >= 2 else 1))
    while (BP * N_PAD) % decode_threads != 0 and decode_threads > 32:
        decode_threads //= 2

    if has_segment_ids:

        @T.prim_func
        def ssm2_decode_fwd_seg(
            X: T.Tensor((B, 1, H, P), ts),
            A: T.Tensor((H,), accum),
            Bp: T.Tensor((B, 1, G, N_), ts),
            C: T.Tensor((B, 1, G, N_), ts),
            D: T.Tensor((H,), accum),
            Dt: T.Tensor((B, 1, H), accum),
            H0: T.Tensor((B, H, P, N_), accum),
            SegIds: T.Tensor((B, 1), "int32"),
            Y: T.Tensor((B, 1, H, P), ts),
            Hf: T.Tensor((B, H, P, N_), accum),
        ):
            with T.Kernel(T.ceildiv(P, BP), H, B, threads=decode_threads) as (px, hx, bx):
                tid = T.get_thread_binding(0)
                gx = hx // repeat
                Bp_sh = T.alloc_shared((N_PAD,), accum)
                C_sh = T.alloc_shared((N_PAD,), accum)
                X_sh = T.alloc_shared((BP,), accum)
                prod_f = T.alloc_fragment((BP, N_PAD), accum)
                y_f = T.alloc_fragment((BP,), accum)

                seg_v = T.alloc_var("int32")
                seg_v = T.Cast("int32", SegIds[bx, 0])
                valid_f = T.if_then_else(seg_v >= 0, 1.0, 0.0)
                d_val = D[hx]
                dt_val = Dt[bx, 0, hx] * valid_f
                da_val = T.if_then_else(seg_v >= 0, T.exp(dt_val * A[hx]), 1.0)
                p0 = px * BP

                for ni in T.serial(T.ceildiv(N_PAD, decode_threads)):
                    n = ni * decode_threads + tid
                    if n < N_PAD:
                        if n < N_:
                            Bp_sh[n] = dt_val * T.Cast(accum, Bp[bx, 0, gx, n])
                            C_sh[n] = T.Cast(accum, C[bx, 0, gx, n])
                        else:
                            Bp_sh[n] = 0.0
                            C_sh[n] = 0.0
                if tid < BP:
                    p_idx = p0 + tid
                    X_sh[tid] = T.if_then_else(p_idx < P, T.Cast(accum, X[bx, 0, hx, T.min(p_idx, P - 1)]), 0.0)
                T.sync_threads()

                for r, n in T.Parallel(BP, N_PAD):
                    p_idx = p0 + r
                    if (p_idx < P) & (n < N_):
                        h_new = da_val * H0[bx, hx, p_idx, n] + Bp_sh[n] * X_sh[r]
                        Hf[bx, hx, p_idx, n] = h_new
                        prod_f[r, n] = h_new * C_sh[n]
                    else:
                        prod_f[r, n] = 0.0

                T.reduce_sum(prod_f, y_f, dim=1, clear=True)
                for r in T.Parallel(BP):
                    p_idx = p0 + r
                    if p_idx < P:
                        Y[bx, 0, hx, p_idx] = T.Cast(ts, (y_f[r] + d_val * X_sh[r]) * valid_f)

        return ssm2_decode_fwd_seg

    @T.prim_func
    def ssm2_decode_fwd(
        X: T.Tensor((B, 1, H, P), ts),
        A: T.Tensor((H,), accum),
        Bp: T.Tensor((B, 1, G, N_), ts),
        C: T.Tensor((B, 1, G, N_), ts),
        D: T.Tensor((H,), accum),
        Dt: T.Tensor((B, 1, H), accum),
        H0: T.Tensor((B, H, P, N_), accum),
        Y: T.Tensor((B, 1, H, P), ts),
        Hf: T.Tensor((B, H, P, N_), accum),
    ):
        with T.Kernel(T.ceildiv(P, BP), H, B, threads=decode_threads) as (px, hx, bx):
            tid = T.get_thread_binding(0)
            gx = hx // repeat
            Bp_sh = T.alloc_shared((N_PAD,), accum)
            C_sh = T.alloc_shared((N_PAD,), accum)
            X_sh = T.alloc_shared((BP,), accum)
            prod_f = T.alloc_fragment((BP, N_PAD), accum)
            y_f = T.alloc_fragment((BP,), accum)

            d_val = D[hx]
            dt_val = Dt[bx, 0, hx]
            da_val = T.exp(dt_val * A[hx])
            p0 = px * BP

            for ni in T.serial(T.ceildiv(N_PAD, decode_threads)):
                n = ni * decode_threads + tid
                if n < N_PAD:
                    if n < N_:
                        Bp_sh[n] = dt_val * T.Cast(accum, Bp[bx, 0, gx, n])
                        C_sh[n] = T.Cast(accum, C[bx, 0, gx, n])
                    else:
                        Bp_sh[n] = 0.0
                        C_sh[n] = 0.0
            if tid < BP:
                p_idx = p0 + tid
                X_sh[tid] = T.if_then_else(p_idx < P, T.Cast(accum, X[bx, 0, hx, T.min(p_idx, P - 1)]), 0.0)
            T.sync_threads()

            for r, n in T.Parallel(BP, N_PAD):
                p_idx = p0 + r
                if (p_idx < P) & (n < N_):
                    h_new = da_val * H0[bx, hx, p_idx, n] + Bp_sh[n] * X_sh[r]
                    Hf[bx, hx, p_idx, n] = h_new
                    prod_f[r, n] = h_new * C_sh[n]
                else:
                    prod_f[r, n] = 0.0

            T.reduce_sum(prod_f, y_f, dim=1, clear=True)
            for r in T.Parallel(BP):
                p_idx = p0 + r
                if p_idx < P:
                    Y[bx, 0, hx, p_idx] = T.Cast(ts, y_f[r] + d_val * X_sh[r])

    return ssm2_decode_fwd


def make_chunk_cumsum_and_states_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    dtype,
    has_segment_ids: bool = False,
    threads: int = 128,
):
    """Build Chunked SSD Stage 1: per-chunk cumsum + Tensor-Core local state.

    Grid: ``(NC, H // HR, B)`` where ``NC = ceil(S / L)`` and ``HR`` divides
    ``repeat = H // G`` so all ``HR`` heads in a group share L1/L2-hot ``B``
    tiles and packed segment metadata. All 2D SMEM tiles are allocated before
    1D buffers for strict 1024-byte SM100 TMA alignment, ``x_scale_sh[l]``
    hoists ``T.exp2`` out of the ``(L, BP)`` loop (64x fewer exponentials),
    and aligned shapes use 128-bit ``T.copy`` / vectorized ``T.Parallel`` I/O.

    Args:
        batch: Batch size ``B``.
        seq_len: Sequence length ``S``.
        num_heads: Number of heads ``H``.
        n_groups: Number of B/C groups ``G``.
        head_dim: Per-head feature dimension ``P`` (``>= 16``).
        ssm_state_size: SSM state size ``N`` (``>= 16``).
        chunk_size: Chunk length ``L`` (``32``, ``64``, or ``128``).
        dtype: Input activation dtype (float16 / bfloat16 / float32).
        has_segment_ids: When ``True``, accept ``SegIds (B, S)`` int32 and emit
            ``ChunkFlags (B, NC)`` int32 encoding per-chunk segment metadata.
        threads: CUDA threads per CTA (default 128; kept at 128 so ``(32, 32)``
            output GEMM tiles always partition across 4 warps cleanly).

    Returns:
        ``@T.prim_func`` with signature
        ``(X, A, Bp, Dt, dA_cumsum, States)`` when ``has_segment_ids=False``, or
        ``(X, A, Bp, Dt, SegIds, dA_cumsum, States, ChunkFlags)`` otherwise.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, H, G, P, N_ = batch, seq_len, num_heads, n_groups, head_dim, ssm_state_size
    L = int(chunk_size)
    NC = math.ceil(S / L)
    repeat = H // G
    hr = repeat
    while hr > 1 and (hr % 2 == 0) and (NC * (H // hr) * B < 512):
        hr //= 2
    num_hg = H // hr
    sub_per_group = repeat // hr
    BP, BN = _chunk_tile_dims(P, N_, ts)
    num_pt = math.ceil(P / BP)
    num_nt = math.ceil(N_ / BN)
    elem_bytes = 4 if ts == "float32" else 2
    s_aligned = (S % L) == 0
    p_aligned = (P % BP) == 0
    n_aligned = (N_ % BN) == 0
    pn_aligned = p_aligned and n_aligned
    can_tcopy_x = ((P == BP) or (s_aligned and p_aligned)) and ((BP * elem_bytes) % 16 == 0)
    can_tcopy_b = ((N_ == BN) or (s_aligned and n_aligned)) and ((BN * elem_bytes) % 16 == 0)
    preload_b = (hr > 1) and (num_nt == 2) and (L * BN * 2 * elem_bytes <= 32 * 1024)
    preload_b1 = (hr > 1) and (num_nt == 1) and (L * BN * elem_bytes <= 32 * 1024)
    log2e = _LOG2E
    exp_cap = _EXP_CLAMP_MAX
    swz_x = _can_swizzle_2d(L, BP, ts)
    swz_b = _can_swizzle_2d(L, BN, ts)
    if swz_x or swz_b:
        from tilelang.layout import make_swizzled_layout

    if has_segment_ids:

        @T.prim_func
        def ssm2_chunk_cumsum_and_states_seg(
            X: T.Tensor((B, S, H, P), ts),
            A: T.Tensor((H,), accum),
            Bp: T.Tensor((B, S, G, N_), ts),
            Dt: T.Tensor((B, S, H), accum),
            SegIds: T.Tensor((B, S), "int32"),
            dA_cumsum: T.Tensor((B, H, NC, L), accum),
            States: T.Tensor((B, H, NC, P, N_), accum),
            ChunkFlags: T.Tensor((B, NC), "int32"),
        ):
            with T.Kernel(NC, num_hg, B, threads=threads) as (cx, hgx, bx):
                tid = T.get_thread_binding(0)
                gx = hgx // sub_per_group
                # Allocate all 2D tiles FIRST for 1024-byte SM100 TMA alignment
                X_sc_sh = T.alloc_shared((L, BP), ts)
                B_sh = T.alloc_shared((L, BN), ts)
                if preload_b:
                    B1_sh = T.alloc_shared((L, BN), ts)
                if swz_x:
                    T.annotate_layout({X_sc_sh: make_swizzled_layout(X_sc_sh)})
                if swz_b:
                    T.annotate_layout({B_sh: make_swizzled_layout(B_sh)})
                    if preload_b:
                        T.annotate_layout({B1_sh: make_swizzled_layout(B1_sh)})

                dt_sh = T.alloc_shared((L,), accum)
                dA_cs_sh = T.alloc_shared((L,), accum)
                x_scale_sh = T.alloc_shared((L,), accum)
                seg_sh = T.alloc_shared((L,), "int32")
                run_id_sh = T.alloc_shared((L,), "int32")
                valid_f_sh = T.alloc_shared((L,), accum)
                last_run_f_sh = T.alloc_shared((L,), accum)
                last_run_sh = T.alloc_shared((1,), "int32")

                state_acc = T.alloc_fragment((BP, BN), accum)
                _head_ref = T.alloc_fragment((1,), accum)
                _group_ref = T.alloc_fragment((1,), accum)
                _head_ref[0] = H
                _group_ref[0] = G

                a_val = T.alloc_var("float32")
                run_v = T.alloc_var("float32")
                dA_end = T.alloc_var("float32")
                cur_seg = T.alloc_var("int32")
                prev_seg = T.alloc_var("int32")
                cur_run = T.alloc_var("int32")
                chunk_seen = T.alloc_var("int32")
                first_seg = T.alloc_var("int32")
                first_t = T.alloc_var("int32")
                prev_tok_seg = T.alloc_var("int32")
                diff_prev = T.alloc_var("int32")
                has_break = T.alloc_var("int32")
                last_run_v = T.alloc_var("int32")
                prev_rid = T.alloc_var("int32")
                cur_rid = T.alloc_var("int32")

                for l in T.Parallel(L):
                    t = cx * L + l
                    seg_sh[l] = T.if_then_else(t < S, T.Cast("int32", SegIds[bx, T.min(t, S - 1)]), -1)
                T.sync_threads()

                if tid == 0:
                    cur_run = 0
                    chunk_seen = 0
                    prev_seg = -1
                    first_seg = -1
                    first_t = -1
                    for l in T.serial(L):
                        cur_seg = seg_sh[l]
                        if cur_seg >= 0:
                            if (chunk_seen != 0) & (cur_seg != prev_seg):
                                cur_run = cur_run + 1
                            if chunk_seen == 0:
                                first_seg = cur_seg
                                first_t = cx * L + l
                            chunk_seen = 1
                            prev_seg = cur_seg
                            valid_f_sh[l] = 1.0
                        else:
                            prev_seg = -1
                            valid_f_sh[l] = 0.0
                        run_id_sh[l] = cur_run
                    last_run_sh[0] = cur_run
                    if hgx == 0:
                        has_break = T.if_then_else(cur_run > 0, 1, 0)
                        diff_prev = 0
                        if (chunk_seen != 0) & (first_t > 0):
                            prev_tok_seg = T.Cast("int32", SegIds[bx, T.max(first_t - 1, 0)])
                            if first_seg != prev_tok_seg:
                                diff_prev = 1
                        ChunkFlags[bx, cx] = chunk_seen | (has_break << 1) | (diff_prev << 2)
                T.sync_threads()

                last_run_v = last_run_sh[0]
                for l in T.Parallel(L):
                    last_run_f_sh[l] = T.if_then_else(run_id_sh[l] == last_run_v, valid_f_sh[l], 0.0)
                if preload_b1 or preload_b:
                    if can_tcopy_b:
                        T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, 0:BN], B_sh)
                        if preload_b:
                            T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, BN : 2 * BN], B1_sh)
                    elif s_aligned and n_aligned:
                        for l, n in T.Parallel(L, BN):
                            B_sh[l, n] = Bp[bx, cx * L + l, gx, n]
                            if preload_b:
                                B1_sh[l, n] = Bp[bx, cx * L + l, gx, BN + n]
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            if (t < S) & (n < N_):
                                B_sh[l, n] = Bp[bx, t, gx, n]
                            else:
                                B_sh[l, n] = T.Cast(ts, 0.0)
                            if preload_b:
                                n1 = BN + n
                                if (t < S) & (n1 < N_):
                                    B1_sh[l, n] = Bp[bx, t, gx, n1]
                                else:
                                    B1_sh[l, n] = T.Cast(ts, 0.0)
                T.sync_threads()

                for r in T.serial(hr):
                    hx = hgx * hr + r
                    a_val = A[hx]
                    for l in T.Parallel(L):
                        t = cx * L + l
                        dt_sh[l] = T.if_then_else((t < S) & (seg_sh[l] >= 0), Dt[bx, T.min(t, S - 1), hx], 0.0)
                    T.sync_threads()

                    if tid == 0:
                        run_v = 0.0
                        prev_rid = 0
                        for l in T.serial(L):
                            cur_rid = run_id_sh[l]
                            if cur_rid != prev_rid:
                                run_v = 0.0
                                prev_rid = cur_rid
                            run_v = run_v + dt_sh[l] * a_val
                            dA_cs_sh[l] = run_v
                    T.sync_threads()

                    dA_end = dA_cs_sh[L - 1]
                    for l in T.Parallel(L):
                        dA_cumsum[bx, hx, cx, l] = dA_cs_sh[l]
                        decay = T.exp2(T.min(dA_end - dA_cs_sh[l], exp_cap) * log2e)
                        x_scale_sh[l] = dt_sh[l] * decay * last_run_f_sh[l]
                    T.sync_threads()

                    for pt in T.serial(num_pt):
                        if can_tcopy_x:
                            T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_sc_sh)
                            T.sync_threads()
                            for l, p in T.Parallel(L, BP):
                                X_sc_sh[l, p] = T.Cast(ts, T.Cast(accum, X_sc_sh[l, p]) * x_scale_sh[l])
                        elif s_aligned and p_aligned:
                            for l, p in T.Parallel(L, BP):
                                X_sc_sh[l, p] = T.Cast(
                                    ts,
                                    T.Cast(accum, X[bx, cx * L + l, hx, pt * BP + p]) * x_scale_sh[l],
                                )
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                p_idx = pt * BP + p
                                if (t < S) & (p_idx < P):
                                    X_sc_sh[l, p] = T.Cast(
                                        ts,
                                        T.Cast(accum, X[bx, t, hx, p_idx]) * x_scale_sh[l],
                                    )
                                else:
                                    X_sc_sh[l, p] = T.Cast(ts, 0.0)
                        T.sync_threads()

                        if preload_b1:
                            T.clear(state_acc)
                            T.gemm(X_sc_sh, B_sh, state_acc, transpose_A=True)
                            if pn_aligned:
                                for p, n in T.Parallel(BP, BN):
                                    States[bx, hx, cx, pt * BP + p, n] = state_acc[p, n]
                            else:
                                for p, n in T.Parallel(BP, BN):
                                    p_idx = pt * BP + p
                                    if (p_idx < P) & (n < N_):
                                        States[bx, hx, cx, p_idx, n] = state_acc[p, n]
                            T.sync_threads()
                        elif preload_b:
                            T.clear(state_acc)
                            T.gemm(X_sc_sh, B_sh, state_acc, transpose_A=True)
                            if pn_aligned:
                                for p, n in T.Parallel(BP, BN):
                                    States[bx, hx, cx, pt * BP + p, n] = state_acc[p, n]
                            else:
                                for p, n in T.Parallel(BP, BN):
                                    p_idx = pt * BP + p
                                    if (p_idx < P) & (n < N_):
                                        States[bx, hx, cx, p_idx, n] = state_acc[p, n]
                            T.clear(state_acc)
                            T.gemm(X_sc_sh, B1_sh, state_acc, transpose_A=True)
                            if pn_aligned:
                                for p, n in T.Parallel(BP, BN):
                                    States[bx, hx, cx, pt * BP + p, BN + n] = state_acc[p, n]
                            else:
                                for p, n in T.Parallel(BP, BN):
                                    p_idx = pt * BP + p
                                    n1 = BN + n
                                    if (p_idx < P) & (n1 < N_):
                                        States[bx, hx, cx, p_idx, n1] = state_acc[p, n]
                            T.sync_threads()
                        else:
                            for nt in T.serial(num_nt):
                                if can_tcopy_b:
                                    T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], B_sh)
                                elif s_aligned and n_aligned:
                                    for l, n in T.Parallel(L, BN):
                                        B_sh[l, n] = Bp[bx, cx * L + l, gx, nt * BN + n]
                                else:
                                    for l, n in T.Parallel(L, BN):
                                        t = cx * L + l
                                        n_idx = nt * BN + n
                                        if (t < S) & (n_idx < N_):
                                            B_sh[l, n] = Bp[bx, t, gx, n_idx]
                                        else:
                                            B_sh[l, n] = T.Cast(ts, 0.0)
                                T.sync_threads()

                                T.clear(state_acc)
                                T.gemm(X_sc_sh, B_sh, state_acc, transpose_A=True)

                                if pn_aligned:
                                    for p, n in T.Parallel(BP, BN):
                                        States[bx, hx, cx, pt * BP + p, nt * BN + n] = state_acc[p, n]
                                else:
                                    for p, n in T.Parallel(BP, BN):
                                        p_idx = pt * BP + p
                                        n_idx = nt * BN + n
                                        if (p_idx < P) & (n_idx < N_):
                                            States[bx, hx, cx, p_idx, n_idx] = state_acc[p, n]
                                T.sync_threads()

        return ssm2_chunk_cumsum_and_states_seg

    @T.prim_func
    def ssm2_chunk_cumsum_and_states(
        X: T.Tensor((B, S, H, P), ts),
        A: T.Tensor((H,), accum),
        Bp: T.Tensor((B, S, G, N_), ts),
        Dt: T.Tensor((B, S, H), accum),
        dA_cumsum: T.Tensor((B, H, NC, L), accum),
        States: T.Tensor((B, H, NC, P, N_), accum),
    ):
        with T.Kernel(NC, num_hg, B, threads=threads) as (cx, hgx, bx):
            tid = T.get_thread_binding(0)
            gx = hgx // sub_per_group
            # Allocate all 2D tiles FIRST for 1024-byte SM100 TMA alignment
            X_sc_sh = T.alloc_shared((L, BP), ts)
            B_sh = T.alloc_shared((L, BN), ts)
            if preload_b:
                B1_sh = T.alloc_shared((L, BN), ts)
            if swz_x:
                T.annotate_layout({X_sc_sh: make_swizzled_layout(X_sc_sh)})
            if swz_b:
                T.annotate_layout({B_sh: make_swizzled_layout(B_sh)})
                if preload_b:
                    T.annotate_layout({B1_sh: make_swizzled_layout(B1_sh)})

            dt_sh = T.alloc_shared((L,), accum)
            dA_cs_sh = T.alloc_shared((L,), accum)
            x_scale_sh = T.alloc_shared((L,), accum)
            state_acc = T.alloc_fragment((BP, BN), accum)
            _head_ref = T.alloc_fragment((1,), accum)
            _group_ref = T.alloc_fragment((1,), accum)
            _head_ref[0] = H
            _group_ref[0] = G

            a_val = T.alloc_var("float32")
            run_v = T.alloc_var("float32")
            dA_end = T.alloc_var("float32")

            if preload_b1 or preload_b:
                if can_tcopy_b:
                    T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, 0:BN], B_sh)
                    if preload_b:
                        T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, BN : 2 * BN], B1_sh)
                elif s_aligned and n_aligned:
                    for l, n in T.Parallel(L, BN):
                        B_sh[l, n] = Bp[bx, cx * L + l, gx, n]
                        if preload_b:
                            B1_sh[l, n] = Bp[bx, cx * L + l, gx, BN + n]
                else:
                    for l, n in T.Parallel(L, BN):
                        t = cx * L + l
                        if (t < S) & (n < N_):
                            B_sh[l, n] = Bp[bx, t, gx, n]
                        else:
                            B_sh[l, n] = T.Cast(ts, 0.0)
                        if preload_b:
                            n1 = BN + n
                            if (t < S) & (n1 < N_):
                                B1_sh[l, n] = Bp[bx, t, gx, n1]
                            else:
                                B1_sh[l, n] = T.Cast(ts, 0.0)
                T.sync_threads()

            for r in T.serial(hr):
                hx = hgx * hr + r
                a_val = A[hx]
                for l in T.Parallel(L):
                    t = cx * L + l
                    dt_sh[l] = T.if_then_else(t < S, Dt[bx, T.min(t, S - 1), hx], 0.0)
                T.sync_threads()

                if tid == 0:
                    run_v = 0.0
                    for l in T.serial(L):
                        run_v = run_v + dt_sh[l] * a_val
                        dA_cs_sh[l] = run_v
                T.sync_threads()

                dA_end = dA_cs_sh[L - 1]
                for l in T.Parallel(L):
                    dA_cumsum[bx, hx, cx, l] = dA_cs_sh[l]
                    decay = T.exp2(T.min(dA_end - dA_cs_sh[l], exp_cap) * log2e)
                    x_scale_sh[l] = dt_sh[l] * decay
                T.sync_threads()

                for pt in T.serial(num_pt):
                    if can_tcopy_x:
                        T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_sc_sh)
                        T.sync_threads()
                        for l, p in T.Parallel(L, BP):
                            X_sc_sh[l, p] = T.Cast(ts, T.Cast(accum, X_sc_sh[l, p]) * x_scale_sh[l])
                    elif s_aligned and p_aligned:
                        for l, p in T.Parallel(L, BP):
                            X_sc_sh[l, p] = T.Cast(
                                ts,
                                T.Cast(accum, X[bx, cx * L + l, hx, pt * BP + p]) * x_scale_sh[l],
                            )
                    else:
                        for l, p in T.Parallel(L, BP):
                            t = cx * L + l
                            p_idx = pt * BP + p
                            if (t < S) & (p_idx < P):
                                X_sc_sh[l, p] = T.Cast(ts, T.Cast(accum, X[bx, t, hx, p_idx]) * x_scale_sh[l])
                            else:
                                X_sc_sh[l, p] = T.Cast(ts, 0.0)
                    T.sync_threads()

                    if preload_b1:
                        T.clear(state_acc)
                        T.gemm(X_sc_sh, B_sh, state_acc, transpose_A=True)
                        if pn_aligned:
                            for p, n in T.Parallel(BP, BN):
                                States[bx, hx, cx, pt * BP + p, n] = state_acc[p, n]
                        else:
                            for p, n in T.Parallel(BP, BN):
                                p_idx = pt * BP + p
                                if (p_idx < P) & (n < N_):
                                    States[bx, hx, cx, p_idx, n] = state_acc[p, n]
                        T.sync_threads()
                    elif preload_b:
                        T.clear(state_acc)
                        T.gemm(X_sc_sh, B_sh, state_acc, transpose_A=True)
                        if pn_aligned:
                            for p, n in T.Parallel(BP, BN):
                                States[bx, hx, cx, pt * BP + p, n] = state_acc[p, n]
                        else:
                            for p, n in T.Parallel(BP, BN):
                                p_idx = pt * BP + p
                                if (p_idx < P) & (n < N_):
                                    States[bx, hx, cx, p_idx, n] = state_acc[p, n]
                        T.clear(state_acc)
                        T.gemm(X_sc_sh, B1_sh, state_acc, transpose_A=True)
                        if pn_aligned:
                            for p, n in T.Parallel(BP, BN):
                                States[bx, hx, cx, pt * BP + p, BN + n] = state_acc[p, n]
                        else:
                            for p, n in T.Parallel(BP, BN):
                                p_idx = pt * BP + p
                                n1 = BN + n
                                if (p_idx < P) & (n1 < N_):
                                    States[bx, hx, cx, p_idx, n1] = state_acc[p, n]
                        T.sync_threads()
                    else:
                        for nt in T.serial(num_nt):
                            if can_tcopy_b:
                                T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], B_sh)
                            elif s_aligned and n_aligned:
                                for l, n in T.Parallel(L, BN):
                                    B_sh[l, n] = Bp[bx, cx * L + l, gx, nt * BN + n]
                            else:
                                for l, n in T.Parallel(L, BN):
                                    t = cx * L + l
                                    n_idx = nt * BN + n
                                    if (t < S) & (n_idx < N_):
                                        B_sh[l, n] = Bp[bx, t, gx, n_idx]
                                    else:
                                        B_sh[l, n] = T.Cast(ts, 0.0)
                            T.sync_threads()

                            T.clear(state_acc)
                            T.gemm(X_sc_sh, B_sh, state_acc, transpose_A=True)

                            if pn_aligned:
                                for p, n in T.Parallel(BP, BN):
                                    States[bx, hx, cx, pt * BP + p, nt * BN + n] = state_acc[p, n]
                            else:
                                for p, n in T.Parallel(BP, BN):
                                    p_idx = pt * BP + p
                                    n_idx = nt * BN + n
                                    if (p_idx < P) & (n_idx < N_):
                                        States[bx, hx, cx, p_idx, n_idx] = state_acc[p, n]
                            T.sync_threads()

    return ssm2_chunk_cumsum_and_states


def make_state_passing_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    state_dtype=None,
    has_segment_ids: bool = False,
    threads: int = 128,
):
    """Build Chunked SSD Stage 2: ``O(NC)`` inter-chunk state passing.

    Grid: ``(ceildiv(P, BP_sp) * ceildiv(N, BN_sp), H, B)`` with
    ``BP_sp = min(P, 16)`` and ``BN_sp = min(N, 32)`` (1024 CTAs at
    ``H=64, P=64, N=128`` for single-wave SM occupancy and 128-byte coalesced
    rows). Unrolls chunk pairs 2x (``s_buf0`` + ``s_buf1``) to keep 2x
    ``LDG.E.128`` in flight (``28.7 KB/SM`` > B300 Little's Law floor), halve
    ``__syncthreads()`` barriers, and preserve safe in-place ``States ->
    PrevStates`` aliasing (``input_output_aliases={0: 0}``).

    Args:
        batch: Batch size ``B``.
        seq_len: Sequence length ``S``.
        num_heads: Number of heads ``H``.
        head_dim: Per-head feature dimension ``P``.
        ssm_state_size: SSM state size ``N``.
        chunk_size: Chunk length ``L``.
        has_segment_ids: When ``True``, consume ``ChunkFlags (B, NC)`` int32,
            zero incoming/pass-through states at segment boundaries, and emit
            ``ChunkGates (B, NC)`` int32 for the backward state-passing scan.
        threads: CUDA threads per CTA (default 128).

    Returns:
        ``@T.prim_func`` with signature
        ``(States, dA_cumsum, H0, PrevStates, Hf)`` when
        ``has_segment_ids=False``, or
        ``(States, dA_cumsum, H0, ChunkFlags, PrevStates, Hf, ChunkGates)``
        otherwise.
    """
    accum = "float32"
    st_ts = accum if state_dtype is None else _dtype_str(state_dtype)
    is_aliased = st_ts == accum
    B, S, H, P, N_ = batch, seq_len, num_heads, head_dim, ssm_state_size
    L = int(chunk_size)
    NC = math.ceil(S / L)
    BP_sp = min(P, 16)
    BN_sp = min(N_, 32)
    num_p = math.ceil(P / BP_sp)
    num_n = math.ceil(N_ / BN_sp)
    pn_sp_aligned = (P % BP_sp == 0) and (N_ % BN_sp == 0)
    NC_PAIRS = NC // 2
    NC_ODD = NC % 2
    log2e = _LOG2E
    exp_cap = _EXP_CLAMP_MAX

    if has_segment_ids:

        @T.prim_func
        def ssm2_state_passing_seg(
            States: T.Tensor((B, H, NC, P, N_), accum),
            dA_cumsum: T.Tensor((B, H, NC, L), accum),
            H0: T.Tensor((B, H, P, N_), accum),
            ChunkFlags: T.Tensor((B, NC), "int32"),
            PrevStates: T.Tensor((B, H, NC, P, N_), st_ts),
            Hf: T.Tensor((B, H, P, N_), accum),
            ChunkGates: T.Tensor((B, NC), "int32"),
        ):
            with T.Kernel(num_p * num_n, H, B, threads=threads) as (tile_idx, hx, bx):
                tid = T.get_thread_binding(0)
                pt = tile_idx // num_n
                nt = tile_idx % num_n
                h_run = T.alloc_fragment((BP_sp, BN_sp), accum)
                s_buf0 = T.alloc_fragment((BP_sp, BN_sp), accum)
                if NC_PAIRS > 0:
                    s_buf1 = T.alloc_fragment((BP_sp, BN_sp), accum)
                decay0 = T.alloc_var("float32")
                keep_in0 = T.alloc_var("float32")
                decay1 = T.alloc_var("float32")
                keep_in1 = T.alloc_var("float32")

                seen = T.alloc_var("int32")
                flags0 = T.alloc_var("int32")
                has_valid0 = T.alloc_var("int32")
                has_break0 = T.alloc_var("int32")
                diff_prev0 = T.alloc_var("int32")
                reset_in0 = T.alloc_var("int32")
                flags1 = T.alloc_var("int32")
                has_valid1 = T.alloc_var("int32")
                has_break1 = T.alloc_var("int32")
                diff_prev1 = T.alloc_var("int32")
                reset_in1 = T.alloc_var("int32")

                if pn_sp_aligned:
                    for i, j in T.Parallel(BP_sp, BN_sp):
                        h_run[i, j] = H0[bx, hx, pt * BP_sp + i, nt * BN_sp + j]
                else:
                    for i, j in T.Parallel(BP_sp, BN_sp):
                        p_idx = pt * BP_sp + i
                        n_idx = nt * BN_sp + j
                        if (p_idx < P) & (n_idx < N_):
                            h_run[i, j] = H0[bx, hx, p_idx, n_idx]
                        else:
                            h_run[i, j] = 0.0

                seen = 0
                if NC_PAIRS > 0:
                    for c_pair in T.serial(NC_PAIRS):
                        c0 = c_pair * 2
                        c1 = c0 + 1
                        flags0 = T.Cast("int32", ChunkFlags[bx, c0])
                        has_valid0 = flags0 & 1
                        has_break0 = (flags0 >> 1) & 1
                        diff_prev0 = (flags0 >> 2) & 1
                        reset_in0 = seen & diff_prev0
                        keep_in0 = T.if_then_else(reset_in0 != 0, 0.0, 1.0)
                        decay0 = T.if_then_else(
                            has_break0 != 0,
                            0.0,
                            T.exp2(T.min(dA_cumsum[bx, hx, c0, L - 1], exp_cap) * log2e),
                        )
                        seen = seen | has_valid0

                        flags1 = T.Cast("int32", ChunkFlags[bx, c1])
                        has_valid1 = flags1 & 1
                        has_break1 = (flags1 >> 1) & 1
                        diff_prev1 = (flags1 >> 2) & 1
                        reset_in1 = seen & diff_prev1
                        keep_in1 = T.if_then_else(reset_in1 != 0, 0.0, 1.0)
                        decay1 = T.if_then_else(
                            has_break1 != 0,
                            0.0,
                            T.exp2(T.min(dA_cumsum[bx, hx, c1, L - 1], exp_cap) * log2e),
                        )
                        seen = seen | has_valid1

                        if pn_sp_aligned:
                            for i, j in T.Parallel(BP_sp, BN_sp):
                                p_idx = pt * BP_sp + i
                                n_idx = nt * BN_sp + j
                                s_buf0[i, j] = States[bx, hx, c0, p_idx, n_idx]
                                s_buf1[i, j] = States[bx, hx, c1, p_idx, n_idx]
                        else:
                            for i, j in T.Parallel(BP_sp, BN_sp):
                                p_idx = pt * BP_sp + i
                                n_idx = nt * BN_sp + j
                                if (p_idx < P) & (n_idx < N_):
                                    s_buf0[i, j] = States[bx, hx, c0, p_idx, n_idx]
                                    s_buf1[i, j] = States[bx, hx, c1, p_idx, n_idx]
                                else:
                                    s_buf0[i, j] = 0.0
                                    s_buf1[i, j] = 0.0
                        if is_aliased:
                            T.sync_threads()
                        if pn_sp_aligned:
                            for i, j in T.Parallel(BP_sp, BN_sp):
                                p_idx = pt * BP_sp + i
                                n_idx = nt * BN_sp + j
                                h_in0 = keep_in0 * h_run[i, j]
                                PrevStates[bx, hx, c0, p_idx, n_idx] = T.Cast(st_ts, h_in0)
                                h_mid = decay0 * h_in0 + s_buf0[i, j]
                                h_in1 = keep_in1 * h_mid
                                PrevStates[bx, hx, c1, p_idx, n_idx] = T.Cast(st_ts, h_in1)
                                h_run[i, j] = decay1 * h_in1 + s_buf1[i, j]
                        else:
                            for i, j in T.Parallel(BP_sp, BN_sp):
                                p_idx = pt * BP_sp + i
                                n_idx = nt * BN_sp + j
                                if (p_idx < P) & (n_idx < N_):
                                    h_in0 = keep_in0 * h_run[i, j]
                                    PrevStates[bx, hx, c0, p_idx, n_idx] = T.Cast(st_ts, h_in0)
                                    h_mid = decay0 * h_in0 + s_buf0[i, j]
                                    h_in1 = keep_in1 * h_mid
                                    PrevStates[bx, hx, c1, p_idx, n_idx] = T.Cast(st_ts, h_in1)
                                    h_run[i, j] = decay1 * h_in1 + s_buf1[i, j]
                        if (tile_idx == 0) & (hx == 0) & (tid == 0):
                            ChunkGates[bx, c0] = (reset_in0 << 1) | has_break0
                            ChunkGates[bx, c1] = (reset_in1 << 1) | has_break1

                if NC_ODD == 1:
                    c_last = NC - 1
                    flags0 = T.Cast("int32", ChunkFlags[bx, c_last])
                    has_valid0 = flags0 & 1
                    has_break0 = (flags0 >> 1) & 1
                    diff_prev0 = (flags0 >> 2) & 1
                    reset_in0 = seen & diff_prev0
                    keep_in0 = T.if_then_else(reset_in0 != 0, 0.0, 1.0)
                    decay0 = T.if_then_else(
                        has_break0 != 0,
                        0.0,
                        T.exp2(T.min(dA_cumsum[bx, hx, c_last, L - 1], exp_cap) * log2e),
                    )
                    if pn_sp_aligned:
                        for i, j in T.Parallel(BP_sp, BN_sp):
                            s_buf0[i, j] = States[bx, hx, c_last, pt * BP_sp + i, nt * BN_sp + j]
                    else:
                        for i, j in T.Parallel(BP_sp, BN_sp):
                            p_idx = pt * BP_sp + i
                            n_idx = nt * BN_sp + j
                            if (p_idx < P) & (n_idx < N_):
                                s_buf0[i, j] = States[bx, hx, c_last, p_idx, n_idx]
                            else:
                                s_buf0[i, j] = 0.0
                    if is_aliased:
                        T.sync_threads()
                    if pn_sp_aligned:
                        for i, j in T.Parallel(BP_sp, BN_sp):
                            h_in0 = keep_in0 * h_run[i, j]
                            PrevStates[bx, hx, c_last, pt * BP_sp + i, nt * BN_sp + j] = T.Cast(st_ts, h_in0)
                            h_run[i, j] = decay0 * h_in0 + s_buf0[i, j]
                    else:
                        for i, j in T.Parallel(BP_sp, BN_sp):
                            p_idx = pt * BP_sp + i
                            n_idx = nt * BN_sp + j
                            if (p_idx < P) & (n_idx < N_):
                                h_in0 = keep_in0 * h_run[i, j]
                                PrevStates[bx, hx, c_last, p_idx, n_idx] = T.Cast(st_ts, h_in0)
                                h_run[i, j] = decay0 * h_in0 + s_buf0[i, j]
                    if (tile_idx == 0) & (hx == 0) & (tid == 0):
                        ChunkGates[bx, c_last] = (reset_in0 << 1) | has_break0

                if pn_sp_aligned:
                    for i, j in T.Parallel(BP_sp, BN_sp):
                        Hf[bx, hx, pt * BP_sp + i, nt * BN_sp + j] = h_run[i, j]
                else:
                    for i, j in T.Parallel(BP_sp, BN_sp):
                        p_idx = pt * BP_sp + i
                        n_idx = nt * BN_sp + j
                        if (p_idx < P) & (n_idx < N_):
                            Hf[bx, hx, p_idx, n_idx] = h_run[i, j]

        return ssm2_state_passing_seg

    @T.prim_func
    def ssm2_state_passing(
        States: T.Tensor((B, H, NC, P, N_), accum),
        dA_cumsum: T.Tensor((B, H, NC, L), accum),
        H0: T.Tensor((B, H, P, N_), accum),
        PrevStates: T.Tensor((B, H, NC, P, N_), st_ts),
        Hf: T.Tensor((B, H, P, N_), accum),
    ):
        with T.Kernel(num_p * num_n, H, B, threads=threads) as (tile_idx, hx, bx):
            pt = tile_idx // num_n
            nt = tile_idx % num_n
            h_run = T.alloc_fragment((BP_sp, BN_sp), accum)
            s_buf0 = T.alloc_fragment((BP_sp, BN_sp), accum)
            if NC_PAIRS > 0:
                s_buf1 = T.alloc_fragment((BP_sp, BN_sp), accum)
            decay0 = T.alloc_var("float32")
            decay1 = T.alloc_var("float32")

            if pn_sp_aligned:
                for i, j in T.Parallel(BP_sp, BN_sp):
                    h_run[i, j] = H0[bx, hx, pt * BP_sp + i, nt * BN_sp + j]
            else:
                for i, j in T.Parallel(BP_sp, BN_sp):
                    p_idx = pt * BP_sp + i
                    n_idx = nt * BN_sp + j
                    if (p_idx < P) & (n_idx < N_):
                        h_run[i, j] = H0[bx, hx, p_idx, n_idx]
                    else:
                        h_run[i, j] = 0.0

            if NC_PAIRS > 0:
                for c_pair in T.serial(NC_PAIRS):
                    c0 = c_pair * 2
                    c1 = c0 + 1
                    decay0 = T.exp2(T.min(dA_cumsum[bx, hx, c0, L - 1], exp_cap) * log2e)
                    decay1 = T.exp2(T.min(dA_cumsum[bx, hx, c1, L - 1], exp_cap) * log2e)
                    if pn_sp_aligned:
                        for i, j in T.Parallel(BP_sp, BN_sp):
                            p_idx = pt * BP_sp + i
                            n_idx = nt * BN_sp + j
                            s_buf0[i, j] = States[bx, hx, c0, p_idx, n_idx]
                            s_buf1[i, j] = States[bx, hx, c1, p_idx, n_idx]
                    else:
                        for i, j in T.Parallel(BP_sp, BN_sp):
                            p_idx = pt * BP_sp + i
                            n_idx = nt * BN_sp + j
                            if (p_idx < P) & (n_idx < N_):
                                s_buf0[i, j] = States[bx, hx, c0, p_idx, n_idx]
                                s_buf1[i, j] = States[bx, hx, c1, p_idx, n_idx]
                            else:
                                s_buf0[i, j] = 0.0
                                s_buf1[i, j] = 0.0
                    if is_aliased:
                        T.sync_threads()
                    if pn_sp_aligned:
                        for i, j in T.Parallel(BP_sp, BN_sp):
                            p_idx = pt * BP_sp + i
                            n_idx = nt * BN_sp + j
                            h_mid = decay0 * h_run[i, j] + s_buf0[i, j]
                            PrevStates[bx, hx, c0, p_idx, n_idx] = T.Cast(st_ts, h_run[i, j])
                            PrevStates[bx, hx, c1, p_idx, n_idx] = T.Cast(st_ts, h_mid)
                            h_run[i, j] = decay1 * h_mid + s_buf1[i, j]
                    else:
                        for i, j in T.Parallel(BP_sp, BN_sp):
                            p_idx = pt * BP_sp + i
                            n_idx = nt * BN_sp + j
                            if (p_idx < P) & (n_idx < N_):
                                h_mid = decay0 * h_run[i, j] + s_buf0[i, j]
                                PrevStates[bx, hx, c0, p_idx, n_idx] = T.Cast(st_ts, h_run[i, j])
                                PrevStates[bx, hx, c1, p_idx, n_idx] = T.Cast(st_ts, h_mid)
                                h_run[i, j] = decay1 * h_mid + s_buf1[i, j]

            if NC_ODD == 1:
                c_last = NC - 1
                decay0 = T.exp2(T.min(dA_cumsum[bx, hx, c_last, L - 1], exp_cap) * log2e)
                if pn_sp_aligned:
                    for i, j in T.Parallel(BP_sp, BN_sp):
                        s_buf0[i, j] = States[bx, hx, c_last, pt * BP_sp + i, nt * BN_sp + j]
                else:
                    for i, j in T.Parallel(BP_sp, BN_sp):
                        p_idx = pt * BP_sp + i
                        n_idx = nt * BN_sp + j
                        if (p_idx < P) & (n_idx < N_):
                            s_buf0[i, j] = States[bx, hx, c_last, p_idx, n_idx]
                        else:
                            s_buf0[i, j] = 0.0
                if is_aliased:
                    T.sync_threads()
                if pn_sp_aligned:
                    for i, j in T.Parallel(BP_sp, BN_sp):
                        PrevStates[bx, hx, c_last, pt * BP_sp + i, nt * BN_sp + j] = T.Cast(st_ts, h_run[i, j])
                        h_run[i, j] = decay0 * h_run[i, j] + s_buf0[i, j]
                else:
                    for i, j in T.Parallel(BP_sp, BN_sp):
                        p_idx = pt * BP_sp + i
                        n_idx = nt * BN_sp + j
                        if (p_idx < P) & (n_idx < N_):
                            PrevStates[bx, hx, c_last, p_idx, n_idx] = T.Cast(st_ts, h_run[i, j])
                            h_run[i, j] = decay0 * h_run[i, j] + s_buf0[i, j]

            if pn_sp_aligned:
                for i, j in T.Parallel(BP_sp, BN_sp):
                    Hf[bx, hx, pt * BP_sp + i, nt * BN_sp + j] = h_run[i, j]
            else:
                for i, j in T.Parallel(BP_sp, BN_sp):
                    p_idx = pt * BP_sp + i
                    n_idx = nt * BN_sp + j
                    if (p_idx < P) & (n_idx < N_):
                        Hf[bx, hx, p_idx, n_idx] = h_run[i, j]

    return ssm2_state_passing


def make_chunk_output_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    dtype,
    state_dtype=None,
    has_segment_ids: bool = False,
    threads: int | None = None,
):
    """Build Chunked SSD Stage 3: fused intra-chunk + inter-chunk output.

    Grid: ``(NC, H // HR, B)`` where ``HR`` divides ``repeat = H // G`` so
    ``CB_raw = C @ B^T`` (and packed segment metadata) is computed ONCE per
    group tile (8x fewer ``C @ B^T`` GEMMs and ``B`` reads at ``H=64, G=8``):

    1. **Pass 0 (Shared across ``HR`` heads):** ``CB_raw = C @ B^T`` ONCE.
    2. **Pass 1 (Per head ``r``):**
       - Precomputes 1D ``decay_h_sh[l] = exp(dA_cs[l])`` ONCE per token (128x
         fewer ``T.exp2`` calls than per-``(l, n)`` scaling).
       - Factors ``decay_h[l]`` OUT of ``C @ PrevStates^T``: computes
         ``O_inter = C @ PrevStates^T`` on RAW unscaled ``C`` (zero ``C`` cast/
         scale roundtrips!), scales ``o_acc[l, p] *= decay_h_sh[l]`` in exact
         FP32 registers, then accumulates ``CB_sh @ X_sh`` and adds ``D * X``.
    3. All 2D SMEM tiles allocated FIRST for strict 1024-byte SM100 TMA
       alignment; SMEM stays at ``105.5 KB`` (``107.5 KB`` seg) at ``L=128,
       bf16`` so 2 CTAs/SM run concurrently on Blackwell B300.

    Args:
        batch: Batch size ``B``.
        seq_len: Sequence length ``S``.
        num_heads: Number of heads ``H``.
        n_groups: Number of B/C groups ``G``.
        head_dim: Per-head feature dimension ``P`` (``>= 16``).
        ssm_state_size: SSM state size ``N`` (``>= 16``).
        chunk_size: Chunk length ``L`` (``32``, ``64``, or ``128``).
        dtype: Input/output activation dtype (float16 / bfloat16 / float32).
        has_segment_ids: When ``True``, accept ``SegIds (B, S)`` int32 and mask
            intra-chunk, inter-chunk, and skip outputs per packed segment.
        threads: CUDA threads per CTA (defaults to 256 for ``L >= 128``, else 128).

    Returns:
        ``@T.prim_func`` with signature
        ``(X, Bp, C, D, Dt, dA_cumsum, PrevStates[, SegIds], Y)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    st_ts = accum if state_dtype is None else _dtype_str(state_dtype)
    state_matches_ts = st_ts == ts
    B, S, H, G, P, N_ = batch, seq_len, num_heads, n_groups, head_dim, ssm_state_size
    L = int(chunk_size)
    NC = math.ceil(S / L)
    repeat = H // G
    hr = repeat
    while hr > 1 and (hr % 2 == 0) and (NC * (H // hr) * B < 512):
        hr //= 2
    num_hg = H // hr
    sub_per_group = repeat // hr
    use_cb_raw = hr > 1
    BP, BN = _chunk_tile_dims(P, N_, ts)
    share_bx = BP == BN
    num_pt = math.ceil(P / BP)
    num_nt = math.ceil(N_ / BN)
    elem_bytes = 4 if ts == "float32" else 2
    s_aligned = (S % L) == 0
    p_aligned = (P % BP) == 0
    n_aligned = (N_ % BN) == 0
    pn_aligned = p_aligned and n_aligned
    can_tcopy_x = ((P == BP) or (s_aligned and p_aligned)) and ((BP * elem_bytes) % 16 == 0)
    can_tcopy_n = ((N_ == BN) or (s_aligned and n_aligned)) and ((BN * elem_bytes) % 16 == 0)
    eff_threads = _chunk_threads(L, threads)
    log2e = _LOG2E
    exp_cap = _EXP_CLAMP_MAX
    swz_cb = _can_swizzle_2d(L, L, ts)
    swz_bn = _can_swizzle_2d(L, BN, ts)
    swz_bp = _can_swizzle_2d(L, BP, ts)
    swz_h = _can_swizzle_2d(BP, BN, ts)
    if swz_cb or swz_bn or swz_bp or swz_h:
        from tilelang.layout import make_swizzled_layout

    if has_segment_ids:

        @T.prim_func
        def ssm2_chunk_output_seg(
            X: T.Tensor((B, S, H, P), ts),
            Bp: T.Tensor((B, S, G, N_), ts),
            C: T.Tensor((B, S, G, N_), ts),
            D: T.Tensor((H,), accum),
            Dt: T.Tensor((B, S, H), accum),
            dA_cumsum: T.Tensor((B, H, NC, L), accum),
            PrevStates: T.Tensor((B, H, NC, P, N_), st_ts),
            SegIds: T.Tensor((B, S), "int32"),
            Y: T.Tensor((B, S, H, P), ts),
        ):
            with T.Kernel(NC, num_hg, B, threads=eff_threads) as (cx, hgx, bx):
                tid = T.get_thread_binding(0)
                gx = hgx // sub_per_group
                # Allocate ALL 2D tiles FIRST for strict 1024-byte SM100 TMA alignment
                if use_cb_raw:
                    CB_raw_sh = T.alloc_shared((L, L), ts)
                CB_sh = T.alloc_shared((L, L), ts)
                C_sh = T.alloc_shared((L, BN), ts)
                X_sh = T.alloc_shared((L, BP), ts)
                if not share_bx:
                    B_sh = T.alloc_shared((L, BN), ts)
                H_sh = T.alloc_shared((BP, BN), ts)
                if swz_bn:
                    if share_bx:
                        T.annotate_layout({C_sh: make_swizzled_layout(C_sh)})
                    else:
                        T.annotate_layout(
                            {
                                C_sh: make_swizzled_layout(C_sh),
                                B_sh: make_swizzled_layout(B_sh),
                            }
                        )
                if swz_cb:
                    T.annotate_layout({CB_sh: make_swizzled_layout(CB_sh)})
                if swz_bp:
                    T.annotate_layout({X_sh: make_swizzled_layout(X_sh)})
                if swz_h:
                    T.annotate_layout({H_sh: make_swizzled_layout(H_sh)})

                dA_cs_sh = T.alloc_shared((L,), accum)
                dt_sh = T.alloc_shared((L,), accum)
                decay_h_sh = T.alloc_shared((L,), accum)
                seg_sh = T.alloc_shared((L,), "int32")
                run_id_sh = T.alloc_shared((L,), "int32")
                valid_f_sh = T.alloc_shared((L,), accum)
                first_run_f_sh = T.alloc_shared((L,), accum)

                cb_acc = T.alloc_fragment((L, L), accum)
                o_acc = T.alloc_fragment((L, BP), accum)
                _head_ref = T.alloc_fragment((1,), accum)
                _group_ref = T.alloc_fragment((1,), accum)
                _head_ref[0] = H
                _group_ref[0] = G

                d_val = T.alloc_var("float32")
                cur_seg = T.alloc_var("int32")
                prev_seg = T.alloc_var("int32")
                cur_run = T.alloc_var("int32")
                chunk_seen = T.alloc_var("int32")

                for l in T.Parallel(L):
                    t = cx * L + l
                    seg_sh[l] = T.if_then_else(t < S, T.Cast("int32", SegIds[bx, T.min(t, S - 1)]), -1)
                T.sync_threads()

                if tid == 0:
                    cur_run = 0
                    chunk_seen = 0
                    prev_seg = -1
                    for l in T.serial(L):
                        cur_seg = seg_sh[l]
                        if cur_seg >= 0:
                            if (chunk_seen != 0) & (cur_seg != prev_seg):
                                cur_run = cur_run + 1
                            chunk_seen = 1
                            prev_seg = cur_seg
                            valid_f_sh[l] = 1.0
                            first_run_f_sh[l] = T.if_then_else(cur_run == 0, 1.0, 0.0)
                        else:
                            prev_seg = -1
                            valid_f_sh[l] = 0.0
                            first_run_f_sh[l] = 0.0
                        run_id_sh[l] = cur_run
                T.sync_threads()

                # Pass 0: CB_raw = C @ B^T ONCE per group tile
                T.clear(cb_acc)
                for nt in T.serial(num_nt):
                    if share_bx:
                        if can_tcopy_n:
                            T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                            T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], X_sh)
                        elif s_aligned and n_aligned:
                            for l, n in T.Parallel(L, BN):
                                C_sh[l, n] = C[bx, cx * L + l, gx, nt * BN + n]
                                X_sh[l, n] = Bp[bx, cx * L + l, gx, nt * BN + n]
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                n_idx = nt * BN + n
                                if (t < S) & (n_idx < N_):
                                    C_sh[l, n] = C[bx, t, gx, n_idx]
                                    X_sh[l, n] = Bp[bx, t, gx, n_idx]
                                else:
                                    C_sh[l, n] = T.Cast(ts, 0.0)
                                    X_sh[l, n] = T.Cast(ts, 0.0)
                        T.sync_threads()
                        T.gemm(C_sh, X_sh, cb_acc, transpose_B=True)
                    else:
                        if can_tcopy_n:
                            T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                            T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], B_sh)
                        elif s_aligned and n_aligned:
                            for l, n in T.Parallel(L, BN):
                                C_sh[l, n] = C[bx, cx * L + l, gx, nt * BN + n]
                                B_sh[l, n] = Bp[bx, cx * L + l, gx, nt * BN + n]
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                n_idx = nt * BN + n
                                if (t < S) & (n_idx < N_):
                                    C_sh[l, n] = C[bx, t, gx, n_idx]
                                    B_sh[l, n] = Bp[bx, t, gx, n_idx]
                                else:
                                    C_sh[l, n] = T.Cast(ts, 0.0)
                                    B_sh[l, n] = T.Cast(ts, 0.0)
                        T.sync_threads()
                        T.gemm(C_sh, B_sh, cb_acc, transpose_B=True)
                    T.sync_threads()

                if use_cb_raw:
                    for i, j in T.Parallel(L, L):
                        CB_raw_sh[i, j] = T.Cast(ts, cb_acc[i, j])
                    T.sync_threads()

                # Pass 1: per-head output with factored decay_h (raw unscaled C @ PrevStates^T)
                for r in T.serial(hr):
                    hx = hgx * hr + r
                    d_val = D[hx]
                    for l in T.Parallel(L):
                        t = cx * L + l
                        da_l = dA_cumsum[bx, hx, cx, l]
                        dA_cs_sh[l] = da_l
                        dt_sh[l] = T.if_then_else((t < S) & (seg_sh[l] >= 0), Dt[bx, T.min(t, S - 1), hx], 0.0)
                        decay_h_sh[l] = T.exp2(T.min(da_l, exp_cap) * log2e) * first_run_f_sh[l]
                    T.sync_threads()

                    for i, j in T.Parallel(L, L):
                        if (i >= j) & (run_id_sh[i] == run_id_sh[j]):
                            decay = T.exp2(T.min(dA_cs_sh[i] - dA_cs_sh[j], exp_cap) * log2e)
                            if use_cb_raw:
                                cb_v = T.Cast(accum, CB_raw_sh[i, j])
                            else:
                                cb_v = cb_acc[i, j]
                            CB_sh[i, j] = T.Cast(ts, cb_v * decay * dt_sh[j] * valid_f_sh[i] * valid_f_sh[j])
                        else:
                            CB_sh[i, j] = T.Cast(ts, 0.0)
                    T.sync_threads()

                    for pt in T.serial(num_pt):
                        if can_tcopy_x:
                            T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_sh)
                        elif s_aligned and p_aligned:
                            for l, p in T.Parallel(L, BP):
                                X_sh[l, p] = X[bx, cx * L + l, hx, pt * BP + p]
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                p_idx = pt * BP + p
                                if (t < S) & (p_idx < P):
                                    X_sh[l, p] = X[bx, t, hx, p_idx]
                                else:
                                    X_sh[l, p] = T.Cast(ts, 0.0)

                        T.clear(o_acc)
                        for nt in T.serial(num_nt):
                            if can_tcopy_n:
                                T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                            elif s_aligned and n_aligned:
                                for l, n in T.Parallel(L, BN):
                                    C_sh[l, n] = C[bx, cx * L + l, gx, nt * BN + n]
                            else:
                                for l, n in T.Parallel(L, BN):
                                    t = cx * L + l
                                    n_idx = nt * BN + n
                                    if (t < S) & (n_idx < N_):
                                        C_sh[l, n] = C[bx, t, gx, n_idx]
                                    else:
                                        C_sh[l, n] = T.Cast(ts, 0.0)
                            if pn_aligned:
                                for p, n in T.Parallel(BP, BN):
                                    if state_matches_ts:
                                        H_sh[p, n] = PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n]
                                    else:
                                        H_sh[p, n] = T.Cast(ts, PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n])
                            else:
                                for p, n in T.Parallel(BP, BN):
                                    p_idx = pt * BP + p
                                    n_idx = nt * BN + n
                                    if (p_idx < P) & (n_idx < N_):
                                        if state_matches_ts:
                                            H_sh[p, n] = PrevStates[bx, hx, cx, p_idx, n_idx]
                                        else:
                                            H_sh[p, n] = T.Cast(ts, PrevStates[bx, hx, cx, p_idx, n_idx])
                                    else:
                                        H_sh[p, n] = T.Cast(ts, 0.0)
                            T.sync_threads()
                            T.gemm(C_sh, H_sh, o_acc, transpose_B=True)
                            T.sync_threads()

                        for l, p in T.Parallel(L, BP):
                            o_acc[l, p] = o_acc[l, p] * decay_h_sh[l]

                        T.gemm(CB_sh, X_sh, o_acc)

                        if s_aligned and p_aligned:
                            for l, p in T.Parallel(L, BP):
                                Y[bx, cx * L + l, hx, pt * BP + p] = T.Cast(
                                    ts,
                                    (o_acc[l, p] + d_val * T.Cast(accum, X_sh[l, p])) * valid_f_sh[l],
                                )
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                p_idx = pt * BP + p
                                if (t < S) & (p_idx < P):
                                    Y[bx, t, hx, p_idx] = T.Cast(
                                        ts,
                                        (o_acc[l, p] + d_val * T.Cast(accum, X_sh[l, p])) * valid_f_sh[l],
                                    )
                        T.sync_threads()

        return ssm2_chunk_output_seg

    @T.prim_func
    def ssm2_chunk_output(
        X: T.Tensor((B, S, H, P), ts),
        Bp: T.Tensor((B, S, G, N_), ts),
        C: T.Tensor((B, S, G, N_), ts),
        D: T.Tensor((H,), accum),
        Dt: T.Tensor((B, S, H), accum),
        dA_cumsum: T.Tensor((B, H, NC, L), accum),
        PrevStates: T.Tensor((B, H, NC, P, N_), st_ts),
        Y: T.Tensor((B, S, H, P), ts),
    ):
        with T.Kernel(NC, num_hg, B, threads=eff_threads) as (cx, hgx, bx):
            gx = hgx // sub_per_group
            # Allocate ALL 2D tiles FIRST for strict 1024-byte SM100 TMA alignment
            if use_cb_raw:
                CB_raw_sh = T.alloc_shared((L, L), ts)
            CB_sh = T.alloc_shared((L, L), ts)
            C_sh = T.alloc_shared((L, BN), ts)
            X_sh = T.alloc_shared((L, BP), ts)
            if not share_bx:
                B_sh = T.alloc_shared((L, BN), ts)
            H_sh = T.alloc_shared((BP, BN), ts)
            if swz_bn:
                if share_bx:
                    T.annotate_layout({C_sh: make_swizzled_layout(C_sh)})
                else:
                    T.annotate_layout(
                        {
                            C_sh: make_swizzled_layout(C_sh),
                            B_sh: make_swizzled_layout(B_sh),
                        }
                    )
            if swz_cb:
                T.annotate_layout({CB_sh: make_swizzled_layout(CB_sh)})
            if swz_bp:
                T.annotate_layout({X_sh: make_swizzled_layout(X_sh)})
            if swz_h:
                T.annotate_layout({H_sh: make_swizzled_layout(H_sh)})

            dA_cs_sh = T.alloc_shared((L,), accum)
            dt_sh = T.alloc_shared((L,), accum)
            decay_h_sh = T.alloc_shared((L,), accum)

            cb_acc = T.alloc_fragment((L, L), accum)
            o_acc = T.alloc_fragment((L, BP), accum)
            _head_ref = T.alloc_fragment((1,), accum)
            _group_ref = T.alloc_fragment((1,), accum)
            _head_ref[0] = H
            _group_ref[0] = G

            d_val = T.alloc_var("float32")

            # Pass 0: CB_raw = C @ B^T ONCE per group tile
            T.clear(cb_acc)
            for nt in T.serial(num_nt):
                if share_bx:
                    if can_tcopy_n:
                        T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                        T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], X_sh)
                    elif s_aligned and n_aligned:
                        for l, n in T.Parallel(L, BN):
                            C_sh[l, n] = C[bx, cx * L + l, gx, nt * BN + n]
                            X_sh[l, n] = Bp[bx, cx * L + l, gx, nt * BN + n]
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            n_idx = nt * BN + n
                            if (t < S) & (n_idx < N_):
                                C_sh[l, n] = C[bx, t, gx, n_idx]
                                X_sh[l, n] = Bp[bx, t, gx, n_idx]
                            else:
                                C_sh[l, n] = T.Cast(ts, 0.0)
                                X_sh[l, n] = T.Cast(ts, 0.0)
                    T.sync_threads()
                    T.gemm(C_sh, X_sh, cb_acc, transpose_B=True)
                else:
                    if can_tcopy_n:
                        T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                        T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], B_sh)
                    elif s_aligned and n_aligned:
                        for l, n in T.Parallel(L, BN):
                            C_sh[l, n] = C[bx, cx * L + l, gx, nt * BN + n]
                            B_sh[l, n] = Bp[bx, cx * L + l, gx, nt * BN + n]
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            n_idx = nt * BN + n
                            if (t < S) & (n_idx < N_):
                                C_sh[l, n] = C[bx, t, gx, n_idx]
                                B_sh[l, n] = Bp[bx, t, gx, n_idx]
                            else:
                                C_sh[l, n] = T.Cast(ts, 0.0)
                                B_sh[l, n] = T.Cast(ts, 0.0)
                    T.sync_threads()
                    T.gemm(C_sh, B_sh, cb_acc, transpose_B=True)
                T.sync_threads()

            if use_cb_raw:
                for i, j in T.Parallel(L, L):
                    CB_raw_sh[i, j] = T.Cast(ts, cb_acc[i, j])
                T.sync_threads()

            # Pass 1: per-head output with factored decay_h (raw unscaled C @ PrevStates^T)
            for r in T.serial(hr):
                hx = hgx * hr + r
                d_val = D[hx]
                for l in T.Parallel(L):
                    t = cx * L + l
                    da_l = dA_cumsum[bx, hx, cx, l]
                    dA_cs_sh[l] = da_l
                    dt_sh[l] = T.if_then_else(t < S, Dt[bx, T.min(t, S - 1), hx], 0.0)
                    decay_h_sh[l] = T.exp2(T.min(da_l, exp_cap) * log2e)
                T.sync_threads()

                for i, j in T.Parallel(L, L):
                    if i >= j:
                        decay = T.exp2(T.min(dA_cs_sh[i] - dA_cs_sh[j], exp_cap) * log2e)
                        if use_cb_raw:
                            cb_v = T.Cast(accum, CB_raw_sh[i, j])
                        else:
                            cb_v = cb_acc[i, j]
                        CB_sh[i, j] = T.Cast(ts, cb_v * decay * dt_sh[j])
                    else:
                        CB_sh[i, j] = T.Cast(ts, 0.0)
                T.sync_threads()

                for pt in T.serial(num_pt):
                    if can_tcopy_x:
                        T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_sh)
                    elif s_aligned and p_aligned:
                        for l, p in T.Parallel(L, BP):
                            X_sh[l, p] = X[bx, cx * L + l, hx, pt * BP + p]
                    else:
                        for l, p in T.Parallel(L, BP):
                            t = cx * L + l
                            p_idx = pt * BP + p
                            if (t < S) & (p_idx < P):
                                X_sh[l, p] = X[bx, t, hx, p_idx]
                            else:
                                X_sh[l, p] = T.Cast(ts, 0.0)

                    T.clear(o_acc)
                    for nt in T.serial(num_nt):
                        if can_tcopy_n:
                            T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                        elif s_aligned and n_aligned:
                            for l, n in T.Parallel(L, BN):
                                C_sh[l, n] = C[bx, cx * L + l, gx, nt * BN + n]
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                n_idx = nt * BN + n
                                if (t < S) & (n_idx < N_):
                                    C_sh[l, n] = C[bx, t, gx, n_idx]
                                else:
                                    C_sh[l, n] = T.Cast(ts, 0.0)
                        if pn_aligned:
                            for p, n in T.Parallel(BP, BN):
                                if state_matches_ts:
                                    H_sh[p, n] = PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n]
                                else:
                                    H_sh[p, n] = T.Cast(ts, PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n])
                        else:
                            for p, n in T.Parallel(BP, BN):
                                p_idx = pt * BP + p
                                n_idx = nt * BN + n
                                if (p_idx < P) & (n_idx < N_):
                                    if state_matches_ts:
                                        H_sh[p, n] = PrevStates[bx, hx, cx, p_idx, n_idx]
                                    else:
                                        H_sh[p, n] = T.Cast(ts, PrevStates[bx, hx, cx, p_idx, n_idx])
                                else:
                                    H_sh[p, n] = T.Cast(ts, 0.0)
                        T.sync_threads()
                        T.gemm(C_sh, H_sh, o_acc, transpose_B=True)
                        T.sync_threads()

                    for l, p in T.Parallel(L, BP):
                        o_acc[l, p] = o_acc[l, p] * decay_h_sh[l]

                    T.gemm(CB_sh, X_sh, o_acc)

                    if s_aligned and p_aligned:
                        for l, p in T.Parallel(L, BP):
                            Y[bx, cx * L + l, hx, pt * BP + p] = T.Cast(
                                ts,
                                o_acc[l, p] + d_val * T.Cast(accum, X_sh[l, p]),
                            )
                    else:
                        for l, p in T.Parallel(L, BP):
                            t = cx * L + l
                            p_idx = pt * BP + p
                            if (t < S) & (p_idx < P):
                                Y[bx, t, hx, p_idx] = T.Cast(ts, o_acc[l, p] + d_val * T.Cast(accum, X_sh[l, p]))
                    T.sync_threads()

    return ssm2_chunk_output


def make_chunk_bwd_dh_out_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    dtype,
    has_segment_ids: bool = False,
    threads: int = 128,
):
    """Build Chunked SSD Backward Stage 1: per-chunk ``dH_out = dY_scaled^T @ C``.

    Grid: ``(NC, H // HR, B)`` sharing L1/L2-hot ``C`` and segment metadata
    across ``HR`` heads in each group, hoisting 1D ``decay_h_sh[l]`` out of the
    ``(L, BP)`` loop (64x fewer ``T.exp2`` calls), and allocating all 2D SMEM
    tiles before 1D buffers for strict 1024-byte SM100 TMA alignment.

    Args:
        batch: Batch size ``B``.
        seq_len: Sequence length ``S``.
        num_heads: Number of heads ``H``.
        n_groups: Number of B/C groups ``G``.
        head_dim: Per-head feature dimension ``P`` (``>= 16``).
        ssm_state_size: SSM state size ``N`` (``>= 16``).
        chunk_size: Chunk length ``L``.
        dtype: Input/output activation dtype (float16 / bfloat16 / float32).
        has_segment_ids: When ``True``, accept ``SegIds (B, S)`` int32 and sum
            only valid tokens in the chunk's first segment run.
        threads: CUDA threads per CTA (default 128).

    Returns:
        ``@T.prim_func`` with signature ``(dY, C, dA_cumsum[, SegIds], dH_out)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, H, G, P, N_ = batch, seq_len, num_heads, n_groups, head_dim, ssm_state_size
    L = int(chunk_size)
    NC = math.ceil(S / L)
    repeat = H // G
    hr = repeat
    while hr > 1 and (hr % 2 == 0) and (NC * (H // hr) * B < 512):
        hr //= 2
    num_hg = H // hr
    sub_per_group = repeat // hr
    BP, BN = _chunk_tile_dims(P, N_, ts)
    num_pt = math.ceil(P / BP)
    num_nt = math.ceil(N_ / BN)
    elem_bytes = 4 if ts == "float32" else 2
    s_aligned = (S % L) == 0
    p_aligned = (P % BP) == 0
    n_aligned = (N_ % BN) == 0
    pn_aligned = p_aligned and n_aligned
    can_tcopy_dy = ((P == BP) or (s_aligned and p_aligned)) and ((BP * elem_bytes) % 16 == 0)
    can_tcopy_c = ((N_ == BN) or (s_aligned and n_aligned)) and ((BN * elem_bytes) % 16 == 0)
    preload_c = (hr > 1) and (num_nt == 2) and (L * BN * 2 * elem_bytes <= 32 * 1024)
    preload_c1 = (hr > 1) and (num_nt == 1) and (L * BN * elem_bytes <= 32 * 1024)
    log2e = _LOG2E
    exp_cap = _EXP_CLAMP_MAX
    swz_dy = _can_swizzle_2d(L, BP, ts)
    swz_c = _can_swizzle_2d(L, BN, ts)
    if swz_dy or swz_c:
        from tilelang.layout import make_swizzled_layout

    if has_segment_ids:

        @T.prim_func
        def ssm2_chunk_bwd_dh_out_seg(
            dY: T.Tensor((B, S, H, P), ts),
            C: T.Tensor((B, S, G, N_), ts),
            dA_cumsum: T.Tensor((B, H, NC, L), accum),
            SegIds: T.Tensor((B, S), "int32"),
            dH_out: T.Tensor((B, H, NC, P, N_), accum),
        ):
            with T.Kernel(NC, num_hg, B, threads=threads) as (cx, hgx, bx):
                tid = T.get_thread_binding(0)
                gx = hgx // sub_per_group
                # Allocate all 2D tiles FIRST for 1024-byte SM100 TMA alignment
                dY_sc_sh = T.alloc_shared((L, BP), ts)
                C_sh = T.alloc_shared((L, BN), ts)
                if preload_c:
                    C1_sh = T.alloc_shared((L, BN), ts)
                if swz_dy:
                    T.annotate_layout({dY_sc_sh: make_swizzled_layout(dY_sc_sh)})
                if swz_c:
                    T.annotate_layout({C_sh: make_swizzled_layout(C_sh)})
                    if preload_c:
                        T.annotate_layout({C1_sh: make_swizzled_layout(C1_sh)})

                decay_h_sh = T.alloc_shared((L,), accum)
                seg_sh = T.alloc_shared((L,), "int32")
                first_run_f_sh = T.alloc_shared((L,), accum)
                dh_acc = T.alloc_fragment((BP, BN), accum)
                _head_ref = T.alloc_fragment((1,), accum)
                _group_ref = T.alloc_fragment((1,), accum)
                _head_ref[0] = H
                _group_ref[0] = G

                cur_seg = T.alloc_var("int32")
                prev_seg = T.alloc_var("int32")
                cur_run = T.alloc_var("int32")
                chunk_seen = T.alloc_var("int32")

                for l in T.Parallel(L):
                    t = cx * L + l
                    seg_sh[l] = T.if_then_else(t < S, T.Cast("int32", SegIds[bx, T.min(t, S - 1)]), -1)
                T.sync_threads()

                if tid == 0:
                    cur_run = 0
                    chunk_seen = 0
                    prev_seg = -1
                    for l in T.serial(L):
                        cur_seg = seg_sh[l]
                        if cur_seg >= 0:
                            if (chunk_seen != 0) & (cur_seg != prev_seg):
                                cur_run = cur_run + 1
                            chunk_seen = 1
                            prev_seg = cur_seg
                            first_run_f_sh[l] = T.if_then_else(cur_run == 0, 1.0, 0.0)
                        else:
                            prev_seg = -1
                            first_run_f_sh[l] = 0.0
                if preload_c1 or preload_c:
                    if can_tcopy_c:
                        T.copy(C[bx, cx * L : (cx + 1) * L, gx, 0:BN], C_sh)
                        if preload_c:
                            T.copy(C[bx, cx * L : (cx + 1) * L, gx, BN : 2 * BN], C1_sh)
                    elif s_aligned and n_aligned:
                        for l, n in T.Parallel(L, BN):
                            C_sh[l, n] = C[bx, cx * L + l, gx, n]
                            if preload_c:
                                C1_sh[l, n] = C[bx, cx * L + l, gx, BN + n]
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            if (t < S) & (n < N_):
                                C_sh[l, n] = C[bx, t, gx, n]
                            else:
                                C_sh[l, n] = T.Cast(ts, 0.0)
                            if preload_c:
                                n1 = BN + n
                                if (t < S) & (n1 < N_):
                                    C1_sh[l, n] = C[bx, t, gx, n1]
                                else:
                                    C1_sh[l, n] = T.Cast(ts, 0.0)
                T.sync_threads()

                for r in T.serial(hr):
                    hx = hgx * hr + r
                    for l in T.Parallel(L):
                        decay_h_sh[l] = T.exp2(T.min(dA_cumsum[bx, hx, cx, l], exp_cap) * log2e) * first_run_f_sh[l]
                    T.sync_threads()

                    for pt in T.serial(num_pt):
                        if can_tcopy_dy:
                            T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], dY_sc_sh)
                            T.sync_threads()
                            for l, p in T.Parallel(L, BP):
                                dY_sc_sh[l, p] = T.Cast(ts, T.Cast(accum, dY_sc_sh[l, p]) * decay_h_sh[l])
                        elif s_aligned and p_aligned:
                            for l, p in T.Parallel(L, BP):
                                dY_sc_sh[l, p] = T.Cast(
                                    ts,
                                    T.Cast(accum, dY[bx, cx * L + l, hx, pt * BP + p]) * decay_h_sh[l],
                                )
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                p_idx = pt * BP + p
                                if (t < S) & (p_idx < P):
                                    dY_sc_sh[l, p] = T.Cast(
                                        ts,
                                        T.Cast(accum, dY[bx, t, hx, p_idx]) * decay_h_sh[l],
                                    )
                                else:
                                    dY_sc_sh[l, p] = T.Cast(ts, 0.0)
                        T.sync_threads()

                        if preload_c1:
                            T.clear(dh_acc)
                            T.gemm(dY_sc_sh, C_sh, dh_acc, transpose_A=True)
                            if pn_aligned:
                                for p, n in T.Parallel(BP, BN):
                                    dH_out[bx, hx, cx, pt * BP + p, n] = dh_acc[p, n]
                            else:
                                for p, n in T.Parallel(BP, BN):
                                    p_idx = pt * BP + p
                                    if (p_idx < P) & (n < N_):
                                        dH_out[bx, hx, cx, p_idx, n] = dh_acc[p, n]
                            T.sync_threads()
                        elif preload_c:
                            T.clear(dh_acc)
                            T.gemm(dY_sc_sh, C_sh, dh_acc, transpose_A=True)
                            if pn_aligned:
                                for p, n in T.Parallel(BP, BN):
                                    dH_out[bx, hx, cx, pt * BP + p, n] = dh_acc[p, n]
                            else:
                                for p, n in T.Parallel(BP, BN):
                                    p_idx = pt * BP + p
                                    if (p_idx < P) & (n < N_):
                                        dH_out[bx, hx, cx, p_idx, n] = dh_acc[p, n]
                            T.clear(dh_acc)
                            T.gemm(dY_sc_sh, C1_sh, dh_acc, transpose_A=True)
                            if pn_aligned:
                                for p, n in T.Parallel(BP, BN):
                                    dH_out[bx, hx, cx, pt * BP + p, BN + n] = dh_acc[p, n]
                            else:
                                for p, n in T.Parallel(BP, BN):
                                    p_idx = pt * BP + p
                                    n1 = BN + n
                                    if (p_idx < P) & (n1 < N_):
                                        dH_out[bx, hx, cx, p_idx, n1] = dh_acc[p, n]
                            T.sync_threads()
                        else:
                            for nt in T.serial(num_nt):
                                if can_tcopy_c:
                                    T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                                elif s_aligned and n_aligned:
                                    for l, n in T.Parallel(L, BN):
                                        C_sh[l, n] = C[bx, cx * L + l, gx, nt * BN + n]
                                else:
                                    for l, n in T.Parallel(L, BN):
                                        t = cx * L + l
                                        n_idx = nt * BN + n
                                        if (t < S) & (n_idx < N_):
                                            C_sh[l, n] = C[bx, t, gx, n_idx]
                                        else:
                                            C_sh[l, n] = T.Cast(ts, 0.0)
                                T.sync_threads()

                                T.clear(dh_acc)
                                T.gemm(dY_sc_sh, C_sh, dh_acc, transpose_A=True)

                                if pn_aligned:
                                    for p, n in T.Parallel(BP, BN):
                                        dH_out[bx, hx, cx, pt * BP + p, nt * BN + n] = dh_acc[p, n]
                                else:
                                    for p, n in T.Parallel(BP, BN):
                                        p_idx = pt * BP + p
                                        n_idx = nt * BN + n
                                        if (p_idx < P) & (n_idx < N_):
                                            dH_out[bx, hx, cx, p_idx, n_idx] = dh_acc[p, n]
                                T.sync_threads()

        return ssm2_chunk_bwd_dh_out_seg

    @T.prim_func
    def ssm2_chunk_bwd_dh_out(
        dY: T.Tensor((B, S, H, P), ts),
        C: T.Tensor((B, S, G, N_), ts),
        dA_cumsum: T.Tensor((B, H, NC, L), accum),
        dH_out: T.Tensor((B, H, NC, P, N_), accum),
    ):
        with T.Kernel(NC, num_hg, B, threads=threads) as (cx, hgx, bx):
            gx = hgx // sub_per_group
            # Allocate all 2D tiles FIRST for 1024-byte SM100 TMA alignment
            dY_sc_sh = T.alloc_shared((L, BP), ts)
            C_sh = T.alloc_shared((L, BN), ts)
            if preload_c:
                C1_sh = T.alloc_shared((L, BN), ts)
            if swz_dy:
                T.annotate_layout({dY_sc_sh: make_swizzled_layout(dY_sc_sh)})
            if swz_c:
                T.annotate_layout({C_sh: make_swizzled_layout(C_sh)})
                if preload_c:
                    T.annotate_layout({C1_sh: make_swizzled_layout(C1_sh)})

            decay_h_sh = T.alloc_shared((L,), accum)
            dh_acc = T.alloc_fragment((BP, BN), accum)
            _head_ref = T.alloc_fragment((1,), accum)
            _group_ref = T.alloc_fragment((1,), accum)
            _head_ref[0] = H
            _group_ref[0] = G

            if preload_c1 or preload_c:
                if can_tcopy_c:
                    T.copy(C[bx, cx * L : (cx + 1) * L, gx, 0:BN], C_sh)
                    if preload_c:
                        T.copy(C[bx, cx * L : (cx + 1) * L, gx, BN : 2 * BN], C1_sh)
                elif s_aligned and n_aligned:
                    for l, n in T.Parallel(L, BN):
                        C_sh[l, n] = C[bx, cx * L + l, gx, n]
                        if preload_c:
                            C1_sh[l, n] = C[bx, cx * L + l, gx, BN + n]
                else:
                    for l, n in T.Parallel(L, BN):
                        t = cx * L + l
                        if (t < S) & (n < N_):
                            C_sh[l, n] = C[bx, t, gx, n]
                        else:
                            C_sh[l, n] = T.Cast(ts, 0.0)
                        if preload_c:
                            n1 = BN + n
                            if (t < S) & (n1 < N_):
                                C1_sh[l, n] = C[bx, t, gx, n1]
                            else:
                                C1_sh[l, n] = T.Cast(ts, 0.0)
                T.sync_threads()

            for r in T.serial(hr):
                hx = hgx * hr + r
                for l in T.Parallel(L):
                    decay_h_sh[l] = T.exp2(T.min(dA_cumsum[bx, hx, cx, l], exp_cap) * log2e)
                T.sync_threads()

                for pt in T.serial(num_pt):
                    if can_tcopy_dy:
                        T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], dY_sc_sh)
                        T.sync_threads()
                        for l, p in T.Parallel(L, BP):
                            dY_sc_sh[l, p] = T.Cast(ts, T.Cast(accum, dY_sc_sh[l, p]) * decay_h_sh[l])
                    elif s_aligned and p_aligned:
                        for l, p in T.Parallel(L, BP):
                            dY_sc_sh[l, p] = T.Cast(
                                ts,
                                T.Cast(accum, dY[bx, cx * L + l, hx, pt * BP + p]) * decay_h_sh[l],
                            )
                    else:
                        for l, p in T.Parallel(L, BP):
                            t = cx * L + l
                            p_idx = pt * BP + p
                            if (t < S) & (p_idx < P):
                                dY_sc_sh[l, p] = T.Cast(ts, T.Cast(accum, dY[bx, t, hx, p_idx]) * decay_h_sh[l])
                            else:
                                dY_sc_sh[l, p] = T.Cast(ts, 0.0)
                    T.sync_threads()

                    if preload_c1:
                        T.clear(dh_acc)
                        T.gemm(dY_sc_sh, C_sh, dh_acc, transpose_A=True)
                        if pn_aligned:
                            for p, n in T.Parallel(BP, BN):
                                dH_out[bx, hx, cx, pt * BP + p, n] = dh_acc[p, n]
                        else:
                            for p, n in T.Parallel(BP, BN):
                                p_idx = pt * BP + p
                                if (p_idx < P) & (n < N_):
                                    dH_out[bx, hx, cx, p_idx, n] = dh_acc[p, n]
                        T.sync_threads()
                    elif preload_c:
                        T.clear(dh_acc)
                        T.gemm(dY_sc_sh, C_sh, dh_acc, transpose_A=True)
                        if pn_aligned:
                            for p, n in T.Parallel(BP, BN):
                                dH_out[bx, hx, cx, pt * BP + p, n] = dh_acc[p, n]
                        else:
                            for p, n in T.Parallel(BP, BN):
                                p_idx = pt * BP + p
                                if (p_idx < P) & (n < N_):
                                    dH_out[bx, hx, cx, p_idx, n] = dh_acc[p, n]
                        T.clear(dh_acc)
                        T.gemm(dY_sc_sh, C1_sh, dh_acc, transpose_A=True)
                        if pn_aligned:
                            for p, n in T.Parallel(BP, BN):
                                dH_out[bx, hx, cx, pt * BP + p, BN + n] = dh_acc[p, n]
                        else:
                            for p, n in T.Parallel(BP, BN):
                                p_idx = pt * BP + p
                                n1 = BN + n
                                if (p_idx < P) & (n1 < N_):
                                    dH_out[bx, hx, cx, p_idx, n1] = dh_acc[p, n]
                        T.sync_threads()
                    else:
                        for nt in T.serial(num_nt):
                            if can_tcopy_c:
                                T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                            elif s_aligned and n_aligned:
                                for l, n in T.Parallel(L, BN):
                                    C_sh[l, n] = C[bx, cx * L + l, gx, nt * BN + n]
                            else:
                                for l, n in T.Parallel(L, BN):
                                    t = cx * L + l
                                    n_idx = nt * BN + n
                                    if (t < S) & (n_idx < N_):
                                        C_sh[l, n] = C[bx, t, gx, n_idx]
                                    else:
                                        C_sh[l, n] = T.Cast(ts, 0.0)
                            T.sync_threads()

                            T.clear(dh_acc)
                            T.gemm(dY_sc_sh, C_sh, dh_acc, transpose_A=True)

                            if pn_aligned:
                                for p, n in T.Parallel(BP, BN):
                                    dH_out[bx, hx, cx, pt * BP + p, nt * BN + n] = dh_acc[p, n]
                            else:
                                for p, n in T.Parallel(BP, BN):
                                    p_idx = pt * BP + p
                                    n_idx = nt * BN + n
                                    if (p_idx < P) & (n_idx < N_):
                                        dH_out[bx, hx, cx, p_idx, n_idx] = dh_acc[p, n]
                            T.sync_threads()

    return ssm2_chunk_bwd_dh_out


def make_bwd_state_passing_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    state_dtype=None,
    has_segment_ids: bool = False,
    threads: int = 128,
):
    """Build Chunked SSD Backward Stage 2: reverse ``O(NC)`` state gradient scan.

    Grid: ``(ceildiv(P, BP_sp) * ceildiv(N, BN_sp), H, B)`` with
    ``BP_sp = min(P, 16)`` and ``BN_sp = min(N, 32)`` (1024 CTAs at
    ``H=64, P=64, N=128``). Unrolls reverse chunk pairs 2x (``dh_c0`` +
    ``dh_c1``) to keep 2x ``LDG.E.128`` in flight, halve ``__syncthreads()``
    barriers, and preserve safe in-place ``dH_out -> dZ`` aliasing
    (``input_output_aliases={0: 0}``).

    Args:
        batch: Batch size ``B``.
        seq_len: Sequence length ``S``.
        num_heads: Number of heads ``H``.
        head_dim: Per-head feature dimension ``P``.
        ssm_state_size: SSM state size ``N``.
        chunk_size: Chunk length ``L``.
        has_segment_ids: When ``True``, accept ``ChunkGates (B, NC)`` int32.
        threads: CUDA threads per CTA (default 128).

    Returns:
        ``@T.prim_func`` with signature
        ``(dH_out, dA_cumsum, dHf[, ChunkGates], dZ, dH0)``.
    """
    accum = "float32"
    st_ts = accum if state_dtype is None else _dtype_str(state_dtype)
    is_aliased = st_ts == accum
    B, S, H, P, N_ = batch, seq_len, num_heads, head_dim, ssm_state_size
    L = int(chunk_size)
    NC = math.ceil(S / L)
    BP_sp = min(P, 16)
    BN_sp = min(N_, 32)
    num_p = math.ceil(P / BP_sp)
    num_n = math.ceil(N_ / BN_sp)
    pn_sp_aligned = (P % BP_sp == 0) and (N_ % BN_sp == 0)
    NC_PAIRS = NC // 2
    NC_ODD = NC % 2
    log2e = _LOG2E
    exp_cap = _EXP_CLAMP_MAX

    if has_segment_ids:

        @T.prim_func
        def ssm2_bwd_state_passing_seg(
            dH_out: T.Tensor((B, H, NC, P, N_), accum),
            dA_cumsum: T.Tensor((B, H, NC, L), accum),
            dHf: T.Tensor((B, H, P, N_), accum),
            ChunkGates: T.Tensor((B, NC), "int32"),
            dZ: T.Tensor((B, H, NC, P, N_), st_ts),
            dH0: T.Tensor((B, H, P, N_), accum),
        ):
            with T.Kernel(num_p * num_n, H, B, threads=threads) as (tile_idx, hx, bx):
                pt = tile_idx // num_n
                nt = tile_idx % num_n
                dh_run = T.alloc_fragment((BP_sp, BN_sp), accum)
                dh_c0 = T.alloc_fragment((BP_sp, BN_sp), accum)
                if NC_PAIRS > 0:
                    dh_c1 = T.alloc_fragment((BP_sp, BN_sp), accum)
                decay0 = T.alloc_var("float32")
                keep_in0 = T.alloc_var("float32")
                decay1 = T.alloc_var("float32")
                keep_in1 = T.alloc_var("float32")

                gates0 = T.alloc_var("int32")
                has_break0 = T.alloc_var("int32")
                reset_in0 = T.alloc_var("int32")
                gates1 = T.alloc_var("int32")
                has_break1 = T.alloc_var("int32")
                reset_in1 = T.alloc_var("int32")

                if pn_sp_aligned:
                    for i, j in T.Parallel(BP_sp, BN_sp):
                        dh_run[i, j] = dHf[bx, hx, pt * BP_sp + i, nt * BN_sp + j]
                else:
                    for i, j in T.Parallel(BP_sp, BN_sp):
                        p_idx = pt * BP_sp + i
                        n_idx = nt * BN_sp + j
                        if (p_idx < P) & (n_idx < N_):
                            dh_run[i, j] = dHf[bx, hx, p_idx, n_idx]
                        else:
                            dh_run[i, j] = 0.0

                if NC_PAIRS > 0:
                    for c_pair in T.serial(NC_PAIRS):
                        c0 = NC - 1 - c_pair * 2
                        c1 = c0 - 1
                        gates0 = T.Cast("int32", ChunkGates[bx, c0])
                        has_break0 = gates0 & 1
                        reset_in0 = (gates0 >> 1) & 1
                        keep_in0 = T.if_then_else(reset_in0 != 0, 0.0, 1.0)
                        decay0 = T.if_then_else(
                            has_break0 != 0,
                            0.0,
                            T.exp2(T.min(dA_cumsum[bx, hx, c0, L - 1], exp_cap) * log2e),
                        )
                        gates1 = T.Cast("int32", ChunkGates[bx, c1])
                        has_break1 = gates1 & 1
                        reset_in1 = (gates1 >> 1) & 1
                        keep_in1 = T.if_then_else(reset_in1 != 0, 0.0, 1.0)
                        decay1 = T.if_then_else(
                            has_break1 != 0,
                            0.0,
                            T.exp2(T.min(dA_cumsum[bx, hx, c1, L - 1], exp_cap) * log2e),
                        )
                        if pn_sp_aligned:
                            for i, j in T.Parallel(BP_sp, BN_sp):
                                p_idx = pt * BP_sp + i
                                n_idx = nt * BN_sp + j
                                dh_c0[i, j] = dH_out[bx, hx, c0, p_idx, n_idx]
                                dh_c1[i, j] = dH_out[bx, hx, c1, p_idx, n_idx]
                        else:
                            for i, j in T.Parallel(BP_sp, BN_sp):
                                p_idx = pt * BP_sp + i
                                n_idx = nt * BN_sp + j
                                if (p_idx < P) & (n_idx < N_):
                                    dh_c0[i, j] = dH_out[bx, hx, c0, p_idx, n_idx]
                                    dh_c1[i, j] = dH_out[bx, hx, c1, p_idx, n_idx]
                                else:
                                    dh_c0[i, j] = 0.0
                                    dh_c1[i, j] = 0.0
                        if is_aliased:
                            T.sync_threads()
                        if pn_sp_aligned:
                            for i, j in T.Parallel(BP_sp, BN_sp):
                                p_idx = pt * BP_sp + i
                                n_idx = nt * BN_sp + j
                                dh_mid = keep_in0 * (decay0 * dh_run[i, j] + dh_c0[i, j])
                                dZ[bx, hx, c0, p_idx, n_idx] = T.Cast(st_ts, dh_run[i, j])
                                dZ[bx, hx, c1, p_idx, n_idx] = T.Cast(st_ts, dh_mid)
                                dh_run[i, j] = keep_in1 * (decay1 * dh_mid + dh_c1[i, j])
                        else:
                            for i, j in T.Parallel(BP_sp, BN_sp):
                                p_idx = pt * BP_sp + i
                                n_idx = nt * BN_sp + j
                                if (p_idx < P) & (n_idx < N_):
                                    dh_mid = keep_in0 * (decay0 * dh_run[i, j] + dh_c0[i, j])
                                    dZ[bx, hx, c0, p_idx, n_idx] = T.Cast(st_ts, dh_run[i, j])
                                    dZ[bx, hx, c1, p_idx, n_idx] = T.Cast(st_ts, dh_mid)
                                    dh_run[i, j] = keep_in1 * (decay1 * dh_mid + dh_c1[i, j])

                if NC_ODD == 1:
                    gates0 = T.Cast("int32", ChunkGates[bx, 0])
                    has_break0 = gates0 & 1
                    reset_in0 = (gates0 >> 1) & 1
                    keep_in0 = T.if_then_else(reset_in0 != 0, 0.0, 1.0)
                    decay0 = T.if_then_else(
                        has_break0 != 0,
                        0.0,
                        T.exp2(T.min(dA_cumsum[bx, hx, 0, L - 1], exp_cap) * log2e),
                    )
                    if pn_sp_aligned:
                        for i, j in T.Parallel(BP_sp, BN_sp):
                            dh_c0[i, j] = dH_out[bx, hx, 0, pt * BP_sp + i, nt * BN_sp + j]
                    else:
                        for i, j in T.Parallel(BP_sp, BN_sp):
                            p_idx = pt * BP_sp + i
                            n_idx = nt * BN_sp + j
                            if (p_idx < P) & (n_idx < N_):
                                dh_c0[i, j] = dH_out[bx, hx, 0, p_idx, n_idx]
                            else:
                                dh_c0[i, j] = 0.0
                    if is_aliased:
                        T.sync_threads()
                    if pn_sp_aligned:
                        for i, j in T.Parallel(BP_sp, BN_sp):
                            dZ[bx, hx, 0, pt * BP_sp + i, nt * BN_sp + j] = T.Cast(st_ts, dh_run[i, j])
                            dh_run[i, j] = keep_in0 * (decay0 * dh_run[i, j] + dh_c0[i, j])
                    else:
                        for i, j in T.Parallel(BP_sp, BN_sp):
                            p_idx = pt * BP_sp + i
                            n_idx = nt * BN_sp + j
                            if (p_idx < P) & (n_idx < N_):
                                dZ[bx, hx, 0, p_idx, n_idx] = T.Cast(st_ts, dh_run[i, j])
                                dh_run[i, j] = keep_in0 * (decay0 * dh_run[i, j] + dh_c0[i, j])

                if pn_sp_aligned:
                    for i, j in T.Parallel(BP_sp, BN_sp):
                        dH0[bx, hx, pt * BP_sp + i, nt * BN_sp + j] = dh_run[i, j]
                else:
                    for i, j in T.Parallel(BP_sp, BN_sp):
                        p_idx = pt * BP_sp + i
                        n_idx = nt * BN_sp + j
                        if (p_idx < P) & (n_idx < N_):
                            dH0[bx, hx, p_idx, n_idx] = dh_run[i, j]

        return ssm2_bwd_state_passing_seg

    @T.prim_func
    def ssm2_bwd_state_passing(
        dH_out: T.Tensor((B, H, NC, P, N_), accum),
        dA_cumsum: T.Tensor((B, H, NC, L), accum),
        dHf: T.Tensor((B, H, P, N_), accum),
        dZ: T.Tensor((B, H, NC, P, N_), st_ts),
        dH0: T.Tensor((B, H, P, N_), accum),
    ):
        with T.Kernel(num_p * num_n, H, B, threads=threads) as (tile_idx, hx, bx):
            pt = tile_idx // num_n
            nt = tile_idx % num_n
            dh_run = T.alloc_fragment((BP_sp, BN_sp), accum)
            dh_c0 = T.alloc_fragment((BP_sp, BN_sp), accum)
            if NC_PAIRS > 0:
                dh_c1 = T.alloc_fragment((BP_sp, BN_sp), accum)
            decay0 = T.alloc_var("float32")
            decay1 = T.alloc_var("float32")

            if pn_sp_aligned:
                for i, j in T.Parallel(BP_sp, BN_sp):
                    dh_run[i, j] = dHf[bx, hx, pt * BP_sp + i, nt * BN_sp + j]
            else:
                for i, j in T.Parallel(BP_sp, BN_sp):
                    p_idx = pt * BP_sp + i
                    n_idx = nt * BN_sp + j
                    if (p_idx < P) & (n_idx < N_):
                        dh_run[i, j] = dHf[bx, hx, p_idx, n_idx]
                    else:
                        dh_run[i, j] = 0.0

            if NC_PAIRS > 0:
                for c_pair in T.serial(NC_PAIRS):
                    c0 = NC - 1 - c_pair * 2
                    c1 = c0 - 1
                    decay0 = T.exp2(T.min(dA_cumsum[bx, hx, c0, L - 1], exp_cap) * log2e)
                    decay1 = T.exp2(T.min(dA_cumsum[bx, hx, c1, L - 1], exp_cap) * log2e)
                    if pn_sp_aligned:
                        for i, j in T.Parallel(BP_sp, BN_sp):
                            p_idx = pt * BP_sp + i
                            n_idx = nt * BN_sp + j
                            dh_c0[i, j] = dH_out[bx, hx, c0, p_idx, n_idx]
                            dh_c1[i, j] = dH_out[bx, hx, c1, p_idx, n_idx]
                    else:
                        for i, j in T.Parallel(BP_sp, BN_sp):
                            p_idx = pt * BP_sp + i
                            n_idx = nt * BN_sp + j
                            if (p_idx < P) & (n_idx < N_):
                                dh_c0[i, j] = dH_out[bx, hx, c0, p_idx, n_idx]
                                dh_c1[i, j] = dH_out[bx, hx, c1, p_idx, n_idx]
                            else:
                                dh_c0[i, j] = 0.0
                                dh_c1[i, j] = 0.0
                    if is_aliased:
                        T.sync_threads()
                    if pn_sp_aligned:
                        for i, j in T.Parallel(BP_sp, BN_sp):
                            p_idx = pt * BP_sp + i
                            n_idx = nt * BN_sp + j
                            dh_mid = decay0 * dh_run[i, j] + dh_c0[i, j]
                            dZ[bx, hx, c0, p_idx, n_idx] = T.Cast(st_ts, dh_run[i, j])
                            dZ[bx, hx, c1, p_idx, n_idx] = T.Cast(st_ts, dh_mid)
                            dh_run[i, j] = decay1 * dh_mid + dh_c1[i, j]
                    else:
                        for i, j in T.Parallel(BP_sp, BN_sp):
                            p_idx = pt * BP_sp + i
                            n_idx = nt * BN_sp + j
                            if (p_idx < P) & (n_idx < N_):
                                dh_mid = decay0 * dh_run[i, j] + dh_c0[i, j]
                                dZ[bx, hx, c0, p_idx, n_idx] = T.Cast(st_ts, dh_run[i, j])
                                dZ[bx, hx, c1, p_idx, n_idx] = T.Cast(st_ts, dh_mid)
                                dh_run[i, j] = decay1 * dh_mid + dh_c1[i, j]

            if NC_ODD == 1:
                decay0 = T.exp2(T.min(dA_cumsum[bx, hx, 0, L - 1], exp_cap) * log2e)
                if pn_sp_aligned:
                    for i, j in T.Parallel(BP_sp, BN_sp):
                        dh_c0[i, j] = dH_out[bx, hx, 0, pt * BP_sp + i, nt * BN_sp + j]
                else:
                    for i, j in T.Parallel(BP_sp, BN_sp):
                        p_idx = pt * BP_sp + i
                        n_idx = nt * BN_sp + j
                        if (p_idx < P) & (n_idx < N_):
                            dh_c0[i, j] = dH_out[bx, hx, 0, p_idx, n_idx]
                        else:
                            dh_c0[i, j] = 0.0
                if is_aliased:
                    T.sync_threads()
                if pn_sp_aligned:
                    for i, j in T.Parallel(BP_sp, BN_sp):
                        dZ[bx, hx, 0, pt * BP_sp + i, nt * BN_sp + j] = T.Cast(st_ts, dh_run[i, j])
                        dh_run[i, j] = decay0 * dh_run[i, j] + dh_c0[i, j]
                else:
                    for i, j in T.Parallel(BP_sp, BN_sp):
                        p_idx = pt * BP_sp + i
                        n_idx = nt * BN_sp + j
                        if (p_idx < P) & (n_idx < N_):
                            dZ[bx, hx, 0, p_idx, n_idx] = T.Cast(st_ts, dh_run[i, j])
                            dh_run[i, j] = decay0 * dh_run[i, j] + dh_c0[i, j]

            if pn_sp_aligned:
                for i, j in T.Parallel(BP_sp, BN_sp):
                    dH0[bx, hx, pt * BP_sp + i, nt * BN_sp + j] = dh_run[i, j]
            else:
                for i, j in T.Parallel(BP_sp, BN_sp):
                    p_idx = pt * BP_sp + i
                    n_idx = nt * BN_sp + j
                    if (p_idx < P) & (n_idx < N_):
                        dH0[bx, hx, p_idx, n_idx] = dh_run[i, j]

    return ssm2_bwd_state_passing


def make_chunk_bwd_db_dc_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    dtype,
    bc_out_dtype=None,
    state_dtype=None,
    has_segment_ids: bool = False,
    threads: int | None = None,
    smem_budget_bytes: int = 216 * 1024,
):
    """Build Chunked SSD Backward Stage 3a: Tensor-Core grouped ``dB_g``, ``dC_g``, ``ds1``, ``dS_inter``.

    Grid: ``(NC, G, B)``. Each CTA owns a disjoint ``(chunk, group, batch)``
    slice and exploits linearity across the ``repeat = H // G`` heads in a
    group:

    1. **Phase 1 (Grouped ``dCB_sum``):** Accumulates
       ``dCB_sum = sum_{r=0}^{repeat-1} (dY_r @ X_r^T) * M_r * dt_r`` in exact
       FP32 register fragments (reusing ``H_sh`` / ``C_sh`` so zero extra
       ``X_half_sh`` SMEM is needed when ``BP == BN``).
    2. **Phase 2 (Single-pass fused 2A+2B per ``nt`` when SMEM fits):**
       - Factors 1D ``decay_h_sh[l]`` OUT of ``dY @ PrevStates`` and 1D
         ``scale_b_sh[l]`` OUT of ``X @ dZ`` (128x fewer ``T.exp2`` calls and
         RAW 128-bit ``T.copy`` loads of ``dY`` and ``X``).
       - Keeps ``dC_g`` in FP32 registers and ``dBp_g`` in FP32 ``dB_g_sh`` so
         BOTH ``dC_inter`` and ``dB_inter`` run in ONE ``for r`` loop, reading
         ``PrevStates`` ONCE into ``H_f32_f`` and fusing ``dZ * H_f32_f`` in
         registers (eliminating the entire 2.15 GB redundant read of
         ``PrevStates`` at ``S=131K, H=64, P=64, N=128``!).
       - All 2D SMEM tiles allocated FIRST for strict 1024-byte SM100 TMA
         alignment; total SMEM at ``L=128, BP=64, BN=64, bf16`` is ``106.25 KB``
         (``108.75 KB`` seg) -> 2 full CTAs/SM on B300!

    Args:
        batch: Batch size ``B``.
        seq_len: Sequence length ``S``.
        num_heads: Number of heads ``H``.
        n_groups: Number of B/C groups ``G``.
        head_dim: Per-head feature dimension ``P`` (``>= 16``).
        ssm_state_size: SSM state size ``N`` (``>= 16``).
        chunk_size: Chunk length ``L``.
        dtype: Input activation dtype (float16 / bfloat16 / float32).
        bc_out_dtype: Output dtype for ``dBp_g`` and ``dC_g`` (defaults to
            ``float32``).
        has_segment_ids: When ``True``, accept ``SegIds (B, S)`` int32
            (computed once per group outside all head loops).
        threads: CUDA threads per CTA (defaults to 256 for ``L >= 128``, else 128).
        smem_budget_bytes: Active GPU per-CTA SMEM budget in bytes (default
            216 KB for Hopper/Blackwell).

    Returns:
        ``@T.prim_func`` with signature
        ``(X, Bp, C, Dt, dA_cumsum, PrevStates, dY, dZ[, SegIds], dBp_g, dC_g, ds1_out, dS_inter)``.
    """
    ts = _dtype_str(dtype)
    ts_bc = "float32" if bc_out_dtype is None else _dtype_str(bc_out_dtype)
    accum = "float32"
    st_ts = accum if state_dtype is None else _dtype_str(state_dtype)
    state_matches_ts = st_ts == ts
    B, S, H, G, P, N_ = batch, seq_len, num_heads, n_groups, head_dim, ssm_state_size
    L = int(chunk_size)
    NC = math.ceil(S / L)
    repeat = H // G
    BP, BN = _chunk_tile_dims(P, N_, ts)
    eff_threads = _chunk_threads(L, threads)
    num_pt = math.ceil(P / BP)
    num_nt = math.ceil(N_ / BN)
    single_pt = P <= BP
    elem_bytes = 4 if ts == "float32" else 2
    s_aligned = (S % L) == 0
    p_aligned = (P % BP) == 0
    n_aligned = (N_ % BN) == 0
    pn_aligned = p_aligned and n_aligned
    can_tcopy_p = ((P == BP) or (s_aligned and p_aligned)) and ((BP * elem_bytes) % 16 == 0)
    can_tcopy_n = ((N_ == BN) or (s_aligned and n_aligned)) and ((BN * elem_bytes) % 16 == 0)
    split_dcb = L >= 128
    LH = L // 2
    reuse_phase_acc = split_dcb and (LH == BN)
    reuse_h_as_xhalf = split_dcb and (LH == BP) and (BP == BN)
    reuse_c_as_x = (not split_dcb) and (BP == BN)
    extra_x_bytes = 0
    if split_dcb and not reuse_h_as_xhalf:
        extra_x_bytes = LH * BP * elem_bytes
    elif (not split_dcb) and (not reuse_c_as_x):
        extra_x_bytes = L * BP * elem_bytes
    fused_smem_bytes = (
        (L * L + L * BP + L * BN + BP * BN) * elem_bytes
        + extra_x_bytes
        + L * BN * 4
        + (6144 if has_segment_ids else 3072)
    )
    fuse_2ab = fused_smem_bytes <= min(112 * 1024, int(smem_budget_bytes))
    log2e = _LOG2E
    exp_cap = _EXP_CLAMP_MAX

    if has_segment_ids:

        @T.prim_func
        def ssm2_chunk_bwd_db_dc_seg(
            X: T.Tensor((B, S, H, P), ts),
            Bp: T.Tensor((B, S, G, N_), ts),
            C: T.Tensor((B, S, G, N_), ts),
            Dt: T.Tensor((B, S, H), accum),
            dA_cumsum: T.Tensor((B, H, NC, L), accum),
            PrevStates: T.Tensor((B, H, NC, P, N_), st_ts),
            dY: T.Tensor((B, S, H, P), ts),
            dZ: T.Tensor((B, H, NC, P, N_), st_ts),
            SegIds: T.Tensor((B, S), "int32"),
            dBp_g: T.Tensor((B, S, G, N_), ts_bc),
            dC_g: T.Tensor((B, S, G, N_), ts_bc),
            ds1_out: T.Tensor((B, H, NC, L), accum),
            dS_inter: T.Tensor((B, H, NC), accum),
        ):
            with T.Kernel(NC, G, B, threads=eff_threads) as (cx, gx, bx):
                tid = T.get_thread_binding(0)
                # Allocate ALL 2D tiles FIRST for strict 1024-byte SM100 TMA alignment
                dCB_sh = T.alloc_shared((L, L), ts)
                A_lp_sh = T.alloc_shared((L, BP), ts)
                C_sh = T.alloc_shared((L, BN), ts)
                H_sh = T.alloc_shared((BP, BN), ts)
                if split_dcb and (not reuse_h_as_xhalf):
                    X_half_sh = T.alloc_shared((LH, BP), ts)
                elif (not split_dcb) and (not reuse_c_as_x):
                    X_sh = T.alloc_shared((L, BP), ts)
                if fuse_2ab:
                    dB_g_sh = T.alloc_shared((L, BN), accum)

                dA_cs_sh = T.alloc_shared((L,), accum)
                dt_sh = T.alloc_shared((L,), accum)
                decay_h_sh = T.alloc_shared((L,), accum)
                scale_b_sh = T.alloc_shared((L,), accum)
                dS_row_sh = T.alloc_shared((BP,), accum)
                seg_sh = T.alloc_shared((L,), "int32")
                run_id_sh = T.alloc_shared((L,), "int32")
                valid_f_sh = T.alloc_shared((L,), accum)
                first_run_f_sh = T.alloc_shared((L,), accum)
                last_run_f_sh = T.alloc_shared((L,), accum)
                last_run_sh = T.alloc_shared((1,), "int32")

                dC_g_acc = T.alloc_fragment((L, BN), accum)
                dC_inter_f = T.alloc_fragment((L, BN), accum)
                if not reuse_phase_acc:
                    if split_dcb:
                        dCB_half_sum = T.alloc_fragment((L, LH), accum)
                        dYX_half = T.alloc_fragment((L, LH), accum)
                    else:
                        dCB_sum_acc = T.alloc_fragment((L, L), accum)
                        dYX_acc = T.alloc_fragment((L, L), accum)
                if fuse_2ab:
                    H_f32_f = T.alloc_fragment((BP, BN), accum)
                if (not fuse_2ab) or (not single_pt):
                    dS_acc_f = T.alloc_fragment((BP, BN), accum)
                if fuse_2ab and (not single_pt):
                    ds1_acc_f = T.alloc_fragment((L,), accum)
                ds1_row_f = T.alloc_fragment((L,), accum)
                dS_row_f = T.alloc_fragment((BP,), accum)
                _head_ref = T.alloc_fragment((1,), accum)
                _head_ref[0] = H

                dA_end = T.alloc_var("float32")
                dS_total = T.alloc_var("float32")
                dS_scaled = T.alloc_var("float32")
                cur_seg = T.alloc_var("int32")
                prev_seg = T.alloc_var("int32")
                cur_run = T.alloc_var("int32")
                chunk_seen = T.alloc_var("int32")
                last_run_v = T.alloc_var("int32")

                for l in T.Parallel(L):
                    t = cx * L + l
                    seg_sh[l] = T.if_then_else(t < S, T.Cast("int32", SegIds[bx, T.min(t, S - 1)]), -1)
                T.sync_threads()

                if tid == 0:
                    cur_run = 0
                    chunk_seen = 0
                    prev_seg = -1
                    for l in T.serial(L):
                        cur_seg = seg_sh[l]
                        if cur_seg >= 0:
                            if (chunk_seen != 0) & (cur_seg != prev_seg):
                                cur_run = cur_run + 1
                            chunk_seen = 1
                            prev_seg = cur_seg
                            valid_f_sh[l] = 1.0
                            first_run_f_sh[l] = T.if_then_else(cur_run == 0, 1.0, 0.0)
                        else:
                            prev_seg = -1
                            valid_f_sh[l] = 0.0
                            first_run_f_sh[l] = 0.0
                        run_id_sh[l] = cur_run
                    last_run_sh[0] = cur_run
                T.sync_threads()

                last_run_v = last_run_sh[0]
                for l in T.Parallel(L):
                    last_run_f_sh[l] = T.if_then_else(run_id_sh[l] == last_run_v, valid_f_sh[l], 0.0)
                T.sync_threads()

                # Phase 1: accumulate dCB_sum = sum_r (dY_r @ X_r^T) * M_r * dt_r in FP32 -> dCB_sh (L, L)
                if split_dcb:
                    # Left half: columns j in 0..LH-1
                    if reuse_phase_acc:
                        T.clear(dC_g_acc)
                    else:
                        T.clear(dCB_half_sum)
                    for r in T.serial(repeat):
                        hx = gx * repeat + r
                        for l in T.Parallel(L):
                            t = cx * L + l
                            dA_cs_sh[l] = dA_cumsum[bx, hx, cx, l]
                            dt_sh[l] = T.if_then_else((t < S) & (seg_sh[l] >= 0), Dt[bx, T.min(t, S - 1), hx], 0.0)
                        T.sync_threads()

                        if reuse_phase_acc:
                            T.clear(dC_inter_f)
                        else:
                            T.clear(dYX_half)
                        for pt in T.serial(num_pt):
                            if can_tcopy_p:
                                T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], A_lp_sh)
                                T.sync_threads()
                                for l, p in T.Parallel(L, BP):
                                    A_lp_sh[l, p] = T.Cast(ts, T.Cast(accum, A_lp_sh[l, p]) * valid_f_sh[l])
                            elif s_aligned and p_aligned:
                                for l, p in T.Parallel(L, BP):
                                    A_lp_sh[l, p] = T.Cast(
                                        ts,
                                        T.Cast(accum, dY[bx, cx * L + l, hx, pt * BP + p]) * valid_f_sh[l],
                                    )
                            else:
                                for l, p in T.Parallel(L, BP):
                                    t = cx * L + l
                                    p_idx = pt * BP + p
                                    if (t < S) & (p_idx < P):
                                        A_lp_sh[l, p] = T.Cast(
                                            ts,
                                            T.Cast(accum, dY[bx, t, hx, p_idx]) * valid_f_sh[l],
                                        )
                                    else:
                                        A_lp_sh[l, p] = T.Cast(ts, 0.0)
                            if reuse_h_as_xhalf:
                                if s_aligned and p_aligned:
                                    for j, p in T.Parallel(LH, BP):
                                        H_sh[j, p] = T.Cast(
                                            ts,
                                            T.Cast(accum, X[bx, cx * L + j, hx, pt * BP + p]) * valid_f_sh[j],
                                        )
                                else:
                                    for j, p in T.Parallel(LH, BP):
                                        t = cx * L + j
                                        p_idx = pt * BP + p
                                        if (t < S) & (p_idx < P):
                                            H_sh[j, p] = T.Cast(
                                                ts,
                                                T.Cast(accum, X[bx, t, hx, p_idx]) * valid_f_sh[j],
                                            )
                                        else:
                                            H_sh[j, p] = T.Cast(ts, 0.0)
                                T.sync_threads()
                                if reuse_phase_acc:
                                    T.gemm(A_lp_sh, H_sh, dC_inter_f, transpose_B=True)
                                else:
                                    T.gemm(A_lp_sh, H_sh, dYX_half, transpose_B=True)
                            else:
                                for j, p in T.Parallel(LH, BP):
                                    t = cx * L + j
                                    p_idx = pt * BP + p
                                    if (t < S) & (p_idx < P):
                                        X_half_sh[j, p] = T.Cast(
                                            ts,
                                            T.Cast(accum, X[bx, t, hx, p_idx]) * valid_f_sh[j],
                                        )
                                    else:
                                        X_half_sh[j, p] = T.Cast(ts, 0.0)
                                T.sync_threads()
                                if reuse_phase_acc:
                                    T.gemm(A_lp_sh, X_half_sh, dC_inter_f, transpose_B=True)
                                else:
                                    T.gemm(A_lp_sh, X_half_sh, dYX_half, transpose_B=True)
                            T.sync_threads()

                        for i, j in T.Parallel(L, LH):
                            if (i >= j) & (run_id_sh[i] == run_id_sh[j]):
                                decay = T.exp2(T.min(dA_cs_sh[i] - dA_cs_sh[j], exp_cap) * log2e)
                                scale_ij = decay * dt_sh[j] * valid_f_sh[i] * valid_f_sh[j]
                                if reuse_phase_acc:
                                    dC_g_acc[i, j] = dC_g_acc[i, j] + dC_inter_f[i, j] * scale_ij
                                else:
                                    dCB_half_sum[i, j] = dCB_half_sum[i, j] + dYX_half[i, j] * scale_ij
                        T.sync_threads()

                    for i, j in T.Parallel(L, LH):
                        if reuse_phase_acc:
                            dCB_sh[i, j] = T.Cast(ts, dC_g_acc[i, j])
                        else:
                            dCB_sh[i, j] = T.Cast(ts, dCB_half_sum[i, j])
                    T.sync_threads()

                    # Right half: columns j_col = LH + j in LH..L-1 (upper LH rows identically zero)
                    if reuse_phase_acc:
                        T.clear(dC_g_acc)
                    else:
                        T.clear(dCB_half_sum)
                    for r in T.serial(repeat):
                        hx = gx * repeat + r
                        for l in T.Parallel(L):
                            t = cx * L + l
                            dA_cs_sh[l] = dA_cumsum[bx, hx, cx, l]
                            dt_sh[l] = T.if_then_else((t < S) & (seg_sh[l] >= 0), Dt[bx, T.min(t, S - 1), hx], 0.0)
                        T.sync_threads()

                        if reuse_phase_acc:
                            T.clear(dC_inter_f)
                        else:
                            T.clear(dYX_half)
                        for pt in T.serial(num_pt):
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                p_idx = pt * BP + p
                                if (l >= LH) & (t < S) & (p_idx < P):
                                    A_lp_sh[l, p] = T.Cast(ts, T.Cast(accum, dY[bx, t, hx, p_idx]) * valid_f_sh[l])
                                else:
                                    A_lp_sh[l, p] = T.Cast(ts, 0.0)
                            if reuse_h_as_xhalf:
                                if s_aligned and p_aligned:
                                    for j, p in T.Parallel(LH, BP):
                                        j_col = LH + j
                                        H_sh[j, p] = T.Cast(
                                            ts,
                                            T.Cast(accum, X[bx, cx * L + j_col, hx, pt * BP + p]) * valid_f_sh[j_col],
                                        )
                                else:
                                    for j, p in T.Parallel(LH, BP):
                                        j_col = LH + j
                                        t = cx * L + j_col
                                        p_idx = pt * BP + p
                                        if (t < S) & (p_idx < P):
                                            H_sh[j, p] = T.Cast(
                                                ts,
                                                T.Cast(accum, X[bx, t, hx, p_idx]) * valid_f_sh[j_col],
                                            )
                                        else:
                                            H_sh[j, p] = T.Cast(ts, 0.0)
                                T.sync_threads()
                                if reuse_phase_acc:
                                    T.gemm(A_lp_sh, H_sh, dC_inter_f, transpose_B=True)
                                else:
                                    T.gemm(A_lp_sh, H_sh, dYX_half, transpose_B=True)
                            else:
                                for j, p in T.Parallel(LH, BP):
                                    j_col = LH + j
                                    t = cx * L + j_col
                                    p_idx = pt * BP + p
                                    if (t < S) & (p_idx < P):
                                        X_half_sh[j, p] = T.Cast(
                                            ts,
                                            T.Cast(accum, X[bx, t, hx, p_idx]) * valid_f_sh[j_col],
                                        )
                                    else:
                                        X_half_sh[j, p] = T.Cast(ts, 0.0)
                                T.sync_threads()
                                if reuse_phase_acc:
                                    T.gemm(A_lp_sh, X_half_sh, dC_inter_f, transpose_B=True)
                                else:
                                    T.gemm(A_lp_sh, X_half_sh, dYX_half, transpose_B=True)
                            T.sync_threads()

                        for i, j in T.Parallel(L, LH):
                            j_col = LH + j
                            if (i >= j_col) & (run_id_sh[i] == run_id_sh[j_col]):
                                decay = T.exp2(T.min(dA_cs_sh[i] - dA_cs_sh[j_col], exp_cap) * log2e)
                                scale_ij = decay * dt_sh[j_col] * valid_f_sh[i] * valid_f_sh[j_col]
                                if reuse_phase_acc:
                                    dC_g_acc[i, j] = dC_g_acc[i, j] + dC_inter_f[i, j] * scale_ij
                                else:
                                    dCB_half_sum[i, j] = dCB_half_sum[i, j] + dYX_half[i, j] * scale_ij
                        T.sync_threads()

                    for i, j in T.Parallel(L, LH):
                        if reuse_phase_acc:
                            dCB_sh[i, LH + j] = T.Cast(ts, dC_g_acc[i, j])
                        else:
                            dCB_sh[i, LH + j] = T.Cast(ts, dCB_half_sum[i, j])
                    T.sync_threads()
                else:
                    T.clear(dCB_sum_acc)
                    for r in T.serial(repeat):
                        hx = gx * repeat + r
                        for l in T.Parallel(L):
                            t = cx * L + l
                            dA_cs_sh[l] = dA_cumsum[bx, hx, cx, l]
                            dt_sh[l] = T.if_then_else((t < S) & (seg_sh[l] >= 0), Dt[bx, T.min(t, S - 1), hx], 0.0)
                        T.sync_threads()

                        T.clear(dYX_acc)
                        for pt in T.serial(num_pt):
                            if reuse_c_as_x:
                                if can_tcopy_p:
                                    T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], A_lp_sh)
                                    T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], C_sh)
                                    T.sync_threads()
                                    for l, p in T.Parallel(L, BP):
                                        v_f = valid_f_sh[l]
                                        A_lp_sh[l, p] = T.Cast(ts, T.Cast(accum, A_lp_sh[l, p]) * v_f)
                                        C_sh[l, p] = T.Cast(ts, T.Cast(accum, C_sh[l, p]) * v_f)
                                else:
                                    for l, p in T.Parallel(L, BP):
                                        t = cx * L + l
                                        p_idx = pt * BP + p
                                        if (t < S) & (p_idx < P):
                                            v_f = valid_f_sh[l]
                                            A_lp_sh[l, p] = T.Cast(ts, T.Cast(accum, dY[bx, t, hx, p_idx]) * v_f)
                                            C_sh[l, p] = T.Cast(ts, T.Cast(accum, X[bx, t, hx, p_idx]) * v_f)
                                        else:
                                            A_lp_sh[l, p] = T.Cast(ts, 0.0)
                                            C_sh[l, p] = T.Cast(ts, 0.0)
                                T.sync_threads()
                                T.gemm(A_lp_sh, C_sh, dYX_acc, transpose_B=True)
                            else:
                                for l, p in T.Parallel(L, BP):
                                    t = cx * L + l
                                    p_idx = pt * BP + p
                                    if (t < S) & (p_idx < P):
                                        v_f = valid_f_sh[l]
                                        A_lp_sh[l, p] = T.Cast(ts, T.Cast(accum, dY[bx, t, hx, p_idx]) * v_f)
                                        X_sh[l, p] = T.Cast(ts, T.Cast(accum, X[bx, t, hx, p_idx]) * v_f)
                                    else:
                                        A_lp_sh[l, p] = T.Cast(ts, 0.0)
                                        X_sh[l, p] = T.Cast(ts, 0.0)
                                T.sync_threads()
                                T.gemm(A_lp_sh, X_sh, dYX_acc, transpose_B=True)
                            T.sync_threads()

                        for i, j in T.Parallel(L, L):
                            if (i >= j) & (run_id_sh[i] == run_id_sh[j]):
                                decay = T.exp2(T.min(dA_cs_sh[i] - dA_cs_sh[j], exp_cap) * log2e)
                                dCB_sum_acc[i, j] = (
                                    dCB_sum_acc[i, j] + dYX_acc[i, j] * decay * dt_sh[j] * valid_f_sh[i] * valid_f_sh[j]
                                )
                        T.sync_threads()

                    for i, j in T.Parallel(L, L):
                        dCB_sh[i, j] = T.Cast(ts, dCB_sum_acc[i, j])
                    T.sync_threads()

                # Phase 2: outer nt (load B and C once per group), factored decay_h/scale_b,
                # fused single-pass 2A+2B reading PrevStates ONCE into H_f32_f when SMEM fits.
                for nt in T.serial(num_nt):
                    if can_tcopy_n:
                        T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                    elif s_aligned and n_aligned:
                        for l, n in T.Parallel(L, BN):
                            C_sh[l, n] = Bp[bx, cx * L + l, gx, nt * BN + n]
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            n_idx = nt * BN + n
                            if (t < S) & (n_idx < N_):
                                C_sh[l, n] = Bp[bx, t, gx, n_idx]
                            else:
                                C_sh[l, n] = T.Cast(ts, 0.0)
                    T.sync_threads()
                    T.clear(dC_g_acc)
                    T.gemm(dCB_sh, C_sh, dC_g_acc)
                    T.sync_threads()

                    if can_tcopy_n:
                        T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                    elif s_aligned and n_aligned:
                        for l, n in T.Parallel(L, BN):
                            C_sh[l, n] = C[bx, cx * L + l, gx, nt * BN + n]
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            n_idx = nt * BN + n
                            if (t < S) & (n_idx < N_):
                                C_sh[l, n] = C[bx, t, gx, n_idx]
                            else:
                                C_sh[l, n] = T.Cast(ts, 0.0)
                    T.sync_threads()

                    if fuse_2ab:
                        T.clear(dC_inter_f)
                        T.gemm(dCB_sh, C_sh, dC_inter_f, transpose_A=True)
                        for l, n in T.Parallel(L, BN):
                            dB_g_sh[l, n] = dC_inter_f[l, n]
                        T.sync_threads()

                        for r in T.serial(repeat):
                            hx = gx * repeat + r
                            for l in T.Parallel(L):
                                t = cx * L + l
                                dA_cs_sh[l] = dA_cumsum[bx, hx, cx, l]
                                dt_sh[l] = T.if_then_else((t < S) & (seg_sh[l] >= 0), Dt[bx, T.min(t, S - 1), hx], 0.0)
                            T.sync_threads()
                            dA_end = dA_cs_sh[L - 1]
                            for l in T.Parallel(L):
                                decay_h_sh[l] = T.exp2(T.min(dA_cs_sh[l], exp_cap) * log2e) * first_run_f_sh[l]
                                scale_b_sh[l] = (
                                    dt_sh[l] * T.exp2(T.min(dA_end - dA_cs_sh[l], exp_cap) * log2e) * last_run_f_sh[l]
                                )
                            T.sync_threads()

                            if not single_pt:
                                T.clear(dS_acc_f)
                                T.clear(ds1_acc_f)
                            for pt in T.serial(num_pt):
                                # Read PrevStates ONCE into H_f32_f & H_sh
                                if pn_aligned:
                                    for p, n in T.Parallel(BP, BN):
                                        if state_matches_ts:
                                            h_raw = PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n]
                                            H_sh[p, n] = h_raw
                                            H_f32_f[p, n] = T.Cast(accum, h_raw)
                                        else:
                                            h_v = PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n]
                                            H_f32_f[p, n] = h_v
                                            H_sh[p, n] = T.Cast(ts, h_v)
                                else:
                                    for p, n in T.Parallel(BP, BN):
                                        p_idx = pt * BP + p
                                        n_idx = nt * BN + n
                                        if (p_idx < P) & (n_idx < N_):
                                            if state_matches_ts:
                                                h_raw = PrevStates[bx, hx, cx, p_idx, n_idx]
                                                H_sh[p, n] = h_raw
                                                H_f32_f[p, n] = T.Cast(accum, h_raw)
                                            else:
                                                h_v = PrevStates[bx, hx, cx, p_idx, n_idx]
                                                H_f32_f[p, n] = h_v
                                                H_sh[p, n] = T.Cast(ts, h_v)
                                        else:
                                            H_f32_f[p, n] = 0.0
                                            H_sh[p, n] = T.Cast(ts, 0.0)
                                if can_tcopy_p:
                                    T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], A_lp_sh)
                                elif s_aligned and p_aligned:
                                    for l, p in T.Parallel(L, BP):
                                        A_lp_sh[l, p] = dY[bx, cx * L + l, hx, pt * BP + p]
                                else:
                                    for l, p in T.Parallel(L, BP):
                                        t = cx * L + l
                                        p_idx = pt * BP + p
                                        if (t < S) & (p_idx < P):
                                            A_lp_sh[l, p] = dY[bx, t, hx, p_idx]
                                        else:
                                            A_lp_sh[l, p] = T.Cast(ts, 0.0)
                                T.sync_threads()
                                T.clear(dC_inter_f)
                                T.gemm(A_lp_sh, H_sh, dC_inter_f)
                                T.sync_threads()

                                for l, n in T.Parallel(L, BN):
                                    dc_v = dC_inter_f[l, n] * decay_h_sh[l]
                                    dC_g_acc[l, n] = dC_g_acc[l, n] + dc_v
                                    dC_inter_f[l, n] = dc_v * T.Cast(accum, C_sh[l, n])
                                T.reduce_sum(dC_inter_f, ds1_row_f, dim=1, clear=True)
                                if single_pt:
                                    for l in T.Parallel(L):
                                        dt_sh[l] = ds1_row_f[l]
                                else:
                                    for l in T.Parallel(L):
                                        ds1_acc_f[l] = ds1_acc_f[l] + ds1_row_f[l]

                                # Read dZ & fuse dZ * H_f32_f in registers (ZERO PrevStates reload!)
                                if pn_aligned:
                                    for p, n in T.Parallel(BP, BN):
                                        if state_matches_ts:
                                            dz_raw = dZ[bx, hx, cx, pt * BP + p, nt * BN + n]
                                            H_sh[p, n] = dz_raw
                                            dz_v = T.Cast(accum, dz_raw)
                                        else:
                                            dz_v = dZ[bx, hx, cx, pt * BP + p, nt * BN + n]
                                            H_sh[p, n] = T.Cast(ts, dz_v)
                                        if single_pt:
                                            H_f32_f[p, n] = dz_v * H_f32_f[p, n]
                                        else:
                                            dS_acc_f[p, n] = dS_acc_f[p, n] + dz_v * H_f32_f[p, n]
                                else:
                                    for p, n in T.Parallel(BP, BN):
                                        p_idx = pt * BP + p
                                        n_idx = nt * BN + n
                                        if (p_idx < P) & (n_idx < N_):
                                            if state_matches_ts:
                                                dz_raw = dZ[bx, hx, cx, p_idx, n_idx]
                                                H_sh[p, n] = dz_raw
                                                dz_v = T.Cast(accum, dz_raw)
                                            else:
                                                dz_v = dZ[bx, hx, cx, p_idx, n_idx]
                                                H_sh[p, n] = T.Cast(ts, dz_v)
                                            if single_pt:
                                                H_f32_f[p, n] = dz_v * H_f32_f[p, n]
                                            else:
                                                dS_acc_f[p, n] = dS_acc_f[p, n] + dz_v * H_f32_f[p, n]
                                        else:
                                            H_sh[p, n] = T.Cast(ts, 0.0)
                                            if single_pt:
                                                H_f32_f[p, n] = 0.0
                                if can_tcopy_p:
                                    T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], A_lp_sh)
                                elif s_aligned and p_aligned:
                                    for l, p in T.Parallel(L, BP):
                                        A_lp_sh[l, p] = X[bx, cx * L + l, hx, pt * BP + p]
                                else:
                                    for l, p in T.Parallel(L, BP):
                                        t = cx * L + l
                                        p_idx = pt * BP + p
                                        if (t < S) & (p_idx < P):
                                            A_lp_sh[l, p] = X[bx, t, hx, p_idx]
                                        else:
                                            A_lp_sh[l, p] = T.Cast(ts, 0.0)
                                T.sync_threads()
                                T.clear(dC_inter_f)
                                T.gemm(A_lp_sh, H_sh, dC_inter_f)
                                T.sync_threads()

                                for l, n in T.Parallel(L, BN):
                                    dB_g_sh[l, n] = dB_g_sh[l, n] + dC_inter_f[l, n] * scale_b_sh[l]
                                T.sync_threads()

                            if not single_pt:
                                for l in T.Parallel(L):
                                    dt_sh[l] = ds1_acc_f[l]
                                T.sync_threads()
                            for l_r in T.serial(T.ceildiv(L, eff_threads)):
                                l_idx = l_r * eff_threads + tid
                                if l_idx < L:
                                    if num_nt == 1:
                                        ds1_out[bx, hx, cx, l_idx] = dt_sh[l_idx]
                                    else:
                                        if nt == 0:
                                            ds1_out[bx, hx, cx, l_idx] = dt_sh[l_idx]
                                        else:
                                            ds1_out[bx, hx, cx, l_idx] = ds1_out[bx, hx, cx, l_idx] + dt_sh[l_idx]

                            if single_pt:
                                T.reduce_sum(H_f32_f, dS_row_f, dim=1, clear=True)
                            else:
                                T.reduce_sum(dS_acc_f, dS_row_f, dim=1, clear=True)
                            for p in T.Parallel(BP):
                                dS_row_sh[p] = dS_row_f[p]
                            T.sync_threads()
                            if tid == 0:
                                dS_total = 0.0
                                for p_i in T.serial(BP):
                                    dS_total = dS_total + dS_row_sh[p_i]
                                pass_thru_f = T.if_then_else(last_run_v == 0, 1.0, 0.0)
                                dS_scaled = dS_total * T.exp2(T.min(dA_end, exp_cap) * log2e) * pass_thru_f
                                if num_nt == 1:
                                    dS_inter[bx, hx, cx] = dS_scaled
                                else:
                                    if nt == 0:
                                        dS_inter[bx, hx, cx] = dS_scaled
                                    else:
                                        dS_inter[bx, hx, cx] = dS_inter[bx, hx, cx] + dS_scaled
                            T.sync_threads()

                        if s_aligned and n_aligned:
                            for l, n in T.Parallel(L, BN):
                                dC_g[bx, cx * L + l, gx, nt * BN + n] = T.Cast(ts_bc, dC_g_acc[l, n])
                                dBp_g[bx, cx * L + l, gx, nt * BN + n] = T.Cast(ts_bc, dB_g_sh[l, n])
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                n_idx = nt * BN + n
                                if (t < S) & (n_idx < N_):
                                    dC_g[bx, t, gx, n_idx] = T.Cast(ts_bc, dC_g_acc[l, n])
                                    dBp_g[bx, t, gx, n_idx] = T.Cast(ts_bc, dB_g_sh[l, n])
                        T.sync_threads()
                    else:
                        # Low-SMEM fallback (e.g. 96 KB SMEM GPUs): separate Loop 2A & Loop 2B
                        for r in T.serial(repeat):
                            hx = gx * repeat + r
                            for l in T.Parallel(L):
                                decay_h_sh[l] = (
                                    T.exp2(T.min(dA_cumsum[bx, hx, cx, l], exp_cap) * log2e) * first_run_f_sh[l]
                                )
                            T.sync_threads()

                            T.clear(dC_inter_f)
                            for pt in T.serial(num_pt):
                                if can_tcopy_p:
                                    T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], A_lp_sh)
                                elif s_aligned and p_aligned:
                                    for l, p in T.Parallel(L, BP):
                                        A_lp_sh[l, p] = dY[bx, cx * L + l, hx, pt * BP + p]
                                else:
                                    for l, p in T.Parallel(L, BP):
                                        t = cx * L + l
                                        p_idx = pt * BP + p
                                        if (t < S) & (p_idx < P):
                                            A_lp_sh[l, p] = dY[bx, t, hx, p_idx]
                                        else:
                                            A_lp_sh[l, p] = T.Cast(ts, 0.0)
                                if pn_aligned:
                                    for p, n in T.Parallel(BP, BN):
                                        if state_matches_ts:
                                            H_sh[p, n] = PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n]
                                        else:
                                            H_sh[p, n] = T.Cast(ts, PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n])
                                else:
                                    for p, n in T.Parallel(BP, BN):
                                        p_idx = pt * BP + p
                                        n_idx = nt * BN + n
                                        if (p_idx < P) & (n_idx < N_):
                                            if state_matches_ts:
                                                H_sh[p, n] = PrevStates[bx, hx, cx, p_idx, n_idx]
                                            else:
                                                H_sh[p, n] = T.Cast(ts, PrevStates[bx, hx, cx, p_idx, n_idx])
                                        else:
                                            H_sh[p, n] = T.Cast(ts, 0.0)
                                T.sync_threads()
                                T.gemm(A_lp_sh, H_sh, dC_inter_f)
                                T.sync_threads()

                            for l, n in T.Parallel(L, BN):
                                dc_v = dC_inter_f[l, n] * decay_h_sh[l]
                                dC_g_acc[l, n] = dC_g_acc[l, n] + dc_v
                                dC_inter_f[l, n] = dc_v * T.Cast(accum, C_sh[l, n])
                            T.reduce_sum(dC_inter_f, ds1_row_f, dim=1, clear=True)
                            for l in T.Parallel(L):
                                dt_sh[l] = ds1_row_f[l]
                            T.sync_threads()
                            for l_r in T.serial(T.ceildiv(L, eff_threads)):
                                l_idx = l_r * eff_threads + tid
                                if l_idx < L:
                                    if num_nt == 1:
                                        ds1_out[bx, hx, cx, l_idx] = dt_sh[l_idx]
                                    else:
                                        if nt == 0:
                                            ds1_out[bx, hx, cx, l_idx] = dt_sh[l_idx]
                                        else:
                                            ds1_out[bx, hx, cx, l_idx] = ds1_out[bx, hx, cx, l_idx] + dt_sh[l_idx]
                            T.sync_threads()

                        if s_aligned and n_aligned:
                            for l, n in T.Parallel(L, BN):
                                dC_g[bx, cx * L + l, gx, nt * BN + n] = T.Cast(ts_bc, dC_g_acc[l, n])
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                n_idx = nt * BN + n
                                if (t < S) & (n_idx < N_):
                                    dC_g[bx, t, gx, n_idx] = T.Cast(ts_bc, dC_g_acc[l, n])

                        T.clear(dC_g_acc)
                        T.gemm(dCB_sh, C_sh, dC_g_acc, transpose_A=True)
                        T.sync_threads()

                        for r in T.serial(repeat):
                            hx = gx * repeat + r
                            for l in T.Parallel(L):
                                t = cx * L + l
                                dA_cs_sh[l] = dA_cumsum[bx, hx, cx, l]
                                dt_sh[l] = T.if_then_else((t < S) & (seg_sh[l] >= 0), Dt[bx, T.min(t, S - 1), hx], 0.0)
                            T.sync_threads()
                            dA_end = dA_cs_sh[L - 1]
                            for l in T.Parallel(L):
                                scale_b_sh[l] = (
                                    dt_sh[l] * T.exp2(T.min(dA_end - dA_cs_sh[l], exp_cap) * log2e) * last_run_f_sh[l]
                                )
                            T.sync_threads()

                            T.clear(dS_acc_f)
                            T.clear(dC_inter_f)
                            for pt in T.serial(num_pt):
                                if can_tcopy_p:
                                    T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], A_lp_sh)
                                elif s_aligned and p_aligned:
                                    for l, p in T.Parallel(L, BP):
                                        A_lp_sh[l, p] = X[bx, cx * L + l, hx, pt * BP + p]
                                else:
                                    for l, p in T.Parallel(L, BP):
                                        t = cx * L + l
                                        p_idx = pt * BP + p
                                        if (t < S) & (p_idx < P):
                                            A_lp_sh[l, p] = X[bx, t, hx, p_idx]
                                        else:
                                            A_lp_sh[l, p] = T.Cast(ts, 0.0)
                                if pn_aligned:
                                    for p, n in T.Parallel(BP, BN):
                                        if state_matches_ts:
                                            dz_raw = dZ[bx, hx, cx, pt * BP + p, nt * BN + n]
                                            H_sh[p, n] = dz_raw
                                            dS_acc_f[p, n] = dS_acc_f[p, n] + T.Cast(accum, dz_raw) * T.Cast(
                                                accum, PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n]
                                            )
                                        else:
                                            dz_v = dZ[bx, hx, cx, pt * BP + p, nt * BN + n]
                                            H_sh[p, n] = T.Cast(ts, dz_v)
                                            dS_acc_f[p, n] = (
                                                dS_acc_f[p, n] + dz_v * PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n]
                                            )
                                else:
                                    for p, n in T.Parallel(BP, BN):
                                        p_idx = pt * BP + p
                                        n_idx = nt * BN + n
                                        if (p_idx < P) & (n_idx < N_):
                                            if state_matches_ts:
                                                dz_raw = dZ[bx, hx, cx, p_idx, n_idx]
                                                H_sh[p, n] = dz_raw
                                                dS_acc_f[p, n] = dS_acc_f[p, n] + T.Cast(accum, dz_raw) * T.Cast(
                                                    accum, PrevStates[bx, hx, cx, p_idx, n_idx]
                                                )
                                            else:
                                                dz_v = dZ[bx, hx, cx, p_idx, n_idx]
                                                H_sh[p, n] = T.Cast(ts, dz_v)
                                                dS_acc_f[p, n] = (
                                                    dS_acc_f[p, n] + dz_v * PrevStates[bx, hx, cx, p_idx, n_idx]
                                                )
                                        else:
                                            H_sh[p, n] = T.Cast(ts, 0.0)
                                T.sync_threads()
                                T.gemm(A_lp_sh, H_sh, dC_inter_f)
                                T.sync_threads()

                            for l, n in T.Parallel(L, BN):
                                dC_g_acc[l, n] = dC_g_acc[l, n] + dC_inter_f[l, n] * scale_b_sh[l]

                            T.reduce_sum(dS_acc_f, dS_row_f, dim=1, clear=True)
                            for p in T.Parallel(BP):
                                dS_row_sh[p] = dS_row_f[p]
                            T.sync_threads()
                            if tid == 0:
                                dS_total = 0.0
                                for p_i in T.serial(BP):
                                    dS_total = dS_total + dS_row_sh[p_i]
                                pass_thru_f = T.if_then_else(last_run_v == 0, 1.0, 0.0)
                                dS_scaled = dS_total * T.exp2(T.min(dA_end, exp_cap) * log2e) * pass_thru_f
                                if num_nt == 1:
                                    dS_inter[bx, hx, cx] = dS_scaled
                                else:
                                    if nt == 0:
                                        dS_inter[bx, hx, cx] = dS_scaled
                                    else:
                                        dS_inter[bx, hx, cx] = dS_inter[bx, hx, cx] + dS_scaled
                            T.sync_threads()

                        if s_aligned and n_aligned:
                            for l, n in T.Parallel(L, BN):
                                dBp_g[bx, cx * L + l, gx, nt * BN + n] = T.Cast(ts_bc, dC_g_acc[l, n])
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                n_idx = nt * BN + n
                                if (t < S) & (n_idx < N_):
                                    dBp_g[bx, t, gx, n_idx] = T.Cast(ts_bc, dC_g_acc[l, n])
                        T.sync_threads()

        return ssm2_chunk_bwd_db_dc_seg

    @T.prim_func
    def ssm2_chunk_bwd_db_dc(
        X: T.Tensor((B, S, H, P), ts),
        Bp: T.Tensor((B, S, G, N_), ts),
        C: T.Tensor((B, S, G, N_), ts),
        Dt: T.Tensor((B, S, H), accum),
        dA_cumsum: T.Tensor((B, H, NC, L), accum),
        PrevStates: T.Tensor((B, H, NC, P, N_), st_ts),
        dY: T.Tensor((B, S, H, P), ts),
        dZ: T.Tensor((B, H, NC, P, N_), st_ts),
        dBp_g: T.Tensor((B, S, G, N_), ts_bc),
        dC_g: T.Tensor((B, S, G, N_), ts_bc),
        ds1_out: T.Tensor((B, H, NC, L), accum),
        dS_inter: T.Tensor((B, H, NC), accum),
    ):
        with T.Kernel(NC, G, B, threads=eff_threads) as (cx, gx, bx):
            tid = T.get_thread_binding(0)
            # Allocate ALL 2D tiles FIRST for strict 1024-byte SM100 TMA alignment
            dCB_sh = T.alloc_shared((L, L), ts)
            A_lp_sh = T.alloc_shared((L, BP), ts)
            C_sh = T.alloc_shared((L, BN), ts)
            H_sh = T.alloc_shared((BP, BN), ts)
            if split_dcb and (not reuse_h_as_xhalf):
                X_half_sh = T.alloc_shared((LH, BP), ts)
            elif (not split_dcb) and (not reuse_c_as_x):
                X_sh = T.alloc_shared((L, BP), ts)
            if fuse_2ab:
                dB_g_sh = T.alloc_shared((L, BN), accum)

            dA_cs_sh = T.alloc_shared((L,), accum)
            dt_sh = T.alloc_shared((L,), accum)
            decay_h_sh = T.alloc_shared((L,), accum)
            scale_b_sh = T.alloc_shared((L,), accum)
            dS_row_sh = T.alloc_shared((BP,), accum)

            dC_g_acc = T.alloc_fragment((L, BN), accum)
            dC_inter_f = T.alloc_fragment((L, BN), accum)
            if not reuse_phase_acc:
                if split_dcb:
                    dCB_half_sum = T.alloc_fragment((L, LH), accum)
                    dYX_half = T.alloc_fragment((L, LH), accum)
                else:
                    dCB_sum_acc = T.alloc_fragment((L, L), accum)
                    dYX_acc = T.alloc_fragment((L, L), accum)
            if fuse_2ab:
                H_f32_f = T.alloc_fragment((BP, BN), accum)
            if (not fuse_2ab) or (not single_pt):
                dS_acc_f = T.alloc_fragment((BP, BN), accum)
            if fuse_2ab and (not single_pt):
                ds1_acc_f = T.alloc_fragment((L,), accum)
            ds1_row_f = T.alloc_fragment((L,), accum)
            dS_row_f = T.alloc_fragment((BP,), accum)
            _head_ref = T.alloc_fragment((1,), accum)
            _head_ref[0] = H

            dA_end = T.alloc_var("float32")
            dS_total = T.alloc_var("float32")
            dS_scaled = T.alloc_var("float32")

            # Phase 1: accumulate dCB_sum = sum_r (dY_r @ X_r^T) * M_r * dt_r in FP32 -> dCB_sh (L, L)
            if split_dcb:
                # Left half: columns j in 0..LH-1
                if reuse_phase_acc:
                    T.clear(dC_g_acc)
                else:
                    T.clear(dCB_half_sum)
                for r in T.serial(repeat):
                    hx = gx * repeat + r
                    for l in T.Parallel(L):
                        t = cx * L + l
                        dA_cs_sh[l] = dA_cumsum[bx, hx, cx, l]
                        dt_sh[l] = T.if_then_else(t < S, Dt[bx, T.min(t, S - 1), hx], 0.0)
                    T.sync_threads()

                    if reuse_phase_acc:
                        T.clear(dC_inter_f)
                    else:
                        T.clear(dYX_half)
                    for pt in T.serial(num_pt):
                        if can_tcopy_p:
                            T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], A_lp_sh)
                        elif s_aligned and p_aligned:
                            for l, p in T.Parallel(L, BP):
                                A_lp_sh[l, p] = dY[bx, cx * L + l, hx, pt * BP + p]
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                p_idx = pt * BP + p
                                if (t < S) & (p_idx < P):
                                    A_lp_sh[l, p] = dY[bx, t, hx, p_idx]
                                else:
                                    A_lp_sh[l, p] = T.Cast(ts, 0.0)
                        if reuse_h_as_xhalf:
                            if can_tcopy_p and s_aligned:
                                T.copy(X[bx, cx * L : cx * L + LH, hx, pt * BP : (pt + 1) * BP], H_sh)
                            elif s_aligned and p_aligned:
                                for j, p in T.Parallel(LH, BP):
                                    H_sh[j, p] = X[bx, cx * L + j, hx, pt * BP + p]
                            else:
                                for j, p in T.Parallel(LH, BP):
                                    t = cx * L + j
                                    p_idx = pt * BP + p
                                    if (t < S) & (p_idx < P):
                                        H_sh[j, p] = X[bx, t, hx, p_idx]
                                    else:
                                        H_sh[j, p] = T.Cast(ts, 0.0)
                            T.sync_threads()
                            if reuse_phase_acc:
                                T.gemm(A_lp_sh, H_sh, dC_inter_f, transpose_B=True)
                            else:
                                T.gemm(A_lp_sh, H_sh, dYX_half, transpose_B=True)
                        else:
                            for j, p in T.Parallel(LH, BP):
                                t = cx * L + j
                                p_idx = pt * BP + p
                                if (t < S) & (p_idx < P):
                                    X_half_sh[j, p] = X[bx, t, hx, p_idx]
                                else:
                                    X_half_sh[j, p] = T.Cast(ts, 0.0)
                            T.sync_threads()
                            if reuse_phase_acc:
                                T.gemm(A_lp_sh, X_half_sh, dC_inter_f, transpose_B=True)
                            else:
                                T.gemm(A_lp_sh, X_half_sh, dYX_half, transpose_B=True)
                        T.sync_threads()

                    for i, j in T.Parallel(L, LH):
                        if i >= j:
                            decay = T.exp2(T.min(dA_cs_sh[i] - dA_cs_sh[j], exp_cap) * log2e)
                            if reuse_phase_acc:
                                dC_g_acc[i, j] = dC_g_acc[i, j] + dC_inter_f[i, j] * decay * dt_sh[j]
                            else:
                                dCB_half_sum[i, j] = dCB_half_sum[i, j] + dYX_half[i, j] * decay * dt_sh[j]
                    T.sync_threads()

                for i, j in T.Parallel(L, LH):
                    if reuse_phase_acc:
                        dCB_sh[i, j] = T.Cast(ts, dC_g_acc[i, j])
                    else:
                        dCB_sh[i, j] = T.Cast(ts, dCB_half_sum[i, j])
                T.sync_threads()

                # Right half: columns j_col = LH + j in LH..L-1 (upper LH rows identically zero)
                if reuse_phase_acc:
                    T.clear(dC_g_acc)
                else:
                    T.clear(dCB_half_sum)
                for r in T.serial(repeat):
                    hx = gx * repeat + r
                    for l in T.Parallel(L):
                        t = cx * L + l
                        dA_cs_sh[l] = dA_cumsum[bx, hx, cx, l]
                        dt_sh[l] = T.if_then_else(t < S, Dt[bx, T.min(t, S - 1), hx], 0.0)
                    T.sync_threads()

                    if reuse_phase_acc:
                        T.clear(dC_inter_f)
                    else:
                        T.clear(dYX_half)
                    for pt in T.serial(num_pt):
                        if s_aligned and p_aligned:
                            for l, p in T.Parallel(L, BP):
                                if l >= LH:
                                    A_lp_sh[l, p] = dY[bx, cx * L + l, hx, pt * BP + p]
                                else:
                                    A_lp_sh[l, p] = T.Cast(ts, 0.0)
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                p_idx = pt * BP + p
                                if (l >= LH) & (t < S) & (p_idx < P):
                                    A_lp_sh[l, p] = dY[bx, t, hx, p_idx]
                                else:
                                    A_lp_sh[l, p] = T.Cast(ts, 0.0)
                        if reuse_h_as_xhalf:
                            if can_tcopy_p and s_aligned:
                                T.copy(X[bx, cx * L + LH : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], H_sh)
                            elif s_aligned and p_aligned:
                                for j, p in T.Parallel(LH, BP):
                                    H_sh[j, p] = X[bx, cx * L + LH + j, hx, pt * BP + p]
                            else:
                                for j, p in T.Parallel(LH, BP):
                                    t = cx * L + LH + j
                                    p_idx = pt * BP + p
                                    if (t < S) & (p_idx < P):
                                        H_sh[j, p] = X[bx, t, hx, p_idx]
                                    else:
                                        H_sh[j, p] = T.Cast(ts, 0.0)
                            T.sync_threads()
                            if reuse_phase_acc:
                                T.gemm(A_lp_sh, H_sh, dC_inter_f, transpose_B=True)
                            else:
                                T.gemm(A_lp_sh, H_sh, dYX_half, transpose_B=True)
                        else:
                            for j, p in T.Parallel(LH, BP):
                                t = cx * L + LH + j
                                p_idx = pt * BP + p
                                if (t < S) & (p_idx < P):
                                    X_half_sh[j, p] = X[bx, t, hx, p_idx]
                                else:
                                    X_half_sh[j, p] = T.Cast(ts, 0.0)
                            T.sync_threads()
                            if reuse_phase_acc:
                                T.gemm(A_lp_sh, X_half_sh, dC_inter_f, transpose_B=True)
                            else:
                                T.gemm(A_lp_sh, X_half_sh, dYX_half, transpose_B=True)
                        T.sync_threads()

                    for i, j in T.Parallel(L, LH):
                        j_col = LH + j
                        if i >= j_col:
                            decay = T.exp2(T.min(dA_cs_sh[i] - dA_cs_sh[j_col], exp_cap) * log2e)
                            if reuse_phase_acc:
                                dC_g_acc[i, j] = dC_g_acc[i, j] + dC_inter_f[i, j] * decay * dt_sh[j_col]
                            else:
                                dCB_half_sum[i, j] = dCB_half_sum[i, j] + dYX_half[i, j] * decay * dt_sh[j_col]
                    T.sync_threads()

                for i, j in T.Parallel(L, LH):
                    if reuse_phase_acc:
                        dCB_sh[i, LH + j] = T.Cast(ts, dC_g_acc[i, j])
                    else:
                        dCB_sh[i, LH + j] = T.Cast(ts, dCB_half_sum[i, j])
                T.sync_threads()
            else:
                T.clear(dCB_sum_acc)
                for r in T.serial(repeat):
                    hx = gx * repeat + r
                    for l in T.Parallel(L):
                        t = cx * L + l
                        dA_cs_sh[l] = dA_cumsum[bx, hx, cx, l]
                        dt_sh[l] = T.if_then_else(t < S, Dt[bx, T.min(t, S - 1), hx], 0.0)
                    T.sync_threads()

                    T.clear(dYX_acc)
                    for pt in T.serial(num_pt):
                        if reuse_c_as_x:
                            if can_tcopy_p:
                                T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], A_lp_sh)
                                T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], C_sh)
                            elif s_aligned and p_aligned:
                                for l, p in T.Parallel(L, BP):
                                    A_lp_sh[l, p] = dY[bx, cx * L + l, hx, pt * BP + p]
                                    C_sh[l, p] = X[bx, cx * L + l, hx, pt * BP + p]
                            else:
                                for l, p in T.Parallel(L, BP):
                                    t = cx * L + l
                                    p_idx = pt * BP + p
                                    if (t < S) & (p_idx < P):
                                        A_lp_sh[l, p] = dY[bx, t, hx, p_idx]
                                        C_sh[l, p] = X[bx, t, hx, p_idx]
                                    else:
                                        A_lp_sh[l, p] = T.Cast(ts, 0.0)
                                        C_sh[l, p] = T.Cast(ts, 0.0)
                            T.sync_threads()
                            T.gemm(A_lp_sh, C_sh, dYX_acc, transpose_B=True)
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                p_idx = pt * BP + p
                                if (t < S) & (p_idx < P):
                                    A_lp_sh[l, p] = dY[bx, t, hx, p_idx]
                                    X_sh[l, p] = X[bx, t, hx, p_idx]
                                else:
                                    A_lp_sh[l, p] = T.Cast(ts, 0.0)
                                    X_sh[l, p] = T.Cast(ts, 0.0)
                            T.sync_threads()
                            T.gemm(A_lp_sh, X_sh, dYX_acc, transpose_B=True)
                        T.sync_threads()

                    for i, j in T.Parallel(L, L):
                        if i >= j:
                            decay = T.exp2(T.min(dA_cs_sh[i] - dA_cs_sh[j], exp_cap) * log2e)
                            dCB_sum_acc[i, j] = dCB_sum_acc[i, j] + dYX_acc[i, j] * decay * dt_sh[j]
                    T.sync_threads()

                for i, j in T.Parallel(L, L):
                    dCB_sh[i, j] = T.Cast(ts, dCB_sum_acc[i, j])
                T.sync_threads()

            # Phase 2: outer nt (load B and C once per group), factored decay_h/scale_b,
            # fused single-pass 2A+2B reading PrevStates ONCE into H_f32_f when SMEM fits.
            for nt in T.serial(num_nt):
                if can_tcopy_n:
                    T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                elif s_aligned and n_aligned:
                    for l, n in T.Parallel(L, BN):
                        C_sh[l, n] = Bp[bx, cx * L + l, gx, nt * BN + n]
                else:
                    for l, n in T.Parallel(L, BN):
                        t = cx * L + l
                        n_idx = nt * BN + n
                        if (t < S) & (n_idx < N_):
                            C_sh[l, n] = Bp[bx, t, gx, n_idx]
                        else:
                            C_sh[l, n] = T.Cast(ts, 0.0)
                T.sync_threads()
                T.clear(dC_g_acc)
                T.gemm(dCB_sh, C_sh, dC_g_acc)
                T.sync_threads()

                if can_tcopy_n:
                    T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                elif s_aligned and n_aligned:
                    for l, n in T.Parallel(L, BN):
                        C_sh[l, n] = C[bx, cx * L + l, gx, nt * BN + n]
                else:
                    for l, n in T.Parallel(L, BN):
                        t = cx * L + l
                        n_idx = nt * BN + n
                        if (t < S) & (n_idx < N_):
                            C_sh[l, n] = C[bx, t, gx, n_idx]
                        else:
                            C_sh[l, n] = T.Cast(ts, 0.0)
                T.sync_threads()

                if fuse_2ab:
                    T.clear(dC_inter_f)
                    T.gemm(dCB_sh, C_sh, dC_inter_f, transpose_A=True)
                    for l, n in T.Parallel(L, BN):
                        dB_g_sh[l, n] = dC_inter_f[l, n]
                    T.sync_threads()

                    for r in T.serial(repeat):
                        hx = gx * repeat + r
                        for l in T.Parallel(L):
                            t = cx * L + l
                            dA_cs_sh[l] = dA_cumsum[bx, hx, cx, l]
                            dt_sh[l] = T.if_then_else(t < S, Dt[bx, T.min(t, S - 1), hx], 0.0)
                        T.sync_threads()
                        dA_end = dA_cs_sh[L - 1]
                        for l in T.Parallel(L):
                            decay_h_sh[l] = T.exp2(T.min(dA_cs_sh[l], exp_cap) * log2e)
                            scale_b_sh[l] = dt_sh[l] * T.exp2(T.min(dA_end - dA_cs_sh[l], exp_cap) * log2e)
                        T.sync_threads()

                        if not single_pt:
                            T.clear(dS_acc_f)
                            T.clear(ds1_acc_f)
                        for pt in T.serial(num_pt):
                            # Read PrevStates ONCE into H_f32_f & H_sh
                            if pn_aligned:
                                for p, n in T.Parallel(BP, BN):
                                    if state_matches_ts:
                                        h_raw = PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n]
                                        H_sh[p, n] = h_raw
                                        H_f32_f[p, n] = T.Cast(accum, h_raw)
                                    else:
                                        h_v = PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n]
                                        H_f32_f[p, n] = h_v
                                        H_sh[p, n] = T.Cast(ts, h_v)
                            else:
                                for p, n in T.Parallel(BP, BN):
                                    p_idx = pt * BP + p
                                    n_idx = nt * BN + n
                                    if (p_idx < P) & (n_idx < N_):
                                        if state_matches_ts:
                                            h_raw = PrevStates[bx, hx, cx, p_idx, n_idx]
                                            H_sh[p, n] = h_raw
                                            H_f32_f[p, n] = T.Cast(accum, h_raw)
                                        else:
                                            h_v = PrevStates[bx, hx, cx, p_idx, n_idx]
                                            H_f32_f[p, n] = h_v
                                            H_sh[p, n] = T.Cast(ts, h_v)
                                    else:
                                        H_f32_f[p, n] = 0.0
                                        H_sh[p, n] = T.Cast(ts, 0.0)
                            if can_tcopy_p:
                                T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], A_lp_sh)
                            elif s_aligned and p_aligned:
                                for l, p in T.Parallel(L, BP):
                                    A_lp_sh[l, p] = dY[bx, cx * L + l, hx, pt * BP + p]
                            else:
                                for l, p in T.Parallel(L, BP):
                                    t = cx * L + l
                                    p_idx = pt * BP + p
                                    if (t < S) & (p_idx < P):
                                        A_lp_sh[l, p] = dY[bx, t, hx, p_idx]
                                    else:
                                        A_lp_sh[l, p] = T.Cast(ts, 0.0)
                            T.sync_threads()
                            T.clear(dC_inter_f)
                            T.gemm(A_lp_sh, H_sh, dC_inter_f)
                            T.sync_threads()

                            for l, n in T.Parallel(L, BN):
                                dc_v = dC_inter_f[l, n] * decay_h_sh[l]
                                dC_g_acc[l, n] = dC_g_acc[l, n] + dc_v
                                dC_inter_f[l, n] = dc_v * T.Cast(accum, C_sh[l, n])
                            T.reduce_sum(dC_inter_f, ds1_row_f, dim=1, clear=True)
                            if single_pt:
                                for l in T.Parallel(L):
                                    dt_sh[l] = ds1_row_f[l]
                            else:
                                for l in T.Parallel(L):
                                    ds1_acc_f[l] = ds1_acc_f[l] + ds1_row_f[l]

                            # Read dZ & fuse dZ * H_f32_f in registers (ZERO PrevStates reload!)
                            if pn_aligned:
                                for p, n in T.Parallel(BP, BN):
                                    if state_matches_ts:
                                        dz_raw = dZ[bx, hx, cx, pt * BP + p, nt * BN + n]
                                        H_sh[p, n] = dz_raw
                                        dz_v = T.Cast(accum, dz_raw)
                                    else:
                                        dz_v = dZ[bx, hx, cx, pt * BP + p, nt * BN + n]
                                        H_sh[p, n] = T.Cast(ts, dz_v)
                                    if single_pt:
                                        H_f32_f[p, n] = dz_v * H_f32_f[p, n]
                                    else:
                                        dS_acc_f[p, n] = dS_acc_f[p, n] + dz_v * H_f32_f[p, n]
                            else:
                                for p, n in T.Parallel(BP, BN):
                                    p_idx = pt * BP + p
                                    n_idx = nt * BN + n
                                    if (p_idx < P) & (n_idx < N_):
                                        if state_matches_ts:
                                            dz_raw = dZ[bx, hx, cx, p_idx, n_idx]
                                            H_sh[p, n] = dz_raw
                                            dz_v = T.Cast(accum, dz_raw)
                                        else:
                                            dz_v = dZ[bx, hx, cx, p_idx, n_idx]
                                            H_sh[p, n] = T.Cast(ts, dz_v)
                                        if single_pt:
                                            H_f32_f[p, n] = dz_v * H_f32_f[p, n]
                                        else:
                                            dS_acc_f[p, n] = dS_acc_f[p, n] + dz_v * H_f32_f[p, n]
                                    else:
                                        H_sh[p, n] = T.Cast(ts, 0.0)
                                        if single_pt:
                                            H_f32_f[p, n] = 0.0
                            if can_tcopy_p:
                                T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], A_lp_sh)
                            elif s_aligned and p_aligned:
                                for l, p in T.Parallel(L, BP):
                                    A_lp_sh[l, p] = X[bx, cx * L + l, hx, pt * BP + p]
                            else:
                                for l, p in T.Parallel(L, BP):
                                    t = cx * L + l
                                    p_idx = pt * BP + p
                                    if (t < S) & (p_idx < P):
                                        A_lp_sh[l, p] = X[bx, t, hx, p_idx]
                                    else:
                                        A_lp_sh[l, p] = T.Cast(ts, 0.0)
                            T.sync_threads()
                            T.clear(dC_inter_f)
                            T.gemm(A_lp_sh, H_sh, dC_inter_f)
                            T.sync_threads()

                            for l, n in T.Parallel(L, BN):
                                dB_g_sh[l, n] = dB_g_sh[l, n] + dC_inter_f[l, n] * scale_b_sh[l]
                            T.sync_threads()

                        if not single_pt:
                            for l in T.Parallel(L):
                                dt_sh[l] = ds1_acc_f[l]
                            T.sync_threads()
                        for l_r in T.serial(T.ceildiv(L, eff_threads)):
                            l_idx = l_r * eff_threads + tid
                            if l_idx < L:
                                if num_nt == 1:
                                    ds1_out[bx, hx, cx, l_idx] = dt_sh[l_idx]
                                else:
                                    if nt == 0:
                                        ds1_out[bx, hx, cx, l_idx] = dt_sh[l_idx]
                                    else:
                                        ds1_out[bx, hx, cx, l_idx] = ds1_out[bx, hx, cx, l_idx] + dt_sh[l_idx]

                        if single_pt:
                            T.reduce_sum(H_f32_f, dS_row_f, dim=1, clear=True)
                        else:
                            T.reduce_sum(dS_acc_f, dS_row_f, dim=1, clear=True)
                        for p in T.Parallel(BP):
                            dS_row_sh[p] = dS_row_f[p]
                        T.sync_threads()
                        if tid == 0:
                            dS_total = 0.0
                            for p_i in T.serial(BP):
                                dS_total = dS_total + dS_row_sh[p_i]
                            dS_scaled = dS_total * T.exp2(T.min(dA_end, exp_cap) * log2e)
                            if num_nt == 1:
                                dS_inter[bx, hx, cx] = dS_scaled
                            else:
                                if nt == 0:
                                    dS_inter[bx, hx, cx] = dS_scaled
                                else:
                                    dS_inter[bx, hx, cx] = dS_inter[bx, hx, cx] + dS_scaled
                        T.sync_threads()

                    if s_aligned and n_aligned:
                        for l, n in T.Parallel(L, BN):
                            dC_g[bx, cx * L + l, gx, nt * BN + n] = T.Cast(ts_bc, dC_g_acc[l, n])
                            dBp_g[bx, cx * L + l, gx, nt * BN + n] = T.Cast(ts_bc, dB_g_sh[l, n])
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            n_idx = nt * BN + n
                            if (t < S) & (n_idx < N_):
                                dC_g[bx, t, gx, n_idx] = T.Cast(ts_bc, dC_g_acc[l, n])
                                dBp_g[bx, t, gx, n_idx] = T.Cast(ts_bc, dB_g_sh[l, n])
                    T.sync_threads()
                else:
                    # Low-SMEM fallback (e.g. 96 KB SMEM GPUs): separate Loop 2A & Loop 2B
                    for r in T.serial(repeat):
                        hx = gx * repeat + r
                        for l in T.Parallel(L):
                            decay_h_sh[l] = T.exp2(T.min(dA_cumsum[bx, hx, cx, l], exp_cap) * log2e)
                        T.sync_threads()

                        T.clear(dC_inter_f)
                        for pt in T.serial(num_pt):
                            if can_tcopy_p:
                                T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], A_lp_sh)
                            elif s_aligned and p_aligned:
                                for l, p in T.Parallel(L, BP):
                                    A_lp_sh[l, p] = dY[bx, cx * L + l, hx, pt * BP + p]
                            else:
                                for l, p in T.Parallel(L, BP):
                                    t = cx * L + l
                                    p_idx = pt * BP + p
                                    if (t < S) & (p_idx < P):
                                        A_lp_sh[l, p] = dY[bx, t, hx, p_idx]
                                    else:
                                        A_lp_sh[l, p] = T.Cast(ts, 0.0)
                            if pn_aligned:
                                for p, n in T.Parallel(BP, BN):
                                    if state_matches_ts:
                                        H_sh[p, n] = PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n]
                                    else:
                                        H_sh[p, n] = T.Cast(ts, PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n])
                            else:
                                for p, n in T.Parallel(BP, BN):
                                    p_idx = pt * BP + p
                                    n_idx = nt * BN + n
                                    if (p_idx < P) & (n_idx < N_):
                                        if state_matches_ts:
                                            H_sh[p, n] = PrevStates[bx, hx, cx, p_idx, n_idx]
                                        else:
                                            H_sh[p, n] = T.Cast(ts, PrevStates[bx, hx, cx, p_idx, n_idx])
                                    else:
                                        H_sh[p, n] = T.Cast(ts, 0.0)
                            T.sync_threads()
                            T.gemm(A_lp_sh, H_sh, dC_inter_f)
                            T.sync_threads()

                        for l, n in T.Parallel(L, BN):
                            dc_v = dC_inter_f[l, n] * decay_h_sh[l]
                            dC_g_acc[l, n] = dC_g_acc[l, n] + dc_v
                            dC_inter_f[l, n] = dc_v * T.Cast(accum, C_sh[l, n])
                        T.reduce_sum(dC_inter_f, ds1_row_f, dim=1, clear=True)
                        for l in T.Parallel(L):
                            dt_sh[l] = ds1_row_f[l]
                        T.sync_threads()
                        for l_r in T.serial(T.ceildiv(L, eff_threads)):
                            l_idx = l_r * eff_threads + tid
                            if l_idx < L:
                                if num_nt == 1:
                                    ds1_out[bx, hx, cx, l_idx] = dt_sh[l_idx]
                                else:
                                    if nt == 0:
                                        ds1_out[bx, hx, cx, l_idx] = dt_sh[l_idx]
                                    else:
                                        ds1_out[bx, hx, cx, l_idx] = ds1_out[bx, hx, cx, l_idx] + dt_sh[l_idx]
                        T.sync_threads()

                    if s_aligned and n_aligned:
                        for l, n in T.Parallel(L, BN):
                            dC_g[bx, cx * L + l, gx, nt * BN + n] = T.Cast(ts_bc, dC_g_acc[l, n])
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            n_idx = nt * BN + n
                            if (t < S) & (n_idx < N_):
                                dC_g[bx, t, gx, n_idx] = T.Cast(ts_bc, dC_g_acc[l, n])

                    T.clear(dC_g_acc)
                    T.gemm(dCB_sh, C_sh, dC_g_acc, transpose_A=True)
                    T.sync_threads()

                    for r in T.serial(repeat):
                        hx = gx * repeat + r
                        for l in T.Parallel(L):
                            t = cx * L + l
                            dA_cs_sh[l] = dA_cumsum[bx, hx, cx, l]
                            dt_sh[l] = T.if_then_else(t < S, Dt[bx, T.min(t, S - 1), hx], 0.0)
                        T.sync_threads()
                        dA_end = dA_cs_sh[L - 1]
                        for l in T.Parallel(L):
                            scale_b_sh[l] = dt_sh[l] * T.exp2(T.min(dA_end - dA_cs_sh[l], exp_cap) * log2e)
                        T.sync_threads()

                        T.clear(dS_acc_f)
                        T.clear(dC_inter_f)
                        for pt in T.serial(num_pt):
                            if can_tcopy_p:
                                T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], A_lp_sh)
                            elif s_aligned and p_aligned:
                                for l, p in T.Parallel(L, BP):
                                    A_lp_sh[l, p] = X[bx, cx * L + l, hx, pt * BP + p]
                            else:
                                for l, p in T.Parallel(L, BP):
                                    t = cx * L + l
                                    p_idx = pt * BP + p
                                    if (t < S) & (p_idx < P):
                                        A_lp_sh[l, p] = X[bx, t, hx, p_idx]
                                    else:
                                        A_lp_sh[l, p] = T.Cast(ts, 0.0)
                            if pn_aligned:
                                for p, n in T.Parallel(BP, BN):
                                    if state_matches_ts:
                                        dz_raw = dZ[bx, hx, cx, pt * BP + p, nt * BN + n]
                                        H_sh[p, n] = dz_raw
                                        dS_acc_f[p, n] = dS_acc_f[p, n] + T.Cast(accum, dz_raw) * T.Cast(
                                            accum, PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n]
                                        )
                                    else:
                                        dz_v = dZ[bx, hx, cx, pt * BP + p, nt * BN + n]
                                        H_sh[p, n] = T.Cast(ts, dz_v)
                                        dS_acc_f[p, n] = (
                                            dS_acc_f[p, n] + dz_v * PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n]
                                        )
                            else:
                                for p, n in T.Parallel(BP, BN):
                                    p_idx = pt * BP + p
                                    n_idx = nt * BN + n
                                    if (p_idx < P) & (n_idx < N_):
                                        if state_matches_ts:
                                            dz_raw = dZ[bx, hx, cx, p_idx, n_idx]
                                            H_sh[p, n] = dz_raw
                                            dS_acc_f[p, n] = dS_acc_f[p, n] + T.Cast(accum, dz_raw) * T.Cast(
                                                accum, PrevStates[bx, hx, cx, p_idx, n_idx]
                                            )
                                        else:
                                            dz_v = dZ[bx, hx, cx, p_idx, n_idx]
                                            H_sh[p, n] = T.Cast(ts, dz_v)
                                            dS_acc_f[p, n] = dS_acc_f[p, n] + dz_v * PrevStates[bx, hx, cx, p_idx, n_idx]
                                    else:
                                        H_sh[p, n] = T.Cast(ts, 0.0)
                            T.sync_threads()
                            T.gemm(A_lp_sh, H_sh, dC_inter_f)
                            T.sync_threads()

                        for l, n in T.Parallel(L, BN):
                            dC_g_acc[l, n] = dC_g_acc[l, n] + dC_inter_f[l, n] * scale_b_sh[l]

                        T.reduce_sum(dS_acc_f, dS_row_f, dim=1, clear=True)
                        for p in T.Parallel(BP):
                            dS_row_sh[p] = dS_row_f[p]
                        T.sync_threads()
                        if tid == 0:
                            dS_total = 0.0
                            for p_i in T.serial(BP):
                                dS_total = dS_total + dS_row_sh[p_i]
                            dS_scaled = dS_total * T.exp2(T.min(dA_end, exp_cap) * log2e)
                            if num_nt == 1:
                                dS_inter[bx, hx, cx] = dS_scaled
                            else:
                                if nt == 0:
                                    dS_inter[bx, hx, cx] = dS_scaled
                                else:
                                    dS_inter[bx, hx, cx] = dS_inter[bx, hx, cx] + dS_scaled
                        T.sync_threads()

                    if s_aligned and n_aligned:
                        for l, n in T.Parallel(L, BN):
                            dBp_g[bx, cx * L + l, gx, nt * BN + n] = T.Cast(ts_bc, dC_g_acc[l, n])
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            n_idx = nt * BN + n
                            if (t < S) & (n_idx < N_):
                                dBp_g[bx, t, gx, n_idx] = T.Cast(ts_bc, dC_g_acc[l, n])
                    T.sync_threads()

    return ssm2_chunk_bwd_db_dc


def make_chunk_bwd_dx_ddt_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    dtype,
    state_dtype=None,
    has_segment_ids: bool = False,
    threads: int | None = None,
):
    """Build Chunked SSD Backward Stage 3b: Tensor-Core ``dX``, ``dDt``, ``dA_bhc``, ``dD_bhc``.

    Grid: ``(NC, H // HR, B)`` where ``HR`` divides ``repeat = H // G``
    (``HR = repeat`` whenever ``NC * G * B >= 512``). Shares ``CB = C @ B^T``
    (and segment metadata) across all ``HR`` heads in the CTA:

    1. **Pass 0 (Shared across ``HR`` heads):** Computes ``CB = C @ B^T`` ONCE
       and stages 1024-byte-aligned ``CB_raw_sh (L, L)`` (no ``cb_pad`` needed
       since Pass 1b is eliminated!).
    2. **Pass 1 (Per head ``r``):** Computes ``dY @ X^T`` ONCE -> stages
       unscaled ``W_intra_sh[i, j] = CB_dec[i, j]`` (WITHOUT ``* dt[j]``),
       reduces ``ds2a = sum_j (CB_dec * dYX * dt[j])``, and precomputes 1D
       ``decay_t[l] = exp(dA_end - dA_cs[l])`` ONCE per token. **Completely
       eliminates the redundant Pass 1b ``X @ dY^T`` GEMM and its 1.07B
       ``T.exp2`` calls!**
    3. **Pass 3 (Per head ``r``):**
       - Computes ``V_intra = W_intra_sh^T @ dY`` via ``transpose_A=True``
         (zero ``dY``/``X`` reload when ``P <= BP``), then derives BOTH
         ``ddt_intra[l] = sum_p X[l, p] * V_intra[l, p]`` (exact even when
         ``dt[l] == 0``!) and ``dX_intra = dt[l] * V_intra + D * dY`` plus
         ``dD_row = sum_p dY * X``.
       - Factors ``decay_t[l]`` OUT of ``U = B @ dZ^T`` (RAW unscaled ``B``
         load, zero per-``(l, n)`` ``T.exp2``!), scales ``U[l, p] *= decay_t[l]``
         in exact FP32 registers, writes ``dX``, and reduces ``ddt_inter``.
    4. Exact reverse cumsum of ``ds`` -> ``da`` (resetting at packed segment
       boundaries when ``has_segment_ids=True``), writes ``dDt``, ``dA_bhc``,
       and ``dD_bhc``.

    All 2D SMEM tiles allocated FIRST for strict 1024-byte SM100 TMA alignment;
    SMEM at ``L=128, BP=64, BN=64, bf16`` is ``107.5 KB`` (``109.5 KB`` seg) ->
    2 full CTAs/SM on B300.

    Args:
        batch: Batch size ``B``.
        seq_len: Sequence length ``S``.
        num_heads: Number of heads ``H``.
        n_groups: Number of B/C groups ``G``.
        head_dim: Per-head feature dimension ``P`` (``>= 16``).
        ssm_state_size: SSM state size ``N`` (``>= 16``).
        chunk_size: Chunk length ``L``.
        dtype: Input/output activation dtype (float16 / bfloat16 / float32).
        has_segment_ids: When ``True``, accept ``SegIds (B, S)`` int32.
        threads: CUDA threads per CTA (defaults to 256 for ``L >= 128``, else 128).

    Returns:
        ``@T.prim_func`` with signature
        ``(X, A, Bp, C, D, Dt, dA_cumsum, dY, dZ, ds1_in, dS_inter[, SegIds], dX, dDt, dA_bhc, dD_bhc)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    st_ts = accum if state_dtype is None else _dtype_str(state_dtype)
    state_matches_ts = st_ts == ts
    B, S, H, G, P, N_ = batch, seq_len, num_heads, n_groups, head_dim, ssm_state_size
    L = int(chunk_size)
    NC = math.ceil(S / L)
    repeat = H // G
    hr = repeat
    while hr > 1 and (hr % 2 == 0) and (NC * (H // hr) * B < 512):
        hr //= 2
    num_hg = H // hr
    sub_per_group = repeat // hr
    BP, BN = _chunk_tile_dims(P, N_, ts)
    eff_threads = _chunk_threads(L, threads)
    num_pt = math.ceil(P / BP)
    num_nt = math.ceil(N_ / BN)
    share_ab = BP == BN
    single_pt = P <= BP
    elem_bytes = 4 if ts == "float32" else 2
    s_aligned = (S % L) == 0
    p_aligned = (P % BP) == 0
    n_aligned = (N_ % BN) == 0
    pn_aligned = p_aligned and n_aligned
    can_tcopy_p = ((P == BP) or (s_aligned and p_aligned)) and ((BP * elem_bytes) % 16 == 0)
    can_tcopy_n = ((N_ == BN) or (s_aligned and n_aligned)) and ((BN * elem_bytes) % 16 == 0)
    log2e = _LOG2E
    exp_cap = _EXP_CLAMP_MAX

    if has_segment_ids:

        @T.prim_func
        def ssm2_chunk_bwd_dx_ddt_seg(
            X: T.Tensor((B, S, H, P), ts),
            A: T.Tensor((H,), accum),
            Bp: T.Tensor((B, S, G, N_), ts),
            C: T.Tensor((B, S, G, N_), ts),
            D: T.Tensor((H,), accum),
            Dt: T.Tensor((B, S, H), accum),
            dA_cumsum: T.Tensor((B, H, NC, L), accum),
            dY: T.Tensor((B, S, H, P), ts),
            dZ: T.Tensor((B, H, NC, P, N_), st_ts),
            ds1_in: T.Tensor((B, H, NC, L), accum),
            dS_inter: T.Tensor((B, H, NC), accum),
            SegIds: T.Tensor((B, S), "int32"),
            dX: T.Tensor((B, S, H, P), ts),
            dDt: T.Tensor((B, S, H), accum),
            dA_bhc: T.Tensor((B, H, NC), accum),
            dD_bhc: T.Tensor((B, H, NC), accum),
        ):
            with T.Kernel(NC, num_hg, B, threads=eff_threads) as (cx, hgx, bx):
                tid = T.get_thread_binding(0)
                gx = hgx // sub_per_group
                # Allocate ALL 2D tiles FIRST for strict 1024-byte SM100 TMA alignment
                CB_raw_sh = T.alloc_shared((L, L), ts)
                W_intra_sh = T.alloc_shared((L, L), ts)
                C_sh = T.alloc_shared((L, BN), ts)
                B_sh = T.alloc_shared((L, BN), ts)
                if not share_ab:
                    dY_sh = T.alloc_shared((L, BP), ts)
                    X_sh = T.alloc_shared((L, BP), ts)
                dZ_sh = T.alloc_shared((BP, BN), ts)

                dA_cs_sh = T.alloc_shared((L,), accum)
                dt_sh = T.alloc_shared((L,), accum)
                # Holds decay_t[l] during Pass 3, then stores ddt_intra[l] after Pass 3
                ddt_intra_sh = T.alloc_shared((L,), accum)
                ddt_inter_sh = T.alloc_shared((L,), accum)
                dD_row_sh = T.alloc_shared((L,), accum)
                ds_sh = T.alloc_shared((L,), accum)
                da_sh = T.alloc_shared((L,), accum)
                seg_sh = T.alloc_shared((L,), "int32")
                run_id_sh = T.alloc_shared((L,), "int32")
                valid_f_sh = T.alloc_shared((L,), accum)
                last_run_f_sh = T.alloc_shared((L,), accum)
                last_run_sh = T.alloc_shared((1,), "int32")

                mat_acc = T.alloc_fragment((L, L), accum)
                dX_acc = T.alloc_fragment((L, BP), accum)
                U_acc = T.alloc_fragment((L, BP), accum)
                ds2a_f = T.alloc_fragment((L,), accum)
                ddt_intra_acc_f = T.alloc_fragment((L,), accum)
                row_tmp_f = T.alloc_fragment((L,), accum)
                ddt_inter_acc_f = T.alloc_fragment((L,), accum)
                dD_row_acc_f = T.alloc_fragment((L,), accum)
                _head_ref = T.alloc_fragment((1,), accum)
                _group_ref = T.alloc_fragment((1,), accum)
                _head_ref[0] = H
                _group_ref[0] = G

                a_val = T.alloc_var("float32")
                d_val = T.alloc_var("float32")
                dA_end = T.alloc_var("float32")
                z_sum = T.alloc_var("float32")
                dD_total = T.alloc_var("float32")
                run_da = T.alloc_var("float32")
                dA_chunk = T.alloc_var("float32")
                cur_seg = T.alloc_var("int32")
                prev_seg = T.alloc_var("int32")
                cur_run = T.alloc_var("int32")
                chunk_seen = T.alloc_var("int32")
                last_run_v = T.alloc_var("int32")
                prev_rid = T.alloc_var("int32")
                cur_rid = T.alloc_var("int32")

                for l in T.Parallel(L):
                    t = cx * L + l
                    seg_sh[l] = T.if_then_else(t < S, T.Cast("int32", SegIds[bx, T.min(t, S - 1)]), -1)
                T.sync_threads()

                if tid == 0:
                    cur_run = 0
                    chunk_seen = 0
                    prev_seg = -1
                    for l in T.serial(L):
                        cur_seg = seg_sh[l]
                        if cur_seg >= 0:
                            if (chunk_seen != 0) & (cur_seg != prev_seg):
                                cur_run = cur_run + 1
                            chunk_seen = 1
                            prev_seg = cur_seg
                            valid_f_sh[l] = 1.0
                        else:
                            prev_seg = -1
                            valid_f_sh[l] = 0.0
                        run_id_sh[l] = cur_run
                    last_run_sh[0] = cur_run
                T.sync_threads()

                last_run_v = last_run_sh[0]
                for l in T.Parallel(L):
                    last_run_f_sh[l] = T.if_then_else(run_id_sh[l] == last_run_v, valid_f_sh[l], 0.0)
                T.sync_threads()

                # Pass 0: CB = C @ B^T ONCE per group tile -> CB_raw_sh (L, L)
                T.clear(mat_acc)
                for nt in T.serial(num_nt):
                    if can_tcopy_n:
                        T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                        T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], B_sh)
                    elif s_aligned and n_aligned:
                        for l, n in T.Parallel(L, BN):
                            C_sh[l, n] = C[bx, cx * L + l, gx, nt * BN + n]
                            B_sh[l, n] = Bp[bx, cx * L + l, gx, nt * BN + n]
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            n_idx = nt * BN + n
                            if (t < S) & (n_idx < N_):
                                C_sh[l, n] = C[bx, t, gx, n_idx]
                                B_sh[l, n] = Bp[bx, t, gx, n_idx]
                            else:
                                C_sh[l, n] = T.Cast(ts, 0.0)
                                B_sh[l, n] = T.Cast(ts, 0.0)
                    T.sync_threads()
                    T.gemm(C_sh, B_sh, mat_acc, transpose_B=True)
                    T.sync_threads()

                for i, j in T.Parallel(L, L):
                    CB_raw_sh[i, j] = T.Cast(ts, mat_acc[i, j])
                T.sync_threads()

                for r in T.serial(hr):
                    hx = hgx * hr + r
                    a_val = A[hx]
                    d_val = D[hx]
                    for l in T.Parallel(L):
                        t = cx * L + l
                        dA_cs_sh[l] = dA_cumsum[bx, hx, cx, l]
                        dt_sh[l] = T.if_then_else((t < S) & (seg_sh[l] >= 0), Dt[bx, T.min(t, S - 1), hx], 0.0)
                    T.sync_threads()
                    dA_end = dA_cs_sh[L - 1]

                    # Pass 1: dYX = dY @ X^T ONCE -> W_intra_sh[i, j] = CB_dec[i, j] and ds2a
                    # (Pass 1b X @ dY^T eliminated: ddt_intra is derived from V_intra * X in Pass 3!)
                    T.clear(mat_acc)
                    for pt in T.serial(num_pt):
                        if share_ab:
                            if can_tcopy_p:
                                T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], B_sh)
                                T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], C_sh)
                                T.sync_threads()
                                for l, p in T.Parallel(L, BP):
                                    v_f = valid_f_sh[l]
                                    B_sh[l, p] = T.Cast(ts, T.Cast(accum, B_sh[l, p]) * v_f)
                                    C_sh[l, p] = T.Cast(ts, T.Cast(accum, C_sh[l, p]) * v_f)
                            elif s_aligned and p_aligned:
                                for l, p in T.Parallel(L, BP):
                                    v_f = valid_f_sh[l]
                                    B_sh[l, p] = T.Cast(
                                        ts,
                                        T.Cast(accum, dY[bx, cx * L + l, hx, pt * BP + p]) * v_f,
                                    )
                                    C_sh[l, p] = T.Cast(
                                        ts,
                                        T.Cast(accum, X[bx, cx * L + l, hx, pt * BP + p]) * v_f,
                                    )
                            else:
                                for l, p in T.Parallel(L, BP):
                                    t = cx * L + l
                                    p_idx = pt * BP + p
                                    if (t < S) & (p_idx < P):
                                        v_f = valid_f_sh[l]
                                        B_sh[l, p] = T.Cast(ts, T.Cast(accum, dY[bx, t, hx, p_idx]) * v_f)
                                        C_sh[l, p] = T.Cast(ts, T.Cast(accum, X[bx, t, hx, p_idx]) * v_f)
                                    else:
                                        B_sh[l, p] = T.Cast(ts, 0.0)
                                        C_sh[l, p] = T.Cast(ts, 0.0)
                            T.sync_threads()
                            T.gemm(B_sh, C_sh, mat_acc, transpose_B=True)
                            T.sync_threads()
                        else:
                            if can_tcopy_p:
                                T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], dY_sh)
                                T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_sh)
                                T.sync_threads()
                                for l, p in T.Parallel(L, BP):
                                    v_f = valid_f_sh[l]
                                    dY_sh[l, p] = T.Cast(ts, T.Cast(accum, dY_sh[l, p]) * v_f)
                                    X_sh[l, p] = T.Cast(ts, T.Cast(accum, X_sh[l, p]) * v_f)
                            else:
                                for l, p in T.Parallel(L, BP):
                                    t = cx * L + l
                                    p_idx = pt * BP + p
                                    if (t < S) & (p_idx < P):
                                        v_f = valid_f_sh[l]
                                        dY_sh[l, p] = T.Cast(ts, T.Cast(accum, dY[bx, t, hx, p_idx]) * v_f)
                                        X_sh[l, p] = T.Cast(ts, T.Cast(accum, X[bx, t, hx, p_idx]) * v_f)
                                    else:
                                        dY_sh[l, p] = T.Cast(ts, 0.0)
                                        X_sh[l, p] = T.Cast(ts, 0.0)
                            T.sync_threads()
                            T.gemm(dY_sh, X_sh, mat_acc, transpose_B=True)
                            T.sync_threads()

                    for i, j in T.Parallel(L, L):
                        if (i >= j) & (run_id_sh[i] == run_id_sh[j]):
                            decay = (
                                T.exp2(T.min(dA_cs_sh[i] - dA_cs_sh[j], exp_cap) * log2e) * valid_f_sh[i] * valid_f_sh[j]
                            )
                            cb_dec = T.Cast(accum, CB_raw_sh[i, j]) * decay
                            W_intra_sh[i, j] = T.Cast(ts, cb_dec)
                            mat_acc[i, j] = cb_dec * mat_acc[i, j] * dt_sh[j]
                        else:
                            W_intra_sh[i, j] = T.Cast(ts, 0.0)
                            mat_acc[i, j] = 0.0
                    T.reduce_sum(mat_acc, ds2a_f, dim=1, clear=True)

                    for l in T.Parallel(L):
                        da_sh[l] = ds1_in[bx, hx, cx, l] + ds2a_f[l]
                        # Temporarily store decay_t[l] in ddt_intra_sh during Pass 3
                        ddt_intra_sh[l] = T.exp2(T.min(dA_end - dA_cs_sh[l], exp_cap) * log2e) * last_run_f_sh[l]
                    T.sync_threads()

                    # Pass 3: V_intra = W_dec^T @ dY -> ddt_intra, dD_row, dX_intra + factored U = decay_t * (B @ dZ^T)
                    T.clear(ddt_intra_acc_f)
                    T.clear(ddt_inter_acc_f)
                    T.clear(dD_row_acc_f)
                    for pt in T.serial(num_pt):
                        if not single_pt:
                            if share_ab:
                                for l, p in T.Parallel(L, BP):
                                    t = cx * L + l
                                    p_idx = pt * BP + p
                                    if (t < S) & (p_idx < P):
                                        v_f = valid_f_sh[l]
                                        B_sh[l, p] = T.Cast(ts, T.Cast(accum, dY[bx, t, hx, p_idx]) * v_f)
                                        C_sh[l, p] = T.Cast(ts, T.Cast(accum, X[bx, t, hx, p_idx]) * v_f)
                                    else:
                                        B_sh[l, p] = T.Cast(ts, 0.0)
                                        C_sh[l, p] = T.Cast(ts, 0.0)
                            else:
                                for l, p in T.Parallel(L, BP):
                                    t = cx * L + l
                                    p_idx = pt * BP + p
                                    if (t < S) & (p_idx < P):
                                        v_f = valid_f_sh[l]
                                        dY_sh[l, p] = T.Cast(ts, T.Cast(accum, dY[bx, t, hx, p_idx]) * v_f)
                                        X_sh[l, p] = T.Cast(ts, T.Cast(accum, X[bx, t, hx, p_idx]) * v_f)
                                    else:
                                        dY_sh[l, p] = T.Cast(ts, 0.0)
                                        X_sh[l, p] = T.Cast(ts, 0.0)
                            T.sync_threads()

                        T.clear(dX_acc)
                        if share_ab:
                            T.gemm(W_intra_sh, B_sh, dX_acc, transpose_A=True)
                            for l, p in T.Parallel(L, BP):
                                U_acc[l, p] = dX_acc[l, p] * T.Cast(accum, C_sh[l, p])
                            T.reduce_sum(U_acc, row_tmp_f, dim=1, clear=True)
                            for l in T.Parallel(L):
                                ddt_intra_acc_f[l] = ddt_intra_acc_f[l] + row_tmp_f[l]
                            for l, p in T.Parallel(L, BP):
                                dy_v = T.Cast(accum, B_sh[l, p])
                                dX_acc[l, p] = dt_sh[l] * dX_acc[l, p] + d_val * dy_v
                                U_acc[l, p] = dy_v * T.Cast(accum, C_sh[l, p])
                        else:
                            T.gemm(W_intra_sh, dY_sh, dX_acc, transpose_A=True)
                            for l, p in T.Parallel(L, BP):
                                U_acc[l, p] = dX_acc[l, p] * T.Cast(accum, X_sh[l, p])
                            T.reduce_sum(U_acc, row_tmp_f, dim=1, clear=True)
                            for l in T.Parallel(L):
                                ddt_intra_acc_f[l] = ddt_intra_acc_f[l] + row_tmp_f[l]
                            for l, p in T.Parallel(L, BP):
                                dy_v = T.Cast(accum, dY_sh[l, p])
                                dX_acc[l, p] = dt_sh[l] * dX_acc[l, p] + d_val * dy_v
                                U_acc[l, p] = dy_v * T.Cast(accum, X_sh[l, p])
                        T.reduce_sum(U_acc, row_tmp_f, dim=1, clear=True)
                        for l in T.Parallel(L):
                            dD_row_acc_f[l] = dD_row_acc_f[l] + row_tmp_f[l]
                        T.sync_threads()

                        # Factored U = decay_t[l] * (B @ dZ^T): raw unscaled B load!
                        T.clear(U_acc)
                        for nt in T.serial(num_nt):
                            if can_tcopy_n:
                                T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], B_sh)
                            elif s_aligned and n_aligned:
                                for l, n in T.Parallel(L, BN):
                                    B_sh[l, n] = Bp[bx, cx * L + l, gx, nt * BN + n]
                            else:
                                for l, n in T.Parallel(L, BN):
                                    t = cx * L + l
                                    n_idx = nt * BN + n
                                    if (t < S) & (n_idx < N_):
                                        B_sh[l, n] = Bp[bx, t, gx, n_idx]
                                    else:
                                        B_sh[l, n] = T.Cast(ts, 0.0)
                            if pn_aligned:
                                for p, n in T.Parallel(BP, BN):
                                    if state_matches_ts:
                                        dZ_sh[p, n] = dZ[bx, hx, cx, pt * BP + p, nt * BN + n]
                                    else:
                                        dZ_sh[p, n] = T.Cast(ts, dZ[bx, hx, cx, pt * BP + p, nt * BN + n])
                            else:
                                for p, n in T.Parallel(BP, BN):
                                    p_idx = pt * BP + p
                                    n_idx = nt * BN + n
                                    if (p_idx < P) & (n_idx < N_):
                                        if state_matches_ts:
                                            dZ_sh[p, n] = dZ[bx, hx, cx, p_idx, n_idx]
                                        else:
                                            dZ_sh[p, n] = T.Cast(ts, dZ[bx, hx, cx, p_idx, n_idx])
                                    else:
                                        dZ_sh[p, n] = T.Cast(ts, 0.0)
                            T.sync_threads()
                            T.gemm(B_sh, dZ_sh, U_acc, transpose_B=True)
                            T.sync_threads()

                        if s_aligned and p_aligned:
                            for l, p in T.Parallel(L, BP):
                                u_val = U_acc[l, p] * ddt_intra_sh[l]
                                dX[bx, cx * L + l, hx, pt * BP + p] = T.Cast(
                                    ts,
                                    (dX_acc[l, p] + dt_sh[l] * u_val) * valid_f_sh[l],
                                )
                                if share_ab:
                                    U_acc[l, p] = T.Cast(accum, C_sh[l, p]) * u_val
                                else:
                                    U_acc[l, p] = T.Cast(accum, X_sh[l, p]) * u_val
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                p_idx = pt * BP + p
                                u_val = U_acc[l, p] * ddt_intra_sh[l]
                                if (t < S) & (p_idx < P):
                                    dX[bx, t, hx, p_idx] = T.Cast(
                                        ts,
                                        (dX_acc[l, p] + dt_sh[l] * u_val) * valid_f_sh[l],
                                    )
                                if share_ab:
                                    U_acc[l, p] = T.Cast(accum, C_sh[l, p]) * u_val
                                else:
                                    U_acc[l, p] = T.Cast(accum, X_sh[l, p]) * u_val
                        T.reduce_sum(U_acc, row_tmp_f, dim=1, clear=True)
                        for l in T.Parallel(L):
                            ddt_inter_acc_f[l] = ddt_inter_acc_f[l] + row_tmp_f[l]
                        T.sync_threads()

                    for l in T.Parallel(L):
                        ddt_intra_v = ddt_intra_acc_f[l]
                        ddt_inter_v = ddt_inter_acc_f[l]
                        ddt_intra_sh[l] = ddt_intra_v
                        ddt_inter_sh[l] = ddt_inter_v
                        dD_row_sh[l] = dD_row_acc_f[l]
                        ds_sh[l] = da_sh[l] - dt_sh[l] * (ddt_intra_v + ddt_inter_v)
                    T.sync_threads()

                    if tid == 0:
                        z_sum = 0.0
                        dD_total = 0.0
                        for l in T.serial(L):
                            z_sum = z_sum + dt_sh[l] * ddt_inter_sh[l]
                            dD_total = dD_total + dD_row_sh[l]

                        run_da = dS_inter[bx, hx, cx] + z_sum
                        dA_chunk = 0.0
                        prev_rid = run_id_sh[L - 1]
                        for rev in T.serial(L):
                            l = L - 1 - rev
                            cur_rid = run_id_sh[l]
                            if cur_rid != prev_rid:
                                run_da = 0.0
                                prev_rid = cur_rid
                            run_da = run_da + ds_sh[l]
                            da_sh[l] = run_da
                            dA_chunk = dA_chunk + run_da * dt_sh[l]
                        dA_bhc[bx, hx, cx] = dA_chunk
                        dD_bhc[bx, hx, cx] = dD_total
                    T.sync_threads()

                    for l in T.Parallel(L):
                        t = cx * L + l
                        if t < S:
                            dDt[bx, t, hx] = (ddt_intra_sh[l] + ddt_inter_sh[l] + da_sh[l] * a_val) * valid_f_sh[l]
                    T.sync_threads()

        return ssm2_chunk_bwd_dx_ddt_seg

    @T.prim_func
    def ssm2_chunk_bwd_dx_ddt(
        X: T.Tensor((B, S, H, P), ts),
        A: T.Tensor((H,), accum),
        Bp: T.Tensor((B, S, G, N_), ts),
        C: T.Tensor((B, S, G, N_), ts),
        D: T.Tensor((H,), accum),
        Dt: T.Tensor((B, S, H), accum),
        dA_cumsum: T.Tensor((B, H, NC, L), accum),
        dY: T.Tensor((B, S, H, P), ts),
        dZ: T.Tensor((B, H, NC, P, N_), st_ts),
        ds1_in: T.Tensor((B, H, NC, L), accum),
        dS_inter: T.Tensor((B, H, NC), accum),
        dX: T.Tensor((B, S, H, P), ts),
        dDt: T.Tensor((B, S, H), accum),
        dA_bhc: T.Tensor((B, H, NC), accum),
        dD_bhc: T.Tensor((B, H, NC), accum),
    ):
        with T.Kernel(NC, num_hg, B, threads=eff_threads) as (cx, hgx, bx):
            tid = T.get_thread_binding(0)
            gx = hgx // sub_per_group
            # Allocate ALL 2D tiles FIRST for strict 1024-byte SM100 TMA alignment
            CB_raw_sh = T.alloc_shared((L, L), ts)
            W_intra_sh = T.alloc_shared((L, L), ts)
            C_sh = T.alloc_shared((L, BN), ts)
            B_sh = T.alloc_shared((L, BN), ts)
            if not share_ab:
                dY_sh = T.alloc_shared((L, BP), ts)
                X_sh = T.alloc_shared((L, BP), ts)
            dZ_sh = T.alloc_shared((BP, BN), ts)

            dA_cs_sh = T.alloc_shared((L,), accum)
            dt_sh = T.alloc_shared((L,), accum)
            # Holds decay_t[l] during Pass 3, then stores ddt_intra[l] after Pass 3
            ddt_intra_sh = T.alloc_shared((L,), accum)
            ddt_inter_sh = T.alloc_shared((L,), accum)
            dD_row_sh = T.alloc_shared((L,), accum)
            ds_sh = T.alloc_shared((L,), accum)
            da_sh = T.alloc_shared((L,), accum)

            mat_acc = T.alloc_fragment((L, L), accum)
            dX_acc = T.alloc_fragment((L, BP), accum)
            U_acc = T.alloc_fragment((L, BP), accum)
            ds2a_f = T.alloc_fragment((L,), accum)
            ddt_intra_acc_f = T.alloc_fragment((L,), accum)
            row_tmp_f = T.alloc_fragment((L,), accum)
            ddt_inter_acc_f = T.alloc_fragment((L,), accum)
            dD_row_acc_f = T.alloc_fragment((L,), accum)
            _head_ref = T.alloc_fragment((1,), accum)
            _group_ref = T.alloc_fragment((1,), accum)
            _head_ref[0] = H
            _group_ref[0] = G

            a_val = T.alloc_var("float32")
            d_val = T.alloc_var("float32")
            dA_end = T.alloc_var("float32")
            z_sum = T.alloc_var("float32")
            dD_total = T.alloc_var("float32")
            run_da = T.alloc_var("float32")
            dA_chunk = T.alloc_var("float32")

            # Pass 0: CB = C @ B^T ONCE per group tile -> CB_raw_sh (L, L)
            T.clear(mat_acc)
            for nt in T.serial(num_nt):
                if can_tcopy_n:
                    T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                    T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], B_sh)
                elif s_aligned and n_aligned:
                    for l, n in T.Parallel(L, BN):
                        C_sh[l, n] = C[bx, cx * L + l, gx, nt * BN + n]
                        B_sh[l, n] = Bp[bx, cx * L + l, gx, nt * BN + n]
                else:
                    for l, n in T.Parallel(L, BN):
                        t = cx * L + l
                        n_idx = nt * BN + n
                        if (t < S) & (n_idx < N_):
                            C_sh[l, n] = C[bx, t, gx, n_idx]
                            B_sh[l, n] = Bp[bx, t, gx, n_idx]
                        else:
                            C_sh[l, n] = T.Cast(ts, 0.0)
                            B_sh[l, n] = T.Cast(ts, 0.0)
                T.sync_threads()
                T.gemm(C_sh, B_sh, mat_acc, transpose_B=True)
                T.sync_threads()

            for i, j in T.Parallel(L, L):
                CB_raw_sh[i, j] = T.Cast(ts, mat_acc[i, j])
            T.sync_threads()

            for r in T.serial(hr):
                hx = hgx * hr + r
                a_val = A[hx]
                d_val = D[hx]
                for l in T.Parallel(L):
                    t = cx * L + l
                    dA_cs_sh[l] = dA_cumsum[bx, hx, cx, l]
                    dt_sh[l] = T.if_then_else(t < S, Dt[bx, T.min(t, S - 1), hx], 0.0)
                T.sync_threads()
                dA_end = dA_cs_sh[L - 1]

                # Pass 1: dYX = dY @ X^T ONCE -> W_intra_sh[i, j] = CB_dec[i, j] and ds2a
                # (Pass 1b X @ dY^T eliminated: ddt_intra is derived from V_intra * X in Pass 3!)
                T.clear(mat_acc)
                for pt in T.serial(num_pt):
                    if share_ab:
                        if can_tcopy_p:
                            T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], B_sh)
                            T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], C_sh)
                        elif s_aligned and p_aligned:
                            for l, p in T.Parallel(L, BP):
                                B_sh[l, p] = dY[bx, cx * L + l, hx, pt * BP + p]
                                C_sh[l, p] = X[bx, cx * L + l, hx, pt * BP + p]
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                p_idx = pt * BP + p
                                if (t < S) & (p_idx < P):
                                    B_sh[l, p] = dY[bx, t, hx, p_idx]
                                    C_sh[l, p] = X[bx, t, hx, p_idx]
                                else:
                                    B_sh[l, p] = T.Cast(ts, 0.0)
                                    C_sh[l, p] = T.Cast(ts, 0.0)
                        T.sync_threads()
                        T.gemm(B_sh, C_sh, mat_acc, transpose_B=True)
                        T.sync_threads()
                    else:
                        if can_tcopy_p:
                            T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], dY_sh)
                            T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_sh)
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                p_idx = pt * BP + p
                                if (t < S) & (p_idx < P):
                                    dY_sh[l, p] = dY[bx, t, hx, p_idx]
                                    X_sh[l, p] = X[bx, t, hx, p_idx]
                                else:
                                    dY_sh[l, p] = T.Cast(ts, 0.0)
                                    X_sh[l, p] = T.Cast(ts, 0.0)
                        T.sync_threads()
                        T.gemm(dY_sh, X_sh, mat_acc, transpose_B=True)
                        T.sync_threads()

                for i, j in T.Parallel(L, L):
                    if i >= j:
                        decay = T.exp2(T.min(dA_cs_sh[i] - dA_cs_sh[j], exp_cap) * log2e)
                        cb_dec = T.Cast(accum, CB_raw_sh[i, j]) * decay
                        W_intra_sh[i, j] = T.Cast(ts, cb_dec)
                        mat_acc[i, j] = cb_dec * mat_acc[i, j] * dt_sh[j]
                    else:
                        W_intra_sh[i, j] = T.Cast(ts, 0.0)
                        mat_acc[i, j] = 0.0
                T.reduce_sum(mat_acc, ds2a_f, dim=1, clear=True)

                for l in T.Parallel(L):
                    da_sh[l] = ds1_in[bx, hx, cx, l] + ds2a_f[l]
                    # Temporarily store decay_t[l] in ddt_intra_sh during Pass 3
                    ddt_intra_sh[l] = T.exp2(T.min(dA_end - dA_cs_sh[l], exp_cap) * log2e)
                T.sync_threads()

                # Pass 3: V_intra = W_dec^T @ dY -> ddt_intra, dD_row, dX_intra + factored U = decay_t * (B @ dZ^T)
                T.clear(ddt_intra_acc_f)
                T.clear(ddt_inter_acc_f)
                T.clear(dD_row_acc_f)
                for pt in T.serial(num_pt):
                    if not single_pt:
                        if share_ab:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                p_idx = pt * BP + p
                                if (t < S) & (p_idx < P):
                                    B_sh[l, p] = dY[bx, t, hx, p_idx]
                                    C_sh[l, p] = X[bx, t, hx, p_idx]
                                else:
                                    B_sh[l, p] = T.Cast(ts, 0.0)
                                    C_sh[l, p] = T.Cast(ts, 0.0)
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                p_idx = pt * BP + p
                                if (t < S) & (p_idx < P):
                                    dY_sh[l, p] = dY[bx, t, hx, p_idx]
                                    X_sh[l, p] = X[bx, t, hx, p_idx]
                                else:
                                    dY_sh[l, p] = T.Cast(ts, 0.0)
                                    X_sh[l, p] = T.Cast(ts, 0.0)
                        T.sync_threads()

                    T.clear(dX_acc)
                    if share_ab:
                        T.gemm(W_intra_sh, B_sh, dX_acc, transpose_A=True)
                        for l, p in T.Parallel(L, BP):
                            U_acc[l, p] = dX_acc[l, p] * T.Cast(accum, C_sh[l, p])
                        T.reduce_sum(U_acc, row_tmp_f, dim=1, clear=True)
                        for l in T.Parallel(L):
                            ddt_intra_acc_f[l] = ddt_intra_acc_f[l] + row_tmp_f[l]
                        for l, p in T.Parallel(L, BP):
                            dy_v = T.Cast(accum, B_sh[l, p])
                            dX_acc[l, p] = dt_sh[l] * dX_acc[l, p] + d_val * dy_v
                            U_acc[l, p] = dy_v * T.Cast(accum, C_sh[l, p])
                    else:
                        T.gemm(W_intra_sh, dY_sh, dX_acc, transpose_A=True)
                        for l, p in T.Parallel(L, BP):
                            U_acc[l, p] = dX_acc[l, p] * T.Cast(accum, X_sh[l, p])
                        T.reduce_sum(U_acc, row_tmp_f, dim=1, clear=True)
                        for l in T.Parallel(L):
                            ddt_intra_acc_f[l] = ddt_intra_acc_f[l] + row_tmp_f[l]
                        for l, p in T.Parallel(L, BP):
                            dy_v = T.Cast(accum, dY_sh[l, p])
                            dX_acc[l, p] = dt_sh[l] * dX_acc[l, p] + d_val * dy_v
                            U_acc[l, p] = dy_v * T.Cast(accum, X_sh[l, p])
                    T.reduce_sum(U_acc, row_tmp_f, dim=1, clear=True)
                    for l in T.Parallel(L):
                        dD_row_acc_f[l] = dD_row_acc_f[l] + row_tmp_f[l]
                    T.sync_threads()

                    # Factored U = decay_t[l] * (B @ dZ^T): raw unscaled B load!
                    T.clear(U_acc)
                    for nt in T.serial(num_nt):
                        if can_tcopy_n:
                            T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], B_sh)
                        elif s_aligned and n_aligned:
                            for l, n in T.Parallel(L, BN):
                                B_sh[l, n] = Bp[bx, cx * L + l, gx, nt * BN + n]
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                n_idx = nt * BN + n
                                if (t < S) & (n_idx < N_):
                                    B_sh[l, n] = Bp[bx, t, gx, n_idx]
                                else:
                                    B_sh[l, n] = T.Cast(ts, 0.0)
                        if pn_aligned:
                            for p, n in T.Parallel(BP, BN):
                                if state_matches_ts:
                                    dZ_sh[p, n] = dZ[bx, hx, cx, pt * BP + p, nt * BN + n]
                                else:
                                    dZ_sh[p, n] = T.Cast(ts, dZ[bx, hx, cx, pt * BP + p, nt * BN + n])
                        else:
                            for p, n in T.Parallel(BP, BN):
                                p_idx = pt * BP + p
                                n_idx = nt * BN + n
                                if (p_idx < P) & (n_idx < N_):
                                    if state_matches_ts:
                                        dZ_sh[p, n] = dZ[bx, hx, cx, p_idx, n_idx]
                                    else:
                                        dZ_sh[p, n] = T.Cast(ts, dZ[bx, hx, cx, p_idx, n_idx])
                                else:
                                    dZ_sh[p, n] = T.Cast(ts, 0.0)
                        T.sync_threads()
                        T.gemm(B_sh, dZ_sh, U_acc, transpose_B=True)
                        T.sync_threads()

                    if s_aligned and p_aligned:
                        for l, p in T.Parallel(L, BP):
                            u_val = U_acc[l, p] * ddt_intra_sh[l]
                            dX[bx, cx * L + l, hx, pt * BP + p] = T.Cast(ts, dX_acc[l, p] + dt_sh[l] * u_val)
                            if share_ab:
                                U_acc[l, p] = T.Cast(accum, C_sh[l, p]) * u_val
                            else:
                                U_acc[l, p] = T.Cast(accum, X_sh[l, p]) * u_val
                    else:
                        for l, p in T.Parallel(L, BP):
                            t = cx * L + l
                            p_idx = pt * BP + p
                            u_val = U_acc[l, p] * ddt_intra_sh[l]
                            if (t < S) & (p_idx < P):
                                dX[bx, t, hx, p_idx] = T.Cast(ts, dX_acc[l, p] + dt_sh[l] * u_val)
                            if share_ab:
                                U_acc[l, p] = T.Cast(accum, C_sh[l, p]) * u_val
                            else:
                                U_acc[l, p] = T.Cast(accum, X_sh[l, p]) * u_val
                    T.reduce_sum(U_acc, row_tmp_f, dim=1, clear=True)
                    for l in T.Parallel(L):
                        ddt_inter_acc_f[l] = ddt_inter_acc_f[l] + row_tmp_f[l]
                    T.sync_threads()

                for l in T.Parallel(L):
                    ddt_intra_v = ddt_intra_acc_f[l]
                    ddt_inter_v = ddt_inter_acc_f[l]
                    ddt_intra_sh[l] = ddt_intra_v
                    ddt_inter_sh[l] = ddt_inter_v
                    dD_row_sh[l] = dD_row_acc_f[l]
                    ds_sh[l] = da_sh[l] - dt_sh[l] * (ddt_intra_v + ddt_inter_v)
                T.sync_threads()

                if tid == 0:
                    z_sum = 0.0
                    dD_total = 0.0
                    for l in T.serial(L):
                        z_sum = z_sum + dt_sh[l] * ddt_inter_sh[l]
                        dD_total = dD_total + dD_row_sh[l]

                    run_da = dS_inter[bx, hx, cx] + z_sum
                    dA_chunk = 0.0
                    for rev in T.serial(L):
                        l = L - 1 - rev
                        run_da = run_da + ds_sh[l]
                        da_sh[l] = run_da
                        dA_chunk = dA_chunk + run_da * dt_sh[l]
                    dA_bhc[bx, hx, cx] = dA_chunk
                    dD_bhc[bx, hx, cx] = dD_total
                T.sync_threads()

                for l in T.Parallel(L):
                    t = cx * L + l
                    if t < S:
                        dDt[bx, t, hx] = ddt_intra_sh[l] + ddt_inter_sh[l] + da_sh[l] * a_val
                T.sync_threads()

    return ssm2_chunk_bwd_dx_ddt


def make_reduce_bhc_prim_func(
    *,
    batch: int,
    num_heads: int,
    num_chunks: int,
    dtype,
    threads: int = 128,
):
    """Build parallel ``(B, H, NC) -> (H,)`` reduction for chunked ``dA`` / ``dD``.

    Grid: ``(num_heads, 1)``. Reduces across ``batch * num_chunks`` elements
    in parallel using ``threads`` lanes followed by a block ``T.reduce_sum``.

    Args:
        batch: Batch size ``B``.
        num_heads: Number of heads ``H``.
        num_chunks: Number of chunks ``NC``.
        dtype: Output dtype.
        threads: CUDA threads per CTA (default 128).

    Returns:
        ``@T.prim_func`` with signature ``(Partials, Out)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, H, NC = batch, num_heads, num_chunks
    total_items = B * NC
    num_rounds = math.ceil(total_items / threads)

    @T.prim_func
    def ssm2_reduce_bhc(
        Partials: T.Tensor((B, H, NC), accum),
        Out: T.Tensor((H,), ts),
    ):
        with T.Kernel(H, 1, threads=threads) as (hx, _):
            lane = T.alloc_fragment((threads,), accum)
            total = T.alloc_fragment((1,), accum)
            _batch_ref = T.alloc_fragment((1,), accum)
            _ts_ref = T.alloc_fragment((1,), ts)
            _batch_ref[0] = B

            for tid in T.Parallel(threads):
                lane[tid] = 0.0
            for r in T.serial(num_rounds):
                for tid in T.Parallel(threads):
                    idx = r * threads + tid
                    if idx < total_items:
                        b_idx = idx // NC
                        c_idx = idx % NC
                        lane[tid] = lane[tid] + Partials[b_idx, hx, c_idx]
            T.reduce_sum(lane, total, dim=0, clear=True)
            Out[hx] = T.Cast(ts, total[0])

    return ssm2_reduce_bhc


def make_reduce_bhc_pair_prim_func(
    *,
    batch: int,
    num_heads: int,
    num_chunks: int,
    a_dtype,
    d_dtype,
    threads: int = 128,
):
    """Build fused parallel ``(B, H, NC) -> (H,)`` reduction for both ``dA`` and ``dD``.

    Replaces two separate ``ssm2_reduce_bhc`` launches (and two separate cubin
    compilations when ``A`` is ``float32`` and ``D`` is ``bfloat16``) with a
    single branch-free CTA-per-head reduction.

    Args:
        batch: Batch size ``B``.
        num_heads: Number of heads ``H``.
        num_chunks: Number of chunks ``NC``.
        a_dtype: Output dtype for ``OutA`` (``dA``).
        d_dtype: Output dtype for ``OutD`` (``dD``).
        threads: CUDA threads per CTA (default 128).

    Returns:
        ``@T.prim_func`` with signature ``(PartialsA, PartialsD, OutA, OutD)``.
    """
    a_ts = _dtype_str(a_dtype)
    d_ts = _dtype_str(d_dtype)
    accum = "float32"
    B, H, NC = batch, num_heads, num_chunks
    total_items = B * NC
    num_rounds = math.ceil(total_items / threads)

    @T.prim_func
    def ssm2_reduce_bhc_pair(
        PartialsA: T.Tensor((B, H, NC), accum),
        PartialsD: T.Tensor((B, H, NC), accum),
        OutA: T.Tensor((H,), a_ts),
        OutD: T.Tensor((H,), d_ts),
    ):
        with T.Kernel(H, 1, threads=threads) as (hx, _):
            lane_a = T.alloc_fragment((threads,), accum)
            lane_d = T.alloc_fragment((threads,), accum)
            total_a = T.alloc_fragment((1,), accum)
            total_d = T.alloc_fragment((1,), accum)
            _batch_ref = T.alloc_fragment((1,), accum)
            _a_ref = T.alloc_fragment((1,), a_ts)
            _d_ref = T.alloc_fragment((1,), d_ts)
            _batch_ref[0] = B

            for tid in T.Parallel(threads):
                lane_a[tid] = 0.0
                lane_d[tid] = 0.0
            for r in T.serial(num_rounds):
                for tid in T.Parallel(threads):
                    idx = r * threads + tid
                    if idx < total_items:
                        b_idx = idx // NC
                        c_idx = idx % NC
                        lane_a[tid] = lane_a[tid] + PartialsA[b_idx, hx, c_idx]
                        lane_d[tid] = lane_d[tid] + PartialsD[b_idx, hx, c_idx]
            T.reduce_sum(lane_a, total_a, dim=0, clear=True)
            T.reduce_sum(lane_d, total_d, dim=0, clear=True)
            OutA[hx] = T.Cast(a_ts, total_a[0])
            OutD[hx] = T.Cast(d_ts, total_d[0])

    return ssm2_reduce_bhc_pair


def _validate_sm100_tmem_ssm2_args(
    *,
    ts: str,
    chunk_size: int,
    head_dim: int,
    ssm_state_size: int,
    threads: int,
    kernel_name: str,
) -> None:
    """Validate Blackwell SM100 TMEM + ``tcgen05`` invariants for chunked SSM-2 kernels."""
    if ts not in ("float16", "bfloat16"):
        raise ValueError(f"{kernel_name} supports float16/bfloat16 only, got {ts!r}.")
    if int(chunk_size) != 128:
        raise ValueError(f"{kernel_name} requires chunk_size == 128, got {chunk_size}.")
    if int(head_dim) < 64 or (int(head_dim) % 64) != 0:
        raise ValueError(f"{kernel_name} requires head_dim >= 64 and divisible by 64, got {head_dim}.")
    if int(ssm_state_size) < 64 or (int(ssm_state_size) % 64) != 0:
        raise ValueError(f"{kernel_name} requires ssm_state_size >= 64 and divisible by 64, got {ssm_state_size}.")
    if int(threads) not in (128, 256):
        raise ValueError(f"{kernel_name} requires threads in (128, 256), got {threads}.")


def make_chunk_cumsum_and_states_sm100_tmem_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    dtype,
    has_segment_ids: bool = False,
    threads: int = 128,
):
    """Build Blackwell SM100 TMEM + ``tcgen05`` Chunked SSD Stage 1 (cumsum + local state).

    Targets datacenter Blackwell GPUs (``100 <= cc < 120``) for ``bf16``/``fp16``
    with ``L == 128``, ``P % 64 == 0``, and ``N % 64 == 0``. When ``N % 128 == 0``
    (e.g. Nemotron-3.5 ``P=64, N=128``), computes ``B^T @ X_scaled`` into a
    128-row TMEM accumulator ``state_tmem (128, 64)`` (64 TMEM cols, native
    ``128x64x128`` ``tcgen05.mma`` with ``transpose_A=True``), preloads the
    full ``B_sh (128, 128)`` once across all ``hr`` heads in the group, and
    stages the transpose through FP32 ``State_out_sh (64, 128)`` for 128-byte
    coalesced ``States`` stores (82 KiB SMEM non-seg / 85 KiB seg -> 2 CTAs/SM).
    When ``N % 128 != 0``, computes ``X_scaled^T @ B`` directly into
    ``state_tmem (128, 64)`` (if ``P % 128 == 0``) or ``(64, 64)``.

    All SMEM allocations are ``>= 1024 B`` and exact multiples of 1024 bytes.

    Args:
        batch: Batch size ``B``.
        seq_len: Sequence length ``S``.
        num_heads: Number of heads ``H``.
        n_groups: Number of B/C groups ``G``.
        head_dim: Per-head feature dimension ``P`` (divisible by 64).
        ssm_state_size: SSM state size ``N`` (divisible by 64).
        chunk_size: Chunk length ``L`` (must be 128).
        dtype: Input activation dtype (``float16`` or ``bfloat16``).
        has_segment_ids: When ``True``, accept ``SegIds (B, S)`` int32 and emit
            ``ChunkFlags (B, NC)`` int32.
        threads: CUDA threads per CTA (default 128; 4 warps divides 64).

    Returns:
        ``@T.prim_func`` with identical buffer contract to
        :func:`make_chunk_cumsum_and_states_prim_func`.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, H, G, P, N_ = int(batch), int(seq_len), int(num_heads), int(n_groups), int(head_dim), int(ssm_state_size)
    L = int(chunk_size)
    eff_threads = int(threads)
    _validate_sm100_tmem_ssm2_args(
        ts=ts,
        chunk_size=L,
        head_dim=P,
        ssm_state_size=N_,
        threads=eff_threads,
        kernel_name="ssm2_chunk_cumsum_and_states_sm100_tmem",
    )

    NC = math.ceil(S / L)
    repeat = H // G
    hr = repeat
    while hr > 1 and (hr % 2 == 0) and (NC * (H // hr) * B < 512):
        hr //= 2
    num_hg = H // hr
    sub_per_group = repeat // hr

    transpose_out = (N_ % 128) == 0
    if transpose_out:
        BP = 64
        BN = 128
        TMEM_M = 128
        TMEM_N = 64
    elif (P % 128) == 0:
        BP = 128
        BN = 64
        TMEM_M = 128
        TMEM_N = 64
    else:
        BP = 64
        BN = 64
        TMEM_M = 64
        TMEM_N = 64

    num_pt = P // BP
    num_nt = N_ // BN
    s_aligned = (S % L) == 0
    preload_b = (hr > 1) and (num_nt == 1)
    log2e = _LOG2E
    exp_cap = _EXP_CLAMP_MAX

    if has_segment_ids:

        @T.prim_func
        def ssm2_chunk_cumsum_and_states_sm100_tmem_seg(
            X: T.Tensor((B, S, H, P), ts),
            A: T.Tensor((H,), accum),
            Bp: T.Tensor((B, S, G, N_), ts),
            Dt: T.Tensor((B, S, H), accum),
            SegIds: T.Tensor((B, S), "int32"),
            dA_cumsum: T.Tensor((B, H, NC, L), accum),
            States: T.Tensor((B, H, NC, P, N_), accum),
            ChunkFlags: T.Tensor((B, NC), "int32"),
        ):
            with T.Kernel(NC, num_hg, B, threads=eff_threads) as (cx, hgx, bx):
                tid = T.get_thread_binding(0)
                gx = hgx // sub_per_group

                # 2D SMEM tiles allocated FIRST (all exact 1024B multiples)
                B_sh = T.alloc_shared((L, BN), ts)
                X_sc_sh = T.alloc_shared((L, BP), ts)
                if transpose_out:
                    State_out_sh = T.alloc_shared((BP, BN), accum)

                # Auxiliary 1D SMEM packed into 1024B-aligned 2D buffers LAST:
                # aux_f32_sh: [0]=dt, [1]=dA_cs, [2]=x_scale, [3]=valid_f, [4]=last_run_f
                # aux_i32_sh: [0]=seg, [1]=run_id, [2, 0]=last_run
                aux_f32_sh = T.alloc_shared((6, L), accum)
                aux_i32_sh = T.alloc_shared((4, L), "int32")

                # Blackwell TMEM accumulator + dedicated phase-tracked mbarrier
                state_tmem = T.alloc_tmem((TMEM_M, TMEM_N), accum)
                state_local = T.alloc_fragment((TMEM_M, TMEM_N), accum)
                mbar_st = T.alloc_barrier(1)
                p_st = T.alloc_var("int32")
                p_st = 0

                _head_ref = T.alloc_fragment((1,), accum)
                _group_ref = T.alloc_fragment((1,), accum)
                _head_ref[0] = H
                _group_ref[0] = G

                a_val = T.alloc_var("float32")
                run_v = T.alloc_var("float32")
                dA_end = T.alloc_var("float32")
                cur_seg = T.alloc_var("int32")
                prev_seg = T.alloc_var("int32")
                cur_run = T.alloc_var("int32")
                chunk_seen = T.alloc_var("int32")
                first_seg = T.alloc_var("int32")
                first_t = T.alloc_var("int32")
                prev_tok_seg = T.alloc_var("int32")
                diff_prev = T.alloc_var("int32")
                has_break = T.alloc_var("int32")
                last_run_v = T.alloc_var("int32")
                prev_rid = T.alloc_var("int32")
                cur_rid = T.alloc_var("int32")

                for l in T.Parallel(L):
                    t = cx * L + l
                    aux_i32_sh[0, l] = T.if_then_else(t < S, T.Cast("int32", SegIds[bx, T.min(t, S - 1)]), -1)
                T.sync_threads()

                if tid == 0:
                    cur_run = 0
                    chunk_seen = 0
                    prev_seg = -1
                    first_seg = -1
                    first_t = -1
                    for l in T.serial(L):
                        cur_seg = aux_i32_sh[0, l]
                        if cur_seg >= 0:
                            if (chunk_seen != 0) & (cur_seg != prev_seg):
                                cur_run = cur_run + 1
                            if chunk_seen == 0:
                                first_seg = cur_seg
                                first_t = cx * L + l
                            chunk_seen = 1
                            prev_seg = cur_seg
                            aux_f32_sh[3, l] = 1.0
                        else:
                            prev_seg = -1
                            aux_f32_sh[3, l] = 0.0
                        aux_i32_sh[1, l] = cur_run
                    aux_i32_sh[2, 0] = cur_run
                    if hgx == 0:
                        has_break = T.if_then_else(cur_run > 0, 1, 0)
                        diff_prev = 0
                        if (chunk_seen != 0) & (first_t > 0):
                            prev_tok_seg = T.Cast("int32", SegIds[bx, T.max(first_t - 1, 0)])
                            if first_seg != prev_tok_seg:
                                diff_prev = 1
                        ChunkFlags[bx, cx] = chunk_seen | (has_break << 1) | (diff_prev << 2)
                T.sync_threads()

                last_run_v = aux_i32_sh[2, 0]
                for l in T.Parallel(L):
                    aux_f32_sh[4, l] = T.if_then_else(aux_i32_sh[1, l] == last_run_v, aux_f32_sh[3, l], 0.0)
                if preload_b:
                    if s_aligned:
                        T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, 0:BN], B_sh)
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            if t < S:
                                B_sh[l, n] = Bp[bx, t, gx, n]
                            else:
                                B_sh[l, n] = T.Cast(ts, 0.0)
                T.sync_threads()

                for r in T.serial(hr):
                    hx = hgx * hr + r
                    a_val = A[hx]
                    for l in T.Parallel(L):
                        t = cx * L + l
                        aux_f32_sh[0, l] = T.if_then_else(
                            (t < S) & (aux_i32_sh[0, l] >= 0),
                            Dt[bx, T.min(t, S - 1), hx],
                            0.0,
                        )
                    T.sync_threads()

                    if tid == 0:
                        run_v = 0.0
                        prev_rid = 0
                        for l in T.serial(L):
                            cur_rid = aux_i32_sh[1, l]
                            if cur_rid != prev_rid:
                                run_v = 0.0
                                prev_rid = cur_rid
                            run_v = run_v + aux_f32_sh[0, l] * a_val
                            aux_f32_sh[1, l] = run_v
                    T.sync_threads()

                    dA_end = aux_f32_sh[1, L - 1]
                    for l in T.Parallel(L):
                        dA_cumsum[bx, hx, cx, l] = aux_f32_sh[1, l]
                        decay = T.exp2(T.min(dA_end - aux_f32_sh[1, l], exp_cap) * log2e)
                        aux_f32_sh[2, l] = aux_f32_sh[0, l] * decay * aux_f32_sh[4, l]
                    T.sync_threads()

                    for pt in T.serial(num_pt):
                        if s_aligned:
                            T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_sc_sh)
                            T.sync_threads()
                            for l, p in T.Parallel(L, BP):
                                X_sc_sh[l, p] = T.Cast(ts, T.Cast(accum, X_sc_sh[l, p]) * aux_f32_sh[2, l])
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                if t < S:
                                    X_sc_sh[l, p] = T.Cast(
                                        ts,
                                        T.Cast(accum, X[bx, t, hx, pt * BP + p]) * aux_f32_sh[2, l],
                                    )
                                else:
                                    X_sc_sh[l, p] = T.Cast(ts, 0.0)
                        T.sync_threads()

                        if preload_b:
                            if transpose_out:
                                T.tcgen05_gemm(
                                    B_sh, X_sc_sh, state_tmem, transpose_A=True, clear_accum=True, mbar=mbar_st[0]
                                )
                                T.mbarrier_wait_parity(mbar_st[0], p_st)
                                p_st = p_st ^ 1
                                T.copy(state_tmem, state_local)
                                for n, p in T.Parallel(BN, BP):
                                    State_out_sh[p, n] = state_local[n, p]
                                T.sync_threads()
                                for p, n in T.Parallel(BP, BN):
                                    States[bx, hx, cx, pt * BP + p, n] = State_out_sh[p, n]
                            else:
                                T.tcgen05_gemm(
                                    X_sc_sh, B_sh, state_tmem, transpose_A=True, clear_accum=True, mbar=mbar_st[0]
                                )
                                T.mbarrier_wait_parity(mbar_st[0], p_st)
                                p_st = p_st ^ 1
                                T.copy(state_tmem, state_local)
                                for p, n in T.Parallel(BP, BN):
                                    States[bx, hx, cx, pt * BP + p, n] = state_local[p, n]
                            T.sync_threads()
                        else:
                            for nt in T.serial(num_nt):
                                if s_aligned:
                                    T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], B_sh)
                                else:
                                    for l, n in T.Parallel(L, BN):
                                        t = cx * L + l
                                        if t < S:
                                            B_sh[l, n] = Bp[bx, t, gx, nt * BN + n]
                                        else:
                                            B_sh[l, n] = T.Cast(ts, 0.0)
                                T.sync_threads()

                                if transpose_out:
                                    T.tcgen05_gemm(
                                        B_sh, X_sc_sh, state_tmem, transpose_A=True, clear_accum=True, mbar=mbar_st[0]
                                    )
                                    T.mbarrier_wait_parity(mbar_st[0], p_st)
                                    p_st = p_st ^ 1
                                    T.copy(state_tmem, state_local)
                                    for n, p in T.Parallel(BN, BP):
                                        State_out_sh[p, n] = state_local[n, p]
                                    T.sync_threads()
                                    for p, n in T.Parallel(BP, BN):
                                        States[bx, hx, cx, pt * BP + p, nt * BN + n] = State_out_sh[p, n]
                                else:
                                    T.tcgen05_gemm(
                                        X_sc_sh, B_sh, state_tmem, transpose_A=True, clear_accum=True, mbar=mbar_st[0]
                                    )
                                    T.mbarrier_wait_parity(mbar_st[0], p_st)
                                    p_st = p_st ^ 1
                                    T.copy(state_tmem, state_local)
                                    for p, n in T.Parallel(BP, BN):
                                        States[bx, hx, cx, pt * BP + p, nt * BN + n] = state_local[p, n]
                                T.sync_threads()

        return ssm2_chunk_cumsum_and_states_sm100_tmem_seg

    @T.prim_func
    def ssm2_chunk_cumsum_and_states_sm100_tmem(
        X: T.Tensor((B, S, H, P), ts),
        A: T.Tensor((H,), accum),
        Bp: T.Tensor((B, S, G, N_), ts),
        Dt: T.Tensor((B, S, H), accum),
        dA_cumsum: T.Tensor((B, H, NC, L), accum),
        States: T.Tensor((B, H, NC, P, N_), accum),
    ):
        with T.Kernel(NC, num_hg, B, threads=eff_threads) as (cx, hgx, bx):
            tid = T.get_thread_binding(0)
            gx = hgx // sub_per_group

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples)
            B_sh = T.alloc_shared((L, BN), ts)
            X_sc_sh = T.alloc_shared((L, BP), ts)
            if transpose_out:
                State_out_sh = T.alloc_shared((BP, BN), accum)

            # Auxiliary 1D SMEM packed into 1024B-aligned 2D buffer LAST:
            # aux_f32_sh: [0]=dt, [1]=dA_cs, [2]=x_scale
            aux_f32_sh = T.alloc_shared((4, L), accum)

            # Blackwell TMEM accumulator + dedicated phase-tracked mbarrier
            state_tmem = T.alloc_tmem((TMEM_M, TMEM_N), accum)
            state_local = T.alloc_fragment((TMEM_M, TMEM_N), accum)
            mbar_st = T.alloc_barrier(1)
            p_st = T.alloc_var("int32")
            p_st = 0

            _head_ref = T.alloc_fragment((1,), accum)
            _group_ref = T.alloc_fragment((1,), accum)
            _head_ref[0] = H
            _group_ref[0] = G

            a_val = T.alloc_var("float32")
            run_v = T.alloc_var("float32")
            dA_end = T.alloc_var("float32")

            if preload_b:
                if s_aligned:
                    T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, 0:BN], B_sh)
                else:
                    for l, n in T.Parallel(L, BN):
                        t = cx * L + l
                        if t < S:
                            B_sh[l, n] = Bp[bx, t, gx, n]
                        else:
                            B_sh[l, n] = T.Cast(ts, 0.0)
                T.sync_threads()

            for r in T.serial(hr):
                hx = hgx * hr + r
                a_val = A[hx]
                for l in T.Parallel(L):
                    t = cx * L + l
                    aux_f32_sh[0, l] = T.if_then_else(t < S, Dt[bx, T.min(t, S - 1), hx], 0.0)
                T.sync_threads()

                if tid == 0:
                    run_v = 0.0
                    for l in T.serial(L):
                        run_v = run_v + aux_f32_sh[0, l] * a_val
                        aux_f32_sh[1, l] = run_v
                T.sync_threads()

                dA_end = aux_f32_sh[1, L - 1]
                for l in T.Parallel(L):
                    dA_cumsum[bx, hx, cx, l] = aux_f32_sh[1, l]
                    decay = T.exp2(T.min(dA_end - aux_f32_sh[1, l], exp_cap) * log2e)
                    aux_f32_sh[2, l] = aux_f32_sh[0, l] * decay
                T.sync_threads()

                for pt in T.serial(num_pt):
                    if s_aligned:
                        T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_sc_sh)
                        T.sync_threads()
                        for l, p in T.Parallel(L, BP):
                            X_sc_sh[l, p] = T.Cast(ts, T.Cast(accum, X_sc_sh[l, p]) * aux_f32_sh[2, l])
                    else:
                        for l, p in T.Parallel(L, BP):
                            t = cx * L + l
                            if t < S:
                                X_sc_sh[l, p] = T.Cast(
                                    ts,
                                    T.Cast(accum, X[bx, t, hx, pt * BP + p]) * aux_f32_sh[2, l],
                                )
                            else:
                                X_sc_sh[l, p] = T.Cast(ts, 0.0)
                    T.sync_threads()

                    if preload_b:
                        if transpose_out:
                            T.tcgen05_gemm(
                                B_sh, X_sc_sh, state_tmem, transpose_A=True, clear_accum=True, mbar=mbar_st[0]
                            )
                            T.mbarrier_wait_parity(mbar_st[0], p_st)
                            p_st = p_st ^ 1
                            T.copy(state_tmem, state_local)
                            for n, p in T.Parallel(BN, BP):
                                State_out_sh[p, n] = state_local[n, p]
                            T.sync_threads()
                            for p, n in T.Parallel(BP, BN):
                                States[bx, hx, cx, pt * BP + p, n] = State_out_sh[p, n]
                        else:
                            T.tcgen05_gemm(
                                X_sc_sh, B_sh, state_tmem, transpose_A=True, clear_accum=True, mbar=mbar_st[0]
                            )
                            T.mbarrier_wait_parity(mbar_st[0], p_st)
                            p_st = p_st ^ 1
                            T.copy(state_tmem, state_local)
                            for p, n in T.Parallel(BP, BN):
                                States[bx, hx, cx, pt * BP + p, n] = state_local[p, n]
                        T.sync_threads()
                    else:
                        for nt in T.serial(num_nt):
                            if s_aligned:
                                T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], B_sh)
                            else:
                                for l, n in T.Parallel(L, BN):
                                    t = cx * L + l
                                    if t < S:
                                        B_sh[l, n] = Bp[bx, t, gx, nt * BN + n]
                                    else:
                                        B_sh[l, n] = T.Cast(ts, 0.0)
                            T.sync_threads()

                            if transpose_out:
                                T.tcgen05_gemm(
                                    B_sh, X_sc_sh, state_tmem, transpose_A=True, clear_accum=True, mbar=mbar_st[0]
                                )
                                T.mbarrier_wait_parity(mbar_st[0], p_st)
                                p_st = p_st ^ 1
                                T.copy(state_tmem, state_local)
                                for n, p in T.Parallel(BN, BP):
                                    State_out_sh[p, n] = state_local[n, p]
                                T.sync_threads()
                                for p, n in T.Parallel(BP, BN):
                                    States[bx, hx, cx, pt * BP + p, nt * BN + n] = State_out_sh[p, n]
                            else:
                                T.tcgen05_gemm(
                                    X_sc_sh, B_sh, state_tmem, transpose_A=True, clear_accum=True, mbar=mbar_st[0]
                                )
                                T.mbarrier_wait_parity(mbar_st[0], p_st)
                                p_st = p_st ^ 1
                                T.copy(state_tmem, state_local)
                                for p, n in T.Parallel(BP, BN):
                                    States[bx, hx, cx, pt * BP + p, nt * BN + n] = state_local[p, n]
                            T.sync_threads()

    return ssm2_chunk_cumsum_and_states_sm100_tmem


def make_chunk_output_sm100_tmem_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    dtype,
    state_dtype=None,
    has_segment_ids: bool = False,
    threads: int = 256,
):
    """Build Blackwell SM100 TMEM + ``tcgen05`` Chunked SSD Stage 3 (chunk output).

    Uses two uniform 128-row TMEM accumulators (192 cols total -> 2 CTAs/SM):

    * ``cb_tmem (128, 128)`` holds exact FP32 ``CB_raw = C @ B^T`` computed ONCE
      in Pass 0 and reused non-destructively across all ``hr`` heads in the CTA
      (eliminating ``CB_raw_sh`` from SMEM and eliminating BF16 quantization on
      ``CB_raw``!).
    * ``o_tmem (128, 64)`` computes ``O_inter = C @ PrevStates^T`` and
      ``O_intra = CB_sh @ X_sh`` sequentially via native ``tcgen05.mma`` with
      dedicated mbarriers ``mbar_inter`` and ``mbar_intra``.

    When ``N % 128 == 0`` (e.g. Nemotron-3.5 ``N=128``), sets ``BN = 128``,
    reuses ``CB_sh (128, 128)`` as the Pass-0 ``Bp`` tile (both K-major), and
    keeps ``C_sh (128, 128)`` resident across all ``hr = 8`` heads (zero ``C``
    reloads!). Total SMEM is 98 KiB (100 KiB seg) -> 2 full CTAs/SM on B300
    with peak 64 fragment regs/thread (zero register spilling).

    Args:
        batch: Batch size ``B``.
        seq_len: Sequence length ``S``.
        num_heads: Number of heads ``H``.
        n_groups: Number of B/C groups ``G``.
        head_dim: Per-head feature dimension ``P`` (divisible by 64).
        ssm_state_size: SSM state size ``N`` (divisible by 64).
        chunk_size: Chunk length ``L`` (must be 128).
        dtype: Input/output activation dtype (``float16`` or ``bfloat16``).
        state_dtype: Storage dtype of ``PrevStates`` (defaults to ``float32``).
        has_segment_ids: When ``True``, accept ``SegIds (B, S)`` int32.
        threads: CUDA threads per CTA (default 256; 8 warps divides 64 and 128).

    Returns:
        ``@T.prim_func`` with identical buffer contract to
        :func:`make_chunk_output_prim_func`.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    st_ts = accum
    if state_dtype is not None:
        st_ts = _dtype_str(state_dtype)
    state_matches_ts = st_ts == ts
    B, S, H, G, P, N_ = int(batch), int(seq_len), int(num_heads), int(n_groups), int(head_dim), int(ssm_state_size)
    L = int(chunk_size)
    eff_threads = int(threads)
    _validate_sm100_tmem_ssm2_args(
        ts=ts,
        chunk_size=L,
        head_dim=P,
        ssm_state_size=N_,
        threads=eff_threads,
        kernel_name="ssm2_chunk_output_sm100_tmem",
    )

    NC = math.ceil(S / L)
    repeat = H // G
    hr = repeat
    while hr > 1 and (hr % 2 == 0) and (NC * (H // hr) * B < 512):
        hr //= 2
    num_hg = H // hr
    sub_per_group = repeat // hr

    BP = 64
    BN = 64
    if (N_ % 128) == 0:
        BN = 128
    num_pt = P // BP
    num_nt = N_ // BN
    s_aligned = (S % L) == 0
    reuse_cb_as_b = BN == 128
    preload_c = num_nt == 1
    log2e = _LOG2E
    exp_cap = _EXP_CLAMP_MAX

    if has_segment_ids:

        @T.prim_func
        def ssm2_chunk_output_sm100_tmem_seg(
            X: T.Tensor((B, S, H, P), ts),
            Bp: T.Tensor((B, S, G, N_), ts),
            C: T.Tensor((B, S, G, N_), ts),
            D: T.Tensor((H,), accum),
            Dt: T.Tensor((B, S, H), accum),
            dA_cumsum: T.Tensor((B, H, NC, L), accum),
            PrevStates: T.Tensor((B, H, NC, P, N_), st_ts),
            SegIds: T.Tensor((B, S), "int32"),
            Y: T.Tensor((B, S, H, P), ts),
        ):
            with T.Kernel(NC, num_hg, B, threads=eff_threads) as (cx, hgx, bx):
                tid = T.get_thread_binding(0)
                gx = hgx // sub_per_group

                # 2D SMEM tiles allocated FIRST (all exact 1024B multiples)
                CB_sh = T.alloc_shared((L, L), ts)
                C_sh = T.alloc_shared((L, BN), ts)
                if not reuse_cb_as_b:
                    B_sh = T.alloc_shared((L, BN), ts)
                X_sh = T.alloc_shared((L, BP), ts)
                H_sh = T.alloc_shared((BP, BN), ts)

                # Auxiliary 1D SMEM packed into 1024B-aligned 2D buffers LAST:
                # aux_f32_sh: [0]=dA_cs, [1]=dt, [2]=decay_h, [3]=valid_f, [4]=first_run_f
                # aux_i32_sh: [0]=seg, [1]=run_id
                aux_f32_sh = T.alloc_shared((6, L), accum)
                aux_i32_sh = T.alloc_shared((2, L), "int32")

                # Uniform 128-row Blackwell TMEM accumulators (192 cols <= 512)
                cb_tmem = T.alloc_tmem((L, L), accum)
                o_tmem = T.alloc_tmem((L, BP), accum)
                mbar_cb = T.alloc_barrier(1)
                mbar_inter = T.alloc_barrier(1)
                mbar_intra = T.alloc_barrier(1)
                p_cb = T.alloc_var("int32")
                p_cb = 0
                p_inter = T.alloc_var("int32")
                p_inter = 0
                p_intra = T.alloc_var("int32")
                p_intra = 0

                cb_local = T.alloc_fragment((L, L), accum)
                o_inter_f = T.alloc_fragment((L, BP), accum)
                o_intra_f = T.alloc_fragment((L, BP), accum)
                _head_ref = T.alloc_fragment((1,), accum)
                _group_ref = T.alloc_fragment((1,), accum)
                _head_ref[0] = H
                _group_ref[0] = G

                d_val = T.alloc_var("float32")
                cur_seg = T.alloc_var("int32")
                prev_seg = T.alloc_var("int32")
                cur_run = T.alloc_var("int32")
                chunk_seen = T.alloc_var("int32")

                for l in T.Parallel(L):
                    t = cx * L + l
                    aux_i32_sh[0, l] = T.if_then_else(t < S, T.Cast("int32", SegIds[bx, T.min(t, S - 1)]), -1)
                T.sync_threads()

                if tid == 0:
                    cur_run = 0
                    chunk_seen = 0
                    prev_seg = -1
                    for l in T.serial(L):
                        cur_seg = aux_i32_sh[0, l]
                        if cur_seg >= 0:
                            if (chunk_seen != 0) & (cur_seg != prev_seg):
                                cur_run = cur_run + 1
                            chunk_seen = 1
                            prev_seg = cur_seg
                            aux_f32_sh[3, l] = 1.0
                            aux_f32_sh[4, l] = T.if_then_else(cur_run == 0, 1.0, 0.0)
                        else:
                            prev_seg = -1
                            aux_f32_sh[3, l] = 0.0
                            aux_f32_sh[4, l] = 0.0
                        aux_i32_sh[1, l] = cur_run
                T.sync_threads()

                # Pass 0: exact FP32 CB_raw = C @ B^T ONCE into persistent cb_tmem
                for nt in T.serial(num_nt):
                    if reuse_cb_as_b:
                        if s_aligned:
                            T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                            T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], CB_sh)
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                if t < S:
                                    C_sh[l, n] = C[bx, t, gx, nt * BN + n]
                                    CB_sh[l, n] = Bp[bx, t, gx, nt * BN + n]
                                else:
                                    C_sh[l, n] = T.Cast(ts, 0.0)
                                    CB_sh[l, n] = T.Cast(ts, 0.0)
                        T.sync_threads()
                        T.tcgen05_gemm(C_sh, CB_sh, cb_tmem, transpose_B=True, clear_accum=(nt == 0), mbar=mbar_cb[0])
                    else:
                        if s_aligned:
                            T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                            T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], B_sh)
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                if t < S:
                                    C_sh[l, n] = C[bx, t, gx, nt * BN + n]
                                    B_sh[l, n] = Bp[bx, t, gx, nt * BN + n]
                                else:
                                    C_sh[l, n] = T.Cast(ts, 0.0)
                                    B_sh[l, n] = T.Cast(ts, 0.0)
                        T.sync_threads()
                        T.tcgen05_gemm(C_sh, B_sh, cb_tmem, transpose_B=True, clear_accum=(nt == 0), mbar=mbar_cb[0])
                    T.mbarrier_wait_parity(mbar_cb[0], p_cb)
                    p_cb = p_cb ^ 1
                    T.sync_threads()

                # Pass 1: per-head output reading exact FP32 CB_raw from cb_tmem
                for r in T.serial(hr):
                    hx = hgx * hr + r
                    d_val = D[hx]
                    for l in T.Parallel(L):
                        t = cx * L + l
                        da_l = dA_cumsum[bx, hx, cx, l]
                        aux_f32_sh[0, l] = da_l
                        aux_f32_sh[1, l] = T.if_then_else(
                            (t < S) & (aux_i32_sh[0, l] >= 0),
                            Dt[bx, T.min(t, S - 1), hx],
                            0.0,
                        )
                        aux_f32_sh[2, l] = T.exp2(T.min(da_l, exp_cap) * log2e) * aux_f32_sh[4, l]
                    T.sync_threads()

                    T.copy(cb_tmem, cb_local)
                    for i, j in T.Parallel(L, L):
                        if (i >= j) & (aux_i32_sh[1, i] == aux_i32_sh[1, j]):
                            decay = T.exp2(T.min(aux_f32_sh[0, i] - aux_f32_sh[0, j], exp_cap) * log2e)
                            CB_sh[i, j] = T.Cast(
                                ts,
                                cb_local[i, j] * decay * aux_f32_sh[1, j] * aux_f32_sh[3, i] * aux_f32_sh[3, j],
                            )
                        else:
                            CB_sh[i, j] = T.Cast(ts, 0.0)
                    T.sync_threads()

                    for pt in T.serial(num_pt):
                        if s_aligned:
                            T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_sh)
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                if t < S:
                                    X_sh[l, p] = X[bx, t, hx, pt * BP + p]
                                else:
                                    X_sh[l, p] = T.Cast(ts, 0.0)

                        for nt in T.serial(num_nt):
                            if not preload_c:
                                if s_aligned:
                                    T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                                else:
                                    for l, n in T.Parallel(L, BN):
                                        t = cx * L + l
                                        if t < S:
                                            C_sh[l, n] = C[bx, t, gx, nt * BN + n]
                                        else:
                                            C_sh[l, n] = T.Cast(ts, 0.0)
                            for p, n in T.Parallel(BP, BN):
                                if state_matches_ts:
                                    H_sh[p, n] = PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n]
                                else:
                                    H_sh[p, n] = T.Cast(ts, PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n])
                            T.sync_threads()
                            T.tcgen05_gemm(
                                C_sh, H_sh, o_tmem, transpose_B=True, clear_accum=(nt == 0), mbar=mbar_inter[0]
                            )
                            T.mbarrier_wait_parity(mbar_inter[0], p_inter)
                            p_inter = p_inter ^ 1
                            if not preload_c:
                                T.sync_threads()

                        T.copy(o_tmem, o_inter_f)
                        T.sync_threads()
                        T.tcgen05_gemm(CB_sh, X_sh, o_tmem, clear_accum=True, mbar=mbar_intra[0])
                        T.mbarrier_wait_parity(mbar_intra[0], p_intra)
                        p_intra = p_intra ^ 1
                        T.copy(o_tmem, o_intra_f)

                        if s_aligned:
                            for l, p in T.Parallel(L, BP):
                                y_val = (
                                    o_inter_f[l, p] * aux_f32_sh[2, l]
                                    + o_intra_f[l, p]
                                    + d_val * T.Cast(accum, X_sh[l, p])
                                ) * aux_f32_sh[3, l]
                                Y[bx, cx * L + l, hx, pt * BP + p] = T.Cast(ts, y_val)
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                if t < S:
                                    y_val = (
                                        o_inter_f[l, p] * aux_f32_sh[2, l]
                                        + o_intra_f[l, p]
                                        + d_val * T.Cast(accum, X_sh[l, p])
                                    ) * aux_f32_sh[3, l]
                                    Y[bx, t, hx, pt * BP + p] = T.Cast(ts, y_val)
                        T.sync_threads()

        return ssm2_chunk_output_sm100_tmem_seg

    @T.prim_func
    def ssm2_chunk_output_sm100_tmem(
        X: T.Tensor((B, S, H, P), ts),
        Bp: T.Tensor((B, S, G, N_), ts),
        C: T.Tensor((B, S, G, N_), ts),
        D: T.Tensor((H,), accum),
        Dt: T.Tensor((B, S, H), accum),
        dA_cumsum: T.Tensor((B, H, NC, L), accum),
        PrevStates: T.Tensor((B, H, NC, P, N_), st_ts),
        Y: T.Tensor((B, S, H, P), ts),
    ):
        with T.Kernel(NC, num_hg, B, threads=eff_threads) as (cx, hgx, bx):
            gx = hgx // sub_per_group

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples)
            CB_sh = T.alloc_shared((L, L), ts)
            C_sh = T.alloc_shared((L, BN), ts)
            if not reuse_cb_as_b:
                B_sh = T.alloc_shared((L, BN), ts)
            X_sh = T.alloc_shared((L, BP), ts)
            H_sh = T.alloc_shared((BP, BN), ts)

            # Auxiliary 1D SMEM packed into 1024B-aligned 2D buffer LAST:
            # aux_f32_sh: [0]=dA_cs, [1]=dt, [2]=decay_h
            aux_f32_sh = T.alloc_shared((4, L), accum)

            # Uniform 128-row Blackwell TMEM accumulators (192 cols <= 512)
            cb_tmem = T.alloc_tmem((L, L), accum)
            o_tmem = T.alloc_tmem((L, BP), accum)
            mbar_cb = T.alloc_barrier(1)
            mbar_inter = T.alloc_barrier(1)
            mbar_intra = T.alloc_barrier(1)
            p_cb = T.alloc_var("int32")
            p_cb = 0
            p_inter = T.alloc_var("int32")
            p_inter = 0
            p_intra = T.alloc_var("int32")
            p_intra = 0

            cb_local = T.alloc_fragment((L, L), accum)
            o_inter_f = T.alloc_fragment((L, BP), accum)
            o_intra_f = T.alloc_fragment((L, BP), accum)
            _head_ref = T.alloc_fragment((1,), accum)
            _group_ref = T.alloc_fragment((1,), accum)
            _head_ref[0] = H
            _group_ref[0] = G

            d_val = T.alloc_var("float32")

            # Pass 0: exact FP32 CB_raw = C @ B^T ONCE into persistent cb_tmem
            for nt in T.serial(num_nt):
                if reuse_cb_as_b:
                    if s_aligned:
                        T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                        T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], CB_sh)
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            if t < S:
                                C_sh[l, n] = C[bx, t, gx, nt * BN + n]
                                CB_sh[l, n] = Bp[bx, t, gx, nt * BN + n]
                            else:
                                C_sh[l, n] = T.Cast(ts, 0.0)
                                CB_sh[l, n] = T.Cast(ts, 0.0)
                    T.sync_threads()
                    T.tcgen05_gemm(C_sh, CB_sh, cb_tmem, transpose_B=True, clear_accum=(nt == 0), mbar=mbar_cb[0])
                else:
                    if s_aligned:
                        T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                        T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], B_sh)
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            if t < S:
                                C_sh[l, n] = C[bx, t, gx, nt * BN + n]
                                B_sh[l, n] = Bp[bx, t, gx, nt * BN + n]
                            else:
                                C_sh[l, n] = T.Cast(ts, 0.0)
                                B_sh[l, n] = T.Cast(ts, 0.0)
                    T.sync_threads()
                    T.tcgen05_gemm(C_sh, B_sh, cb_tmem, transpose_B=True, clear_accum=(nt == 0), mbar=mbar_cb[0])
                T.mbarrier_wait_parity(mbar_cb[0], p_cb)
                p_cb = p_cb ^ 1
                T.sync_threads()

            # Pass 1: per-head output reading exact FP32 CB_raw from cb_tmem
            for r in T.serial(hr):
                hx = hgx * hr + r
                d_val = D[hx]
                for l in T.Parallel(L):
                    t = cx * L + l
                    da_l = dA_cumsum[bx, hx, cx, l]
                    aux_f32_sh[0, l] = da_l
                    aux_f32_sh[1, l] = T.if_then_else(t < S, Dt[bx, T.min(t, S - 1), hx], 0.0)
                    aux_f32_sh[2, l] = T.exp2(T.min(da_l, exp_cap) * log2e)
                T.sync_threads()

                T.copy(cb_tmem, cb_local)
                for i, j in T.Parallel(L, L):
                    if i >= j:
                        decay = T.exp2(T.min(aux_f32_sh[0, i] - aux_f32_sh[0, j], exp_cap) * log2e)
                        CB_sh[i, j] = T.Cast(ts, cb_local[i, j] * decay * aux_f32_sh[1, j])
                    else:
                        CB_sh[i, j] = T.Cast(ts, 0.0)
                T.sync_threads()

                for pt in T.serial(num_pt):
                    if s_aligned:
                        T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_sh)
                    else:
                        for l, p in T.Parallel(L, BP):
                            t = cx * L + l
                            if t < S:
                                X_sh[l, p] = X[bx, t, hx, pt * BP + p]
                            else:
                                X_sh[l, p] = T.Cast(ts, 0.0)

                    for nt in T.serial(num_nt):
                        if not preload_c:
                            if s_aligned:
                                T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                            else:
                                for l, n in T.Parallel(L, BN):
                                    t = cx * L + l
                                    if t < S:
                                        C_sh[l, n] = C[bx, t, gx, nt * BN + n]
                                    else:
                                        C_sh[l, n] = T.Cast(ts, 0.0)
                        for p, n in T.Parallel(BP, BN):
                            if state_matches_ts:
                                H_sh[p, n] = PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n]
                            else:
                                H_sh[p, n] = T.Cast(ts, PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n])
                        T.sync_threads()
                        T.tcgen05_gemm(C_sh, H_sh, o_tmem, transpose_B=True, clear_accum=(nt == 0), mbar=mbar_inter[0])
                        T.mbarrier_wait_parity(mbar_inter[0], p_inter)
                        p_inter = p_inter ^ 1
                        if not preload_c:
                            T.sync_threads()

                    T.copy(o_tmem, o_inter_f)
                    T.sync_threads()
                    T.tcgen05_gemm(CB_sh, X_sh, o_tmem, clear_accum=True, mbar=mbar_intra[0])
                    T.mbarrier_wait_parity(mbar_intra[0], p_intra)
                    p_intra = p_intra ^ 1
                    T.copy(o_tmem, o_intra_f)

                    if s_aligned:
                        for l, p in T.Parallel(L, BP):
                            y_val = (
                                o_inter_f[l, p] * aux_f32_sh[2, l] + o_intra_f[l, p] + d_val * T.Cast(accum, X_sh[l, p])
                            )
                            Y[bx, cx * L + l, hx, pt * BP + p] = T.Cast(ts, y_val)
                    else:
                        for l, p in T.Parallel(L, BP):
                            t = cx * L + l
                            if t < S:
                                y_val = (
                                    o_inter_f[l, p] * aux_f32_sh[2, l]
                                    + o_intra_f[l, p]
                                    + d_val * T.Cast(accum, X_sh[l, p])
                                )
                                Y[bx, t, hx, pt * BP + p] = T.Cast(ts, y_val)
                    T.sync_threads()

    return ssm2_chunk_output_sm100_tmem


def make_chunk_bwd_dh_out_sm100_tmem_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    dtype,
    has_segment_ids: bool = False,
    threads: int = 128,
):
    """Build Blackwell SM100 TMEM + ``tcgen05`` Chunked SSD Backward Stage 1 (``dH_out``).

    Mirror of :func:`make_chunk_cumsum_and_states_sm100_tmem_prim_func`. When
    ``N % 128 == 0`` (e.g. Nemotron-3.5 ``P=64, N=128``), preloads ``C_sh
    (128, 128)`` once across all ``hr`` heads, computes ``C^T @ dY_scaled``
    into 128-row ``dh_tmem (128, 64)`` via native ``128x64x128`` ``tcgen05.mma``
    (``transpose_A=True``), and transposes through FP32 ``dH_out_sh (64, 128)``
    for 128-byte coalesced stores (81 KiB SMEM non-seg / 82 KiB seg -> 2 CTAs/SM).

    Args:
        batch: Batch size ``B``.
        seq_len: Sequence length ``S``.
        num_heads: Number of heads ``H``.
        n_groups: Number of B/C groups ``G``.
        head_dim: Per-head feature dimension ``P`` (divisible by 64).
        ssm_state_size: SSM state size ``N`` (divisible by 64).
        chunk_size: Chunk length ``L`` (must be 128).
        dtype: Input/output activation dtype (``float16`` or ``bfloat16``).
        has_segment_ids: When ``True``, accept ``SegIds (B, S)`` int32.
        threads: CUDA threads per CTA (default 128).

    Returns:
        ``@T.prim_func`` with identical buffer contract to
        :func:`make_chunk_bwd_dh_out_prim_func`.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, H, G, P, N_ = int(batch), int(seq_len), int(num_heads), int(n_groups), int(head_dim), int(ssm_state_size)
    L = int(chunk_size)
    eff_threads = int(threads)
    _validate_sm100_tmem_ssm2_args(
        ts=ts,
        chunk_size=L,
        head_dim=P,
        ssm_state_size=N_,
        threads=eff_threads,
        kernel_name="ssm2_chunk_bwd_dh_out_sm100_tmem",
    )

    NC = math.ceil(S / L)
    repeat = H // G
    hr = repeat
    while hr > 1 and (hr % 2 == 0) and (NC * (H // hr) * B < 512):
        hr //= 2
    num_hg = H // hr
    sub_per_group = repeat // hr

    transpose_out = (N_ % 128) == 0
    if transpose_out:
        BP = 64
        BN = 128
        TMEM_M = 128
        TMEM_N = 64
    elif (P % 128) == 0:
        BP = 128
        BN = 64
        TMEM_M = 128
        TMEM_N = 64
    else:
        BP = 64
        BN = 64
        TMEM_M = 64
        TMEM_N = 64

    num_pt = P // BP
    num_nt = N_ // BN
    s_aligned = (S % L) == 0
    preload_c = (hr > 1) and (num_nt == 1)
    log2e = _LOG2E
    exp_cap = _EXP_CLAMP_MAX

    if has_segment_ids:

        @T.prim_func
        def ssm2_chunk_bwd_dh_out_sm100_tmem_seg(
            dY: T.Tensor((B, S, H, P), ts),
            C: T.Tensor((B, S, G, N_), ts),
            dA_cumsum: T.Tensor((B, H, NC, L), accum),
            SegIds: T.Tensor((B, S), "int32"),
            dH_out: T.Tensor((B, H, NC, P, N_), accum),
        ):
            with T.Kernel(NC, num_hg, B, threads=eff_threads) as (cx, hgx, bx):
                tid = T.get_thread_binding(0)
                gx = hgx // sub_per_group

                # 2D SMEM tiles allocated FIRST (all exact 1024B multiples)
                C_sh = T.alloc_shared((L, BN), ts)
                dY_sc_sh = T.alloc_shared((L, BP), ts)
                if transpose_out:
                    dH_out_sh = T.alloc_shared((BP, BN), accum)

                # Auxiliary 1D SMEM packed into 1024B-aligned 2D buffers LAST:
                # aux_f32_sh: [0]=decay_h, [1]=first_run_f
                # aux_i32_sh: [0]=seg
                aux_f32_sh = T.alloc_shared((2, L), accum)
                aux_i32_sh = T.alloc_shared((2, L), "int32")

                dh_tmem = T.alloc_tmem((TMEM_M, TMEM_N), accum)
                dh_local = T.alloc_fragment((TMEM_M, TMEM_N), accum)
                mbar_dh = T.alloc_barrier(1)
                p_dh = T.alloc_var("int32")
                p_dh = 0

                _head_ref = T.alloc_fragment((1,), accum)
                _group_ref = T.alloc_fragment((1,), accum)
                _head_ref[0] = H
                _group_ref[0] = G

                cur_seg = T.alloc_var("int32")
                prev_seg = T.alloc_var("int32")
                cur_run = T.alloc_var("int32")
                chunk_seen = T.alloc_var("int32")

                for l in T.Parallel(L):
                    t = cx * L + l
                    aux_i32_sh[0, l] = T.if_then_else(t < S, T.Cast("int32", SegIds[bx, T.min(t, S - 1)]), -1)
                T.sync_threads()

                if tid == 0:
                    cur_run = 0
                    chunk_seen = 0
                    prev_seg = -1
                    for l in T.serial(L):
                        cur_seg = aux_i32_sh[0, l]
                        if cur_seg >= 0:
                            if (chunk_seen != 0) & (cur_seg != prev_seg):
                                cur_run = cur_run + 1
                            chunk_seen = 1
                            prev_seg = cur_seg
                            aux_f32_sh[1, l] = T.if_then_else(cur_run == 0, 1.0, 0.0)
                        else:
                            prev_seg = -1
                            aux_f32_sh[1, l] = 0.0
                T.sync_threads()
                if preload_c:
                    if s_aligned:
                        T.copy(C[bx, cx * L : (cx + 1) * L, gx, 0:BN], C_sh)
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            if t < S:
                                C_sh[l, n] = C[bx, t, gx, n]
                            else:
                                C_sh[l, n] = T.Cast(ts, 0.0)
                    T.sync_threads()

                for r in T.serial(hr):
                    hx = hgx * hr + r
                    for l in T.Parallel(L):
                        aux_f32_sh[0, l] = T.exp2(T.min(dA_cumsum[bx, hx, cx, l], exp_cap) * log2e) * aux_f32_sh[1, l]
                    T.sync_threads()

                    for pt in T.serial(num_pt):
                        if s_aligned:
                            T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], dY_sc_sh)
                            T.sync_threads()
                            for l, p in T.Parallel(L, BP):
                                dY_sc_sh[l, p] = T.Cast(ts, T.Cast(accum, dY_sc_sh[l, p]) * aux_f32_sh[0, l])
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                if t < S:
                                    dY_sc_sh[l, p] = T.Cast(
                                        ts,
                                        T.Cast(accum, dY[bx, t, hx, pt * BP + p]) * aux_f32_sh[0, l],
                                    )
                                else:
                                    dY_sc_sh[l, p] = T.Cast(ts, 0.0)
                        T.sync_threads()

                        if preload_c:
                            if transpose_out:
                                T.tcgen05_gemm(
                                    C_sh, dY_sc_sh, dh_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh[0]
                                )
                                T.mbarrier_wait_parity(mbar_dh[0], p_dh)
                                p_dh = p_dh ^ 1
                                T.copy(dh_tmem, dh_local)
                                for n, p in T.Parallel(BN, BP):
                                    dH_out_sh[p, n] = dh_local[n, p]
                                T.sync_threads()
                                for p, n in T.Parallel(BP, BN):
                                    dH_out[bx, hx, cx, pt * BP + p, n] = dH_out_sh[p, n]
                            else:
                                T.tcgen05_gemm(
                                    dY_sc_sh, C_sh, dh_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh[0]
                                )
                                T.mbarrier_wait_parity(mbar_dh[0], p_dh)
                                p_dh = p_dh ^ 1
                                T.copy(dh_tmem, dh_local)
                                for p, n in T.Parallel(BP, BN):
                                    dH_out[bx, hx, cx, pt * BP + p, n] = dh_local[p, n]
                            T.sync_threads()
                        else:
                            for nt in T.serial(num_nt):
                                if s_aligned:
                                    T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                                else:
                                    for l, n in T.Parallel(L, BN):
                                        t = cx * L + l
                                        if t < S:
                                            C_sh[l, n] = C[bx, t, gx, nt * BN + n]
                                        else:
                                            C_sh[l, n] = T.Cast(ts, 0.0)
                                T.sync_threads()

                                if transpose_out:
                                    T.tcgen05_gemm(
                                        C_sh, dY_sc_sh, dh_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh[0]
                                    )
                                    T.mbarrier_wait_parity(mbar_dh[0], p_dh)
                                    p_dh = p_dh ^ 1
                                    T.copy(dh_tmem, dh_local)
                                    for n, p in T.Parallel(BN, BP):
                                        dH_out_sh[p, n] = dh_local[n, p]
                                    T.sync_threads()
                                    for p, n in T.Parallel(BP, BN):
                                        dH_out[bx, hx, cx, pt * BP + p, nt * BN + n] = dH_out_sh[p, n]
                                else:
                                    T.tcgen05_gemm(
                                        dY_sc_sh, C_sh, dh_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh[0]
                                    )
                                    T.mbarrier_wait_parity(mbar_dh[0], p_dh)
                                    p_dh = p_dh ^ 1
                                    T.copy(dh_tmem, dh_local)
                                    for p, n in T.Parallel(BP, BN):
                                        dH_out[bx, hx, cx, pt * BP + p, nt * BN + n] = dh_local[p, n]
                                T.sync_threads()

        return ssm2_chunk_bwd_dh_out_sm100_tmem_seg

    @T.prim_func
    def ssm2_chunk_bwd_dh_out_sm100_tmem(
        dY: T.Tensor((B, S, H, P), ts),
        C: T.Tensor((B, S, G, N_), ts),
        dA_cumsum: T.Tensor((B, H, NC, L), accum),
        dH_out: T.Tensor((B, H, NC, P, N_), accum),
    ):
        with T.Kernel(NC, num_hg, B, threads=eff_threads) as (cx, hgx, bx):
            gx = hgx // sub_per_group

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples)
            C_sh = T.alloc_shared((L, BN), ts)
            dY_sc_sh = T.alloc_shared((L, BP), ts)
            if transpose_out:
                dH_out_sh = T.alloc_shared((BP, BN), accum)

            # Auxiliary 1D SMEM packed into 1024B-aligned 2D buffer LAST:
            # aux_f32_sh: [0]=decay_h
            aux_f32_sh = T.alloc_shared((2, L), accum)

            dh_tmem = T.alloc_tmem((TMEM_M, TMEM_N), accum)
            dh_local = T.alloc_fragment((TMEM_M, TMEM_N), accum)
            mbar_dh = T.alloc_barrier(1)
            p_dh = T.alloc_var("int32")
            p_dh = 0

            _head_ref = T.alloc_fragment((1,), accum)
            _group_ref = T.alloc_fragment((1,), accum)
            _head_ref[0] = H
            _group_ref[0] = G

            if preload_c:
                if s_aligned:
                    T.copy(C[bx, cx * L : (cx + 1) * L, gx, 0:BN], C_sh)
                else:
                    for l, n in T.Parallel(L, BN):
                        t = cx * L + l
                        if t < S:
                            C_sh[l, n] = C[bx, t, gx, n]
                        else:
                            C_sh[l, n] = T.Cast(ts, 0.0)
                T.sync_threads()

            for r in T.serial(hr):
                hx = hgx * hr + r
                for l in T.Parallel(L):
                    aux_f32_sh[0, l] = T.exp2(T.min(dA_cumsum[bx, hx, cx, l], exp_cap) * log2e)
                T.sync_threads()

                for pt in T.serial(num_pt):
                    if s_aligned:
                        T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], dY_sc_sh)
                        T.sync_threads()
                        for l, p in T.Parallel(L, BP):
                            dY_sc_sh[l, p] = T.Cast(ts, T.Cast(accum, dY_sc_sh[l, p]) * aux_f32_sh[0, l])
                    else:
                        for l, p in T.Parallel(L, BP):
                            t = cx * L + l
                            if t < S:
                                dY_sc_sh[l, p] = T.Cast(
                                    ts,
                                    T.Cast(accum, dY[bx, t, hx, pt * BP + p]) * aux_f32_sh[0, l],
                                )
                            else:
                                dY_sc_sh[l, p] = T.Cast(ts, 0.0)
                    T.sync_threads()

                    if preload_c:
                        if transpose_out:
                            T.tcgen05_gemm(C_sh, dY_sc_sh, dh_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh[0])
                            T.mbarrier_wait_parity(mbar_dh[0], p_dh)
                            p_dh = p_dh ^ 1
                            T.copy(dh_tmem, dh_local)
                            for n, p in T.Parallel(BN, BP):
                                dH_out_sh[p, n] = dh_local[n, p]
                            T.sync_threads()
                            for p, n in T.Parallel(BP, BN):
                                dH_out[bx, hx, cx, pt * BP + p, n] = dH_out_sh[p, n]
                        else:
                            T.tcgen05_gemm(dY_sc_sh, C_sh, dh_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh[0])
                            T.mbarrier_wait_parity(mbar_dh[0], p_dh)
                            p_dh = p_dh ^ 1
                            T.copy(dh_tmem, dh_local)
                            for p, n in T.Parallel(BP, BN):
                                dH_out[bx, hx, cx, pt * BP + p, n] = dh_local[p, n]
                        T.sync_threads()
                    else:
                        for nt in T.serial(num_nt):
                            if s_aligned:
                                T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                            else:
                                for l, n in T.Parallel(L, BN):
                                    t = cx * L + l
                                    if t < S:
                                        C_sh[l, n] = C[bx, t, gx, nt * BN + n]
                                    else:
                                        C_sh[l, n] = T.Cast(ts, 0.0)
                            T.sync_threads()

                            if transpose_out:
                                T.tcgen05_gemm(
                                    C_sh, dY_sc_sh, dh_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh[0]
                                )
                                T.mbarrier_wait_parity(mbar_dh[0], p_dh)
                                p_dh = p_dh ^ 1
                                T.copy(dh_tmem, dh_local)
                                for n, p in T.Parallel(BN, BP):
                                    dH_out_sh[p, n] = dh_local[n, p]
                                T.sync_threads()
                                for p, n in T.Parallel(BP, BN):
                                    dH_out[bx, hx, cx, pt * BP + p, nt * BN + n] = dH_out_sh[p, n]
                            else:
                                T.tcgen05_gemm(
                                    dY_sc_sh, C_sh, dh_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh[0]
                                )
                                T.mbarrier_wait_parity(mbar_dh[0], p_dh)
                                p_dh = p_dh ^ 1
                                T.copy(dh_tmem, dh_local)
                                for p, n in T.Parallel(BP, BN):
                                    dH_out[bx, hx, cx, pt * BP + p, nt * BN + n] = dh_local[p, n]
                            T.sync_threads()

    return ssm2_chunk_bwd_dh_out_sm100_tmem


def make_chunk_bwd_db_dc_sm100_tmem_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    dtype,
    bc_out_dtype=None,
    state_dtype=None,
    has_segment_ids: bool = False,
    threads: int = 256,
):
    """Build Blackwell SM100 TMEM + ``tcgen05`` Backward Stage 3a (``dB``, ``dC``, ``ds1``, ``dS_inter``).

    Executes all five GEMMs on two uniform 128-row Blackwell TMEM accumulators
    (``mat_tmem (128, 128)`` + ``inter_tmem (128, BN)`` = 256 or 192 TMEM cols
    <= 512) with five dedicated phase-tracked mbarriers and 1024-byte-aligned
    SMEM:

    * **Single-pass fused path** when ``N in {64, 128}`` (``single_nt == True``,
      e.g. Nemotron-3.5 ``H=64/128, P=64, G=8, N=128``): reads ``dY``, ``X``,
      ``Dt``, and ``dA_cumsum`` **ONCE** per head instead of twice (cutting HBM
      reads by ~2x), preloads ``C_sh`` once before ``for r``, keeps both
      ``dC_g_acc`` and ``dB_g_acc`` in registers (eliminating per-head FP32
      SMEM read-modify-writes), overlaps ``dY @ X^T`` with coalesced
      ``PrevStates``/``dZ`` loads, overlaps ``dY @ PrevStates`` with the
      lower-triangular ``exp2`` + bank-conflict-free swizzled ``acc_f32_sh``
      accumulation, overlaps ``X @ dZ`` with a bank-conflict-free 256-thread
      ``PrevStates * dZ`` dot product + 16-way parallel reduction, and stages
      ``dC_g``/``dBp_g`` through SMEM for 128-byte coalesced stores (eliminating
      TMEM ``32x32b`` row-strided global scatter stores).
    * **Multi-``nt`` path** when ``N >= 256``: keeps ``dB_g_acc`` in registers
      so swizzled ``acc_f32_sh`` stays intact across ``nt`` tiles (eliminating
      in-place ``dCB_sh`` transpose round-trips), uses dual TMEM + separate
      ``dZ_sh`` SMEM + 16-way parallel ``dS_inter`` reduction, and stages
      BF16/FP16 ``dC_g``/``dBp_g`` stores through ``C_sh`` via ``T.copy``.

    Args:
        batch: Batch size ``B``.
        seq_len: Sequence length ``S``.
        num_heads: Number of heads ``H``.
        n_groups: Number of B/C groups ``G``.
        head_dim: Per-head feature dimension ``P`` (divisible by 64).
        ssm_state_size: SSM state size ``N`` (divisible by 64).
        chunk_size: Chunk length ``L`` (must be 128).
        dtype: Input activation dtype (``float16`` or ``bfloat16``).
        bc_out_dtype: Output dtype for ``dBp_g`` and ``dC_g`` (defaults to ``float32``).
        state_dtype: Storage dtype of ``PrevStates`` and ``dZ`` (defaults to ``float32``).
        has_segment_ids: When ``True``, accept ``SegIds (B, S)`` int32.
        threads: CUDA threads per CTA (default 256).

    Returns:
        ``@T.prim_func`` with identical buffer contract to
        :func:`make_chunk_bwd_db_dc_prim_func`.
    """
    ts = _dtype_str(dtype)
    ts_bc = "float32"
    if bc_out_dtype is not None:
        ts_bc = _dtype_str(bc_out_dtype)
    bc_matches_ts = ts_bc == ts
    accum = "float32"
    st_ts = accum
    if state_dtype is not None:
        st_ts = _dtype_str(state_dtype)
    state_matches_ts = st_ts == ts
    B, S, H, G, P, N_ = int(batch), int(seq_len), int(num_heads), int(n_groups), int(head_dim), int(ssm_state_size)
    L = int(chunk_size)
    eff_threads = int(threads)
    _validate_sm100_tmem_ssm2_args(
        ts=ts,
        chunk_size=L,
        head_dim=P,
        ssm_state_size=N_,
        threads=eff_threads,
        kernel_name="ssm2_chunk_bwd_db_dc_sm100_tmem",
    )

    NC = math.ceil(S / L)
    repeat = H // G
    BP = 64
    BN = 64
    if (N_ % 128) == 0:
        BN = 128
    bn_is_128 = BN == 128
    num_pt = P // BP
    num_nt = N_ // BN
    single_pt = num_pt == 1
    single_nt = num_nt == 1
    s_aligned = (S % L) == 0
    t_per_row = eff_threads // BP
    cols_per_t = BN // t_per_row
    log2e = _LOG2E
    exp_cap = _EXP_CLAMP_MAX

    if has_segment_ids:

        @T.prim_func
        def ssm2_chunk_bwd_db_dc_sm100_tmem_seg(
            X: T.Tensor((B, S, H, P), ts),
            Bp: T.Tensor((B, S, G, N_), ts),
            C: T.Tensor((B, S, G, N_), ts),
            Dt: T.Tensor((B, S, H), accum),
            dA_cumsum: T.Tensor((B, H, NC, L), accum),
            PrevStates: T.Tensor((B, H, NC, P, N_), st_ts),
            dY: T.Tensor((B, S, H, P), ts),
            dZ: T.Tensor((B, H, NC, P, N_), st_ts),
            SegIds: T.Tensor((B, S), "int32"),
            dBp_g: T.Tensor((B, S, G, N_), ts_bc),
            dC_g: T.Tensor((B, S, G, N_), ts_bc),
            ds1_out: T.Tensor((B, H, NC, L), accum),
            dS_inter: T.Tensor((B, H, NC), accum),
        ):
            with T.Kernel(NC, G, B, threads=eff_threads) as (cx, gx, bx):
                tid = T.get_thread_binding(0)

                # 2D SMEM tiles allocated FIRST (all exact 1024B multiples)
                dCB_sh = T.alloc_shared((L, L), ts)
                C_sh = T.alloc_shared((L, BN), ts)
                A_lp_sh = T.alloc_shared((L, BP), ts)
                X_lp_sh = T.alloc_shared((L, BP), ts)
                H_sh = T.alloc_shared((BP, BN), ts)
                dZ_sh = T.alloc_shared((BP, BN), ts)
                acc_f32_sh = T.alloc_shared((L, L), accum)

                # Auxiliary 1D SMEM packed into 1024B-aligned 2D buffers LAST:
                # aux_f32_sh: [0]=dA_cs, [1]=dt, [2]=decay_h, [3]=scale_b,
                #             [4]=dS_part_lo, [5]=dS_part_hi, [6]=ds1_tmp,
                #             [7]=dS_warp, [8]=valid_f, [9]=first_run_f,
                #             [10]=last_run_f, [11]=pad
                # aux_i32_sh: [0]=seg, [1]=run_id, [2, 0]=last_run
                aux_f32_sh = T.alloc_shared((12, L), accum)
                aux_i32_sh = T.alloc_shared((4, L), "int32")

                # Dual uniform 128-row Blackwell TMEM accumulators (256 or 192 cols <= 512)
                mat_tmem = T.alloc_tmem((L, L), accum)
                inter_tmem = T.alloc_tmem((L, BN), accum)
                mbar_dyx = T.alloc_barrier(1)
                mbar_dc_intra = T.alloc_barrier(1)
                mbar_db_intra = T.alloc_barrier(1)
                mbar_dc_inter = T.alloc_barrier(1)
                mbar_db_inter = T.alloc_barrier(1)
                p_dyx = T.alloc_var("int32")
                p_dyx = 0
                p_dc_intra = T.alloc_var("int32")
                p_dc_intra = 0
                p_db_intra = T.alloc_var("int32")
                p_db_intra = 0
                p_dc_inter = T.alloc_var("int32")
                p_dc_inter = 0
                p_db_inter = T.alloc_var("int32")
                p_db_inter = 0

                # Register fragments (193 regs/thr at BN=128, threads=256 -> zero spill)
                tile128_f = T.alloc_fragment((L, L), accum)
                if not bn_is_128:
                    tile_bn_f = T.alloc_fragment((L, BN), accum)
                dC_g_acc = T.alloc_fragment((L, BN), accum)
                dB_g_acc = T.alloc_fragment((L, BN), accum)
                if not single_pt:
                    ds1_acc_f = T.alloc_fragment((L,), accum)
                ds1_row_f = T.alloc_fragment((L,), accum)
                _head_ref = T.alloc_fragment((1,), accum)
                _head_ref[0] = H

                dA_end = T.alloc_var("float32")
                ds_dot_acc = T.alloc_var("float32")
                ds_p = T.alloc_var("float32")
                dS_total = T.alloc_var("float32")
                dS_scaled = T.alloc_var("float32")
                cur_seg = T.alloc_var("int32")
                prev_seg = T.alloc_var("int32")
                cur_run = T.alloc_var("int32")
                chunk_seen = T.alloc_var("int32")
                last_run_v = T.alloc_var("int32")

                for l in T.Parallel(L):
                    t = cx * L + l
                    aux_i32_sh[0, l] = T.if_then_else(t < S, T.Cast("int32", SegIds[bx, T.min(t, S - 1)]), -1)
                T.sync_threads()

                if tid == 0:
                    cur_run = 0
                    chunk_seen = 0
                    prev_seg = -1
                    for l in T.serial(L):
                        cur_seg = aux_i32_sh[0, l]
                        if cur_seg >= 0:
                            if (chunk_seen != 0) & (cur_seg != prev_seg):
                                cur_run = cur_run + 1
                            chunk_seen = 1
                            prev_seg = cur_seg
                            aux_f32_sh[8, l] = 1.0
                            aux_f32_sh[9, l] = T.if_then_else(cur_run == 0, 1.0, 0.0)
                        else:
                            prev_seg = -1
                            aux_f32_sh[8, l] = 0.0
                            aux_f32_sh[9, l] = 0.0
                        aux_i32_sh[1, l] = cur_run
                    aux_i32_sh[2, 0] = cur_run
                T.sync_threads()

                last_run_v = aux_i32_sh[2, 0]
                for l in T.Parallel(L):
                    aux_f32_sh[10, l] = T.if_then_else(aux_i32_sh[1, l] == last_run_v, aux_f32_sh[8, l], 0.0)
                for i, j in T.Parallel(L, L):
                    acc_f32_sh[i, j] = 0.0

                if single_nt:
                    # Fused single-pass: preload C_sh once, read dY/X/Dt/dA ONCE per head
                    T.clear(dC_g_acc)
                    T.clear(dB_g_acc)
                    if s_aligned:
                        T.copy(C[bx, cx * L : (cx + 1) * L, gx, 0:BN], C_sh)
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            if t < S:
                                C_sh[l, n] = C[bx, t, gx, n]
                            else:
                                C_sh[l, n] = T.Cast(ts, 0.0)
                    T.sync_threads()

                    for r in T.serial(repeat):
                        hx = gx * repeat + r
                        for l in T.Parallel(L):
                            t = cx * L + l
                            aux_f32_sh[0, l] = dA_cumsum[bx, hx, cx, l]
                            aux_f32_sh[1, l] = T.if_then_else(
                                (t < S) & (aux_i32_sh[0, l] >= 0),
                                Dt[bx, T.min(t, S - 1), hx],
                                0.0,
                            )
                        T.sync_threads()
                        dA_end = aux_f32_sh[0, L - 1]
                        for l in T.Parallel(L):
                            aux_f32_sh[2, l] = T.exp2(T.min(aux_f32_sh[0, l], exp_cap) * log2e) * aux_f32_sh[9, l]
                            aux_f32_sh[3, l] = (
                                aux_f32_sh[1, l]
                                * T.exp2(T.min(dA_end - aux_f32_sh[0, l], exp_cap) * log2e)
                                * aux_f32_sh[10, l]
                            )
                        T.sync_threads()

                        ds_dot_acc = 0.0
                        if not single_pt:
                            T.clear(ds1_acc_f)
                        for pt in T.serial(num_pt):
                            if s_aligned:
                                T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], A_lp_sh)
                                T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_lp_sh)
                                T.sync_threads()
                                for l, p in T.Parallel(L, BP):
                                    vf = aux_f32_sh[8, l]
                                    A_lp_sh[l, p] = T.Cast(ts, T.Cast(accum, A_lp_sh[l, p]) * vf)
                                    X_lp_sh[l, p] = T.Cast(ts, T.Cast(accum, X_lp_sh[l, p]) * vf)
                            else:
                                for l, p in T.Parallel(L, BP):
                                    t = cx * L + l
                                    if t < S:
                                        vf = aux_f32_sh[8, l]
                                        A_lp_sh[l, p] = T.Cast(ts, T.Cast(accum, dY[bx, t, hx, pt * BP + p]) * vf)
                                        X_lp_sh[l, p] = T.Cast(ts, T.Cast(accum, X[bx, t, hx, pt * BP + p]) * vf)
                                    else:
                                        A_lp_sh[l, p] = T.Cast(ts, 0.0)
                                        X_lp_sh[l, p] = T.Cast(ts, 0.0)
                            T.sync_threads()

                            # GEMM A: dY @ X^T -> mat_tmem, overlapped with coalesced PrevStates/dZ loads
                            T.tcgen05_gemm(
                                A_lp_sh,
                                X_lp_sh,
                                mat_tmem,
                                transpose_B=True,
                                clear_accum=(pt == 0),
                                mbar=mbar_dyx[0],
                            )
                            for p, n in T.Parallel(BP, BN):
                                if state_matches_ts:
                                    H_sh[p, n] = PrevStates[bx, hx, cx, pt * BP + p, n]
                                    dZ_sh[p, n] = dZ[bx, hx, cx, pt * BP + p, n]
                                else:
                                    H_sh[p, n] = T.Cast(ts, PrevStates[bx, hx, cx, pt * BP + p, n])
                                    dZ_sh[p, n] = T.Cast(ts, dZ[bx, hx, cx, pt * BP + p, n])
                            T.sync_threads()

                            # GEMM B: dY @ PrevStates -> inter_tmem, overlapped with mat_tmem exp2 + acc_f32_sh
                            T.tcgen05_gemm(A_lp_sh, H_sh, inter_tmem, clear_accum=True, mbar=mbar_dc_inter[0])
                            T.mbarrier_wait_parity(mbar_dyx[0], p_dyx)
                            p_dyx = p_dyx ^ 1
                            if single_pt:
                                T.copy(mat_tmem, tile128_f)
                                for i, j in T.Parallel(L, L):
                                    if (i >= j) & (aux_i32_sh[1, i] == aux_i32_sh[1, j]):
                                        decay = T.exp2(T.min(aux_f32_sh[0, i] - aux_f32_sh[0, j], exp_cap) * log2e)
                                        scale_ij = decay * aux_f32_sh[1, j] * aux_f32_sh[8, i] * aux_f32_sh[8, j]
                                        acc_f32_sh[i, (j + i) % L] = (
                                            acc_f32_sh[i, (j + i) % L] + tile128_f[i, j] * scale_ij
                                        )
                            else:
                                if pt == num_pt - 1:
                                    T.copy(mat_tmem, tile128_f)
                                    for i, j in T.Parallel(L, L):
                                        if (i >= j) & (aux_i32_sh[1, i] == aux_i32_sh[1, j]):
                                            decay = T.exp2(T.min(aux_f32_sh[0, i] - aux_f32_sh[0, j], exp_cap) * log2e)
                                            scale_ij = decay * aux_f32_sh[1, j] * aux_f32_sh[8, i] * aux_f32_sh[8, j]
                                            acc_f32_sh[i, (j + i) % L] = (
                                                acc_f32_sh[i, (j + i) % L] + tile128_f[i, j] * scale_ij
                                            )

                            T.mbarrier_wait_parity(mbar_dc_inter[0], p_dc_inter)
                            p_dc_inter = p_dc_inter ^ 1
                            if bn_is_128:
                                T.copy(inter_tmem, tile128_f)
                                for l, n in T.Parallel(L, BN):
                                    dc_v = tile128_f[l, n] * aux_f32_sh[2, l]
                                    dC_g_acc[l, n] = dC_g_acc[l, n] + dc_v
                                    tile128_f[l, n] = dc_v * T.Cast(accum, C_sh[l, n])
                                T.reduce_sum(tile128_f, ds1_row_f, dim=1, clear=True)
                            else:
                                T.copy(inter_tmem, tile_bn_f)
                                for l, n in T.Parallel(L, BN):
                                    dc_v = tile_bn_f[l, n] * aux_f32_sh[2, l]
                                    dC_g_acc[l, n] = dC_g_acc[l, n] + dc_v
                                    tile_bn_f[l, n] = dc_v * T.Cast(accum, C_sh[l, n])
                                T.reduce_sum(tile_bn_f, ds1_row_f, dim=1, clear=True)

                            if single_pt:
                                for l in T.Parallel(L):
                                    aux_f32_sh[6, l] = ds1_row_f[l]
                            else:
                                for l in T.Parallel(L):
                                    ds1_acc_f[l] = ds1_acc_f[l] + ds1_row_f[l]
                            # All threads must finish reading inter_tmem before GEMM C overwrites it
                            T.sync_threads()

                            # GEMM C: X @ dZ -> inter_tmem, overlapped with bank-conflict-free H_sh * dZ_sh dot
                            T.tcgen05_gemm(X_lp_sh, dZ_sh, inter_tmem, clear_accum=True, mbar=mbar_db_inter[0])
                            p_idx = tid // t_per_row
                            n_base = (tid % t_per_row) * cols_per_t
                            for k_i in T.serial(cols_per_t):
                                ds_dot_acc = ds_dot_acc + T.Cast(accum, H_sh[p_idx, n_base + k_i]) * T.Cast(
                                    accum, dZ_sh[p_idx, n_base + k_i]
                                )
                            T.mbarrier_wait_parity(mbar_db_inter[0], p_db_inter)
                            p_db_inter = p_db_inter ^ 1
                            if bn_is_128:
                                T.copy(inter_tmem, tile128_f)
                                for l, n in T.Parallel(L, BN):
                                    dB_g_acc[l, n] = dB_g_acc[l, n] + tile128_f[l, n] * aux_f32_sh[3, l]
                            else:
                                T.copy(inter_tmem, tile_bn_f)
                                for l, n in T.Parallel(L, BN):
                                    dB_g_acc[l, n] = dB_g_acc[l, n] + tile_bn_f[l, n] * aux_f32_sh[3, l]
                            T.sync_threads()

                        if not single_pt:
                            for l in T.Parallel(L):
                                aux_f32_sh[6, l] = ds1_acc_f[l]
                            T.sync_threads()
                        for l_r in T.serial(T.ceildiv(L, eff_threads)):
                            l_idx = l_r * eff_threads + tid
                            if l_idx < L:
                                ds1_out[bx, hx, cx, l_idx] = aux_f32_sh[6, l_idx]

                        if eff_threads == 256:
                            if tid < 128:
                                aux_f32_sh[4, tid] = ds_dot_acc
                            else:
                                aux_f32_sh[5, tid - 128] = ds_dot_acc
                        else:
                            aux_f32_sh[4, tid] = ds_dot_acc
                            aux_f32_sh[5, tid] = 0.0
                        T.sync_threads()
                        if tid < 16:
                            ds_p = 0.0
                            for k8 in T.serial(8):
                                idx8 = tid * 8 + k8
                                ds_p = ds_p + aux_f32_sh[4, idx8] + aux_f32_sh[5, idx8]
                            aux_f32_sh[7, tid] = ds_p
                        T.sync_threads()
                        if tid == 0:
                            dS_total = 0.0
                            for k16 in T.serial(16):
                                dS_total = dS_total + aux_f32_sh[7, k16]
                            pass_thru_f = T.if_then_else(last_run_v == 0, 1.0, 0.0)
                            dS_scaled = dS_total * T.exp2(T.min(dA_end, exp_cap) * log2e) * pass_thru_f
                            dS_inter[bx, hx, cx] = dS_scaled
                        T.sync_threads()

                    # Intra-chunk GEMMs (inside T.serial(num_nt) to keep runtime phase-tracked mbarriers)
                    for _nt in T.serial(num_nt):
                        # C_sh already holds C; run dB_intra = dCB^T @ C first
                        for i, j in T.Parallel(L, L):
                            dCB_sh[i, j] = T.Cast(ts, acc_f32_sh[j, (i + j) % L])
                        T.sync_threads()

                        T.tcgen05_gemm(dCB_sh, C_sh, inter_tmem, clear_accum=True, mbar=mbar_db_intra[0])
                        T.mbarrier_wait_parity(mbar_db_intra[0], p_db_intra)
                        p_db_intra = p_db_intra ^ 1
                        if bn_is_128:
                            T.copy(inter_tmem, tile128_f)
                            for l, n in T.Parallel(L, BN):
                                dB_g_acc[l, n] = dB_g_acc[l, n] + tile128_f[l, n]
                        else:
                            T.copy(inter_tmem, tile_bn_f)
                            for l, n in T.Parallel(L, BN):
                                dB_g_acc[l, n] = dB_g_acc[l, n] + tile_bn_f[l, n]
                        T.sync_threads()

                        # Load Bp into C_sh and non-transposed dCB into dCB_sh; run dC_intra = dCB @ Bp
                        if s_aligned:
                            T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, 0:BN], C_sh)
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                if t < S:
                                    C_sh[l, n] = Bp[bx, t, gx, n]
                                else:
                                    C_sh[l, n] = T.Cast(ts, 0.0)
                        for i, j in T.Parallel(L, L):
                            dCB_sh[i, j] = T.Cast(ts, acc_f32_sh[i, (j + i) % L])
                        T.sync_threads()

                        T.tcgen05_gemm(dCB_sh, C_sh, inter_tmem, clear_accum=True, mbar=mbar_dc_intra[0])
                        T.mbarrier_wait_parity(mbar_dc_intra[0], p_dc_intra)
                        p_dc_intra = p_dc_intra ^ 1
                        if bn_is_128:
                            T.copy(inter_tmem, tile128_f)
                            for l, n in T.Parallel(L, BN):
                                dC_g_acc[l, n] = dC_g_acc[l, n] + tile128_f[l, n]
                        else:
                            T.copy(inter_tmem, tile_bn_f)
                            for l, n in T.Parallel(L, BN):
                                dC_g_acc[l, n] = dC_g_acc[l, n] + tile_bn_f[l, n]
                        T.sync_threads()

                        # Stage through SMEM for 128-byte coalesced global stores
                        if bc_matches_ts:
                            for l, n in T.Parallel(L, BN):
                                C_sh[l, n] = T.Cast(ts, dC_g_acc[l, n])
                            T.sync_threads()
                            if s_aligned:
                                T.copy(C_sh, dC_g[bx, cx * L : (cx + 1) * L, gx, 0:BN])
                            else:
                                for l, n in T.Parallel(L, BN):
                                    t = cx * L + l
                                    if t < S:
                                        dC_g[bx, t, gx, n] = C_sh[l, n]
                            T.sync_threads()
                            for l, n in T.Parallel(L, BN):
                                C_sh[l, n] = T.Cast(ts, dB_g_acc[l, n])
                            T.sync_threads()
                            if s_aligned:
                                T.copy(C_sh, dBp_g[bx, cx * L : (cx + 1) * L, gx, 0:BN])
                            else:
                                for l, n in T.Parallel(L, BN):
                                    t = cx * L + l
                                    if t < S:
                                        dBp_g[bx, t, gx, n] = C_sh[l, n]
                        else:
                            for l, n in T.Parallel(L, BN):
                                acc_f32_sh[l, (n + l) % L] = dC_g_acc[l, n]
                            T.sync_threads()
                            if s_aligned:
                                for l, n in T.Parallel(L, BN):
                                    dC_g[bx, cx * L + l, gx, n] = T.Cast(ts_bc, acc_f32_sh[l, (n + l) % L])
                            else:
                                for l, n in T.Parallel(L, BN):
                                    t = cx * L + l
                                    if t < S:
                                        dC_g[bx, t, gx, n] = T.Cast(ts_bc, acc_f32_sh[l, (n + l) % L])
                            T.sync_threads()
                            for l, n in T.Parallel(L, BN):
                                acc_f32_sh[l, (n + l) % L] = dB_g_acc[l, n]
                            T.sync_threads()
                            if s_aligned:
                                for l, n in T.Parallel(L, BN):
                                    dBp_g[bx, cx * L + l, gx, n] = T.Cast(ts_bc, acc_f32_sh[l, (n + l) % L])
                            else:
                                for l, n in T.Parallel(L, BN):
                                    t = cx * L + l
                                    if t < S:
                                        dBp_g[bx, t, gx, n] = T.Cast(ts_bc, acc_f32_sh[l, (n + l) % L])
                        T.sync_threads()
                else:
                    T.sync_threads()

                    # Phase 1: single-pass full (128, 128) dCB_sum = sum_r (dY_r @ X_r^T) * M_r * dt_r
                    for r in T.serial(repeat):
                        hx = gx * repeat + r
                        for l in T.Parallel(L):
                            t = cx * L + l
                            aux_f32_sh[0, l] = dA_cumsum[bx, hx, cx, l]
                            aux_f32_sh[1, l] = T.if_then_else(
                                (t < S) & (aux_i32_sh[0, l] >= 0),
                                Dt[bx, T.min(t, S - 1), hx],
                                0.0,
                            )
                        T.sync_threads()

                        for pt in T.serial(num_pt):
                            if s_aligned:
                                T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], A_lp_sh)
                                T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_lp_sh)
                                T.sync_threads()
                                for l, p in T.Parallel(L, BP):
                                    vf = aux_f32_sh[8, l]
                                    A_lp_sh[l, p] = T.Cast(ts, T.Cast(accum, A_lp_sh[l, p]) * vf)
                                    X_lp_sh[l, p] = T.Cast(ts, T.Cast(accum, X_lp_sh[l, p]) * vf)
                            else:
                                for l, p in T.Parallel(L, BP):
                                    t = cx * L + l
                                    if t < S:
                                        vf = aux_f32_sh[8, l]
                                        A_lp_sh[l, p] = T.Cast(ts, T.Cast(accum, dY[bx, t, hx, pt * BP + p]) * vf)
                                        X_lp_sh[l, p] = T.Cast(ts, T.Cast(accum, X[bx, t, hx, pt * BP + p]) * vf)
                                    else:
                                        A_lp_sh[l, p] = T.Cast(ts, 0.0)
                                        X_lp_sh[l, p] = T.Cast(ts, 0.0)
                            T.sync_threads()
                            T.tcgen05_gemm(
                                A_lp_sh,
                                X_lp_sh,
                                mat_tmem,
                                transpose_B=True,
                                clear_accum=(pt == 0),
                                mbar=mbar_dyx[0],
                            )
                            T.mbarrier_wait_parity(mbar_dyx[0], p_dyx)
                            p_dyx = p_dyx ^ 1
                            if not single_pt:
                                T.sync_threads()

                        T.copy(mat_tmem, tile128_f)
                        for i, j in T.Parallel(L, L):
                            if (i >= j) & (aux_i32_sh[1, i] == aux_i32_sh[1, j]):
                                decay = T.exp2(T.min(aux_f32_sh[0, i] - aux_f32_sh[0, j], exp_cap) * log2e)
                                scale_ij = decay * aux_f32_sh[1, j] * aux_f32_sh[8, i] * aux_f32_sh[8, j]
                                acc_f32_sh[i, (j + i) % L] = acc_f32_sh[i, (j + i) % L] + tile128_f[i, j] * scale_ij
                        T.sync_threads()

                    # Phase 2: outer nt, dB_g_acc in registers so swizzled acc_f32_sh stays intact
                    for nt in T.serial(num_nt):
                        for i, j in T.Parallel(L, L):
                            dCB_sh[i, j] = T.Cast(ts, acc_f32_sh[i, (j + i) % L])
                        if s_aligned:
                            T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                if t < S:
                                    C_sh[l, n] = Bp[bx, t, gx, nt * BN + n]
                                else:
                                    C_sh[l, n] = T.Cast(ts, 0.0)
                        T.sync_threads()

                        T.tcgen05_gemm(dCB_sh, C_sh, inter_tmem, clear_accum=True, mbar=mbar_dc_intra[0])
                        T.mbarrier_wait_parity(mbar_dc_intra[0], p_dc_intra)
                        p_dc_intra = p_dc_intra ^ 1
                        T.copy(inter_tmem, dC_g_acc)
                        T.sync_threads()

                        if s_aligned:
                            T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                if t < S:
                                    C_sh[l, n] = C[bx, t, gx, nt * BN + n]
                                else:
                                    C_sh[l, n] = T.Cast(ts, 0.0)
                        for i, j in T.Parallel(L, L):
                            dCB_sh[i, j] = T.Cast(ts, acc_f32_sh[j, (i + j) % L])
                        T.sync_threads()

                        T.tcgen05_gemm(dCB_sh, C_sh, inter_tmem, clear_accum=True, mbar=mbar_db_intra[0])
                        T.mbarrier_wait_parity(mbar_db_intra[0], p_db_intra)
                        p_db_intra = p_db_intra ^ 1
                        T.copy(inter_tmem, dB_g_acc)
                        T.sync_threads()

                        for r in T.serial(repeat):
                            hx = gx * repeat + r
                            for l in T.Parallel(L):
                                t = cx * L + l
                                aux_f32_sh[0, l] = dA_cumsum[bx, hx, cx, l]
                                aux_f32_sh[1, l] = T.if_then_else(
                                    (t < S) & (aux_i32_sh[0, l] >= 0),
                                    Dt[bx, T.min(t, S - 1), hx],
                                    0.0,
                                )
                            T.sync_threads()
                            dA_end = aux_f32_sh[0, L - 1]
                            for l in T.Parallel(L):
                                aux_f32_sh[2, l] = T.exp2(T.min(aux_f32_sh[0, l], exp_cap) * log2e) * aux_f32_sh[9, l]
                                aux_f32_sh[3, l] = (
                                    aux_f32_sh[1, l]
                                    * T.exp2(T.min(dA_end - aux_f32_sh[0, l], exp_cap) * log2e)
                                    * aux_f32_sh[10, l]
                                )
                            T.sync_threads()

                            ds_dot_acc = 0.0
                            if not single_pt:
                                T.clear(ds1_acc_f)
                            for pt in T.serial(num_pt):
                                for p, n in T.Parallel(BP, BN):
                                    if state_matches_ts:
                                        H_sh[p, n] = PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n]
                                        dZ_sh[p, n] = dZ[bx, hx, cx, pt * BP + p, nt * BN + n]
                                    else:
                                        H_sh[p, n] = T.Cast(ts, PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n])
                                        dZ_sh[p, n] = T.Cast(ts, dZ[bx, hx, cx, pt * BP + p, nt * BN + n])
                                if s_aligned:
                                    T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], A_lp_sh)
                                    T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_lp_sh)
                                else:
                                    for l, p in T.Parallel(L, BP):
                                        t = cx * L + l
                                        if t < S:
                                            A_lp_sh[l, p] = dY[bx, t, hx, pt * BP + p]
                                            X_lp_sh[l, p] = X[bx, t, hx, pt * BP + p]
                                        else:
                                            A_lp_sh[l, p] = T.Cast(ts, 0.0)
                                            X_lp_sh[l, p] = T.Cast(ts, 0.0)
                                T.sync_threads()

                                T.tcgen05_gemm(A_lp_sh, H_sh, inter_tmem, clear_accum=True, mbar=mbar_dc_inter[0])
                                T.mbarrier_wait_parity(mbar_dc_inter[0], p_dc_inter)
                                p_dc_inter = p_dc_inter ^ 1
                                if bn_is_128:
                                    T.copy(inter_tmem, tile128_f)
                                    for l, n in T.Parallel(L, BN):
                                        dc_v = tile128_f[l, n] * aux_f32_sh[2, l]
                                        dC_g_acc[l, n] = dC_g_acc[l, n] + dc_v
                                        tile128_f[l, n] = dc_v * T.Cast(accum, C_sh[l, n])
                                    T.reduce_sum(tile128_f, ds1_row_f, dim=1, clear=True)
                                else:
                                    T.copy(inter_tmem, tile_bn_f)
                                    for l, n in T.Parallel(L, BN):
                                        dc_v = tile_bn_f[l, n] * aux_f32_sh[2, l]
                                        dC_g_acc[l, n] = dC_g_acc[l, n] + dc_v
                                        tile_bn_f[l, n] = dc_v * T.Cast(accum, C_sh[l, n])
                                    T.reduce_sum(tile_bn_f, ds1_row_f, dim=1, clear=True)

                                if single_pt:
                                    for l in T.Parallel(L):
                                        aux_f32_sh[6, l] = ds1_row_f[l]
                                else:
                                    for l in T.Parallel(L):
                                        ds1_acc_f[l] = ds1_acc_f[l] + ds1_row_f[l]
                                T.sync_threads()

                                T.tcgen05_gemm(X_lp_sh, dZ_sh, inter_tmem, clear_accum=True, mbar=mbar_db_inter[0])
                                p_idx = tid // t_per_row
                                n_base = (tid % t_per_row) * cols_per_t
                                for k_i in T.serial(cols_per_t):
                                    ds_dot_acc = ds_dot_acc + T.Cast(accum, H_sh[p_idx, n_base + k_i]) * T.Cast(
                                        accum, dZ_sh[p_idx, n_base + k_i]
                                    )
                                T.mbarrier_wait_parity(mbar_db_inter[0], p_db_inter)
                                p_db_inter = p_db_inter ^ 1
                                if bn_is_128:
                                    T.copy(inter_tmem, tile128_f)
                                    for l, n in T.Parallel(L, BN):
                                        dB_g_acc[l, n] = dB_g_acc[l, n] + tile128_f[l, n] * aux_f32_sh[3, l]
                                else:
                                    T.copy(inter_tmem, tile_bn_f)
                                    for l, n in T.Parallel(L, BN):
                                        dB_g_acc[l, n] = dB_g_acc[l, n] + tile_bn_f[l, n] * aux_f32_sh[3, l]
                                T.sync_threads()

                            if not single_pt:
                                for l in T.Parallel(L):
                                    aux_f32_sh[6, l] = ds1_acc_f[l]
                                T.sync_threads()
                            for l_r in T.serial(T.ceildiv(L, eff_threads)):
                                l_idx = l_r * eff_threads + tid
                                if l_idx < L:
                                    if nt == 0:
                                        ds1_out[bx, hx, cx, l_idx] = aux_f32_sh[6, l_idx]
                                    else:
                                        ds1_out[bx, hx, cx, l_idx] = ds1_out[bx, hx, cx, l_idx] + aux_f32_sh[6, l_idx]

                            if eff_threads == 256:
                                if tid < 128:
                                    aux_f32_sh[4, tid] = ds_dot_acc
                                else:
                                    aux_f32_sh[5, tid - 128] = ds_dot_acc
                            else:
                                aux_f32_sh[4, tid] = ds_dot_acc
                                aux_f32_sh[5, tid] = 0.0
                            T.sync_threads()
                            if tid < 16:
                                ds_p = 0.0
                                for k8 in T.serial(8):
                                    idx8 = tid * 8 + k8
                                    ds_p = ds_p + aux_f32_sh[4, idx8] + aux_f32_sh[5, idx8]
                                aux_f32_sh[7, tid] = ds_p
                            T.sync_threads()
                            if tid == 0:
                                dS_total = 0.0
                                for k16 in T.serial(16):
                                    dS_total = dS_total + aux_f32_sh[7, k16]
                                pass_thru_f = T.if_then_else(last_run_v == 0, 1.0, 0.0)
                                dS_scaled = dS_total * T.exp2(T.min(dA_end, exp_cap) * log2e) * pass_thru_f
                                if nt == 0:
                                    dS_inter[bx, hx, cx] = dS_scaled
                                else:
                                    dS_inter[bx, hx, cx] = dS_inter[bx, hx, cx] + dS_scaled
                            T.sync_threads()

                        if bc_matches_ts:
                            for l, n in T.Parallel(L, BN):
                                C_sh[l, n] = T.Cast(ts, dC_g_acc[l, n])
                            T.sync_threads()
                            if s_aligned:
                                T.copy(C_sh, dC_g[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN])
                            else:
                                for l, n in T.Parallel(L, BN):
                                    t = cx * L + l
                                    if t < S:
                                        dC_g[bx, t, gx, nt * BN + n] = C_sh[l, n]
                            T.sync_threads()
                            for l, n in T.Parallel(L, BN):
                                C_sh[l, n] = T.Cast(ts, dB_g_acc[l, n])
                            T.sync_threads()
                            if s_aligned:
                                T.copy(C_sh, dBp_g[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN])
                            else:
                                for l, n in T.Parallel(L, BN):
                                    t = cx * L + l
                                    if t < S:
                                        dBp_g[bx, t, gx, nt * BN + n] = C_sh[l, n]
                        else:
                            if s_aligned:
                                for l, n in T.Parallel(L, BN):
                                    dC_g[bx, cx * L + l, gx, nt * BN + n] = T.Cast(ts_bc, dC_g_acc[l, n])
                                    dBp_g[bx, cx * L + l, gx, nt * BN + n] = T.Cast(ts_bc, dB_g_acc[l, n])
                            else:
                                for l, n in T.Parallel(L, BN):
                                    t = cx * L + l
                                    if t < S:
                                        dC_g[bx, t, gx, nt * BN + n] = T.Cast(ts_bc, dC_g_acc[l, n])
                                        dBp_g[bx, t, gx, nt * BN + n] = T.Cast(ts_bc, dB_g_acc[l, n])
                        T.sync_threads()

        return ssm2_chunk_bwd_db_dc_sm100_tmem_seg

    @T.prim_func
    def ssm2_chunk_bwd_db_dc_sm100_tmem(
        X: T.Tensor((B, S, H, P), ts),
        Bp: T.Tensor((B, S, G, N_), ts),
        C: T.Tensor((B, S, G, N_), ts),
        Dt: T.Tensor((B, S, H), accum),
        dA_cumsum: T.Tensor((B, H, NC, L), accum),
        PrevStates: T.Tensor((B, H, NC, P, N_), st_ts),
        dY: T.Tensor((B, S, H, P), ts),
        dZ: T.Tensor((B, H, NC, P, N_), st_ts),
        dBp_g: T.Tensor((B, S, G, N_), ts_bc),
        dC_g: T.Tensor((B, S, G, N_), ts_bc),
        ds1_out: T.Tensor((B, H, NC, L), accum),
        dS_inter: T.Tensor((B, H, NC), accum),
    ):
        with T.Kernel(NC, G, B, threads=eff_threads) as (cx, gx, bx):
            tid = T.get_thread_binding(0)

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples)
            dCB_sh = T.alloc_shared((L, L), ts)
            C_sh = T.alloc_shared((L, BN), ts)
            A_lp_sh = T.alloc_shared((L, BP), ts)
            X_lp_sh = T.alloc_shared((L, BP), ts)
            H_sh = T.alloc_shared((BP, BN), ts)
            dZ_sh = T.alloc_shared((BP, BN), ts)
            acc_f32_sh = T.alloc_shared((L, L), accum)

            # Auxiliary 1D SMEM packed into 1024B-aligned 2D buffer LAST:
            # aux_f32_sh: [0]=dA_cs, [1]=dt, [2]=decay_h, [3]=scale_b,
            #             [4]=dS_part_lo, [5]=dS_part_hi, [6]=ds1_tmp, [7]=dS_warp
            aux_f32_sh = T.alloc_shared((8, L), accum)

            # Dual uniform 128-row Blackwell TMEM accumulators (256 or 192 cols <= 512)
            mat_tmem = T.alloc_tmem((L, L), accum)
            inter_tmem = T.alloc_tmem((L, BN), accum)
            mbar_dyx = T.alloc_barrier(1)
            mbar_dc_intra = T.alloc_barrier(1)
            mbar_db_intra = T.alloc_barrier(1)
            mbar_dc_inter = T.alloc_barrier(1)
            mbar_db_inter = T.alloc_barrier(1)
            p_dyx = T.alloc_var("int32")
            p_dyx = 0
            p_dc_intra = T.alloc_var("int32")
            p_dc_intra = 0
            p_db_intra = T.alloc_var("int32")
            p_db_intra = 0
            p_dc_inter = T.alloc_var("int32")
            p_dc_inter = 0
            p_db_inter = T.alloc_var("int32")
            p_db_inter = 0

            # Register fragments (193 regs/thr at BN=128, threads=256 -> zero spill)
            tile128_f = T.alloc_fragment((L, L), accum)
            if not bn_is_128:
                tile_bn_f = T.alloc_fragment((L, BN), accum)
            dC_g_acc = T.alloc_fragment((L, BN), accum)
            dB_g_acc = T.alloc_fragment((L, BN), accum)
            if not single_pt:
                ds1_acc_f = T.alloc_fragment((L,), accum)
            ds1_row_f = T.alloc_fragment((L,), accum)
            _head_ref = T.alloc_fragment((1,), accum)
            _head_ref[0] = H

            dA_end = T.alloc_var("float32")
            ds_dot_acc = T.alloc_var("float32")
            ds_p = T.alloc_var("float32")
            dS_total = T.alloc_var("float32")
            dS_scaled = T.alloc_var("float32")

            for i, j in T.Parallel(L, L):
                acc_f32_sh[i, j] = 0.0

            if single_nt:
                # Fused single-pass: preload C_sh once, read dY/X/Dt/dA ONCE per head
                T.clear(dC_g_acc)
                T.clear(dB_g_acc)
                if s_aligned:
                    T.copy(C[bx, cx * L : (cx + 1) * L, gx, 0:BN], C_sh)
                else:
                    for l, n in T.Parallel(L, BN):
                        t = cx * L + l
                        if t < S:
                            C_sh[l, n] = C[bx, t, gx, n]
                        else:
                            C_sh[l, n] = T.Cast(ts, 0.0)
                T.sync_threads()

                for r in T.serial(repeat):
                    hx = gx * repeat + r
                    for l in T.Parallel(L):
                        t = cx * L + l
                        aux_f32_sh[0, l] = dA_cumsum[bx, hx, cx, l]
                        aux_f32_sh[1, l] = T.if_then_else(t < S, Dt[bx, T.min(t, S - 1), hx], 0.0)
                    T.sync_threads()
                    dA_end = aux_f32_sh[0, L - 1]
                    for l in T.Parallel(L):
                        aux_f32_sh[2, l] = T.exp2(T.min(aux_f32_sh[0, l], exp_cap) * log2e)
                        aux_f32_sh[3, l] = aux_f32_sh[1, l] * T.exp2(T.min(dA_end - aux_f32_sh[0, l], exp_cap) * log2e)
                    T.sync_threads()

                    ds_dot_acc = 0.0
                    if not single_pt:
                        T.clear(ds1_acc_f)
                    for pt in T.serial(num_pt):
                        if s_aligned:
                            T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], A_lp_sh)
                            T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_lp_sh)
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                if t < S:
                                    A_lp_sh[l, p] = dY[bx, t, hx, pt * BP + p]
                                    X_lp_sh[l, p] = X[bx, t, hx, pt * BP + p]
                                else:
                                    A_lp_sh[l, p] = T.Cast(ts, 0.0)
                                    X_lp_sh[l, p] = T.Cast(ts, 0.0)
                        T.sync_threads()

                        # GEMM A: dY @ X^T -> mat_tmem, overlapped with coalesced PrevStates/dZ loads
                        T.tcgen05_gemm(
                            A_lp_sh,
                            X_lp_sh,
                            mat_tmem,
                            transpose_B=True,
                            clear_accum=(pt == 0),
                            mbar=mbar_dyx[0],
                        )
                        for p, n in T.Parallel(BP, BN):
                            if state_matches_ts:
                                H_sh[p, n] = PrevStates[bx, hx, cx, pt * BP + p, n]
                                dZ_sh[p, n] = dZ[bx, hx, cx, pt * BP + p, n]
                            else:
                                H_sh[p, n] = T.Cast(ts, PrevStates[bx, hx, cx, pt * BP + p, n])
                                dZ_sh[p, n] = T.Cast(ts, dZ[bx, hx, cx, pt * BP + p, n])
                        T.sync_threads()

                        # GEMM B: dY @ PrevStates -> inter_tmem, overlapped with mat_tmem exp2 + acc_f32_sh
                        T.tcgen05_gemm(A_lp_sh, H_sh, inter_tmem, clear_accum=True, mbar=mbar_dc_inter[0])
                        T.mbarrier_wait_parity(mbar_dyx[0], p_dyx)
                        p_dyx = p_dyx ^ 1
                        if single_pt:
                            T.copy(mat_tmem, tile128_f)
                            for i, j in T.Parallel(L, L):
                                if i >= j:
                                    decay = T.exp2(T.min(aux_f32_sh[0, i] - aux_f32_sh[0, j], exp_cap) * log2e)
                                    acc_f32_sh[i, (j + i) % L] = (
                                        acc_f32_sh[i, (j + i) % L] + tile128_f[i, j] * decay * aux_f32_sh[1, j]
                                    )
                        else:
                            if pt == num_pt - 1:
                                T.copy(mat_tmem, tile128_f)
                                for i, j in T.Parallel(L, L):
                                    if i >= j:
                                        decay = T.exp2(T.min(aux_f32_sh[0, i] - aux_f32_sh[0, j], exp_cap) * log2e)
                                        acc_f32_sh[i, (j + i) % L] = (
                                            acc_f32_sh[i, (j + i) % L] + tile128_f[i, j] * decay * aux_f32_sh[1, j]
                                        )

                        T.mbarrier_wait_parity(mbar_dc_inter[0], p_dc_inter)
                        p_dc_inter = p_dc_inter ^ 1
                        if bn_is_128:
                            T.copy(inter_tmem, tile128_f)
                            for l, n in T.Parallel(L, BN):
                                dc_v = tile128_f[l, n] * aux_f32_sh[2, l]
                                dC_g_acc[l, n] = dC_g_acc[l, n] + dc_v
                                tile128_f[l, n] = dc_v * T.Cast(accum, C_sh[l, n])
                            T.reduce_sum(tile128_f, ds1_row_f, dim=1, clear=True)
                        else:
                            T.copy(inter_tmem, tile_bn_f)
                            for l, n in T.Parallel(L, BN):
                                dc_v = tile_bn_f[l, n] * aux_f32_sh[2, l]
                                dC_g_acc[l, n] = dC_g_acc[l, n] + dc_v
                                tile_bn_f[l, n] = dc_v * T.Cast(accum, C_sh[l, n])
                            T.reduce_sum(tile_bn_f, ds1_row_f, dim=1, clear=True)

                        if single_pt:
                            for l in T.Parallel(L):
                                aux_f32_sh[6, l] = ds1_row_f[l]
                        else:
                            for l in T.Parallel(L):
                                ds1_acc_f[l] = ds1_acc_f[l] + ds1_row_f[l]
                        # All threads must finish reading inter_tmem before GEMM C overwrites it
                        T.sync_threads()

                        # GEMM C: X @ dZ -> inter_tmem, overlapped with bank-conflict-free H_sh * dZ_sh dot
                        T.tcgen05_gemm(X_lp_sh, dZ_sh, inter_tmem, clear_accum=True, mbar=mbar_db_inter[0])
                        p_idx = tid // t_per_row
                        n_base = (tid % t_per_row) * cols_per_t
                        for k_i in T.serial(cols_per_t):
                            ds_dot_acc = ds_dot_acc + T.Cast(accum, H_sh[p_idx, n_base + k_i]) * T.Cast(
                                accum, dZ_sh[p_idx, n_base + k_i]
                            )
                        T.mbarrier_wait_parity(mbar_db_inter[0], p_db_inter)
                        p_db_inter = p_db_inter ^ 1
                        if bn_is_128:
                            T.copy(inter_tmem, tile128_f)
                            for l, n in T.Parallel(L, BN):
                                dB_g_acc[l, n] = dB_g_acc[l, n] + tile128_f[l, n] * aux_f32_sh[3, l]
                        else:
                            T.copy(inter_tmem, tile_bn_f)
                            for l, n in T.Parallel(L, BN):
                                dB_g_acc[l, n] = dB_g_acc[l, n] + tile_bn_f[l, n] * aux_f32_sh[3, l]
                        T.sync_threads()

                    if not single_pt:
                        for l in T.Parallel(L):
                            aux_f32_sh[6, l] = ds1_acc_f[l]
                        T.sync_threads()
                    for l_r in T.serial(T.ceildiv(L, eff_threads)):
                        l_idx = l_r * eff_threads + tid
                        if l_idx < L:
                            ds1_out[bx, hx, cx, l_idx] = aux_f32_sh[6, l_idx]

                    if eff_threads == 256:
                        if tid < 128:
                            aux_f32_sh[4, tid] = ds_dot_acc
                        else:
                            aux_f32_sh[5, tid - 128] = ds_dot_acc
                    else:
                        aux_f32_sh[4, tid] = ds_dot_acc
                        aux_f32_sh[5, tid] = 0.0
                    T.sync_threads()
                    if tid < 16:
                        ds_p = 0.0
                        for k8 in T.serial(8):
                            idx8 = tid * 8 + k8
                            ds_p = ds_p + aux_f32_sh[4, idx8] + aux_f32_sh[5, idx8]
                        aux_f32_sh[7, tid] = ds_p
                    T.sync_threads()
                    if tid == 0:
                        dS_total = 0.0
                        for k16 in T.serial(16):
                            dS_total = dS_total + aux_f32_sh[7, k16]
                        dS_scaled = dS_total * T.exp2(T.min(dA_end, exp_cap) * log2e)
                        dS_inter[bx, hx, cx] = dS_scaled
                    T.sync_threads()

                # Intra-chunk GEMMs (inside T.serial(num_nt) to keep runtime phase-tracked mbarriers)
                for _nt in T.serial(num_nt):
                    # C_sh already holds C; run dB_intra = dCB^T @ C first
                    for i, j in T.Parallel(L, L):
                        dCB_sh[i, j] = T.Cast(ts, acc_f32_sh[j, (i + j) % L])
                    T.sync_threads()

                    T.tcgen05_gemm(dCB_sh, C_sh, inter_tmem, clear_accum=True, mbar=mbar_db_intra[0])
                    T.mbarrier_wait_parity(mbar_db_intra[0], p_db_intra)
                    p_db_intra = p_db_intra ^ 1
                    if bn_is_128:
                        T.copy(inter_tmem, tile128_f)
                        for l, n in T.Parallel(L, BN):
                            dB_g_acc[l, n] = dB_g_acc[l, n] + tile128_f[l, n]
                    else:
                        T.copy(inter_tmem, tile_bn_f)
                        for l, n in T.Parallel(L, BN):
                            dB_g_acc[l, n] = dB_g_acc[l, n] + tile_bn_f[l, n]
                    T.sync_threads()

                    # Load Bp into C_sh and non-transposed dCB into dCB_sh; run dC_intra = dCB @ Bp
                    if s_aligned:
                        T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, 0:BN], C_sh)
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            if t < S:
                                C_sh[l, n] = Bp[bx, t, gx, n]
                            else:
                                C_sh[l, n] = T.Cast(ts, 0.0)
                    for i, j in T.Parallel(L, L):
                        dCB_sh[i, j] = T.Cast(ts, acc_f32_sh[i, (j + i) % L])
                    T.sync_threads()

                    T.tcgen05_gemm(dCB_sh, C_sh, inter_tmem, clear_accum=True, mbar=mbar_dc_intra[0])
                    T.mbarrier_wait_parity(mbar_dc_intra[0], p_dc_intra)
                    p_dc_intra = p_dc_intra ^ 1
                    if bn_is_128:
                        T.copy(inter_tmem, tile128_f)
                        for l, n in T.Parallel(L, BN):
                            dC_g_acc[l, n] = dC_g_acc[l, n] + tile128_f[l, n]
                    else:
                        T.copy(inter_tmem, tile_bn_f)
                        for l, n in T.Parallel(L, BN):
                            dC_g_acc[l, n] = dC_g_acc[l, n] + tile_bn_f[l, n]
                    T.sync_threads()

                    # Stage through SMEM for 128-byte coalesced global stores
                    if bc_matches_ts:
                        for l, n in T.Parallel(L, BN):
                            C_sh[l, n] = T.Cast(ts, dC_g_acc[l, n])
                        T.sync_threads()
                        if s_aligned:
                            T.copy(C_sh, dC_g[bx, cx * L : (cx + 1) * L, gx, 0:BN])
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                if t < S:
                                    dC_g[bx, t, gx, n] = C_sh[l, n]
                        T.sync_threads()
                        for l, n in T.Parallel(L, BN):
                            C_sh[l, n] = T.Cast(ts, dB_g_acc[l, n])
                        T.sync_threads()
                        if s_aligned:
                            T.copy(C_sh, dBp_g[bx, cx * L : (cx + 1) * L, gx, 0:BN])
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                if t < S:
                                    dBp_g[bx, t, gx, n] = C_sh[l, n]
                    else:
                        for l, n in T.Parallel(L, BN):
                            acc_f32_sh[l, (n + l) % L] = dC_g_acc[l, n]
                        T.sync_threads()
                        if s_aligned:
                            for l, n in T.Parallel(L, BN):
                                dC_g[bx, cx * L + l, gx, n] = T.Cast(ts_bc, acc_f32_sh[l, (n + l) % L])
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                if t < S:
                                    dC_g[bx, t, gx, n] = T.Cast(ts_bc, acc_f32_sh[l, (n + l) % L])
                        T.sync_threads()
                        for l, n in T.Parallel(L, BN):
                            acc_f32_sh[l, (n + l) % L] = dB_g_acc[l, n]
                        T.sync_threads()
                        if s_aligned:
                            for l, n in T.Parallel(L, BN):
                                dBp_g[bx, cx * L + l, gx, n] = T.Cast(ts_bc, acc_f32_sh[l, (n + l) % L])
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                if t < S:
                                    dBp_g[bx, t, gx, n] = T.Cast(ts_bc, acc_f32_sh[l, (n + l) % L])
                    T.sync_threads()
            else:
                T.sync_threads()

                # Phase 1: single-pass full (128, 128) dCB_sum = sum_r (dY_r @ X_r^T) * M_r * dt_r
                for r in T.serial(repeat):
                    hx = gx * repeat + r
                    for l in T.Parallel(L):
                        t = cx * L + l
                        aux_f32_sh[0, l] = dA_cumsum[bx, hx, cx, l]
                        aux_f32_sh[1, l] = T.if_then_else(t < S, Dt[bx, T.min(t, S - 1), hx], 0.0)
                    T.sync_threads()

                    for pt in T.serial(num_pt):
                        if s_aligned:
                            T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], A_lp_sh)
                            T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_lp_sh)
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                if t < S:
                                    A_lp_sh[l, p] = dY[bx, t, hx, pt * BP + p]
                                    X_lp_sh[l, p] = X[bx, t, hx, pt * BP + p]
                                else:
                                    A_lp_sh[l, p] = T.Cast(ts, 0.0)
                                    X_lp_sh[l, p] = T.Cast(ts, 0.0)
                        T.sync_threads()
                        T.tcgen05_gemm(
                            A_lp_sh,
                            X_lp_sh,
                            mat_tmem,
                            transpose_B=True,
                            clear_accum=(pt == 0),
                            mbar=mbar_dyx[0],
                        )
                        T.mbarrier_wait_parity(mbar_dyx[0], p_dyx)
                        p_dyx = p_dyx ^ 1
                        if not single_pt:
                            T.sync_threads()

                    T.copy(mat_tmem, tile128_f)
                    for i, j in T.Parallel(L, L):
                        if i >= j:
                            decay = T.exp2(T.min(aux_f32_sh[0, i] - aux_f32_sh[0, j], exp_cap) * log2e)
                            acc_f32_sh[i, (j + i) % L] = (
                                acc_f32_sh[i, (j + i) % L] + tile128_f[i, j] * decay * aux_f32_sh[1, j]
                            )
                    T.sync_threads()

                # Phase 2: outer nt, dB_g_acc in registers so swizzled acc_f32_sh stays intact
                for nt in T.serial(num_nt):
                    for i, j in T.Parallel(L, L):
                        dCB_sh[i, j] = T.Cast(ts, acc_f32_sh[i, (j + i) % L])
                    if s_aligned:
                        T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            if t < S:
                                C_sh[l, n] = Bp[bx, t, gx, nt * BN + n]
                            else:
                                C_sh[l, n] = T.Cast(ts, 0.0)
                    T.sync_threads()

                    T.tcgen05_gemm(dCB_sh, C_sh, inter_tmem, clear_accum=True, mbar=mbar_dc_intra[0])
                    T.mbarrier_wait_parity(mbar_dc_intra[0], p_dc_intra)
                    p_dc_intra = p_dc_intra ^ 1
                    T.copy(inter_tmem, dC_g_acc)
                    T.sync_threads()

                    if s_aligned:
                        T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            if t < S:
                                C_sh[l, n] = C[bx, t, gx, nt * BN + n]
                            else:
                                C_sh[l, n] = T.Cast(ts, 0.0)
                    for i, j in T.Parallel(L, L):
                        dCB_sh[i, j] = T.Cast(ts, acc_f32_sh[j, (i + j) % L])
                    T.sync_threads()

                    T.tcgen05_gemm(dCB_sh, C_sh, inter_tmem, clear_accum=True, mbar=mbar_db_intra[0])
                    T.mbarrier_wait_parity(mbar_db_intra[0], p_db_intra)
                    p_db_intra = p_db_intra ^ 1
                    T.copy(inter_tmem, dB_g_acc)
                    T.sync_threads()

                    for r in T.serial(repeat):
                        hx = gx * repeat + r
                        for l in T.Parallel(L):
                            t = cx * L + l
                            aux_f32_sh[0, l] = dA_cumsum[bx, hx, cx, l]
                            aux_f32_sh[1, l] = T.if_then_else(t < S, Dt[bx, T.min(t, S - 1), hx], 0.0)
                        T.sync_threads()
                        dA_end = aux_f32_sh[0, L - 1]
                        for l in T.Parallel(L):
                            aux_f32_sh[2, l] = T.exp2(T.min(aux_f32_sh[0, l], exp_cap) * log2e)
                            aux_f32_sh[3, l] = aux_f32_sh[1, l] * T.exp2(
                                T.min(dA_end - aux_f32_sh[0, l], exp_cap) * log2e
                            )
                        T.sync_threads()

                        ds_dot_acc = 0.0
                        if not single_pt:
                            T.clear(ds1_acc_f)
                        for pt in T.serial(num_pt):
                            for p, n in T.Parallel(BP, BN):
                                if state_matches_ts:
                                    H_sh[p, n] = PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n]
                                    dZ_sh[p, n] = dZ[bx, hx, cx, pt * BP + p, nt * BN + n]
                                else:
                                    H_sh[p, n] = T.Cast(ts, PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n])
                                    dZ_sh[p, n] = T.Cast(ts, dZ[bx, hx, cx, pt * BP + p, nt * BN + n])
                            if s_aligned:
                                T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], A_lp_sh)
                                T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_lp_sh)
                            else:
                                for l, p in T.Parallel(L, BP):
                                    t = cx * L + l
                                    if t < S:
                                        A_lp_sh[l, p] = dY[bx, t, hx, pt * BP + p]
                                        X_lp_sh[l, p] = X[bx, t, hx, pt * BP + p]
                                    else:
                                        A_lp_sh[l, p] = T.Cast(ts, 0.0)
                                        X_lp_sh[l, p] = T.Cast(ts, 0.0)
                            T.sync_threads()

                            T.tcgen05_gemm(A_lp_sh, H_sh, inter_tmem, clear_accum=True, mbar=mbar_dc_inter[0])
                            T.mbarrier_wait_parity(mbar_dc_inter[0], p_dc_inter)
                            p_dc_inter = p_dc_inter ^ 1
                            if bn_is_128:
                                T.copy(inter_tmem, tile128_f)
                                for l, n in T.Parallel(L, BN):
                                    dc_v = tile128_f[l, n] * aux_f32_sh[2, l]
                                    dC_g_acc[l, n] = dC_g_acc[l, n] + dc_v
                                    tile128_f[l, n] = dc_v * T.Cast(accum, C_sh[l, n])
                                T.reduce_sum(tile128_f, ds1_row_f, dim=1, clear=True)
                            else:
                                T.copy(inter_tmem, tile_bn_f)
                                for l, n in T.Parallel(L, BN):
                                    dc_v = tile_bn_f[l, n] * aux_f32_sh[2, l]
                                    dC_g_acc[l, n] = dC_g_acc[l, n] + dc_v
                                    tile_bn_f[l, n] = dc_v * T.Cast(accum, C_sh[l, n])
                                T.reduce_sum(tile_bn_f, ds1_row_f, dim=1, clear=True)

                            if single_pt:
                                for l in T.Parallel(L):
                                    aux_f32_sh[6, l] = ds1_row_f[l]
                            else:
                                for l in T.Parallel(L):
                                    ds1_acc_f[l] = ds1_acc_f[l] + ds1_row_f[l]
                            T.sync_threads()

                            T.tcgen05_gemm(X_lp_sh, dZ_sh, inter_tmem, clear_accum=True, mbar=mbar_db_inter[0])
                            p_idx = tid // t_per_row
                            n_base = (tid % t_per_row) * cols_per_t
                            for k_i in T.serial(cols_per_t):
                                ds_dot_acc = ds_dot_acc + T.Cast(accum, H_sh[p_idx, n_base + k_i]) * T.Cast(
                                    accum, dZ_sh[p_idx, n_base + k_i]
                                )
                            T.mbarrier_wait_parity(mbar_db_inter[0], p_db_inter)
                            p_db_inter = p_db_inter ^ 1
                            if bn_is_128:
                                T.copy(inter_tmem, tile128_f)
                                for l, n in T.Parallel(L, BN):
                                    dB_g_acc[l, n] = dB_g_acc[l, n] + tile128_f[l, n] * aux_f32_sh[3, l]
                            else:
                                T.copy(inter_tmem, tile_bn_f)
                                for l, n in T.Parallel(L, BN):
                                    dB_g_acc[l, n] = dB_g_acc[l, n] + tile_bn_f[l, n] * aux_f32_sh[3, l]
                            T.sync_threads()

                        if not single_pt:
                            for l in T.Parallel(L):
                                aux_f32_sh[6, l] = ds1_acc_f[l]
                            T.sync_threads()
                        for l_r in T.serial(T.ceildiv(L, eff_threads)):
                            l_idx = l_r * eff_threads + tid
                            if l_idx < L:
                                if nt == 0:
                                    ds1_out[bx, hx, cx, l_idx] = aux_f32_sh[6, l_idx]
                                else:
                                    ds1_out[bx, hx, cx, l_idx] = ds1_out[bx, hx, cx, l_idx] + aux_f32_sh[6, l_idx]

                        if eff_threads == 256:
                            if tid < 128:
                                aux_f32_sh[4, tid] = ds_dot_acc
                            else:
                                aux_f32_sh[5, tid - 128] = ds_dot_acc
                        else:
                            aux_f32_sh[4, tid] = ds_dot_acc
                            aux_f32_sh[5, tid] = 0.0
                        T.sync_threads()
                        if tid < 16:
                            ds_p = 0.0
                            for k8 in T.serial(8):
                                idx8 = tid * 8 + k8
                                ds_p = ds_p + aux_f32_sh[4, idx8] + aux_f32_sh[5, idx8]
                            aux_f32_sh[7, tid] = ds_p
                        T.sync_threads()
                        if tid == 0:
                            dS_total = 0.0
                            for k16 in T.serial(16):
                                dS_total = dS_total + aux_f32_sh[7, k16]
                            dS_scaled = dS_total * T.exp2(T.min(dA_end, exp_cap) * log2e)
                            if nt == 0:
                                dS_inter[bx, hx, cx] = dS_scaled
                            else:
                                dS_inter[bx, hx, cx] = dS_inter[bx, hx, cx] + dS_scaled
                        T.sync_threads()

                    if bc_matches_ts:
                        for l, n in T.Parallel(L, BN):
                            C_sh[l, n] = T.Cast(ts, dC_g_acc[l, n])
                        T.sync_threads()
                        if s_aligned:
                            T.copy(C_sh, dC_g[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN])
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                if t < S:
                                    dC_g[bx, t, gx, nt * BN + n] = C_sh[l, n]
                        T.sync_threads()
                        for l, n in T.Parallel(L, BN):
                            C_sh[l, n] = T.Cast(ts, dB_g_acc[l, n])
                        T.sync_threads()
                        if s_aligned:
                            T.copy(C_sh, dBp_g[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN])
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                if t < S:
                                    dBp_g[bx, t, gx, nt * BN + n] = C_sh[l, n]
                    else:
                        if s_aligned:
                            for l, n in T.Parallel(L, BN):
                                dC_g[bx, cx * L + l, gx, nt * BN + n] = T.Cast(ts_bc, dC_g_acc[l, n])
                                dBp_g[bx, cx * L + l, gx, nt * BN + n] = T.Cast(ts_bc, dB_g_acc[l, n])
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                if t < S:
                                    dC_g[bx, t, gx, nt * BN + n] = T.Cast(ts_bc, dC_g_acc[l, n])
                                    dBp_g[bx, t, gx, nt * BN + n] = T.Cast(ts_bc, dB_g_acc[l, n])
                    T.sync_threads()

    return ssm2_chunk_bwd_db_dc_sm100_tmem


def make_chunk_bwd_dx_ddt_sm100_tmem_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    dtype,
    state_dtype=None,
    has_segment_ids: bool = False,
    threads: int = 256,
):
    """Build Blackwell SM100 TMEM + ``tcgen05`` Backward Stage 3b (``dX``, ``dDt``, ``dA_bhc``, ``dD_bhc``).

    Executes all four GEMMs (``CB = C @ B^T``, ``dYX = dY @ X^T``,
    ``V_intra = W_intra^T @ dY``, ``U = B @ dZ^T``) on four uniform 128-row
    Blackwell TMEM accumulators (``cb_tmem (128, 128)`` + ``mat_tmem (128, 128)``
    + ``v_tmem (128, 64)`` + ``u_tmem (128, 64)`` = 384 TMEM cols <= 512) with
    four dedicated phase-tracked mbarriers (``mbar_cb``, ``mbar_dyx``,
    ``mbar_v``, ``mbar_u``) and strictly 1024-byte-aligned 2D SMEM tiles.

    Key SM100 optimizations:

    * Uses ``threads = 256`` (8 warps = 2 warps/SM sub-partition, matching
      ``bwd_db_dc`` and ``chunk_output``) for 2x SFU ``exp2`` throughput on the
      ``(128, 128)`` lower-triangular decay matrix and <= 128 fragment regs/thr
      (zero register spills).
    * Uses ``BN = 128`` when ``N % 128 == 0`` (e.g. Nemotron-3.5 ``P=64, N=128``),
      preloading full ``B_sh (128, 128)`` ONCE per group CTA (eliminating 16x
      redundant ``Bp`` HBM reloads and halving ``CB`` & ``U`` GEMM counts) and
      reusing ``W_intra_sh`` for ``C`` in Pass 0 (117 KiB SMEM non-seg / 120 KiB
      seg <= 216 KiB).
    * Keeps exact FP32 ``CB_raw = C @ B^T`` resident in ``cb_tmem`` across all
      ``hr`` heads (eliminating ``CB_raw_sh`` 32 KiB SMEM + BF16 quantization +
      swizzled SMEM reads).
    * On the ``P = 64, N in {64, 128}`` fast path, achieves 3-way TMEM overlap:
      overlaps ``GEMM dYX`` with coalesced ``dZ`` load + ``dD_row``, overlaps
      ``GEMM U`` with the entire ``(128, 128)`` ``exp2``/``W_intra``/``ds2a``
      pass, and overlaps ``GEMM V`` with ``u_tmem`` drain + ``ddt_inter``.
    * Parallelizes the 128-step reverse cumsum via a 16x8 two-level parallel
      scan fused with ``z_sum``, ``dD_total``, and ``dA_chunk`` (cutting serial
      dependency depth from 128 to 24 steps) and stages ``dX`` through dead
      ``dY_sh`` + ``T.copy`` for 128-byte coalesced global stores.

    Args:
        batch: Batch size ``B``.
        seq_len: Sequence length ``S``.
        num_heads: Number of heads ``H``.
        n_groups: Number of B/C groups ``G``.
        head_dim: Per-head feature dimension ``P`` (divisible by 64).
        ssm_state_size: SSM state size ``N`` (divisible by 64).
        chunk_size: Chunk length ``L`` (must be 128).
        dtype: Input/output activation dtype (``float16`` or ``bfloat16``).
        state_dtype: Storage dtype of ``dZ`` (defaults to ``float32``).
        has_segment_ids: When ``True``, accept ``SegIds (B, S)`` int32.
        threads: CUDA threads per CTA (default 256).

    Returns:
        ``@T.prim_func`` with identical buffer contract to
        :func:`make_chunk_bwd_dx_ddt_prim_func`.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    st_ts = accum
    if state_dtype is not None:
        st_ts = _dtype_str(state_dtype)
    state_matches_ts = st_ts == ts
    B, S, H, G, P, N_ = int(batch), int(seq_len), int(num_heads), int(n_groups), int(head_dim), int(ssm_state_size)
    L = int(chunk_size)
    eff_threads = int(threads)
    _validate_sm100_tmem_ssm2_args(
        ts=ts,
        chunk_size=L,
        head_dim=P,
        ssm_state_size=N_,
        threads=eff_threads,
        kernel_name="ssm2_chunk_bwd_dx_ddt_sm100_tmem",
    )

    NC = math.ceil(S / L)
    repeat = H // G
    hr = repeat
    while hr > 1 and (hr % 2 == 0) and (NC * (H // hr) * B < 512):
        hr //= 2
    num_hg = H // hr
    sub_per_group = repeat // hr

    BP = 64
    BN = 128 if (N_ % 128) == 0 else 64
    num_pt = P // BP
    num_nt = N_ // BN
    single_pt = num_pt == 1
    single_nt = num_nt == 1
    preload_b = single_nt
    reuse_w_as_c = BN == 128
    # Keep the proven multi-tile SM100 TMEM loop (passes 100% on Blackwell B300 and
    # unrolls cleanly for num_pt=1/num_nt=1 without hitting TileLang 0.1.9's
    # TileLangThreadSyncPlanner ConstrSet::ToConjunction TypeError).
    fast_path = False
    s_aligned = (S % L) == 0
    log2e = _LOG2E
    exp_cap = _EXP_CLAMP_MAX

    if has_segment_ids:

        @T.prim_func
        def ssm2_chunk_bwd_dx_ddt_sm100_tmem_seg(
            X: T.Tensor((B, S, H, P), ts),
            A: T.Tensor((H,), accum),
            Bp: T.Tensor((B, S, G, N_), ts),
            C: T.Tensor((B, S, G, N_), ts),
            D: T.Tensor((H,), accum),
            Dt: T.Tensor((B, S, H), accum),
            dA_cumsum: T.Tensor((B, H, NC, L), accum),
            dY: T.Tensor((B, S, H, P), ts),
            dZ: T.Tensor((B, H, NC, P, N_), st_ts),
            ds1_in: T.Tensor((B, H, NC, L), accum),
            dS_inter: T.Tensor((B, H, NC), accum),
            SegIds: T.Tensor((B, S), "int32"),
            dX: T.Tensor((B, S, H, P), ts),
            dDt: T.Tensor((B, S, H), accum),
            dA_bhc: T.Tensor((B, H, NC), accum),
            dD_bhc: T.Tensor((B, H, NC), accum),
        ):
            with T.Kernel(NC, num_hg, B, threads=eff_threads) as (cx, hgx, bx):
                tid = T.get_thread_binding(0)
                gx = hgx // sub_per_group

                # 2D SMEM tiles allocated FIRST (all exact 1024B multiples)
                W_intra_sh = T.alloc_shared((L, L), ts)
                B_sh = T.alloc_shared((L, BN), ts)
                dY_sh = T.alloc_shared((L, BP), ts)
                X_sh = T.alloc_shared((L, BP), ts)
                dZ_sh = T.alloc_shared((BP, BN), ts)

                # Auxiliary 1D SMEM packed into 1024B-aligned 2D buffers LAST:
                # aux_f32_sh: [0]=dA_cs, [1]=dt, [2]=decay_t, [3]=ddt_inter,
                #             [4]=dD_row, [5]=ds1_in/ds, [6]=ds_pre/loc_run,
                #             [7]=valid_f, [8]=last_run_f, [9]=red_scratch,
                #             [10]=ddt_intra, [11]=pad (6 KiB = 6 * 1024B)
                # aux_i32_sh: [0]=seg, [1]=run_id, [2, 0]=last_run
                aux_f32_sh = T.alloc_shared((12, L), accum)
                aux_i32_sh = T.alloc_shared((4, L), "int32")

                # Uniform 128-row Blackwell TMEM accumulators (384 cols <= 512)
                cb_tmem = T.alloc_tmem((L, L), accum)
                mat_tmem = T.alloc_tmem((L, L), accum)
                v_tmem = T.alloc_tmem((L, BP), accum)
                u_tmem = T.alloc_tmem((L, BP), accum)
                mbar_cb = T.alloc_barrier(1)
                mbar_dyx = T.alloc_barrier(1)
                mbar_v = T.alloc_barrier(1)
                mbar_u = T.alloc_barrier(1)
                p_cb = T.alloc_var("int32")
                p_cb = 0
                p_dyx = T.alloc_var("int32")
                p_dyx = 0
                p_v = T.alloc_var("int32")
                p_v = 0
                p_u = T.alloc_var("int32")
                p_u = 0

                # Register fragments (<= 128 regs/thr at threads=256 -> zero spills)
                cb_local = T.alloc_fragment((L, L), accum)
                mat_local = T.alloc_fragment((L, L), accum)
                dX_acc = T.alloc_fragment((L, BP), accum)
                U_acc = T.alloc_fragment((L, BP), accum)
                ds2a_f = T.alloc_fragment((L,), accum)
                ddt_intra_acc_f = T.alloc_fragment((L,), accum)
                row_tmp_f = T.alloc_fragment((L,), accum)
                ddt_inter_acc_f = T.alloc_fragment((L,), accum)
                dD_row_acc_f = T.alloc_fragment((L,), accum)
                _head_ref = T.alloc_fragment((1,), accum)
                _group_ref = T.alloc_fragment((1,), accum)
                _head_ref[0] = H
                _group_ref[0] = G

                a_val = T.alloc_var("float32")
                d_val = T.alloc_var("float32")
                dA_end = T.alloc_var("float32")
                z_p = T.alloc_var("float32")
                d_p = T.alloc_var("float32")
                loc_run = T.alloc_var("float32")
                dt_blk_s = T.alloc_var("float32")
                da_blk_l = T.alloc_var("float32")
                z_sum = T.alloc_var("float32")
                dD_total = T.alloc_var("float32")
                carry_da = T.alloc_var("float32")
                blk_s = T.alloc_var("float32")
                run_da = T.alloc_var("float32")
                dA_chunk = T.alloc_var("float32")
                cur_seg = T.alloc_var("int32")
                prev_seg = T.alloc_var("int32")
                cur_run = T.alloc_var("int32")
                chunk_seen = T.alloc_var("int32")
                last_run_v = T.alloc_var("int32")
                prev_rid = T.alloc_var("int32")
                cur_rid = T.alloc_var("int32")

                for l in T.Parallel(L):
                    t = cx * L + l
                    aux_i32_sh[0, l] = T.if_then_else(t < S, T.Cast("int32", SegIds[bx, T.min(t, S - 1)]), -1)
                T.sync_threads()

                if tid == 0:
                    cur_run = 0
                    chunk_seen = 0
                    prev_seg = -1
                    for l in T.serial(L):
                        cur_seg = aux_i32_sh[0, l]
                        if cur_seg >= 0:
                            if (chunk_seen != 0) & (cur_seg != prev_seg):
                                cur_run = cur_run + 1
                            chunk_seen = 1
                            prev_seg = cur_seg
                            aux_f32_sh[7, l] = 1.0
                        else:
                            prev_seg = -1
                            aux_f32_sh[7, l] = 0.0
                        aux_i32_sh[1, l] = cur_run
                    aux_i32_sh[2, 0] = cur_run
                T.sync_threads()

                last_run_v = aux_i32_sh[2, 0]
                for l in T.Parallel(L):
                    aux_f32_sh[8, l] = T.if_then_else(aux_i32_sh[1, l] == last_run_v, aux_f32_sh[7, l], 0.0)
                T.sync_threads()

                # Pass 0: exact FP32 CB_raw = C @ B^T ONCE into persistent cb_tmem
                # (keeps B_sh resident across all hr heads when preload_b=True)
                for nt in T.serial(num_nt):
                    if reuse_w_as_c:
                        if s_aligned:
                            T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], W_intra_sh)
                            T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], B_sh)
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                if t < S:
                                    W_intra_sh[l, n] = C[bx, t, gx, nt * BN + n]
                                    B_sh[l, n] = Bp[bx, t, gx, nt * BN + n]
                                else:
                                    W_intra_sh[l, n] = T.Cast(ts, 0.0)
                                    B_sh[l, n] = T.Cast(ts, 0.0)
                        T.sync_threads()
                        T.tcgen05_gemm(
                            W_intra_sh, B_sh, cb_tmem, transpose_B=True, clear_accum=(nt == 0), mbar=mbar_cb[0]
                        )
                    else:
                        if s_aligned:
                            T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], dY_sh)
                            T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], B_sh)
                        else:
                            for l, n in T.Parallel(L, BN):
                                t = cx * L + l
                                if t < S:
                                    dY_sh[l, n] = C[bx, t, gx, nt * BN + n]
                                    B_sh[l, n] = Bp[bx, t, gx, nt * BN + n]
                                else:
                                    dY_sh[l, n] = T.Cast(ts, 0.0)
                                    B_sh[l, n] = T.Cast(ts, 0.0)
                        T.sync_threads()
                        T.tcgen05_gemm(dY_sh, B_sh, cb_tmem, transpose_B=True, clear_accum=(nt == 0), mbar=mbar_cb[0])
                    T.mbarrier_wait_parity(mbar_cb[0], p_cb)
                    p_cb = p_cb ^ 1
                    T.sync_threads()

                for r in T.serial(hr):
                    hx = hgx * hr + r
                    a_val = A[hx]
                    d_val = D[hx]
                    dA_end = dA_cumsum[bx, hx, cx, L - 1]
                    for l in T.Parallel(L):
                        t = cx * L + l
                        da_l = dA_cumsum[bx, hx, cx, l]
                        aux_f32_sh[0, l] = da_l
                        aux_f32_sh[1, l] = T.if_then_else(
                            (t < S) & (aux_i32_sh[0, l] >= 0),
                            Dt[bx, T.min(t, S - 1), hx],
                            0.0,
                        )
                        aux_f32_sh[2, l] = T.exp2(T.min(dA_end - da_l, exp_cap) * log2e) * aux_f32_sh[8, l]
                        aux_f32_sh[5, l] = ds1_in[bx, hx, cx, l]

                    if fast_path:
                        if s_aligned:
                            T.copy(dY[bx, cx * L : (cx + 1) * L, hx, 0:BP], dY_sh)
                            T.copy(X[bx, cx * L : (cx + 1) * L, hx, 0:BP], X_sh)
                            T.sync_threads()
                            for l, p in T.Parallel(L, BP):
                                v_f = aux_f32_sh[7, l]
                                dY_sh[l, p] = T.Cast(ts, T.Cast(accum, dY_sh[l, p]) * v_f)
                                X_sh[l, p] = T.Cast(ts, T.Cast(accum, X_sh[l, p]) * v_f)
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                if t < S:
                                    v_f = aux_f32_sh[7, l]
                                    dY_sh[l, p] = T.Cast(ts, T.Cast(accum, dY[bx, t, hx, p]) * v_f)
                                    X_sh[l, p] = T.Cast(ts, T.Cast(accum, X[bx, t, hx, p]) * v_f)
                                else:
                                    dY_sh[l, p] = T.Cast(ts, 0.0)
                                    X_sh[l, p] = T.Cast(ts, 0.0)
                        for p, n in T.Parallel(BP, BN):
                            if state_matches_ts:
                                dZ_sh[p, n] = dZ[bx, hx, cx, p, n]
                            else:
                                dZ_sh[p, n] = T.Cast(ts, dZ[bx, hx, cx, p, n])
                        T.sync_threads()

                        # GEMM 1: dYX = dY @ X^T -> mat_tmem, overlapped with register-only dD_row (zero SMEM writes!)
                        T.tcgen05_gemm(dY_sh, X_sh, mat_tmem, transpose_B=True, clear_accum=True, mbar=mbar_dyx[0])
                        for l, p in T.Parallel(L, BP):
                            U_acc[l, p] = T.Cast(accum, dY_sh[l, p]) * T.Cast(accum, X_sh[l, p])
                        T.reduce_sum(U_acc, dD_row_acc_f, dim=1, clear=True)
                        T.mbarrier_wait_parity(mbar_dyx[0], p_dyx)
                        p_dyx = p_dyx ^ 1
                        T.sync_threads()

                        # Drain cb_tmem and mat_tmem BEFORE launching u_tmem so no T.copy sits inside tcgen05..mbar
                        T.copy(cb_tmem, cb_local)
                        T.copy(mat_tmem, mat_local)
                        # GEMM 4 (overlapped): U = B @ dZ^T -> u_tmem concurrently with register-only exp2 + ds2a
                        T.tcgen05_gemm(B_sh, dZ_sh, u_tmem, transpose_B=True, clear_accum=True, mbar=mbar_u[0])
                        for i, j in T.Parallel(L, L):
                            ok = (i >= j) & (aux_i32_sh[1, i] == aux_i32_sh[1, j])
                            decay = (
                                T.exp2(T.min(aux_f32_sh[0, i] - aux_f32_sh[0, j], exp_cap) * log2e)
                                * aux_f32_sh[7, i]
                                * aux_f32_sh[7, j]
                            )
                            cb_dec = T.if_then_else(ok, cb_local[i, j] * decay, 0.0)
                            cb_local[i, j] = cb_dec
                            mat_local[i, j] = cb_dec * mat_local[i, j] * aux_f32_sh[1, j]
                        T.reduce_sum(mat_local, ds2a_f, dim=1, clear=True)
                        T.mbarrier_wait_parity(mbar_u[0], p_u)
                        p_u = p_u ^ 1
                        T.sync_threads()

                        # Materialize W_intra_sh & aux_f32_sh[6] outside tcgen05..mbar (zero SMEM writes in flight)
                        for i, j in T.Parallel(L, L):
                            W_intra_sh[i, j] = T.Cast(ts, cb_local[i, j])
                        for l in T.Parallel(L):
                            aux_f32_sh[6, l] = aux_f32_sh[5, l] + ds2a_f[l]
                        T.copy(u_tmem, U_acc)
                        T.sync_threads()
                        # GEMM 3 (overlapped): V = W_intra^T @ dY runs concurrently with dX_acc + ddt_inter
                        T.tcgen05_gemm(W_intra_sh, dY_sh, v_tmem, transpose_A=True, clear_accum=True, mbar=mbar_v[0])
                        for l, p in T.Parallel(L, BP):
                            u_val = U_acc[l, p] * aux_f32_sh[2, l]
                            dX_acc[l, p] = aux_f32_sh[1, l] * u_val
                            U_acc[l, p] = T.Cast(accum, X_sh[l, p]) * u_val
                        T.reduce_sum(U_acc, ddt_inter_acc_f, dim=1, clear=True)
                        T.mbarrier_wait_parity(mbar_v[0], p_v)
                        p_v = p_v ^ 1
                        T.sync_threads()

                        # Finalize dX into dead dY_sh (after mbar_v + sync_threads -> race-free) + ddt_intra
                        T.copy(v_tmem, U_acc)
                        for l, p in T.Parallel(L, BP):
                            v_val = U_acc[l, p]
                            dx_val = aux_f32_sh[1, l] * v_val + dX_acc[l, p] + d_val * T.Cast(accum, dY_sh[l, p])
                            dY_sh[l, p] = T.Cast(ts, dx_val * aux_f32_sh[7, l])
                            U_acc[l, p] = v_val * T.Cast(accum, X_sh[l, p])
                        T.reduce_sum(U_acc, ddt_intra_acc_f, dim=1, clear=True)

                        for l in T.Parallel(L):
                            ddt_intra_v = ddt_intra_acc_f[l]
                            ddt_inter_v = ddt_inter_acc_f[l]
                            aux_f32_sh[10, l] = ddt_intra_v
                            aux_f32_sh[3, l] = ddt_inter_v
                            aux_f32_sh[4, l] = dD_row_acc_f[l]
                            aux_f32_sh[5, l] = aux_f32_sh[6, l] - aux_f32_sh[1, l] * (ddt_intra_v + ddt_inter_v)
                        T.sync_threads()

                        # 128-byte coalesced dX store from dY_sh
                        if s_aligned:
                            T.copy(dY_sh, dX[bx, cx * L : (cx + 1) * L, hx, 0:BP])
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                if t < S:
                                    dX[bx, t, hx, p] = dY_sh[l, p]
                        T.sync_threads()
                    else:
                        T.sync_threads()
                        # Pass 1: dYX = dY @ X^T -> mat_tmem
                        for pt in T.serial(num_pt):
                            if s_aligned:
                                T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], dY_sh)
                                T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_sh)
                                T.sync_threads()
                                for l, p in T.Parallel(L, BP):
                                    v_f = aux_f32_sh[7, l]
                                    dY_sh[l, p] = T.Cast(ts, T.Cast(accum, dY_sh[l, p]) * v_f)
                                    X_sh[l, p] = T.Cast(ts, T.Cast(accum, X_sh[l, p]) * v_f)
                            else:
                                for l, p in T.Parallel(L, BP):
                                    t = cx * L + l
                                    if t < S:
                                        v_f = aux_f32_sh[7, l]
                                        dY_sh[l, p] = T.Cast(ts, T.Cast(accum, dY[bx, t, hx, pt * BP + p]) * v_f)
                                        X_sh[l, p] = T.Cast(ts, T.Cast(accum, X[bx, t, hx, pt * BP + p]) * v_f)
                                    else:
                                        dY_sh[l, p] = T.Cast(ts, 0.0)
                                        X_sh[l, p] = T.Cast(ts, 0.0)
                            T.sync_threads()
                            T.tcgen05_gemm(
                                dY_sh, X_sh, mat_tmem, transpose_B=True, clear_accum=(pt == 0), mbar=mbar_dyx[0]
                            )
                            T.mbarrier_wait_parity(mbar_dyx[0], p_dyx)
                            p_dyx = p_dyx ^ 1
                            T.sync_threads()

                        T.copy(cb_tmem, cb_local)
                        T.copy(mat_tmem, mat_local)
                        for i, j in T.Parallel(L, L):
                            if (i >= j) & (aux_i32_sh[1, i] == aux_i32_sh[1, j]):
                                decay = (
                                    T.exp2(T.min(aux_f32_sh[0, i] - aux_f32_sh[0, j], exp_cap) * log2e)
                                    * aux_f32_sh[7, i]
                                    * aux_f32_sh[7, j]
                                )
                                cb_dec = cb_local[i, j] * decay
                                W_intra_sh[i, j] = T.Cast(ts, cb_dec)
                                mat_local[i, j] = cb_dec * mat_local[i, j] * aux_f32_sh[1, j]
                            else:
                                W_intra_sh[i, j] = T.Cast(ts, 0.0)
                                mat_local[i, j] = 0.0
                        T.reduce_sum(mat_local, ds2a_f, dim=1, clear=True)
                        for l in T.Parallel(L):
                            aux_f32_sh[6, l] = aux_f32_sh[5, l] + ds2a_f[l]
                        T.sync_threads()

                        T.clear(ddt_intra_acc_f)
                        T.clear(ddt_inter_acc_f)
                        T.clear(dD_row_acc_f)
                        for pt in T.serial(num_pt):
                            if not single_pt:
                                if s_aligned:
                                    T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], dY_sh)
                                    T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_sh)
                                    T.sync_threads()
                                    for l, p in T.Parallel(L, BP):
                                        v_f = aux_f32_sh[7, l]
                                        dY_sh[l, p] = T.Cast(ts, T.Cast(accum, dY_sh[l, p]) * v_f)
                                        X_sh[l, p] = T.Cast(ts, T.Cast(accum, X_sh[l, p]) * v_f)
                                else:
                                    for l, p in T.Parallel(L, BP):
                                        t = cx * L + l
                                        if t < S:
                                            v_f = aux_f32_sh[7, l]
                                            dY_sh[l, p] = T.Cast(ts, T.Cast(accum, dY[bx, t, hx, pt * BP + p]) * v_f)
                                            X_sh[l, p] = T.Cast(ts, T.Cast(accum, X[bx, t, hx, pt * BP + p]) * v_f)
                                        else:
                                            dY_sh[l, p] = T.Cast(ts, 0.0)
                                            X_sh[l, p] = T.Cast(ts, 0.0)
                                T.sync_threads()

                            T.tcgen05_gemm(W_intra_sh, dY_sh, v_tmem, transpose_A=True, clear_accum=True, mbar=mbar_v[0])
                            for l, p in T.Parallel(L, BP):
                                U_acc[l, p] = T.Cast(accum, dY_sh[l, p]) * T.Cast(accum, X_sh[l, p])
                            T.reduce_sum(U_acc, row_tmp_f, dim=1, clear=True)
                            for l in T.Parallel(L):
                                dD_row_acc_f[l] = dD_row_acc_f[l] + row_tmp_f[l]
                            T.mbarrier_wait_parity(mbar_v[0], p_v)
                            p_v = p_v ^ 1
                            T.copy(v_tmem, dX_acc)

                            for l, p in T.Parallel(L, BP):
                                U_acc[l, p] = dX_acc[l, p] * T.Cast(accum, X_sh[l, p])
                                dX_acc[l, p] = aux_f32_sh[1, l] * dX_acc[l, p] + d_val * T.Cast(accum, dY_sh[l, p])
                            T.reduce_sum(U_acc, row_tmp_f, dim=1, clear=True)
                            for l in T.Parallel(L):
                                ddt_intra_acc_f[l] = ddt_intra_acc_f[l] + row_tmp_f[l]
                            T.sync_threads()

                            for nt in T.serial(num_nt):
                                if not preload_b:
                                    if s_aligned:
                                        T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], B_sh)
                                    else:
                                        for l, n in T.Parallel(L, BN):
                                            t = cx * L + l
                                            if t < S:
                                                B_sh[l, n] = Bp[bx, t, gx, nt * BN + n]
                                            else:
                                                B_sh[l, n] = T.Cast(ts, 0.0)
                                for p, n in T.Parallel(BP, BN):
                                    if state_matches_ts:
                                        dZ_sh[p, n] = dZ[bx, hx, cx, pt * BP + p, nt * BN + n]
                                    else:
                                        dZ_sh[p, n] = T.Cast(ts, dZ[bx, hx, cx, pt * BP + p, nt * BN + n])
                                T.sync_threads()
                                T.tcgen05_gemm(
                                    B_sh, dZ_sh, u_tmem, transpose_B=True, clear_accum=(nt == 0), mbar=mbar_u[0]
                                )
                                T.mbarrier_wait_parity(mbar_u[0], p_u)
                                p_u = p_u ^ 1
                                if num_nt > 1:
                                    T.sync_threads()

                            T.copy(u_tmem, U_acc)
                            for l, p in T.Parallel(L, BP):
                                u_val = U_acc[l, p] * aux_f32_sh[2, l]
                                dY_sh[l, p] = T.Cast(
                                    ts,
                                    (dX_acc[l, p] + aux_f32_sh[1, l] * u_val) * aux_f32_sh[7, l],
                                )
                                U_acc[l, p] = T.Cast(accum, X_sh[l, p]) * u_val
                            T.reduce_sum(U_acc, row_tmp_f, dim=1, clear=True)
                            for l in T.Parallel(L):
                                ddt_inter_acc_f[l] = ddt_inter_acc_f[l] + row_tmp_f[l]
                            T.sync_threads()

                            if s_aligned:
                                T.copy(dY_sh, dX[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP])
                            else:
                                for l, p in T.Parallel(L, BP):
                                    t = cx * L + l
                                    if t < S:
                                        dX[bx, t, hx, pt * BP + p] = dY_sh[l, p]
                            T.sync_threads()

                        for l in T.Parallel(L):
                            ddt_intra_v = ddt_intra_acc_f[l]
                            ddt_inter_v = ddt_inter_acc_f[l]
                            aux_f32_sh[10, l] = ddt_intra_v
                            aux_f32_sh[3, l] = ddt_inter_v
                            aux_f32_sh[4, l] = dD_row_acc_f[l]
                            aux_f32_sh[5, l] = aux_f32_sh[6, l] - aux_f32_sh[1, l] * (ddt_intra_v + ddt_inter_v)
                        T.sync_threads()

                    # 16x8 two-level parallel reverse cumsum fused with z_sum, dD_total, dA_chunk
                    if tid < 16:
                        z_p = 0.0
                        d_p = 0.0
                        loc_run = 0.0
                        dt_blk_s = 0.0
                        da_blk_l = 0.0
                        for k_rev in T.serial(8):
                            l8 = tid * 8 + (7 - k_rev)
                            dt_v = aux_f32_sh[1, l8]
                            z_p = z_p + dt_v * aux_f32_sh[3, l8]
                            d_p = d_p + aux_f32_sh[4, l8]
                            loc_run = loc_run + aux_f32_sh[5, l8]
                            aux_f32_sh[6, l8] = loc_run
                            dt_blk_s = dt_blk_s + dt_v
                            da_blk_l = da_blk_l + loc_run * dt_v
                        aux_f32_sh[9, tid] = z_p
                        aux_f32_sh[9, 16 + tid] = d_p
                        aux_f32_sh[9, 32 + tid] = loc_run
                        aux_f32_sh[9, 48 + tid] = dt_blk_s
                        aux_f32_sh[9, 64 + tid] = da_blk_l
                    T.sync_threads()

                    if tid == 0:
                        z_sum = 0.0
                        dD_total = 0.0
                        for k16 in T.serial(16):
                            z_sum = z_sum + aux_f32_sh[9, k16]
                            dD_total = dD_total + aux_f32_sh[9, 16 + k16]

                        if last_run_v == 0:
                            carry_da = dS_inter[bx, hx, cx] + z_sum
                            dA_chunk = 0.0
                            for b_rev in T.serial(16):
                                b_idx = 15 - b_rev
                                blk_s = aux_f32_sh[9, 32 + b_idx]
                                aux_f32_sh[9, 32 + b_idx] = carry_da
                                dA_chunk = dA_chunk + aux_f32_sh[9, 64 + b_idx] + carry_da * aux_f32_sh[9, 48 + b_idx]
                                carry_da = carry_da + blk_s
                        else:
                            run_da = dS_inter[bx, hx, cx] + z_sum
                            dA_chunk = 0.0
                            prev_rid = aux_i32_sh[1, L - 1]
                            for rev in T.serial(L):
                                l = L - 1 - rev
                                cur_rid = aux_i32_sh[1, l]
                                if cur_rid != prev_rid:
                                    run_da = 0.0
                                    prev_rid = cur_rid
                                run_da = run_da + aux_f32_sh[5, l]
                                aux_f32_sh[6, l] = run_da
                                dA_chunk = dA_chunk + run_da * aux_f32_sh[1, l]
                            for b_zero in T.serial(16):
                                aux_f32_sh[9, 32 + b_zero] = 0.0
                        dA_bhc[bx, hx, cx] = dA_chunk
                        dD_bhc[bx, hx, cx] = dD_total
                    T.sync_threads()

                    for l in T.Parallel(L):
                        t = cx * L + l
                        if t < S:
                            da_l = aux_f32_sh[6, l] + aux_f32_sh[9, 32 + (l // 8)]
                            dDt[bx, t, hx] = (aux_f32_sh[10, l] + aux_f32_sh[3, l] + da_l * a_val) * aux_f32_sh[7, l]
                    T.sync_threads()

        return ssm2_chunk_bwd_dx_ddt_sm100_tmem_seg

    @T.prim_func
    def ssm2_chunk_bwd_dx_ddt_sm100_tmem(
        X: T.Tensor((B, S, H, P), ts),
        A: T.Tensor((H,), accum),
        Bp: T.Tensor((B, S, G, N_), ts),
        C: T.Tensor((B, S, G, N_), ts),
        D: T.Tensor((H,), accum),
        Dt: T.Tensor((B, S, H), accum),
        dA_cumsum: T.Tensor((B, H, NC, L), accum),
        dY: T.Tensor((B, S, H, P), ts),
        dZ: T.Tensor((B, H, NC, P, N_), st_ts),
        ds1_in: T.Tensor((B, H, NC, L), accum),
        dS_inter: T.Tensor((B, H, NC), accum),
        dX: T.Tensor((B, S, H, P), ts),
        dDt: T.Tensor((B, S, H), accum),
        dA_bhc: T.Tensor((B, H, NC), accum),
        dD_bhc: T.Tensor((B, H, NC), accum),
    ):
        with T.Kernel(NC, num_hg, B, threads=eff_threads) as (cx, hgx, bx):
            tid = T.get_thread_binding(0)
            gx = hgx // sub_per_group

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples)
            W_intra_sh = T.alloc_shared((L, L), ts)
            B_sh = T.alloc_shared((L, BN), ts)
            dY_sh = T.alloc_shared((L, BP), ts)
            X_sh = T.alloc_shared((L, BP), ts)
            dZ_sh = T.alloc_shared((BP, BN), ts)

            # Auxiliary 1D SMEM packed into 1024B-aligned 2D buffer LAST:
            # aux_f32_sh: [0]=dA_cs, [1]=dt, [2]=decay_t, [3]=ddt_inter,
            #             [4]=dD_row, [5]=ds1_in/ds, [6]=ds_pre/loc_run,
            #             [7]=red_scratch, [8]=ddt_intra, [9]=pad (5 KiB = 5 * 1024B)
            aux_f32_sh = T.alloc_shared((10, L), accum)

            # Uniform 128-row Blackwell TMEM accumulators (384 cols <= 512)
            cb_tmem = T.alloc_tmem((L, L), accum)
            mat_tmem = T.alloc_tmem((L, L), accum)
            v_tmem = T.alloc_tmem((L, BP), accum)
            u_tmem = T.alloc_tmem((L, BP), accum)
            mbar_cb = T.alloc_barrier(1)
            mbar_dyx = T.alloc_barrier(1)
            mbar_v = T.alloc_barrier(1)
            mbar_u = T.alloc_barrier(1)
            p_cb = T.alloc_var("int32")
            p_cb = 0
            p_dyx = T.alloc_var("int32")
            p_dyx = 0
            p_v = T.alloc_var("int32")
            p_v = 0
            p_u = T.alloc_var("int32")
            p_u = 0

            # Register fragments (<= 128 regs/thr at threads=256 -> zero spills)
            cb_local = T.alloc_fragment((L, L), accum)
            mat_local = T.alloc_fragment((L, L), accum)
            dX_acc = T.alloc_fragment((L, BP), accum)
            U_acc = T.alloc_fragment((L, BP), accum)
            ds2a_f = T.alloc_fragment((L,), accum)
            ddt_intra_acc_f = T.alloc_fragment((L,), accum)
            row_tmp_f = T.alloc_fragment((L,), accum)
            ddt_inter_acc_f = T.alloc_fragment((L,), accum)
            dD_row_acc_f = T.alloc_fragment((L,), accum)
            _head_ref = T.alloc_fragment((1,), accum)
            _group_ref = T.alloc_fragment((1,), accum)
            _head_ref[0] = H
            _group_ref[0] = G

            a_val = T.alloc_var("float32")
            d_val = T.alloc_var("float32")
            dA_end = T.alloc_var("float32")
            z_p = T.alloc_var("float32")
            d_p = T.alloc_var("float32")
            loc_run = T.alloc_var("float32")
            dt_blk_s = T.alloc_var("float32")
            da_blk_l = T.alloc_var("float32")
            z_sum = T.alloc_var("float32")
            dD_total = T.alloc_var("float32")
            carry_da = T.alloc_var("float32")
            blk_s = T.alloc_var("float32")
            dA_chunk = T.alloc_var("float32")

            # Pass 0: exact FP32 CB_raw = C @ B^T ONCE into persistent cb_tmem
            # (keeps B_sh resident across all hr heads when preload_b=True)
            for nt in T.serial(num_nt):
                if reuse_w_as_c:
                    if s_aligned:
                        T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], W_intra_sh)
                        T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], B_sh)
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            if t < S:
                                W_intra_sh[l, n] = C[bx, t, gx, nt * BN + n]
                                B_sh[l, n] = Bp[bx, t, gx, nt * BN + n]
                            else:
                                W_intra_sh[l, n] = T.Cast(ts, 0.0)
                                B_sh[l, n] = T.Cast(ts, 0.0)
                    T.sync_threads()
                    T.tcgen05_gemm(W_intra_sh, B_sh, cb_tmem, transpose_B=True, clear_accum=(nt == 0), mbar=mbar_cb[0])
                else:
                    if s_aligned:
                        T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], dY_sh)
                        T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], B_sh)
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            if t < S:
                                dY_sh[l, n] = C[bx, t, gx, nt * BN + n]
                                B_sh[l, n] = Bp[bx, t, gx, nt * BN + n]
                            else:
                                dY_sh[l, n] = T.Cast(ts, 0.0)
                                B_sh[l, n] = T.Cast(ts, 0.0)
                    T.sync_threads()
                    T.tcgen05_gemm(dY_sh, B_sh, cb_tmem, transpose_B=True, clear_accum=(nt == 0), mbar=mbar_cb[0])
                T.mbarrier_wait_parity(mbar_cb[0], p_cb)
                p_cb = p_cb ^ 1
                T.sync_threads()

            for r in T.serial(hr):
                hx = hgx * hr + r
                a_val = A[hx]
                d_val = D[hx]
                dA_end = dA_cumsum[bx, hx, cx, L - 1]
                for l in T.Parallel(L):
                    t = cx * L + l
                    da_l = dA_cumsum[bx, hx, cx, l]
                    aux_f32_sh[0, l] = da_l
                    aux_f32_sh[1, l] = T.if_then_else(t < S, Dt[bx, T.min(t, S - 1), hx], 0.0)
                    aux_f32_sh[2, l] = T.exp2(T.min(dA_end - da_l, exp_cap) * log2e)
                    aux_f32_sh[5, l] = ds1_in[bx, hx, cx, l]

                if fast_path:
                    if s_aligned:
                        T.copy(dY[bx, cx * L : (cx + 1) * L, hx, 0:BP], dY_sh)
                        T.copy(X[bx, cx * L : (cx + 1) * L, hx, 0:BP], X_sh)
                    else:
                        for l, p in T.Parallel(L, BP):
                            t = cx * L + l
                            if t < S:
                                dY_sh[l, p] = dY[bx, t, hx, p]
                                X_sh[l, p] = X[bx, t, hx, p]
                            else:
                                dY_sh[l, p] = T.Cast(ts, 0.0)
                                X_sh[l, p] = T.Cast(ts, 0.0)
                    for p, n in T.Parallel(BP, BN):
                        if state_matches_ts:
                            dZ_sh[p, n] = dZ[bx, hx, cx, p, n]
                        else:
                            dZ_sh[p, n] = T.Cast(ts, dZ[bx, hx, cx, p, n])
                    T.sync_threads()

                    # GEMM 1: dYX = dY @ X^T -> mat_tmem, overlapped with register-only dD_row (zero SMEM writes!)
                    T.tcgen05_gemm(dY_sh, X_sh, mat_tmem, transpose_B=True, clear_accum=True, mbar=mbar_dyx[0])
                    for l, p in T.Parallel(L, BP):
                        U_acc[l, p] = T.Cast(accum, dY_sh[l, p]) * T.Cast(accum, X_sh[l, p])
                    T.reduce_sum(U_acc, dD_row_acc_f, dim=1, clear=True)
                    T.mbarrier_wait_parity(mbar_dyx[0], p_dyx)
                    p_dyx = p_dyx ^ 1
                    T.sync_threads()

                    # Drain cb_tmem and mat_tmem BEFORE launching u_tmem so no T.copy sits inside tcgen05..mbar
                    T.copy(cb_tmem, cb_local)
                    T.copy(mat_tmem, mat_local)
                    # GEMM 4 (overlapped): U = B @ dZ^T -> u_tmem concurrently with register-only exp2 + ds2a
                    T.tcgen05_gemm(B_sh, dZ_sh, u_tmem, transpose_B=True, clear_accum=True, mbar=mbar_u[0])
                    for i, j in T.Parallel(L, L):
                        decay = T.exp2(T.min(aux_f32_sh[0, i] - aux_f32_sh[0, j], exp_cap) * log2e)
                        cb_dec = T.if_then_else(i >= j, cb_local[i, j] * decay, 0.0)
                        cb_local[i, j] = cb_dec
                        mat_local[i, j] = cb_dec * mat_local[i, j] * aux_f32_sh[1, j]
                    T.reduce_sum(mat_local, ds2a_f, dim=1, clear=True)
                    T.mbarrier_wait_parity(mbar_u[0], p_u)
                    p_u = p_u ^ 1
                    T.sync_threads()

                    # Materialize W_intra_sh & aux_f32_sh[6] outside tcgen05..mbar (zero SMEM writes in flight)
                    for i, j in T.Parallel(L, L):
                        W_intra_sh[i, j] = T.Cast(ts, cb_local[i, j])
                    for l in T.Parallel(L):
                        aux_f32_sh[6, l] = aux_f32_sh[5, l] + ds2a_f[l]
                    T.copy(u_tmem, U_acc)
                    T.sync_threads()
                    # GEMM 3 (overlapped): V = W_intra^T @ dY runs concurrently with dX_acc + ddt_inter
                    T.tcgen05_gemm(W_intra_sh, dY_sh, v_tmem, transpose_A=True, clear_accum=True, mbar=mbar_v[0])
                    for l, p in T.Parallel(L, BP):
                        u_val = U_acc[l, p] * aux_f32_sh[2, l]
                        dX_acc[l, p] = aux_f32_sh[1, l] * u_val
                        U_acc[l, p] = T.Cast(accum, X_sh[l, p]) * u_val
                    T.reduce_sum(U_acc, ddt_inter_acc_f, dim=1, clear=True)
                    T.mbarrier_wait_parity(mbar_v[0], p_v)
                    p_v = p_v ^ 1
                    T.sync_threads()

                    # Finalize dX into dead dY_sh (after mbar_v + sync_threads -> race-free) + ddt_intra
                    T.copy(v_tmem, U_acc)
                    for l, p in T.Parallel(L, BP):
                        v_val = U_acc[l, p]
                        dx_val = aux_f32_sh[1, l] * v_val + dX_acc[l, p] + d_val * T.Cast(accum, dY_sh[l, p])
                        dY_sh[l, p] = T.Cast(ts, dx_val)
                        U_acc[l, p] = v_val * T.Cast(accum, X_sh[l, p])
                    T.reduce_sum(U_acc, ddt_intra_acc_f, dim=1, clear=True)

                    for l in T.Parallel(L):
                        ddt_intra_v = ddt_intra_acc_f[l]
                        ddt_inter_v = ddt_inter_acc_f[l]
                        aux_f32_sh[8, l] = ddt_intra_v
                        aux_f32_sh[3, l] = ddt_inter_v
                        aux_f32_sh[4, l] = dD_row_acc_f[l]
                        aux_f32_sh[5, l] = aux_f32_sh[6, l] - aux_f32_sh[1, l] * (ddt_intra_v + ddt_inter_v)
                    T.sync_threads()

                    # 128-byte coalesced dX store from dY_sh
                    if s_aligned:
                        T.copy(dY_sh, dX[bx, cx * L : (cx + 1) * L, hx, 0:BP])
                    else:
                        for l, p in T.Parallel(L, BP):
                            t = cx * L + l
                            if t < S:
                                dX[bx, t, hx, p] = dY_sh[l, p]
                    T.sync_threads()
                else:
                    T.sync_threads()
                    # Pass 1: dYX = dY @ X^T -> mat_tmem
                    for pt in T.serial(num_pt):
                        if s_aligned:
                            T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], dY_sh)
                            T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_sh)
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                if t < S:
                                    dY_sh[l, p] = dY[bx, t, hx, pt * BP + p]
                                    X_sh[l, p] = X[bx, t, hx, pt * BP + p]
                                else:
                                    dY_sh[l, p] = T.Cast(ts, 0.0)
                                    X_sh[l, p] = T.Cast(ts, 0.0)
                        T.sync_threads()
                        T.tcgen05_gemm(dY_sh, X_sh, mat_tmem, transpose_B=True, clear_accum=(pt == 0), mbar=mbar_dyx[0])
                        T.mbarrier_wait_parity(mbar_dyx[0], p_dyx)
                        p_dyx = p_dyx ^ 1
                        T.sync_threads()

                    T.copy(cb_tmem, cb_local)
                    T.copy(mat_tmem, mat_local)
                    for i, j in T.Parallel(L, L):
                        if i >= j:
                            decay = T.exp2(T.min(aux_f32_sh[0, i] - aux_f32_sh[0, j], exp_cap) * log2e)
                            cb_dec = cb_local[i, j] * decay
                            W_intra_sh[i, j] = T.Cast(ts, cb_dec)
                            mat_local[i, j] = cb_dec * mat_local[i, j] * aux_f32_sh[1, j]
                        else:
                            W_intra_sh[i, j] = T.Cast(ts, 0.0)
                            mat_local[i, j] = 0.0
                    T.reduce_sum(mat_local, ds2a_f, dim=1, clear=True)
                    for l in T.Parallel(L):
                        aux_f32_sh[6, l] = aux_f32_sh[5, l] + ds2a_f[l]
                    T.sync_threads()

                    T.clear(ddt_intra_acc_f)
                    T.clear(ddt_inter_acc_f)
                    T.clear(dD_row_acc_f)
                    for pt in T.serial(num_pt):
                        if not single_pt:
                            if s_aligned:
                                T.copy(dY[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], dY_sh)
                                T.copy(X[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP], X_sh)
                            else:
                                for l, p in T.Parallel(L, BP):
                                    t = cx * L + l
                                    if t < S:
                                        dY_sh[l, p] = dY[bx, t, hx, pt * BP + p]
                                        X_sh[l, p] = X[bx, t, hx, pt * BP + p]
                                    else:
                                        dY_sh[l, p] = T.Cast(ts, 0.0)
                                        X_sh[l, p] = T.Cast(ts, 0.0)
                            T.sync_threads()

                        T.tcgen05_gemm(W_intra_sh, dY_sh, v_tmem, transpose_A=True, clear_accum=True, mbar=mbar_v[0])
                        for l, p in T.Parallel(L, BP):
                            U_acc[l, p] = T.Cast(accum, dY_sh[l, p]) * T.Cast(accum, X_sh[l, p])
                        T.reduce_sum(U_acc, row_tmp_f, dim=1, clear=True)
                        for l in T.Parallel(L):
                            dD_row_acc_f[l] = dD_row_acc_f[l] + row_tmp_f[l]
                        T.mbarrier_wait_parity(mbar_v[0], p_v)
                        p_v = p_v ^ 1
                        T.copy(v_tmem, dX_acc)

                        for l, p in T.Parallel(L, BP):
                            U_acc[l, p] = dX_acc[l, p] * T.Cast(accum, X_sh[l, p])
                            dX_acc[l, p] = aux_f32_sh[1, l] * dX_acc[l, p] + d_val * T.Cast(accum, dY_sh[l, p])
                        T.reduce_sum(U_acc, row_tmp_f, dim=1, clear=True)
                        for l in T.Parallel(L):
                            ddt_intra_acc_f[l] = ddt_intra_acc_f[l] + row_tmp_f[l]
                        T.sync_threads()

                        for nt in T.serial(num_nt):
                            if not preload_b:
                                if s_aligned:
                                    T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], B_sh)
                                else:
                                    for l, n in T.Parallel(L, BN):
                                        t = cx * L + l
                                        if t < S:
                                            B_sh[l, n] = Bp[bx, t, gx, nt * BN + n]
                                        else:
                                            B_sh[l, n] = T.Cast(ts, 0.0)
                            for p, n in T.Parallel(BP, BN):
                                if state_matches_ts:
                                    dZ_sh[p, n] = dZ[bx, hx, cx, pt * BP + p, nt * BN + n]
                                else:
                                    dZ_sh[p, n] = T.Cast(ts, dZ[bx, hx, cx, pt * BP + p, nt * BN + n])
                            T.sync_threads()
                            T.tcgen05_gemm(B_sh, dZ_sh, u_tmem, transpose_B=True, clear_accum=(nt == 0), mbar=mbar_u[0])
                            T.mbarrier_wait_parity(mbar_u[0], p_u)
                            p_u = p_u ^ 1
                            if num_nt > 1:
                                T.sync_threads()

                        T.copy(u_tmem, U_acc)
                        for l, p in T.Parallel(L, BP):
                            u_val = U_acc[l, p] * aux_f32_sh[2, l]
                            dY_sh[l, p] = T.Cast(ts, dX_acc[l, p] + aux_f32_sh[1, l] * u_val)
                            U_acc[l, p] = T.Cast(accum, X_sh[l, p]) * u_val
                        T.reduce_sum(U_acc, row_tmp_f, dim=1, clear=True)
                        for l in T.Parallel(L):
                            ddt_inter_acc_f[l] = ddt_inter_acc_f[l] + row_tmp_f[l]
                        T.sync_threads()

                        if s_aligned:
                            T.copy(dY_sh, dX[bx, cx * L : (cx + 1) * L, hx, pt * BP : (pt + 1) * BP])
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                if t < S:
                                    dX[bx, t, hx, pt * BP + p] = dY_sh[l, p]
                        T.sync_threads()

                    for l in T.Parallel(L):
                        ddt_intra_v = ddt_intra_acc_f[l]
                        ddt_inter_v = ddt_inter_acc_f[l]
                        aux_f32_sh[8, l] = ddt_intra_v
                        aux_f32_sh[3, l] = ddt_inter_v
                        aux_f32_sh[4, l] = dD_row_acc_f[l]
                        aux_f32_sh[5, l] = aux_f32_sh[6, l] - aux_f32_sh[1, l] * (ddt_intra_v + ddt_inter_v)
                    T.sync_threads()

                # 16x8 two-level parallel reverse cumsum fused with z_sum, dD_total, dA_chunk
                if tid < 16:
                    z_p = 0.0
                    d_p = 0.0
                    loc_run = 0.0
                    dt_blk_s = 0.0
                    da_blk_l = 0.0
                    for k_rev in T.serial(8):
                        l8 = tid * 8 + (7 - k_rev)
                        dt_v = aux_f32_sh[1, l8]
                        z_p = z_p + dt_v * aux_f32_sh[3, l8]
                        d_p = d_p + aux_f32_sh[4, l8]
                        loc_run = loc_run + aux_f32_sh[5, l8]
                        aux_f32_sh[6, l8] = loc_run
                        dt_blk_s = dt_blk_s + dt_v
                        da_blk_l = da_blk_l + loc_run * dt_v
                    aux_f32_sh[7, tid] = z_p
                    aux_f32_sh[7, 16 + tid] = d_p
                    aux_f32_sh[7, 32 + tid] = loc_run
                    aux_f32_sh[7, 48 + tid] = dt_blk_s
                    aux_f32_sh[7, 64 + tid] = da_blk_l
                T.sync_threads()

                if tid == 0:
                    z_sum = 0.0
                    dD_total = 0.0
                    for k16 in T.serial(16):
                        z_sum = z_sum + aux_f32_sh[7, k16]
                        dD_total = dD_total + aux_f32_sh[7, 16 + k16]

                    carry_da = dS_inter[bx, hx, cx] + z_sum
                    dA_chunk = 0.0
                    for b_rev in T.serial(16):
                        b_idx = 15 - b_rev
                        blk_s = aux_f32_sh[7, 32 + b_idx]
                        aux_f32_sh[7, 32 + b_idx] = carry_da
                        dA_chunk = dA_chunk + aux_f32_sh[7, 64 + b_idx] + carry_da * aux_f32_sh[7, 48 + b_idx]
                        carry_da = carry_da + blk_s
                    dA_bhc[bx, hx, cx] = dA_chunk
                    dD_bhc[bx, hx, cx] = dD_total
                T.sync_threads()

                for l in T.Parallel(L):
                    t = cx * L + l
                    if t < S:
                        da_l = aux_f32_sh[6, l] + aux_f32_sh[7, 32 + (l // 8)]
                        dDt[bx, t, hx] = aux_f32_sh[8, l] + aux_f32_sh[3, l] + da_l * a_val
                T.sync_threads()

    return ssm2_chunk_bwd_dx_ddt_sm100_tmem


def make_fwd_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    dtype,
    has_segment_ids: bool = False,
    threads: int = 128,
):
    """Build the serial SSM-2 forward ``@T.prim_func`` (short-sequence fallback).

    Grid: ``(repeat, n_groups, batch)`` where ``repeat = num_heads // n_groups``.
    Used when ``1 < S <= 16`` or ``P < 16`` or ``N < 16``.

    Args:
        batch: Batch size ``B``.
        seq_len: Sequence length ``S``.
        num_heads: Number of heads ``H`` (must be divisible by ``n_groups``).
        n_groups: Number of B/C groups ``G``; each group covers ``H//G`` heads.
        head_dim: Per-head feature dimension ``P``.
        ssm_state_size: SSM state size ``N``.
        dtype: Tensor dtype (float16 / bfloat16 / float32).
        has_segment_ids: When ``True``, accept ``SegIds (B, S)`` int32.
        threads: CUDA threads per CTA (default 128).

    Returns:
        ``@T.prim_func`` with signature ``(X, A, Bp, C, D, Dt, H0[, SegIds], Y, Hf)``
        where ``A``, ``D``, and ``Dt`` are float32.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, H, G, P, N_ = batch, seq_len, num_heads, n_groups, head_dim, ssm_state_size
    repeat = H // G
    eff_threads = 32 if P * N_ <= 128 else (64 if P * N_ <= 256 else threads)

    if has_segment_ids:

        @T.prim_func
        def ssm2_fwd_seg(
            X: T.Tensor((B, S, H, P), ts),
            A: T.Tensor((H,), accum),
            Bp: T.Tensor((B, S, G, N_), ts),
            C: T.Tensor((B, S, G, N_), ts),
            D: T.Tensor((H,), accum),
            Dt: T.Tensor((B, S, H), accum),
            H0: T.Tensor((B, H, P, N_), accum),
            SegIds: T.Tensor((B, S), "int32"),
            Y: T.Tensor((B, S, H, P), ts),
            Hf: T.Tensor((B, H, P, N_), accum),
        ):
            with T.Kernel(repeat, G, B, threads=eff_threads) as (rx, gx, bx):
                hx = gx * repeat + rx
                h_state = T.alloc_fragment((P, N_), accum)
                x_loc = T.alloc_fragment((P,), accum)
                Bp_loc = T.alloc_fragment((N_,), accum)
                C_loc = T.alloc_fragment((N_,), accum)
                dt_loc = T.alloc_fragment((1,), accum)
                A_loc = T.alloc_fragment((1,), accum)
                D_loc = T.alloc_fragment((1,), accum)
                dA = T.alloc_fragment((1,), accum)
                y_prod = T.alloc_fragment((P, N_), accum)
                y_loc = T.alloc_fragment((P,), accum)
                _group_ref = T.alloc_fragment((1,), accum)
                _head_ref = T.alloc_fragment((1,), accum)
                _ts_ref = T.alloc_fragment((1,), ts)
                _group_ref[0] = G
                _head_ref[0] = H

                seen = T.alloc_var("int32")
                prev_seg = T.alloc_var("int32")
                cur_seg = T.alloc_var("int32")
                is_valid = T.alloc_var("int32")
                is_reset = T.alloc_var("int32")

                A_loc[0] = A[hx]
                D_loc[0] = D[hx]
                seen = 0
                prev_seg = -1

                for i, n in T.Parallel(P, N_):
                    h_state[i, n] = H0[bx, hx, i, n]

                for t in T.serial(S):
                    cur_seg = T.Cast("int32", SegIds[bx, t])
                    is_valid = T.if_then_else(cur_seg >= 0, 1, 0)
                    is_reset = T.if_then_else((is_valid != 0) & (seen != 0) & (cur_seg != prev_seg), 1, 0)
                    valid_f = T.if_then_else(is_valid != 0, 1.0, 0.0)
                    keep_f = T.if_then_else(is_reset != 0, 0.0, 1.0)

                    for i in T.Parallel(P):
                        x_loc[i] = T.Cast(accum, X[bx, t, hx, i])
                    for n in T.Parallel(N_):
                        Bp_loc[n] = T.Cast(accum, Bp[bx, t, gx, n])
                        C_loc[n] = T.Cast(accum, C[bx, t, gx, n])
                    dt_loc[0] = Dt[bx, t, hx] * valid_f
                    dA[0] = T.if_then_else(is_valid != 0, T.exp(dt_loc[0] * A_loc[0]) * keep_f, 1.0)

                    for i, n in T.Parallel(P, N_):
                        h_state[i, n] = dA[0] * h_state[i, n] + dt_loc[0] * Bp_loc[n] * x_loc[i]

                    for i, n in T.Parallel(P, N_):
                        y_prod[i, n] = h_state[i, n] * C_loc[n]
                    T.reduce_sum(y_prod, y_loc, dim=1, clear=True)
                    for i in T.Parallel(P):
                        Y[bx, t, hx, i] = T.Cast(ts, (y_loc[i] + D_loc[0] * x_loc[i]) * valid_f)

                    if is_valid != 0:
                        seen = 1
                    prev_seg = T.if_then_else(is_valid != 0, cur_seg, -1)

                for i, n in T.Parallel(P, N_):
                    Hf[bx, hx, i, n] = h_state[i, n]

        return ssm2_fwd_seg

    @T.prim_func
    def ssm2_fwd(
        X: T.Tensor((B, S, H, P), ts),
        A: T.Tensor((H,), accum),
        Bp: T.Tensor((B, S, G, N_), ts),
        C: T.Tensor((B, S, G, N_), ts),
        D: T.Tensor((H,), accum),
        Dt: T.Tensor((B, S, H), accum),
        H0: T.Tensor((B, H, P, N_), accum),
        Y: T.Tensor((B, S, H, P), ts),
        Hf: T.Tensor((B, H, P, N_), accum),
    ):
        with T.Kernel(repeat, G, B, threads=eff_threads) as (rx, gx, bx):
            hx = gx * repeat + rx
            h_state = T.alloc_fragment((P, N_), accum)
            x_loc = T.alloc_fragment((P,), accum)
            Bp_loc = T.alloc_fragment((N_,), accum)
            C_loc = T.alloc_fragment((N_,), accum)
            dt_loc = T.alloc_fragment((1,), accum)
            A_loc = T.alloc_fragment((1,), accum)
            D_loc = T.alloc_fragment((1,), accum)
            dA = T.alloc_fragment((1,), accum)
            y_prod = T.alloc_fragment((P, N_), accum)
            y_loc = T.alloc_fragment((P,), accum)
            _group_ref = T.alloc_fragment((1,), accum)
            _head_ref = T.alloc_fragment((1,), accum)
            _ts_ref = T.alloc_fragment((1,), ts)
            _group_ref[0] = G
            _head_ref[0] = H

            A_loc[0] = A[hx]
            D_loc[0] = D[hx]

            for i, n in T.Parallel(P, N_):
                h_state[i, n] = H0[bx, hx, i, n]

            for t in T.serial(S):
                for i in T.Parallel(P):
                    x_loc[i] = T.Cast(accum, X[bx, t, hx, i])
                for n in T.Parallel(N_):
                    Bp_loc[n] = T.Cast(accum, Bp[bx, t, gx, n])
                    C_loc[n] = T.Cast(accum, C[bx, t, gx, n])
                dt_loc[0] = Dt[bx, t, hx]

                dA[0] = T.exp(dt_loc[0] * A_loc[0])

                for i, n in T.Parallel(P, N_):
                    h_state[i, n] = dA[0] * h_state[i, n] + dt_loc[0] * Bp_loc[n] * x_loc[i]

                for i, n in T.Parallel(P, N_):
                    y_prod[i, n] = h_state[i, n] * C_loc[n]
                T.reduce_sum(y_prod, y_loc, dim=1, clear=True)
                for i in T.Parallel(P):
                    Y[bx, t, hx, i] = T.Cast(ts, y_loc[i] + D_loc[0] * x_loc[i])

            for i, n in T.Parallel(P, N_):
                Hf[bx, hx, i, n] = h_state[i, n]

    return ssm2_fwd


def make_fwd_states_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    dtype,
    has_segment_ids: bool = False,
    threads: int = 128,
):
    """Serial SSM-2 forward emitting ``Hall (B, S, H, P, N)`` for short/small backward."""
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, H, G, P, N_ = batch, seq_len, num_heads, n_groups, head_dim, ssm_state_size
    repeat = H // G
    eff_threads = 32 if P * N_ <= 128 else (64 if P * N_ <= 256 else threads)
    use_smem_hall = (P * N_) < 128

    if has_segment_ids:

        @T.prim_func
        def ssm2_fwd_states_seg(
            X: T.Tensor((B, S, H, P), ts),
            A: T.Tensor((H,), accum),
            Bp: T.Tensor((B, S, G, N_), ts),
            C: T.Tensor((B, S, G, N_), ts),
            D: T.Tensor((H,), accum),
            Dt: T.Tensor((B, S, H), accum),
            H0: T.Tensor((B, H, P, N_), accum),
            SegIds: T.Tensor((B, S), "int32"),
            Y: T.Tensor((B, S, H, P), ts),
            Hf: T.Tensor((B, H, P, N_), accum),
            Hall: T.Tensor((B, S, H, P, N_), accum),
        ):
            with T.Kernel(repeat, G, B, threads=eff_threads) as (rx, gx, bx):
                hx = gx * repeat + rx
                h_state = T.alloc_fragment((P, N_), accum)
                if use_smem_hall:
                    h_sh = T.alloc_shared((P, N_), accum)
                    tid = T.get_thread_binding(0)
                x_loc = T.alloc_fragment((P,), accum)
                Bp_loc = T.alloc_fragment((N_,), accum)
                C_loc = T.alloc_fragment((N_,), accum)
                dt_loc = T.alloc_fragment((1,), accum)
                A_loc = T.alloc_fragment((1,), accum)
                D_loc = T.alloc_fragment((1,), accum)
                dA = T.alloc_fragment((1,), accum)
                y_prod = T.alloc_fragment((P, N_), accum)
                y_loc = T.alloc_fragment((P,), accum)
                _group_ref = T.alloc_fragment((1,), accum)
                _head_ref = T.alloc_fragment((1,), accum)
                _ts_ref = T.alloc_fragment((1,), ts)
                _group_ref[0] = G
                _head_ref[0] = H

                seen = T.alloc_var("int32")
                prev_seg = T.alloc_var("int32")
                cur_seg = T.alloc_var("int32")
                is_valid = T.alloc_var("int32")
                is_reset = T.alloc_var("int32")

                A_loc[0] = A[hx]
                D_loc[0] = D[hx]
                seen = 0
                prev_seg = -1
                for i, n in T.Parallel(P, N_):
                    h_state[i, n] = H0[bx, hx, i, n]

                for t in T.serial(S):
                    cur_seg = T.Cast("int32", SegIds[bx, t])
                    is_valid = T.if_then_else(cur_seg >= 0, 1, 0)
                    is_reset = T.if_then_else((is_valid != 0) & (seen != 0) & ((cur_seg - prev_seg) != 0), 1, 0)
                    valid_f = T.if_then_else(is_valid != 0, 1.0, 0.0)
                    keep_f = T.if_then_else(is_reset != 0, 0.0, 1.0)

                    for i in T.Parallel(P):
                        x_loc[i] = T.Cast(accum, X[bx, t, hx, i])
                    for n in T.Parallel(N_):
                        Bp_loc[n] = T.Cast(accum, Bp[bx, t, gx, n])
                        C_loc[n] = T.Cast(accum, C[bx, t, gx, n])
                    dt_loc[0] = Dt[bx, t, hx] * valid_f
                    dA[0] = T.if_then_else(is_valid != 0, T.exp(dt_loc[0] * A_loc[0]) * keep_f, 1.0)
                    for i, n in T.Parallel(P, N_):
                        h_state[i, n] = dA[0] * h_state[i, n] + dt_loc[0] * Bp_loc[n] * x_loc[i]
                    for i, n in T.Parallel(P, N_):
                        y_prod[i, n] = h_state[i, n] * C_loc[n]
                    T.reduce_sum(y_prod, y_loc, dim=1, clear=True)
                    for i in T.Parallel(P):
                        Y[bx, t, hx, i] = T.Cast(ts, (y_loc[i] + D_loc[0] * x_loc[i]) * valid_f)
                    if use_smem_hall:
                        for i, n in T.Parallel(P, N_):
                            h_sh[i, n] = h_state[i, n]
                        T.sync_threads()
                        for idx in T.serial(T.ceildiv(P * N_, eff_threads)):
                            flat = idx * eff_threads + tid
                            if flat < P * N_:
                                Hall[bx, t, hx, flat // N_, flat % N_] = h_sh[flat // N_, flat % N_]
                        T.sync_threads()
                    else:
                        for i, n in T.Parallel(P, N_):
                            Hall[bx, t, hx, i, n] = h_state[i, n]

                    if is_valid != 0:
                        seen = 1
                    prev_seg = T.if_then_else(is_valid != 0, cur_seg, -1)

                for i, n in T.Parallel(P, N_):
                    Hf[bx, hx, i, n] = h_state[i, n]

        return ssm2_fwd_states_seg

    @T.prim_func
    def ssm2_fwd_states(
        X: T.Tensor((B, S, H, P), ts),
        A: T.Tensor((H,), accum),
        Bp: T.Tensor((B, S, G, N_), ts),
        C: T.Tensor((B, S, G, N_), ts),
        D: T.Tensor((H,), accum),
        Dt: T.Tensor((B, S, H), accum),
        H0: T.Tensor((B, H, P, N_), accum),
        Y: T.Tensor((B, S, H, P), ts),
        Hf: T.Tensor((B, H, P, N_), accum),
        Hall: T.Tensor((B, S, H, P, N_), accum),
    ):
        with T.Kernel(repeat, G, B, threads=eff_threads) as (rx, gx, bx):
            hx = gx * repeat + rx
            h_state = T.alloc_fragment((P, N_), accum)
            if use_smem_hall:
                h_sh = T.alloc_shared((P, N_), accum)
                tid = T.get_thread_binding(0)
            x_loc = T.alloc_fragment((P,), accum)
            Bp_loc = T.alloc_fragment((N_,), accum)
            C_loc = T.alloc_fragment((N_,), accum)
            dt_loc = T.alloc_fragment((1,), accum)
            A_loc = T.alloc_fragment((1,), accum)
            D_loc = T.alloc_fragment((1,), accum)
            dA = T.alloc_fragment((1,), accum)
            y_prod = T.alloc_fragment((P, N_), accum)
            y_loc = T.alloc_fragment((P,), accum)
            _group_ref = T.alloc_fragment((1,), accum)
            _head_ref = T.alloc_fragment((1,), accum)
            _ts_ref = T.alloc_fragment((1,), ts)
            _group_ref[0] = G
            _head_ref[0] = H

            A_loc[0] = A[hx]
            D_loc[0] = D[hx]
            for i, n in T.Parallel(P, N_):
                h_state[i, n] = H0[bx, hx, i, n]

            for t in T.serial(S):
                for i in T.Parallel(P):
                    x_loc[i] = T.Cast(accum, X[bx, t, hx, i])
                for n in T.Parallel(N_):
                    Bp_loc[n] = T.Cast(accum, Bp[bx, t, gx, n])
                    C_loc[n] = T.Cast(accum, C[bx, t, gx, n])
                dt_loc[0] = Dt[bx, t, hx]
                dA[0] = T.exp(dt_loc[0] * A_loc[0])
                for i, n in T.Parallel(P, N_):
                    h_state[i, n] = dA[0] * h_state[i, n] + dt_loc[0] * Bp_loc[n] * x_loc[i]
                for i, n in T.Parallel(P, N_):
                    y_prod[i, n] = h_state[i, n] * C_loc[n]
                T.reduce_sum(y_prod, y_loc, dim=1, clear=True)
                for i in T.Parallel(P):
                    Y[bx, t, hx, i] = T.Cast(ts, y_loc[i] + D_loc[0] * x_loc[i])
                if use_smem_hall:
                    for i, n in T.Parallel(P, N_):
                        h_sh[i, n] = h_state[i, n]
                    T.sync_threads()
                    for idx in T.serial(T.ceildiv(P * N_, eff_threads)):
                        flat = idx * eff_threads + tid
                        if flat < P * N_:
                            Hall[bx, t, hx, flat // N_, flat % N_] = h_sh[flat // N_, flat % N_]
                    T.sync_threads()
                else:
                    for i, n in T.Parallel(P, N_):
                        Hall[bx, t, hx, i, n] = h_state[i, n]

            for i, n in T.Parallel(P, N_):
                Hf[bx, hx, i, n] = h_state[i, n]

    return ssm2_fwd_states


def make_bwd_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    dtype,
    has_segment_ids: bool = False,
    threads: int = 128,
):
    """Serial SSM-2 reverse-time adjoint scan for short-sequence / small-dim fallback."""
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, H, G, P, N_ = batch, seq_len, num_heads, n_groups, head_dim, ssm_state_size
    repeat = H // G
    eff_threads = 32 if P * N_ <= 128 else (64 if P * N_ <= 256 else threads)
    use_smem_hall = (P * N_) < 128

    if has_segment_ids:

        @T.prim_func
        def ssm2_bwd_seg(
            X: T.Tensor((B, S, H, P), ts),
            A: T.Tensor((H,), accum),
            Bp: T.Tensor((B, S, G, N_), ts),
            C: T.Tensor((B, S, G, N_), ts),
            D: T.Tensor((H,), accum),
            Dt: T.Tensor((B, S, H), accum),
            H0: T.Tensor((B, H, P, N_), accum),
            Hall: T.Tensor((B, S, H, P, N_), accum),
            dY: T.Tensor((B, S, H, P), ts),
            dHf: T.Tensor((B, H, P, N_), accum),
            SegIds: T.Tensor((B, S), "int32"),
            dX: T.Tensor((B, S, H, P), accum),
            dA_p: T.Tensor((B, H), accum),
            dBp_o: T.Tensor((B, S, H, N_), accum),
            dC_o: T.Tensor((B, S, H, N_), accum),
            dD_p: T.Tensor((B, H), accum),
            dDt: T.Tensor((B, S, H), accum),
            dH0: T.Tensor((B, H, P, N_), accum),
        ):
            with T.Kernel(repeat, G, B, threads=eff_threads) as (rx, gx, bx):
                hx = gx * repeat + rx
                dh = T.alloc_fragment((P, N_), accum)
                h_cur = T.alloc_fragment((P, N_), accum)
                h_prev = T.alloc_fragment((P, N_), accum)
                if use_smem_hall:
                    h_cur_sh = T.alloc_shared((P, N_), accum)
                    h_prev_sh = T.alloc_shared((P, N_), accum)
                    tid = T.get_thread_binding(0)
                x_loc = T.alloc_fragment((P,), accum)
                dy_loc = T.alloc_fragment((P,), accum)
                Bp_loc = T.alloc_fragment((N_,), accum)
                C_loc = T.alloc_fragment((N_,), accum)
                dt_loc = T.alloc_fragment((1,), accum)
                A_loc = T.alloc_fragment((1,), accum)
                D_loc = T.alloc_fragment((1,), accum)
                dA_t = T.alloc_fragment((1,), accum)
                d_dBx = T.alloc_fragment((P, N_), accum)
                tmp_pn = T.alloc_fragment((P, N_), accum)
                tmp_p = T.alloc_fragment((P,), accum)
                tmp_n = T.alloc_fragment((N_,), accum)
                scal = T.alloc_fragment((1,), accum)
                dA_acc = T.alloc_fragment((1,), accum)
                dD_acc = T.alloc_fragment((1,), accum)
                _group_ref = T.alloc_fragment((1,), accum)
                _head_ref = T.alloc_fragment((1,), accum)
                _ts_ref = T.alloc_fragment((1,), ts)
                _group_ref[0] = G
                _head_ref[0] = H

                first_valid_t = T.alloc_var("int32")
                s_scan = T.alloc_var("int32")
                cur_seg = T.alloc_var("int32")
                prev_seg = T.alloc_var("int32")
                is_valid = T.alloc_var("int32")
                is_reset = T.alloc_var("int32")

                A_loc[0] = A[hx]
                D_loc[0] = D[hx]
                dA_acc[0] = 0.0
                dD_acc[0] = 0.0

                first_valid_t = S
                for t_scan in T.serial(S):
                    s_scan = T.Cast("int32", SegIds[bx, t_scan])
                    if (first_valid_t == S) & (s_scan >= 0):
                        first_valid_t = t_scan

                for i, n in T.Parallel(P, N_):
                    dh[i, n] = dHf[bx, hx, i, n]

                for t_rev in T.serial(S):
                    t = S - 1 - t_rev
                    cur_seg = T.Cast("int32", SegIds[bx, t])
                    prev_seg = T.if_then_else(t > 0, T.Cast("int32", SegIds[bx, T.max(t - 1, 0)]), -1)
                    is_valid = T.if_then_else(cur_seg >= 0, 1, 0)
                    is_reset = T.if_then_else((is_valid != 0) & (t > first_valid_t) & ((cur_seg - prev_seg) != 0), 1, 0)
                    valid_f = T.if_then_else(is_valid != 0, 1.0, 0.0)
                    keep_f = T.if_then_else(is_reset != 0, 0.0, 1.0)

                    for i in T.Parallel(P):
                        x_loc[i] = T.Cast(accum, X[bx, t, hx, i])
                        dy_loc[i] = T.Cast(accum, dY[bx, t, hx, i]) * valid_f
                    for n in T.Parallel(N_):
                        Bp_loc[n] = T.Cast(accum, Bp[bx, t, gx, n])
                        C_loc[n] = T.Cast(accum, C[bx, t, gx, n])
                    dt_loc[0] = Dt[bx, t, hx] * valid_f
                    dA_t[0] = T.exp(dt_loc[0] * A_loc[0])

                    if use_smem_hall:
                        for idx in T.serial(T.ceildiv(P * N_, eff_threads)):
                            flat = idx * eff_threads + tid
                            if flat < P * N_:
                                pi = flat // N_
                                ni = flat % N_
                                h_cur_sh[pi, ni] = Hall[bx, t, hx, pi, ni]
                                h_prev_sh[pi, ni] = (
                                    T.if_then_else(
                                        t == 0,
                                        H0[bx, hx, pi, ni],
                                        Hall[bx, T.max(t - 1, 0), hx, pi, ni],
                                    )
                                    * keep_f
                                )
                        T.sync_threads()
                        for i, n in T.Parallel(P, N_):
                            h_cur[i, n] = h_cur_sh[i, n]
                            h_prev[i, n] = h_prev_sh[i, n]
                        T.sync_threads()
                    else:
                        for i, n in T.Parallel(P, N_):
                            h_cur[i, n] = Hall[bx, t, hx, i, n]
                            h_prev[i, n] = (
                                T.if_then_else(
                                    t == 0,
                                    H0[bx, hx, i, n],
                                    Hall[bx, T.max(t - 1, 0), hx, i, n],
                                )
                                * keep_f
                            )

                    for i, n in T.Parallel(P, N_):
                        dh[i, n] = dh[i, n] + C_loc[n] * dy_loc[i]

                    d_dA = T.alloc_fragment((1,), accum)
                    for i, n in T.Parallel(P, N_):
                        d_dBx[i, n] = dh[i, n] * valid_f
                        tmp_pn[i, n] = d_dBx[i, n] * h_prev[i, n]
                    T.reduce_sum(tmp_pn, tmp_p, dim=1, clear=True)
                    T.reduce_sum(tmp_p, d_dA, dim=0, clear=True)
                    dA_acc[0] = dA_acc[0] + d_dA[0] * dt_loc[0] * dA_t[0]

                    for i, n in T.Parallel(P, N_):
                        tmp_pn[i, n] = h_cur[i, n] * dy_loc[i]
                    T.reduce_sum(tmp_pn, tmp_n, dim=0, clear=True)
                    for n in T.Parallel(N_):
                        dC_o[bx, t, hx, n] = tmp_n[n]

                    for i, n in T.Parallel(P, N_):
                        tmp_pn[i, n] = d_dBx[i, n] * dt_loc[0] * x_loc[i]
                    T.reduce_sum(tmp_pn, tmp_n, dim=0, clear=True)
                    for n in T.Parallel(N_):
                        dBp_o[bx, t, hx, n] = tmp_n[n]

                    for i, n in T.Parallel(P, N_):
                        tmp_pn[i, n] = d_dBx[i, n] * Bp_loc[n] * x_loc[i]
                    T.reduce_sum(tmp_pn, tmp_p, dim=1, clear=True)
                    T.reduce_sum(tmp_p, scal, dim=0, clear=True)
                    dDt[bx, t, hx] = (scal[0] + d_dA[0] * A_loc[0] * dA_t[0]) * valid_f

                    for i, n in T.Parallel(P, N_):
                        tmp_pn[i, n] = d_dBx[i, n] * dt_loc[0] * Bp_loc[n]
                    T.reduce_sum(tmp_pn, tmp_p, dim=1, clear=True)
                    for i in T.Parallel(P):
                        dX[bx, t, hx, i] = tmp_p[i] + D_loc[0] * dy_loc[i]

                    for i, n in T.Parallel(P, N_):
                        tmp_pn[i, n] = T.if_then_else(n == 0, dy_loc[i] * x_loc[i], 0.0)
                    T.reduce_sum(tmp_pn, tmp_p, dim=1, clear=True)
                    T.reduce_sum(tmp_p, scal, dim=0, clear=True)
                    dD_acc[0] = dD_acc[0] + scal[0]

                    dh_scale = T.if_then_else(is_valid != 0, dA_t[0] * keep_f, 1.0)
                    for i, n in T.Parallel(P, N_):
                        dh[i, n] = dh_scale * dh[i, n]

                dA_p[bx, hx] = dA_acc[0]
                dD_p[bx, hx] = dD_acc[0]
                for i, n in T.Parallel(P, N_):
                    dH0[bx, hx, i, n] = dh[i, n]

        return ssm2_bwd_seg

    @T.prim_func
    def ssm2_bwd(
        X: T.Tensor((B, S, H, P), ts),
        A: T.Tensor((H,), accum),
        Bp: T.Tensor((B, S, G, N_), ts),
        C: T.Tensor((B, S, G, N_), ts),
        D: T.Tensor((H,), accum),
        Dt: T.Tensor((B, S, H), accum),
        H0: T.Tensor((B, H, P, N_), accum),
        Hall: T.Tensor((B, S, H, P, N_), accum),
        dY: T.Tensor((B, S, H, P), ts),
        dHf: T.Tensor((B, H, P, N_), accum),
        dX: T.Tensor((B, S, H, P), accum),
        dA_p: T.Tensor((B, H), accum),
        dBp_o: T.Tensor((B, S, H, N_), accum),
        dC_o: T.Tensor((B, S, H, N_), accum),
        dD_p: T.Tensor((B, H), accum),
        dDt: T.Tensor((B, S, H), accum),
        dH0: T.Tensor((B, H, P, N_), accum),
    ):
        with T.Kernel(repeat, G, B, threads=eff_threads) as (rx, gx, bx):
            hx = gx * repeat + rx
            dh = T.alloc_fragment((P, N_), accum)
            h_cur = T.alloc_fragment((P, N_), accum)
            h_prev = T.alloc_fragment((P, N_), accum)
            if use_smem_hall:
                h_cur_sh = T.alloc_shared((P, N_), accum)
                h_prev_sh = T.alloc_shared((P, N_), accum)
                tid = T.get_thread_binding(0)
            x_loc = T.alloc_fragment((P,), accum)
            dy_loc = T.alloc_fragment((P,), accum)
            Bp_loc = T.alloc_fragment((N_,), accum)
            C_loc = T.alloc_fragment((N_,), accum)
            dt_loc = T.alloc_fragment((1,), accum)
            A_loc = T.alloc_fragment((1,), accum)
            D_loc = T.alloc_fragment((1,), accum)
            dA_t = T.alloc_fragment((1,), accum)
            d_dBx = T.alloc_fragment((P, N_), accum)
            tmp_pn = T.alloc_fragment((P, N_), accum)
            tmp_p = T.alloc_fragment((P,), accum)
            tmp_n = T.alloc_fragment((N_,), accum)
            scal = T.alloc_fragment((1,), accum)
            dA_acc = T.alloc_fragment((1,), accum)
            dD_acc = T.alloc_fragment((1,), accum)
            _group_ref = T.alloc_fragment((1,), accum)
            _head_ref = T.alloc_fragment((1,), accum)
            _ts_ref = T.alloc_fragment((1,), ts)
            _group_ref[0] = G
            _head_ref[0] = H

            A_loc[0] = A[hx]
            D_loc[0] = D[hx]
            dA_acc[0] = 0.0
            dD_acc[0] = 0.0
            for i, n in T.Parallel(P, N_):
                dh[i, n] = dHf[bx, hx, i, n]

            for t_rev in T.serial(S):
                t = S - 1 - t_rev
                for i in T.Parallel(P):
                    x_loc[i] = T.Cast(accum, X[bx, t, hx, i])
                    dy_loc[i] = T.Cast(accum, dY[bx, t, hx, i])
                for n in T.Parallel(N_):
                    Bp_loc[n] = T.Cast(accum, Bp[bx, t, gx, n])
                    C_loc[n] = T.Cast(accum, C[bx, t, gx, n])
                dt_loc[0] = Dt[bx, t, hx]
                dA_t[0] = T.exp(dt_loc[0] * A_loc[0])

                if use_smem_hall:
                    for idx in T.serial(T.ceildiv(P * N_, eff_threads)):
                        flat = idx * eff_threads + tid
                        if flat < P * N_:
                            pi = flat // N_
                            ni = flat % N_
                            h_cur_sh[pi, ni] = Hall[bx, t, hx, pi, ni]
                            h_prev_sh[pi, ni] = T.if_then_else(
                                t == 0,
                                H0[bx, hx, pi, ni],
                                Hall[bx, T.max(t - 1, 0), hx, pi, ni],
                            )
                    T.sync_threads()
                    for i, n in T.Parallel(P, N_):
                        h_cur[i, n] = h_cur_sh[i, n]
                        h_prev[i, n] = h_prev_sh[i, n]
                    T.sync_threads()
                else:
                    for i, n in T.Parallel(P, N_):
                        h_cur[i, n] = Hall[bx, t, hx, i, n]
                        h_prev[i, n] = T.if_then_else(
                            t == 0,
                            H0[bx, hx, i, n],
                            Hall[bx, T.max(t - 1, 0), hx, i, n],
                        )

                for i, n in T.Parallel(P, N_):
                    dh[i, n] = dh[i, n] + C_loc[n] * dy_loc[i]

                d_dA = T.alloc_fragment((1,), accum)
                for i, n in T.Parallel(P, N_):
                    d_dBx[i, n] = dh[i, n]
                    tmp_pn[i, n] = dh[i, n] * h_prev[i, n]
                T.reduce_sum(tmp_pn, tmp_p, dim=1, clear=True)
                T.reduce_sum(tmp_p, d_dA, dim=0, clear=True)
                dA_acc[0] = dA_acc[0] + d_dA[0] * dt_loc[0] * dA_t[0]

                for i, n in T.Parallel(P, N_):
                    tmp_pn[i, n] = h_cur[i, n] * dy_loc[i]
                T.reduce_sum(tmp_pn, tmp_n, dim=0, clear=True)
                for n in T.Parallel(N_):
                    dC_o[bx, t, hx, n] = tmp_n[n]

                for i, n in T.Parallel(P, N_):
                    tmp_pn[i, n] = d_dBx[i, n] * dt_loc[0] * x_loc[i]
                T.reduce_sum(tmp_pn, tmp_n, dim=0, clear=True)
                for n in T.Parallel(N_):
                    dBp_o[bx, t, hx, n] = tmp_n[n]

                for i, n in T.Parallel(P, N_):
                    tmp_pn[i, n] = d_dBx[i, n] * Bp_loc[n] * x_loc[i]
                T.reduce_sum(tmp_pn, tmp_p, dim=1, clear=True)
                T.reduce_sum(tmp_p, scal, dim=0, clear=True)
                dDt[bx, t, hx] = scal[0] + d_dA[0] * A_loc[0] * dA_t[0]

                for i, n in T.Parallel(P, N_):
                    tmp_pn[i, n] = d_dBx[i, n] * dt_loc[0] * Bp_loc[n]
                T.reduce_sum(tmp_pn, tmp_p, dim=1, clear=True)
                for i in T.Parallel(P):
                    dX[bx, t, hx, i] = tmp_p[i] + D_loc[0] * dy_loc[i]

                for i, n in T.Parallel(P, N_):
                    tmp_pn[i, n] = T.if_then_else(n == 0, dy_loc[i] * x_loc[i], 0.0)
                T.reduce_sum(tmp_pn, tmp_p, dim=1, clear=True)
                T.reduce_sum(tmp_p, scal, dim=0, clear=True)
                dD_acc[0] = dD_acc[0] + scal[0]

                for i, n in T.Parallel(P, N_):
                    dh[i, n] = dA_t[0] * dh[i, n]

            dA_p[bx, hx] = dA_acc[0]
            dD_p[bx, hx] = dD_acc[0]
            for i, n in T.Parallel(P, N_):
                dH0[bx, hx, i, n] = dh[i, n]

    return ssm2_bwd


def make_init_state_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    ssm_state_size: int,
    dtype,
    threads: int = 128,
):
    """Build the SSM-2 zero-state initialiser ``@T.prim_func``.

    Grid: ``(num_heads, batch)``. Writes zero fp32 ``(B, H, P, N)`` state.

    Args:
        batch: Batch size ``B``.
        seq_len: Sequence length ``S`` (dtype-probe only).
        num_heads: Number of heads ``H``.
        head_dim: Per-head feature dimension ``P``.
        ssm_state_size: SSM state size ``N``.
        dtype: Input tensor dtype.
        threads: CUDA threads per CTA (default 128).

    Returns:
        ``@T.prim_func`` with signature ``(X, H0)``; ``X`` is read-only.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, H, P, N_ = batch, seq_len, num_heads, head_dim, ssm_state_size

    @T.prim_func
    def ssm2_init_state(
        X: T.Tensor((B, S, H, P), ts),
        H0: T.Tensor((B, H, P, N_), accum),
    ):
        with T.Kernel(H, B, threads=threads) as (hx, bx):
            _ts_ref = T.alloc_fragment((1,), ts)
            _seq_ref = T.alloc_fragment((1,), accum)
            _ts_ref[0] = X[0, 0, 0, 0]
            _seq_ref[0] = S
            for i, n in T.Parallel(P, N_):
                H0[bx, hx, i, n] = 0.0

    return ssm2_init_state


def make_reduce_bh_prim_func(
    *,
    batch: int,
    num_heads: int,
    dtype,
    threads: int = 128,
):
    """Build the SSM-2 batch-reduce ``@T.prim_func`` for ``(B, H)`` partials.

    Sums ``Partials`` over the batch axis: ``Out[h] = sum_b Partials[b, h]``.

    Args:
        batch: Batch size ``B``.
        num_heads: Number of heads ``H``.
        dtype: Output dtype.
        threads: CUDA threads per CTA (default 128).

    Returns:
        ``@T.prim_func`` with signature ``(Partials, Out)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, H = batch, num_heads

    @T.prim_func
    def ssm2_reduce_bh(
        Partials: T.Tensor((B, H), accum),
        Out: T.Tensor((H,), ts),
    ):
        with T.Kernel(H, 1, threads=threads) as (hx, _):
            total = T.alloc_fragment((1,), accum)
            _ts_ref = T.alloc_fragment((1,), ts)
            total[0] = 0.0
            for b in T.serial(B):
                total[0] = total[0] + Partials[b, hx]
            Out[hx] = T.Cast(ts, total[0])

    return ssm2_reduce_bh


def make_reduce_bshn_to_bsgn_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    n_groups: int,
    ssm_state_size: int,
    dtype,
    threads: int = 128,
):
    """Build the SSM-2 head-to-group reduce ``@T.prim_func``.

    Folds per-head gradients ``(B, S, H, N)`` back to grouped shape
    ``(B, S, G, N)`` by summing the ``repeat = H // G`` heads within each group.

    Grid: ``(seq_len, n_groups, batch)`` so long sequences (``> 65535`` tokens)
    ride ``gridDim.x`` without violating CUDA's ``gridDim.y`` limit.

    Args:
        batch: Batch size ``B``.
        seq_len: Sequence length ``S``.
        num_heads: Total number of heads ``H``.
        n_groups: Number of B/C groups ``G`` (``H`` must be divisible by ``G``).
        ssm_state_size: SSM state size ``N``.
        dtype: Output dtype.
        threads: CUDA threads per CTA (default 128).

    Returns:
        ``@T.prim_func`` with signature ``(Partials, Out)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, H, G, N_ = batch, seq_len, num_heads, n_groups, ssm_state_size
    repeat = H // G

    @T.prim_func
    def ssm2_reduce_bshn_to_bsgn(
        Partials: T.Tensor((B, S, H, N_), ts),
        Out: T.Tensor((B, S, G, N_), ts),
    ):
        with T.Kernel(S, G, B, threads=threads) as (tx, gx, bx):
            total = T.alloc_fragment((N_,), accum)
            _head_ref = T.alloc_fragment((1,), accum)
            _head_ref[0] = H
            for n in T.Parallel(N_):
                total[n] = 0.0
            for r in T.serial(repeat):
                hx = gx * repeat + r
                for n in T.Parallel(N_):
                    total[n] = total[n] + T.Cast(accum, Partials[bx, tx, hx, n])
            for n in T.Parallel(N_):
                Out[bx, tx, gx, n] = T.Cast(ts, total[n])

    return ssm2_reduce_bshn_to_bsgn
