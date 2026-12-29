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

"""tile-lang prim_func factories for FlashAttention-2 forward and backward.

Blackwell SM100/SM103 TMEM + ``tcgen05`` path (``bf16``/``fp16``, ``D in {64, 128, 256}``,
dense / causal / sliding-window MHA and native GQA/MQA):
    Operates directly on public ``(B, N, H, D)`` (BSHD) with zero transposes.
    Exposes every multi-tile ``T.Pipelined`` loop directly at the top level of
    ``with T.Kernel(...)`` (never nested inside ``T.serial`` or runtime ``if``)
    with pure TMA-compatible ``T.copy`` loads so TileLang 0.1.9 automatically
    triggers Blackwell ``ProducerConsumerWarpSpecialized`` (dedicated 128-thread
    TMA producer warpgroup + consumer ``tcgen05`` warpgroups, ``CUtensorMap`` +
    ``tl::tma_load``). Allocates all GEMM accumulators in Blackwell Tensor
    Memory (``T.alloc_tmem`` with uniform ``M = 128`` rows) paired with
    dedicated per-GEMM ``T.alloc_barrier(1)`` mbarriers so every GEMM lowers to
    Blackwell ``tcgen05.mma`` (2,250 BF16 TFLOPS on B300):
        1. ``make_fwd_sm100_tmem_prim_func`` (``flash_attn_fwd_sm100_tmem``):
           ``S_tmem (128, BN)`` + ``PV_tmem (128, D)`` (<= 256 TMEM cols),
           unified ``S_local``/``PV_local`` register fragment when ``BN == D``
           (128 regs/consumer thr -> zero spilling under 384-thread WS),
           top-level 2-stage TMA ``T.Pipelined``, and block-uniform fast path
           skipping causal/window masking on all interior tiles.
        2. ``make_bwd_dq_sm100_tmem_prim_func`` (``flash_attn_bwd_dq_sm100_tmem``):
           ``dQ_tmem (128, D)`` persistent in TMEM across the entire K-loop +
           separate ``S_tmem (128, BN)`` and ``dP_tmem (128, BN)`` (<= 320 TMEM
           cols), ``T.use_swizzle(panel_size=16)`` GQA L2 head grouping,
           register-resident ``L_tile``/``D_tile`` (zero SMEM reads in K-loop),
           176 KiB SMEM at ``128x64, stages=3, threads=256`` (zero spilling
           under 384-thread WS), top-level 3-stage TMA ``T.Pipelined``, and
           fused single-pass ``exp2`` + ``dS`` loop with block-uniform unmasked
           fast path.
        3. ``make_bwd_dkv_gqa_sm100_tmem_prim_func``
           (``flash_attn_bwd_dkv_gqa_sm100_tmem``):
           zero-atomic GQA-grouped backward over all ``G_sub`` query heads per
           KV tile (``K_sh``/``V_sh`` loaded ONCE -> 16x less KV traffic on
           32:2 GQA), ``T.use_swizzle(panel_size=16)``, transposed
           ``ST = K @ Q^T`` / ``dPT = V @ dO^T`` back-to-back followed by a
           single fused ``exp2 + dS`` pass writing separate ``PT_shared`` and
           ``dST_shared`` tiles before back-to-back ``dV``/``dK`` GEMMs (halving
           consumer barriers and eliminating the second ``(BN, BM)`` loop!),
           all four TMEM buffers sharing exact ``M = 128`` rows (<= 384 TMEM
           cols, 161 KiB SMEM at ``64x128, stages=2, threads=256``, zero
           register spilling, zero ``transpose_A`` GEMMs), top-level pure-TMA
           ``T.Pipelined`` (including 1D TMA ``L``/``Delta``), and block-uniform
           unmasked fast path skipping causal/window masking on all interior Q
           tiles.

Lean path (non-SM100 GPUs, ``float32``, or other head dims):
    Operates directly on the public ``(B, N, H, D)`` (BSHD) layout with zero
    host/XLA transposes. ``L`` and ``Delta`` stay compact ``(B, H, N)`` in fp32.

    Forward:
        ``make_fwd_prim_func(Q, K, V, O, L)``
        - Grid ``(H, ceildiv(NQ, BM), B)`` with causal Q-block reversal so
          heaviest blocks launch first and all GQA query heads share K/V in L2.
        - Single in-place ``S_local`` fragment (no duplicate ``P_local``),
          ``T.GemmWarpPolicy.FullRow`` when warp-aligned, fused ``scale * log2e``
          FMA, and ``clear_accum=True``.

    Backward (zero-atomic 2-kernel + preprocess GQA architecture):
        1. ``make_bwd_preprocess_prim_func(O, dO, Delta)``:
           vectorized ``T.copy`` into SMEM + single fp32 product fragment.
        2. ``make_bwd_dkdv_prim_func(Q, K, V, dO, L, Delta, dK, dV)``:
           grid ``(HK * g_splits, ceildiv(NK, BN), B)`` (zero atomics, zero KV
           reload across all ``G_sub = (H // HK) // g_splits`` query heads).
           Reuses a single ``P_dS_shared`` SMEM tile, eliminates ``P_local`` and
           ``dS_local`` fragments (fits 3-stage pipelining at ``64x128`` with
           zero register spilling), and flattens ``(m_iter_desc, g)`` into one
           uninterrupted ``T.Pipelined`` loop for lockstep L2 broadcast reuse of
           ``Q`` / ``dO`` / ``L`` / ``Delta``.
        3. ``make_bwd_reduce_dkdv_prim_func(dK_part, dV_part, dK, dV)``:
           only used when ``g_splits > 1`` (small/medium GQA sequences where
           ``ceildiv(NK, BN) * HK * B < 256``) to saturate SM100 CTAs without
           atomics.
        4. ``make_bwd_dq_prim_func(Q, K, V, dO, L, Delta, dQ)``:
           grid ``(H, ceildiv(NQ, BM), B)`` with causal Q-block reversal (zero
           atomics, 16x GQA L2 reuse on K/V, 3-stage pipelining at ``128x64``,
           ``T.GemmWarpPolicy.FullRow`` when warp-aligned).

Feature-complete path (bias / mask / sliding_window / segments / softcap /
sinks / dropout / unnormalized output):
    Uses ``make_fwd_prim_func_full``, ``make_bwd_dkdv_prim_func_full``, and
    ``make_bwd_dq_prim_func_full`` on ``(B, H, N, D)`` buffers.

All kernels are pure tile-lang (no Triton, no Pallas, no XLA) and lower
through TVM-FFI to a CUDA cubin that the JAX bridge calls via
``jax.ffi.ffi_call``.
"""

import tilelang.language as T


def _dtype_str(dtype) -> str:
    """Return the tile-lang dtype string for a NumPy/JAX dtype object."""
    import jax.numpy as jnp

    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang flash attention: {dtype}")
    return mapping[canonical]


def _scalar_dtype_str(dtype) -> str:
    """Return a tile-lang dtype string for scalar feature buffers."""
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
        raise TypeError(f"Unsupported dtype for tile-lang flash attention feature buffer: {dtype}")
    return mapping[canonical]


def _should_swizzle(head_dim: int, ts: str) -> bool:
    """Return whether 2D SMEM swizzling is safe for ``(head_dim, ts)``."""
    if head_dim % 16 != 0:
        return False
    return head_dim >= 32 if ts in ("float16", "bfloat16") else head_dim >= 16


def _can_use_full_row_policy(block_m: int, block_n: int, head_dim: int, threads: int) -> bool:
    """Return whether ``T.GemmWarpPolicy.FullRow`` is MMA-legal for ``(BM, BN, D, threads)``."""
    if threads < 32 or threads % 32 != 0:
        return False
    num_warps = threads // 32
    min_m = num_warps * 16
    return (
        block_m >= min_m
        and block_m % min_m == 0
        and block_n >= 16
        and block_n % 16 == 0
        and head_dim >= 16
        and head_dim % 16 == 0
    )


def _validate_sm100_tmem_args(
    *,
    ts: str,
    head_dim: int,
    tmem_rows: int,
    inner_tile: int,
    threads: int,
    kernel_name: str,
) -> None:
    """Validate Blackwell SM100 TMEM + ``tcgen05`` shape and thread invariants."""
    if ts not in ("float16", "bfloat16"):
        raise ValueError(f"{kernel_name} supports float16/bfloat16 only, got {ts!r}.")
    if head_dim not in (64, 128, 256):
        raise ValueError(f"{kernel_name} supports head_dim in (64, 128, 256), got {head_dim}.")
    if tmem_rows != 128:
        raise ValueError(f"{kernel_name} requires 128-row TMEM accumulators (atom_m=128), got {tmem_rows}.")
    if head_dim == 256:
        if inner_tile != 64:
            raise ValueError(f"{kernel_name} requires tile width 64 for head_dim=256, got {inner_tile}.")
        if threads != 256:
            raise ValueError(f"{kernel_name} requires threads=256 for head_dim=256, got {threads}.")
    else:
        if inner_tile not in (64, 128):
            raise ValueError(f"{kernel_name} requires tile width in (64, 128), got {inner_tile}.")
        if threads not in (128, 256):
            raise ValueError(f"{kernel_name} requires threads in (128, 256) so warps divide N, got {threads}.")


def make_fwd_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int | None = None,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    block_m: int = 128,
    block_n: int = 128,
    softmax_scale: float,
    causal: bool,
    window: tuple[int, int] | None = None,
    dtype,
    num_stages: int = 2,
    threads: int = 256,
):
    """Build Blackwell SM100 TMEM + ``tcgen05`` BSHD forward ``@T.prim_func``.

    Uses two 128-row TMEM accumulators: ``S_tmem (128, BN)`` for ``Q @ K^T`` and
    ``PV_tmem (128, D)`` for ``P @ V`` (total <= 256 TMEM cols <= 512), each
    paired with its own dedicated ``T.alloc_barrier(1)`` mbarrier so TileLang
    lowers both GEMMs to native Blackwell ``tcgen05.mma``. Exposes the K-tile
    ``T.Pipelined`` loop directly at the top level of ``with T.Kernel(...)`` so
    TileLang 0.1.9 triggers automatic ``ProducerConsumerWarpSpecialized`` +
    hardware TMA (``tl::tma_load``), unifies ``S_local`` and ``PV_local`` when
    ``BN == D`` to eliminate register spilling under 384-thread WS, and skips
    causal/window masking on all interior tiles via a block-uniform check.

    SMEM budget (bf16/fp16):
        - ``D=256, BM=128, BN=64, stages=2``: ``208 KiB <= 208 KiB`` (split ``128+128``, 384 TMEM cols).
        - ``D=128, BM=128, BN=128, stages=2``: ``192 KiB <= 208 KiB``.
        - ``D=128, BM=128, BN=64, stages=3``: ``144 KiB <= 208 KiB``.
        - ``D=64, BM=128, BN=128, stages=3``: ``144 KiB <= 208 KiB``.

    Returns:
        ``@T.prim_func`` with buffers ``(Q, K, V, O, L)``.
    """
    ts = _dtype_str(dtype)
    accum_dtype = "float32"
    B, H, NQ, NK, D = int(batch), int(num_heads), int(seq_len_q), int(seq_len_k), int(head_dim)
    HK = H if num_kv_heads is None else int(num_kv_heads)
    if H % HK != 0:
        raise ValueError(f"num_kv_heads ({HK}) must divide num_heads ({H}).")
    G = H // HK
    BM, BN = int(block_m), int(block_n)
    THR = int(threads)
    _validate_sm100_tmem_args(
        ts=ts,
        head_dim=D,
        tmem_rows=BM,
        inner_tile=BN,
        threads=THR,
        kernel_name="flash_attn_fwd_sm100_tmem",
    )

    split_d = D == 256
    D0 = 128 if split_d else D
    num_q_blocks = (NQ + BM - 1) // BM
    num_k_blocks = (NK + BN - 1) // BN
    log2e = 1.4426950408889634
    scale_log2e = float(softmax_scale) * log2e
    positive_scale = float(softmax_scale) > 0.0
    causal_offset = NK - NQ
    use_window = window is not None
    window_left = int(window[0]) if use_window else 0
    window_right = int(window[1]) if use_window else 0
    nq_aligned = (NQ % BM) == 0
    nk_aligned = (NK % BN) == 0
    reverse_q = bool(causal and not use_window)
    single_k_tile = num_k_blocks == 1
    share_spv_local = (not split_d) and (BN == D)
    has_any_mask = bool(causal or use_window or (not nk_aligned))
    can_be_empty = bool(use_window or (causal and NK < NQ))
    need_empty_guard = bool(has_any_mask and can_be_empty)
    if single_k_tile:
        pipe_stages = 1
    else:
        if causal or use_window:
            min_active = 2 if (not use_window and NK >= NQ and BM >= 2 * BN and NK >= 2 * BN) else 1
        else:
            min_active = num_k_blocks
        pipe_stages = max(1, min(int(num_stages), min_active + 1, num_k_blocks))

    @T.prim_func
    def flash_attn_fwd_sm100_tmem(
        Q: T.Tensor((B, NQ, H, D), ts),
        K: T.Tensor((B, NK, HK, D), ts),
        V: T.Tensor((B, NK, HK, D), ts),
        O: T.Tensor((B, NQ, H, D), ts),
        L: T.Tensor((B, H, NQ), accum_dtype),
    ):
        # KV-head-outer CTA scheduling keeps all 148 B300 SMs on 1 KV head at a time
        # (33.5 MiB K+V << 128 MiB L2 on Qwen3.5 D=256 G=8; lockstep G-head L2 sharing).
        with T.Kernel(G * num_q_blocks, HK, B, threads=THR) as (gx_raw, kv_head, bz):
            if G == 1:
                bx_raw = gx_raw
                by = kv_head
            else:
                bx_raw = gx_raw // G
                by = kv_head * G + (gx_raw - bx_raw * G)
            if reverse_q:
                bx = num_q_blocks - 1 - bx_raw
            else:
                bx = bx_raw
            q_base = bx * BM

            # 2D SMEM tiles (all >= 16 KiB and 1024B-aligned for TMA + tcgen05)
            if split_d:
                Q0_shared = T.alloc_shared((BM, D0), ts)
                Q1_shared = T.alloc_shared((BM, D0), ts)
                K0_shared = T.alloc_shared((BN, D0), ts)
                K1_shared = T.alloc_shared((BN, D0), ts)
                V0_shared = T.alloc_shared((BN, D0), ts)
                V1_shared = T.alloc_shared((BN, D0), ts)
            else:
                Q_shared = T.alloc_shared((BM, D), ts)
                K_shared = T.alloc_shared((BN, D), ts)
                V_shared = T.alloc_shared((BN, D), ts)
            P_shared = T.alloc_shared((BM, BN), ts)

            # Blackwell 128-row TMEM accumulators (128-col buffers first; <= 384 cols <= 512)
            if split_d:
                PV0_tmem = T.alloc_tmem((BM, D0), accum_dtype)
                PV1_tmem = T.alloc_tmem((BM, D0), accum_dtype)
                S_tmem = T.alloc_tmem((BM, BN), accum_dtype)
                S1_tmem = T.alloc_tmem((BM, BN), accum_dtype)
                mbar_s = T.alloc_barrier(1)
                mbar_s1 = T.alloc_barrier(1)
                mbar_pv0 = T.alloc_barrier(1)
                mbar_pv1 = T.alloc_barrier(1)
            else:
                S_tmem = T.alloc_tmem((BM, BN), accum_dtype)
                PV_tmem = T.alloc_tmem((BM, D), accum_dtype)
                mbar_s = T.alloc_barrier(1)
                mbar_pv = T.alloc_barrier(1)

            # Register fragments: reuse S_local for PV_tmem load when BN == D, or reuse a single
            # PV_local (128, 128) across both D=256 halves (192 fragment regs/thr peak vs 256).
            S_local = T.alloc_fragment((BM, BN), accum_dtype)
            if split_d:
                S1_local = T.alloc_fragment((BM, BN), accum_dtype)
                PV_local = T.alloc_fragment((BM, D0), accum_dtype)
                O0_local = T.alloc_fragment((BM, D0), accum_dtype)
                O1_local = T.alloc_fragment((BM, D0), accum_dtype)
            else:
                if not share_spv_local:
                    PV_local = T.alloc_fragment((BM, D), accum_dtype)
                O_local = T.alloc_fragment((BM, D), accum_dtype)
            m_local = T.alloc_fragment((BM,), accum_dtype)
            row_max = T.alloc_fragment((BM,), accum_dtype)
            if need_empty_guard:
                shift = T.alloc_fragment((BM,), accum_dtype)
            l_local = T.alloc_fragment((BM,), accum_dtype)
            row_sum = T.alloc_fragment((BM,), accum_dtype)
            alpha = T.alloc_fragment((BM,), accum_dtype)

            if split_d:
                T.copy(Q[bz, q_base : q_base + BM, by, 0:D0], Q0_shared)
                T.copy(Q[bz, q_base : q_base + BM, by, D0:D], Q1_shared)
                T.fill(O0_local, 0)
                T.fill(O1_local, 0)
            else:
                T.copy(Q[bz, q_base : q_base + BM, by, :], Q_shared)
                T.fill(O_local, 0)
            T.fill(l_local, 0)
            T.fill(m_local, -T.infinity(accum_dtype))

            if single_k_tile:
                # Straight-line single K-tile path (NK <= BN): no T.Pipelined needed,
                # avoiding single-iteration warp-specialization SSA corner cases.
                if split_d:
                    T.copy(K[bz, 0:BN, kv_head, 0:D0], K0_shared)
                    T.copy(K[bz, 0:BN, kv_head, D0:D], K1_shared)
                    T.copy(V[bz, 0:BN, kv_head, 0:D0], V0_shared)
                    T.copy(V[bz, 0:BN, kv_head, D0:D], V1_shared)
                    T.gemm(
                        Q0_shared,
                        K0_shared,
                        S_tmem,
                        transpose_B=True,
                        clear_accum=True,
                        mbar=mbar_s[0],
                    )
                    T.gemm(
                        Q1_shared,
                        K1_shared,
                        S1_tmem,
                        transpose_B=True,
                        clear_accum=True,
                        mbar=mbar_s1[0],
                    )
                    T.copy(S_tmem, S_local)
                    T.copy(S1_tmem, S1_local)
                    for i, j in T.Parallel(BM, BN):
                        S_local[i, j] = S_local[i, j] + S1_local[i, j]
                else:
                    T.copy(K[bz, 0:BN, kv_head, :], K_shared)
                    T.copy(V[bz, 0:BN, kv_head, :], V_shared)
                    T.gemm(
                        Q_shared,
                        K_shared,
                        S_tmem,
                        transpose_B=True,
                        clear_accum=True,
                        mbar=mbar_s[0],
                    )
                    T.copy(S_tmem, S_local)

                if positive_scale:
                    if causal and use_window:
                        for i, j in T.Parallel(BM, BN):
                            diff = j - (q_base + i)
                            valid = (j <= q_base + causal_offset + i) & (diff >= -window_left) & (diff <= window_right)
                            if not nk_aligned:
                                valid = valid & (j < NK)
                            S_local[i, j] = T.if_then_else(valid, S_local[i, j], -T.infinity(accum_dtype))
                    elif causal:
                        if nk_aligned:
                            for i, j in T.Parallel(BM, BN):
                                S_local[i, j] = T.if_then_else(
                                    j <= q_base + causal_offset + i,
                                    S_local[i, j],
                                    -T.infinity(accum_dtype),
                                )
                        else:
                            for i, j in T.Parallel(BM, BN):
                                S_local[i, j] = T.if_then_else(
                                    (j <= q_base + causal_offset + i) & (j < NK),
                                    S_local[i, j],
                                    -T.infinity(accum_dtype),
                                )
                    elif use_window:
                        for i, j in T.Parallel(BM, BN):
                            diff = j - (q_base + i)
                            valid = (diff >= -window_left) & (diff <= window_right)
                            if not nk_aligned:
                                valid = valid & (j < NK)
                            S_local[i, j] = T.if_then_else(valid, S_local[i, j], -T.infinity(accum_dtype))
                    elif not nk_aligned:
                        for i, j in T.Parallel(BM, BN):
                            S_local[i, j] = T.if_then_else(j < NK, S_local[i, j], -T.infinity(accum_dtype))

                    T.reduce_max(S_local, row_max, dim=1, clear=True)
                    if need_empty_guard:
                        for i in T.Parallel(BM):
                            m_old = m_local[i]
                            rm_scaled = T.if_then_else(
                                row_max[i] <= -1.0e30,
                                -T.infinity(accum_dtype),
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
                    if causal and use_window:
                        for i, j in T.Parallel(BM, BN):
                            diff = j - (q_base + i)
                            valid = (j <= q_base + causal_offset + i) & (diff >= -window_left) & (diff <= window_right)
                            if not nk_aligned:
                                valid = valid & (j < NK)
                            S_local[i, j] = T.if_then_else(valid, S_local[i, j] * scale_log2e, -T.infinity(accum_dtype))
                    elif causal:
                        if nk_aligned:
                            for i, j in T.Parallel(BM, BN):
                                S_local[i, j] = T.if_then_else(
                                    j <= q_base + causal_offset + i,
                                    S_local[i, j] * scale_log2e,
                                    -T.infinity(accum_dtype),
                                )
                        else:
                            for i, j in T.Parallel(BM, BN):
                                S_local[i, j] = T.if_then_else(
                                    (j <= q_base + causal_offset + i) & (j < NK),
                                    S_local[i, j] * scale_log2e,
                                    -T.infinity(accum_dtype),
                                )
                    elif use_window:
                        for i, j in T.Parallel(BM, BN):
                            diff = j - (q_base + i)
                            valid = (diff >= -window_left) & (diff <= window_right)
                            if not nk_aligned:
                                valid = valid & (j < NK)
                            S_local[i, j] = T.if_then_else(valid, S_local[i, j] * scale_log2e, -T.infinity(accum_dtype))
                    elif nk_aligned:
                        for i, j in T.Parallel(BM, BN):
                            S_local[i, j] = S_local[i, j] * scale_log2e
                    else:
                        for i, j in T.Parallel(BM, BN):
                            S_local[i, j] = T.if_then_else(j < NK, S_local[i, j] * scale_log2e, -T.infinity(accum_dtype))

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

                # Launch PV = P @ V on Blackwell tcgen05.mma before row-sum reduction
                # and O_local rescaling so tensor-core execution overlaps with CUDA-core work
                # and S_local is dead before PV_local allocation (zero register spilling).
                if split_d:
                    T.gemm(P_shared, V0_shared, PV0_tmem, clear_accum=True, mbar=mbar_pv0[0])
                    T.gemm(P_shared, V1_shared, PV1_tmem, clear_accum=True, mbar=mbar_pv1[0])
                    T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                    for i in T.Parallel(BM):
                        l_local[i] = l_local[i] * alpha[i] + row_sum[i]
                    T.copy(PV0_tmem, PV_local)
                    for i, d in T.Parallel(BM, D0):
                        O0_local[i, d] = O0_local[i, d] * alpha[i] + PV_local[i, d]
                    T.copy(PV1_tmem, PV_local)
                    for i, d in T.Parallel(BM, D0):
                        O1_local[i, d] = O1_local[i, d] * alpha[i] + PV_local[i, d]
                else:
                    T.gemm(
                        P_shared,
                        V_shared,
                        PV_tmem,
                        clear_accum=True,
                        mbar=mbar_pv[0],
                    )
                    T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                    for i in T.Parallel(BM):
                        l_local[i] = l_local[i] * alpha[i] + row_sum[i]

                    if share_spv_local:
                        T.copy(PV_tmem, S_local)
                        for i, d in T.Parallel(BM, D):
                            O_local[i, d] = O_local[i, d] * alpha[i] + S_local[i, d]
                    else:
                        T.copy(PV_tmem, PV_local)
                        for i, d in T.Parallel(BM, D):
                            O_local[i, d] = O_local[i, d] * alpha[i] + PV_local[i, d]
            else:
                if use_window:
                    k_lo = T.max(0, q_base - window_left)
                    k_hi_w = T.min(NK, q_base + BM + window_right)
                else:
                    k_lo = 0
                    k_hi_w = NK
                if causal:
                    k_hi = T.min(k_hi_w, q_base + BM + causal_offset)
                else:
                    k_hi = k_hi_w

                if can_be_empty:
                    has_k_range = k_hi > k_lo
                    k_tile_start = T.if_then_else(has_k_range, k_lo // BN, 0)
                    k_tile_end = T.if_then_else(has_k_range, T.ceildiv(T.max(1, k_hi), BN), 1)
                    loop_count = T.max(1, k_tile_end - k_tile_start)
                else:
                    k_tile_start = 0
                    loop_count = T.max(1, T.ceildiv(k_hi, BN))

                # Top-level T.Pipelined (loop_count >= 1 guaranteed): unlocks Blackwell
                # ProducerConsumerWarpSpecialized + hardware TMA (CUtensorMap / tl::tma_load).
                for k_step in T.Pipelined(loop_count, num_stages=pipe_stages):
                    if use_window:
                        k_base = (k_tile_start + k_step) * BN
                        if split_d:
                            T.copy(K[bz, k_base : k_base + BN, kv_head, 0:D0], K0_shared)
                            T.copy(K[bz, k_base : k_base + BN, kv_head, D0:D], K1_shared)
                            T.copy(V[bz, k_base : k_base + BN, kv_head, 0:D0], V0_shared)
                            T.copy(V[bz, k_base : k_base + BN, kv_head, D0:D], V1_shared)
                        else:
                            T.copy(K[bz, k_base : k_base + BN, kv_head, :], K_shared)
                            T.copy(V[bz, k_base : k_base + BN, kv_head, :], V_shared)
                    else:
                        k_base = k_step * BN
                        if split_d:
                            T.copy(K[bz, k_step * BN : (k_step + 1) * BN, kv_head, 0:D0], K0_shared)
                            T.copy(K[bz, k_step * BN : (k_step + 1) * BN, kv_head, D0:D], K1_shared)
                            T.copy(V[bz, k_step * BN : (k_step + 1) * BN, kv_head, 0:D0], V0_shared)
                            T.copy(V[bz, k_step * BN : (k_step + 1) * BN, kv_head, D0:D], V1_shared)
                        else:
                            T.copy(K[bz, k_step * BN : (k_step + 1) * BN, kv_head, :], K_shared)
                            T.copy(V[bz, k_step * BN : (k_step + 1) * BN, kv_head, :], V_shared)

                    # GEMM 1: S = Q @ K^T on Blackwell tcgen05.mma -> S_tmem
                    if split_d:
                        T.gemm(
                            Q0_shared,
                            K0_shared,
                            S_tmem,
                            transpose_B=True,
                            clear_accum=True,
                            mbar=mbar_s[0],
                        )
                        T.gemm(
                            Q1_shared,
                            K1_shared,
                            S1_tmem,
                            transpose_B=True,
                            clear_accum=True,
                            mbar=mbar_s1[0],
                        )
                        T.copy(S_tmem, S_local)
                        T.copy(S1_tmem, S1_local)
                        for i, j in T.Parallel(BM, BN):
                            S_local[i, j] = S_local[i, j] + S1_local[i, j]
                    else:
                        T.gemm(
                            Q_shared,
                            K_shared,
                            S_tmem,
                            transpose_B=True,
                            clear_accum=True,
                            mbar=mbar_s[0],
                        )
                        T.copy(S_tmem, S_local)

                    if causal:
                        diag_thresh = q_base + causal_offset - k_base

                    if has_any_mask:
                        if causal and use_window:
                            if nk_aligned:
                                needs_mask = (
                                    (k_base + BN > q_base + causal_offset + 1)
                                    | (k_base < q_base + BM - 1 - window_left)
                                    | (k_base + BN > q_base + window_right + 1)
                                )
                            else:
                                needs_mask = (
                                    (k_base + BN > q_base + causal_offset + 1)
                                    | (k_base < q_base + BM - 1 - window_left)
                                    | (k_base + BN > q_base + window_right + 1)
                                    | (k_base + BN > NK)
                                )
                        elif causal:
                            if nk_aligned:
                                needs_mask = k_base + BN > q_base + causal_offset + 1
                            else:
                                needs_mask = (k_base + BN > q_base + causal_offset + 1) | (k_base + BN > NK)
                        elif use_window:
                            if nk_aligned:
                                needs_mask = (k_base < q_base + BM - 1 - window_left) | (
                                    k_base + BN > q_base + window_right + 1
                                )
                            else:
                                needs_mask = (
                                    (k_base < q_base + BM - 1 - window_left)
                                    | (k_base + BN > q_base + window_right + 1)
                                    | (k_base + BN > NK)
                                )
                        else:
                            needs_mask = k_base + BN > NK

                    if positive_scale:
                        if has_any_mask:
                            # CTA-uniform branch: skips 100% of mask math on interior tiles (~99.8% at 131K)
                            if needs_mask:
                                if causal and use_window:
                                    for i, j in T.Parallel(BM, BN):
                                        diff = (k_base + j) - (q_base + i)
                                        valid = (j <= diag_thresh + i) & (diff >= -window_left) & (diff <= window_right)
                                        if not nk_aligned:
                                            valid = valid & (k_base + j < NK)
                                        S_local[i, j] = T.if_then_else(valid, S_local[i, j], -T.infinity(accum_dtype))
                                elif causal:
                                    if nk_aligned:
                                        for i, j in T.Parallel(BM, BN):
                                            S_local[i, j] = T.if_then_else(
                                                j <= diag_thresh + i,
                                                S_local[i, j],
                                                -T.infinity(accum_dtype),
                                            )
                                    else:
                                        for i, j in T.Parallel(BM, BN):
                                            S_local[i, j] = T.if_then_else(
                                                (j <= diag_thresh + i) & (k_base + j < NK),
                                                S_local[i, j],
                                                -T.infinity(accum_dtype),
                                            )
                                elif use_window:
                                    for i, j in T.Parallel(BM, BN):
                                        diff = (k_base + j) - (q_base + i)
                                        valid = (diff >= -window_left) & (diff <= window_right)
                                        if not nk_aligned:
                                            valid = valid & (k_base + j < NK)
                                        S_local[i, j] = T.if_then_else(valid, S_local[i, j], -T.infinity(accum_dtype))
                                else:
                                    for i, j in T.Parallel(BM, BN):
                                        S_local[i, j] = T.if_then_else(
                                            k_base + j < NK,
                                            S_local[i, j],
                                            -T.infinity(accum_dtype),
                                        )

                            T.reduce_max(S_local, row_max, dim=1, clear=True)
                            if need_empty_guard:
                                for i in T.Parallel(BM):
                                    m_old = m_local[i]
                                    rm_scaled = T.if_then_else(
                                        row_max[i] <= -1.0e30,
                                        -T.infinity(accum_dtype),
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
                            T.reduce_max(S_local, row_max, dim=1, clear=True)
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
                                if causal and use_window:
                                    for i, j in T.Parallel(BM, BN):
                                        diff = (k_base + j) - (q_base + i)
                                        valid = (j <= diag_thresh + i) & (diff >= -window_left) & (diff <= window_right)
                                        if not nk_aligned:
                                            valid = valid & (k_base + j < NK)
                                        S_local[i, j] = T.if_then_else(
                                            valid,
                                            S_local[i, j] * scale_log2e,
                                            -T.infinity(accum_dtype),
                                        )
                                elif causal:
                                    if nk_aligned:
                                        for i, j in T.Parallel(BM, BN):
                                            S_local[i, j] = T.if_then_else(
                                                j <= diag_thresh + i,
                                                S_local[i, j] * scale_log2e,
                                                -T.infinity(accum_dtype),
                                            )
                                    else:
                                        for i, j in T.Parallel(BM, BN):
                                            S_local[i, j] = T.if_then_else(
                                                (j <= diag_thresh + i) & (k_base + j < NK),
                                                S_local[i, j] * scale_log2e,
                                                -T.infinity(accum_dtype),
                                            )
                                elif use_window:
                                    for i, j in T.Parallel(BM, BN):
                                        diff = (k_base + j) - (q_base + i)
                                        valid = (diff >= -window_left) & (diff <= window_right)
                                        if not nk_aligned:
                                            valid = valid & (k_base + j < NK)
                                        S_local[i, j] = T.if_then_else(
                                            valid,
                                            S_local[i, j] * scale_log2e,
                                            -T.infinity(accum_dtype),
                                        )
                                else:
                                    for i, j in T.Parallel(BM, BN):
                                        S_local[i, j] = T.if_then_else(
                                            k_base + j < NK,
                                            S_local[i, j] * scale_log2e,
                                            -T.infinity(accum_dtype),
                                        )
                            else:
                                for i, j in T.Parallel(BM, BN):
                                    S_local[i, j] = S_local[i, j] * scale_log2e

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
                        else:
                            for i, j in T.Parallel(BM, BN):
                                S_local[i, j] = S_local[i, j] * scale_log2e

                            T.reduce_max(S_local, row_max, dim=1, clear=True)
                            for i in T.Parallel(BM):
                                m_old = m_local[i]
                                m_new = T.max(m_old, row_max[i])
                                m_local[i] = m_new
                                alpha[i] = T.exp2(m_old - m_new)

                            for i, j in T.Parallel(BM, BN):
                                p_val = T.exp2(S_local[i, j] - m_local[i])
                                S_local[i, j] = p_val
                                P_shared[i, j] = T.Cast(ts, p_val)

                    # GEMM 2: launch PV = P @ V on Blackwell tcgen05.mma -> PV_tmem before
                    # row-sum reduction and O_local rescaling so tensor-core MMA overlaps
                    # with CUDA-core work and S_local is dead before PV_local allocation.
                    if split_d:
                        T.gemm(P_shared, V0_shared, PV0_tmem, clear_accum=True, mbar=mbar_pv0[0])
                        T.gemm(P_shared, V1_shared, PV1_tmem, clear_accum=True, mbar=mbar_pv1[0])
                        T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                        for i in T.Parallel(BM):
                            l_local[i] = l_local[i] * alpha[i] + row_sum[i]
                        T.copy(PV0_tmem, PV_local)
                        for i, d in T.Parallel(BM, D0):
                            O0_local[i, d] = O0_local[i, d] * alpha[i] + PV_local[i, d]
                        T.copy(PV1_tmem, PV_local)
                        for i, d in T.Parallel(BM, D0):
                            O1_local[i, d] = O1_local[i, d] * alpha[i] + PV_local[i, d]
                    else:
                        T.gemm(
                            P_shared,
                            V_shared,
                            PV_tmem,
                            clear_accum=True,
                            mbar=mbar_pv[0],
                        )
                        T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                        for i in T.Parallel(BM):
                            l_local[i] = l_local[i] * alpha[i] + row_sum[i]

                        if share_spv_local:
                            T.copy(PV_tmem, S_local)
                            for i, d in T.Parallel(BM, D):
                                O_local[i, d] = O_local[i, d] * alpha[i] + S_local[i, d]
                        else:
                            T.copy(PV_tmem, PV_local)
                            for i, d in T.Parallel(BM, D):
                                O_local[i, d] = O_local[i, d] * alpha[i] + PV_local[i, d]

            for i in T.Parallel(BM):
                inv_val = 1.0 / T.max(l_local[i], 1e-30)
                alpha[i] = inv_val
                q_idx = q_base + i
                if nq_aligned:
                    if need_empty_guard:
                        L[bz, by, q_idx] = T.if_then_else(
                            m_local[i] <= -1.0e30,
                            -T.infinity(accum_dtype),
                            m_local[i] + T.log2(T.max(l_local[i], 1e-30)),
                        )
                    else:
                        L[bz, by, q_idx] = m_local[i] + T.log2(T.max(l_local[i], 1e-30))
                else:
                    if q_idx < NQ:
                        if need_empty_guard:
                            L[bz, by, q_idx] = T.if_then_else(
                                m_local[i] <= -1.0e30,
                                -T.infinity(accum_dtype),
                                m_local[i] + T.log2(T.max(l_local[i], 1e-30)),
                            )
                        else:
                            L[bz, by, q_idx] = m_local[i] + T.log2(T.max(l_local[i], 1e-30))

            if split_d:
                if nq_aligned:
                    for i, d in T.Parallel(BM, D0):
                        O[bz, q_base + i, by, d] = T.Cast(ts, O0_local[i, d] * alpha[i])
                        O[bz, q_base + i, by, D0 + d] = T.Cast(ts, O1_local[i, d] * alpha[i])
                else:
                    for i, d in T.Parallel(BM, D0):
                        q_idx = q_base + i
                        if q_idx < NQ:
                            O[bz, q_idx, by, d] = T.Cast(ts, O0_local[i, d] * alpha[i])
                            O[bz, q_idx, by, D0 + d] = T.Cast(ts, O1_local[i, d] * alpha[i])
            elif nq_aligned:
                for i, d in T.Parallel(BM, D):
                    O[bz, q_base + i, by, d] = T.Cast(ts, O_local[i, d] * alpha[i])
            else:
                for i, d in T.Parallel(BM, D):
                    q_idx = q_base + i
                    if q_idx < NQ:
                        O[bz, q_idx, by, d] = T.Cast(ts, O_local[i, d] * alpha[i])

    return flash_attn_fwd_sm100_tmem


def make_bwd_dq_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int | None = None,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    block_m: int = 128,
    block_n: int = 64,
    softmax_scale: float,
    causal: bool,
    window: tuple[int, int] | None = None,
    dtype,
    num_stages: int = 3,
    threads: int = 256,
):
    """Build Blackwell SM100 TMEM + ``tcgen05`` BSHD ``dQ`` backward ``@T.prim_func``.

    Accumulates ``dQ_tmem (128, D)`` directly in Tensor Memory across the entire
    K-loop (copied to registers ONCE in the epilogue) with dedicated ``S_tmem
    (128, BN)`` and ``dP_tmem (128, BN)`` TMEM buffers (total <= 320 TMEM cols
    <= 512, all 128 rows) to avoid ``tcgen05.wait::ld`` anti-dependency stalls
    between ``Q @ K^T`` and ``dO @ V^T``. Uses ``T.use_swizzle(panel_size=16)``
    to co-schedule all 16 GQA query heads per KV head in L2, holds ``L_tile``
    and ``D_tile`` in per-row registers (zero SMEM reads in the inner loop),
    exposes the 3-stage ``T.Pipelined`` loop at top level for automatic
    ``ProducerConsumerWarpSpecialized`` + hardware TMA (``tl::tma_load``),
    fuses ``exp2`` + ``dS`` into a single ``T.Parallel`` pass with a
    block-uniform unmasked fast path, and defaults to 256 consumer threads
    (``__launch_bounds__(384, 1)``, 2 consumer warps per SM sub-partition, 64
    regs/thr, zero spilling).

    SMEM budget (bf16/fp16):
        - ``D=256, BM=128, BN=64, stages=1``: ``208 KiB <= 208 KiB``
          (split ``128+128``, 384 TMEM cols, ``T.tcgen05_gemm``).
        - ``D=128, BM=128, BN=64, stages=3``: ``176 KiB <= 208 KiB`` (``stages=2``: ``144 KiB``).
        - ``D=64, BM=128, BN=128, stages=2``: ``128 KiB <= 208 KiB``.

    Returns:
        ``@T.prim_func`` with buffers ``(Q, K, V, dO, L, Delta, dQ)``.
    """
    ts = _dtype_str(dtype)
    accum_dtype = "float32"
    B, H, NQ, NK, D = int(batch), int(num_heads), int(seq_len_q), int(seq_len_k), int(head_dim)
    HK = H if num_kv_heads is None else int(num_kv_heads)
    if H % HK != 0:
        raise ValueError(f"num_kv_heads ({HK}) must divide num_heads ({H}).")
    G = H // HK
    BM, BN = int(block_m), int(block_n)
    THR = int(threads)
    _validate_sm100_tmem_args(
        ts=ts,
        head_dim=D,
        tmem_rows=BM,
        inner_tile=BN,
        threads=THR,
        kernel_name="flash_attn_bwd_dq_sm100_tmem",
    )

    num_q_blocks = (NQ + BM - 1) // BM
    num_k_blocks = (NK + BN - 1) // BN
    log2e = 1.4426950408889634
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * log2e
    causal_offset = NK - NQ
    use_window = window is not None
    window_left = int(window[0]) if use_window else 0
    window_right = int(window[1]) if use_window else 0
    nq_aligned = (NQ % BM) == 0
    nk_aligned = (NK % BN) == 0
    reverse_q = bool(causal and not use_window)
    single_k_tile = num_k_blocks == 1
    has_any_mask = bool(causal or use_window or (not nq_aligned) or (not nk_aligned))
    can_be_empty = bool(use_window or (causal and NK < NQ))

    if D == 256:
        D0 = 128

        @T.prim_func
        def flash_attn_bwd_dq_d256_sm100_tmem(
            Q: T.Tensor((B, NQ, H, D), ts),
            K: T.Tensor((B, NK, HK, D), ts),
            V: T.Tensor((B, NK, HK, D), ts),
            dO: T.Tensor((B, NQ, H, D), ts),
            L: T.Tensor((B, H, NQ), accum_dtype),
            Delta: T.Tensor((B, H, NQ), accum_dtype),
            dQ: T.Tensor((B, NQ, H, D), ts),
        ):
            with T.Kernel(H, num_q_blocks, B, threads=THR) as (by, mx_raw, bz):
                T.use_swizzle(panel_size=16)
                kv_head = by // G
                if reverse_q:
                    mx = num_q_blocks - 1 - mx_raw
                else:
                    mx = mx_raw
                q_base = mx * BM

                # 2D SMEM tiles only (all >= 16 KiB, strict 1024B multiples; total 208 KiB <= 208 KiB)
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
                dQ0_tmem = T.alloc_tmem((BM, D0), accum_dtype)
                dQ1_tmem = T.alloc_tmem((BM, D0), accum_dtype)
                S_tmem = T.alloc_tmem((BM, BN), accum_dtype)
                dP_tmem = T.alloc_tmem((BM, BN), accum_dtype)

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

                L_tile = T.alloc_fragment((BM,), accum_dtype)
                D_tile = T.alloc_fragment((BM,), accum_dtype)
                S_local = T.alloc_fragment((BM, BN), accum_dtype)
                dP_local = T.alloc_fragment((BM, BN), accum_dtype)
                dQ_local = T.alloc_fragment((BM, D0), accum_dtype)

                if nq_aligned:
                    T.copy(Q[bz, q_base : q_base + BM, by, 0:D0], Q0_shared)
                    T.copy(Q[bz, q_base : q_base + BM, by, D0:D], Q1_shared)
                    T.copy(dO[bz, q_base : q_base + BM, by, 0:D0], dO0_shared)
                    T.copy(dO[bz, q_base : q_base + BM, by, D0:D], dO1_shared)
                else:
                    for i, d in T.Parallel(BM, D0):
                        qi = q_base + i
                        if qi < NQ:
                            Q0_shared[i, d] = Q[bz, qi, by, d]
                            Q1_shared[i, d] = Q[bz, qi, by, D0 + d]
                            dO0_shared[i, d] = dO[bz, qi, by, d]
                            dO1_shared[i, d] = dO[bz, qi, by, D0 + d]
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

                if use_window:
                    k_lo = T.max(0, q_base - window_left)
                    k_hi_w = T.min(NK, q_base + BM + window_right)
                else:
                    k_lo = 0
                    k_hi_w = NK
                if causal:
                    k_hi = T.min(k_hi_w, q_base + BM + causal_offset)
                else:
                    k_hi = k_hi_w

                if can_be_empty:
                    has_k_range = k_hi > k_lo
                    k_tile_start = T.if_then_else(has_k_range, k_lo // BN, 0)
                    k_tile_end = T.if_then_else(has_k_range, T.ceildiv(T.max(1, k_hi), BN), 1)
                    loop_count = T.max(1, k_tile_end - k_tile_start)
                else:
                    k_tile_start = 0
                    loop_count = T.max(1, T.ceildiv(k_hi, BN))

                for k_step in T.serial(loop_count):
                    if use_window:
                        k_base = (k_tile_start + k_step) * BN
                    else:
                        k_base = k_step * BN

                    if nk_aligned:
                        T.copy(K[bz, k_base : k_base + BN, kv_head, 0:D0], K0_shared)
                        T.copy(K[bz, k_base : k_base + BN, kv_head, D0:D], K1_shared)
                        T.copy(V[bz, k_base : k_base + BN, kv_head, 0:D0], V0_shared)
                        T.copy(V[bz, k_base : k_base + BN, kv_head, D0:D], V1_shared)
                    else:
                        for j, d in T.Parallel(BN, D0):
                            kj = k_base + j
                            if kj < NK:
                                K0_shared[j, d] = K[bz, kj, kv_head, d]
                                K1_shared[j, d] = K[bz, kj, kv_head, D0 + d]
                                V0_shared[j, d] = V[bz, kj, kv_head, d]
                                V1_shared[j, d] = V[bz, kj, kv_head, D0 + d]
                            else:
                                K0_shared[j, d] = T.Cast(ts, 0.0)
                                K1_shared[j, d] = T.Cast(ts, 0.0)
                                V0_shared[j, d] = T.Cast(ts, 0.0)
                                V1_shared[j, d] = T.Cast(ts, 0.0)
                    T.sync_threads()

                    # Back-to-back 4-GEMM issue: S = Q0@K0^T + Q1@K1^T, dP = dO0@V0^T + dO1@V1^T
                    # (no mid-K wait/sync bubble; S_tmem drain overlaps with dP completion)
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

                    if causal:
                        diag_thresh = q_base + causal_offset - k_base

                    if has_any_mask:
                        if causal and use_window:
                            needs_mask = (
                                (k_hi <= k_lo)
                                | (k_base + BN > q_base + causal_offset + 1)
                                | (k_base < q_base + BM - 1 - window_left)
                                | (k_base + BN > q_base + window_right + 1)
                            )
                            if not nq_aligned:
                                needs_mask = needs_mask | (q_base + BM > NQ)
                            if not nk_aligned:
                                needs_mask = needs_mask | (k_base + BN > NK)
                        elif causal:
                            needs_mask = k_base + BN > q_base + causal_offset + 1
                            if can_be_empty:
                                needs_mask = needs_mask | (k_hi <= k_lo)
                            if not nq_aligned:
                                needs_mask = needs_mask | (q_base + BM > NQ)
                            if not nk_aligned:
                                needs_mask = needs_mask | (k_base + BN > NK)
                        elif use_window:
                            needs_mask = (
                                (k_hi <= k_lo)
                                | (k_base < q_base + BM - 1 - window_left)
                                | (k_base + BN > q_base + window_right + 1)
                            )
                            if not nq_aligned:
                                needs_mask = needs_mask | (q_base + BM > NQ)
                            if not nk_aligned:
                                needs_mask = needs_mask | (k_base + BN > NK)
                        elif not nq_aligned and not nk_aligned:
                            needs_mask = (q_base + BM > NQ) | (k_base + BN > NK)
                        elif not nq_aligned:
                            needs_mask = q_base + BM > NQ
                        else:
                            needs_mask = k_base + BN > NK

                        if needs_mask:
                            if causal and use_window:
                                for i, j in T.Parallel(BM, BN):
                                    diff = (k_base + j) - (q_base + i)
                                    valid = (
                                        has_k_range
                                        & (j <= diag_thresh + i)
                                        & (diff >= -window_left)
                                        & (diff <= window_right)
                                    )
                                    if not nq_aligned:
                                        valid = valid & (q_base + i < NQ)
                                    if not nk_aligned:
                                        valid = valid & (k_base + j < NK)
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            valid,
                                            S_local[i, j] * scale_log2e - L_tile[i],
                                            -T.infinity(accum_dtype),
                                        )
                                    )
                                    S_local[i, j] = p_val * (dP_local[i, j] - D_tile[i])
                            elif causal:
                                for i, j in T.Parallel(BM, BN):
                                    valid = j <= diag_thresh + i
                                    if can_be_empty:
                                        valid = valid & has_k_range
                                    if not nq_aligned:
                                        valid = valid & (q_base + i < NQ)
                                    if not nk_aligned:
                                        valid = valid & (k_base + j < NK)
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            valid,
                                            S_local[i, j] * scale_log2e - L_tile[i],
                                            -T.infinity(accum_dtype),
                                        )
                                    )
                                    S_local[i, j] = p_val * (dP_local[i, j] - D_tile[i])
                            elif use_window:
                                for i, j in T.Parallel(BM, BN):
                                    diff = (k_base + j) - (q_base + i)
                                    valid = has_k_range & (diff >= -window_left) & (diff <= window_right)
                                    if not nq_aligned:
                                        valid = valid & (q_base + i < NQ)
                                    if not nk_aligned:
                                        valid = valid & (k_base + j < NK)
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            valid,
                                            S_local[i, j] * scale_log2e - L_tile[i],
                                            -T.infinity(accum_dtype),
                                        )
                                    )
                                    S_local[i, j] = p_val * (dP_local[i, j] - D_tile[i])
                            else:
                                for i, j in T.Parallel(BM, BN):
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            (q_base + i < NQ) & (k_base + j < NK),
                                            S_local[i, j] * scale_log2e - L_tile[i],
                                            -T.infinity(accum_dtype),
                                        )
                                    )
                                    S_local[i, j] = p_val * (dP_local[i, j] - D_tile[i])
                        else:
                            for i, j in T.Parallel(BM, BN):
                                S_local[i, j] = T.exp2(S_local[i, j] * scale_log2e - L_tile[i]) * (
                                    dP_local[i, j] - D_tile[i]
                                )
                        for i, j in T.Parallel(BM, BN):
                            dS_shared[i, j] = T.Cast(ts, S_local[i, j])
                    else:
                        for i, j in T.Parallel(BM, BN):
                            dS_shared[i, j] = T.Cast(
                                ts,
                                T.exp2(S_local[i, j] * scale_log2e - L_tile[i]) * (dP_local[i, j] - D_tile[i]),
                            )
                    T.sync_threads()

                    # GEMM 3a & 3b: dQ0 += dS @ K0, dQ1 += dS @ K1 persistent in TMEM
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
                        dQ[bz, q_base + i, by, d] = T.Cast(ts, dQ_local[i, d] * scale_f)
                else:
                    for i, d in T.Parallel(BM, D0):
                        q_idx = q_base + i
                        if q_idx < NQ:
                            dQ[bz, q_idx, by, d] = T.Cast(ts, dQ_local[i, d] * scale_f)

                T.copy(dQ1_tmem, dQ_local)
                if nq_aligned:
                    for i, d in T.Parallel(BM, D0):
                        dQ[bz, q_base + i, by, D0 + d] = T.Cast(ts, dQ_local[i, d] * scale_f)
                else:
                    for i, d in T.Parallel(BM, D0):
                        q_idx = q_base + i
                        if q_idx < NQ:
                            dQ[bz, q_idx, by, D0 + d] = T.Cast(ts, dQ_local[i, d] * scale_f)

        return flash_attn_bwd_dq_d256_sm100_tmem

    if single_k_tile:
        pipe_stages = 1
    else:
        if causal or use_window:
            min_active = 2 if (not use_window and NK >= NQ and BM >= 2 * BN and NK >= 2 * BN) else 1
        else:
            min_active = num_k_blocks
        pipe_stages = max(1, min(int(num_stages), min_active + 1, num_k_blocks))

    @T.prim_func
    def flash_attn_bwd_dq_sm100_tmem(
        Q: T.Tensor((B, NQ, H, D), ts),
        K: T.Tensor((B, NK, HK, D), ts),
        V: T.Tensor((B, NK, HK, D), ts),
        dO: T.Tensor((B, NQ, H, D), ts),
        L: T.Tensor((B, H, NQ), accum_dtype),
        Delta: T.Tensor((B, H, NQ), accum_dtype),
        dQ: T.Tensor((B, NQ, H, D), ts),
    ):
        with T.Kernel(H, num_q_blocks, B, threads=THR) as (by, mx_raw, bz):
            T.use_swizzle(panel_size=16)
            kv_head = by // G
            if reverse_q:
                mx = num_q_blocks - 1 - mx_raw
            else:
                mx = mx_raw
            q_base = mx * BM

            # 2D SMEM tiles only (all >= 16 KiB, strict 1024B multiples for SM100 128B swizzle)
            Q_shared = T.alloc_shared((BM, D), ts)
            dO_shared = T.alloc_shared((BM, D), ts)
            K_shared = T.alloc_shared((BN, D), ts)
            V_shared = T.alloc_shared((BN, D), ts)
            dS_shared = T.alloc_shared((BM, BN), ts)

            # Blackwell 128-row TMEM accumulators (<= 320 cols <= 512; separate S and dP
            # avoids tcgen05.wait::ld anti-dependency hazards between GEMM 1 and GEMM 2).
            dQ_tmem = T.alloc_tmem((BM, D), accum_dtype)
            S_tmem = T.alloc_tmem((BM, BN), accum_dtype)
            dP_tmem = T.alloc_tmem((BM, BN), accum_dtype)
            mbar_s = T.alloc_barrier(1)
            mbar_dp = T.alloc_barrier(1)
            mbar_dq = T.alloc_barrier(1)

            # Register fragments (32+32=64 regs/thr in loop at threads=256, BN=64; 64 regs/thr epilogue)
            L_tile = T.alloc_fragment((BM,), accum_dtype)
            D_tile = T.alloc_fragment((BM,), accum_dtype)
            S_local = T.alloc_fragment((BM, BN), accum_dtype)
            dP_local = T.alloc_fragment((BM, BN), accum_dtype)
            dQ_local = T.alloc_fragment((BM, D), accum_dtype)

            T.copy(Q[bz, q_base : q_base + BM, by, :], Q_shared)
            T.copy(dO[bz, q_base : q_base + BM, by, :], dO_shared)
            # Keep loop-invariant L and Delta in per-row registers (2 regs/thr, zero SMEM reads in K-loop)
            for i in T.Parallel(BM):
                qi = q_base + i
                qi_c = T.min(qi, NQ - 1)
                L_tile[i] = T.if_then_else(qi < NQ, L[bz, by, qi_c], 0.0)
                D_tile[i] = T.if_then_else(qi < NQ, Delta[bz, by, qi_c], 0.0)

            if single_k_tile:
                T.copy(K[bz, 0:BN, kv_head, :], K_shared)
                T.copy(V[bz, 0:BN, kv_head, :], V_shared)

                T.gemm(
                    Q_shared,
                    K_shared,
                    S_tmem,
                    transpose_B=True,
                    clear_accum=True,
                    mbar=mbar_s[0],
                )
                T.gemm(
                    dO_shared,
                    V_shared,
                    dP_tmem,
                    transpose_B=True,
                    clear_accum=True,
                    mbar=mbar_dp[0],
                )
                T.copy(S_tmem, S_local)
                T.copy(dP_tmem, dP_local)

                if causal and use_window:
                    for i, j in T.Parallel(BM, BN):
                        diff = j - (q_base + i)
                        valid = (j <= q_base + causal_offset + i) & (diff >= -window_left) & (diff <= window_right)
                        if not nq_aligned:
                            valid = valid & (q_base + i < NQ)
                        if not nk_aligned:
                            valid = valid & (j < NK)
                        p_val = T.exp2(
                            T.if_then_else(valid, S_local[i, j] * scale_log2e - L_tile[i], -T.infinity(accum_dtype))
                        )
                        dS_shared[i, j] = T.Cast(ts, p_val * (dP_local[i, j] - D_tile[i]))
                elif causal:
                    if nq_aligned and nk_aligned:
                        for i, j in T.Parallel(BM, BN):
                            p_val = T.exp2(
                                T.if_then_else(
                                    j <= q_base + causal_offset + i,
                                    S_local[i, j] * scale_log2e - L_tile[i],
                                    -T.infinity(accum_dtype),
                                )
                            )
                            dS_shared[i, j] = T.Cast(ts, p_val * (dP_local[i, j] - D_tile[i]))
                    else:
                        for i, j in T.Parallel(BM, BN):
                            p_val = T.exp2(
                                T.if_then_else(
                                    (q_base + i < NQ) & (j < NK) & (j <= q_base + causal_offset + i),
                                    S_local[i, j] * scale_log2e - L_tile[i],
                                    -T.infinity(accum_dtype),
                                )
                            )
                            dS_shared[i, j] = T.Cast(ts, p_val * (dP_local[i, j] - D_tile[i]))
                elif use_window:
                    for i, j in T.Parallel(BM, BN):
                        diff = j - (q_base + i)
                        valid = (diff >= -window_left) & (diff <= window_right)
                        if not nq_aligned:
                            valid = valid & (q_base + i < NQ)
                        if not nk_aligned:
                            valid = valid & (j < NK)
                        p_val = T.exp2(
                            T.if_then_else(valid, S_local[i, j] * scale_log2e - L_tile[i], -T.infinity(accum_dtype))
                        )
                        dS_shared[i, j] = T.Cast(ts, p_val * (dP_local[i, j] - D_tile[i]))
                elif nq_aligned and nk_aligned:
                    for i, j in T.Parallel(BM, BN):
                        dS_shared[i, j] = T.Cast(
                            ts,
                            T.exp2(S_local[i, j] * scale_log2e - L_tile[i]) * (dP_local[i, j] - D_tile[i]),
                        )
                else:
                    for i, j in T.Parallel(BM, BN):
                        p_val = T.exp2(
                            T.if_then_else(
                                (q_base + i < NQ) & (j < NK),
                                S_local[i, j] * scale_log2e - L_tile[i],
                                -T.infinity(accum_dtype),
                            )
                        )
                        dS_shared[i, j] = T.Cast(ts, p_val * (dP_local[i, j] - D_tile[i]))

                T.gemm(
                    dS_shared,
                    K_shared,
                    dQ_tmem,
                    clear_accum=True,
                    mbar=mbar_dq[0],
                )
            else:
                if use_window:
                    k_lo = T.max(0, q_base - window_left)
                    k_hi_w = T.min(NK, q_base + BM + window_right)
                else:
                    k_lo = 0
                    k_hi_w = NK
                if causal:
                    k_hi = T.min(k_hi_w, q_base + BM + causal_offset)
                else:
                    k_hi = k_hi_w

                if can_be_empty:
                    has_k_range = k_hi > k_lo
                    k_tile_start = T.if_then_else(has_k_range, k_lo // BN, 0)
                    k_tile_end = T.if_then_else(has_k_range, T.ceildiv(T.max(1, k_hi), BN), 1)
                    loop_count = T.max(1, k_tile_end - k_tile_start)
                else:
                    k_tile_start = 0
                    loop_count = T.max(1, T.ceildiv(k_hi, BN))

                # Top-level T.Pipelined (loop_count >= 1 guaranteed): unlocks Blackwell
                # ProducerConsumerWarpSpecialized + hardware TMA (CUtensorMap / tl::tma_load).
                for k_step in T.Pipelined(loop_count, num_stages=pipe_stages):
                    if use_window:
                        k_base = (k_tile_start + k_step) * BN
                        T.copy(K[bz, k_base : k_base + BN, kv_head, :], K_shared)
                        T.copy(V[bz, k_base : k_base + BN, kv_head, :], V_shared)
                    else:
                        k_base = k_step * BN
                        T.copy(K[bz, k_step * BN : (k_step + 1) * BN, kv_head, :], K_shared)
                        T.copy(V[bz, k_step * BN : (k_step + 1) * BN, kv_head, :], V_shared)

                    # GEMM 1 & 2 back-to-back: S = Q @ K^T -> S_tmem, dP = dO @ V^T -> dP_tmem (tcgen05.mma)
                    T.gemm(
                        Q_shared,
                        K_shared,
                        S_tmem,
                        transpose_B=True,
                        clear_accum=True,
                        mbar=mbar_s[0],
                    )
                    T.gemm(
                        dO_shared,
                        V_shared,
                        dP_tmem,
                        transpose_B=True,
                        clear_accum=True,
                        mbar=mbar_dp[0],
                    )
                    T.copy(S_tmem, S_local)
                    T.copy(dP_tmem, dP_local)

                    if causal:
                        diag_thresh = q_base + causal_offset - k_base

                    if has_any_mask:
                        if causal and use_window:
                            if nq_aligned and nk_aligned:
                                needs_mask = (
                                    (k_base + BN > q_base + causal_offset + 1)
                                    | (k_base < q_base + BM - 1 - window_left)
                                    | (k_base + BN > q_base + window_right + 1)
                                )
                            elif nq_aligned:
                                needs_mask = (
                                    (k_base + BN > q_base + causal_offset + 1)
                                    | (k_base < q_base + BM - 1 - window_left)
                                    | (k_base + BN > q_base + window_right + 1)
                                    | (k_base + BN > NK)
                                )
                            elif nk_aligned:
                                needs_mask = (
                                    (k_base + BN > q_base + causal_offset + 1)
                                    | (k_base < q_base + BM - 1 - window_left)
                                    | (k_base + BN > q_base + window_right + 1)
                                    | (q_base + BM > NQ)
                                )
                            else:
                                needs_mask = (
                                    (k_base + BN > q_base + causal_offset + 1)
                                    | (k_base < q_base + BM - 1 - window_left)
                                    | (k_base + BN > q_base + window_right + 1)
                                    | (q_base + BM > NQ)
                                    | (k_base + BN > NK)
                                )
                        elif causal:
                            if nq_aligned and nk_aligned:
                                needs_mask = k_base + BN > q_base + causal_offset + 1
                            elif nq_aligned:
                                needs_mask = (k_base + BN > q_base + causal_offset + 1) | (k_base + BN > NK)
                            elif nk_aligned:
                                needs_mask = (k_base + BN > q_base + causal_offset + 1) | (q_base + BM > NQ)
                            else:
                                needs_mask = (
                                    (k_base + BN > q_base + causal_offset + 1) | (q_base + BM > NQ) | (k_base + BN > NK)
                                )
                        elif use_window:
                            if nq_aligned and nk_aligned:
                                needs_mask = (k_base < q_base + BM - 1 - window_left) | (
                                    k_base + BN > q_base + window_right + 1
                                )
                            elif nq_aligned:
                                needs_mask = (
                                    (k_base < q_base + BM - 1 - window_left)
                                    | (k_base + BN > q_base + window_right + 1)
                                    | (k_base + BN > NK)
                                )
                            elif nk_aligned:
                                needs_mask = (
                                    (k_base < q_base + BM - 1 - window_left)
                                    | (k_base + BN > q_base + window_right + 1)
                                    | (q_base + BM > NQ)
                                )
                            else:
                                needs_mask = (
                                    (k_base < q_base + BM - 1 - window_left)
                                    | (k_base + BN > q_base + window_right + 1)
                                    | (q_base + BM > NQ)
                                    | (k_base + BN > NK)
                                )
                        elif not nq_aligned and not nk_aligned:
                            needs_mask = (q_base + BM > NQ) | (k_base + BN > NK)
                        elif not nq_aligned:
                            needs_mask = q_base + BM > NQ
                        else:
                            needs_mask = k_base + BN > NK

                        # Single fused exp2 + dS loop; CTA-uniform branch skips mask on ~99.8% of tiles
                        if needs_mask:
                            if causal and use_window:
                                for i, j in T.Parallel(BM, BN):
                                    diff = (k_base + j) - (q_base + i)
                                    valid = (j <= diag_thresh + i) & (diff >= -window_left) & (diff <= window_right)
                                    if not nq_aligned:
                                        valid = valid & (q_base + i < NQ)
                                    if not nk_aligned:
                                        valid = valid & (k_base + j < NK)
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            valid,
                                            S_local[i, j] * scale_log2e - L_tile[i],
                                            -T.infinity(accum_dtype),
                                        )
                                    )
                                    dS_shared[i, j] = T.Cast(ts, p_val * (dP_local[i, j] - D_tile[i]))
                            elif causal:
                                if nq_aligned and nk_aligned:
                                    for i, j in T.Parallel(BM, BN):
                                        p_val = T.exp2(
                                            T.if_then_else(
                                                j <= diag_thresh + i,
                                                S_local[i, j] * scale_log2e - L_tile[i],
                                                -T.infinity(accum_dtype),
                                            )
                                        )
                                        dS_shared[i, j] = T.Cast(ts, p_val * (dP_local[i, j] - D_tile[i]))
                                else:
                                    for i, j in T.Parallel(BM, BN):
                                        p_val = T.exp2(
                                            T.if_then_else(
                                                (q_base + i < NQ) & (k_base + j < NK) & (j <= diag_thresh + i),
                                                S_local[i, j] * scale_log2e - L_tile[i],
                                                -T.infinity(accum_dtype),
                                            )
                                        )
                                        dS_shared[i, j] = T.Cast(ts, p_val * (dP_local[i, j] - D_tile[i]))
                            elif use_window:
                                for i, j in T.Parallel(BM, BN):
                                    diff = (k_base + j) - (q_base + i)
                                    valid = (diff >= -window_left) & (diff <= window_right)
                                    if not nq_aligned:
                                        valid = valid & (q_base + i < NQ)
                                    if not nk_aligned:
                                        valid = valid & (k_base + j < NK)
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            valid,
                                            S_local[i, j] * scale_log2e - L_tile[i],
                                            -T.infinity(accum_dtype),
                                        )
                                    )
                                    dS_shared[i, j] = T.Cast(ts, p_val * (dP_local[i, j] - D_tile[i]))
                            else:
                                for i, j in T.Parallel(BM, BN):
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            (q_base + i < NQ) & (k_base + j < NK),
                                            S_local[i, j] * scale_log2e - L_tile[i],
                                            -T.infinity(accum_dtype),
                                        )
                                    )
                                    dS_shared[i, j] = T.Cast(ts, p_val * (dP_local[i, j] - D_tile[i]))
                        else:
                            for i, j in T.Parallel(BM, BN):
                                dS_shared[i, j] = T.Cast(
                                    ts,
                                    T.exp2(S_local[i, j] * scale_log2e - L_tile[i]) * (dP_local[i, j] - D_tile[i]),
                                )
                    else:
                        for i, j in T.Parallel(BM, BN):
                            dS_shared[i, j] = T.Cast(
                                ts,
                                T.exp2(S_local[i, j] * scale_log2e - L_tile[i]) * (dP_local[i, j] - D_tile[i]),
                            )

                    # GEMM 3: dQ_tmem += dS @ K (stays in TMEM across the full K-loop!)
                    T.gemm(
                        dS_shared,
                        K_shared,
                        dQ_tmem,
                        clear_accum=(k_step == 0),
                        mbar=mbar_dq[0],
                    )

            T.copy(dQ_tmem, dQ_local)
            if nq_aligned:
                for i, d in T.Parallel(BM, D):
                    dQ[bz, q_base + i, by, d] = T.Cast(ts, dQ_local[i, d] * scale_f)
            else:
                for i, d in T.Parallel(BM, D):
                    q_idx = q_base + i
                    if q_idx < NQ:
                        dQ[bz, q_idx, by, d] = T.Cast(ts, dQ_local[i, d] * scale_f)

    return flash_attn_bwd_dq_sm100_tmem


def make_bwd_dkv_gqa_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int | None = None,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    block_m: int = 64,
    block_n: int = 128,
    softmax_scale: float,
    causal: bool,
    window: tuple[int, int] | None = None,
    dtype,
    num_stages: int = 2,
    threads: int = 256,
    g_splits: int = 1,
):
    """Build zero-atomic Blackwell SM100 TMEM + ``tcgen05`` GQA-grouped ``dK/dV`` ``@T.prim_func``.

    Grid: ``(HK * g_splits, ceildiv(NK, BN), B)`` with
    ``T.use_swizzle(panel_size=16)``. Each CTA loads ``K_shared`` and
    ``V_shared`` ONCE into SMEM and iterates over all active ``(q_step, g)``
    pairs for its ``G_sub = (H // HK) // g_splits`` query heads (eliminating
    100% of atomics and cutting KV HBM reads by ``16x`` on 32:2 GQA).

    Transposes score tiles in-kernel (``ST = K @ Q^T`` and ``dPT = V @ dO^T``)
    so ALL FOUR TMEM buffers share exact ``M = BN = 128`` rows:
        - ``dK_tmem (128, D)``: 128 (or 64) TMEM cols, persistent across loop
        - ``dV_tmem (128, D)``: 128 (or 64) TMEM cols, persistent across loop
        - ``ST_tmem (128, BM)`` + ``dPT_tmem (128, BM)``: dedicated score/dP
          buffers avoiding ``tcgen05.wait::ld`` anti-dependency stalls
        - Separate ``PT_shared (BN, BM)`` + ``dST_shared (BN, BM)`` SMEM tiles
          so ``ST``/``dPT`` GEMMs run back-to-back, a SINGLE fused ``exp2+dS``
          loop populates both SMEM tiles without writing back ``ST_local``, and
          ``dV``/``dK`` GEMMs run back-to-back with zero intervening WAR barrier.
        - Total <= 384 TMEM cols <= 512; zero ``transpose_A`` GEMMs; all 4 GEMMs
          emit Blackwell ``tcgen05.mma``.

    Exposes the 2-stage ``T.Pipelined`` loop directly at top level with pure
    TMA ``T.copy`` loads for ``Q``, ``dO``, ``L``, and ``Delta`` (when
    ``NQ % 4 == 0`` and ``(pipe_stages * BM * 8) % 1024 == 0`` — e.g.
    ``stages=2, BM=64`` gives ``2*256 + 2*256 = 1024 B`` exact alignment!) so
    TileLang 0.1.9 triggers a 128-thread TMA producer warpgroup alongside 256
    consumer threads (``__launch_bounds__(384, 1)``, 2 consumer warps/SM
    sub-partition, 64 regs/thr, zero register spilling), strict 1024-byte
    alignment on every 2D ``tcgen05`` descriptor, and skips causal/window
    masking on all interior Q tiles.

    SMEM budget (bf16/fp16):
        - ``D=256, BM=64, BN=128, stages=1``: ``208 KiB <= 208 KiB``
          (split ``128+128``, 512 TMEM cols, ``T.tcgen05_gemm``).
        - ``D=128, BM=64, BN=128, stages=2``: ``161 KiB <= 208 KiB``.
        - ``D=64, BM=128, BN=128, stages=2``: ``162 KiB <= 208 KiB``.

    When ``g_splits == 1``, writes ``dK`` and ``dV`` directly to ``(B, NK, HK, D)``
    in ``dtype`` (zero reduction pass). When ``g_splits > 1`` (short/medium GQA
    sequences), writes fp32 partials ``(B, HK * g_splits, NK, D)`` reduced by
    :func:`make_bwd_reduce_dkdv_prim_func`.

    Returns:
        ``@T.prim_func`` with buffers ``(Q, K, V, dO, L, Delta, dK, dV)``.
    """
    ts = _dtype_str(dtype)
    accum_dtype = "float32"
    B, H, NQ, NK, D = int(batch), int(num_heads), int(seq_len_q), int(seq_len_k), int(head_dim)
    HK = H if num_kv_heads is None else int(num_kv_heads)
    if H % HK != 0:
        raise ValueError(f"num_kv_heads ({HK}) must divide num_heads ({H}).")
    G = H // HK
    GS = int(g_splits)
    if G % GS != 0:
        raise ValueError(f"g_splits ({GS}) must divide gqa_ratio ({G}).")
    G_sub = G // GS
    H_grid = HK * GS
    BM, BN = int(block_m), int(block_n)
    THR = int(threads)
    _validate_sm100_tmem_args(
        ts=ts,
        head_dim=D,
        tmem_rows=BN,
        inner_tile=BM,
        threads=THR,
        kernel_name="flash_attn_bwd_dkv_gqa_sm100_tmem",
    )

    num_k_blocks = (NK + BN - 1) // BN
    num_q_blocks = (NQ + BM - 1) // BM
    log2e = 1.4426950408889634
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * log2e
    causal_offset = NK - NQ
    use_window = window is not None
    window_left = int(window[0]) if use_window else 0
    window_right = int(window[1]) if use_window else 0
    nq_aligned = (NQ % BM) == 0
    nk_aligned = (NK % BN) == 0
    has_any_mask = bool(causal or use_window or (not nq_aligned) or (not nk_aligned))
    out_shape = (B, NK, HK, D) if GS == 1 else (B, H_grid, NK, D)
    out_ts = ts if GS == 1 else accum_dtype

    if D == 256:
        D0 = 128

        @T.prim_func
        def flash_attn_bwd_dkv_gqa_d256_sm100_tmem(
            Q: T.Tensor((B, NQ, H, D), ts),
            K: T.Tensor((B, NK, HK, D), ts),
            V: T.Tensor((B, NK, HK, D), ts),
            dO: T.Tensor((B, NQ, H, D), ts),
            L: T.Tensor((B, H, NQ), accum_dtype),
            Delta: T.Tensor((B, H, NQ), accum_dtype),
            dK: T.Tensor(out_shape, out_ts),
            dV: T.Tensor(out_shape, out_ts),
        ):
            with T.Kernel(H_grid, num_k_blocks, B, threads=THR) as (h_idx, kx, bz):
                T.use_swizzle(panel_size=16)
                if GS == 1:
                    hk = h_idx
                    g_base = hk * G
                else:
                    hk = h_idx // GS
                    gs = h_idx - hk * GS
                    g_base = hk * G + gs * G_sub

                k_base = kx * BN
                k_limit = T.min(NK, k_base + BN)

                # 2D SMEM tiles only (all >= 16 KiB, strict 1024B multiples; total 208 KiB <= 208 KiB)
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
                dK0_tmem = T.alloc_tmem((BN, D0), accum_dtype)
                dK1_tmem = T.alloc_tmem((BN, D0), accum_dtype)
                dV_work_tmem = T.alloc_tmem((BN, D0), accum_dtype)
                ST_tmem = T.alloc_tmem((BN, BM), accum_dtype)
                dPT_tmem = T.alloc_tmem((BN, BM), accum_dtype)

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

                # Register fragments (peak 208 regs/thr << 255 at __launch_bounds__(256, 1) -> zero spills)
                dV0_acc = T.alloc_fragment((BN, D0), accum_dtype)
                dV1_acc = T.alloc_fragment((BN, D0), accum_dtype)
                dV_work_local = T.alloc_fragment((BN, D0), accum_dtype)
                ST_local = T.alloc_fragment((BN, BM), accum_dtype)
                dPT_local = T.alloc_fragment((BN, BM), accum_dtype)
                dST_local = T.alloc_fragment((BN, BM), ts)

                T.fill(dV0_acc, 0)
                T.fill(dV1_acc, 0)

                if nk_aligned:
                    T.copy(K[bz, k_base : k_base + BN, hk, 0:D0], K0_shared)
                    T.copy(K[bz, k_base : k_base + BN, hk, D0:D], K1_shared)
                    T.copy(V[bz, k_base : k_base + BN, hk, 0:D0], V0_shared)
                    T.copy(V[bz, k_base : k_base + BN, hk, D0:D], V1_shared)
                else:
                    for j, d in T.Parallel(BN, D0):
                        kj = k_base + j
                        if kj < NK:
                            K0_shared[j, d] = K[bz, kj, hk, d]
                            K1_shared[j, d] = K[bz, kj, hk, D0 + d]
                            V0_shared[j, d] = V[bz, kj, hk, d]
                            V1_shared[j, d] = V[bz, kj, hk, D0 + d]
                        else:
                            K0_shared[j, d] = T.Cast(ts, 0.0)
                            K1_shared[j, d] = T.Cast(ts, 0.0)
                            V0_shared[j, d] = T.Cast(ts, 0.0)
                            V1_shared[j, d] = T.Cast(ts, 0.0)

                if use_window:
                    if causal:
                        q_lo = T.max(0, T.max(k_base - causal_offset, k_base - window_right))
                    else:
                        q_lo = T.max(0, k_base - window_right)
                    q_hi = T.min(NQ, k_limit + window_left)
                    has_q_range = q_hi > q_lo
                    q_start = T.if_then_else(has_q_range, T.min(num_q_blocks - 1, q_lo // BM), 0)
                    q_end = T.if_then_else(has_q_range, T.min(num_q_blocks, T.ceildiv(T.max(1, q_hi), BM)), 1)
                    num_q = T.max(1, q_end - q_start)
                else:
                    if causal:
                        q_start = T.min(num_q_blocks - 1, T.max(0, k_base - causal_offset) // BM)
                    else:
                        q_start = 0
                    q_end = num_q_blocks
                    num_q = q_end - q_start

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
                        T.copy(Q[bz, q_base : q_base + BM, by, 0:D0], Q0_shared)
                        T.copy(Q[bz, q_base : q_base + BM, by, D0:D], Q1_shared)
                        T.copy(dO[bz, q_base : q_base + BM, by, 0:D0], dO0_shared)
                        T.copy(dO[bz, q_base : q_base + BM, by, D0:D], dO1_shared)
                    else:
                        for i, d in T.Parallel(BM, D0):
                            qi = q_base + i
                            if qi < NQ:
                                Q0_shared[i, d] = Q[bz, qi, by, d]
                                Q1_shared[i, d] = Q[bz, qi, by, D0 + d]
                                dO0_shared[i, d] = dO[bz, qi, by, d]
                                dO1_shared[i, d] = dO[bz, qi, by, D0 + d]
                            else:
                                Q0_shared[i, d] = T.Cast(ts, 0.0)
                                Q1_shared[i, d] = T.Cast(ts, 0.0)
                                dO0_shared[i, d] = T.Cast(ts, 0.0)
                                dO1_shared[i, d] = T.Cast(ts, 0.0)
                    T.sync_threads()

                    # Back-to-back 4-GEMM issue: ST = K0@Q0^T + K1@Q1^T, dPT = V0@dO0^T + V1@dO1^T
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

                    if causal:
                        diag_thresh = q_base + causal_offset - k_base

                    if has_any_mask:
                        if causal and use_window:
                            needs_mask = (
                                (q_hi <= q_lo)
                                | (k_base + BN > q_base + causal_offset + 1)
                                | (k_base < q_base + BM - 1 - window_left)
                                | (k_base + BN > q_base + window_right + 1)
                            )
                            if not nq_aligned:
                                needs_mask = needs_mask | (q_base + BM > NQ)
                            if not nk_aligned:
                                needs_mask = needs_mask | (k_base + BN > NK)
                        elif causal:
                            needs_mask = k_base + BN > q_base + causal_offset + 1
                            if not nq_aligned:
                                needs_mask = needs_mask | (q_base + BM > NQ)
                            if not nk_aligned:
                                needs_mask = needs_mask | (k_base + BN > NK)
                        elif use_window:
                            needs_mask = (
                                (q_hi <= q_lo)
                                | (k_base < q_base + BM - 1 - window_left)
                                | (k_base + BN > q_base + window_right + 1)
                            )
                            if not nq_aligned:
                                needs_mask = needs_mask | (q_base + BM > NQ)
                            if not nk_aligned:
                                needs_mask = needs_mask | (k_base + BN > NK)
                        elif not nq_aligned and not nk_aligned:
                            needs_mask = (q_base + BM > NQ) | (k_base + BN > NK)
                        elif not nq_aligned:
                            needs_mask = q_base + BM > NQ
                        else:
                            needs_mask = k_base + BN > NK

                        if needs_mask:
                            if causal and use_window:
                                for j, i in T.Parallel(BN, BM):
                                    qi = q_base + i
                                    diff = (k_base + j) - qi
                                    valid = (
                                        has_q_range
                                        & (j <= diag_thresh + i)
                                        & (diff >= -window_left)
                                        & (diff <= window_right)
                                    )
                                    if not nq_aligned:
                                        valid = valid & (qi < NQ)
                                    if not nk_aligned:
                                        valid = valid & (k_base + j < NK)
                                    if nq_aligned:
                                        lv = L[bz, by, qi]
                                        dv_s = Delta[bz, by, qi]
                                    else:
                                        qi_c = T.min(qi, NQ - 1)
                                        lv = T.if_then_else(qi < NQ, L[bz, by, qi_c], 0.0)
                                        dv_s = T.if_then_else(qi < NQ, Delta[bz, by, qi_c], 0.0)
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            valid,
                                            ST_local[j, i] * scale_log2e - lv,
                                            -T.infinity(accum_dtype),
                                        )
                                    )
                                    ST_local[j, i] = p_val
                                    dPT_local[j, i] = p_val * (dPT_local[j, i] - dv_s)
                            elif causal:
                                for j, i in T.Parallel(BN, BM):
                                    qi = q_base + i
                                    valid = j <= diag_thresh + i
                                    if not nq_aligned:
                                        valid = valid & (qi < NQ)
                                    if not nk_aligned:
                                        valid = valid & (k_base + j < NK)
                                    if nq_aligned:
                                        lv = L[bz, by, qi]
                                        dv_s = Delta[bz, by, qi]
                                    else:
                                        qi_c = T.min(qi, NQ - 1)
                                        lv = T.if_then_else(qi < NQ, L[bz, by, qi_c], 0.0)
                                        dv_s = T.if_then_else(qi < NQ, Delta[bz, by, qi_c], 0.0)
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            valid,
                                            ST_local[j, i] * scale_log2e - lv,
                                            -T.infinity(accum_dtype),
                                        )
                                    )
                                    ST_local[j, i] = p_val
                                    dPT_local[j, i] = p_val * (dPT_local[j, i] - dv_s)
                            elif use_window:
                                for j, i in T.Parallel(BN, BM):
                                    qi = q_base + i
                                    diff = (k_base + j) - qi
                                    valid = has_q_range & (diff >= -window_left) & (diff <= window_right)
                                    if not nq_aligned:
                                        valid = valid & (qi < NQ)
                                    if not nk_aligned:
                                        valid = valid & (k_base + j < NK)
                                    if nq_aligned:
                                        lv = L[bz, by, qi]
                                        dv_s = Delta[bz, by, qi]
                                    else:
                                        qi_c = T.min(qi, NQ - 1)
                                        lv = T.if_then_else(qi < NQ, L[bz, by, qi_c], 0.0)
                                        dv_s = T.if_then_else(qi < NQ, Delta[bz, by, qi_c], 0.0)
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            valid,
                                            ST_local[j, i] * scale_log2e - lv,
                                            -T.infinity(accum_dtype),
                                        )
                                    )
                                    ST_local[j, i] = p_val
                                    dPT_local[j, i] = p_val * (dPT_local[j, i] - dv_s)
                            else:
                                for j, i in T.Parallel(BN, BM):
                                    qi = q_base + i
                                    qi_c = T.min(qi, NQ - 1)
                                    lv = T.if_then_else(qi < NQ, L[bz, by, qi_c], 0.0)
                                    dv_s = T.if_then_else(qi < NQ, Delta[bz, by, qi_c], 0.0)
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            (qi < NQ) & (k_base + j < NK),
                                            ST_local[j, i] * scale_log2e - lv,
                                            -T.infinity(accum_dtype),
                                        )
                                    )
                                    ST_local[j, i] = p_val
                                    dPT_local[j, i] = p_val * (dPT_local[j, i] - dv_s)
                        else:
                            for j, i in T.Parallel(BN, BM):
                                qi = q_base + i
                                p_val = T.exp2(ST_local[j, i] * scale_log2e - L[bz, by, qi])
                                ST_local[j, i] = p_val
                                dPT_local[j, i] = p_val * (dPT_local[j, i] - Delta[bz, by, qi])
                    else:
                        for j, i in T.Parallel(BN, BM):
                            qi = q_base + i
                            p_val = T.exp2(ST_local[j, i] * scale_log2e - L[bz, by, qi])
                            ST_local[j, i] = p_val
                            dPT_local[j, i] = p_val * (dPT_local[j, i] - Delta[bz, by, qi])

                    for j, i in T.Parallel(BN, BM):
                        PT_dST_shared[j, i] = T.Cast(ts, ST_local[j, i])
                        dST_local[j, i] = T.Cast(ts, dPT_local[j, i])
                    T.sync_threads()

                    # GEMM 3a: dV0 += PT @ dO0 through dV_work_tmem -> dV0_acc
                    T.tcgen05_gemm(PT_dST_shared, dO0_shared, dV_work_tmem, clear_accum=True, mbar=mbar_dv0[0])
                    T.mbarrier_wait_parity(mbar_dv0[0], p_dv0)
                    p_dv0 = p_dv0 ^ 1
                    T.sync_threads()
                    T.copy(dV_work_tmem, dV_work_local)
                    for j, d in T.Parallel(BN, D0):
                        dV0_acc[j, d] = dV0_acc[j, d] + dV_work_local[j, d]
                    T.sync_threads()

                    # GEMM 3b: dV1 += PT @ dO1 through dV_work_tmem -> dV1_acc
                    T.tcgen05_gemm(PT_dST_shared, dO1_shared, dV_work_tmem, clear_accum=True, mbar=mbar_dv1[0])
                    T.mbarrier_wait_parity(mbar_dv1[0], p_dv1)
                    p_dv1 = p_dv1 ^ 1
                    T.sync_threads()
                    T.copy(dV_work_tmem, dV_work_local)
                    for j, d in T.Parallel(BN, D0):
                        dV1_acc[j, d] = dV1_acc[j, d] + dV_work_local[j, d]
                    T.sync_threads()

                    # Reuse PT_dST_shared for dST and run GEMM 4a & 4b: dK0 += dST @ Q0, dK1 += dST @ Q1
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

                # Epilogue: store register dV0/dV1 first, then drain dK0/dK1 sequentially via dV_work_local
                if nk_aligned:
                    for j, d in T.Parallel(BN, D0):
                        if GS == 1:
                            dV[bz, k_base + j, hk, d] = T.Cast(ts, dV0_acc[j, d])
                            dV[bz, k_base + j, hk, D0 + d] = T.Cast(ts, dV1_acc[j, d])
                        else:
                            dV[bz, h_idx, k_base + j, d] = dV0_acc[j, d]
                            dV[bz, h_idx, k_base + j, D0 + d] = dV1_acc[j, d]
                else:
                    for j, d in T.Parallel(BN, D0):
                        k_idx = k_base + j
                        if k_idx < NK:
                            if GS == 1:
                                dV[bz, k_idx, hk, d] = T.Cast(ts, dV0_acc[j, d])
                                dV[bz, k_idx, hk, D0 + d] = T.Cast(ts, dV1_acc[j, d])
                            else:
                                dV[bz, h_idx, k_idx, d] = dV0_acc[j, d]
                                dV[bz, h_idx, k_idx, D0 + d] = dV1_acc[j, d]

                T.copy(dK0_tmem, dV_work_local)
                if nk_aligned:
                    for j, d in T.Parallel(BN, D0):
                        if GS == 1:
                            dK[bz, k_base + j, hk, d] = T.Cast(ts, dV_work_local[j, d] * scale_f)
                        else:
                            dK[bz, h_idx, k_base + j, d] = dV_work_local[j, d] * scale_f
                else:
                    for j, d in T.Parallel(BN, D0):
                        k_idx = k_base + j
                        if k_idx < NK:
                            if GS == 1:
                                dK[bz, k_idx, hk, d] = T.Cast(ts, dV_work_local[j, d] * scale_f)
                            else:
                                dK[bz, h_idx, k_idx, d] = dV_work_local[j, d] * scale_f

                T.copy(dK1_tmem, dV_work_local)
                if nk_aligned:
                    for j, d in T.Parallel(BN, D0):
                        if GS == 1:
                            dK[bz, k_base + j, hk, D0 + d] = T.Cast(ts, dV_work_local[j, d] * scale_f)
                        else:
                            dK[bz, h_idx, k_base + j, D0 + d] = dV_work_local[j, d] * scale_f
                else:
                    for j, d in T.Parallel(BN, D0):
                        k_idx = k_base + j
                        if k_idx < NK:
                            if GS == 1:
                                dK[bz, k_idx, hk, D0 + d] = T.Cast(ts, dV_work_local[j, d] * scale_f)
                            else:
                                dK[bz, h_idx, k_idx, D0 + d] = dV_work_local[j, d] * scale_f

        return flash_attn_bwd_dkv_gqa_d256_sm100_tmem

    max_total_iters = num_q_blocks * G_sub
    single_iter = max_total_iters == 1
    if single_iter:
        pipe_stages = 1
    else:
        if causal or use_window:
            min_q_active = 2 if (not use_window and NQ >= NK and nq_aligned and nk_aligned and BN >= 2 * BM) else 1
            min_active_iters = min_q_active * G_sub
        else:
            min_active_iters = max_total_iters
        pipe_stages = max(1, min(int(num_stages), min_active_iters + 1, max_total_iters))
    # Inside T.Pipelined, 1D TMA T.copy for L_shared/D_shared emits arrive_and_expect_tx
    # cleanly (keeping the producer warpgroup at 128 threads instead of blowing launch bounds
    # up to 512) and preserves exact 1024B SMEM alignment whenever the combined multi-staged
    # size (pipe_stages * BM * 4 * 2 bytes) is a strict multiple of 1024 (e.g. stages=2, BM=64
    # -> 512 + 512 = 1024B; stages=2, BM=128 -> 1024 + 1024 = 2048B).
    use_tma_ld = (not single_iter) and ((NQ % 4) == 0) and (((pipe_stages * BM * 8) % 1024) == 0)

    @T.prim_func
    def flash_attn_bwd_dkv_gqa_sm100_tmem(
        Q: T.Tensor((B, NQ, H, D), ts),
        K: T.Tensor((B, NK, HK, D), ts),
        V: T.Tensor((B, NK, HK, D), ts),
        dO: T.Tensor((B, NQ, H, D), ts),
        L: T.Tensor((B, H, NQ), accum_dtype),
        Delta: T.Tensor((B, H, NQ), accum_dtype),
        dK: T.Tensor(out_shape, out_ts),
        dV: T.Tensor(out_shape, out_ts),
    ):
        with T.Kernel(H_grid, num_k_blocks, B, threads=THR) as (h_idx, kx, bz):
            T.use_swizzle(panel_size=16)
            if GS == 1:
                hk = h_idx
                g_base = hk * G
            else:
                hk = h_idx // GS
                gs = h_idx - hk * GS
                g_base = hk * G + gs * G_sub

            k_base = kx * BN
            k_limit = T.min(NK, k_base + BN)

            # 2D SMEM tiles first (all >= 16 KiB, strict 1024B multiples); 1D L/Delta last
            K_shared = T.alloc_shared((BN, D), ts)
            V_shared = T.alloc_shared((BN, D), ts)
            Q_shared = T.alloc_shared((BM, D), ts)
            dO_shared = T.alloc_shared((BM, D), ts)
            PT_shared = T.alloc_shared((BN, BM), ts)
            dST_shared = T.alloc_shared((BN, BM), ts)
            if use_tma_ld:
                L_shared = T.alloc_shared((BM,), accum_dtype)
                D_shared = T.alloc_shared((BM,), accum_dtype)
            else:
                LD_shared = T.alloc_shared((256,), accum_dtype)

            # Blackwell 128-row TMEM accumulators (<= 384 cols <= 512)
            dK_tmem = T.alloc_tmem((BN, D), accum_dtype)
            dV_tmem = T.alloc_tmem((BN, D), accum_dtype)
            ST_tmem = T.alloc_tmem((BN, BM), accum_dtype)
            dPT_tmem = T.alloc_tmem((BN, BM), accum_dtype)
            mbar_s = T.alloc_barrier(1)
            mbar_dv = T.alloc_barrier(1)
            mbar_dp = T.alloc_barrier(1)
            mbar_dk = T.alloc_barrier(1)

            # Register fragments (32+32=64 regs/thr in loop at threads=256, BM=64; 64 regs/thr epilogue)
            ST_local = T.alloc_fragment((BN, BM), accum_dtype)
            dPT_local = T.alloc_fragment((BN, BM), accum_dtype)
            dKV_out_local = T.alloc_fragment((BN, D), accum_dtype)

            # Load K and V ONCE for all G_sub query heads and all active Q blocks
            T.copy(K[bz, k_base : k_base + BN, hk, :], K_shared)
            T.copy(V[bz, k_base : k_base + BN, hk, :], V_shared)

            if single_iter:
                # Straight-line single-iteration path (NQ <= BM and G_sub == 1).
                T.copy(Q[bz, 0:BM, g_base, :], Q_shared)
                T.copy(dO[bz, 0:BM, g_base, :], dO_shared)
                for i in T.Parallel(BM):
                    qi_c = T.min(i, NQ - 1)
                    LD_shared[i] = T.if_then_else(i < NQ, L[bz, g_base, qi_c], 0.0)
                    LD_shared[128 + i] = T.if_then_else(i < NQ, Delta[bz, g_base, qi_c], 0.0)

                T.gemm(
                    K_shared,
                    Q_shared,
                    ST_tmem,
                    transpose_B=True,
                    clear_accum=True,
                    mbar=mbar_s[0],
                )
                T.gemm(
                    V_shared,
                    dO_shared,
                    dPT_tmem,
                    transpose_B=True,
                    clear_accum=True,
                    mbar=mbar_dp[0],
                )
                T.copy(ST_tmem, ST_local)
                T.copy(dPT_tmem, dPT_local)

                if causal and use_window:
                    for j, i in T.Parallel(BN, BM):
                        diff = (k_base + j) - i
                        valid = (j <= causal_offset - k_base + i) & (diff >= -window_left) & (diff <= window_right)
                        if not nq_aligned:
                            valid = valid & (i < NQ)
                        if not nk_aligned:
                            valid = valid & (k_base + j < NK)
                        p_val = T.exp2(
                            T.if_then_else(valid, ST_local[j, i] * scale_log2e - LD_shared[i], -T.infinity(accum_dtype))
                        )
                        PT_shared[j, i] = T.Cast(ts, p_val)
                        dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))
                elif causal:
                    if nq_aligned and nk_aligned:
                        for j, i in T.Parallel(BN, BM):
                            p_val = T.exp2(
                                T.if_then_else(
                                    j <= causal_offset - k_base + i,
                                    ST_local[j, i] * scale_log2e - LD_shared[i],
                                    -T.infinity(accum_dtype),
                                )
                            )
                            PT_shared[j, i] = T.Cast(ts, p_val)
                            dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))
                    else:
                        for j, i in T.Parallel(BN, BM):
                            p_val = T.exp2(
                                T.if_then_else(
                                    (i < NQ) & (k_base + j < NK) & (j <= causal_offset - k_base + i),
                                    ST_local[j, i] * scale_log2e - LD_shared[i],
                                    -T.infinity(accum_dtype),
                                )
                            )
                            PT_shared[j, i] = T.Cast(ts, p_val)
                            dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))
                elif use_window:
                    for j, i in T.Parallel(BN, BM):
                        diff = (k_base + j) - i
                        valid = (diff >= -window_left) & (diff <= window_right)
                        if not nq_aligned:
                            valid = valid & (i < NQ)
                        if not nk_aligned:
                            valid = valid & (k_base + j < NK)
                        p_val = T.exp2(
                            T.if_then_else(valid, ST_local[j, i] * scale_log2e - LD_shared[i], -T.infinity(accum_dtype))
                        )
                        PT_shared[j, i] = T.Cast(ts, p_val)
                        dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))
                elif nq_aligned and nk_aligned:
                    for j, i in T.Parallel(BN, BM):
                        p_val = T.exp2(ST_local[j, i] * scale_log2e - LD_shared[i])
                        PT_shared[j, i] = T.Cast(ts, p_val)
                        dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))
                else:
                    for j, i in T.Parallel(BN, BM):
                        p_val = T.exp2(
                            T.if_then_else(
                                (i < NQ) & (k_base + j < NK),
                                ST_local[j, i] * scale_log2e - LD_shared[i],
                                -T.infinity(accum_dtype),
                            )
                        )
                        PT_shared[j, i] = T.Cast(ts, p_val)
                        dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))

                T.gemm(PT_shared, dO_shared, dV_tmem, clear_accum=True, mbar=mbar_dv[0])
                T.gemm(dST_shared, Q_shared, dK_tmem, clear_accum=True, mbar=mbar_dk[0])
            else:
                # Compute exact active query block range [q_start, q_end) for KV tile [k_base, k_limit)
                if use_window:
                    if causal:
                        q_lo = T.max(0, T.max(k_base - causal_offset, k_base - window_right))
                    else:
                        q_lo = T.max(0, k_base - window_right)
                    q_hi = T.min(NQ, k_limit + window_left)
                    has_q_range = q_hi > q_lo
                    q_start = T.if_then_else(has_q_range, T.min(num_q_blocks - 1, q_lo // BM), 0)
                    q_end = T.if_then_else(has_q_range, T.min(num_q_blocks, T.ceildiv(T.max(1, q_hi), BM)), 1)
                    num_q = T.max(1, q_end - q_start)
                else:
                    if causal:
                        q_start = T.min(num_q_blocks - 1, T.max(0, k_base - causal_offset) // BM)
                    else:
                        q_start = 0
                    q_end = num_q_blocks
                    num_q = q_end - q_start

                # Top-level T.Pipelined (num_q * G_sub >= 1 guaranteed): unlocks Blackwell
                # ProducerConsumerWarpSpecialized + hardware TMA (CUtensorMap / tl::tma_load).
                for idx in T.Pipelined(num_q * G_sub, num_stages=pipe_stages):
                    if G_sub == 1:
                        by = g_base
                        m_iter = q_end - 1 - idx
                    else:
                        q_step = idx // G_sub
                        by = g_base + (idx - q_step * G_sub)
                        m_iter = q_end - 1 - q_step
                    q_base = m_iter * BM

                    T.copy(Q[bz, q_base : q_base + BM, by, :], Q_shared)
                    T.copy(dO[bz, q_base : q_base + BM, by, :], dO_shared)
                    if use_tma_ld:
                        T.copy(L[bz, by, q_base : q_base + BM], L_shared)
                        T.copy(Delta[bz, by, q_base : q_base + BM], D_shared)
                    else:
                        for i in T.Parallel(BM):
                            qi = q_base + i
                            qi_c = T.min(qi, NQ - 1)
                            LD_shared[i] = T.if_then_else(qi < NQ, L[bz, by, qi_c], 0.0)
                            LD_shared[128 + i] = T.if_then_else(qi < NQ, Delta[bz, by, qi_c], 0.0)

                    # GEMM 1 & 2 back-to-back: ST = K @ Q^T -> ST_tmem, dPT = V @ dO^T -> dPT_tmem
                    T.gemm(
                        K_shared,
                        Q_shared,
                        ST_tmem,
                        transpose_B=True,
                        clear_accum=True,
                        mbar=mbar_s[0],
                    )
                    T.gemm(
                        V_shared,
                        dO_shared,
                        dPT_tmem,
                        transpose_B=True,
                        clear_accum=True,
                        mbar=mbar_dp[0],
                    )
                    T.copy(ST_tmem, ST_local)
                    T.copy(dPT_tmem, dPT_local)

                    if causal:
                        diag_thresh = q_base + causal_offset - k_base

                    if has_any_mask:
                        if causal and use_window:
                            if nq_aligned and nk_aligned:
                                needs_mask = (
                                    (k_base + BN > q_base + causal_offset + 1)
                                    | (k_base < q_base + BM - 1 - window_left)
                                    | (k_base + BN > q_base + window_right + 1)
                                )
                            elif nq_aligned:
                                needs_mask = (
                                    (k_base + BN > q_base + causal_offset + 1)
                                    | (k_base < q_base + BM - 1 - window_left)
                                    | (k_base + BN > q_base + window_right + 1)
                                    | (k_base + BN > NK)
                                )
                            elif nk_aligned:
                                needs_mask = (
                                    (k_base + BN > q_base + causal_offset + 1)
                                    | (k_base < q_base + BM - 1 - window_left)
                                    | (k_base + BN > q_base + window_right + 1)
                                    | (q_base + BM > NQ)
                                )
                            else:
                                needs_mask = (
                                    (k_base + BN > q_base + causal_offset + 1)
                                    | (k_base < q_base + BM - 1 - window_left)
                                    | (k_base + BN > q_base + window_right + 1)
                                    | (q_base + BM > NQ)
                                    | (k_base + BN > NK)
                                )
                        elif causal:
                            if nq_aligned and nk_aligned:
                                needs_mask = k_base + BN > q_base + causal_offset + 1
                            elif nq_aligned:
                                needs_mask = (k_base + BN > q_base + causal_offset + 1) | (k_base + BN > NK)
                            elif nk_aligned:
                                needs_mask = (k_base + BN > q_base + causal_offset + 1) | (q_base + BM > NQ)
                            else:
                                needs_mask = (
                                    (k_base + BN > q_base + causal_offset + 1) | (q_base + BM > NQ) | (k_base + BN > NK)
                                )
                        elif use_window:
                            if nq_aligned and nk_aligned:
                                needs_mask = (k_base < q_base + BM - 1 - window_left) | (
                                    k_base + BN > q_base + window_right + 1
                                )
                            elif nq_aligned:
                                needs_mask = (
                                    (k_base < q_base + BM - 1 - window_left)
                                    | (k_base + BN > q_base + window_right + 1)
                                    | (k_base + BN > NK)
                                )
                            elif nk_aligned:
                                needs_mask = (
                                    (k_base < q_base + BM - 1 - window_left)
                                    | (k_base + BN > q_base + window_right + 1)
                                    | (q_base + BM > NQ)
                                )
                            else:
                                needs_mask = (
                                    (k_base < q_base + BM - 1 - window_left)
                                    | (k_base + BN > q_base + window_right + 1)
                                    | (q_base + BM > NQ)
                                    | (k_base + BN > NK)
                                )
                        elif not nq_aligned and not nk_aligned:
                            needs_mask = (q_base + BM > NQ) | (k_base + BN > NK)
                        elif not nq_aligned:
                            needs_mask = q_base + BM > NQ
                        else:
                            needs_mask = k_base + BN > NK

                        # Single fused exp2 + dS loop; CTA-uniform branch skips mask on interior Q tiles (~99.8% at 131K)
                        if needs_mask:
                            if causal and use_window:
                                for j, i in T.Parallel(BN, BM):
                                    diff = (k_base + j) - (q_base + i)
                                    valid = (j <= diag_thresh + i) & (diff >= -window_left) & (diff <= window_right)
                                    if not nq_aligned:
                                        valid = valid & (q_base + i < NQ)
                                    if not nk_aligned:
                                        valid = valid & (k_base + j < NK)
                                    if use_tma_ld:
                                        p_val = T.exp2(
                                            T.if_then_else(
                                                valid,
                                                ST_local[j, i] * scale_log2e - L_shared[i],
                                                -T.infinity(accum_dtype),
                                            )
                                        )
                                        PT_shared[j, i] = T.Cast(ts, p_val)
                                        dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - D_shared[i]))
                                    else:
                                        p_val = T.exp2(
                                            T.if_then_else(
                                                valid,
                                                ST_local[j, i] * scale_log2e - LD_shared[i],
                                                -T.infinity(accum_dtype),
                                            )
                                        )
                                        PT_shared[j, i] = T.Cast(ts, p_val)
                                        dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))
                            elif causal:
                                if nq_aligned and nk_aligned:
                                    for j, i in T.Parallel(BN, BM):
                                        if use_tma_ld:
                                            p_val = T.exp2(
                                                T.if_then_else(
                                                    j <= diag_thresh + i,
                                                    ST_local[j, i] * scale_log2e - L_shared[i],
                                                    -T.infinity(accum_dtype),
                                                )
                                            )
                                            PT_shared[j, i] = T.Cast(ts, p_val)
                                            dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - D_shared[i]))
                                        else:
                                            p_val = T.exp2(
                                                T.if_then_else(
                                                    j <= diag_thresh + i,
                                                    ST_local[j, i] * scale_log2e - LD_shared[i],
                                                    -T.infinity(accum_dtype),
                                                )
                                            )
                                            PT_shared[j, i] = T.Cast(ts, p_val)
                                            dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))
                                else:
                                    for j, i in T.Parallel(BN, BM):
                                        if use_tma_ld:
                                            p_val = T.exp2(
                                                T.if_then_else(
                                                    (q_base + i < NQ) & (k_base + j < NK) & (j <= diag_thresh + i),
                                                    ST_local[j, i] * scale_log2e - L_shared[i],
                                                    -T.infinity(accum_dtype),
                                                )
                                            )
                                            PT_shared[j, i] = T.Cast(ts, p_val)
                                            dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - D_shared[i]))
                                        else:
                                            p_val = T.exp2(
                                                T.if_then_else(
                                                    (q_base + i < NQ) & (k_base + j < NK) & (j <= diag_thresh + i),
                                                    ST_local[j, i] * scale_log2e - LD_shared[i],
                                                    -T.infinity(accum_dtype),
                                                )
                                            )
                                            PT_shared[j, i] = T.Cast(ts, p_val)
                                            dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))
                            elif use_window:
                                for j, i in T.Parallel(BN, BM):
                                    diff = (k_base + j) - (q_base + i)
                                    valid = (diff >= -window_left) & (diff <= window_right)
                                    if not nq_aligned:
                                        valid = valid & (q_base + i < NQ)
                                    if not nk_aligned:
                                        valid = valid & (k_base + j < NK)
                                    if use_tma_ld:
                                        p_val = T.exp2(
                                            T.if_then_else(
                                                valid,
                                                ST_local[j, i] * scale_log2e - L_shared[i],
                                                -T.infinity(accum_dtype),
                                            )
                                        )
                                        PT_shared[j, i] = T.Cast(ts, p_val)
                                        dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - D_shared[i]))
                                    else:
                                        p_val = T.exp2(
                                            T.if_then_else(
                                                valid,
                                                ST_local[j, i] * scale_log2e - LD_shared[i],
                                                -T.infinity(accum_dtype),
                                            )
                                        )
                                        PT_shared[j, i] = T.Cast(ts, p_val)
                                        dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))
                            else:
                                for j, i in T.Parallel(BN, BM):
                                    if use_tma_ld:
                                        p_val = T.exp2(
                                            T.if_then_else(
                                                (q_base + i < NQ) & (k_base + j < NK),
                                                ST_local[j, i] * scale_log2e - L_shared[i],
                                                -T.infinity(accum_dtype),
                                            )
                                        )
                                        PT_shared[j, i] = T.Cast(ts, p_val)
                                        dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - D_shared[i]))
                                    else:
                                        p_val = T.exp2(
                                            T.if_then_else(
                                                (q_base + i < NQ) & (k_base + j < NK),
                                                ST_local[j, i] * scale_log2e - LD_shared[i],
                                                -T.infinity(accum_dtype),
                                            )
                                        )
                                        PT_shared[j, i] = T.Cast(ts, p_val)
                                        dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))
                        else:
                            for j, i in T.Parallel(BN, BM):
                                if use_tma_ld:
                                    p_val = T.exp2(ST_local[j, i] * scale_log2e - L_shared[i])
                                    PT_shared[j, i] = T.Cast(ts, p_val)
                                    dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - D_shared[i]))
                                else:
                                    p_val = T.exp2(ST_local[j, i] * scale_log2e - LD_shared[i])
                                    PT_shared[j, i] = T.Cast(ts, p_val)
                                    dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))
                    else:
                        for j, i in T.Parallel(BN, BM):
                            if use_tma_ld:
                                p_val = T.exp2(ST_local[j, i] * scale_log2e - L_shared[i])
                                PT_shared[j, i] = T.Cast(ts, p_val)
                                dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - D_shared[i]))
                            else:
                                p_val = T.exp2(ST_local[j, i] * scale_log2e - LD_shared[i])
                                PT_shared[j, i] = T.Cast(ts, p_val)
                                dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))

                    # GEMM 3 & 4 back-to-back: dV += PT @ dO, dK += dST @ Q (tcgen05.mma, zero WAR barrier!)
                    T.gemm(
                        PT_shared,
                        dO_shared,
                        dV_tmem,
                        clear_accum=(idx == 0),
                        mbar=mbar_dv[0],
                    )
                    T.gemm(
                        dST_shared,
                        Q_shared,
                        dK_tmem,
                        clear_accum=(idx == 0),
                        mbar=mbar_dk[0],
                    )

            # Epilogue: copy dK then dV sequentially through one register buffer (0 spills)
            T.copy(dK_tmem, dKV_out_local)
            if nk_aligned:
                for j, d in T.Parallel(BN, D):
                    if GS == 1:
                        dK[bz, k_base + j, hk, d] = T.Cast(ts, dKV_out_local[j, d] * scale_f)
                    else:
                        dK[bz, h_idx, k_base + j, d] = dKV_out_local[j, d] * scale_f
            else:
                for j, d in T.Parallel(BN, D):
                    k_idx = k_base + j
                    if k_idx < NK:
                        if GS == 1:
                            dK[bz, k_idx, hk, d] = T.Cast(ts, dKV_out_local[j, d] * scale_f)
                        else:
                            dK[bz, h_idx, k_idx, d] = dKV_out_local[j, d] * scale_f

            T.copy(dV_tmem, dKV_out_local)
            if nk_aligned:
                for j, d in T.Parallel(BN, D):
                    if GS == 1:
                        dV[bz, k_base + j, hk, d] = T.Cast(ts, dKV_out_local[j, d])
                    else:
                        dV[bz, h_idx, k_base + j, d] = dKV_out_local[j, d]
            else:
                for j, d in T.Parallel(BN, D):
                    k_idx = k_base + j
                    if k_idx < NK:
                        if GS == 1:
                            dV[bz, k_idx, hk, d] = T.Cast(ts, dKV_out_local[j, d])
                        else:
                            dV[bz, h_idx, k_idx, d] = dKV_out_local[j, d]

    return flash_attn_bwd_dkv_gqa_sm100_tmem


def make_bwd_zero_pair_prim_func(
    *,
    num_rows: int,
    head_dim: int,
    anchor_dtype,
    threads: int = 256,
):
    """Build a vectorized 2-output float32 zero-init ``@T.prim_func`` for fused ``dK/dV`` atomics.

    Emits both zero-initialized ``(dK_fp32, dV_fp32)`` buffers in a single launch
    so XLA CSE can never alias the two outputs even when ``K`` and ``V`` share
    backing storage.

    Buffer contract (``out_idx=None``):
        ``(Anchor, Out0, Out1)``
    """
    ats = _dtype_str(anchor_dtype)
    M = int(num_rows)
    D = int(head_dim)
    BM = 32
    m_aligned = (M % BM) == 0

    @T.prim_func
    def fa_bwd_zero_pair(
        Anchor: T.Tensor((1,), ats),
        Out0: T.Tensor((M, D), "float32"),
        Out1: T.Tensor((M, D), "float32"),
    ):
        with T.Kernel(T.ceildiv(M, BM), threads=threads) as bx:
            _ref = T.alloc_fragment((1,), ats)
            _ref[0] = Anchor[0]
            if m_aligned:
                for i, d in T.Parallel(BM, D):
                    Out0[bx * BM + i, d] = 0.0
                    Out1[bx * BM + i, d] = 0.0
            else:
                for i, d in T.Parallel(BM, D):
                    row = bx * BM + i
                    if row < M:
                        Out0[row, d] = 0.0
                        Out1[row, d] = 0.0

    return fa_bwd_zero_pair


def make_bwd_scale_cast_dkv_prim_func(
    *,
    num_rows: int,
    head_dim: int,
    softmax_scale: float,
    out_dtype,
    threads: int = 256,
):
    """Build a fused vectorized 2D ``fp32 -> ts`` scale+cast ``@T.prim_func`` for ``dK`` & ``dV``.

    Applies ``softmax_scale`` to ``dK_f32`` and casts ``dV_f32`` directly to
    ``out_dtype`` in a single launch after Q-stationary fused backward atomics.

    Buffer contract (``out_idx=None``):
        ``(dK_f32, dV_f32, dK_out, dV_out)``
    """
    ts = _dtype_str(out_dtype)
    M = int(num_rows)
    D = int(head_dim)
    BM = 32
    m_aligned = (M % BM) == 0
    scale_f = float(softmax_scale)

    @T.prim_func
    def fa_bwd_scale_cast_dkv(
        dK_f32: T.Tensor((M, D), "float32"),
        dV_f32: T.Tensor((M, D), "float32"),
        dK_out: T.Tensor((M, D), ts),
        dV_out: T.Tensor((M, D), ts),
    ):
        with T.Kernel(T.ceildiv(M, BM), threads=threads) as bx:
            if m_aligned:
                for i, d in T.Parallel(BM, D):
                    dK_out[bx * BM + i, d] = T.Cast(ts, dK_f32[bx * BM + i, d] * scale_f)
                    dV_out[bx * BM + i, d] = T.Cast(ts, dV_f32[bx * BM + i, d])
            else:
                for i, d in T.Parallel(BM, D):
                    row = bx * BM + i
                    if row < M:
                        dK_out[row, d] = T.Cast(ts, dK_f32[row, d] * scale_f)
                        dV_out[row, d] = T.Cast(ts, dV_f32[row, d])

    return fa_bwd_scale_cast_dkv


def make_bwd_fused_qstat_dqdkv_d256_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int | None = None,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int = 256,
    block_m: int = 128,
    block_n: int = 64,
    softmax_scale: float,
    causal: bool,
    window: tuple[int, int] | None = None,
    dtype,
    threads: int = 256,
):
    """Build Blackwell SM100 TMEM + ``tcgen05`` Q-stationary Fused 5-GEMM ``dQ+dK+dV`` for ``D = 256``.

    Replaces separate ``dQ`` + ``dK/dV`` launches (7-8 GEMMs) with a single
    Q-stationary 5-GEMM kernel (-28.6% to -37.5% GEMM FLOPs) tailored for GQA
    ``D = 256`` workloads such as Qwen3.5-MoE (``Hq = 16, Hkv = 2, D = 256``):

    - **Stationary Q + dO + L + Delta:** Keeps ``Q0/Q1`` and ``dO0/dO1`` in SMEM
      and ``L_tile``/``D_tile`` in registers across all K-tiles (zero in-loop
      ``L/Delta`` global loads, eliminating the 512 MiB strided ``Q+dO``
      streaming wall of KV-stationary ``D = 256`` backward).
    - **L2-resident K/V + dK/dV:** Streams compact L2-resident ``K/V`` (64 MiB
      at ``S = 32768, Hkv = 2``) and writes ``dV/dK`` partials via 100%
      coalesced 128B fire-and-forget ``T.atomic_add`` (``red.global.add.f32``)
      into L2-resident FP32 buffers with collision-free staggered K-tile order
      ``(k_step + (by - kv_head * G) * 13 + mx) % loop_count`` (38.4 MiB active
      L2 window across all 148 B300 SMs even at ``S = 131072``).
    - **5-GEMM overlap:** Issues ``dQ0, dQ1, dK0^T, dK1^T`` (4 ``tcgen05`` MMAs)
      back-to-back while overlapping ``dV`` coalesced L2 atomics with tensor
      core execution.
    - **SMEM (208 KiB <= 208 KiB, all 2D >= 16 KiB, strict 1024B multiples):**
      ``Q0/Q1 (64) + dO0/dO1 (64) + K0/K1 (32) + V0/V1 (32) + P_dS (16)``.
    - **TMEM (384 cols <= 512, all ``M = 128`` rows, 128-col buffers first):**
      ``dQ0 (128) + dQ1 (128) + S/dV0^T/dK0^T (64) + dP/dV1^T/dK1^T (64)``.
    - **Registers (82 loop fragment regs/thr << 255 at ``__launch_bounds__(256, 1)``):**
      Zero register spills; ``dQ0/dQ1`` drained once in the epilogue.

    Buffer contract (``out_idx=None``, ``input_output_aliases={6: 1, 7: 2}``):
        ``(Q, K, V, dO, L, Delta, dK_in, dV_in, dQ, dK_out, dV_out)``
    """
    ts = _dtype_str(dtype)
    accum_dtype = "float32"
    B, H, NQ, NK, D = int(batch), int(num_heads), int(seq_len_q), int(seq_len_k), int(head_dim)
    HK = H if num_kv_heads is None else int(num_kv_heads)
    if H % HK != 0:
        raise ValueError(f"num_kv_heads ({HK}) must divide num_heads ({H}).")
    G = H // HK
    BM, BN = int(block_m), int(block_n)
    THR = int(threads)
    _validate_sm100_tmem_args(
        ts=ts,
        head_dim=D,
        tmem_rows=BM,
        inner_tile=BN,
        threads=THR,
        kernel_name="flash_attn_bwd_fused_qstat_dqdkv_d256_sm100_tmem",
    )
    if D != 256 or BM != 128 or BN != 64 or THR != 256:
        raise ValueError(
            "flash_attn_bwd_fused_qstat_dqdkv_d256_sm100_tmem requires head_dim=256, "
            f"block_m=128, block_n=64, threads=256, got D={D}, BM={BM}, BN={BN}, THR={THR}."
        )
    D0 = 128

    num_q_blocks = (NQ + BM - 1) // BM
    log2e = 1.4426950408889634
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * log2e
    causal_offset = NK - NQ
    use_window = window is not None
    window_left = int(window[0]) if use_window else 0
    window_right = int(window[1]) if use_window else 0
    nq_aligned = (NQ % BM) == 0
    nk_aligned = (NK % BN) == 0
    reverse_q = bool(causal and not use_window)
    has_any_mask = bool(causal or use_window or (not nq_aligned) or (not nk_aligned))
    can_be_empty = bool(use_window or (causal and NK < NQ))

    @T.prim_func
    def flash_attn_bwd_fused_qstat_dqdkv_d256_sm100_tmem(
        Q: T.Tensor((B, NQ, H, D), ts),
        K: T.Tensor((B, NK, HK, D), ts),
        V: T.Tensor((B, NK, HK, D), ts),
        dO: T.Tensor((B, NQ, H, D), ts),
        L: T.Tensor((B, H, NQ), accum_dtype),
        Delta: T.Tensor((B, H, NQ), accum_dtype),
        dK_in: T.Tensor((B, NK, HK, D), accum_dtype),
        dV_in: T.Tensor((B, NK, HK, D), accum_dtype),
        dQ: T.Tensor((B, NQ, H, D), ts),
        dK_out: T.Tensor((B, NK, HK, D), accum_dtype),
        dV_out: T.Tensor((B, NK, HK, D), accum_dtype),
    ):
        # KV-head-outer scheduling keeps all 148 B300 SMs on 1 KV head at a time
        # (100.6 MiB K+V+dK_f32+dV_f32 < 128 MiB L2 vs 201.3 MiB L2 thrashing!).
        with T.Kernel(G * num_q_blocks, HK, B, threads=THR) as (gx_raw, kv_head, bz):
            if G == 1:
                mx_raw = gx_raw
                g_local = 0
                by = kv_head
            else:
                mx_raw = gx_raw // G
                g_local = gx_raw - mx_raw * G
                by = kv_head * G + g_local
            if reverse_q:
                mx = num_q_blocks - 1 - mx_raw
            else:
                mx = mx_raw
            q_base = mx * BM

            # 2D SMEM tiles only (all >= 16 KiB, strict 1024B multiples; merged live SMEM 192 KiB <= 208 KiB
            # since P_shared + dS_shared (32 KiB) have disjoint liveness from V0_shared + V1_shared (32 KiB)).
            Q0_shared = T.alloc_shared((BM, D0), ts)
            Q1_shared = T.alloc_shared((BM, D0), ts)
            dO0_shared = T.alloc_shared((BM, D0), ts)
            dO1_shared = T.alloc_shared((BM, D0), ts)
            K0_shared = T.alloc_shared((BN, D0), ts)
            K1_shared = T.alloc_shared((BN, D0), ts)
            V0_shared = T.alloc_shared((BN, D0), ts)
            V1_shared = T.alloc_shared((BN, D0), ts)
            P_shared = T.alloc_shared((BM, BN), ts)
            dS_shared = T.alloc_shared((BM, BN), ts)

            # Blackwell 128-row TMEM accumulators (128-col first; 384 cols <= 512)
            # S_tmem & dP_tmem are reused across S/dP, dV0^T/dV1^T, and dK0^T/dK1^T.
            dQ0_tmem = T.alloc_tmem((BM, D0), accum_dtype)
            dQ1_tmem = T.alloc_tmem((BM, D0), accum_dtype)
            S_tmem = T.alloc_tmem((BM, BN), accum_dtype)
            dP_tmem = T.alloc_tmem((BM, BN), accum_dtype)

            mbar_s0 = T.alloc_barrier(1)
            mbar_s1 = T.alloc_barrier(1)
            mbar_dp0 = T.alloc_barrier(1)
            mbar_dp1 = T.alloc_barrier(1)
            mbar_dv0 = T.alloc_barrier(1)
            mbar_dv1 = T.alloc_barrier(1)
            mbar_dq0 = T.alloc_barrier(1)
            mbar_dq1 = T.alloc_barrier(1)
            mbar_dk0 = T.alloc_barrier(1)
            mbar_dk1 = T.alloc_barrier(1)
            p_s0 = T.alloc_var("int32")
            p_s0 = 0
            p_s1 = T.alloc_var("int32")
            p_s1 = 0
            p_dp0 = T.alloc_var("int32")
            p_dp0 = 0
            p_dp1 = T.alloc_var("int32")
            p_dp1 = 0
            p_dv0 = T.alloc_var("int32")
            p_dv0 = 0
            p_dv1 = T.alloc_var("int32")
            p_dv1 = 0
            p_dq0 = T.alloc_var("int32")
            p_dq0 = 0
            p_dq1 = T.alloc_var("int32")
            p_dq1 = 0
            p_dk0 = T.alloc_var("int32")
            p_dk0 = 0
            p_dk1 = T.alloc_var("int32")
            p_dk1 = 0

            # Register fragments: 66 regs/thr in loop, 64 regs/thr in epilogue -> zero spills
            L_tile = T.alloc_fragment((BM,), accum_dtype)
            D_tile = T.alloc_fragment((BM,), accum_dtype)
            S_local = T.alloc_fragment((BM, BN), accum_dtype)
            dP_local = T.alloc_fragment((BM, BN), accum_dtype)
            dQ_local = T.alloc_fragment((BM, D0), accum_dtype)

            if nq_aligned:
                T.copy(Q[bz, q_base : q_base + BM, by, 0:D0], Q0_shared)
                T.copy(Q[bz, q_base : q_base + BM, by, D0:D], Q1_shared)
                T.copy(dO[bz, q_base : q_base + BM, by, 0:D0], dO0_shared)
                T.copy(dO[bz, q_base : q_base + BM, by, D0:D], dO1_shared)
            else:
                for i, d in T.Parallel(BM, D0):
                    qi = q_base + i
                    if qi < NQ:
                        Q0_shared[i, d] = Q[bz, qi, by, d]
                        Q1_shared[i, d] = Q[bz, qi, by, D0 + d]
                        dO0_shared[i, d] = dO[bz, qi, by, d]
                        dO1_shared[i, d] = dO[bz, qi, by, D0 + d]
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

            if use_window:
                k_lo = T.max(0, q_base - window_left)
                k_hi_w = T.min(NK, q_base + BM + window_right)
            else:
                k_lo = 0
                k_hi_w = NK
            if causal:
                k_hi = T.min(k_hi_w, q_base + BM + causal_offset)
            else:
                k_hi = k_hi_w

            if can_be_empty:
                has_k_range = k_hi > k_lo
                k_tile_start = T.if_then_else(has_k_range, k_lo // BN, 0)
                k_tile_end = T.if_then_else(has_k_range, T.ceildiv(T.max(1, k_hi), BN), 1)
                loop_count = T.max(1, k_tile_end - k_tile_start)
            else:
                k_tile_start = 0
                loop_count = T.max(1, T.ceildiv(k_hi, BN))

            for k_step in T.serial(loop_count):
                # Collision-free L2-local traversal across all 148 concurrent SMs
                # (stride 37 is coprime to 2 and > 2*18 concurrent Q-blocks, eliminating atomic hotspots).
                if causal:
                    if G == 1:
                        k_step_s = loop_count - 1 - k_step
                    else:
                        k_step_s = (loop_count - 1 - k_step + g_local * 37) % loop_count
                else:
                    if G == 1:
                        k_step_s = (k_step + mx) % loop_count
                    else:
                        k_step_s = (k_step + g_local * 37 + mx) % loop_count
                if use_window:
                    k_base = (k_tile_start + k_step_s) * BN
                else:
                    k_base = k_step_s * BN

                if nk_aligned:
                    T.copy(K[bz, k_base : k_base + BN, kv_head, 0:D0], K0_shared)
                    T.copy(K[bz, k_base : k_base + BN, kv_head, D0:D], K1_shared)
                    T.copy(V[bz, k_base : k_base + BN, kv_head, 0:D0], V0_shared)
                    T.copy(V[bz, k_base : k_base + BN, kv_head, D0:D], V1_shared)
                else:
                    for j, d in T.Parallel(BN, D0):
                        kj = k_base + j
                        if kj < NK:
                            K0_shared[j, d] = K[bz, kj, kv_head, d]
                            K1_shared[j, d] = K[bz, kj, kv_head, D0 + d]
                            V0_shared[j, d] = V[bz, kj, kv_head, d]
                            V1_shared[j, d] = V[bz, kj, kv_head, D0 + d]
                        else:
                            K0_shared[j, d] = T.Cast(ts, 0.0)
                            K1_shared[j, d] = T.Cast(ts, 0.0)
                            V0_shared[j, d] = T.Cast(ts, 0.0)
                            V1_shared[j, d] = T.Cast(ts, 0.0)
                T.sync_threads()

                # GEMM 1 & 2 back-to-back: S = Q0@K0^T + Q1@K1^T, dP = dO0@V0^T + dO1@V1^T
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
                T.copy(dP_tmem, dP_local)
                T.sync_threads()

                if causal:
                    diag_thresh = q_base + causal_offset - k_base

                if has_any_mask:
                    if causal and use_window:
                        needs_mask = (
                            (k_hi <= k_lo)
                            | (k_base + BN > q_base + causal_offset + 1)
                            | (k_base < q_base + BM - 1 - window_left)
                            | (k_base + BN > q_base + window_right + 1)
                        )
                        if not nq_aligned:
                            needs_mask = needs_mask | (q_base + BM > NQ)
                        if not nk_aligned:
                            needs_mask = needs_mask | (k_base + BN > NK)
                    elif causal:
                        needs_mask = k_base + BN > q_base + causal_offset + 1
                        if can_be_empty:
                            needs_mask = needs_mask | (k_hi <= k_lo)
                        if not nq_aligned:
                            needs_mask = needs_mask | (q_base + BM > NQ)
                        if not nk_aligned:
                            needs_mask = needs_mask | (k_base + BN > NK)
                    elif use_window:
                        needs_mask = (
                            (k_hi <= k_lo)
                            | (k_base < q_base + BM - 1 - window_left)
                            | (k_base + BN > q_base + window_right + 1)
                        )
                        if not nq_aligned:
                            needs_mask = needs_mask | (q_base + BM > NQ)
                        if not nk_aligned:
                            needs_mask = needs_mask | (k_base + BN > NK)
                    elif not nq_aligned and not nk_aligned:
                        needs_mask = (q_base + BM > NQ) | (k_base + BN > NK)
                    elif not nq_aligned:
                        needs_mask = q_base + BM > NQ
                    else:
                        needs_mask = k_base + BN > NK

                    if needs_mask:
                        if causal and use_window:
                            for i, j in T.Parallel(BM, BN):
                                diff = (k_base + j) - (q_base + i)
                                valid = (
                                    has_k_range
                                    & (j <= diag_thresh + i)
                                    & (diff >= -window_left)
                                    & (diff <= window_right)
                                )
                                if not nq_aligned:
                                    valid = valid & (q_base + i < NQ)
                                if not nk_aligned:
                                    valid = valid & (k_base + j < NK)
                                p_val = T.exp2(
                                    T.if_then_else(
                                        valid,
                                        S_local[i, j] * scale_log2e - L_tile[i],
                                        -T.infinity(accum_dtype),
                                    )
                                )
                                S_local[i, j] = p_val
                                dP_local[i, j] = p_val * (dP_local[i, j] - D_tile[i])
                        elif causal:
                            for i, j in T.Parallel(BM, BN):
                                valid = j <= diag_thresh + i
                                if can_be_empty:
                                    valid = valid & has_k_range
                                if not nq_aligned:
                                    valid = valid & (q_base + i < NQ)
                                if not nk_aligned:
                                    valid = valid & (k_base + j < NK)
                                p_val = T.exp2(
                                    T.if_then_else(
                                        valid,
                                        S_local[i, j] * scale_log2e - L_tile[i],
                                        -T.infinity(accum_dtype),
                                    )
                                )
                                S_local[i, j] = p_val
                                dP_local[i, j] = p_val * (dP_local[i, j] - D_tile[i])
                        elif use_window:
                            for i, j in T.Parallel(BM, BN):
                                diff = (k_base + j) - (q_base + i)
                                valid = has_k_range & (diff >= -window_left) & (diff <= window_right)
                                if not nq_aligned:
                                    valid = valid & (q_base + i < NQ)
                                if not nk_aligned:
                                    valid = valid & (k_base + j < NK)
                                p_val = T.exp2(
                                    T.if_then_else(
                                        valid,
                                        S_local[i, j] * scale_log2e - L_tile[i],
                                        -T.infinity(accum_dtype),
                                    )
                                )
                                S_local[i, j] = p_val
                                dP_local[i, j] = p_val * (dP_local[i, j] - D_tile[i])
                        else:
                            for i, j in T.Parallel(BM, BN):
                                p_val = T.exp2(
                                    T.if_then_else(
                                        (q_base + i < NQ) & (k_base + j < NK),
                                        S_local[i, j] * scale_log2e - L_tile[i],
                                        -T.infinity(accum_dtype),
                                    )
                                )
                                S_local[i, j] = p_val
                                dP_local[i, j] = p_val * (dP_local[i, j] - D_tile[i])
                    else:
                        for i, j in T.Parallel(BM, BN):
                            p_val = T.exp2(S_local[i, j] * scale_log2e - L_tile[i])
                            S_local[i, j] = p_val
                            dP_local[i, j] = p_val * (dP_local[i, j] - D_tile[i])

                    for i, j in T.Parallel(BM, BN):
                        P_shared[i, j] = T.Cast(ts, S_local[i, j])
                        dS_shared[i, j] = T.Cast(ts, dP_local[i, j])
                else:
                    for i, j in T.Parallel(BM, BN):
                        p_val = T.exp2(S_local[i, j] * scale_log2e - L_tile[i])
                        P_shared[i, j] = T.Cast(ts, p_val)
                        dS_shared[i, j] = T.Cast(ts, p_val * (dP_local[i, j] - D_tile[i]))
                T.sync_threads()

                # Unbroken 4-GEMM burst: dV0^T/dV1^T -> S_tmem/dP_tmem AND dQ0/dQ1 -> dQ0_tmem/dQ1_tmem!
                T.tcgen05_gemm(dO0_shared, P_shared, S_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dv0[0])
                T.tcgen05_gemm(dO1_shared, P_shared, dP_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dv1[0])
                T.tcgen05_gemm(dS_shared, K0_shared, dQ0_tmem, clear_accum=(k_step == 0), mbar=mbar_dq0[0])
                T.tcgen05_gemm(dS_shared, K1_shared, dQ1_tmem, clear_accum=(k_step == 0), mbar=mbar_dq1[0])

                # Drain dV0/dV1 while dQ0/dQ1 execute on tensor cores, then immediately launch dK0^T/dK1^T
                T.mbarrier_wait_parity(mbar_dv0[0], p_dv0)
                p_dv0 = p_dv0 ^ 1
                T.copy(S_tmem, S_local)
                T.mbarrier_wait_parity(mbar_dv1[0], p_dv1)
                p_dv1 = p_dv1 ^ 1
                T.copy(dP_tmem, dP_local)
                T.sync_threads()

                T.tcgen05_gemm(Q0_shared, dS_shared, S_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dk0[0])
                T.tcgen05_gemm(Q1_shared, dS_shared, dP_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dk1[0])

                # Overlap coalesced 128B dV L2 atomics with dQ0/dQ1/dK0/dK1 tensor-core execution
                if nk_aligned:
                    for d, j in T.Parallel(D0, BN):
                        T.atomic_add(dV_out[bz, k_base + j, kv_head, d], S_local[d, j])
                        T.atomic_add(dV_out[bz, k_base + j, kv_head, D0 + d], dP_local[d, j])
                else:
                    for d, j in T.Parallel(D0, BN):
                        kj = k_base + j
                        if kj < NK:
                            T.atomic_add(dV_out[bz, kj, kv_head, d], S_local[d, j])
                            T.atomic_add(dV_out[bz, kj, kv_head, D0 + d], dP_local[d, j])

                T.mbarrier_wait_parity(mbar_dq0[0], p_dq0)
                p_dq0 = p_dq0 ^ 1
                T.mbarrier_wait_parity(mbar_dq1[0], p_dq1)
                p_dq1 = p_dq1 ^ 1
                T.mbarrier_wait_parity(mbar_dk0[0], p_dk0)
                p_dk0 = p_dk0 ^ 1
                T.copy(S_tmem, S_local)
                T.mbarrier_wait_parity(mbar_dk1[0], p_dk1)
                p_dk1 = p_dk1 ^ 1
                T.copy(dP_tmem, dP_local)
                T.sync_threads()

                # Coalesced 128B fire-and-forget dK L2 atomics (overlaps with next iter's K/V load)
                if nk_aligned:
                    for d, j in T.Parallel(D0, BN):
                        T.atomic_add(dK_out[bz, k_base + j, kv_head, d], S_local[d, j])
                        T.atomic_add(dK_out[bz, k_base + j, kv_head, D0 + d], dP_local[d, j])
                else:
                    for d, j in T.Parallel(D0, BN):
                        kj = k_base + j
                        if kj < NK:
                            T.atomic_add(dK_out[bz, kj, kv_head, d], S_local[d, j])
                            T.atomic_add(dK_out[bz, kj, kv_head, D0 + d], dP_local[d, j])

            # Epilogue: drain persistent dQ0_tmem & dQ1_tmem sequentially through one fragment (0 spills)
            T.copy(dQ0_tmem, dQ_local)
            if nq_aligned:
                for i, d in T.Parallel(BM, D0):
                    dQ[bz, q_base + i, by, d] = T.Cast(ts, dQ_local[i, d] * scale_f)
            else:
                for i, d in T.Parallel(BM, D0):
                    q_idx = q_base + i
                    if q_idx < NQ:
                        dQ[bz, q_idx, by, d] = T.Cast(ts, dQ_local[i, d] * scale_f)

            T.copy(dQ1_tmem, dQ_local)
            if nq_aligned:
                for i, d in T.Parallel(BM, D0):
                    dQ[bz, q_base + i, by, D0 + d] = T.Cast(ts, dQ_local[i, d] * scale_f)
            else:
                for i, d in T.Parallel(BM, D0):
                    q_idx = q_base + i
                    if q_idx < NQ:
                        dQ[bz, q_idx, by, D0 + d] = T.Cast(ts, dQ_local[i, d] * scale_f)

    return flash_attn_bwd_fused_qstat_dqdkv_d256_sm100_tmem


def make_bwd_zero_dq_prim_func(
    *,
    num_rows: int,
    head_dim: int,
    anchor_dtype,
    threads: int = 256,
):
    """Build a vectorized 2D float32 zero-init ``@T.prim_func`` for fused ``dQ`` atomics.

    Anchored on a 1-element device slice of ``Q`` so XLA places the allocated
    zero buffer on the exact caller GPU without JAX-side ``jnp.zeros``.

    Buffer contract (``out_idx=None``):
        ``(Anchor, Out)``
    """
    ats = _dtype_str(anchor_dtype)
    M = int(num_rows)
    D = int(head_dim)
    BM = 32
    m_aligned = (M % BM) == 0

    @T.prim_func
    def fa_bwd_zero_dq(
        Anchor: T.Tensor((1,), ats),
        Out: T.Tensor((M, D), "float32"),
    ):
        with T.Kernel(T.ceildiv(M, BM), threads=threads) as bx:
            _ref = T.alloc_fragment((1,), ats)
            _ref[0] = Anchor[0]
            if m_aligned:
                for i, d in T.Parallel(BM, D):
                    Out[bx * BM + i, d] = 0.0
            else:
                for i, d in T.Parallel(BM, D):
                    row = bx * BM + i
                    if row < M:
                        Out[row, d] = 0.0

    return fa_bwd_zero_dq


def make_bwd_scale_cast_dq_prim_func(
    *,
    num_rows: int,
    head_dim: int,
    softmax_scale: float,
    out_dtype,
    threads: int = 256,
):
    """Build a vectorized 2D ``fp32 -> ts`` scale+cast ``@T.prim_func`` for fused ``dQ``.

    Applies ``softmax_scale`` once after all KV blocks finish accumulating into
    ``dQ_fp32``, saving ``NK // BN`` redundant per-block multiplications and
    preserving FP32 accumulation precision.

    Buffer contract (``out_idx=None``):
        ``(dQ_f32, dQ_out)``
    """
    ts = _dtype_str(out_dtype)
    M = int(num_rows)
    D = int(head_dim)
    BM = 32
    m_aligned = (M % BM) == 0
    scale_f = float(softmax_scale)

    @T.prim_func
    def fa_bwd_scale_cast_dq(
        dQ_f32: T.Tensor((M, D), "float32"),
        dQ_out: T.Tensor((M, D), ts),
    ):
        with T.Kernel(T.ceildiv(M, BM), threads=threads) as bx:
            if m_aligned:
                for i, d in T.Parallel(BM, D):
                    dQ_out[bx * BM + i, d] = T.Cast(ts, dQ_f32[bx * BM + i, d] * scale_f)
            else:
                for i, d in T.Parallel(BM, D):
                    row = bx * BM + i
                    if row < M:
                        dQ_out[row, d] = T.Cast(ts, dQ_f32[row, d] * scale_f)

    return fa_bwd_scale_cast_dq


def make_bwd_fused_dqdkv_gqa_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int | None = None,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int = 128,
    block_m: int = 64,
    block_n: int = 128,
    softmax_scale: float,
    causal: bool,
    window: tuple[int, int] | None = None,
    dtype,
    num_stages: int = 2,
    threads: int = 256,
    g_splits: int = 1,
):
    """Build Blackwell SM100 TMEM + ``tcgen05`` Fused 5-GEMM GQA ``dQ+dKV`` ``@T.prim_func``.

    Eliminates the separate ``dQ`` backward launch (cutting total backward GEMM
    FLOPs from 7 GEMMs down to the optimal 5 GEMMs, -28.6% FLOPs) while keeping
    ``K_shared`` and ``V_shared`` resident across all ``G_sub`` query heads in
    the KV group (16x KV HBM reuse on 32:2 GQA).

    Architecture (``D=128, BN=128, BM=64, stages=2, threads=256``):
        - **SMEM (161 KiB <= 208 KiB):** ``K (32) + V (32) + 2*(Q 16 + dO 16)
          + PT (16) + dST (16) + 1D TMA L/Delta (1)``. Every 2D buffer is
          >= 16 KiB and 1024B-aligned; 1D ``L/Delta`` allocated last at exact
          1024B.
        - **TMEM (448 cols <= 512, all ``M=128`` rows, 128-col buffers first):**
          ``dK_tmem (128, 128)`` + ``dV_tmem (128, 128)`` + ``ST_tmem (128, 64)``
          + ``dPT_tmem (128, 64)`` + ``dQT_tmem (128, 64)``.
        - **5-GEMM overlap:** GEMM 5 (``dQT = K^T @ dST``, ``transpose_A=True``)
          launches BEFORE GEMM 3 (``dV += PT @ dO``) and GEMM 4 (``dK += dST @ Q``)
          so ``T.copy(dQT_tmem, ST_local)`` and coalesced 128-byte
          ``T.atomic_add`` into FP32 ``dQ_out`` overlap with ``dV`` and ``dK``
          tensor-core execution. Because SM100 ``tcgen05.ld`` assigns contiguous
          rows ``d = (warp % 4) * 32 + lane`` to each warp, direct
          ``T.Parallel(D, BM)`` atomics into BSHD ``dQ_out[bz, q_base + i, by, d]``
          achieve 100% coalesced 128B cache-line transactions with zero SMEM
          staging and only 64 peak loop fragment regs/thr (0 spills under
          ``__launch_bounds__(384, 1)``).
        - **Double-staggered traversal:** Shifts both query head
          ``(g_local + kx) % G_sub`` and query block ``(q_step + kx * 7) % num_q``
          by ``kx`` so all 148 concurrent SMs hit disjoint ``dQ_out`` slices
          with zero L2 atomic hotspots.

    Buffer contract (``out_idx=None``, ``input_output_aliases={6: 0}``):
        ``(Q, K, V, dO, L, Delta, dQ_in, dQ_out, dK, dV)``
    """
    ts = _dtype_str(dtype)
    accum_dtype = "float32"
    B, H, NQ, NK, D = int(batch), int(num_heads), int(seq_len_q), int(seq_len_k), int(head_dim)
    HK = H if num_kv_heads is None else int(num_kv_heads)
    if H % HK != 0:
        raise ValueError(f"num_kv_heads ({HK}) must divide num_heads ({H}).")
    G = H // HK
    GS = int(g_splits)
    if G % GS != 0:
        raise ValueError(f"g_splits ({GS}) must divide gqa_ratio ({G}).")
    G_sub = G // GS
    H_grid = HK * GS
    BM, BN = int(block_m), int(block_n)
    THR = int(threads)
    if ts not in ("float16", "bfloat16"):
        raise ValueError(f"flash_attn_bwd_fused_dqdkv_gqa_sm100_tmem supports fp16/bf16 only, got {ts!r}.")
    if D != 128 or BM != 64 or BN != 128 or THR != 256:
        raise ValueError(
            "flash_attn_bwd_fused_dqdkv_gqa_sm100_tmem requires head_dim=128, block_m=64, "
            f"block_n=128, threads=256, got D={D}, BM={BM}, BN={BN}, THR={THR}."
        )

    num_k_blocks = (NK + BN - 1) // BN
    num_q_blocks = (NQ + BM - 1) // BM
    log2e = 1.4426950408889634
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * log2e
    causal_offset = NK - NQ
    use_window = window is not None
    window_left = int(window[0]) if use_window else 0
    window_right = int(window[1]) if use_window else 0
    nq_aligned = (NQ % BM) == 0
    nk_aligned = (NK % BN) == 0
    has_any_mask = bool(causal or use_window or (not nq_aligned) or (not nk_aligned))
    out_shape = (B, NK, HK, D) if GS == 1 else (B, H_grid, NK, D)
    out_ts = ts if GS == 1 else accum_dtype

    max_total_iters = num_q_blocks * G_sub
    single_iter = max_total_iters == 1
    if single_iter:
        pipe_stages = 1
    else:
        if causal or use_window:
            min_q_active = 2 if (not use_window and NQ >= NK and nq_aligned and nk_aligned and BN >= 2 * BM) else 1
            min_active_iters = min_q_active * G_sub
        else:
            min_active_iters = max_total_iters
        pipe_stages = max(1, min(int(num_stages), min_active_iters + 1, max_total_iters))
    use_tma_ld = (not single_iter) and ((NQ % 4) == 0) and (((pipe_stages * BM * 8) % 1024) == 0)

    @T.prim_func
    def flash_attn_bwd_fused_dqdkv_gqa_sm100_tmem(
        Q: T.Tensor((B, NQ, H, D), ts),
        K: T.Tensor((B, NK, HK, D), ts),
        V: T.Tensor((B, NK, HK, D), ts),
        dO: T.Tensor((B, NQ, H, D), ts),
        L: T.Tensor((B, H, NQ), accum_dtype),
        Delta: T.Tensor((B, H, NQ), accum_dtype),
        dQ_in: T.Tensor((B, NQ, H, D), accum_dtype),
        dQ_out: T.Tensor((B, NQ, H, D), accum_dtype),
        dK: T.Tensor(out_shape, out_ts),
        dV: T.Tensor(out_shape, out_ts),
    ):
        with T.Kernel(H_grid, num_k_blocks, B, threads=THR) as (h_idx, kx, bz):
            T.use_swizzle(panel_size=16)
            if GS == 1:
                hk = h_idx
                g_base = hk * G
            else:
                hk = h_idx // GS
                gs = h_idx - hk * GS
                g_base = hk * G + gs * G_sub

            k_base = kx * BN
            k_limit = T.min(NK, k_base + BN)

            # 2D SMEM tiles first (all >= 16 KiB, strict 1024B multiples); 1D L/Delta last (total 161 KiB <= 208 KiB)
            K_shared = T.alloc_shared((BN, D), ts)
            V_shared = T.alloc_shared((BN, D), ts)
            Q_shared = T.alloc_shared((BM, D), ts)
            dO_shared = T.alloc_shared((BM, D), ts)
            PT_shared = T.alloc_shared((BN, BM), ts)
            dST_shared = T.alloc_shared((BN, BM), ts)
            if use_tma_ld:
                L_shared = T.alloc_shared((BM,), accum_dtype)
                D_shared = T.alloc_shared((BM,), accum_dtype)
            else:
                LD_shared = T.alloc_shared((256,), accum_dtype)

            # Blackwell 128-row TMEM accumulators (128-col buffers first; 448 cols <= 512)
            dK_tmem = T.alloc_tmem((BN, D), accum_dtype)
            dV_tmem = T.alloc_tmem((BN, D), accum_dtype)
            ST_tmem = T.alloc_tmem((BN, BM), accum_dtype)
            dPT_tmem = T.alloc_tmem((BN, BM), accum_dtype)
            dQT_tmem = T.alloc_tmem((D, BM), accum_dtype)
            mbar_s = T.alloc_barrier(1)
            mbar_dp = T.alloc_barrier(1)
            mbar_dq = T.alloc_barrier(1)
            mbar_dv = T.alloc_barrier(1)
            mbar_dk = T.alloc_barrier(1)

            # Register fragments: ST_local (128, 64) is reused to drain dQT_tmem (128, 64)
            # -> 64 fragment regs/thr in loop (0 spills under __launch_bounds__(384, 1)).
            ST_local = T.alloc_fragment((BN, BM), accum_dtype)
            dPT_local = T.alloc_fragment((BN, BM), accum_dtype)
            dKV_out_local = T.alloc_fragment((BN, D), accum_dtype)

            T.copy(K[bz, k_base : k_base + BN, hk, :], K_shared)
            T.copy(V[bz, k_base : k_base + BN, hk, :], V_shared)

            if single_iter:
                T.copy(Q[bz, 0:BM, g_base, :], Q_shared)
                T.copy(dO[bz, 0:BM, g_base, :], dO_shared)
                for i in T.Parallel(BM):
                    qi_c = T.min(i, NQ - 1)
                    LD_shared[i] = T.if_then_else(i < NQ, L[bz, g_base, qi_c], 0.0)
                    LD_shared[128 + i] = T.if_then_else(i < NQ, Delta[bz, g_base, qi_c], 0.0)

                T.gemm(K_shared, Q_shared, ST_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s[0])
                T.gemm(V_shared, dO_shared, dPT_tmem, transpose_B=True, clear_accum=True, mbar=mbar_dp[0])
                T.copy(ST_tmem, ST_local)
                T.copy(dPT_tmem, dPT_local)

                if causal and use_window:
                    for j, i in T.Parallel(BN, BM):
                        diff = (k_base + j) - i
                        valid = (j <= causal_offset - k_base + i) & (diff >= -window_left) & (diff <= window_right)
                        if not nq_aligned:
                            valid = valid & (i < NQ)
                        if not nk_aligned:
                            valid = valid & (k_base + j < NK)
                        p_val = T.exp2(
                            T.if_then_else(valid, ST_local[j, i] * scale_log2e - LD_shared[i], -T.infinity(accum_dtype))
                        )
                        PT_shared[j, i] = T.Cast(ts, p_val)
                        dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))
                elif causal:
                    if nq_aligned and nk_aligned:
                        for j, i in T.Parallel(BN, BM):
                            p_val = T.exp2(
                                T.if_then_else(
                                    j <= causal_offset - k_base + i,
                                    ST_local[j, i] * scale_log2e - LD_shared[i],
                                    -T.infinity(accum_dtype),
                                )
                            )
                            PT_shared[j, i] = T.Cast(ts, p_val)
                            dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))
                    else:
                        for j, i in T.Parallel(BN, BM):
                            p_val = T.exp2(
                                T.if_then_else(
                                    (i < NQ) & (k_base + j < NK) & (j <= causal_offset - k_base + i),
                                    ST_local[j, i] * scale_log2e - LD_shared[i],
                                    -T.infinity(accum_dtype),
                                )
                            )
                            PT_shared[j, i] = T.Cast(ts, p_val)
                            dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))
                elif use_window:
                    for j, i in T.Parallel(BN, BM):
                        diff = (k_base + j) - i
                        valid = (diff >= -window_left) & (diff <= window_right)
                        if not nq_aligned:
                            valid = valid & (i < NQ)
                        if not nk_aligned:
                            valid = valid & (k_base + j < NK)
                        p_val = T.exp2(
                            T.if_then_else(valid, ST_local[j, i] * scale_log2e - LD_shared[i], -T.infinity(accum_dtype))
                        )
                        PT_shared[j, i] = T.Cast(ts, p_val)
                        dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))
                elif nq_aligned and nk_aligned:
                    for j, i in T.Parallel(BN, BM):
                        p_val = T.exp2(ST_local[j, i] * scale_log2e - LD_shared[i])
                        PT_shared[j, i] = T.Cast(ts, p_val)
                        dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))
                else:
                    for j, i in T.Parallel(BN, BM):
                        p_val = T.exp2(
                            T.if_then_else(
                                (i < NQ) & (k_base + j < NK),
                                ST_local[j, i] * scale_log2e - LD_shared[i],
                                -T.infinity(accum_dtype),
                            )
                        )
                        PT_shared[j, i] = T.Cast(ts, p_val)
                        dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))

                T.gemm(K_shared, dST_shared, dQT_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dq[0])
                T.gemm(PT_shared, dO_shared, dV_tmem, clear_accum=True, mbar=mbar_dv[0])
                T.gemm(dST_shared, Q_shared, dK_tmem, clear_accum=True, mbar=mbar_dk[0])
                T.copy(dQT_tmem, ST_local)
                if nq_aligned:
                    for d, i in T.Parallel(D, BM):
                        T.atomic_add(dQ_out[bz, i, g_base, d], ST_local[d, i])
                else:
                    for d, i in T.Parallel(D, BM):
                        if i < NQ:
                            T.atomic_add(dQ_out[bz, i, g_base, d], ST_local[d, i])
            else:
                if use_window:
                    if causal:
                        q_lo = T.max(0, T.max(k_base - causal_offset, k_base - window_right))
                    else:
                        q_lo = T.max(0, k_base - window_right)
                    q_hi = T.min(NQ, k_limit + window_left)
                    has_q_range = q_hi > q_lo
                    q_start = T.if_then_else(has_q_range, T.min(num_q_blocks - 1, q_lo // BM), 0)
                    q_end = T.if_then_else(has_q_range, T.min(num_q_blocks, T.ceildiv(T.max(1, q_hi), BM)), 1)
                    num_q = T.max(1, q_end - q_start)
                else:
                    if causal:
                        q_start = T.min(num_q_blocks - 1, T.max(0, k_base - causal_offset) // BM)
                    else:
                        q_start = 0
                    q_end = num_q_blocks
                    num_q = q_end - q_start

                # Top-level T.Pipelined (num_q * G_sub >= 1 guaranteed): Blackwell
                # ProducerConsumerWarpSpecialized + hardware TMA + tcgen05.mma.
                for idx in T.Pipelined(num_q * G_sub, num_stages=pipe_stages):
                    if G_sub == 1:
                        by = g_base
                        m_iter = q_start + ((idx + kx) % num_q)
                    else:
                        q_step = idx // G_sub
                        g_local = idx - q_step * G_sub
                        by = g_base + ((g_local + kx) % G_sub)
                        m_iter = q_start + ((q_step + kx * 7) % num_q)
                    q_base = m_iter * BM

                    T.copy(Q[bz, q_base : q_base + BM, by, :], Q_shared)
                    T.copy(dO[bz, q_base : q_base + BM, by, :], dO_shared)
                    if use_tma_ld:
                        T.copy(L[bz, by, q_base : q_base + BM], L_shared)
                        T.copy(Delta[bz, by, q_base : q_base + BM], D_shared)
                    else:
                        for i in T.Parallel(BM):
                            qi = q_base + i
                            qi_c = T.min(qi, NQ - 1)
                            LD_shared[i] = T.if_then_else(qi < NQ, L[bz, by, qi_c], 0.0)
                            LD_shared[128 + i] = T.if_then_else(qi < NQ, Delta[bz, by, qi_c], 0.0)

                    # GEMM 1 & 2 back-to-back: ST = K @ Q^T -> ST_tmem, dPT = V @ dO^T -> dPT_tmem
                    T.gemm(K_shared, Q_shared, ST_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s[0])
                    T.gemm(V_shared, dO_shared, dPT_tmem, transpose_B=True, clear_accum=True, mbar=mbar_dp[0])
                    T.copy(ST_tmem, ST_local)
                    T.copy(dPT_tmem, dPT_local)

                    if causal:
                        diag_thresh = q_base + causal_offset - k_base

                    if has_any_mask:
                        if causal and use_window:
                            needs_mask = (
                                (q_hi <= q_lo)
                                | (k_base + BN > q_base + causal_offset + 1)
                                | (k_base < q_base + BM - 1 - window_left)
                                | (k_base + BN > q_base + window_right + 1)
                            )
                            if not nq_aligned:
                                needs_mask = needs_mask | (q_base + BM > NQ)
                            if not nk_aligned:
                                needs_mask = needs_mask | (k_base + BN > NK)
                        elif causal:
                            needs_mask = k_base + BN > q_base + causal_offset + 1
                            if not nq_aligned:
                                needs_mask = needs_mask | (q_base + BM > NQ)
                            if not nk_aligned:
                                needs_mask = needs_mask | (k_base + BN > NK)
                        elif use_window:
                            needs_mask = (
                                (q_hi <= q_lo)
                                | (k_base < q_base + BM - 1 - window_left)
                                | (k_base + BN > q_base + window_right + 1)
                            )
                            if not nq_aligned:
                                needs_mask = needs_mask | (q_base + BM > NQ)
                            if not nk_aligned:
                                needs_mask = needs_mask | (k_base + BN > NK)
                        elif not nq_aligned and not nk_aligned:
                            needs_mask = (q_base + BM > NQ) | (k_base + BN > NK)
                        elif not nq_aligned:
                            needs_mask = q_base + BM > NQ
                        else:
                            needs_mask = k_base + BN > NK

                        if needs_mask:
                            if causal and use_window:
                                for j, i in T.Parallel(BN, BM):
                                    diff = (k_base + j) - (q_base + i)
                                    valid = (
                                        has_q_range
                                        & (j <= diag_thresh + i)
                                        & (diff >= -window_left)
                                        & (diff <= window_right)
                                    )
                                    if not nq_aligned:
                                        valid = valid & (q_base + i < NQ)
                                    if not nk_aligned:
                                        valid = valid & (k_base + j < NK)
                                    if use_tma_ld:
                                        lv = L_shared[i]
                                        dv_s = D_shared[i]
                                    else:
                                        lv = LD_shared[i]
                                        dv_s = LD_shared[128 + i]
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            valid, ST_local[j, i] * scale_log2e - lv, -T.infinity(accum_dtype)
                                        )
                                    )
                                    ST_local[j, i] = p_val
                                    dPT_local[j, i] = p_val * (dPT_local[j, i] - dv_s)
                            elif causal:
                                for j, i in T.Parallel(BN, BM):
                                    valid = j <= diag_thresh + i
                                    if not nq_aligned:
                                        valid = valid & (q_base + i < NQ)
                                    if not nk_aligned:
                                        valid = valid & (k_base + j < NK)
                                    if use_tma_ld:
                                        lv = L_shared[i]
                                        dv_s = D_shared[i]
                                    else:
                                        lv = LD_shared[i]
                                        dv_s = LD_shared[128 + i]
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            valid, ST_local[j, i] * scale_log2e - lv, -T.infinity(accum_dtype)
                                        )
                                    )
                                    ST_local[j, i] = p_val
                                    dPT_local[j, i] = p_val * (dPT_local[j, i] - dv_s)
                            elif use_window:
                                for j, i in T.Parallel(BN, BM):
                                    diff = (k_base + j) - (q_base + i)
                                    valid = has_q_range & (diff >= -window_left) & (diff <= window_right)
                                    if not nq_aligned:
                                        valid = valid & (q_base + i < NQ)
                                    if not nk_aligned:
                                        valid = valid & (k_base + j < NK)
                                    if use_tma_ld:
                                        lv = L_shared[i]
                                        dv_s = D_shared[i]
                                    else:
                                        lv = LD_shared[i]
                                        dv_s = LD_shared[128 + i]
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            valid, ST_local[j, i] * scale_log2e - lv, -T.infinity(accum_dtype)
                                        )
                                    )
                                    ST_local[j, i] = p_val
                                    dPT_local[j, i] = p_val * (dPT_local[j, i] - dv_s)
                            else:
                                for j, i in T.Parallel(BN, BM):
                                    if use_tma_ld:
                                        lv = L_shared[i]
                                        dv_s = D_shared[i]
                                    else:
                                        lv = LD_shared[i]
                                        dv_s = LD_shared[128 + i]
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            (q_base + i < NQ) & (k_base + j < NK),
                                            ST_local[j, i] * scale_log2e - lv,
                                            -T.infinity(accum_dtype),
                                        )
                                    )
                                    ST_local[j, i] = p_val
                                    dPT_local[j, i] = p_val * (dPT_local[j, i] - dv_s)
                        else:
                            for j, i in T.Parallel(BN, BM):
                                if use_tma_ld:
                                    lv = L_shared[i]
                                    dv_s = D_shared[i]
                                else:
                                    lv = LD_shared[i]
                                    dv_s = LD_shared[128 + i]
                                p_val = T.exp2(ST_local[j, i] * scale_log2e - lv)
                                ST_local[j, i] = p_val
                                dPT_local[j, i] = p_val * (dPT_local[j, i] - dv_s)

                        # Unconditional SMEM writes outside `if needs_mask:` keep ThreadSync barrier placement clean
                        for j, i in T.Parallel(BN, BM):
                            PT_shared[j, i] = T.Cast(ts, ST_local[j, i])
                            dST_shared[j, i] = T.Cast(ts, dPT_local[j, i])
                    else:
                        for j, i in T.Parallel(BN, BM):
                            if use_tma_ld:
                                lv = L_shared[i]
                                dv_s = D_shared[i]
                            else:
                                lv = LD_shared[i]
                                dv_s = LD_shared[128 + i]
                            p_val = T.exp2(ST_local[j, i] * scale_log2e - lv)
                            PT_shared[j, i] = T.Cast(ts, p_val)
                            dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - dv_s))

                    # GEMM 5 first, then GEMM 3 & 4 back-to-back: dQT finishes first so
                    # T.copy(dQT_tmem, ST_local) + coalesced dQ atomics overlap with dV & dK!
                    T.gemm(K_shared, dST_shared, dQT_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dq[0])
                    T.gemm(PT_shared, dO_shared, dV_tmem, clear_accum=(idx == 0), mbar=mbar_dv[0])
                    T.gemm(dST_shared, Q_shared, dK_tmem, clear_accum=(idx == 0), mbar=mbar_dk[0])
                    T.copy(dQT_tmem, ST_local)
                    if nq_aligned:
                        for d, i in T.Parallel(D, BM):
                            T.atomic_add(dQ_out[bz, q_base + i, by, d], ST_local[d, i])
                    else:
                        for d, i in T.Parallel(D, BM):
                            qi = q_base + i
                            if qi < NQ:
                                T.atomic_add(dQ_out[bz, qi, by, d], ST_local[d, i])

            # Epilogue: drain persistent dK_tmem and dV_tmem sequentially through one fragment (0 spills)
            T.copy(dK_tmem, dKV_out_local)
            if nk_aligned:
                for j, d in T.Parallel(BN, D):
                    if GS == 1:
                        dK[bz, k_base + j, hk, d] = T.Cast(ts, dKV_out_local[j, d] * scale_f)
                    else:
                        dK[bz, h_idx, k_base + j, d] = dKV_out_local[j, d] * scale_f
            else:
                for j, d in T.Parallel(BN, D):
                    k_idx = k_base + j
                    if k_idx < NK:
                        if GS == 1:
                            dK[bz, k_idx, hk, d] = T.Cast(ts, dKV_out_local[j, d] * scale_f)
                        else:
                            dK[bz, h_idx, k_idx, d] = dKV_out_local[j, d] * scale_f

            T.copy(dV_tmem, dKV_out_local)
            if nk_aligned:
                for j, d in T.Parallel(BN, D):
                    if GS == 1:
                        dV[bz, k_base + j, hk, d] = T.Cast(ts, dKV_out_local[j, d])
                    else:
                        dV[bz, h_idx, k_base + j, d] = dKV_out_local[j, d]
            else:
                for j, d in T.Parallel(BN, D):
                    k_idx = k_base + j
                    if k_idx < NK:
                        if GS == 1:
                            dV[bz, k_idx, hk, d] = T.Cast(ts, dKV_out_local[j, d])
                        else:
                            dV[bz, h_idx, k_idx, d] = dKV_out_local[j, d]

    return flash_attn_bwd_fused_dqdkv_gqa_sm100_tmem


def make_fwd_prim_func(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int | None = None,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    block_m: int,
    block_n: int,
    softmax_scale: float,
    causal: bool,
    dtype,
    num_stages: int = 2,
    threads: int = 128,
):
    """Build the Blackwell-tuned BSHD FA2 forward ``@T.prim_func`` with native GQA.

    Operates directly on ``(B, N, H, D)`` (zero layout transposes), schedules
    ``(H, ceildiv(NQ, BM), B)`` with causal Q-block reversal so heavy blocks
    launch first and all GQA heads share K/V in L2, eliminates ``P_local`` to
    prevent register spilling, and uses ``T.GemmWarpPolicy.FullRow`` when
    warp-aligned so online-softmax reductions run purely via warp shuffles.

    Returns:
        A ``@T.prim_func`` whose buffers are ``(Q, K, V, O, L)``.
    """

    ts = _dtype_str(dtype)
    accum_dtype = "float32"
    B, H, NQ, NK, D = batch, num_heads, seq_len_q, seq_len_k, head_dim
    HK = H if num_kv_heads is None else int(num_kv_heads)
    G = H // HK
    BM, BN = block_m, block_n
    num_q_blocks = (NQ + BM - 1) // BM
    log2e = 1.4426950408889634
    scale_log2e = float(softmax_scale) * log2e
    positive_scale = float(softmax_scale) > 0.0
    causal_offset = NK - NQ
    nk_aligned = (NK % BN) == 0
    use_swizzle = _should_swizzle(D, ts)
    use_full_row = _can_use_full_row_policy(BM, BN, D, threads)
    if use_swizzle:
        from tilelang.layout import make_swizzled_layout

    @T.prim_func
    def fa_fwd(
        Q: T.Tensor((B, NQ, H, D), ts),
        K: T.Tensor((B, NK, HK, D), ts),
        V: T.Tensor((B, NK, HK, D), ts),
        O: T.Tensor((B, NQ, H, D), ts),
        L: T.Tensor((B, H, NQ), accum_dtype),
    ):
        with T.Kernel(H, num_q_blocks, B, threads=threads) as (by, bx_raw, bz):
            kv_head = by // G
            if causal:
                bx = num_q_blocks - 1 - bx_raw
            else:
                bx = bx_raw

            Q_shared = T.alloc_shared((BM, D), ts)
            K_shared = T.alloc_shared((BN, D), ts)
            V_shared = T.alloc_shared((BN, D), ts)
            P_shared = T.alloc_shared((BM, BN), ts)

            S_local = T.alloc_fragment((BM, BN), accum_dtype)
            O_local = T.alloc_fragment((BM, D), accum_dtype)
            m_local = T.alloc_fragment((BM,), accum_dtype)
            row_max = T.alloc_fragment((BM,), accum_dtype)
            shift = T.alloc_fragment((BM,), accum_dtype)
            l_local = T.alloc_fragment((BM,), accum_dtype)
            row_sum = T.alloc_fragment((BM,), accum_dtype)
            alpha = T.alloc_fragment((BM,), accum_dtype)

            if use_swizzle:
                T.annotate_layout(
                    {
                        Q_shared: make_swizzled_layout(Q_shared),
                        K_shared: make_swizzled_layout(K_shared),
                        V_shared: make_swizzled_layout(V_shared),
                    }
                )

            T.copy(Q[bz, bx * BM : (bx + 1) * BM, by, :], Q_shared)
            T.fill(O_local, 0)
            T.fill(l_local, 0)
            T.fill(m_local, -T.infinity(accum_dtype))

            if causal:
                kv_end = T.min(NK, (bx + 1) * BM + causal_offset)
                loop_count = T.ceildiv(T.max(0, kv_end), BN)
            else:
                loop_count = T.ceildiv(NK, BN)

            for k_iter in T.Pipelined(loop_count, num_stages=num_stages):
                T.copy(K[bz, k_iter * BN : (k_iter + 1) * BN, kv_head, :], K_shared)
                T.copy(V[bz, k_iter * BN : (k_iter + 1) * BN, kv_head, :], V_shared)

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
                    T.gemm(
                        Q_shared,
                        K_shared,
                        S_local,
                        transpose_B=True,
                        clear_accum=True,
                    )

                if positive_scale:
                    if causal:
                        diag_thresh = bx * BM + causal_offset - k_iter * BN
                        if nk_aligned:
                            for i, j in T.Parallel(BM, BN):
                                S_local[i, j] = T.if_then_else(
                                    j <= diag_thresh + i,
                                    S_local[i, j],
                                    -T.infinity(accum_dtype),
                                )
                        else:
                            k_base = k_iter * BN
                            for i, j in T.Parallel(BM, BN):
                                S_local[i, j] = T.if_then_else(
                                    (j <= diag_thresh + i) & (k_base + j < NK),
                                    S_local[i, j],
                                    -T.infinity(accum_dtype),
                                )
                    elif not nk_aligned:
                        k_base = k_iter * BN
                        for i, j in T.Parallel(BM, BN):
                            S_local[i, j] = T.if_then_else(
                                k_base + j < NK,
                                S_local[i, j],
                                -T.infinity(accum_dtype),
                            )

                    T.reduce_max(S_local, row_max, dim=1, clear=True)
                    for i in T.Parallel(BM):
                        m_old = m_local[i]
                        rm_scaled = T.if_then_else(
                            row_max[i] <= -1.0e30,
                            -T.infinity(accum_dtype),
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
                    if causal:
                        diag_thresh = bx * BM + causal_offset - k_iter * BN
                        if nk_aligned:
                            for i, j in T.Parallel(BM, BN):
                                S_local[i, j] = T.if_then_else(
                                    j <= diag_thresh + i,
                                    S_local[i, j] * scale_log2e,
                                    -T.infinity(accum_dtype),
                                )
                        else:
                            k_base = k_iter * BN
                            for i, j in T.Parallel(BM, BN):
                                S_local[i, j] = T.if_then_else(
                                    (j <= diag_thresh + i) & (k_base + j < NK),
                                    S_local[i, j] * scale_log2e,
                                    -T.infinity(accum_dtype),
                                )
                    elif nk_aligned:
                        for i, j in T.Parallel(BM, BN):
                            S_local[i, j] = S_local[i, j] * scale_log2e
                    else:
                        k_base = k_iter * BN
                        for i, j in T.Parallel(BM, BN):
                            S_local[i, j] = T.if_then_else(
                                k_base + j < NK,
                                S_local[i, j] * scale_log2e,
                                -T.infinity(accum_dtype),
                            )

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

                for i, j in T.Parallel(BM, D):
                    O_local[i, j] = O_local[i, j] * alpha[i]

                if use_full_row:
                    T.gemm(P_shared, V_shared, O_local, policy=T.GemmWarpPolicy.FullRow)
                else:
                    T.gemm(P_shared, V_shared, O_local)

            for i in T.Parallel(BM):
                inv_val = 1.0 / T.max(l_local[i], 1e-30)
                alpha[i] = inv_val
                q_idx = bx * BM + i
                if q_idx < NQ:
                    L[bz, by, q_idx] = T.if_then_else(
                        m_local[i] <= -1.0e30,
                        -T.infinity(accum_dtype),
                        m_local[i] + T.log2(T.max(l_local[i], 1e-30)),
                    )

            for i, j in T.Parallel(BM, D):
                q_idx = bx * BM + i
                if q_idx < NQ:
                    O[bz, q_idx, by, j] = T.Cast(ts, O_local[i, j] * alpha[i])

    return fa_fwd


def make_bwd_preprocess_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len_q: int,
    head_dim: int,
    block_m: int,
    dtype,
    threads: int = 128,
):
    """Build the BSHD FA backward pre-processing ``@T.prim_func``.

    Computes ``Delta[b, h, q] = sum_d(O[b, q, h, d] * dO[b, q, h, d])`` in
    fp32 directly on the public ``(B, N, H, D)`` layout using vectorized SMEM
    ``T.copy`` and a single fp32 product fragment (3x lower register pressure).

    Returns:
        ``@T.prim_func`` with buffers ``(O, dO, Delta)``.
    """
    ts = _dtype_str(dtype)
    accum_dtype = "float32"
    B, H, NQ, D = batch, num_heads, seq_len_q, head_dim
    BM = block_m

    @T.prim_func
    def fa_bwd_pre(
        O: T.Tensor((B, NQ, H, D), ts),
        dO: T.Tensor((B, NQ, H, D), ts),
        Delta: T.Tensor((B, H, NQ), accum_dtype),
    ):
        with T.Kernel(H, T.ceildiv(NQ, BM), B, threads=threads) as (by, bx, bz):
            o_sh = T.alloc_shared((BM, D), ts)
            do_sh = T.alloc_shared((BM, D), ts)
            prod = T.alloc_fragment((BM, D), accum_dtype)
            row_sum = T.alloc_fragment((BM,), accum_dtype)

            T.copy(O[bz, bx * BM : (bx + 1) * BM, by, :], o_sh)
            T.copy(dO[bz, bx * BM : (bx + 1) * BM, by, :], do_sh)

            for i, j in T.Parallel(BM, D):
                prod[i, j] = T.Cast(accum_dtype, o_sh[i, j]) * T.Cast(accum_dtype, do_sh[i, j])
            T.reduce_sum(prod, row_sum, dim=1, clear=True)

            for i in T.Parallel(BM):
                q_idx = bx * BM + i
                if q_idx < NQ:
                    Delta[bz, by, q_idx] = row_sum[i]

    return fa_bwd_pre


def make_bwd_dkdv_prim_func(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int | None = None,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    block_m: int,
    block_n: int,
    softmax_scale: float,
    causal: bool,
    dtype,
    num_stages: int = 3,
    threads: int = 256,
    g_splits: int = 1,
):
    """Build the zero-atomic Blackwell SM100 BSHD ``dK/dV`` backward ``@T.prim_func``.

    Grid: ``(HK * g_splits, ceildiv(NK, BN), B)`` in heaviest-first causal
    order (zero mid-kernel cliff, zero tail stragglers). Each CTA loads
    ``K_shared`` and ``V_shared`` ONCE into swizzled SMEM, flattens all
    ``G_sub = (H // HK) // g_splits`` query heads and causal Q-blocks (in
    descending ``m_iter`` order for lockstep L2 broadcast reuse of ``Q``,
    ``dO``, ``L``, and ``Delta``) into a single uninterrupted ``T.Pipelined``
    loop, reuses one ``P_dS_shared`` SMEM buffer, keeps only two ``(BM, BN)``
    fp32 fragments (zero register spilling at ``64x128, threads=256``), and
    applies ``softmax_scale`` once in the ``dK`` epilogue.

    When ``g_splits == 1``, writes ``dK`` and ``dV`` directly to ``(B, NK, HK, D)``
    in ``dtype`` with zero atomics and zero reduction pass. When ``g_splits > 1``
    (for small/medium GQA sequences where ``ceildiv(NK, BN) * HK * B < 256``),
    writes fp32 partials ``(B, HK * g_splits, NK, D)`` reduced by
    :func:`make_bwd_reduce_dkdv_prim_func`.

    Returns:
        ``@T.prim_func`` with buffers ``(Q, K, V, dO, L, Delta, dK, dV)``.
    """
    ts = _dtype_str(dtype)
    accum_dtype = "float32"
    B, H, NQ, NK, D = batch, num_heads, seq_len_q, seq_len_k, head_dim
    HK = H if num_kv_heads is None else int(num_kv_heads)
    G = H // HK
    GS = int(g_splits)
    if G % GS != 0:
        raise ValueError(f"g_splits ({GS}) must divide gqa_ratio ({G}).")
    G_sub = G // GS
    H_grid = HK * GS
    BM, BN = block_m, block_n
    num_k_blocks = (NK + BN - 1) // BN
    num_q_blocks = (NQ + BM - 1) // BM
    log2e = 1.4426950408889634
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * log2e
    causal_offset = NK - NQ
    nq_aligned = (NQ % BM) == 0
    nk_aligned = (NK % BN) == 0
    nq_aligned_4 = (NQ % 4) == 0
    use_swizzle = _should_swizzle(D, ts)
    if use_swizzle:
        from tilelang.layout import make_swizzled_layout

    if GS == 1:

        @T.prim_func
        def fa_bwd_dkdv(
            Q: T.Tensor((B, NQ, H, D), ts),
            K: T.Tensor((B, NK, HK, D), ts),
            V: T.Tensor((B, NK, HK, D), ts),
            dO: T.Tensor((B, NQ, H, D), ts),
            L: T.Tensor((B, H, NQ), accum_dtype),
            Delta: T.Tensor((B, H, NQ), accum_dtype),
            dK: T.Tensor((B, NK, HK, D), ts),
            dV: T.Tensor((B, NK, HK, D), ts),
        ):
            with T.Kernel(HK, num_k_blocks, B, threads=threads) as (hk, kx, bz):
                K_shared = T.alloc_shared((BN, D), ts)
                V_shared = T.alloc_shared((BN, D), ts)
                Q_shared = T.alloc_shared((BM, D), ts)
                dO_shared = T.alloc_shared((BM, D), ts)
                P_dS_shared = T.alloc_shared((BM, BN), ts)
                L_shared = T.alloc_shared((BM,), accum_dtype)
                D_shared = T.alloc_shared((BM,), accum_dtype)

                S_local = T.alloc_fragment((BM, BN), accum_dtype)
                dP_local = T.alloc_fragment((BM, BN), accum_dtype)
                dK_local = T.alloc_fragment((BN, D), accum_dtype)
                dV_local = T.alloc_fragment((BN, D), accum_dtype)

                if use_swizzle:
                    T.annotate_layout(
                        {
                            K_shared: make_swizzled_layout(K_shared),
                            V_shared: make_swizzled_layout(V_shared),
                            Q_shared: make_swizzled_layout(Q_shared),
                            dO_shared: make_swizzled_layout(dO_shared),
                        }
                    )

                T.copy(K[bz, kx * BN : (kx + 1) * BN, hk, :], K_shared)
                T.copy(V[bz, kx * BN : (kx + 1) * BN, hk, :], V_shared)
                T.fill(dK_local, 0)
                T.fill(dV_local, 0)

                if causal:
                    q_start = T.min(num_q_blocks, T.max(0, kx * BN - causal_offset) // BM)
                else:
                    q_start = 0
                num_q = num_q_blocks - q_start
                g_base = hk * G

                for idx in T.Pipelined(num_q * G, num_stages=num_stages):
                    q_step = idx // G
                    by = g_base + (idx - q_step * G)
                    m_iter = num_q_blocks - 1 - q_step

                    T.copy(Q[bz, m_iter * BM : (m_iter + 1) * BM, by, :], Q_shared)
                    T.copy(dO[bz, m_iter * BM : (m_iter + 1) * BM, by, :], dO_shared)
                    if nq_aligned_4:
                        T.copy(L[bz, by, m_iter * BM : (m_iter + 1) * BM], L_shared)
                        T.copy(Delta[bz, by, m_iter * BM : (m_iter + 1) * BM], D_shared)
                    else:
                        q_base_l = m_iter * BM
                        for i in T.Parallel(BM):
                            qi = q_base_l + i
                            qi_c = T.min(qi, NQ - 1)
                            L_shared[i] = T.if_then_else(qi < NQ, L[bz, by, qi_c], 0.0)
                            D_shared[i] = T.if_then_else(qi < NQ, Delta[bz, by, qi_c], 0.0)

                    T.gemm(Q_shared, K_shared, S_local, transpose_B=True, clear_accum=True)

                    if causal:
                        diag_thresh = m_iter * BM + causal_offset - kx * BN
                        if nq_aligned and nk_aligned:
                            for i, j in T.Parallel(BM, BN):
                                s_val = T.if_then_else(
                                    j <= diag_thresh + i,
                                    S_local[i, j] * scale_log2e - L_shared[i],
                                    -T.infinity(accum_dtype),
                                )
                                p_val = T.exp2(s_val)
                                S_local[i, j] = p_val
                                P_dS_shared[i, j] = T.Cast(ts, p_val)
                        else:
                            q_base = m_iter * BM
                            k_base = kx * BN
                            for i, j in T.Parallel(BM, BN):
                                s_val = T.if_then_else(
                                    (q_base + i < NQ) & (k_base + j < NK) & (j <= diag_thresh + i),
                                    S_local[i, j] * scale_log2e - L_shared[i],
                                    -T.infinity(accum_dtype),
                                )
                                p_val = T.exp2(s_val)
                                S_local[i, j] = p_val
                                P_dS_shared[i, j] = T.Cast(ts, p_val)
                    elif nq_aligned and nk_aligned:
                        for i, j in T.Parallel(BM, BN):
                            p_val = T.exp2(S_local[i, j] * scale_log2e - L_shared[i])
                            S_local[i, j] = p_val
                            P_dS_shared[i, j] = T.Cast(ts, p_val)
                    else:
                        q_base = m_iter * BM
                        k_base = kx * BN
                        for i, j in T.Parallel(BM, BN):
                            s_val = T.if_then_else(
                                (q_base + i < NQ) & (k_base + j < NK),
                                S_local[i, j] * scale_log2e - L_shared[i],
                                -T.infinity(accum_dtype),
                            )
                            p_val = T.exp2(s_val)
                            S_local[i, j] = p_val
                            P_dS_shared[i, j] = T.Cast(ts, p_val)

                    T.gemm(P_dS_shared, dO_shared, dV_local, transpose_A=True)
                    T.gemm(dO_shared, V_shared, dP_local, transpose_B=True, clear_accum=True)

                    for i, j in T.Parallel(BM, BN):
                        P_dS_shared[i, j] = T.Cast(ts, S_local[i, j] * (dP_local[i, j] - D_shared[i]))

                    T.gemm(P_dS_shared, Q_shared, dK_local, transpose_A=True)

                for i, j in T.Parallel(BN, D):
                    k_idx = kx * BN + i
                    if k_idx < NK:
                        dK[bz, k_idx, hk, j] = T.Cast(ts, dK_local[i, j] * scale_f)
                        dV[bz, k_idx, hk, j] = T.Cast(ts, dV_local[i, j])

        return fa_bwd_dkdv

    @T.prim_func
    def fa_bwd_dkdv_split(
        Q: T.Tensor((B, NQ, H, D), ts),
        K: T.Tensor((B, NK, HK, D), ts),
        V: T.Tensor((B, NK, HK, D), ts),
        dO: T.Tensor((B, NQ, H, D), ts),
        L: T.Tensor((B, H, NQ), accum_dtype),
        Delta: T.Tensor((B, H, NQ), accum_dtype),
        dK_part: T.Tensor((B, H_grid, NK, D), accum_dtype),
        dV_part: T.Tensor((B, H_grid, NK, D), accum_dtype),
    ):
        with T.Kernel(H_grid, num_k_blocks, B, threads=threads) as (h_idx, kx, bz):
            hk = h_idx // GS
            gs = h_idx - hk * GS
            g_base = hk * G + gs * G_sub

            K_shared = T.alloc_shared((BN, D), ts)
            V_shared = T.alloc_shared((BN, D), ts)
            Q_shared = T.alloc_shared((BM, D), ts)
            dO_shared = T.alloc_shared((BM, D), ts)
            P_dS_shared = T.alloc_shared((BM, BN), ts)
            L_shared = T.alloc_shared((BM,), accum_dtype)
            D_shared = T.alloc_shared((BM,), accum_dtype)

            S_local = T.alloc_fragment((BM, BN), accum_dtype)
            dP_local = T.alloc_fragment((BM, BN), accum_dtype)
            dK_local = T.alloc_fragment((BN, D), accum_dtype)
            dV_local = T.alloc_fragment((BN, D), accum_dtype)

            if use_swizzle:
                T.annotate_layout(
                    {
                        K_shared: make_swizzled_layout(K_shared),
                        V_shared: make_swizzled_layout(V_shared),
                        Q_shared: make_swizzled_layout(Q_shared),
                        dO_shared: make_swizzled_layout(dO_shared),
                    }
                )

            T.copy(K[bz, kx * BN : (kx + 1) * BN, hk, :], K_shared)
            T.copy(V[bz, kx * BN : (kx + 1) * BN, hk, :], V_shared)
            T.fill(dK_local, 0)
            T.fill(dV_local, 0)

            if causal:
                q_start = T.min(num_q_blocks, T.max(0, kx * BN - causal_offset) // BM)
            else:
                q_start = 0
            num_q = num_q_blocks - q_start

            for idx in T.Pipelined(num_q * G_sub, num_stages=num_stages):
                q_step = idx // G_sub
                by = g_base + (idx - q_step * G_sub)
                m_iter = num_q_blocks - 1 - q_step

                T.copy(Q[bz, m_iter * BM : (m_iter + 1) * BM, by, :], Q_shared)
                T.copy(dO[bz, m_iter * BM : (m_iter + 1) * BM, by, :], dO_shared)
                if nq_aligned_4:
                    T.copy(L[bz, by, m_iter * BM : (m_iter + 1) * BM], L_shared)
                    T.copy(Delta[bz, by, m_iter * BM : (m_iter + 1) * BM], D_shared)
                else:
                    q_base_l = m_iter * BM
                    for i in T.Parallel(BM):
                        qi = q_base_l + i
                        qi_c = T.min(qi, NQ - 1)
                        L_shared[i] = T.if_then_else(qi < NQ, L[bz, by, qi_c], 0.0)
                        D_shared[i] = T.if_then_else(qi < NQ, Delta[bz, by, qi_c], 0.0)

                T.gemm(Q_shared, K_shared, S_local, transpose_B=True, clear_accum=True)

                if causal:
                    diag_thresh = m_iter * BM + causal_offset - kx * BN
                    if nq_aligned and nk_aligned:
                        for i, j in T.Parallel(BM, BN):
                            s_val = T.if_then_else(
                                j <= diag_thresh + i,
                                S_local[i, j] * scale_log2e - L_shared[i],
                                -T.infinity(accum_dtype),
                            )
                            p_val = T.exp2(s_val)
                            S_local[i, j] = p_val
                            P_dS_shared[i, j] = T.Cast(ts, p_val)
                    else:
                        q_base = m_iter * BM
                        k_base = kx * BN
                        for i, j in T.Parallel(BM, BN):
                            s_val = T.if_then_else(
                                (q_base + i < NQ) & (k_base + j < NK) & (j <= diag_thresh + i),
                                S_local[i, j] * scale_log2e - L_shared[i],
                                -T.infinity(accum_dtype),
                            )
                            p_val = T.exp2(s_val)
                            S_local[i, j] = p_val
                            P_dS_shared[i, j] = T.Cast(ts, p_val)
                elif nq_aligned and nk_aligned:
                    for i, j in T.Parallel(BM, BN):
                        p_val = T.exp2(S_local[i, j] * scale_log2e - L_shared[i])
                        S_local[i, j] = p_val
                        P_dS_shared[i, j] = T.Cast(ts, p_val)
                else:
                    q_base = m_iter * BM
                    k_base = kx * BN
                    for i, j in T.Parallel(BM, BN):
                        s_val = T.if_then_else(
                            (q_base + i < NQ) & (k_base + j < NK),
                            S_local[i, j] * scale_log2e - L_shared[i],
                            -T.infinity(accum_dtype),
                        )
                        p_val = T.exp2(s_val)
                        S_local[i, j] = p_val
                        P_dS_shared[i, j] = T.Cast(ts, p_val)

                T.gemm(P_dS_shared, dO_shared, dV_local, transpose_A=True)
                T.gemm(dO_shared, V_shared, dP_local, transpose_B=True, clear_accum=True)

                for i, j in T.Parallel(BM, BN):
                    P_dS_shared[i, j] = T.Cast(ts, S_local[i, j] * (dP_local[i, j] - D_shared[i]))

                T.gemm(P_dS_shared, Q_shared, dK_local, transpose_A=True)

            for i, j in T.Parallel(BN, D):
                k_idx = kx * BN + i
                if k_idx < NK:
                    dK_part[bz, h_idx, k_idx, j] = dK_local[i, j] * scale_f
                    dV_part[bz, h_idx, k_idx, j] = dV_local[i, j]

    return fa_bwd_dkdv_split


def make_bwd_reduce_dkdv_prim_func(
    *,
    batch: int,
    num_kv_heads: int,
    g_splits: int,
    seq_len_k: int,
    head_dim: int,
    dtype,
    block_n: int = 32,
    threads: int = 128,
):
    """Build native TileLang reduction summing split-G ``dK_part``/``dV_part`` to BSHD.

    Reduces ``(B, HK * g_splits, NK, D)`` float32 partials into
    ``(B, NK, HK, D)`` in ``dtype`` with zero atomics and zero JAX-side compute.

    Returns:
        ``@T.prim_func`` with buffers ``(dK_part, dV_part, dK, dV)``.
    """
    ts = _dtype_str(dtype)
    accum_dtype = "float32"
    B, HK, GS, NK, D = batch, num_kv_heads, int(g_splits), seq_len_k, head_dim
    H_grid = HK * GS
    BN = int(block_n)

    @T.prim_func
    def fa_bwd_reduce_dkdv(
        dK_part: T.Tensor((B, H_grid, NK, D), accum_dtype),
        dV_part: T.Tensor((B, H_grid, NK, D), accum_dtype),
        dK: T.Tensor((B, NK, HK, D), ts),
        dV: T.Tensor((B, NK, HK, D), ts),
    ):
        with T.Kernel(HK, T.ceildiv(NK, BN), B, threads=threads) as (hk, kx, bz):
            dk_acc = T.alloc_fragment((BN, D), accum_dtype)
            dv_acc = T.alloc_fragment((BN, D), accum_dtype)
            T.fill(dk_acc, 0)
            T.fill(dv_acc, 0)

            for s in T.serial(GS):
                h_src = hk * GS + s
                for i, j in T.Parallel(BN, D):
                    k_idx = kx * BN + i
                    if k_idx < NK:
                        dk_acc[i, j] = dk_acc[i, j] + dK_part[bz, h_src, k_idx, j]
                        dv_acc[i, j] = dv_acc[i, j] + dV_part[bz, h_src, k_idx, j]

            for i, j in T.Parallel(BN, D):
                k_idx = kx * BN + i
                if k_idx < NK:
                    dK[bz, k_idx, hk, j] = T.Cast(ts, dk_acc[i, j])
                    dV[bz, k_idx, hk, j] = T.Cast(ts, dv_acc[i, j])

    return fa_bwd_reduce_dkdv


def make_bwd_dq_prim_func(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int | None = None,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    block_m: int,
    block_n: int,
    softmax_scale: float,
    causal: bool,
    dtype,
    num_stages: int = 3,
    threads: int = 256,
):
    """Build the zero-atomic Blackwell SM100 BSHD ``dQ`` backward ``@T.prim_func``.

    Grid: ``(H, ceildiv(NQ, BM), B)`` with causal Q-block reversal so heavy
    blocks launch first (zero tail-wave straggler) and all GQA query heads for
    the same Q-block share ``K`` and ``V`` concurrently in L2 (16x L2 hit rate
    on 32:2 GQA). Uses only two ``(BM, BN)`` fp32 fragments (128 regs/thread at
    ``128x64, threads=256`` -> zero spilling, 3-stage pipelining), ``L_shared``/
    ``D_shared`` loaded once before the K-loop, ``clear_accum=True``,
    ``T.GemmWarpPolicy.FullRow`` when warp-aligned, and epilogue ``softmax_scale``.

    Returns:
        ``@T.prim_func`` with buffers ``(Q, K, V, dO, L, Delta, dQ)``.
    """
    ts = _dtype_str(dtype)
    accum_dtype = "float32"
    B, H, NQ, NK, D = batch, num_heads, seq_len_q, seq_len_k, head_dim
    HK = H if num_kv_heads is None else int(num_kv_heads)
    G = H // HK
    BM, BN = block_m, block_n
    num_q_blocks = (NQ + BM - 1) // BM
    log2e = 1.4426950408889634
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * log2e
    causal_offset = NK - NQ
    nq_aligned = (NQ % BM) == 0
    nk_aligned = (NK % BN) == 0
    use_swizzle = _should_swizzle(D, ts)
    use_full_row = _can_use_full_row_policy(BM, BN, D, threads)
    if use_swizzle:
        from tilelang.layout import make_swizzled_layout

    @T.prim_func
    def fa_bwd_dq(
        Q: T.Tensor((B, NQ, H, D), ts),
        K: T.Tensor((B, NK, HK, D), ts),
        V: T.Tensor((B, NK, HK, D), ts),
        dO: T.Tensor((B, NQ, H, D), ts),
        L: T.Tensor((B, H, NQ), accum_dtype),
        Delta: T.Tensor((B, H, NQ), accum_dtype),
        dQ: T.Tensor((B, NQ, H, D), ts),
    ):
        with T.Kernel(H, num_q_blocks, B, threads=threads) as (by, mx_raw, bz):
            kv_head = by // G
            if causal:
                mx = num_q_blocks - 1 - mx_raw
            else:
                mx = mx_raw

            Q_shared = T.alloc_shared((BM, D), ts)
            dO_shared = T.alloc_shared((BM, D), ts)
            K_shared = T.alloc_shared((BN, D), ts)
            V_shared = T.alloc_shared((BN, D), ts)
            dS_shared = T.alloc_shared((BM, BN), ts)

            L_tile = T.alloc_fragment((BM,), accum_dtype)
            D_tile = T.alloc_fragment((BM,), accum_dtype)
            S_local = T.alloc_fragment((BM, BN), accum_dtype)
            dP_local = T.alloc_fragment((BM, BN), accum_dtype)
            dQ_local = T.alloc_fragment((BM, D), accum_dtype)

            if use_swizzle:
                T.annotate_layout(
                    {
                        Q_shared: make_swizzled_layout(Q_shared),
                        dO_shared: make_swizzled_layout(dO_shared),
                        K_shared: make_swizzled_layout(K_shared),
                        V_shared: make_swizzled_layout(V_shared),
                    }
                )

            T.copy(Q[bz, mx * BM : (mx + 1) * BM, by, :], Q_shared)
            T.copy(dO[bz, mx * BM : (mx + 1) * BM, by, :], dO_shared)
            T.fill(dQ_local, 0)
            q_base_hdr = mx * BM
            for i in T.Parallel(BM):
                qi = q_base_hdr + i
                qi_c = T.min(qi, NQ - 1)
                L_tile[i] = T.if_then_else(qi < NQ, L[bz, by, qi_c], 0.0)
                D_tile[i] = T.if_then_else(qi < NQ, Delta[bz, by, qi_c], 0.0)

            if causal:
                k_end_excl = T.ceildiv(T.max(0, T.min(NK, (mx + 1) * BM + causal_offset)), BN)
            else:
                k_end_excl = T.ceildiv(NK, BN)

            for k_iter in T.Pipelined(k_end_excl, num_stages=num_stages):
                T.copy(K[bz, k_iter * BN : (k_iter + 1) * BN, kv_head, :], K_shared)
                T.copy(V[bz, k_iter * BN : (k_iter + 1) * BN, kv_head, :], V_shared)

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
                    T.gemm(
                        Q_shared,
                        K_shared,
                        S_local,
                        transpose_B=True,
                        clear_accum=True,
                    )

                if causal:
                    diag_thresh = mx * BM + causal_offset - k_iter * BN
                    if nq_aligned and nk_aligned:
                        for i, j in T.Parallel(BM, BN):
                            s_val = T.if_then_else(
                                j <= diag_thresh + i,
                                S_local[i, j] * scale_log2e - L_tile[i],
                                -T.infinity(accum_dtype),
                            )
                            S_local[i, j] = T.exp2(s_val)
                    else:
                        q_base = mx * BM
                        k_base = k_iter * BN
                        for i, j in T.Parallel(BM, BN):
                            s_val = T.if_then_else(
                                (q_base + i < NQ) & (k_base + j < NK) & (j <= diag_thresh + i),
                                S_local[i, j] * scale_log2e - L_tile[i],
                                -T.infinity(accum_dtype),
                            )
                            S_local[i, j] = T.exp2(s_val)
                elif nq_aligned and nk_aligned:
                    for i, j in T.Parallel(BM, BN):
                        S_local[i, j] = T.exp2(S_local[i, j] * scale_log2e - L_tile[i])
                else:
                    q_base = mx * BM
                    k_base = k_iter * BN
                    for i, j in T.Parallel(BM, BN):
                        s_val = T.if_then_else(
                            (q_base + i < NQ) & (k_base + j < NK),
                            S_local[i, j] * scale_log2e - L_tile[i],
                            -T.infinity(accum_dtype),
                        )
                        S_local[i, j] = T.exp2(s_val)

                if use_full_row:
                    T.gemm(
                        dO_shared,
                        V_shared,
                        dP_local,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                else:
                    T.gemm(
                        dO_shared,
                        V_shared,
                        dP_local,
                        transpose_B=True,
                        clear_accum=True,
                    )

                for i, j in T.Parallel(BM, BN):
                    dS_shared[i, j] = T.Cast(ts, S_local[i, j] * (dP_local[i, j] - D_tile[i]))

                if use_full_row:
                    T.gemm(dS_shared, K_shared, dQ_local, policy=T.GemmWarpPolicy.FullRow)
                else:
                    T.gemm(dS_shared, K_shared, dQ_local)

            for i, j in T.Parallel(BM, D):
                q_idx = mx * BM + i
                if q_idx < NQ:
                    dQ[bz, q_idx, by, j] = T.Cast(ts, dQ_local[i, j] * scale_f)

    return fa_bwd_dq


def make_fwd_prim_func_full(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    block_m: int,
    block_n: int,
    softmax_scale: float,
    causal: bool,
    dtype,
    bias_shape: tuple[int, int, int, int],
    bias_dtype,
    use_bias: bool,
    mask_shape: tuple[int, int, int, int],
    mask_dtype,
    use_mask: bool,
    q_segment_shape: tuple[int, int],
    q_segment_dtype,
    kv_segment_shape: tuple[int, int],
    kv_segment_dtype,
    use_segments: bool,
    softmax_aux_shape: tuple[int, int],
    softmax_aux_dtype,
    use_softmax_aux: bool,
    window: tuple[int, int] | None = None,
    dropout_prob: float = 0.0,
    logits_soft_cap: float | None = None,
    normalize_output: bool = True,
    num_stages: int = 2,
    threads: int = 128,
):
    """Build the feature-complete FA2 forward ``@T.prim_func``.

    This variant is used whenever a caller requests any of the score-space
    features. Bias, user masks, segment ids, attention sinks, sliding-window
    masks and dropout are evaluated inside the kernel from compact inputs. The
    leaner :func:`make_fwd_prim_func` stays the path for the common no-feature
    case, so the autotuned hot kernel is never perturbed.

    GQA/MQA is handled by indexing ``K`` / ``V`` at
    ``kv_head = q_head // (num_heads // num_kv_heads)``.

    Returns:
        ``@T.prim_func`` with buffers
        ``(Q, K, V, Bias, AttentionMask, QSegmentIds, KVSegmentIds,
        SoftmaxAux, DropoutSeed, O, L)``.
    """
    ts = _dtype_str(dtype)
    bias_ts = _scalar_dtype_str(bias_dtype)
    mask_ts = _scalar_dtype_str(mask_dtype)
    qseg_ts = _scalar_dtype_str(q_segment_dtype)
    kvseg_ts = _scalar_dtype_str(kv_segment_dtype)
    aux_ts = _scalar_dtype_str(softmax_aux_dtype)
    accum_dtype = "float32"
    B, H, HK = batch, num_heads, num_kv_heads
    NQ, NK, D = seq_len_q, seq_len_k, head_dim
    BM, BN = block_m, block_n
    BB, BH, BQ, BK = bias_shape
    MB, MH, MQ, MK = mask_shape
    SB, SQ = q_segment_shape
    SKB, SK = kv_segment_shape
    AH, NS = softmax_aux_shape
    G = H // HK
    log2e = 1.4426950408889634
    scale = float(softmax_scale)
    use_cap = logits_soft_cap is not None
    cap = float(logits_soft_cap) if use_cap else 1.0
    inv_cap = 1.0 / cap
    use_window = window is not None
    window_left = int(window[0]) if use_window else 0
    window_right = int(window[1]) if use_window else 0
    use_dropout = float(dropout_prob) > 0.0
    keep_prob = 1.0 - float(dropout_prob)
    inv_keep_prob = 1.0 / keep_prob if use_dropout else 1.0
    causal_offset = NK - NQ
    neg_inf = -float("inf")
    m_init = -1.0e30
    neg_big = -1.0e30
    use_swizzle = _should_swizzle(D, ts)
    if use_swizzle:
        from tilelang.layout import make_swizzled_layout

    @T.prim_func
    def fa_fwd_full(
        Q: T.Tensor((B, H, NQ, D), ts),
        K: T.Tensor((B, HK, NK, D), ts),
        V: T.Tensor((B, HK, NK, D), ts),
        Bias: T.Tensor((BB, BH, BQ, BK), bias_ts),
        AttentionMask: T.Tensor((MB, MH, MQ, MK), mask_ts),
        QSegmentIds: T.Tensor((SB, SQ), qseg_ts),
        KVSegmentIds: T.Tensor((SKB, SK), kvseg_ts),
        SoftmaxAux: T.Tensor((AH, NS), aux_ts),
        DropoutSeed: T.Tensor((2,), "uint32"),
        O: T.Tensor((B, H, NQ, D), ts),
        L: T.Tensor((B, H, NQ), accum_dtype),
        M: T.Tensor((B, H, NQ), accum_dtype),
        AM: T.Tensor((B, H, NQ), accum_dtype),
    ):
        with T.Kernel(T.ceildiv(NQ, BM), H, B, threads=threads) as (bx, by, bz):
            kv_head = by // G
            Q_shared = T.alloc_shared((BM, D), ts)
            K_shared = T.alloc_shared((BN, D), ts)
            V_shared = T.alloc_shared((BN, D), ts)
            S_local = T.alloc_fragment((BM, BN), accum_dtype)
            P_local = T.alloc_fragment((BM, BN), accum_dtype)
            P_shared = T.alloc_shared((BM, BN), ts)
            O_local = T.alloc_fragment((BM, D), accum_dtype)
            m_local = T.alloc_fragment((BM,), accum_dtype)
            m_prev = T.alloc_fragment((BM,), accum_dtype)
            l_local = T.alloc_fragment((BM,), accum_dtype)
            row_sum = T.alloc_fragment((BM,), accum_dtype)
            alpha = T.alloc_fragment((BM,), accum_dtype)
            sink_max = T.alloc_fragment((1,), accum_dtype)
            is_max = T.alloc_fragment((BM, BN), accum_dtype)
            am_block = T.alloc_fragment((BM,), accum_dtype)
            am_local = T.alloc_fragment((BM,), accum_dtype)
            _hk_ref = T.alloc_fragment((HK,), accum_dtype)
            _bias_dtype_ref = T.alloc_fragment((1,), bias_ts)
            _mask_dtype_ref = T.alloc_fragment((1,), mask_ts)
            _qseg_dtype_ref = T.alloc_fragment((1,), qseg_ts)
            _kvseg_dtype_ref = T.alloc_fragment((1,), kvseg_ts)
            _aux_dtype_ref = T.alloc_fragment((1,), aux_ts)
            _shape_ref = T.alloc_fragment((1,), accum_dtype)
            _shape_ref[0] = T.Cast(
                accum_dtype,
                BB + BH + BQ + BK + MB + MH + MQ + MK + SB + SQ + SKB + SK + AH + NS,
            )

            if use_swizzle:
                T.annotate_layout(
                    {
                        Q_shared: make_swizzled_layout(Q_shared),
                        K_shared: make_swizzled_layout(K_shared),
                        V_shared: make_swizzled_layout(V_shared),
                    }
                )

            T.copy(Q[bz, by, bx * BM : (bx + 1) * BM, :], Q_shared)
            T.fill(O_local, 0)
            T.fill(l_local, 0)
            T.fill(m_local, m_init)
            for i in T.Parallel(BM):
                am_local[i] = -1.0

            if use_window:
                kv_begin = T.max(0, bx * BM - window_left)
                kv_end_w = T.min(NK, (bx + 1) * BM + window_right)
            else:
                kv_begin = 0
                kv_end_w = NK
            if causal:
                kv_end = T.min(kv_end_w, (bx + 1) * BM + causal_offset)
            else:
                kv_end = kv_end_w
            k_start_tile = kv_begin // BN
            loop_count = T.if_then_else(kv_end > kv_begin, T.ceildiv(kv_end, BN) - k_start_tile, 0)

            for k_iter in T.Pipelined(loop_count, num_stages=num_stages):
                k_tile = k_start_tile + k_iter
                T.copy(K[bz, kv_head, k_tile * BN : (k_tile + 1) * BN, :], K_shared)
                T.copy(V[bz, kv_head, k_tile * BN : (k_tile + 1) * BN, :], V_shared)

                T.clear(S_local)
                T.gemm(Q_shared, K_shared, S_local, transpose_B=True)

                for i, j in T.Parallel(BM, BN):
                    q_idx = bx * BM + i
                    k_idx = k_tile * BN + j
                    q_c = T.min(q_idx, NQ - 1)
                    k_c = T.min(k_idx, NK - 1)
                    valid = k_idx < NK
                    if causal:
                        valid = valid & (k_idx <= q_idx + causal_offset)
                    if use_mask:
                        mb = 0 if MB == 1 else bz
                        mh = 0 if MH == 1 else by
                        mq = 0 if MQ == 1 else q_c
                        mk = 0 if MK == 1 else k_c
                        valid = valid & (T.Cast("int32", AttentionMask[mb, mh, mq, mk]) != 0)
                    if use_window:
                        diff = k_idx - q_idx
                        valid = valid & (diff >= -window_left) & (diff <= window_right)
                    if use_segments:
                        sb = 0 if SB == 1 else bz
                        skb = 0 if SKB == 1 else bz
                        qseg = T.Cast("int64", QSegmentIds[sb, q_c])
                        kseg = T.Cast("int64", KVSegmentIds[skb, k_c])
                        valid = valid & (qseg == kseg) & (qseg >= 0)
                    bias_val = 0.0
                    if use_bias:
                        bb = 0 if BB == 1 else bz
                        bh = 0 if BH == 1 else by
                        bq = 0 if BQ == 1 else q_c
                        bk = 0 if BK == 1 else k_c
                        bias_val = T.Cast(accum_dtype, Bias[bb, bh, bq, bk])
                    s = S_local[i, j] * scale + bias_val
                    if use_cap:
                        s_cap = s * inv_cap
                        ax_cap = T.abs(s_cap)
                        z_cap = T.exp2(-2.0 * log2e * ax_cap)
                        t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                        s = cap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                    s = s + T.if_then_else(valid, 0.0, neg_big)
                    S_local[i, j] = T.if_then_else(valid, s * log2e, neg_inf)

                T.copy(m_local, m_prev)
                T.reduce_max(S_local, m_local, dim=1, clear=False)

                for i, j in T.Parallel(BM, BN):
                    k_as_f = T.Cast(accum_dtype, k_tile * BN + j)
                    is_max[i, j] = T.if_then_else(S_local[i, j] >= m_local[i], k_as_f, -1.0)
                T.reduce_max(is_max, am_block, dim=1, clear=True)
                for i in T.Parallel(BM):
                    am_local[i] = T.if_then_else(am_block[i] >= 0.0, am_block[i], am_local[i])

                for i in T.Parallel(BM):
                    alpha[i] = T.exp2(m_prev[i] - m_local[i])

                for i, j in T.Parallel(BM, BN):
                    P_local[i, j] = T.exp2(S_local[i, j] - m_local[i])

                T.fill(row_sum, 0)
                T.reduce_sum(P_local, row_sum, dim=1, clear=True)
                for i in T.Parallel(BM):
                    l_local[i] = l_local[i] * alpha[i] + row_sum[i]

                for i, j in T.Parallel(BM, BN):
                    q_idx = bx * BM + i
                    k_idx = k_tile * BN + j
                    q_c = T.min(q_idx, NQ - 1)
                    k_c = T.min(k_idx, NK - 1)
                    drop = 1.0
                    if use_dropout:
                        linear = T.Cast("int64", (((bz * H + by) * NQ + q_c) * NK + k_c))
                        seed_mix = T.Cast("int64", DropoutSeed[0]) + T.Cast("int64", DropoutSeed[1]) * 65537
                        rnd_i = (linear * 1103515245 + seed_mix * 12345 + 12345) % 2147483647
                        rnd = T.Cast(accum_dtype, rnd_i) * 4.656612875245797e-10
                        drop = T.if_then_else(rnd >= float(dropout_prob), inv_keep_prob, 0.0)
                    P_local[i, j] = P_local[i, j] * drop

                for i, j in T.Parallel(BM, D):
                    O_local[i, j] = O_local[i, j] * alpha[i]

                for i, j in T.Parallel(BM, BN):
                    P_shared[i, j] = T.Cast(ts, P_local[i, j])
                T.gemm(P_shared, V_shared, O_local)

            if use_softmax_aux:
                sink_max[0] = neg_inf
                for s in T.serial(NS):
                    ah = 0 if AH == 1 else (by if AH == H else kv_head)
                    sink_max[0] = T.max(sink_max[0], T.Cast(accum_dtype, SoftmaxAux[ah, s]) * log2e)
                for i in T.Parallel(BM):
                    m_prev[i] = m_local[i]
                    m_local[i] = T.max(m_local[i], sink_max[0])
                for i in T.Parallel(BM):
                    alpha[i] = T.exp2(m_prev[i] - m_local[i])
                    l_local[i] = l_local[i] * alpha[i]
                    am_local[i] = T.if_then_else(m_local[i] > m_prev[i], -1.0, am_local[i])
                for s in T.serial(NS):
                    ah = 0 if AH == 1 else (by if AH == H else kv_head)
                    for i in T.Parallel(BM):
                        l_local[i] = l_local[i] + T.exp2(T.Cast(accum_dtype, SoftmaxAux[ah, s]) * log2e - m_local[i])
                for i, j in T.Parallel(BM, D):
                    O_local[i, j] = O_local[i, j] * alpha[i]

            for i, j in T.Parallel(BM, D):
                q_idx = bx * BM + i
                if normalize_output:
                    O_local[i, j] = T.if_then_else(
                        q_idx < NQ,
                        O_local[i, j] / T.max(l_local[i], 1e-30),
                        0.0,
                    )
                else:
                    O_local[i, j] = T.if_then_else(q_idx < NQ, O_local[i, j], 0.0)

            for i in T.Parallel(BM):
                q_idx = bx * BM + i
                if q_idx < NQ:
                    L[bz, by, q_idx] = m_local[i] + T.log2(T.max(l_local[i], 1e-30))
                    M[bz, by, q_idx] = m_local[i]
                    AM[bz, by, q_idx] = am_local[i]

            for i, j in T.Parallel(BM, D):
                q_idx = bx * BM + i
                if q_idx < NQ:
                    O[bz, by, q_idx, j] = T.Cast(ts, O_local[i, j])

    return fa_fwd_full


def make_bwd_dkdv_prim_func_full(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    block_m: int,
    block_n: int,
    softmax_scale: float,
    causal: bool,
    dtype,
    bias_shape: tuple[int, int, int, int],
    bias_dtype,
    use_bias: bool,
    mask_shape: tuple[int, int, int, int],
    mask_dtype,
    use_mask: bool,
    q_segment_shape: tuple[int, int],
    q_segment_dtype,
    kv_segment_shape: tuple[int, int],
    kv_segment_dtype,
    use_segments: bool,
    window: tuple[int, int] | None = None,
    dropout_prob: float = 0.0,
    logits_soft_cap: float | None = None,
    normalize_output: bool = True,
    num_stages: int = 2,
    threads: int = 128,
):
    """Feature-complete FA2 dK/dV backward.

    Parallelizes over ``(k_block, kv_head, batch)``. Each CTA loads its KV
    slab once and loops over the ``G = num_heads // num_kv_heads`` query
    heads that share it, accumulating ``dK`` / ``dV`` exclusively - so GQA
    needs no atomics. The recompute re-applies ``bias`` (pre-cap),
    ``logits_soft_cap``, ``mask`` (post-cap), and the post-softmax dropout
    mask generated from the seed so the gradient matches the modified forward
    exactly.

    With ``normalize_output=False`` the forward returns the un-normalised
    ``sum_j exp(s_j - m) V_j`` - whose gradient carries the extra
    ``-[j == argmax]`` term from differentiating the stabilising max, so the
    recompute subtracts the running max ``M`` and the ``argmax`` row is
    detected via ``u >= 1``.

    Returns:
        ``@T.prim_func`` with buffers
        ``(Q, K, V, dO, L, M, Delta, Bias, AttentionMask, QSegmentIds,
        KVSegmentIds, DropoutSeed, dK, dV)``.
    """
    ts = _dtype_str(dtype)
    bias_ts = _scalar_dtype_str(bias_dtype)
    mask_ts = _scalar_dtype_str(mask_dtype)
    qseg_ts = _scalar_dtype_str(q_segment_dtype)
    kvseg_ts = _scalar_dtype_str(kv_segment_dtype)
    accum_dtype = "float32"
    B, H, HK = batch, num_heads, num_kv_heads
    NQ, NK, D = seq_len_q, seq_len_k, head_dim
    BM, BN = block_m, block_n
    BB, BH, BQ, BK = bias_shape
    MB, MH, MQ, MK = mask_shape
    SB, SQ = q_segment_shape
    SKB, SK = kv_segment_shape
    G = H // HK
    log2e = 1.4426950408889634
    scale = float(softmax_scale)
    use_cap = logits_soft_cap is not None
    cap = float(logits_soft_cap) if use_cap else 1.0
    inv_cap = 1.0 / cap
    use_window = window is not None
    window_left = int(window[0]) if use_window else 0
    window_right = int(window[1]) if use_window else 0
    use_dropout = float(dropout_prob) > 0.0
    keep_prob = 1.0 - float(dropout_prob)
    inv_keep_prob = 1.0 / keep_prob if use_dropout else 1.0
    causal_offset = NK - NQ
    neg_big = -1.0e30
    use_swizzle = _should_swizzle(D, ts)
    if use_swizzle:
        from tilelang.layout import make_swizzled_layout

    @T.prim_func
    def fa_bwd_dkdv_full(
        Q: T.Tensor((B, H, NQ, D), ts),
        K: T.Tensor((B, HK, NK, D), ts),
        V: T.Tensor((B, HK, NK, D), ts),
        dO: T.Tensor((B, H, NQ, D), ts),
        L: T.Tensor((B, H, NQ), accum_dtype),
        M: T.Tensor((B, H, NQ), accum_dtype),
        AM: T.Tensor((B, H, NQ), accum_dtype),
        Delta: T.Tensor((B, H, NQ), accum_dtype),
        Bias: T.Tensor((BB, BH, BQ, BK), bias_ts),
        AttentionMask: T.Tensor((MB, MH, MQ, MK), mask_ts),
        QSegmentIds: T.Tensor((SB, SQ), qseg_ts),
        KVSegmentIds: T.Tensor((SKB, SK), kvseg_ts),
        DropoutSeed: T.Tensor((2,), "uint32"),
        dK: T.Tensor((B, HK, NK, D), accum_dtype),
        dV: T.Tensor((B, HK, NK, D), accum_dtype),
    ):
        with T.Kernel(T.ceildiv(NK, BN), HK, B, threads=threads) as (kx, hk, bz):
            K_shared = T.alloc_shared((BN, D), ts)
            V_shared = T.alloc_shared((BN, D), ts)
            Q_shared = T.alloc_shared((BM, D), ts)
            dO_shared = T.alloc_shared((BM, D), ts)

            S_local = T.alloc_fragment((BM, BN), accum_dtype)
            P_local = T.alloc_fragment((BM, BN), accum_dtype)
            s2_local = T.alloc_fragment((BM, BN), accum_dtype)
            dP_local = T.alloc_fragment((BM, BN), accum_dtype)
            dS_local = T.alloc_fragment((BM, BN), accum_dtype)
            Pw_local = T.alloc_fragment((BM, BN), accum_dtype)
            P_shared = T.alloc_shared((BM, BN), ts)
            dS_shared = T.alloc_shared((BM, BN), ts)
            dK_local = T.alloc_fragment((BN, D), accum_dtype)
            dV_local = T.alloc_fragment((BN, D), accum_dtype)
            L_tile = T.alloc_fragment((BM,), accum_dtype)
            M_tile = T.alloc_fragment((BM,), accum_dtype)
            D_tile = T.alloc_fragment((BM,), accum_dtype)
            am_tile = T.alloc_fragment((BM,), accum_dtype)
            _h_ref = T.alloc_fragment((H,), accum_dtype)
            _bias_dtype_ref = T.alloc_fragment((1,), bias_ts)
            _mask_dtype_ref = T.alloc_fragment((1,), mask_ts)
            _qseg_dtype_ref = T.alloc_fragment((1,), qseg_ts)
            _kvseg_dtype_ref = T.alloc_fragment((1,), kvseg_ts)
            _shape_ref = T.alloc_fragment((1,), accum_dtype)
            _shape_ref[0] = T.Cast(
                accum_dtype,
                BB + BH + BQ + BK + MB + MH + MQ + MK + SB + SQ + SKB + SK,
            )

            if use_swizzle:
                T.annotate_layout(
                    {
                        K_shared: make_swizzled_layout(K_shared),
                        V_shared: make_swizzled_layout(V_shared),
                        Q_shared: make_swizzled_layout(Q_shared),
                        dO_shared: make_swizzled_layout(dO_shared),
                    }
                )

            T.copy(K[bz, hk, kx * BN : (kx + 1) * BN, :], K_shared)
            T.copy(V[bz, hk, kx * BN : (kx + 1) * BN, :], V_shared)
            T.fill(dK_local, 0)
            T.fill(dV_local, 0)

            if causal:
                q_start = T.max(0, kx * BN - causal_offset) // BM
            else:
                q_start = 0
            q_end_excl = T.ceildiv(NQ, BM)

            for g in T.serial(G):
                by = hk * G + g
                for q_iter in T.Pipelined(q_end_excl - q_start, num_stages=num_stages):
                    m_iter = q_start + q_iter
                    T.copy(Q[bz, by, m_iter * BM : (m_iter + 1) * BM, :], Q_shared)
                    T.copy(dO[bz, by, m_iter * BM : (m_iter + 1) * BM, :], dO_shared)
                    for i in T.Parallel(BM):
                        q_idx = m_iter * BM + i
                        L_tile[i] = T.if_then_else(q_idx < NQ, L[bz, by, q_idx], 0.0)
                        M_tile[i] = T.if_then_else(q_idx < NQ, M[bz, by, q_idx], 0.0)
                        D_tile[i] = T.if_then_else(q_idx < NQ, Delta[bz, by, q_idx], 0.0)
                        am_tile[i] = T.if_then_else(q_idx < NQ, AM[bz, by, q_idx], -1.0)

                    T.clear(S_local)
                    T.gemm(Q_shared, K_shared, S_local, transpose_B=True)

                    for i, j in T.Parallel(BM, BN):
                        q_idx = m_iter * BM + i
                        k_idx = kx * BN + j
                        q_c = T.min(q_idx, NQ - 1)
                        k_c = T.min(k_idx, NK - 1)
                        valid = (q_idx < NQ) & (k_idx < NK)
                        if causal:
                            valid = valid & (k_idx <= q_idx + causal_offset)
                        if use_mask:
                            mb = 0 if MB == 1 else bz
                            mh = 0 if MH == 1 else by
                            mq = 0 if MQ == 1 else q_c
                            mk = 0 if MK == 1 else k_c
                            valid = valid & (T.Cast("int32", AttentionMask[mb, mh, mq, mk]) != 0)
                        if use_window:
                            diff = k_idx - q_idx
                            valid = valid & (diff >= -window_left) & (diff <= window_right)
                        if use_segments:
                            sb = 0 if SB == 1 else bz
                            skb = 0 if SKB == 1 else bz
                            qseg = T.Cast("int64", QSegmentIds[sb, q_c])
                            kseg = T.Cast("int64", KVSegmentIds[skb, k_c])
                            valid = valid & (qseg == kseg) & (qseg >= 0)
                        bias_val = 0.0
                        if use_bias:
                            bb = 0 if BB == 1 else bz
                            bh = 0 if BH == 1 else by
                            bq = 0 if BQ == 1 else q_c
                            bk = 0 if BK == 1 else k_c
                            bias_val = T.Cast(accum_dtype, Bias[bb, bh, bq, bk])
                        s1 = S_local[i, j] * scale + bias_val
                        if use_cap:
                            s1_cap = s1 * inv_cap
                            ax1_cap = T.abs(s1_cap)
                            z1_cap = T.exp2(-2.0 * log2e * ax1_cap)
                            t1_cap = (1.0 - z1_cap) / (1.0 + z1_cap)
                            s2 = cap * T.if_then_else(s1_cap >= 0.0, t1_cap, -t1_cap)
                        else:
                            s2 = s1
                        s2_local[i, j] = s2
                        s3 = s2 + T.if_then_else(valid, 0.0, neg_big)
                        if normalize_output:
                            s_norm = s3 * log2e - L_tile[i]
                        else:
                            s_norm = s3 - M_tile[i] / log2e
                        S_local[i, j] = T.if_then_else(valid, s_norm, -float("inf"))
                    for i, j in T.Parallel(BM, BN):
                        if normalize_output:
                            P_local[i, j] = T.exp2(S_local[i, j])
                        else:
                            P_local[i, j] = T.exp(S_local[i, j])

                    for i, j in T.Parallel(BM, BN):
                        q_idx = m_iter * BM + i
                        k_idx = kx * BN + j
                        q_c = T.min(q_idx, NQ - 1)
                        k_c = T.min(k_idx, NK - 1)
                        drop = 1.0
                        if use_dropout:
                            linear = T.Cast("int64", (((bz * H + by) * NQ + q_c) * NK + k_c))
                            seed_mix = T.Cast("int64", DropoutSeed[0]) + T.Cast("int64", DropoutSeed[1]) * 65537
                            rnd_i = (linear * 1103515245 + seed_mix * 12345 + 12345) % 2147483647
                            rnd = T.Cast(accum_dtype, rnd_i) * 4.656612875245797e-10
                            drop = T.if_then_else(rnd >= float(dropout_prob), inv_keep_prob, 0.0)
                        Pw_local[i, j] = P_local[i, j] * drop
                    for i, j in T.Parallel(BM, BN):
                        P_shared[i, j] = T.Cast(ts, Pw_local[i, j])
                    T.gemm(P_shared, dO_shared, dV_local, transpose_A=True)

                    T.clear(dP_local)
                    T.gemm(dO_shared, V_shared, dP_local, transpose_B=True)

                    for i, j in T.Parallel(BM, BN):
                        q_idx = m_iter * BM + i
                        k_idx = kx * BN + j
                        q_c = T.min(q_idx, NQ - 1)
                        k_c = T.min(k_idx, NK - 1)
                        drop = 1.0
                        if use_dropout:
                            linear = T.Cast("int64", (((bz * H + by) * NQ + q_c) * NK + k_c))
                            seed_mix = T.Cast("int64", DropoutSeed[0]) + T.Cast("int64", DropoutSeed[1]) * 65537
                            rnd_i = (linear * 1103515245 + seed_mix * 12345 + 12345) % 2147483647
                            rnd = T.Cast(accum_dtype, rnd_i) * 4.656612875245797e-10
                            drop = T.if_then_else(rnd >= float(dropout_prob), inv_keep_prob, 0.0)
                        dpw = dP_local[i, j] * drop
                        if normalize_output:
                            ds3 = P_local[i, j] * (dpw - D_tile[i])
                        else:
                            am_hit = T.Cast(accum_dtype, k_idx) == am_tile[i]
                            ds3 = P_local[i, j] * dpw - T.if_then_else(am_hit, D_tile[i], 0.0)
                        if use_cap:
                            cap_g = 1.0 - (s2_local[i, j] * inv_cap) * (s2_local[i, j] * inv_cap)
                        else:
                            cap_g = 1.0
                        dS_local[i, j] = ds3 * cap_g * scale
                    for i, j in T.Parallel(BM, BN):
                        dS_shared[i, j] = T.Cast(ts, dS_local[i, j])

                    T.gemm(dS_shared, Q_shared, dK_local, transpose_A=True)

            for i, j in T.Parallel(BN, D):
                k_idx = kx * BN + i
                if k_idx < NK:
                    dK[bz, hk, k_idx, j] = dK_local[i, j]
                    dV[bz, hk, k_idx, j] = dV_local[i, j]

    return fa_bwd_dkdv_full


def make_bwd_dq_prim_func_full(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    block_m: int,
    block_n: int,
    softmax_scale: float,
    causal: bool,
    dtype,
    bias_shape: tuple[int, int, int, int],
    bias_dtype,
    use_bias: bool,
    mask_shape: tuple[int, int, int, int],
    mask_dtype,
    use_mask: bool,
    q_segment_shape: tuple[int, int],
    q_segment_dtype,
    kv_segment_shape: tuple[int, int],
    kv_segment_dtype,
    use_segments: bool,
    window: tuple[int, int] | None = None,
    dropout_prob: float = 0.0,
    logits_soft_cap: float | None = None,
    normalize_output: bool = True,
    num_stages: int = 2,
    threads: int = 128,
):
    """Feature-complete FA2 dQ backward.

    Parallelizes over ``(q_block, q_head, batch)`` and loops over K-blocks,
    reading ``K`` / ``V`` at ``kv_head = q_head // G`` for GQA. Re-applies
    bias / soft-cap / mask / dropout in the recompute so dQ matches the
    modified forward; ``normalize_output=False`` subtracts the running max
    ``M`` and carries the ``argmax`` gradient term.

    Returns:
        ``@T.prim_func`` with buffers
        ``(Q, K, V, dO, L, M, Delta, Bias, AttentionMask, QSegmentIds,
        KVSegmentIds, DropoutSeed, dQ)``.
    """
    ts = _dtype_str(dtype)
    bias_ts = _scalar_dtype_str(bias_dtype)
    mask_ts = _scalar_dtype_str(mask_dtype)
    qseg_ts = _scalar_dtype_str(q_segment_dtype)
    kvseg_ts = _scalar_dtype_str(kv_segment_dtype)
    accum_dtype = "float32"
    B, H, HK = batch, num_heads, num_kv_heads
    NQ, NK, D = seq_len_q, seq_len_k, head_dim
    BM, BN = block_m, block_n
    BB, BH, BQ, BK = bias_shape
    MB, MH, MQ, MK = mask_shape
    SB, SQ = q_segment_shape
    SKB, SK = kv_segment_shape
    G = H // HK
    log2e = 1.4426950408889634
    scale = float(softmax_scale)
    use_cap = logits_soft_cap is not None
    cap = float(logits_soft_cap) if use_cap else 1.0
    inv_cap = 1.0 / cap
    use_window = window is not None
    window_left = int(window[0]) if use_window else 0
    window_right = int(window[1]) if use_window else 0
    use_dropout = float(dropout_prob) > 0.0
    keep_prob = 1.0 - float(dropout_prob)
    inv_keep_prob = 1.0 / keep_prob if use_dropout else 1.0
    causal_offset = NK - NQ
    neg_big = -1.0e30
    use_swizzle = _should_swizzle(D, ts)
    if use_swizzle:
        from tilelang.layout import make_swizzled_layout

    @T.prim_func
    def fa_bwd_dq_full(
        Q: T.Tensor((B, H, NQ, D), ts),
        K: T.Tensor((B, HK, NK, D), ts),
        V: T.Tensor((B, HK, NK, D), ts),
        dO: T.Tensor((B, H, NQ, D), ts),
        L: T.Tensor((B, H, NQ), accum_dtype),
        M: T.Tensor((B, H, NQ), accum_dtype),
        AM: T.Tensor((B, H, NQ), accum_dtype),
        Delta: T.Tensor((B, H, NQ), accum_dtype),
        Bias: T.Tensor((BB, BH, BQ, BK), bias_ts),
        AttentionMask: T.Tensor((MB, MH, MQ, MK), mask_ts),
        QSegmentIds: T.Tensor((SB, SQ), qseg_ts),
        KVSegmentIds: T.Tensor((SKB, SK), kvseg_ts),
        DropoutSeed: T.Tensor((2,), "uint32"),
        dQ: T.Tensor((B, H, NQ, D), ts),
    ):
        with T.Kernel(T.ceildiv(NQ, BM), H, B, threads=threads) as (mx, by, bz):
            kv_head = by // G
            Q_shared = T.alloc_shared((BM, D), ts)
            dO_shared = T.alloc_shared((BM, D), ts)
            K_shared = T.alloc_shared((BN, D), ts)
            V_shared = T.alloc_shared((BN, D), ts)

            S_local = T.alloc_fragment((BM, BN), accum_dtype)
            P_local = T.alloc_fragment((BM, BN), accum_dtype)
            s2_local = T.alloc_fragment((BM, BN), accum_dtype)
            dP_local = T.alloc_fragment((BM, BN), accum_dtype)
            dS_local = T.alloc_fragment((BM, BN), accum_dtype)
            dS_shared = T.alloc_shared((BM, BN), ts)
            dQ_local = T.alloc_fragment((BM, D), accum_dtype)
            L_tile = T.alloc_fragment((BM,), accum_dtype)
            M_tile = T.alloc_fragment((BM,), accum_dtype)
            D_tile = T.alloc_fragment((BM,), accum_dtype)
            am_tile = T.alloc_fragment((BM,), accum_dtype)
            _hk_ref = T.alloc_fragment((HK,), accum_dtype)
            _bias_dtype_ref = T.alloc_fragment((1,), bias_ts)
            _mask_dtype_ref = T.alloc_fragment((1,), mask_ts)
            _qseg_dtype_ref = T.alloc_fragment((1,), qseg_ts)
            _kvseg_dtype_ref = T.alloc_fragment((1,), kvseg_ts)
            _shape_ref = T.alloc_fragment((1,), accum_dtype)
            _shape_ref[0] = T.Cast(
                accum_dtype,
                BB + BH + BQ + BK + MB + MH + MQ + MK + SB + SQ + SKB + SK,
            )

            if use_swizzle:
                T.annotate_layout(
                    {
                        Q_shared: make_swizzled_layout(Q_shared),
                        dO_shared: make_swizzled_layout(dO_shared),
                        K_shared: make_swizzled_layout(K_shared),
                        V_shared: make_swizzled_layout(V_shared),
                    }
                )

            T.copy(Q[bz, by, mx * BM : (mx + 1) * BM, :], Q_shared)
            T.copy(dO[bz, by, mx * BM : (mx + 1) * BM, :], dO_shared)
            T.fill(dQ_local, 0)
            for i in T.Parallel(BM):
                q_idx = mx * BM + i
                L_tile[i] = T.if_then_else(q_idx < NQ, L[bz, by, q_idx], 0.0)
                M_tile[i] = T.if_then_else(q_idx < NQ, M[bz, by, q_idx], 0.0)
                D_tile[i] = T.if_then_else(q_idx < NQ, Delta[bz, by, q_idx], 0.0)
                am_tile[i] = T.if_then_else(q_idx < NQ, AM[bz, by, q_idx], -1.0)

            if causal:
                k_end_excl = T.ceildiv(T.min(NK, (mx + 1) * BM + causal_offset), BN)
                k_end_excl = T.max(0, k_end_excl)
            else:
                k_end_excl = T.ceildiv(NK, BN)

            for k_iter in T.Pipelined(k_end_excl, num_stages=num_stages):
                T.copy(K[bz, kv_head, k_iter * BN : (k_iter + 1) * BN, :], K_shared)
                T.copy(V[bz, kv_head, k_iter * BN : (k_iter + 1) * BN, :], V_shared)

                T.clear(S_local)
                T.gemm(Q_shared, K_shared, S_local, transpose_B=True)

                for i, j in T.Parallel(BM, BN):
                    q_idx = mx * BM + i
                    k_idx = k_iter * BN + j
                    q_c = T.min(q_idx, NQ - 1)
                    k_c = T.min(k_idx, NK - 1)
                    valid = (q_idx < NQ) & (k_idx < NK)
                    if causal:
                        valid = valid & (k_idx <= q_idx + causal_offset)
                    if use_mask:
                        mb = 0 if MB == 1 else bz
                        mh = 0 if MH == 1 else by
                        mq = 0 if MQ == 1 else q_c
                        mk = 0 if MK == 1 else k_c
                        valid = valid & (T.Cast("int32", AttentionMask[mb, mh, mq, mk]) != 0)
                    if use_window:
                        diff = k_idx - q_idx
                        valid = valid & (diff >= -window_left) & (diff <= window_right)
                    if use_segments:
                        sb = 0 if SB == 1 else bz
                        skb = 0 if SKB == 1 else bz
                        qseg = T.Cast("int64", QSegmentIds[sb, q_c])
                        kseg = T.Cast("int64", KVSegmentIds[skb, k_c])
                        valid = valid & (qseg == kseg) & (qseg >= 0)
                    bias_val = 0.0
                    if use_bias:
                        bb = 0 if BB == 1 else bz
                        bh = 0 if BH == 1 else by
                        bq = 0 if BQ == 1 else q_c
                        bk = 0 if BK == 1 else k_c
                        bias_val = T.Cast(accum_dtype, Bias[bb, bh, bq, bk])
                    s1 = S_local[i, j] * scale + bias_val
                    if use_cap:
                        s1_cap = s1 * inv_cap
                        ax1_cap = T.abs(s1_cap)
                        z1_cap = T.exp2(-2.0 * log2e * ax1_cap)
                        t1_cap = (1.0 - z1_cap) / (1.0 + z1_cap)
                        s2 = cap * T.if_then_else(s1_cap >= 0.0, t1_cap, -t1_cap)
                    else:
                        s2 = s1
                    s2_local[i, j] = s2
                    s3 = s2 + T.if_then_else(valid, 0.0, neg_big)
                    if normalize_output:
                        s_norm = s3 * log2e - L_tile[i]
                    else:
                        s_norm = s3 - M_tile[i] / log2e
                    S_local[i, j] = T.if_then_else(valid, s_norm, -float("inf"))
                for i, j in T.Parallel(BM, BN):
                    if normalize_output:
                        P_local[i, j] = T.exp2(S_local[i, j])
                    else:
                        P_local[i, j] = T.exp(S_local[i, j])

                T.clear(dP_local)
                T.gemm(dO_shared, V_shared, dP_local, transpose_B=True)

                for i, j in T.Parallel(BM, BN):
                    q_idx = mx * BM + i
                    k_idx = k_iter * BN + j
                    q_c = T.min(q_idx, NQ - 1)
                    k_c = T.min(k_idx, NK - 1)
                    drop = 1.0
                    if use_dropout:
                        linear = T.Cast("int64", (((bz * H + by) * NQ + q_c) * NK + k_c))
                        seed_mix = T.Cast("int64", DropoutSeed[0]) + T.Cast("int64", DropoutSeed[1]) * 65537
                        rnd_i = (linear * 1103515245 + seed_mix * 12345 + 12345) % 2147483647
                        rnd = T.Cast(accum_dtype, rnd_i) * 4.656612875245797e-10
                        drop = T.if_then_else(rnd >= float(dropout_prob), inv_keep_prob, 0.0)
                    dpw = dP_local[i, j] * drop
                    if normalize_output:
                        ds3 = P_local[i, j] * (dpw - D_tile[i])
                    else:
                        am_hit = T.Cast(accum_dtype, k_idx) == am_tile[i]
                        ds3 = P_local[i, j] * dpw - T.if_then_else(am_hit, D_tile[i], 0.0)
                    if use_cap:
                        cap_g = 1.0 - (s2_local[i, j] * inv_cap) * (s2_local[i, j] * inv_cap)
                    else:
                        cap_g = 1.0
                    dS_local[i, j] = ds3 * cap_g * scale
                for i, j in T.Parallel(BM, BN):
                    dS_shared[i, j] = T.Cast(ts, dS_local[i, j])

                T.gemm(dS_shared, K_shared, dQ_local)

            for i, j in T.Parallel(BM, D):
                q_idx = mx * BM + i
                if q_idx < NQ:
                    dQ[bz, by, q_idx, j] = T.Cast(ts, dQ_local[i, j])

    return fa_bwd_dq_full
