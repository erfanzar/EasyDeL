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

"""TileLang prim_funcs for SOTA Chunked Per-Channel-Decay KDA (Kimi Linear / GLM-5.3-Flash).

Implements the exact chunked per-channel-decay KDA recurrence::

    S_t = diag(exp(g_t)) S_{t-1} + k_t (beta_t (v_t - k_t^T diag(exp(g_t)) S_{t-1}))^T
    o_t = S_t^T q_t

with per-channel log-decay ``g_t in R^K`` (``<= 0``), optional L2 normalization,
packed-row ``segment_ids`` (with ``continue_initial_state`` reset/continuation
semantics), optional per-chunk ``chunk_states`` output (fully differentiable),
and two Tensor-Core precision modes:

* ``precision="default"``: single-pass BF16 Tensor-Core ``T.gemm`` for the main
  WY/state/output/adjoint contractions, with ``bf16x3`` on the pairwise decay
  contractions and exact FP32 on ``T = (I + A)^{-1}`` (matching Pallas's
  ``companion_precision`` stability budget).
* ``precision="highest"``: 3-pass BF16 residual-split Tensor-Core ``T.gemm``
  (``bf16x3``: ``A_hi@B_hi + A_hi@B_lo + A_lo@B_hi``) across every dot,
  achieving ``< 1e-5`` FP32 accuracy entirely on BF16 Tensor Cores.

Key algorithmic innovation — **Unconditionally-Stable 2-Level Packed WGMMA
Block-16 Per-Channel Decay Factoring**:
Inside every ``BT=64`` chunk, all 6 off-diagonal ``16x16`` blocks of BOTH
``pair`` and ``attn_qk`` are factored around block-start reference rows
``r_p = gc[p * 16]`` so EVERY exponential argument satisfies ``<= 0``
(factors strictly in ``(0, 1]`` — zero overflow even at ``g = -1000``, with or
without ``decay_lower_bound``!) and executed as just TWO full-warpgroup
``(64, 32, BK)`` ``T.gemm`` calls. The 4 diagonal ``16x16`` triangles run in
exact IEEE FP32. Unit lower-triangular inversion ``T = (I + A)^{-1}`` runs in
exact IEEE FP32 inside SMEM via 16x16 forward substitution + block merges (zero
HBM roundtrips).

All kernels keep ``Beta`` and ``Decay`` in ``float32`` (preserving precision
when ``Q/K/V`` are ``bfloat16``), avoid 1D-fragment indexing inside 2D
``T.Parallel``, avoid in-place ``T.alloc_shared`` RMW, avoid runtime ``if``
wrapping ``T.Parallel``/``T.sync_threads``, avoid ``ast.IfExp`` inside
``@T.prim_func``, and keep per-CTA SMEM ``<= 90 KB`` so TileLang 0.1.9 lowers
cleanly on SM100/B300.
"""

import math

import jax.numpy as jnp
import tilelang.language as T

_LOG2E: float = 1.4426950408889634


def _dtype_str(dtype) -> str:
    """Convert a NumPy/JAX floating dtype to its TileLang string identifier."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang kda_chunk: {dtype}")
    return mapping[canonical]


def make_kda_init_state_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    dtype,
    threads: int = 128,
):
    """Build a TileLang prim_func allocating a zero float32 state ``(B, H, K, V)``."""
    ts = _dtype_str(dtype)
    accum = "float32"
    B, H, L, Kd, Vd = batch, num_heads, seq_len, k_dim, v_dim

    @T.prim_func
    def kda_init_state(
        Q: T.Tensor((B, H, L, Kd), ts),
        H0: T.Tensor((B, H, Kd, Vd), accum),
    ):
        with T.Kernel(H, B, threads=threads) as (hx, bx):
            _ref = T.alloc_fragment((1,), ts)
            _lref = T.alloc_fragment((1,), accum)
            _ref[0] = Q[0, 0, 0, 0]
            _lref[0] = L
            for i, j in T.Parallel(Kd, Vd):
                H0[bx, hx, i, j] = 0.0

    return kda_init_state


def make_kda_build_local_run_prim_func(
    *,
    batch: int,
    seq_len: int,
    seg_len: int,
    block_t: int,
    continue_initial_state: bool,
):
    """Build a TileLang prim_func computing per-token ``LocalRun`` and ``Valid`` from ``SegIds``.

    Handles ``seg_len != seq_len`` (truncating or ``-1``-padding) identically to
    :func:`ejkernel.kernels._xla.kda_chunk._xla_impl.local_run_index`.
    """
    B, L, L_seg, BT = batch, seq_len, seg_len, block_t
    NC = (L + BT - 1) // BT
    S_pad = NC * BT
    has_seg_elems = L_seg > 0
    L_seg_t = L_seg if has_seg_elems else 1

    @T.prim_func
    def kda_build_local_run(
        SegIds: T.Tensor((B, L_seg_t), "int32"),
        LocalRun: T.Tensor((B, S_pad), "int32"),
        Valid: T.Tensor((B, S_pad), "int32"),
    ):
        with T.Kernel(B, threads=32) as (bx,):
            cur_run = T.alloc_fragment((1,), "int32")
            prev_seg = T.alloc_fragment((1,), "int32")
            has_valid = T.alloc_fragment((1,), "int32")
            run_prev = T.alloc_fragment((1,), "int32")
            last_run = T.alloc_fragment((1,), "int32")

            if continue_initial_state:
                cur_run[0] = 1
                prev_seg[0] = -1
                has_valid[0] = 0
                run_prev[0] = 1
            else:
                cur_run[0] = 0
                prev_seg[0] = -2147483647
                has_valid[0] = 0
                run_prev[0] = 0
            last_run[0] = 1

            for cx in T.serial(NC):
                for i in T.serial(BT):
                    t = cx * BT + i
                    if t < L:
                        if has_seg_elems:
                            s = T.if_then_else(t < L_seg, SegIds[bx, T.min(t, L_seg - 1)], -1)
                        else:
                            s = -1
                        is_v = T.if_then_else(s >= 0, 1, 0)
                        Valid[bx, t] = is_v
                        if continue_initial_state:
                            if is_v == 1:
                                if (has_valid[0] == 1) & (s != prev_seg[0]):
                                    cur_run[0] = cur_run[0] + 1
                                prev_seg[0] = s
                                has_valid[0] = 1
                        else:
                            if (t == 0) | (s != prev_seg[0]):
                                cur_run[0] = cur_run[0] + 1
                            prev_seg[0] = s
                        last_run[0] = cur_run[0]
                    else:
                        Valid[bx, t] = 0
                    LocalRun[bx, t] = last_run[0] - run_prev[0]
                run_prev[0] = last_run[0]

    return kda_build_local_run


def make_kda_build_serial_meta_prim_func(
    *,
    batch: int,
    seq_len: int,
    seg_len: int,
    continue_initial_state: bool,
):
    """Build a TileLang prim_func computing ``ResetFlags`` and ``Valid`` ``(B, L)`` for serial KDA.

    Uses O(1) shared memory regardless of ``seq_len``.
    """
    B, L, L_seg = batch, seq_len, seg_len
    has_seg_elems = L_seg > 0
    L_seg_t = L_seg if has_seg_elems else 1

    @T.prim_func
    def kda_build_serial_meta(
        SegIds: T.Tensor((B, L_seg_t), "int32"),
        ResetFlags: T.Tensor((B, L), "int32"),
        Valid: T.Tensor((B, L), "int32"),
    ):
        with T.Kernel(B, threads=32) as (bx,):
            prev_seg = T.alloc_fragment((1,), "int32")
            has_valid = T.alloc_fragment((1,), "int32")
            prev_seg[0] = -1
            has_valid[0] = 0

            for t in T.serial(L):
                if has_seg_elems:
                    s = T.if_then_else(t < L_seg, SegIds[bx, T.min(t, L_seg - 1)], -1)
                else:
                    s = -1
                is_v = T.if_then_else(s >= 0, 1, 0)
                Valid[bx, t] = is_v
                if continue_initial_state:
                    rst = T.if_then_else((is_v == 1) & (has_valid[0] == 1) & (s != prev_seg[0]), 1, 0)
                    if is_v == 1:
                        prev_seg[0] = s
                        has_valid[0] = 1
                    ResetFlags[bx, t] = rst
                else:
                    rst = T.if_then_else((t > 0) & (s != prev_seg[0]), 1, 0)
                    prev_seg[0] = s
                    ResetFlags[bx, t] = rst

    return kda_build_serial_meta


# ==============================================================================
# STAGE 1: CHUNK WY PREP WITH 2-LEVEL PACKED WGMMA BLOCK-16 PER-CHANNEL DECAY
# ==============================================================================


def make_kda_chunk_wy_prep_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    use_qk_l2norm: bool,
    use_seg: bool,
    high_prec: bool,
    dtype,
    threads: int = 128,
):
    """Stage 1: Per-channel prefix sums, 2-level packed WGMMA ``pair`` & ``attn_qk``, FP32 ``T``, ``W``, ``U``.

    Grid: ``T.Kernel(NC, H, B)``.
    Every exponential argument is guaranteed ``<= 0`` (factors in ``(0, 1]``).
    ``pair`` & ``attn_qk`` always use ``bf16x3`` for exact conditioning of
    ``T = (I + A)^{-1}``; ``W`` and ``U`` use ``bf16x3`` when ``high_prec=True``
    and single-pass ``bf16`` when ``high_prec=False``.
    """
    ts = _dtype_str(dtype)
    bf = "bfloat16"
    accum = "float32"
    B, H, L, Kd, Vd = batch, num_heads, seq_len, k_dim, v_dim
    BT = block_t
    NC = (L + BT - 1) // BT
    S_pad = NC * BT
    BK = 32
    BV = 32
    NB16 = BT // 16
    N32 = BT // 32
    scale = 1.0 / math.sqrt(Kd)
    lr_shape = (B, S_pad) if use_seg else (B, H, L, Kd)
    lr_dtype = "int32" if use_seg else ts

    @T.prim_func
    def kda_chunk_wy_prep(
        Q: T.Tensor((B, H, L, Kd), ts),
        K: T.Tensor((B, H, L, Kd), ts),
        V: T.Tensor((B, H, L, Vd), ts),
        Beta: T.Tensor((B, H, L), accum),
        Decay: T.Tensor((B, H, L, Kd), accum),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        Valid: T.Tensor(lr_shape, lr_dtype),
        W: T.Tensor((B, H, S_pad, Kd), accum),
        U: T.Tensor((B, H, S_pad, Vd), accum),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        T_mat: T.Tensor((B, H, S_pad, BT), accum),
        Attn_qk: T.Tensor((B, H, S_pad, BT), accum),
        Q_hat: T.Tensor((B, H, S_pad, Kd), accum),
        K_hat: T.Tensor((B, H, S_pad, Kd), accum),
        Q_inv: T.Tensor((B, H, S_pad), accum),
        K_inv: T.Tensor((B, H, S_pad), accum),
    ):
        with T.Kernel(NC, H, B, threads=threads) as (cx, hx, bx):
            t_base = cx * BT

            beta_s = T.alloc_shared((BT,), accum)
            q_inv_s = T.alloc_shared((BT,), accum)
            k_inv_s = T.alloc_shared((BT,), accum)
            lr_s = T.alloc_shared((BT,), "int32")
            val_s = T.alloc_shared((BT,), "int32")

            # FP32 shared buffers for inverse & per-channel cumsum (total SMEM <= 90 KB)
            A_s = T.alloc_shared((BT, BT), accum)
            T_s = T.alloc_shared((BT, BT), accum)
            M_s = T.alloc_shared((32, 32), accum)
            gc_a_s = T.alloc_shared((BT, BK), accum)
            gc_b_s = T.alloc_shared((BT, BK), accum)
            K_s = T.alloc_shared((BT, BK), accum)

            # BF16 Tensor-Core GEMM operand tiles (L/R lo always allocated for bf16x3 pair stability)
            T_hi_sh = T.alloc_shared((BT, BT), bf)
            L_hi_sh = T.alloc_shared((BT, BK), bf)
            L_lo_sh = T.alloc_shared((BT, BK), bf)
            R_hi_sh = T.alloc_shared((32, BK), bf)
            R_lo_sh = T.alloc_shared((32, BK), bf)
            if high_prec:
                T_lo_sh = T.alloc_shared((BT, BT), bf)

            # Register fragments
            C1_f = T.alloc_fragment((BT, 32), accum)
            if BT == 64:
                C2_f = T.alloc_fragment((BT, 32), accum)
            diag_pair_f = T.alloc_fragment((BT, 16), accum)
            diag_aqk_f = T.alloc_fragment((BT, 16), accum)
            W_f = T.alloc_fragment((BT, BK), accum)
            U_f = T.alloc_fragment((BT, BV), accum)
            row_acc = T.alloc_fragment((NB16, 16), accum)
            M1_f = T.alloc_fragment((N32 * 16, 16), accum)
            M2_f = T.alloc_fragment((32, 32), accum)
            sq_q_f = T.alloc_fragment((BT, BK), accum)
            sq_k_f = T.alloc_fragment((BT, BK), accum)
            q_norm_f = T.alloc_fragment((BT,), accum)
            k_norm_f = T.alloc_fragment((BT,), accum)
            q_sum_f = T.alloc_fragment((BT,), accum)
            k_sum_f = T.alloc_fragment((BT,), accum)

            # 1. Load metadata & beta (avoiding same-loop read+write of val_s)
            for i in T.Parallel(BT):
                t = t_base + i
                if use_seg:
                    lr_s[i] = LocalRun[bx, t]
                    live_i = Valid[bx, t]
                else:
                    lr_s[i] = 0
                    live_i = T.if_then_else(t < L, 1, 0)
                val_s[i] = live_i
                beta_s[i] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
            T.sync_threads()

            # 2. Compute L2 norms of Q and K across tiled Kd
            if use_qk_l2norm:
                T.clear(q_sum_f)
                T.clear(k_sum_f)
                for kb in T.serial(Kd // BK):
                    k_base = kb * BK
                    for i, d in T.Parallel(BT, BK):
                        t = t_base + i
                        is_live = val_s[i] != 0
                        qv = T.if_then_else(is_live, T.Cast(accum, Q[bx, hx, T.min(t, L - 1), k_base + d]), 0.0)
                        kv = T.if_then_else(is_live, T.Cast(accum, K[bx, hx, T.min(t, L - 1), k_base + d]), 0.0)
                        sq_q_f[i, d] = qv * qv
                        sq_k_f[i, d] = kv * kv
                    T.reduce_sum(sq_q_f, q_norm_f, dim=1, clear=True)
                    T.reduce_sum(sq_k_f, k_norm_f, dim=1, clear=True)
                    for i in T.Parallel(BT):
                        q_sum_f[i] = q_sum_f[i] + q_norm_f[i]
                        k_sum_f[i] = k_sum_f[i] + k_norm_f[i]
                for i in T.Parallel(BT):
                    is_live = val_s[i] != 0
                    qi = T.if_then_else(is_live, 1.0 / T.sqrt(q_sum_f[i] + 1e-6), 1.0)
                    ki = T.if_then_else(is_live, 1.0 / T.sqrt(k_sum_f[i] + 1e-6), 1.0)
                    q_inv_s[i] = qi
                    k_inv_s[i] = ki
                    Q_inv[bx, hx, t_base + i] = qi
                    K_inv[bx, hx, t_base + i] = ki
            else:
                for i in T.Parallel(BT):
                    q_inv_s[i] = 1.0
                    k_inv_s[i] = 1.0
                    Q_inv[bx, hx, t_base + i] = 1.0
                    K_inv[bx, hx, t_base + i] = 1.0
            T.sync_threads()

            # 3. Accumulate 2-level packed WGMMA off-diagonal blocks + exact 16x16 diagonals across kb tiles
            T.clear(C1_f)
            if BT == 64:
                T.clear(C2_f)
            T.clear(diag_pair_f)
            T.clear(diag_aqk_f)

            for kb in T.serial(Kd // BK):
                k_base = kb * BK
                for i, d in T.Parallel(BT, BK):
                    t = t_base + i
                    is_live = val_s[i] != 0
                    qv = T.if_then_else(
                        is_live,
                        T.Cast(accum, Q[bx, hx, T.min(t, L - 1), k_base + d]) * q_inv_s[i] * scale,
                        0.0,
                    )
                    kv = T.if_then_else(
                        is_live,
                        T.Cast(accum, K[bx, hx, T.min(t, L - 1), k_base + d]) * k_inv_s[i],
                        0.0,
                    )
                    gv = T.if_then_else(is_live, Decay[bx, hx, T.min(t, L - 1), k_base + d], 0.0)
                    Q_hat[bx, hx, t_base + i, k_base + d] = qv
                    K_hat[bx, hx, t_base + i, k_base + d] = kv
                    K_s[i, d] = kv
                    gc_a_s[i, d] = gv
                T.sync_threads()

                # 2D Ping-Pong Hillis-Steele per-channel prefix sum along axis 0
                for i, d in T.Parallel(BT, BK):
                    gc_b_s[i, d] = T.if_then_else(i >= 1, gc_a_s[i, d] + gc_a_s[T.max(i - 1, 0), d], gc_a_s[i, d])
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    gc_a_s[i, d] = T.if_then_else(i >= 2, gc_b_s[i, d] + gc_b_s[T.max(i - 2, 0), d], gc_b_s[i, d])
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    gc_b_s[i, d] = T.if_then_else(i >= 4, gc_a_s[i, d] + gc_a_s[T.max(i - 4, 0), d], gc_a_s[i, d])
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    gc_a_s[i, d] = T.if_then_else(i >= 8, gc_b_s[i, d] + gc_b_s[T.max(i - 8, 0), d], gc_b_s[i, d])
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    gc_b_s[i, d] = T.if_then_else(i >= 16, gc_a_s[i, d] + gc_a_s[T.max(i - 16, 0), d], gc_a_s[i, d])
                T.sync_threads()
                if BT == 64:
                    for i, d in T.Parallel(BT, BK):
                        gc_a_s[i, d] = T.if_then_else(i >= 32, gc_b_s[i, d] + gc_b_s[T.max(i - 32, 0), d], gc_b_s[i, d])
                    T.sync_threads()
                else:
                    for i, d in T.Parallel(BT, BK):
                        gc_a_s[i, d] = gc_b_s[i, d]
                    T.sync_threads()

                for i, d in T.Parallel(BT, BK):
                    G_cs[bx, hx, t_base + i, k_base + d] = gc_a_s[i, d]

                if BT == 64:
                    # GEMM #1 (64, 32, BK): rows 32..63 vs cols 0..31 around r32 = gc[32]
                    for i, d in T.Parallel(64, BK):
                        src_r = 32 + (i % 32)
                        a32 = T.exp(T.min(gc_a_s[src_r, d] - gc_a_s[32, d], 0.0))
                        val = T.if_then_else(
                            i < 32,
                            K_s[src_r, d] * beta_s[src_r] * a32,
                            Q_hat[bx, hx, t_base + src_r, k_base + d] * a32,
                        )
                        hi = T.Cast(bf, val)
                        L_hi_sh[i, d] = hi
                        L_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, hi))
                    for j, d in T.Parallel(32, BK):
                        b32 = T.exp(T.min(gc_a_s[32, d] - gc_a_s[j, d], 0.0))
                        val = K_s[j, d] * b32
                        hi = T.Cast(bf, val)
                        R_hi_sh[j, d] = hi
                        R_lo_sh[j, d] = T.Cast(bf, val - T.Cast(accum, hi))
                    T.sync_threads()
                    T.gemm(L_hi_sh, R_hi_sh, C1_f, transpose_B=True)
                    T.gemm(L_hi_sh, R_lo_sh, C1_f, transpose_B=True)
                    T.gemm(L_lo_sh, R_hi_sh, C1_f, transpose_B=True)
                    T.sync_threads()

                    # GEMM #2 (64, 32, BK): (16:32, 0:16) around r1=gc[16] AND (48:64, 32:48) around r3=gc[48]
                    for i, d in T.Parallel(64, BK):
                        grp = i // 32
                        is_q = (i % 32) >= 16
                        off = i % 16
                        ref_r = T.if_then_else(grp == 0, 16, 48)
                        src_r = ref_r + off
                        af = T.exp(T.min(gc_a_s[src_r, d] - gc_a_s[ref_r, d], 0.0))
                        val = T.if_then_else(
                            is_q,
                            Q_hat[bx, hx, t_base + src_r, k_base + d] * af,
                            K_s[src_r, d] * beta_s[src_r] * af,
                        )
                        hi = T.Cast(bf, val)
                        L_hi_sh[i, d] = hi
                        L_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, hi))
                    for j, d in T.Parallel(32, BK):
                        grp = j // 16
                        off = j % 16
                        ref_r = T.if_then_else(grp == 0, 16, 48)
                        src_c = T.if_then_else(grp == 0, off, 32 + off)
                        bfac = T.exp(T.min(gc_a_s[ref_r, d] - gc_a_s[src_c, d], 0.0))
                        val = K_s[src_c, d] * bfac
                        hi = T.Cast(bf, val)
                        R_hi_sh[j, d] = hi
                        R_lo_sh[j, d] = T.Cast(bf, val - T.Cast(accum, hi))
                    T.sync_threads()
                    T.gemm(L_hi_sh, R_hi_sh, C2_f, transpose_B=True)
                    T.gemm(L_hi_sh, R_lo_sh, C2_f, transpose_B=True)
                    T.gemm(L_lo_sh, R_hi_sh, C2_f, transpose_B=True)
                    T.sync_threads()
                else:
                    # BT == 32: single (32, 32, BK) GEMM for (16:32, 0:16) around r1 = gc[16]
                    for i, d in T.Parallel(32, BK):
                        is_q = i >= 16
                        src_r = 16 + (i % 16)
                        af = T.exp(T.min(gc_a_s[src_r, d] - gc_a_s[16, d], 0.0))
                        val = T.if_then_else(
                            is_q,
                            Q_hat[bx, hx, t_base + src_r, k_base + d] * af,
                            K_s[src_r, d] * beta_s[src_r] * af,
                        )
                        hi = T.Cast(bf, val)
                        L_hi_sh[i, d] = hi
                        L_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, hi))
                    for j, d in T.Parallel(32, BK):
                        in_c = j < 16
                        src_c = T.min(j, 15)
                        bfac = T.if_then_else(in_c, T.exp(T.min(gc_a_s[16, d] - gc_a_s[src_c, d], 0.0)), 0.0)
                        val = K_s[src_c, d] * bfac
                        hi = T.Cast(bf, val)
                        R_hi_sh[j, d] = hi
                        R_lo_sh[j, d] = T.Cast(bf, val - T.Cast(accum, hi))
                    T.sync_threads()
                    T.gemm(L_hi_sh, R_hi_sh, C1_f, transpose_B=True)
                    T.gemm(L_hi_sh, R_lo_sh, C1_f, transpose_B=True)
                    T.gemm(L_lo_sh, R_hi_sh, C1_f, transpose_B=True)
                    T.sync_threads()

                # Exact IEEE FP32 diagonal 16x16 triangles (32 steps over BK)
                for m in T.serial(BK):
                    for i, c in T.Parallel(BT, 16):
                        j = (i // 16) * 16 + c
                        if c <= (i % 16):
                            e = T.exp(T.min(gc_a_s[i, m] - gc_a_s[j, m], 0.0))
                            ke = K_s[j, m] * e
                            diag_pair_f[i, c] = diag_pair_f[i, c] + K_s[i, m] * beta_s[i] * ke
                            diag_aqk_f[i, c] = diag_aqk_f[i, c] + Q_hat[bx, hx, t_base + i, k_base + m] * ke
                T.sync_threads()

            # 4. Assemble A_s (strict lower + same_run) and write Attn_qk (incl lower + same_run)
            for i, j in T.Parallel(BT, BT):
                A_s[i, j] = 0.0
                T_s[i, j] = T.if_then_else(i == j, 1.0, 0.0)
                Attn_qk[bx, hx, t_base + i, j] = 0.0
            T.sync_threads()

            if BT == 64:
                for i, j in T.Parallel(64, 32):
                    if i < 32:
                        row = 32 + i
                        va = C1_f[i, j]
                        if use_seg:
                            va = T.if_then_else(lr_s[row] == lr_s[j], va, 0.0)
                        A_s[row, j] = va
                    else:
                        row = i
                        vq = C1_f[i, j]
                        if use_seg:
                            vq = T.if_then_else(lr_s[row] == lr_s[j], vq, 0.0)
                        Attn_qk[bx, hx, t_base + row, j] = vq
                for i, j in T.Parallel(64, 32):
                    if (i < 16) & (j < 16):
                        row = 16 + i
                        va = C2_f[i, j]
                        if use_seg:
                            va = T.if_then_else(lr_s[row] == lr_s[j], va, 0.0)
                        A_s[row, j] = va
                    if (i >= 16) & (i < 32) & (j < 16):
                        row = i
                        vq = C2_f[i, j]
                        if use_seg:
                            vq = T.if_then_else(lr_s[row] == lr_s[j], vq, 0.0)
                        Attn_qk[bx, hx, t_base + row, j] = vq
                    if (i >= 32) & (i < 48) & (j >= 16):
                        row = 48 + (i - 32)
                        col = 32 + (j - 16)
                        va = C2_f[i, j]
                        if use_seg:
                            va = T.if_then_else(lr_s[row] == lr_s[col], va, 0.0)
                        A_s[row, col] = va
                    if (i >= 48) & (j >= 16):
                        row = i
                        col = 32 + (j - 16)
                        vq = C2_f[i, j]
                        if use_seg:
                            vq = T.if_then_else(lr_s[row] == lr_s[col], vq, 0.0)
                        Attn_qk[bx, hx, t_base + row, col] = vq
            else:
                for i, j in T.Parallel(32, 32):
                    if (i < 16) & (j < 16):
                        row = 16 + i
                        va = C1_f[i, j]
                        if use_seg:
                            va = T.if_then_else(lr_s[row] == lr_s[j], va, 0.0)
                        A_s[row, j] = va
                    if (i >= 16) & (j < 16):
                        row = i
                        vq = C1_f[i, j]
                        if use_seg:
                            vq = T.if_then_else(lr_s[row] == lr_s[j], vq, 0.0)
                        Attn_qk[bx, hx, t_base + row, j] = vq

            for i, c in T.Parallel(BT, 16):
                col = (i // 16) * 16 + c
                if c < (i % 16):
                    va = diag_pair_f[i, c]
                    if use_seg:
                        va = T.if_then_else(lr_s[i] == lr_s[col], va, 0.0)
                    A_s[i, col] = va
                if c <= (i % 16):
                    vq = diag_aqk_f[i, c]
                    if use_seg:
                        vq = T.if_then_else(lr_s[i] == lr_s[col], vq, 0.0)
                    Attn_qk[bx, hx, t_base + i, col] = vq
            T.sync_threads()

            # 5. Exact IEEE FP32 unit lower-triangular inverse T_s = (I + A_s)^{-1} inside SMEM
            for r0 in T.serial(15):
                r = r0 + 1
                T.clear(row_acc)
                for m in T.serial(16):
                    for b, c in T.Parallel(NB16, 16):
                        row_acc[b, c] = row_acc[b, c] - A_s[b * 16 + r, b * 16 + m] * T_s[b * 16 + m, b * 16 + c]
                for b, c in T.Parallel(NB16, 16):
                    if c < r:
                        T_s[b * 16 + r, b * 16 + c] = row_acc[b, c]
                T.sync_threads()

            T.clear(M1_f)
            for m in T.serial(16):
                for rc, c in T.Parallel(N32 * 16, 16):
                    b = rc // 16
                    r = rc % 16
                    M1_f[rc, c] = M1_f[rc, c] + A_s[b * 32 + 16 + r, b * 32 + m] * T_s[b * 32 + m, b * 32 + c]
            for rc, c in T.Parallel(N32 * 16, 16):
                M_s[rc, c] = M1_f[rc, c]
            T.sync_threads()
            T.clear(M1_f)
            for m in T.serial(16):
                for rc, c in T.Parallel(N32 * 16, 16):
                    b = rc // 16
                    r = rc % 16
                    M1_f[rc, c] = M1_f[rc, c] - T_s[b * 32 + 16 + r, b * 32 + 16 + m] * M_s[b * 16 + m, c]
            for rc, c in T.Parallel(N32 * 16, 16):
                b = rc // 16
                r = rc % 16
                T_s[b * 32 + 16 + r, b * 32 + c] = M1_f[rc, c]
            T.sync_threads()

            if BT == 64:
                T.clear(M2_f)
                for m in T.serial(32):
                    for r, c in T.Parallel(32, 32):
                        M2_f[r, c] = M2_f[r, c] + A_s[32 + r, m] * T_s[m, c]
                for r, c in T.Parallel(32, 32):
                    M_s[r, c] = M2_f[r, c]
                T.sync_threads()
                T.clear(M2_f)
                for m in T.serial(32):
                    for r, c in T.Parallel(32, 32):
                        M2_f[r, c] = M2_f[r, c] - T_s[32 + r, 32 + m] * M_s[m, c]
                for r, c in T.Parallel(32, 32):
                    T_s[32 + r, c] = M2_f[r, c]
                T.sync_threads()

            for i, j in T.Parallel(BT, BT):
                tv = T_s[i, j]
                T_mat[bx, hx, t_base + i, j] = tv
                thi = T.Cast(bf, tv)
                T_hi_sh[i, j] = thi
                if high_prec:
                    T_lo_sh[i, j] = T.Cast(bf, tv - T.Cast(accum, thi))
            T.sync_threads()

            # 6. WY factor W = T @ (beta * exp(gc) * K_hat) via Tensor-Core T.gemm
            for kb in T.serial(Kd // BK):
                k_base = kb * BK
                for i, d in T.Parallel(BT, BK):
                    val = (
                        K_hat[bx, hx, t_base + i, k_base + d]
                        * beta_s[i]
                        * T.exp(T.min(G_cs[bx, hx, t_base + i, k_base + d], 0.0))
                    )
                    hi = T.Cast(bf, val)
                    L_hi_sh[i, d] = hi
                    if high_prec:
                        L_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, hi))
                T.sync_threads()
                T.clear(W_f)
                T.gemm(T_hi_sh, L_hi_sh, W_f)
                if high_prec:
                    T.gemm(T_hi_sh, L_lo_sh, W_f)
                    T.gemm(T_lo_sh, L_hi_sh, W_f)
                for i, d in T.Parallel(BT, BK):
                    W[bx, hx, t_base + i, k_base + d] = W_f[i, d]
                T.sync_threads()

            # 7. WY factor U = T @ (beta * V) via Tensor-Core T.gemm
            for vb in T.serial(Vd // BV):
                v_base = vb * BV
                for i, d in T.Parallel(BT, BV):
                    t = t_base + i
                    is_live = val_s[i] != 0
                    vv = T.if_then_else(is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), v_base + d]), 0.0)
                    val = vv * beta_s[i]
                    hi = T.Cast(bf, val)
                    L_hi_sh[i, d] = hi
                    if high_prec:
                        L_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, hi))
                T.sync_threads()
                T.clear(U_f)
                T.gemm(T_hi_sh, L_hi_sh, U_f)
                if high_prec:
                    T.gemm(T_hi_sh, L_lo_sh, U_f)
                    T.gemm(T_lo_sh, L_hi_sh, U_f)
                for i, d in T.Parallel(BT, BV):
                    U[bx, hx, t_base + i, v_base + d] = U_f[i, d]
                T.sync_threads()

    return kda_chunk_wy_prep


# ==============================================================================
# STAGE 2: PER-CHANNEL INTER-CHUNK STATE RECURRENCE
# ==============================================================================


def make_kda_chunk_state_recurrence_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    chunks_per_out: int,
    emit_post_h: bool,
    use_seg: bool,
    high_prec: bool,
):
    """Stage 2: Per-channel inter-chunk state recurrence using Tensor-Core ``T.gemm``.

    Grid: ``T.Kernel(V // BV, H, B)`` (``BV = 32``).
    Writes ``Hf``, ``PrevH``, ``V_new_all``, and (when ``emit_post_h=True``)
    ``PostH`` (shape ``(B * NC_out, H, K, V)`` fp32; 4-byte placeholder when
    ``emit_post_h=False``).
    """
    bf = "bfloat16"
    accum = "float32"
    B, H, L, Kd, Vd = batch, num_heads, seq_len, k_dim, v_dim
    BT = block_t
    NC = (L + BT - 1) // BT
    CPO = chunks_per_out
    NC_out = (NC + CPO - 1) // CPO
    S_pad = NC * BT
    H_pad = NC * Kd
    BV = 32
    threads = 256 if (Kd * BV > 4096) else 128
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else accum
    post_shape = (B * NC_out, H, Kd, Vd) if emit_post_h else (1, 1, 1, 1)

    @T.prim_func
    def kda_chunk_state_recurrence(
        W: T.Tensor((B, H, S_pad, Kd), accum),
        U: T.Tensor((B, H, S_pad, Vd), accum),
        K_hat: T.Tensor((B, H, S_pad, Kd), accum),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        H0: T.Tensor((B, H, Kd, Vd), accum),
        Hf: T.Tensor((B, H, Kd, Vd), accum),
        PrevH: T.Tensor((B, H, H_pad, Vd), accum),
        V_new_all: T.Tensor((B, H, S_pad, Vd), accum),
        PostH: T.Tensor(post_shape, accum),
    ):
        with T.Kernel(Vd // BV, H, B, threads=threads) as (vbx, hx, bx):
            v_base = vbx * BV

            H_frag = T.alloc_fragment((Kd, BV), accum)
            VP_frag = T.alloc_fragment((BT, BV), accum)
            H_hi_sh = T.alloc_shared((Kd, BV), bf)
            W_hi_sh = T.alloc_shared((BT, Kd), bf)
            V_hi_sh = T.alloc_shared((BT, BV), bf)
            if high_prec:
                H_lo_sh = T.alloc_shared((Kd, BV), bf)
                W_lo_sh = T.alloc_shared((BT, Kd), bf)
                V_lo_sh = T.alloc_shared((BT, BV), bf)
            g_last_s = T.alloc_shared((Kd,), accum)
            lr_s = T.alloc_shared((BT,), "int32")

            for i, j in T.Parallel(Kd, BV):
                H_frag[i, j] = H0[bx, hx, i, v_base + j]

            for cx in T.serial(NC):
                t_base = cx * BT
                h_base = cx * Kd

                for i, j in T.Parallel(Kd, BV):
                    hv = H_frag[i, j]
                    PrevH[bx, hx, h_base + i, v_base + j] = hv
                    hhi = T.Cast(bf, hv)
                    H_hi_sh[i, j] = hhi
                    if high_prec:
                        H_lo_sh[i, j] = T.Cast(bf, hv - T.Cast(accum, hhi))
                for i, d in T.Parallel(BT, Kd):
                    wv = W[bx, hx, t_base + i, d]
                    whi = T.Cast(bf, wv)
                    W_hi_sh[i, d] = whi
                    if high_prec:
                        W_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                for d in T.Parallel(Kd):
                    g_last_s[d] = G_cs[bx, hx, t_base + BT - 1, d]
                if use_seg:
                    for i in T.Parallel(BT):
                        lr_s[i] = LocalRun[bx, t_base + i]
                T.sync_threads()

                # V_new = U - (W @ H) * uses_state
                T.clear(VP_frag)
                T.gemm(W_hi_sh, H_hi_sh, VP_frag)
                if high_prec:
                    T.gemm(W_hi_sh, H_lo_sh, VP_frag)
                    T.gemm(W_lo_sh, H_hi_sh, VP_frag)
                T.sync_threads()

                for i, j in T.Parallel(BT, BV):
                    vp = VP_frag[i, j]
                    if use_seg:
                        vp = T.if_then_else(lr_s[i] == 0, vp, 0.0)
                    vn = U[bx, hx, t_base + i, v_base + j] - vp
                    V_new_all[bx, hx, t_base + i, v_base + j] = vn
                    vhi = T.Cast(bf, vn)
                    V_hi_sh[i, j] = vhi
                    if high_prec:
                        V_lo_sh[i, j] = T.Cast(bf, vn - T.Cast(accum, vhi))

                # Load K_dec = K_hat * exp(g_last - gc) * in_last into W_hi_sh / W_lo_sh
                for i, d in T.Parallel(BT, Kd):
                    val = K_hat[bx, hx, t_base + i, d] * T.exp(T.min(g_last_s[d] - G_cs[bx, hx, t_base + i, d], 0.0))
                    if use_seg:
                        val = T.if_then_else(lr_s[i] == lr_s[BT - 1], val, 0.0)
                    khi = T.Cast(bf, val)
                    W_hi_sh[i, d] = khi
                    if high_prec:
                        W_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, khi))
                T.sync_threads()

                # H = H * exp(g_last)[:, None] * keep_state + K_dec^T @ V_new
                for i, j in T.Parallel(Kd, BV):
                    dec = T.exp(T.min(g_last_s[i], 0.0))
                    if use_seg:
                        dec = T.if_then_else(lr_s[BT - 1] == 0, dec, 0.0)
                    H_frag[i, j] = H_frag[i, j] * dec
                T.gemm(W_hi_sh, V_hi_sh, H_frag, transpose_A=True)
                if high_prec:
                    T.gemm(W_hi_sh, V_lo_sh, H_frag, transpose_A=True)
                    T.gemm(W_lo_sh, V_hi_sh, H_frag, transpose_A=True)
                T.sync_threads()

                if emit_post_h:
                    c_out = cx // CPO
                    is_out_chunk = ((cx + 1) % CPO == 0) | (cx == NC - 1)
                    for i, j in T.Parallel(Kd, BV):
                        if is_out_chunk:
                            PostH[bx * NC_out + c_out, hx, i, v_base + j] = H_frag[i, j]

            for i, j in T.Parallel(Kd, BV):
                Hf[bx, hx, i, v_base + j] = H_frag[i, j]

    return kda_chunk_state_recurrence


# ==============================================================================
# STAGE 3: PARALLEL OUTPUT PROJECTION
# ==============================================================================


def make_kda_chunk_output_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    use_seg: bool,
    high_prec: bool,
    threads: int = 128,
):
    """Stage 3: Parallel output ``O = ((Q_hat * exp(gc)) @ PrevH) * uses_state + Attn_qk @ V_new``."""
    bf = "bfloat16"
    accum = "float32"
    B, H, L, Kd, Vd = batch, num_heads, seq_len, k_dim, v_dim
    BT = block_t
    NC = (L + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Kd
    BK = 32
    BV = 32
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else accum

    @T.prim_func
    def kda_chunk_output(
        Q_hat: T.Tensor((B, H, S_pad, Kd), accum),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        Attn_qk: T.Tensor((B, H, S_pad, BT), accum),
        PrevH: T.Tensor((B, H, H_pad, Vd), accum),
        V_new_all: T.Tensor((B, H, S_pad, Vd), accum),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        O: T.Tensor((B, H, L, Vd), accum),
    ):
        with T.Kernel(NC, H, B, threads=threads) as (cx, hx, bx):
            t_base = cx * BT
            h_base = cx * Kd

            lr_s = T.alloc_shared((BT,), "int32")
            AQK_hi_sh = T.alloc_shared((BT, BT), bf)
            Q_hi_sh = T.alloc_shared((BT, BK), bf)
            H_hi_sh = T.alloc_shared((BK, BV), bf)
            V_hi_sh = T.alloc_shared((BT, BV), bf)
            if high_prec:
                AQK_lo_sh = T.alloc_shared((BT, BT), bf)
                Q_lo_sh = T.alloc_shared((BT, BK), bf)
                H_lo_sh = T.alloc_shared((BK, BV), bf)
                V_lo_sh = T.alloc_shared((BT, BV), bf)

            O_inter_f = T.alloc_fragment((BT, BV), accum)
            O_intra_f = T.alloc_fragment((BT, BV), accum)

            if use_seg:
                for i in T.Parallel(BT):
                    lr_s[i] = LocalRun[bx, t_base + i]
            for i, j in T.Parallel(BT, BT):
                av = Attn_qk[bx, hx, t_base + i, j]
                ahi = T.Cast(bf, av)
                AQK_hi_sh[i, j] = ahi
                if high_prec:
                    AQK_lo_sh[i, j] = T.Cast(bf, av - T.Cast(accum, ahi))
            T.sync_threads()

            for vb in T.serial(Vd // BV):
                v_base = vb * BV
                T.clear(O_inter_f)
                for kb in T.serial(Kd // BK):
                    k_base = kb * BK
                    for i, d in T.Parallel(BT, BK):
                        qv = Q_hat[bx, hx, t_base + i, k_base + d] * T.exp(
                            T.min(G_cs[bx, hx, t_base + i, k_base + d], 0.0)
                        )
                        qhi = T.Cast(bf, qv)
                        Q_hi_sh[i, d] = qhi
                        if high_prec:
                            Q_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                    for d, j in T.Parallel(BK, BV):
                        hv = PrevH[bx, hx, h_base + k_base + d, v_base + j]
                        hhi = T.Cast(bf, hv)
                        H_hi_sh[d, j] = hhi
                        if high_prec:
                            H_lo_sh[d, j] = T.Cast(bf, hv - T.Cast(accum, hhi))
                    T.sync_threads()
                    T.gemm(Q_hi_sh, H_hi_sh, O_inter_f)
                    if high_prec:
                        T.gemm(Q_hi_sh, H_lo_sh, O_inter_f)
                        T.gemm(Q_lo_sh, H_hi_sh, O_inter_f)
                    T.sync_threads()

                for i, j in T.Parallel(BT, BV):
                    vv = V_new_all[bx, hx, t_base + i, v_base + j]
                    vhi = T.Cast(bf, vv)
                    V_hi_sh[i, j] = vhi
                    if high_prec:
                        V_lo_sh[i, j] = T.Cast(bf, vv - T.Cast(accum, vhi))
                T.sync_threads()
                T.clear(O_intra_f)
                T.gemm(AQK_hi_sh, V_hi_sh, O_intra_f)
                if high_prec:
                    T.gemm(AQK_hi_sh, V_lo_sh, O_intra_f)
                    T.gemm(AQK_lo_sh, V_hi_sh, O_intra_f)
                T.sync_threads()

                for i, j in T.Parallel(BT, BV):
                    t = t_base + i
                    if t < L:
                        inter_v = O_inter_f[i, j]
                        if use_seg:
                            inter_v = T.if_then_else(lr_s[i] == 0, inter_v, 0.0)
                        O[bx, hx, t, v_base + j] = inter_v + O_intra_f[i, j]

    return kda_chunk_output


# ==============================================================================
# BACKWARD STAGE B1: REVERSE CHUNK RECURRENCE FOR dH AND dV_new
# ==============================================================================


def make_kda_chunk_bwd_dh_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    chunks_per_out: int,
    use_seg: bool,
    use_post_grad: bool,
    high_prec: bool,
):
    """Backward Stage B1: Reverse chunk recurrence for ``dH`` and ``dV_new`` via Tensor-Core ``T.gemm``."""
    bf = "bfloat16"
    accum = "float32"
    B, H, L, Kd, Vd = batch, num_heads, seq_len, k_dim, v_dim
    BT = block_t
    NC = (L + BT - 1) // BT
    CPO = chunks_per_out
    NC_out = (NC + CPO - 1) // CPO
    S_pad = NC * BT
    H_pad = NC * Kd
    BV = 32
    threads = 256 if (Kd * BV > 4096) else 128
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else accum
    dpost_shape = (B * NC_out, H, Kd, Vd) if use_post_grad else (B, H, Kd, Vd)

    @T.prim_func
    def kda_chunk_bwd_dh(
        Q_hat: T.Tensor((B, H, S_pad, Kd), accum),
        K_hat: T.Tensor((B, H, S_pad, Kd), accum),
        W: T.Tensor((B, H, S_pad, Kd), accum),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        Attn_qk: T.Tensor((B, H, S_pad, BT), accum),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        dO: T.Tensor((B, H, L, Vd), accum),
        dHf: T.Tensor((B, H, Kd, Vd), accum),
        dPostH: T.Tensor(dpost_shape, accum),
        dH_all: T.Tensor((B, H, H_pad, Vd), accum),
        dV_new_all: T.Tensor((B, H, S_pad, Vd), accum),
        dH0: T.Tensor((B, H, Kd, Vd), accum),
    ):
        with T.Kernel(Vd // BV, H, B, threads=threads) as (vbx, hx, bx):
            v_base = vbx * BV

            dH_frag = T.alloc_fragment((Kd, BV), accum)
            dVn_frag = T.alloc_fragment((BT, BV), accum)
            dH_hi_sh = T.alloc_shared((Kd, BV), bf)
            M_hi_sh = T.alloc_shared((BT, Kd), bf)
            AQK_hi_sh = T.alloc_shared((BT, BT), bf)
            V_hi_sh = T.alloc_shared((BT, BV), bf)
            if high_prec:
                dH_lo_sh = T.alloc_shared((Kd, BV), bf)
                M_lo_sh = T.alloc_shared((BT, Kd), bf)
                AQK_lo_sh = T.alloc_shared((BT, BT), bf)
                V_lo_sh = T.alloc_shared((BT, BV), bf)
            g_last_s = T.alloc_shared((Kd,), accum)
            lr_s = T.alloc_shared((BT,), "int32")

            for i, j in T.Parallel(Kd, BV):
                dH_frag[i, j] = dHf[bx, hx, i, v_base + j]

            for c_rev in T.serial(NC):
                cx = NC - 1 - c_rev
                t_base = cx * BT
                h_base = cx * Kd

                if use_post_grad:
                    c_out = cx // CPO
                    is_out_chunk = ((cx + 1) % CPO == 0) | (cx == NC - 1)
                    for i, j in T.Parallel(Kd, BV):
                        if is_out_chunk:
                            dH_frag[i, j] = dH_frag[i, j] + dPostH[bx * NC_out + c_out, hx, i, v_base + j]

                for i, j in T.Parallel(Kd, BV):
                    dhv = dH_frag[i, j]
                    dH_all[bx, hx, h_base + i, v_base + j] = dhv
                    dhhi = T.Cast(bf, dhv)
                    dH_hi_sh[i, j] = dhhi
                    if high_prec:
                        dH_lo_sh[i, j] = T.Cast(bf, dhv - T.Cast(accum, dhhi))
                for d in T.Parallel(Kd):
                    g_last_s[d] = G_cs[bx, hx, t_base + BT - 1, d]
                if use_seg:
                    for i in T.Parallel(BT):
                        lr_s[i] = LocalRun[bx, t_base + i]
                for i, j in T.Parallel(BT, BT):
                    av = Attn_qk[bx, hx, t_base + i, j]
                    ahi = T.Cast(bf, av)
                    AQK_hi_sh[i, j] = ahi
                    if high_prec:
                        AQK_lo_sh[i, j] = T.Cast(bf, av - T.Cast(accum, ahi))
                for i, j in T.Parallel(BT, BV):
                    t = t_base + i
                    dov = T.if_then_else(t < L, dO[bx, hx, T.min(t, L - 1), v_base + j], 0.0)
                    dohi = T.Cast(bf, dov)
                    V_hi_sh[i, j] = dohi
                    if high_prec:
                        V_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, dohi))
                T.sync_threads()

                # Load K_dec into M_hi_sh / M_lo_sh
                for i, d in T.Parallel(BT, Kd):
                    kv = K_hat[bx, hx, t_base + i, d] * T.exp(T.min(g_last_s[d] - G_cs[bx, hx, t_base + i, d], 0.0))
                    if use_seg:
                        kv = T.if_then_else(lr_s[i] == lr_s[BT - 1], kv, 0.0)
                    khi = T.Cast(bf, kv)
                    M_hi_sh[i, d] = khi
                    if high_prec:
                        M_lo_sh[i, d] = T.Cast(bf, kv - T.Cast(accum, khi))
                T.sync_threads()

                # dV_new = Attn_qk^T @ dO + K_dec @ dH_next
                T.clear(dVn_frag)
                T.gemm(AQK_hi_sh, V_hi_sh, dVn_frag, transpose_A=True)
                T.gemm(M_hi_sh, dH_hi_sh, dVn_frag)
                if high_prec:
                    T.gemm(AQK_hi_sh, V_lo_sh, dVn_frag, transpose_A=True)
                    T.gemm(AQK_lo_sh, V_hi_sh, dVn_frag, transpose_A=True)
                    T.gemm(M_hi_sh, dH_lo_sh, dVn_frag)
                    T.gemm(M_lo_sh, dH_hi_sh, dVn_frag)
                T.sync_threads()

                for i, j in T.Parallel(BT, BV):
                    dV_new_all[bx, hx, t_base + i, v_base + j] = dVn_frag[i, j]

                # dH = dH * exp(g_last)[:, None] * keep_state + Q_g^T @ d_ai + W^T @ d_vp
                for i, j in T.Parallel(Kd, BV):
                    dec = T.exp(T.min(g_last_s[i], 0.0))
                    if use_seg:
                        dec = T.if_then_else(lr_s[BT - 1] == 0, dec, 0.0)
                    dH_frag[i, j] = dH_frag[i, j] * dec
                for i, d in T.Parallel(BT, Kd):
                    qv = Q_hat[bx, hx, t_base + i, d] * T.exp(T.min(G_cs[bx, hx, t_base + i, d], 0.0))
                    qhi = T.Cast(bf, qv)
                    M_hi_sh[i, d] = qhi
                    if high_prec:
                        M_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                if use_seg:
                    for i, j in T.Parallel(BT, BV):
                        t = t_base + i
                        dov = T.if_then_else((t < L) & (lr_s[i] == 0), dO[bx, hx, T.min(t, L - 1), v_base + j], 0.0)
                        dohi = T.Cast(bf, dov)
                        V_hi_sh[i, j] = dohi
                        if high_prec:
                            V_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, dohi))
                T.sync_threads()
                T.gemm(M_hi_sh, V_hi_sh, dH_frag, transpose_A=True)
                if high_prec:
                    T.gemm(M_hi_sh, V_lo_sh, dH_frag, transpose_A=True)
                    T.gemm(M_lo_sh, V_hi_sh, dH_frag, transpose_A=True)
                T.sync_threads()

                # + W^T @ (-dVn * uses_state)
                for i, d in T.Parallel(BT, Kd):
                    wv = W[bx, hx, t_base + i, d]
                    whi = T.Cast(bf, wv)
                    M_hi_sh[i, d] = whi
                    if high_prec:
                        M_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                for i, j in T.Parallel(BT, BV):
                    dvp = -dVn_frag[i, j]
                    if use_seg:
                        dvp = T.if_then_else(lr_s[i] == 0, dvp, 0.0)
                    vhi = T.Cast(bf, dvp)
                    V_hi_sh[i, j] = vhi
                    if high_prec:
                        V_lo_sh[i, j] = T.Cast(bf, dvp - T.Cast(accum, vhi))
                T.sync_threads()
                T.gemm(M_hi_sh, V_hi_sh, dH_frag, transpose_A=True)
                if high_prec:
                    T.gemm(M_hi_sh, V_lo_sh, dH_frag, transpose_A=True)
                    T.gemm(M_lo_sh, V_hi_sh, dH_frag, transpose_A=True)
                T.sync_threads()

            for i, j in T.Parallel(Kd, BV):
                dH0[bx, hx, i, v_base + j] = dH_frag[i, j]

    return kda_chunk_bwd_dh


# ==============================================================================
# BACKWARD STAGE B2a: PARALLEL INTRA-CHUNK WY ADJOINTS
# ==============================================================================


def make_kda_chunk_bwd_intra_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    use_seg: bool,
    high_prec: bool,
    dtype,
    threads: int = 128,
):
    """Backward Stage B2a: Computes ``dV``, ``dBeta_v``, ``d_aqk``, ``d_pair``, ``d_kbeg``, ``d_gl_state``."""
    ts = _dtype_str(dtype)
    bf = "bfloat16"
    accum = "float32"
    B, H, L, Kd, Vd = batch, num_heads, seq_len, k_dim, v_dim
    BT = block_t
    NC = (L + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Kd
    BK = 32
    BV = 32
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else accum

    @T.prim_func
    def kda_chunk_bwd_intra(
        V: T.Tensor((B, H, L, Vd), ts),
        Beta: T.Tensor((B, H, L), accum),
        K_hat: T.Tensor((B, H, S_pad, Kd), accum),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        T_mat: T.Tensor((B, H, S_pad, BT), accum),
        PrevH: T.Tensor((B, H, H_pad, Vd), accum),
        dH_all: T.Tensor((B, H, H_pad, Vd), accum),
        V_new_all: T.Tensor((B, H, S_pad, Vd), accum),
        dV_new_all: T.Tensor((B, H, S_pad, Vd), accum),
        dO: T.Tensor((B, H, L, Vd), accum),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        Valid: T.Tensor(lr_shape, lr_dtype),
        dV: T.Tensor((B, H, L, Vd), ts),
        dBeta_v: T.Tensor((B, H, S_pad), accum),
        d_aqk_out: T.Tensor((B, H, S_pad, BT), accum),
        d_pair_out: T.Tensor((B, H, S_pad, BT), accum),
        d_kbeg_out: T.Tensor((B, H, S_pad, Kd), accum),
        d_gl_state: T.Tensor((B, H, NC, Kd), accum),
    ):
        with T.Kernel(NC, H, B, threads=threads) as (cx, hx, bx):
            t_base = cx * BT
            h_base = cx * Kd

            beta_s = T.alloc_shared((BT,), accum)
            lr_s = T.alloc_shared((BT,), "int32")
            val_s = T.alloc_shared((BT,), "int32")

            T_hi_sh = T.alloc_shared((BT, BT), bf)
            M_hi_sh = T.alloc_shared((BT, BT), bf)
            A_hi_sh = T.alloc_shared((BT, BK), bf)
            B_hi_sh = T.alloc_shared((BT, BK), bf)
            V1_hi_sh = T.alloc_shared((BT, BV), bf)
            V2_hi_sh = T.alloc_shared((BT, BV), bf)
            H_hi_sh = T.alloc_shared((BK, BV), bf)
            if high_prec:
                T_lo_sh = T.alloc_shared((BT, BT), bf)
                M_lo_sh = T.alloc_shared((BT, BT), bf)
                A_lo_sh = T.alloc_shared((BT, BK), bf)
                B_lo_sh = T.alloc_shared((BT, BK), bf)
                V1_lo_sh = T.alloc_shared((BT, BV), bf)
                V2_lo_sh = T.alloc_shared((BT, BV), bf)
                H_lo_sh = T.alloc_shared((BK, BV), bf)

            Mat1_f = T.alloc_fragment((BT, BT), accum)
            Mat2_f = T.alloc_fragment((BT, BT), accum)
            dW_f = T.alloc_fragment((BT, BK), accum)
            dKbeg_f = T.alloc_fragment((BT, BK), accum)
            dVb_f = T.alloc_fragment((BT, BV), accum)
            prod_v_f = T.alloc_fragment((BT, BV), accum)
            prod_h_f = T.alloc_fragment((BK, BV), accum)
            dbeta_acc_f = T.alloc_fragment((BT,), accum)
            row_f = T.alloc_fragment((BT,), accum)
            h_row_f = T.alloc_fragment((BK,), accum)
            h_acc_f = T.alloc_fragment((BK,), accum)

            T.clear(dbeta_acc_f)
            for i in T.Parallel(BT):
                t = t_base + i
                if use_seg:
                    lr_s[i] = LocalRun[bx, t]
                    live_i = Valid[bx, t]
                else:
                    lr_s[i] = 0
                    live_i = T.if_then_else(t < L, 1, 0)
                val_s[i] = live_i
                beta_s[i] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
            for i, j in T.Parallel(BT, BT):
                tv = T_mat[bx, hx, t_base + i, j]
                thi = T.Cast(bf, tv)
                T_hi_sh[i, j] = thi
                if high_prec:
                    T_lo_sh[i, j] = T.Cast(bf, tv - T.Cast(accum, thi))
            T.sync_threads()

            # 1. d_aqk = incl_same(dO @ V_new^T)
            T.clear(Mat1_f)
            for vb in T.serial(Vd // BV):
                v_base = vb * BV
                for i, j in T.Parallel(BT, BV):
                    t = t_base + i
                    dov = T.if_then_else(t < L, dO[bx, hx, T.min(t, L - 1), v_base + j], 0.0)
                    vnv = V_new_all[bx, hx, t_base + i, v_base + j]
                    hi1 = T.Cast(bf, dov)
                    hi2 = T.Cast(bf, vnv)
                    V1_hi_sh[i, j] = hi1
                    V2_hi_sh[i, j] = hi2
                    if high_prec:
                        V1_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, hi1))
                        V2_lo_sh[i, j] = T.Cast(bf, vnv - T.Cast(accum, hi2))
                T.sync_threads()
                T.gemm(V1_hi_sh, V2_hi_sh, Mat1_f, transpose_B=True)
                if high_prec:
                    T.gemm(V1_hi_sh, V2_lo_sh, Mat1_f, transpose_B=True)
                    T.gemm(V1_lo_sh, V2_hi_sh, Mat1_f, transpose_B=True)
                T.sync_threads()

            for i, j in T.Parallel(BT, BT):
                valid_pair = i >= j
                if use_seg:
                    valid_pair = valid_pair & (lr_s[i] == lr_s[j])
                d_aqk_out[bx, hx, t_base + i, j] = T.if_then_else(valid_pair, Mat1_f[i, j], 0.0)

            # 2. dV_beta = T^T @ dVn -> dV, dBeta_v; start dT = dVn @ V_beta^T
            T.clear(Mat1_f)
            for vb in T.serial(Vd // BV):
                v_base = vb * BV
                for i, j in T.Parallel(BT, BV):
                    t = t_base + i
                    is_live = val_s[i] != 0
                    vv = T.if_then_else(is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), v_base + j]), 0.0)
                    dvnv = dV_new_all[bx, hx, t_base + i, v_base + j]
                    vbv = vv * beta_s[i]
                    hi1 = T.Cast(bf, dvnv)
                    hi2 = T.Cast(bf, vbv)
                    V1_hi_sh[i, j] = hi1
                    V2_hi_sh[i, j] = hi2
                    if high_prec:
                        V1_lo_sh[i, j] = T.Cast(bf, dvnv - T.Cast(accum, hi1))
                        V2_lo_sh[i, j] = T.Cast(bf, vbv - T.Cast(accum, hi2))
                T.sync_threads()
                T.gemm(V1_hi_sh, V2_hi_sh, Mat1_f, transpose_B=True)
                if high_prec:
                    T.gemm(V1_hi_sh, V2_lo_sh, Mat1_f, transpose_B=True)
                    T.gemm(V1_lo_sh, V2_hi_sh, Mat1_f, transpose_B=True)
                T.clear(dVb_f)
                T.gemm(T_hi_sh, V1_hi_sh, dVb_f, transpose_A=True)
                if high_prec:
                    T.gemm(T_hi_sh, V1_lo_sh, dVb_f, transpose_A=True)
                    T.gemm(T_lo_sh, V1_hi_sh, dVb_f, transpose_A=True)
                for i, j in T.Parallel(BT, BV):
                    t = t_base + i
                    is_live = val_s[i] != 0
                    vv = T.if_then_else(is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), v_base + j]), 0.0)
                    prod_v_f[i, j] = dVb_f[i, j] * vv
                    if t < L:
                        dV[bx, hx, t, v_base + j] = T.Cast(ts, T.if_then_else(is_live, dVb_f[i, j] * beta_s[i], 0.0))
                T.reduce_sum(prod_v_f, row_f, dim=1, clear=True)
                for i in T.Parallel(BT):
                    dbeta_acc_f[i] = dbeta_acc_f[i] + row_f[i]
                T.sync_threads()

            for i in T.Parallel(BT):
                dBeta_v[bx, hx, t_base + i] = dbeta_acc_f[i]

            # 3. For each kb: dW = d_vp @ S_in^T, dT += dW @ kb_eg^T, d_kbeg = T^T @ dW, d_gl_state[d]
            for kb in T.serial(Kd // BK):
                k_base = kb * BK
                T.clear(dW_f)
                T.clear(h_acc_f)
                for vb in T.serial(Vd // BV):
                    v_base = vb * BV
                    for i, j in T.Parallel(BT, BV):
                        dvp = -dV_new_all[bx, hx, t_base + i, v_base + j]
                        if use_seg:
                            dvp = T.if_then_else(lr_s[i] == 0, dvp, 0.0)
                        hi1 = T.Cast(bf, dvp)
                        V1_hi_sh[i, j] = hi1
                        if high_prec:
                            V1_lo_sh[i, j] = T.Cast(bf, dvp - T.Cast(accum, hi1))
                    for d, j in T.Parallel(BK, BV):
                        hv = PrevH[bx, hx, h_base + k_base + d, v_base + j]
                        dhv = dH_all[bx, hx, h_base + k_base + d, v_base + j]
                        if use_seg:
                            dhv = T.if_then_else(lr_s[BT - 1] == 0, dhv, 0.0)
                        prod_h_f[d, j] = hv * dhv
                        hhi = T.Cast(bf, hv)
                        H_hi_sh[d, j] = hhi
                        if high_prec:
                            H_lo_sh[d, j] = T.Cast(bf, hv - T.Cast(accum, hhi))
                    T.sync_threads()
                    T.gemm(V1_hi_sh, H_hi_sh, dW_f, transpose_B=True)
                    if high_prec:
                        T.gemm(V1_hi_sh, H_lo_sh, dW_f, transpose_B=True)
                        T.gemm(V1_lo_sh, H_hi_sh, dW_f, transpose_B=True)
                    T.reduce_sum(prod_h_f, h_row_f, dim=1, clear=True)
                    for d in T.Parallel(BK):
                        h_acc_f[d] = h_acc_f[d] + h_row_f[d]
                    T.sync_threads()

                for d in T.Parallel(BK):
                    eg_last = T.exp(T.min(G_cs[bx, hx, t_base + BT - 1, k_base + d], 0.0))
                    d_gl_state[bx, hx, cx, k_base + d] = h_acc_f[d] * eg_last

                for i, d in T.Parallel(BT, BK):
                    dwv = dW_f[i, d]
                    kbegv = (
                        K_hat[bx, hx, t_base + i, k_base + d]
                        * beta_s[i]
                        * T.exp(T.min(G_cs[bx, hx, t_base + i, k_base + d], 0.0))
                    )
                    hi1 = T.Cast(bf, dwv)
                    hi2 = T.Cast(bf, kbegv)
                    A_hi_sh[i, d] = hi1
                    B_hi_sh[i, d] = hi2
                    if high_prec:
                        A_lo_sh[i, d] = T.Cast(bf, dwv - T.Cast(accum, hi1))
                        B_lo_sh[i, d] = T.Cast(bf, kbegv - T.Cast(accum, hi2))
                T.sync_threads()
                T.gemm(A_hi_sh, B_hi_sh, Mat1_f, transpose_B=True)
                if high_prec:
                    T.gemm(A_hi_sh, B_lo_sh, Mat1_f, transpose_B=True)
                    T.gemm(A_lo_sh, B_hi_sh, Mat1_f, transpose_B=True)
                T.clear(dKbeg_f)
                T.gemm(T_hi_sh, A_hi_sh, dKbeg_f, transpose_A=True)
                if high_prec:
                    T.gemm(T_hi_sh, A_lo_sh, dKbeg_f, transpose_A=True)
                    T.gemm(T_lo_sh, A_hi_sh, dKbeg_f, transpose_A=True)
                for i, d in T.Parallel(BT, BK):
                    d_kbeg_out[bx, hx, t_base + i, k_base + d] = dKbeg_f[i, d]
                T.sync_threads()

            # 4. d_pair = strict_same(-T^T @ dT @ T^T)
            for i, j in T.Parallel(BT, BT):
                mv = Mat1_f[i, j]
                mhi = T.Cast(bf, mv)
                M_hi_sh[i, j] = mhi
                if high_prec:
                    M_lo_sh[i, j] = T.Cast(bf, mv - T.Cast(accum, mhi))
            T.sync_threads()
            T.clear(Mat2_f)
            T.gemm(T_hi_sh, M_hi_sh, Mat2_f, transpose_A=True)
            if high_prec:
                T.gemm(T_hi_sh, M_lo_sh, Mat2_f, transpose_A=True)
                T.gemm(T_lo_sh, M_hi_sh, Mat2_f, transpose_A=True)
            T.sync_threads()
            for i, j in T.Parallel(BT, BT):
                mv = -Mat2_f[i, j]
                mhi = T.Cast(bf, mv)
                M_hi_sh[i, j] = mhi
                if high_prec:
                    M_lo_sh[i, j] = T.Cast(bf, mv - T.Cast(accum, mhi))
            T.sync_threads()
            T.clear(Mat1_f)
            T.gemm(M_hi_sh, T_hi_sh, Mat1_f, transpose_B=True)
            if high_prec:
                T.gemm(M_hi_sh, T_lo_sh, Mat1_f, transpose_B=True)
                T.gemm(M_lo_sh, T_hi_sh, Mat1_f, transpose_B=True)
            T.sync_threads()

            for i, j in T.Parallel(BT, BT):
                valid_pair = i > j
                if use_seg:
                    valid_pair = valid_pair & (lr_s[i] == lr_s[j])
                d_pair_out[bx, hx, t_base + i, j] = T.if_then_else(valid_pair, Mat1_f[i, j], 0.0)

    return kda_chunk_bwd_intra


# ==============================================================================
# BACKWARD STAGE B2b: 2-LEVEL PACKED WGMMA PAIRWISE BWD + dQ_pre, dK_pre, dBeta, dDecay
# ==============================================================================


def make_kda_chunk_bwd_dqk_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    use_seg: bool,
    high_prec: bool,
    threads: int = 128,
):
    """Backward Stage B2b: 2-level packed WGMMA pairwise reductions + per-channel suffix sum for ``dDecay``.

    Grid: ``T.Kernel(NC, H, B)``. Outputs FP32 ``dQ_pre``, ``dK_pre`` (scaled by
    ``K**-0.5`` for ``dQ_pre``), plus FP32 ``dBeta_out`` and ``dDecay_out``.
    Pairwise decay reductions always run in ``bf16x3`` so ``dDecay`` stays accurate
    even under ``precision="default"``.
    """
    bf = "bfloat16"
    accum = "float32"
    B, H, L, Kd, Vd = batch, num_heads, seq_len, k_dim, v_dim
    BT = block_t
    NC = (L + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Kd
    BK = 32
    BV = 32
    scale = 1.0 / math.sqrt(Kd)
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else accum

    @T.prim_func
    def kda_chunk_bwd_dqk(
        Beta: T.Tensor((B, H, L), accum),
        Q_hat: T.Tensor((B, H, S_pad, Kd), accum),
        K_hat: T.Tensor((B, H, S_pad, Kd), accum),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        PrevH: T.Tensor((B, H, H_pad, Vd), accum),
        dH_all: T.Tensor((B, H, H_pad, Vd), accum),
        V_new_all: T.Tensor((B, H, S_pad, Vd), accum),
        dO: T.Tensor((B, H, L, Vd), accum),
        dBeta_v: T.Tensor((B, H, S_pad), accum),
        d_aqk: T.Tensor((B, H, S_pad, BT), accum),
        d_pair: T.Tensor((B, H, S_pad, BT), accum),
        d_kbeg: T.Tensor((B, H, S_pad, Kd), accum),
        d_gl_state: T.Tensor((B, H, NC, Kd), accum),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        Valid: T.Tensor(lr_shape, lr_dtype),
        dQ_pre: T.Tensor((B, H, S_pad, Kd), accum),
        dK_pre: T.Tensor((B, H, S_pad, Kd), accum),
        dBeta_out: T.Tensor((B, H, L), accum),
        dDecay_out: T.Tensor((B, H, L, Kd), accum),
    ):
        with T.Kernel(NC, H, B, threads=threads) as (cx, hx, bx):
            t_base = cx * BT
            h_base = cx * Kd

            beta_s = T.alloc_shared((BT,), accum)
            lr_s = T.alloc_shared((BT,), "int32")
            val_s = T.alloc_shared((BT,), "int32")
            dgl_ks_s = T.alloc_shared((BK,), accum)

            # Shared tiles for per-channel decay, diagonal 16x16 weights, and WGMMA operands (<= 66 KB total)
            gc_s = T.alloc_shared((BT, BK), accum)
            dgc_a_s = T.alloc_shared((BT, BK), accum)
            dgc_b_s = T.alloc_shared((BT, BK), accum)
            daqk_diag_s = T.alloc_shared((BT, 16), accum)
            dpair_diag_s = T.alloc_shared((BT, 16), accum)

            # Pairwise WGMMA lo tiles always allocated for bf16x3 dDecay accuracy
            D_hi_sh = T.alloc_shared((BT, 32), bf)
            D_lo_sh = T.alloc_shared((BT, 32), bf)
            Kb_hi_sh = T.alloc_shared((32, BK), bf)
            Kb_lo_sh = T.alloc_shared((32, BK), bf)
            QK_hi_sh = T.alloc_shared((BT, BK), bf)
            QK_lo_sh = T.alloc_shared((BT, BK), bf)
            V_hi_sh = T.alloc_shared((BT, BV), bf)
            H_hi_sh = T.alloc_shared((BK, BV), bf)
            if high_prec:
                V_lo_sh = T.alloc_shared((BT, BV), bf)
                H_lo_sh = T.alloc_shared((BK, BV), bf)

            # Fragments
            dQeg_f = T.alloc_fragment((BT, BK), accum)
            dKs_f = T.alloc_fragment((BT, BK), accum)
            dq_a_f = T.alloc_fragment((BT, BK), accum)
            dkb_p_f = T.alloc_fragment((BT, BK), accum)
            dk_ap_f = T.alloc_fragment((BT, BK), accum)
            off_qkb_f = T.alloc_fragment((BT, BK), accum)
            off_k_f = T.alloc_fragment((32, BK), accum)
            prod_k_f = T.alloc_fragment((BT, BK), accum)
            dbeta_acc_f = T.alloc_fragment((BT,), accum)
            row_f = T.alloc_fragment((BT,), accum)
            dgl_ks_f = T.alloc_fragment((BK,), accum)

            for i in T.Parallel(BT):
                t = t_base + i
                if use_seg:
                    lr_s[i] = LocalRun[bx, t]
                    live_i = Valid[bx, t]
                else:
                    lr_s[i] = 0
                    live_i = T.if_then_else(t < L, 1, 0)
                val_s[i] = live_i
                beta_s[i] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
                dbeta_acc_f[i] = dBeta_v[bx, hx, t_base + i]
            for i, c in T.Parallel(BT, 16):
                col = (i // 16) * 16 + c
                daqk_diag_s[i, c] = d_aqk[bx, hx, t_base + i, col]
                dpair_diag_s[i, c] = d_pair[bx, hx, t_base + i, col]
            T.sync_threads()

            for kb in T.serial(Kd // BK):
                k_base = kb * BK
                for i, d in T.Parallel(BT, BK):
                    gc_s[i, d] = G_cs[bx, hx, t_base + i, k_base + d]
                T.sync_threads()

                # 1. d_qeg = d_ai @ S_in^T and d_ks = V_new @ dSn^T * in_last
                T.clear(dQeg_f)
                T.clear(dKs_f)
                for vb in T.serial(Vd // BV):
                    v_base = vb * BV
                    for i, j in T.Parallel(BT, BV):
                        t = t_base + i
                        dov = T.if_then_else(t < L, dO[bx, hx, T.min(t, L - 1), v_base + j], 0.0)
                        if use_seg:
                            dov = T.if_then_else(lr_s[i] == 0, dov, 0.0)
                        hi = T.Cast(bf, dov)
                        V_hi_sh[i, j] = hi
                        if high_prec:
                            V_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, hi))
                    for d, j in T.Parallel(BK, BV):
                        hv = PrevH[bx, hx, h_base + k_base + d, v_base + j]
                        hi = T.Cast(bf, hv)
                        H_hi_sh[d, j] = hi
                        if high_prec:
                            H_lo_sh[d, j] = T.Cast(bf, hv - T.Cast(accum, hi))
                    T.sync_threads()
                    T.gemm(V_hi_sh, H_hi_sh, dQeg_f, transpose_B=True)
                    if high_prec:
                        T.gemm(V_hi_sh, H_lo_sh, dQeg_f, transpose_B=True)
                        T.gemm(V_lo_sh, H_hi_sh, dQeg_f, transpose_B=True)
                    T.sync_threads()

                    for i, j in T.Parallel(BT, BV):
                        vnv = V_new_all[bx, hx, t_base + i, v_base + j]
                        hi = T.Cast(bf, vnv)
                        V_hi_sh[i, j] = hi
                        if high_prec:
                            V_lo_sh[i, j] = T.Cast(bf, vnv - T.Cast(accum, hi))
                    for d, j in T.Parallel(BK, BV):
                        dhv = dH_all[bx, hx, h_base + k_base + d, v_base + j]
                        hi = T.Cast(bf, dhv)
                        H_hi_sh[d, j] = hi
                        if high_prec:
                            H_lo_sh[d, j] = T.Cast(bf, dhv - T.Cast(accum, hi))
                    T.sync_threads()
                    T.gemm(V_hi_sh, H_hi_sh, dKs_f, transpose_B=True)
                    if high_prec:
                        T.gemm(V_hi_sh, H_lo_sh, dKs_f, transpose_B=True)
                        T.gemm(V_lo_sh, H_hi_sh, dKs_f, transpose_B=True)
                    T.sync_threads()

                # 2. 2-level packed WGMMA pairwise backward reductions (always bf16x3)
                T.clear(dq_a_f)
                T.clear(dkb_p_f)
                T.clear(dk_ap_f)

                if BT == 64:
                    # Level 1: 32x32 block (32:64, 0:32) around r32 = gc[32]
                    for i, j in T.Parallel(64, 32):
                        src_r = 32 + (i % 32)
                        dv = T.if_then_else(
                            i < 32,
                            d_aqk[bx, hx, t_base + src_r, j],
                            d_pair[bx, hx, t_base + src_r, j],
                        )
                        hi = T.Cast(bf, dv)
                        D_hi_sh[i, j] = hi
                        D_lo_sh[i, j] = T.Cast(bf, dv - T.Cast(accum, hi))
                    for j, d in T.Parallel(32, BK):
                        b32 = T.exp(T.min(gc_s[32, d] - gc_s[j, d], 0.0))
                        kv = K_hat[bx, hx, t_base + j, k_base + d] * b32
                        hi = T.Cast(bf, kv)
                        Kb_hi_sh[j, d] = hi
                        Kb_lo_sh[j, d] = T.Cast(bf, kv - T.Cast(accum, hi))
                    for i, d in T.Parallel(64, BK):
                        src_r = 32 + (i % 32)
                        a32 = T.exp(T.min(gc_s[src_r, d] - gc_s[32, d], 0.0))
                        qv = T.if_then_else(
                            i < 32,
                            Q_hat[bx, hx, t_base + src_r, k_base + d] * a32,
                            K_hat[bx, hx, t_base + src_r, k_base + d] * beta_s[src_r] * a32,
                        )
                        hi = T.Cast(bf, qv)
                        QK_hi_sh[i, d] = hi
                        QK_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, hi))
                    T.sync_threads()

                    T.clear(off_qkb_f)
                    T.gemm(D_hi_sh, Kb_hi_sh, off_qkb_f)
                    T.gemm(D_hi_sh, Kb_lo_sh, off_qkb_f)
                    T.gemm(D_lo_sh, Kb_hi_sh, off_qkb_f)
                    T.clear(off_k_f)
                    T.gemm(D_hi_sh, QK_hi_sh, off_k_f, transpose_A=True)
                    T.gemm(D_hi_sh, QK_lo_sh, off_k_f, transpose_A=True)
                    T.gemm(D_lo_sh, QK_hi_sh, off_k_f, transpose_A=True)
                    T.sync_threads()

                    for i, d in T.Parallel(64, BK):
                        dgc_a_s[i, d] = off_qkb_f[i, d]
                    for j, d in T.Parallel(32, BK):
                        dgc_b_s[j, d] = off_k_f[j, d]
                    T.sync_threads()
                    for i, d in T.Parallel(64, BK):
                        if i >= 32:
                            a32 = T.exp(T.min(gc_s[i, d] - gc_s[32, d], 0.0))
                            dq_a_f[i, d] = dq_a_f[i, d] + dgc_a_s[i - 32, d] * a32
                            dkb_p_f[i, d] = dkb_p_f[i, d] + dgc_a_s[i, d] * a32
                        else:
                            b32 = T.exp(T.min(gc_s[32, d] - gc_s[i, d], 0.0))
                            dk_ap_f[i, d] = dk_ap_f[i, d] + dgc_b_s[i, d] * b32
                    T.sync_threads()

                    # Level 2: both 16x16 blocks (16:32, 0:16) and (48:64, 32:48) — pure SSA & bounds-safe!
                    for i, j in T.Parallel(64, 32):
                        dv = T.if_then_else(
                            (i < 16) & (j < 16),
                            d_aqk[bx, hx, t_base + 16 + (i % 16), j % 16],
                            T.if_then_else(
                                (i >= 16) & (i < 32) & (j < 16),
                                d_pair[bx, hx, t_base + 16 + (i % 16), j % 16],
                                T.if_then_else(
                                    (i >= 32) & (i < 48) & (j >= 16),
                                    d_aqk[bx, hx, t_base + 48 + (i % 16), 32 + (j % 16)],
                                    T.if_then_else(
                                        (i >= 48) & (j >= 16),
                                        d_pair[bx, hx, t_base + 48 + (i % 16), 32 + (j % 16)],
                                        0.0,
                                    ),
                                ),
                            ),
                        )
                        hi = T.Cast(bf, dv)
                        D_hi_sh[i, j] = hi
                        D_lo_sh[i, j] = T.Cast(bf, dv - T.Cast(accum, hi))
                    for j, d in T.Parallel(32, BK):
                        grp = j // 16
                        off = j % 16
                        ref_r = 16 + grp * 32
                        src_c = grp * 32 + off
                        bfac = T.exp(T.min(gc_s[ref_r, d] - gc_s[src_c, d], 0.0))
                        kv = K_hat[bx, hx, t_base + src_c, k_base + d] * bfac
                        hi = T.Cast(bf, kv)
                        Kb_hi_sh[j, d] = hi
                        Kb_lo_sh[j, d] = T.Cast(bf, kv - T.Cast(accum, hi))
                    for i, d in T.Parallel(64, BK):
                        grp = i // 32
                        is_kb = (i % 32) >= 16
                        off = i % 16
                        ref_r = 16 + grp * 32
                        src_r = ref_r + off
                        af = T.exp(T.min(gc_s[src_r, d] - gc_s[ref_r, d], 0.0))
                        qv = T.if_then_else(
                            is_kb,
                            K_hat[bx, hx, t_base + src_r, k_base + d] * beta_s[src_r] * af,
                            Q_hat[bx, hx, t_base + src_r, k_base + d] * af,
                        )
                        hi = T.Cast(bf, qv)
                        QK_hi_sh[i, d] = hi
                        QK_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, hi))
                    T.sync_threads()

                    T.clear(off_qkb_f)
                    T.gemm(D_hi_sh, Kb_hi_sh, off_qkb_f)
                    T.gemm(D_hi_sh, Kb_lo_sh, off_qkb_f)
                    T.gemm(D_lo_sh, Kb_hi_sh, off_qkb_f)
                    T.clear(off_k_f)
                    T.gemm(D_hi_sh, QK_hi_sh, off_k_f, transpose_A=True)
                    T.gemm(D_hi_sh, QK_lo_sh, off_k_f, transpose_A=True)
                    T.gemm(D_lo_sh, QK_hi_sh, off_k_f, transpose_A=True)
                    T.sync_threads()

                    for i, d in T.Parallel(64, BK):
                        dgc_a_s[i, d] = off_qkb_f[i, d]
                    for j, d in T.Parallel(32, BK):
                        dgc_b_s[j, d] = off_k_f[j, d]
                    T.sync_threads()
                    for i, d in T.Parallel(64, BK):
                        if (i >= 16) & (i < 32):
                            a1 = T.exp(T.min(gc_s[i, d] - gc_s[16, d], 0.0))
                            dq_a_f[i, d] = dq_a_f[i, d] + dgc_a_s[i - 16, d] * a1
                            dkb_p_f[i, d] = dkb_p_f[i, d] + dgc_a_s[i, d] * a1
                        if i >= 48:
                            a3 = T.exp(T.min(gc_s[i, d] - gc_s[48, d], 0.0))
                            dq_a_f[i, d] = dq_a_f[i, d] + dgc_a_s[i - 16, d] * a3
                            dkb_p_f[i, d] = dkb_p_f[i, d] + dgc_a_s[i, d] * a3
                        if i < 16:
                            b0 = T.exp(T.min(gc_s[16, d] - gc_s[i, d], 0.0))
                            dk_ap_f[i, d] = dk_ap_f[i, d] + dgc_b_s[i, d] * b0
                        if (i >= 32) & (i < 48):
                            b2 = T.exp(T.min(gc_s[48, d] - gc_s[i, d], 0.0))
                            dk_ap_f[i, d] = dk_ap_f[i, d] + dgc_b_s[i - 16, d] * b2
                    T.sync_threads()
                else:
                    # BT == 32: single (32, 32) off-diagonal block (16:32, 0:16)
                    for i, j in T.Parallel(32, 32):
                        dv = T.if_then_else(
                            (i < 16) & (j < 16),
                            d_aqk[bx, hx, t_base + 16 + (i % 16), j % 16],
                            T.if_then_else(
                                (i >= 16) & (j < 16),
                                d_pair[bx, hx, t_base + 16 + (i % 16), j % 16],
                                0.0,
                            ),
                        )
                        hi = T.Cast(bf, dv)
                        D_hi_sh[i, j] = hi
                        D_lo_sh[i, j] = T.Cast(bf, dv - T.Cast(accum, hi))
                    for j, d in T.Parallel(32, BK):
                        in_c = j < 16
                        src_c = T.min(j, 15)
                        bfac = T.if_then_else(in_c, T.exp(T.min(gc_s[16, d] - gc_s[src_c, d], 0.0)), 0.0)
                        kv = K_hat[bx, hx, t_base + src_c, k_base + d] * bfac
                        hi = T.Cast(bf, kv)
                        Kb_hi_sh[j, d] = hi
                        Kb_lo_sh[j, d] = T.Cast(bf, kv - T.Cast(accum, hi))
                    for i, d in T.Parallel(32, BK):
                        is_kb = i >= 16
                        src_r = 16 + (i % 16)
                        a1 = T.exp(T.min(gc_s[src_r, d] - gc_s[16, d], 0.0))
                        qv = T.if_then_else(
                            is_kb,
                            K_hat[bx, hx, t_base + src_r, k_base + d] * beta_s[src_r] * a1,
                            Q_hat[bx, hx, t_base + src_r, k_base + d] * a1,
                        )
                        hi = T.Cast(bf, qv)
                        QK_hi_sh[i, d] = hi
                        QK_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, hi))
                    T.sync_threads()

                    T.clear(off_qkb_f)
                    T.gemm(D_hi_sh, Kb_hi_sh, off_qkb_f)
                    T.gemm(D_hi_sh, Kb_lo_sh, off_qkb_f)
                    T.gemm(D_lo_sh, Kb_hi_sh, off_qkb_f)
                    T.clear(off_k_f)
                    T.gemm(D_hi_sh, QK_hi_sh, off_k_f, transpose_A=True)
                    T.gemm(D_hi_sh, QK_lo_sh, off_k_f, transpose_A=True)
                    T.gemm(D_lo_sh, QK_hi_sh, off_k_f, transpose_A=True)
                    T.sync_threads()

                    for i, d in T.Parallel(32, BK):
                        dgc_a_s[i, d] = off_qkb_f[i, d]
                        dgc_b_s[i, d] = off_k_f[i, d]
                    T.sync_threads()
                    for i, d in T.Parallel(32, BK):
                        if i >= 16:
                            a1 = T.exp(T.min(gc_s[i, d] - gc_s[16, d], 0.0))
                            dq_a_f[i, d] = dq_a_f[i, d] + dgc_a_s[i - 16, d] * a1
                            dkb_p_f[i, d] = dkb_p_f[i, d] + dgc_a_s[i, d] * a1
                        else:
                            b0 = T.exp(T.min(gc_s[16, d] - gc_s[i, d], 0.0))
                            dk_ap_f[i, d] = dk_ap_f[i, d] + dgc_b_s[i, d] * b0
                    T.sync_threads()

                # 3. Diagonal 16x16 triangles in exact IEEE FP32 (16 steps)
                for i, d in T.Parallel(BT, BK):
                    dgc_a_s[i, d] = K_hat[bx, hx, t_base + i, k_base + d]
                    dgc_b_s[i, d] = Q_hat[bx, hx, t_base + i, k_base + d]
                T.sync_threads()

                for m in T.serial(16):
                    for i, d in T.Parallel(BT, BK):
                        blk_base = (i // 16) * 16
                        loc = i % 16
                        if m <= loc:
                            j_row = blk_base + m
                            e_row = T.exp(T.min(gc_s[i, d] - gc_s[j_row, d], 0.0))
                            k_e = dgc_a_s[j_row, d] * e_row
                            dq_a_f[i, d] = dq_a_f[i, d] + daqk_diag_s[i, m] * k_e
                            dkb_p_f[i, d] = dkb_p_f[i, d] + dpair_diag_s[i, m] * k_e
                        if m >= loc:
                            r_col = blk_base + m
                            e_col = T.exp(T.min(gc_s[r_col, d] - gc_s[i, d], 0.0))
                            dk_ap_f[i, d] = (
                                dk_ap_f[i, d]
                                + (
                                    daqk_diag_s[r_col, loc] * dgc_b_s[r_col, d]
                                    + dpair_diag_s[r_col, loc] * dgc_a_s[r_col, d] * beta_s[r_col]
                                )
                                * e_col
                            )
                T.sync_threads()

                # 4. Combine dQ_pre, dK_pre, dBeta, dgc (dgl_ks_f staged into dgl_ks_s; dgc via dQeg_f — ZERO RMW)
                for i, d in T.Parallel(BT, BK):
                    kv = dgc_a_s[i, d]
                    dks = dKs_f[i, d]
                    if use_seg:
                        dks = T.if_then_else(lr_s[i] == lr_s[BT - 1], dks, 0.0)
                    eks = T.exp(T.min(gc_s[BT - 1, d] - gc_s[i, d], 0.0))
                    prod_k_f[i, d] = dks * kv * eks
                T.reduce_sum(prod_k_f, dgl_ks_f, dim=0, clear=True)
                for d in T.Parallel(BK):
                    dgl_ks_s[d] = dgl_ks_f[d]
                T.sync_threads()

                for i, d in T.Parallel(BT, BK):
                    kv = dgc_a_s[i, d]
                    qv = dgc_b_s[i, d]
                    eg = T.exp(T.min(gc_s[i, d], 0.0))
                    eks = T.exp(T.min(gc_s[BT - 1, d] - gc_s[i, d], 0.0))
                    dks = dKs_f[i, d]
                    if use_seg:
                        dks = T.if_then_else(lr_s[i] == lr_s[BT - 1], dks, 0.0)
                    dkbeg = d_kbeg[bx, hx, t_base + i, k_base + d]
                    dqeg = dQeg_f[i, d]

                    dkb_val = dkbeg * eg + dkb_p_f[i, d]
                    dq_val = (dqeg * eg + dq_a_f[i, d]) * scale
                    dk_val = dks * eks + dk_ap_f[i, d] + dkb_val * beta_s[i]

                    dQ_pre[bx, hx, t_base + i, k_base + d] = dq_val
                    dK_pre[bx, hx, t_base + i, k_base + d] = dk_val

                    prod_k_f[i, d] = dkb_val * kv

                    kb_val = kv * beta_s[i]
                    d_eg = dqeg * qv + dkbeg * kb_val
                    dgc_base = (
                        -dks * kv * eks + qv * dq_a_f[i, d] + kb_val * dkb_p_f[i, d] - kv * dk_ap_f[i, d] + d_eg * eg
                    )
                    dQeg_f[i, d] = T.if_then_else(
                        i == BT - 1,
                        dgc_base + d_gl_state[bx, hx, cx, k_base + d] + dgl_ks_s[d],
                        dgc_base,
                    )
                T.reduce_sum(prod_k_f, row_f, dim=1, clear=True)
                for i in T.Parallel(BT):
                    dbeta_acc_f[i] = dbeta_acc_f[i] + row_f[i]
                T.sync_threads()

                for i, d in T.Parallel(BT, BK):
                    dgc_a_s[i, d] = dQeg_f[i, d]
                T.sync_threads()

                # 2D Ping-Pong Hillis-Steele suffix sum for dDecay
                for i, d in T.Parallel(BT, BK):
                    dgc_b_s[i, d] = T.if_then_else(
                        i + 1 < BT, dgc_a_s[i, d] + dgc_a_s[T.min(i + 1, BT - 1), d], dgc_a_s[i, d]
                    )
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    dgc_a_s[i, d] = T.if_then_else(
                        i + 2 < BT, dgc_b_s[i, d] + dgc_b_s[T.min(i + 2, BT - 1), d], dgc_b_s[i, d]
                    )
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    dgc_b_s[i, d] = T.if_then_else(
                        i + 4 < BT, dgc_a_s[i, d] + dgc_a_s[T.min(i + 4, BT - 1), d], dgc_a_s[i, d]
                    )
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    dgc_a_s[i, d] = T.if_then_else(
                        i + 8 < BT, dgc_b_s[i, d] + dgc_b_s[T.min(i + 8, BT - 1), d], dgc_b_s[i, d]
                    )
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    dgc_b_s[i, d] = T.if_then_else(
                        i + 16 < BT, dgc_a_s[i, d] + dgc_a_s[T.min(i + 16, BT - 1), d], dgc_a_s[i, d]
                    )
                T.sync_threads()
                if BT == 64:
                    for i, d in T.Parallel(BT, BK):
                        dgc_a_s[i, d] = T.if_then_else(
                            i + 32 < BT, dgc_b_s[i, d] + dgc_b_s[T.min(i + 32, BT - 1), d], dgc_b_s[i, d]
                        )
                    T.sync_threads()
                else:
                    for i, d in T.Parallel(BT, BK):
                        dgc_a_s[i, d] = dgc_b_s[i, d]
                    T.sync_threads()

                for i, d in T.Parallel(BT, BK):
                    t = t_base + i
                    if t < L:
                        is_live = val_s[i] != 0
                        dDecay_out[bx, hx, t, k_base + d] = T.if_then_else(is_live, dgc_a_s[i, d], 0.0)
                T.sync_threads()

            for i in T.Parallel(BT):
                t = t_base + i
                if t < L:
                    is_live = val_s[i] != 0
                    dBeta_out[bx, hx, t] = T.if_then_else(is_live, dbeta_acc_f[i], 0.0)

    return kda_chunk_bwd_dqk


def make_kda_l2norm_bwd_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    block_t: int,
    use_qk_l2norm: bool,
    use_seg: bool,
    dtype,
    threads: int = 128,
):
    """Project FP32 ``dQ_pre, dK_pre`` through optional L2-norm backward and cast to ``dtype``."""
    ts = _dtype_str(dtype)
    accum = "float32"
    B, H, L, Kd = batch, num_heads, seq_len, k_dim
    BT = block_t
    NC = (L + BT - 1) // BT
    S_pad = NC * BT
    BK = 32
    inv_scale = math.sqrt(Kd)
    val_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    val_dtype = "int32" if use_seg else accum

    @T.prim_func
    def kda_l2norm_bwd(
        dQ_pre: T.Tensor((B, H, S_pad, Kd), accum),
        dK_pre: T.Tensor((B, H, S_pad, Kd), accum),
        Q_hat: T.Tensor((B, H, S_pad, Kd), accum),
        K_hat: T.Tensor((B, H, S_pad, Kd), accum),
        Q_inv: T.Tensor((B, H, S_pad), accum),
        K_inv: T.Tensor((B, H, S_pad), accum),
        Valid: T.Tensor(val_shape, val_dtype),
        dQ_out: T.Tensor((B, H, L, Kd), ts),
        dK_out: T.Tensor((B, H, L, Kd), ts),
    ):
        with T.Kernel(NC, H, B, threads=threads) as (cx, hx, bx):
            t_base = cx * BT
            q_inv_s = T.alloc_shared((BT,), accum)
            k_inv_s = T.alloc_shared((BT,), accum)
            dotq_s = T.alloc_shared((BT,), accum)
            dotk_s = T.alloc_shared((BT,), accum)
            val_s = T.alloc_shared((BT,), "int32")

            prod_q_f = T.alloc_fragment((BT, BK), accum)
            prod_k_f = T.alloc_fragment((BT, BK), accum)
            row_q_f = T.alloc_fragment((BT,), accum)
            row_k_f = T.alloc_fragment((BT,), accum)
            dotq_acc_f = T.alloc_fragment((BT,), accum)
            dotk_acc_f = T.alloc_fragment((BT,), accum)

            for i in T.Parallel(BT):
                t = t_base + i
                q_inv_s[i] = Q_inv[bx, hx, t]
                k_inv_s[i] = K_inv[bx, hx, t]
                if use_seg:
                    val_s[i] = Valid[bx, t]
                else:
                    val_s[i] = T.if_then_else(t < L, 1, 0)
            T.sync_threads()

            if use_qk_l2norm:
                T.clear(dotq_acc_f)
                T.clear(dotk_acc_f)
                for kb in T.serial(Kd // BK):
                    k_base = kb * BK
                    for i, d in T.Parallel(BT, BK):
                        qn = Q_hat[bx, hx, t_base + i, k_base + d] * inv_scale
                        kn = K_hat[bx, hx, t_base + i, k_base + d]
                        prod_q_f[i, d] = dQ_pre[bx, hx, t_base + i, k_base + d] * qn
                        prod_k_f[i, d] = dK_pre[bx, hx, t_base + i, k_base + d] * kn
                    T.reduce_sum(prod_q_f, row_q_f, dim=1, clear=True)
                    T.reduce_sum(prod_k_f, row_k_f, dim=1, clear=True)
                    for i in T.Parallel(BT):
                        dotq_acc_f[i] = dotq_acc_f[i] + row_q_f[i]
                        dotk_acc_f[i] = dotk_acc_f[i] + row_k_f[i]
                for i in T.Parallel(BT):
                    dotq_s[i] = dotq_acc_f[i]
                    dotk_s[i] = dotk_acc_f[i]
                T.sync_threads()
                for kb in T.serial(Kd // BK):
                    k_base = kb * BK
                    for i, d in T.Parallel(BT, BK):
                        t = t_base + i
                        if t < L:
                            is_live = val_s[i] != 0
                            qn = Q_hat[bx, hx, t_base + i, k_base + d] * inv_scale
                            kn = K_hat[bx, hx, t_base + i, k_base + d]
                            dq_v = q_inv_s[i] * (dQ_pre[bx, hx, t_base + i, k_base + d] - qn * dotq_s[i])
                            dk_v = k_inv_s[i] * (dK_pre[bx, hx, t_base + i, k_base + d] - kn * dotk_s[i])
                            dQ_out[bx, hx, t, k_base + d] = T.Cast(ts, T.if_then_else(is_live, dq_v, 0.0))
                            dK_out[bx, hx, t, k_base + d] = T.Cast(ts, T.if_then_else(is_live, dk_v, 0.0))
            else:
                for kb in T.serial(Kd // BK):
                    k_base = kb * BK
                    for i, d in T.Parallel(BT, BK):
                        t = t_base + i
                        if t < L:
                            is_live = val_s[i] != 0
                            dq_v = dQ_pre[bx, hx, t_base + i, k_base + d]
                            dk_v = dK_pre[bx, hx, t_base + i, k_base + d]
                            dQ_out[bx, hx, t, k_base + d] = T.Cast(ts, T.if_then_else(is_live, dq_v, 0.0))
                            dK_out[bx, hx, t, k_base + d] = T.Cast(ts, T.if_then_else(is_live, dk_v, 0.0))

    return kda_l2norm_bwd


# ==============================================================================
# SERIAL PER-CHANNEL FALLBACK (FOR SMALL / UNALIGNED K, V OR NON-MULTIPLE chunk_size)
# ==============================================================================


def make_kda_serial_fwd_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    chunk_size: int,
    emit_post_h: bool,
    use_qk_l2norm: bool,
    use_seg: bool,
    continue_initial_state: bool,
    dtype,
    threads: int = 128,
):
    """Serial per-channel-decay KDA forward kernel for arbitrary shapes / chunk sizes."""
    ts = _dtype_str(dtype)
    accum = "float32"
    B, H, L, Kd, Vd = batch, num_heads, seq_len, k_dim, v_dim
    CS = chunk_size
    NC_out = (L + CS - 1) // CS
    HS = L + 1 + (L % 2)
    scale = 1.0 / math.sqrt(Kd)
    meta_shape = (B, L) if use_seg else (B, H, L, Kd)
    meta_dtype = "int32" if use_seg else ts
    post_shape = (B * NC_out, H, Kd, Vd) if emit_post_h else (1, 1, 1, 1)

    @T.prim_func
    def kda_serial_fwd(
        Q: T.Tensor((B, H, L, Kd), ts),
        K: T.Tensor((B, H, L, Kd), ts),
        V: T.Tensor((B, H, L, Vd), ts),
        Beta: T.Tensor((B, H, L), accum),
        Decay: T.Tensor((B, H, L, Kd), accum),
        H0: T.Tensor((B, H, Kd, Vd), accum),
        ResetFlags: T.Tensor(meta_shape, meta_dtype),
        Valid: T.Tensor(meta_shape, meta_dtype),
        O: T.Tensor((B, H, L, Vd), accum),
        Hf: T.Tensor((B, H, Kd, Vd), accum),
        PostH: T.Tensor(post_shape, accum),
        HScan: T.Tensor((B, HS, H, Kd, Vd), accum),
    ):
        with T.Kernel(H, B, threads=threads) as (hx, bx):
            h_state = T.alloc_fragment((Kd, Vd), accum)
            prod_2d = T.alloc_fragment((Kd, Vd), accum)
            q_s = T.alloc_shared((Kd,), accum)
            k_s = T.alloc_shared((Kd,), accum)
            g_s = T.alloc_shared((Kd,), accum)
            v_s = T.alloc_shared((Vd,), accum)
            delta_s = T.alloc_shared((Vd,), accum)
            q_sq = T.alloc_fragment((Kd,), accum)
            k_sq = T.alloc_fragment((Kd,), accum)
            q_norm = T.alloc_fragment((1,), accum)
            k_norm = T.alloc_fragment((1,), accum)
            inv_q = T.alloc_fragment((1,), accum)
            inv_k = T.alloc_fragment((1,), accum)
            k_state = T.alloc_fragment((Vd,), accum)
            out_acc = T.alloc_fragment((Vd,), accum)
            beta_val = T.alloc_fragment((1,), accum)
            _hs_ref = T.alloc_fragment((1,), accum)
            _hs_ref[0] = HS

            for i, j in T.Parallel(Kd, Vd):
                init_v = H0[bx, hx, i, j]
                if use_seg:
                    if not continue_initial_state:
                        init_v = 0.0
                h_state[i, j] = init_v
                HScan[bx, 0, hx, i, j] = init_v

            for t in T.serial(L):
                for i in T.Parallel(Kd):
                    qv = T.Cast(accum, Q[bx, hx, t, i])
                    kv = T.Cast(accum, K[bx, hx, t, i])
                    gv = T.exp(T.min(Decay[bx, hx, t, i], 0.0))
                    if use_seg:
                        live_i = Valid[bx, t] != 0
                        qv = T.if_then_else(live_i, qv, 0.0)
                        kv = T.if_then_else(live_i, kv, 0.0)
                        gv = T.if_then_else(live_i, gv, 1.0)
                    q_s[i] = qv
                    k_s[i] = kv
                    g_s[i] = gv
                for j in T.Parallel(Vd):
                    vv = T.Cast(accum, V[bx, hx, t, j])
                    if use_seg:
                        vv = T.if_then_else(Valid[bx, t] != 0, vv, 0.0)
                    v_s[j] = vv
                T.sync_threads()

                if use_qk_l2norm:
                    for i in T.Parallel(Kd):
                        q_sq[i] = q_s[i] * q_s[i]
                        k_sq[i] = k_s[i] * k_s[i]
                    T.reduce_sum(q_sq, q_norm, dim=0, clear=True)
                    T.reduce_sum(k_sq, k_norm, dim=0, clear=True)
                    if use_seg:
                        live_s = Valid[bx, t] != 0
                        inv_q[0] = T.if_then_else(live_s, 1.0 / T.sqrt(q_norm[0] + 1e-6), 0.0)
                        inv_k[0] = T.if_then_else(live_s, 1.0 / T.sqrt(k_norm[0] + 1e-6), 0.0)
                    else:
                        inv_q[0] = 1.0 / T.sqrt(q_norm[0] + 1e-6)
                        inv_k[0] = 1.0 / T.sqrt(k_norm[0] + 1e-6)
                    for i in T.Parallel(Kd):
                        q_sq[i] = q_s[i] * inv_q[0] * scale
                        k_sq[i] = k_s[i] * inv_k[0]
                    T.sync_threads()
                    for i in T.Parallel(Kd):
                        q_s[i] = q_sq[i]
                        k_s[i] = k_sq[i]
                else:
                    for i in T.Parallel(Kd):
                        q_sq[i] = q_s[i] * scale
                    T.sync_threads()
                    for i in T.Parallel(Kd):
                        q_s[i] = q_sq[i]
                T.sync_threads()

                if use_seg:
                    beta_val[0] = T.if_then_else(Valid[bx, t] != 0, Beta[bx, hx, t], 0.0)
                else:
                    beta_val[0] = Beta[bx, hx, t]

                for i, j in T.Parallel(Kd, Vd):
                    base_h = h_state[i, j]
                    if use_seg:
                        base_h = T.if_then_else(ResetFlags[bx, t] != 0, 0.0, base_h)
                    h_state[i, j] = base_h * g_s[i]
                    prod_2d[i, j] = h_state[i, j] * k_s[i]
                T.reduce_sum(prod_2d, k_state, dim=0, clear=True)

                for j in T.Parallel(Vd):
                    delta_s[j] = beta_val[0] * (v_s[j] - k_state[j])
                T.sync_threads()

                for i, j in T.Parallel(Kd, Vd):
                    h_state[i, j] = h_state[i, j] + k_s[i] * delta_s[j]
                    prod_2d[i, j] = h_state[i, j] * q_s[i]
                T.reduce_sum(prod_2d, out_acc, dim=0, clear=True)

                for j in T.Parallel(Vd):
                    ov = out_acc[j]
                    if use_seg:
                        ov = T.if_then_else(Valid[bx, t] != 0, ov, 0.0)
                    O[bx, hx, t, j] = ov
                for i, j in T.Parallel(Kd, Vd):
                    HScan[bx, t + 1, hx, i, j] = h_state[i, j]
                if emit_post_h:
                    c_out = t // CS
                    is_out_step = ((t + 1) % CS == 0) | (t == L - 1)
                    for i, j in T.Parallel(Kd, Vd):
                        if is_out_step:
                            PostH[bx * NC_out + c_out, hx, i, j] = h_state[i, j]
                T.sync_threads()

            for i, j in T.Parallel(Kd, Vd):
                Hf[bx, hx, i, j] = h_state[i, j]

    return kda_serial_fwd


def make_kda_serial_bwd_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    chunk_size: int,
    use_qk_l2norm: bool,
    use_seg: bool,
    continue_initial_state: bool,
    use_post_grad: bool,
    dtype,
    threads: int = 128,
):
    """Serial per-channel-decay KDA backward kernel for arbitrary shapes / chunk sizes."""
    ts = _dtype_str(dtype)
    accum = "float32"
    B, H, L, Kd, Vd = batch, num_heads, seq_len, k_dim, v_dim
    CS = chunk_size
    NC_out = (L + CS - 1) // CS
    HS = L + 1 + (L % 2)
    scale = 1.0 / math.sqrt(Kd)
    meta_shape = (B, L) if use_seg else (B, H, L, Kd)
    meta_dtype = "int32" if use_seg else ts
    dpost_shape = (B * NC_out, H, Kd, Vd) if use_post_grad else (B, H, Kd, Vd)

    @T.prim_func
    def kda_serial_bwd(
        Q: T.Tensor((B, H, L, Kd), ts),
        K: T.Tensor((B, H, L, Kd), ts),
        V: T.Tensor((B, H, L, Vd), ts),
        Beta: T.Tensor((B, H, L), accum),
        Decay: T.Tensor((B, H, L, Kd), accum),
        HScan: T.Tensor((B, HS, H, Kd, Vd), accum),
        ResetFlags: T.Tensor(meta_shape, meta_dtype),
        Valid: T.Tensor(meta_shape, meta_dtype),
        dO: T.Tensor((B, H, L, Vd), accum),
        dHf: T.Tensor((B, H, Kd, Vd), accum),
        dPostH: T.Tensor(dpost_shape, accum),
        dQ: T.Tensor((B, H, L, Kd), ts),
        dK: T.Tensor((B, H, L, Kd), ts),
        dV: T.Tensor((B, H, L, Vd), ts),
        dBeta: T.Tensor((B, H, L), accum),
        dDecay: T.Tensor((B, H, L, Kd), accum),
        dH0: T.Tensor((B, H, Kd, Vd), accum),
    ):
        with T.Kernel(H, B, threads=threads) as (hx, bx):
            dh = T.alloc_fragment((Kd, Vd), accum)
            dh_pre = T.alloc_fragment((Kd, Vd), accum)
            h_prev = T.alloc_fragment((Kd, Vd), accum)
            prod_2d = T.alloc_fragment((Kd, Vd), accum)

            q_raw_s = T.alloc_shared((Kd,), accum)
            k_raw_s = T.alloc_shared((Kd,), accum)
            q_s = T.alloc_shared((Kd,), accum)
            k_s = T.alloc_shared((Kd,), accum)
            g_s = T.alloc_shared((Kd,), accum)
            v_s = T.alloc_shared((Vd,), accum)
            do_s = T.alloc_shared((Vd,), accum)
            kv_mem_s = T.alloc_shared((Vd,), accum)
            delta_s = T.alloc_shared((Vd,), accum)
            ddelta_s = T.alloc_shared((Vd,), accum)
            dkv_s = T.alloc_shared((Vd,), accum)
            dv_s = T.alloc_shared((Vd,), accum)
            dq_s = T.alloc_shared((Kd,), accum)
            dk1_s = T.alloc_shared((Kd,), accum)
            dk_s = T.alloc_shared((Kd,), accum)

            q_sq_f = T.alloc_fragment((Kd,), accum)
            k_sq_f = T.alloc_fragment((Kd,), accum)
            kv_mem_f = T.alloc_fragment((Vd,), accum)
            dq_f = T.alloc_fragment((Kd,), accum)
            dk1_f = T.alloc_fragment((Kd,), accum)
            ddelta_f = T.alloc_fragment((Vd,), accum)
            dk2_f = T.alloc_fragment((Kd,), accum)
            dbeta_f = T.alloc_fragment((Vd,), accum)
            dg_rows_f = T.alloc_fragment((Kd,), accum)
            dotq_f = T.alloc_fragment((Kd,), accum)
            dotk_f = T.alloc_fragment((Kd,), accum)

            q_norm = T.alloc_fragment((1,), accum)
            k_norm = T.alloc_fragment((1,), accum)
            inv_q = T.alloc_fragment((1,), accum)
            inv_k = T.alloc_fragment((1,), accum)
            beta_val = T.alloc_fragment((1,), accum)
            dbeta_acc = T.alloc_fragment((1,), accum)
            dotq = T.alloc_fragment((1,), accum)
            dotk = T.alloc_fragment((1,), accum)
            _hs_ref = T.alloc_fragment((1,), accum)
            _hs_ref[0] = HS

            for i, j in T.Parallel(Kd, Vd):
                dh[i, j] = dHf[bx, hx, i, j]

            for t_iter in T.serial(L):
                t = L - 1 - t_iter
                if use_post_grad:
                    c_out = t // CS
                    is_out_step = ((t + 1) % CS == 0) | (t == L - 1)
                    for i, j in T.Parallel(Kd, Vd):
                        if is_out_step:
                            dh[i, j] = dh[i, j] + dPostH[bx * NC_out + c_out, hx, i, j]

                for i in T.Parallel(Kd):
                    qv = T.Cast(accum, Q[bx, hx, t, i])
                    kv = T.Cast(accum, K[bx, hx, t, i])
                    gv = T.exp(T.min(Decay[bx, hx, t, i], 0.0))
                    if use_seg:
                        live_i = Valid[bx, t] != 0
                        qv = T.if_then_else(live_i, qv, 0.0)
                        kv = T.if_then_else(live_i, kv, 0.0)
                        gv = T.if_then_else(live_i, gv, 1.0)
                    q_raw_s[i] = qv
                    k_raw_s[i] = kv
                    g_s[i] = gv
                for j in T.Parallel(Vd):
                    vv = T.Cast(accum, V[bx, hx, t, j])
                    dov = dO[bx, hx, t, j]
                    if use_seg:
                        live_j = Valid[bx, t] != 0
                        vv = T.if_then_else(live_j, vv, 0.0)
                        dov = T.if_then_else(live_j, dov, 0.0)
                    v_s[j] = vv
                    do_s[j] = dov
                T.sync_threads()

                if use_qk_l2norm:
                    for i in T.Parallel(Kd):
                        q_sq_f[i] = q_raw_s[i] * q_raw_s[i]
                        k_sq_f[i] = k_raw_s[i] * k_raw_s[i]
                    T.reduce_sum(q_sq_f, q_norm, dim=0, clear=True)
                    T.reduce_sum(k_sq_f, k_norm, dim=0, clear=True)
                    if use_seg:
                        live_s = Valid[bx, t] != 0
                        inv_q[0] = T.if_then_else(live_s, 1.0 / T.sqrt(q_norm[0] + 1e-6), 0.0)
                        inv_k[0] = T.if_then_else(live_s, 1.0 / T.sqrt(k_norm[0] + 1e-6), 0.0)
                    else:
                        inv_q[0] = 1.0 / T.sqrt(q_norm[0] + 1e-6)
                        inv_k[0] = 1.0 / T.sqrt(k_norm[0] + 1e-6)
                    for i in T.Parallel(Kd):
                        q_s[i] = q_raw_s[i] * inv_q[0]
                        k_s[i] = k_raw_s[i] * inv_k[0]
                else:
                    inv_q[0] = 1.0
                    inv_k[0] = 1.0
                    for i in T.Parallel(Kd):
                        q_s[i] = q_raw_s[i]
                        k_s[i] = k_raw_s[i]
                T.sync_threads()

                if use_seg:
                    beta_val[0] = T.if_then_else(Valid[bx, t] != 0, Beta[bx, hx, t], 0.0)
                else:
                    beta_val[0] = Beta[bx, hx, t]

                for i, j in T.Parallel(Kd, Vd):
                    hp = HScan[bx, t, hx, i, j]
                    if use_seg:
                        hp = T.if_then_else(ResetFlags[bx, t] != 0, 0.0, hp)
                    h_prev[i, j] = hp
                    prod_2d[i, j] = hp * g_s[i] * k_s[i]
                T.reduce_sum(prod_2d, kv_mem_f, dim=0, clear=True)
                for j in T.Parallel(Vd):
                    kv_mem_s[j] = kv_mem_f[j]
                T.sync_threads()

                for j in T.Parallel(Vd):
                    delta_s[j] = beta_val[0] * (v_s[j] - kv_mem_s[j])
                T.sync_threads()

                for i, j in T.Parallel(Kd, Vd):
                    prod_2d[i, j] = HScan[bx, t + 1, hx, i, j] * do_s[j]
                T.reduce_sum(prod_2d, dq_f, dim=1, clear=True)
                for i in T.Parallel(Kd):
                    dq_s[i] = dq_f[i] * scale

                for i, j in T.Parallel(Kd, Vd):
                    dh_pre[i, j] = dh[i, j] + q_s[i] * scale * do_s[j]
                    prod_2d[i, j] = dh_pre[i, j] * delta_s[j]
                T.reduce_sum(prod_2d, dk1_f, dim=1, clear=True)
                for i in T.Parallel(Kd):
                    dk1_s[i] = dk1_f[i]

                for i, j in T.Parallel(Kd, Vd):
                    prod_2d[i, j] = dh_pre[i, j] * k_s[i]
                T.reduce_sum(prod_2d, ddelta_f, dim=0, clear=True)
                for j in T.Parallel(Vd):
                    ddelta_s[j] = ddelta_f[j]
                T.sync_threads()

                for j in T.Parallel(Vd):
                    dv_s[j] = ddelta_s[j] * beta_val[0]
                    dkv_s[j] = -ddelta_s[j] * beta_val[0]
                    dbeta_f[j] = ddelta_s[j] * (v_s[j] - kv_mem_s[j])
                T.reduce_sum(dbeta_f, dbeta_acc, dim=0, clear=True)
                T.sync_threads()

                for i, j in T.Parallel(Kd, Vd):
                    dh_pre[i, j] = dh_pre[i, j] + dkv_s[j] * k_s[i]
                    prod_2d[i, j] = dkv_s[j] * h_prev[i, j] * g_s[i]
                T.reduce_sum(prod_2d, dk2_f, dim=1, clear=True)
                for i in T.Parallel(Kd):
                    dk_s[i] = dk1_s[i] + dk2_f[i]

                for i, j in T.Parallel(Kd, Vd):
                    prod_2d[i, j] = dh_pre[i, j] * h_prev[i, j]
                T.reduce_sum(prod_2d, dg_rows_f, dim=1, clear=True)
                T.sync_threads()

                if use_qk_l2norm:
                    for i in T.Parallel(Kd):
                        dotq_f[i] = dq_s[i] * q_s[i]
                        dotk_f[i] = dk_s[i] * k_s[i]
                    T.reduce_sum(dotq_f, dotq, dim=0, clear=True)
                    T.reduce_sum(dotk_f, dotk, dim=0, clear=True)
                    for i in T.Parallel(Kd):
                        dqv = inv_q[0] * (dq_s[i] - q_s[i] * dotq[0])
                        dkv = inv_k[0] * (dk_s[i] - k_s[i] * dotk[0])
                        if use_seg:
                            live_i = Valid[bx, t] != 0
                            dqv = T.if_then_else(live_i, dqv, 0.0)
                            dkv = T.if_then_else(live_i, dkv, 0.0)
                        dQ[bx, hx, t, i] = T.Cast(ts, dqv)
                        dK[bx, hx, t, i] = T.Cast(ts, dkv)
                else:
                    for i in T.Parallel(Kd):
                        dqv = dq_s[i]
                        dkv = dk_s[i]
                        if use_seg:
                            live_i = Valid[bx, t] != 0
                            dqv = T.if_then_else(live_i, dqv, 0.0)
                            dkv = T.if_then_else(live_i, dkv, 0.0)
                        dQ[bx, hx, t, i] = T.Cast(ts, dqv)
                        dK[bx, hx, t, i] = T.Cast(ts, dkv)

                for j in T.Parallel(Vd):
                    dvv = dv_s[j]
                    if use_seg:
                        dvv = T.if_then_else(Valid[bx, t] != 0, dvv, 0.0)
                    dV[bx, hx, t, j] = T.Cast(ts, dvv)

                if use_seg:
                    dBeta[bx, hx, t] = T.if_then_else(Valid[bx, t] != 0, dbeta_acc[0], 0.0)
                else:
                    dBeta[bx, hx, t] = dbeta_acc[0]

                for i in T.Parallel(Kd):
                    dgv = dg_rows_f[i] * g_s[i]
                    if use_seg:
                        dgv = T.if_then_else(Valid[bx, t] != 0, dgv, 0.0)
                    dDecay[bx, hx, t, i] = dgv

                for i, j in T.Parallel(Kd, Vd):
                    next_dh = dh_pre[i, j] * g_s[i]
                    if use_seg:
                        next_dh = T.if_then_else(ResetFlags[bx, t] != 0, 0.0, next_dh)
                    dh[i, j] = next_dh
                T.sync_threads()

            for i, j in T.Parallel(Kd, Vd):
                final_dh0 = dh[i, j]
                if use_seg:
                    if not continue_initial_state:
                        final_dh0 = 0.0
                dH0[bx, hx, i, j] = final_dh0

    return kda_serial_bwd


# ==============================================================================
# BLACKWELL SM100 TMEM + tcgen05 CHUNKED KDA KERNELS (FWD + BWD)
# ==============================================================================


def _validate_sm100_tmem_kda_args(
    *,
    block_t: int,
    k_dim: int,
    v_dim: int,
    threads: int,
    kernel_name: str,
) -> None:
    """Validate Blackwell SM100 TMEM + ``tcgen05`` geometry invariants for ``kda_chunk``."""
    if int(block_t) != 64:
        raise ValueError(f"{kernel_name} requires block_t == 64, got {block_t}.")
    if int(k_dim) not in (64, 128):
        raise ValueError(f"{kernel_name} requires k_dim in (64, 128), got {k_dim}.")
    if int(v_dim) < 64 or (int(v_dim) % 64) != 0:
        raise ValueError(f"{kernel_name} requires v_dim >= 64 and divisible by 64, got {v_dim}.")
    if int(threads) != 128:
        raise ValueError(f"{kernel_name} requires threads == 128, got {threads}.")


def make_kda_chunk_wy_prep_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    use_qk_l2norm: bool,
    use_seg: bool,
    high_prec: bool,
    dtype,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Stage 1 (WY prep + 4-level packed pairwise decay).

    Uses dual uniform ``128x64`` TMEM accumulators (``C_tmem``, ``C34_tmem`` = 128 cols)
    with dedicated phase-tracked mbarriers and ``T.use_swizzle(panel_size=16)``:

    * 2-thread-per-column register prefix sum of ``Decay`` -> ``G_cs`` fused with
      ``Q_hat``/``K_hat`` load (2 syncs/kb instead of 8; 8x less SMEM traffic).
    * Fuses Level-1 ``(32:64, 0:32)`` + Level-2 ``2x(16x16)`` into ``C_tmem`` and
      Level-3 ``4x(8x8)`` + Level-4 ``8x(4x4)`` into ``C34_tmem`` via native
      ``128x64x64`` ``tcgen05.mma`` (single-pass ``bf16`` when ``high_prec=False``,
      ``bf16x3`` when ``high_prec=True``; fused ``K*beta``/``Q`` packing halves
      ``T.exp2`` count; every exponent unconditionally ``<= 0``).
    * Overlaps 4-wide bank-conflict-free ``LDS.128`` packed ``4x4`` diagonals
      (96 strict-lower pairs on warps 0-2 + 64 zero-exp diag entries on warp 3)
      with ``C34_tmem`` ``tcgen05.mma``.
    * Zero-sync 64-thread column-independent ``16x16`` unit lower-triangular inverse
      (1 sync instead of 15) + bank-conflict-free skewed-column ``(d + j) % 64``
      transposes + overlapped ``W`` (``C_tmem``) and ``U`` (``C34_tmem``) GEMMs.
    * Keeps every SMEM allocation an exact 1024-byte multiple (73 KiB ``l_aligned``
      ``high_prec=False`` -> 3 CTAs/SM / 97 KiB ``high_prec=True`` -> 2 CTAs/SM).
    """
    ts = _dtype_str(dtype)
    bf = "bfloat16"
    accum = "float32"
    log2e = _LOG2E
    B, H, L, Kd, Vd = int(batch), int(num_heads), int(seq_len), int(k_dim), int(v_dim)
    BT = int(block_t)
    eff_threads = int(threads)
    _validate_sm100_tmem_kda_args(
        block_t=BT,
        k_dim=Kd,
        v_dim=Vd,
        threads=eff_threads,
        kernel_name="kda_chunk_wy_prep_sm100_tmem",
    )

    NC = (L + BT - 1) // BT
    S_pad = NC * BT
    BK = 64
    num_kb = Kd // BK
    num_v128 = Vd // 128
    has_v64_tail = (Vd % 128) == 64
    fuse_k64_v64 = (Kd == 64) and has_v64_tail
    l_aligned = (not use_seg) and ((L % BT) == 0)
    scale = 1.0 / math.sqrt(Kd)
    lr_shape = (B, S_pad) if use_seg else (B, H, L, Kd)
    lr_dtype = "int32" if use_seg else ts

    @T.prim_func
    def kda_chunk_wy_prep_sm100_tmem(
        Q: T.Tensor((B, H, L, Kd), ts),
        K: T.Tensor((B, H, L, Kd), ts),
        V: T.Tensor((B, H, L, Vd), ts),
        Beta: T.Tensor((B, H, L), accum),
        Decay: T.Tensor((B, H, L, Kd), accum),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        Valid: T.Tensor(lr_shape, lr_dtype),
        W: T.Tensor((B, H, S_pad, Kd), accum),
        U: T.Tensor((B, H, S_pad, Vd), accum),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        T_mat: T.Tensor((B, H, S_pad, BT), accum),
        Attn_qk: T.Tensor((B, H, S_pad, BT), accum),
        Q_hat: T.Tensor((B, H, S_pad, Kd), accum),
        K_hat: T.Tensor((B, H, S_pad, Kd), accum),
        Q_inv: T.Tensor((B, H, S_pad), accum),
        K_inv: T.Tensor((B, H, S_pad), accum),
    ):
        with T.Kernel(NC, H, B, threads=eff_threads) as (cx, hx, bx):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            t_base = cx * BT

            # 2D tcgen05 SMEM tiles allocated FIRST (exact 1024B multiples)
            L_hi_sh = T.alloc_shared((128, 64), bf)
            R_hi_sh = T.alloc_shared((64, 64), bf)
            if high_prec:
                L_lo_sh = T.alloc_shared((128, 64), bf)
                R_lo_sh = T.alloc_shared((64, 64), bf)

            # 2D FP32 scratch tiles (exact 1024B multiples so MergeSharedMemoryAllocations
            # keeps all tcgen05 SWIZZLE_128B operands strictly 1024B-aligned and float4-vectorized).
            # Total SMEM: 73-74 KiB (high_prec=False -> 3 CTAs/SM) / 97-98 KiB (high_prec=True -> 2 CTAs/SM)
            S0_sh = T.alloc_shared((64, 64), accum)
            S1_sh = T.alloc_shared((64, 64), accum)
            S2_sh = T.alloc_shared((64, 64), accum)

            # Packed 1D auxiliary SMEM LAST (1024B each):
            # aux_f32_sh: [0]=beta, [1]=q_inv, [2]=k_inv, [3]=g_cs_half0
            # aux_i32_sh: [0]=lr, [1]=val (omitted when l_aligned)
            aux_f32_sh = T.alloc_shared((4, 64), accum)
            if not l_aligned:
                aux_i32_sh = T.alloc_shared((4, 64), "int32")

            # Dual uniform 128-row Blackwell TMEM accumulators (128 cols <= 512) + phase-tracked mbarriers
            C_tmem = T.alloc_tmem((128, 64), accum)
            C34_tmem = T.alloc_tmem((128, 64), accum)
            mbar_c = T.alloc_barrier(1)
            mbar_c34 = T.alloc_barrier(1)
            p_c = T.alloc_var("int32")
            p_c = 0
            p_c34 = T.alloc_var("int32")
            p_c34 = 0

            # Scalar register accumulators (outside T.Parallel -> zero fragment overhead)
            cs_acc = T.alloc_var(accum)
            inv_acc = T.alloc_var(accum)

            C_local = T.alloc_fragment((128, 64), accum)
            # Packed 4x4 diagonal accumulators (slots 0..95 = 96 strict-lower pairs;
            # slots 96..127 = 64 diagonal attn_qk[i,i] split across diag_pair_f & diag_aqk_f)
            diag_pair_f = T.alloc_fragment((128,), accum)
            diag_aqk_f = T.alloc_fragment((128,), accum)
            M1_f = T.alloc_fragment((32, 16), accum)
            M2_f = T.alloc_fragment((32, 32), accum)
            if use_qk_l2norm:
                sq_f = T.alloc_fragment((64, 64), accum)
                norm_f = T.alloc_fragment((64,), accum)
                q_sum_f = T.alloc_fragment((64,), accum)
                k_sum_f = T.alloc_fragment((64,), accum)

            # 1. Load metadata & beta
            for i in T.Parallel(64):
                t = t_base + i
                if use_seg:
                    aux_i32_sh[0, i] = LocalRun[bx, t]
                    live_i = Valid[bx, t]
                    aux_i32_sh[1, i] = live_i
                    aux_f32_sh[0, i] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
                elif l_aligned:
                    aux_f32_sh[0, i] = Beta[bx, hx, t]
                else:
                    aux_i32_sh[0, i] = 0
                    live_i = T.if_then_else(t < L, 1, 0)
                    aux_i32_sh[1, i] = live_i
                    aux_f32_sh[0, i] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
            T.sync_threads()

            # 2. Exact FP32 L2 norms of Q and K across BK=64 tiles
            if use_qk_l2norm:
                T.clear(q_sum_f)
                T.clear(k_sum_f)
                for kb in T.serial(num_kb):
                    k_base = kb * 64
                    if l_aligned:
                        for i, d in T.Parallel(64, 64):
                            qv = T.Cast(accum, Q[bx, hx, t_base + i, k_base + d])
                            sq_f[i, d] = qv * qv
                        T.reduce_sum(sq_f, norm_f, dim=1, clear=True)
                        for i in T.Parallel(64):
                            q_sum_f[i] = q_sum_f[i] + norm_f[i]
                        for i, d in T.Parallel(64, 64):
                            kv = T.Cast(accum, K[bx, hx, t_base + i, k_base + d])
                            sq_f[i, d] = kv * kv
                        T.reduce_sum(sq_f, norm_f, dim=1, clear=True)
                        for i in T.Parallel(64):
                            k_sum_f[i] = k_sum_f[i] + norm_f[i]
                    else:
                        for i, d in T.Parallel(64, 64):
                            t = t_base + i
                            is_live = aux_i32_sh[1, i] != 0
                            qv = T.if_then_else(is_live, T.Cast(accum, Q[bx, hx, T.min(t, L - 1), k_base + d]), 0.0)
                            sq_f[i, d] = qv * qv
                        T.reduce_sum(sq_f, norm_f, dim=1, clear=True)
                        for i in T.Parallel(64):
                            q_sum_f[i] = q_sum_f[i] + norm_f[i]
                        for i, d in T.Parallel(64, 64):
                            t = t_base + i
                            is_live = aux_i32_sh[1, i] != 0
                            kv = T.if_then_else(is_live, T.Cast(accum, K[bx, hx, T.min(t, L - 1), k_base + d]), 0.0)
                            sq_f[i, d] = kv * kv
                        T.reduce_sum(sq_f, norm_f, dim=1, clear=True)
                        for i in T.Parallel(64):
                            k_sum_f[i] = k_sum_f[i] + norm_f[i]
                for i in T.Parallel(64):
                    if l_aligned:
                        qi = 1.0 / T.sqrt(q_sum_f[i] + 1e-6)
                        ki = 1.0 / T.sqrt(k_sum_f[i] + 1e-6)
                    else:
                        is_live = aux_i32_sh[1, i] != 0
                        qi = T.if_then_else(is_live, 1.0 / T.sqrt(q_sum_f[i] + 1e-6), 1.0)
                        ki = T.if_then_else(is_live, 1.0 / T.sqrt(k_sum_f[i] + 1e-6), 1.0)
                    aux_f32_sh[1, i] = qi
                    aux_f32_sh[2, i] = ki
                    Q_inv[bx, hx, t_base + i] = qi
                    K_inv[bx, hx, t_base + i] = ki
            else:
                for i in T.Parallel(64):
                    aux_f32_sh[1, i] = 1.0
                    aux_f32_sh[2, i] = 1.0
                    Q_inv[bx, hx, t_base + i] = 1.0
                    K_inv[bx, hx, t_base + i] = 1.0
            T.sync_threads()

            # 3. 4-Level 128x64x64 tcgen05 pairwise contractions + bank-conflict-free 4x4 FP32 diagonals
            T.clear(diag_pair_f)
            T.clear(diag_aqk_f)

            for kb in T.serial(num_kb):
                k_base = kb * 64
                # 2-thread-per-column branchless register prefix sum of Decay -> S0_sh & aux_f32_sh[3] (2 syncs/kb!)
                d_cs = tid % 64
                row_base = (tid // 64) * 32
                cs_acc = 0.0
                for i_cs in T.serial(32):
                    row_cs = row_base + i_cs
                    if l_aligned:
                        dv = Decay[bx, hx, t_base + row_cs, k_base + d_cs]
                    else:
                        t_cs = t_base + row_cs
                        dv = T.if_then_else(
                            aux_i32_sh[1, row_cs] != 0,
                            Decay[bx, hx, T.min(t_cs, L - 1), k_base + d_cs],
                            0.0,
                        )
                    cs_acc = cs_acc + dv
                    S0_sh[row_cs, d_cs] = cs_acc
                if tid < 64:
                    aux_f32_sh[3, d_cs] = cs_acc
                T.sync_threads()

                # Branchless Pass 2: add lower-half carry to upper-half rows (own 32 rows per thread) + store G_cs
                carry_cs = T.if_then_else(tid >= 64, aux_f32_sh[3, d_cs], 0.0)
                for i_cs in T.serial(32):
                    row_cs = row_base + i_cs
                    g_val = S0_sh[row_cs, d_cs] + carry_cs
                    S0_sh[row_cs, d_cs] = g_val
                    G_cs[bx, hx, t_base + row_cs, k_base + d_cs] = g_val

                # Load normalized Q_hat -> S1_sh and K_hat -> S2_sh (100% branchless T.Parallel!)
                if l_aligned:
                    for i, d in T.Parallel(64, 64):
                        qv = T.Cast(accum, Q[bx, hx, t_base + i, k_base + d]) * aux_f32_sh[1, i] * scale
                        kv = T.Cast(accum, K[bx, hx, t_base + i, k_base + d]) * aux_f32_sh[2, i]
                        Q_hat[bx, hx, t_base + i, k_base + d] = qv
                        K_hat[bx, hx, t_base + i, k_base + d] = kv
                        S1_sh[i, d] = qv
                        S2_sh[i, d] = kv
                else:
                    for i, d in T.Parallel(64, 64):
                        t = t_base + i
                        is_live = aux_i32_sh[1, i] != 0
                        qv = T.if_then_else(
                            is_live,
                            T.Cast(accum, Q[bx, hx, T.min(t, L - 1), k_base + d]) * aux_f32_sh[1, i] * scale,
                            0.0,
                        )
                        kv = T.if_then_else(
                            is_live,
                            T.Cast(accum, K[bx, hx, T.min(t, L - 1), k_base + d]) * aux_f32_sh[2, i],
                            0.0,
                        )
                        Q_hat[bx, hx, t_base + i, k_base + d] = qv
                        K_hat[bx, hx, t_base + i, k_base + d] = kv
                        S1_sh[i, d] = qv
                        S2_sh[i, d] = kv
                T.sync_threads()

                # GEMM A: Level-1 (rows 0..63, cols 0..31) + Level-2 (rows 64..127, cols 32..63) -> C_tmem
                # Compute each (src_r, ref_r) exp2 ONCE and emit both K*beta and Q rows (2x fewer exp2s!)
                for r, d in T.Parallel(64, 64):
                    src_r = T.if_then_else(r < 32, 32 + (r % 32), 16 + ((r // 16) % 2) * 32 + (r % 16)) % 64
                    ref_r = T.if_then_else(r < 32, 32, 16 + ((r // 16) % 2) * 32) % 64
                    dst_k = T.if_then_else(r < 32, r, 64 + ((r // 16) % 2) * 32 + (r % 16)) % 128
                    dst_q = T.if_then_else(r < 32, 32 + r, 80 + ((r // 16) % 2) * 32 + (r % 16)) % 128
                    af = T.exp2(T.min(S0_sh[src_r, d] - S0_sh[ref_r, d], 0.0) * log2e)
                    val_k = S2_sh[src_r, d] * aux_f32_sh[0, src_r] * af
                    val_q = S1_sh[src_r, d] * af
                    hi_k = T.Cast(bf, val_k)
                    hi_q = T.Cast(bf, val_q)
                    L_hi_sh[dst_k, d] = hi_k
                    L_hi_sh[dst_q, d] = hi_q
                    if high_prec:
                        L_lo_sh[dst_k, d] = T.Cast(bf, val_k - T.Cast(accum, hi_k))
                        L_lo_sh[dst_q, d] = T.Cast(bf, val_q - T.Cast(accum, hi_q))
                for j, d in T.Parallel(64, 64):
                    src_c = T.if_then_else(j < 32, j % 32, ((j // 16) % 2) * 32 + (j % 16)) % 64
                    ref_r = T.if_then_else(j < 32, 32, 16 + ((j // 16) % 2) * 32) % 64
                    bfac = T.exp2(T.min(S0_sh[ref_r, d] - S0_sh[src_c, d], 0.0) * log2e)
                    val = S2_sh[src_c, d] * bfac
                    hi = T.Cast(bf, val)
                    R_hi_sh[j, d] = hi
                    if high_prec:
                        R_lo_sh[j, d] = T.Cast(bf, val - T.Cast(accum, hi))
                T.sync_threads()

                T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=(kb == 0), mbar=mbar_c[0])
                T.mbarrier_wait_parity(mbar_c[0], p_c)
                p_c = p_c ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(L_hi_sh, R_lo_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                    T.mbarrier_wait_parity(mbar_c[0], p_c)
                    p_c = p_c ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(L_lo_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                    T.mbarrier_wait_parity(mbar_c[0], p_c)
                    p_c = p_c ^ 1
                    T.sync_threads()

                # GEMM B: Level-3 4x(8x8) (rows 0..63, cols 0..31) + Level-4 8x(4x4) (rows 64..127, cols 32..63)
                # Compute each (src_r, ref_r) exp2 ONCE and emit both K*beta and Q rows (2x fewer exp2s!)
                for r, d in T.Parallel(64, 64):
                    g3 = (r % 32) // 8
                    g4 = (r % 32) // 4
                    src_r = T.if_then_else(r < 32, g3 * 16 + 8 + (r % 8), g4 * 8 + 4 + (r % 4)) % 64
                    ref_r = T.if_then_else(r < 32, g3 * 16 + 8, g4 * 8 + 4) % 64
                    dst_k = T.if_then_else(r < 32, g3 * 16 + (r % 8), 64 + g4 * 8 + (r % 4)) % 128
                    dst_q = T.if_then_else(r < 32, g3 * 16 + 8 + (r % 8), 64 + g4 * 8 + 4 + (r % 4)) % 128
                    af = T.exp2(T.min(S0_sh[src_r, d] - S0_sh[ref_r, d], 0.0) * log2e)
                    val_k = S2_sh[src_r, d] * aux_f32_sh[0, src_r] * af
                    val_q = S1_sh[src_r, d] * af
                    hi_k = T.Cast(bf, val_k)
                    hi_q = T.Cast(bf, val_q)
                    L_hi_sh[dst_k, d] = hi_k
                    L_hi_sh[dst_q, d] = hi_q
                    if high_prec:
                        L_lo_sh[dst_k, d] = T.Cast(bf, val_k - T.Cast(accum, hi_k))
                        L_lo_sh[dst_q, d] = T.Cast(bf, val_q - T.Cast(accum, hi_q))
                for j, d in T.Parallel(64, 64):
                    g3 = (j % 32) // 8
                    g4 = (j % 32) // 4
                    src_c = T.if_then_else(j < 32, g3 * 16 + (j % 8), g4 * 8 + (j % 4)) % 64
                    ref_r = T.if_then_else(j < 32, g3 * 16 + 8, g4 * 8 + 4) % 64
                    bfac = T.exp2(T.min(S0_sh[ref_r, d] - S0_sh[src_c, d], 0.0) * log2e)
                    val = S2_sh[src_c, d] * bfac
                    hi = T.Cast(bf, val)
                    R_hi_sh[j, d] = hi
                    if high_prec:
                        R_lo_sh[j, d] = T.Cast(bf, val - T.Cast(accum, hi))
                T.sync_threads()

                if high_prec:
                    T.tcgen05_gemm(L_hi_sh, R_hi_sh, C34_tmem, transpose_B=True, clear_accum=(kb == 0), mbar=mbar_c34[0])
                    T.mbarrier_wait_parity(mbar_c34[0], p_c34)
                    p_c34 = p_c34 ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(L_hi_sh, R_lo_sh, C34_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c34[0])
                    T.mbarrier_wait_parity(mbar_c34[0], p_c34)
                    p_c34 = p_c34 ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(L_lo_sh, R_hi_sh, C34_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c34[0])
                else:
                    T.tcgen05_gemm(L_hi_sh, R_hi_sh, C34_tmem, transpose_B=True, clear_accum=(kb == 0), mbar=mbar_c34[0])

                # Exact FP32 packed 4x4 diagonals (overlapped with C34_tmem tcgen05.mma):
                # Warps 0-2 (p=0..95): 96 strict-lower pairs; Warp 3 (p=96..127): 64 zero-exp diag entries.
                # 4-wide aligned column skew c0 = ((m4 + p) % 16) * 4 eliminates all 32-way bank conflicts + LDS.128!
                for m4 in T.serial(16):
                    for p in T.Parallel(128):
                        c0 = ((m4 + p) % 16) * 4
                        if p < 96:
                            g = T.min(p // 6, 15)
                            q = p % 6
                            r = T.if_then_else(q == 0, 1, T.if_then_else(q < 3, 2, 3))
                            c = T.if_then_else(q < 3, T.if_then_else(q == 2, 1, 0), T.max(q - 3, 0))
                            ri = (g * 4 + r) % 64
                            cj = (g * 4 + c) % 64
                            beta_ri = aux_f32_sh[0, ri]
                            e0 = T.exp2(T.min(S0_sh[ri, c0] - S0_sh[cj, c0], 0.0) * log2e)
                            ke0 = S2_sh[cj, c0] * e0
                            e1 = T.exp2(T.min(S0_sh[ri, c0 + 1] - S0_sh[cj, c0 + 1], 0.0) * log2e)
                            ke1 = S2_sh[cj, c0 + 1] * e1
                            e2 = T.exp2(T.min(S0_sh[ri, c0 + 2] - S0_sh[cj, c0 + 2], 0.0) * log2e)
                            ke2 = S2_sh[cj, c0 + 2] * e2
                            e3 = T.exp2(T.min(S0_sh[ri, c0 + 3] - S0_sh[cj, c0 + 3], 0.0) * log2e)
                            ke3 = S2_sh[cj, c0 + 3] * e3
                            diag_pair_f[p] = (
                                diag_pair_f[p]
                                + (
                                    S2_sh[ri, c0] * ke0
                                    + S2_sh[ri, c0 + 1] * ke1
                                    + S2_sh[ri, c0 + 2] * ke2
                                    + S2_sh[ri, c0 + 3] * ke3
                                )
                                * beta_ri
                            )
                            diag_aqk_f[p] = (
                                diag_aqk_f[p]
                                + S1_sh[ri, c0] * ke0
                                + S1_sh[ri, c0 + 1] * ke1
                                + S1_sh[ri, c0 + 2] * ke2
                                + S1_sh[ri, c0 + 3] * ke3
                            )
                        else:
                            d0 = p % 32
                            diag_pair_f[p] = (
                                diag_pair_f[p]
                                + S1_sh[d0, c0] * S2_sh[d0, c0]
                                + S1_sh[d0, c0 + 1] * S2_sh[d0, c0 + 1]
                                + S1_sh[d0, c0 + 2] * S2_sh[d0, c0 + 2]
                                + S1_sh[d0, c0 + 3] * S2_sh[d0, c0 + 3]
                            )
                            diag_aqk_f[p] = (
                                diag_aqk_f[p]
                                + S1_sh[d0 + 32, c0] * S2_sh[d0 + 32, c0]
                                + S1_sh[d0 + 32, c0 + 1] * S2_sh[d0 + 32, c0 + 1]
                                + S1_sh[d0 + 32, c0 + 2] * S2_sh[d0 + 32, c0 + 2]
                                + S1_sh[d0 + 32, c0 + 3] * S2_sh[d0 + 32, c0 + 3]
                            )

                T.mbarrier_wait_parity(mbar_c34[0], p_c34)
                p_c34 = p_c34 ^ 1
                T.sync_threads()

            # 4. Drain C_tmem + C34_tmem + packed 4x4 diag -> assemble S0_sh (A_s), S1_sh (T_s = I), S2_sh (Attn_qk)
            T.copy(C_tmem, C_local)
            for i, j in T.Parallel(64, 64):
                S0_sh[i, j] = 0.0
                S1_sh[i, j] = T.if_then_else(i == j, 1.0, 0.0)
                S2_sh[i, j] = 0.0
            T.sync_threads()

            for i, j in T.Parallel(128, 64):
                if (i < 32) & (j < 32):
                    row = 32 + (i % 32)
                    col = j % 32
                    va = C_local[i, j]
                    if use_seg:
                        va = T.if_then_else(aux_i32_sh[0, row] == aux_i32_sh[0, col], va, 0.0)
                    S0_sh[row, col] = va
                if (i >= 32) & (i < 64) & (j < 32):
                    row = 32 + (i % 32)
                    col = j % 32
                    vq = C_local[i, j]
                    if use_seg:
                        vq = T.if_then_else(aux_i32_sh[0, row] == aux_i32_sh[0, col], vq, 0.0)
                    S2_sh[row, col] = vq
                if (i >= 64) & (i < 80) & (j >= 32) & (j < 48):
                    row = 16 + (i % 16)
                    col = j % 16
                    va = C_local[i, j]
                    if use_seg:
                        va = T.if_then_else(aux_i32_sh[0, row] == aux_i32_sh[0, col], va, 0.0)
                    S0_sh[row, col] = va
                if (i >= 80) & (i < 96) & (j >= 32) & (j < 48):
                    row = 16 + (i % 16)
                    col = j % 16
                    vq = C_local[i, j]
                    if use_seg:
                        vq = T.if_then_else(aux_i32_sh[0, row] == aux_i32_sh[0, col], vq, 0.0)
                    S2_sh[row, col] = vq
                if (i >= 96) & (i < 112) & (j >= 48):
                    row = 48 + (i % 16)
                    col = 32 + (j % 16)
                    va = C_local[i, j]
                    if use_seg:
                        va = T.if_then_else(aux_i32_sh[0, row] == aux_i32_sh[0, col], va, 0.0)
                    S0_sh[row, col] = va
                if (i >= 112) & (j >= 48):
                    row = 48 + (i % 16)
                    col = 32 + (j % 16)
                    vq = C_local[i, j]
                    if use_seg:
                        vq = T.if_then_else(aux_i32_sh[0, row] == aux_i32_sh[0, col], vq, 0.0)
                    S2_sh[row, col] = vq
            T.sync_threads()

            T.copy(C34_tmem, C_local)
            for i, j in T.Parallel(128, 64):
                if (i < 64) & (j < 32):
                    g3_r = (i % 64) // 16
                    g3_c = (j % 32) // 8
                    if g3_r == g3_c:
                        row = g3_r * 16 + 8 + (i % 8)
                        col = g3_c * 16 + (j % 8)
                        val = C_local[i, j]
                        if use_seg:
                            val = T.if_then_else(aux_i32_sh[0, row] == aux_i32_sh[0, col], val, 0.0)
                        if (i % 16) < 8:
                            S0_sh[row, col] = val
                        else:
                            S2_sh[row, col] = val
                if (i >= 64) & (j >= 32):
                    g4_r = (i % 64) // 8
                    g4_c = (j % 32) // 4
                    if g4_r == g4_c:
                        row = g4_r * 8 + 4 + (i % 4)
                        col = g4_c * 8 + (j % 4)
                        val = C_local[i, j]
                        if use_seg:
                            val = T.if_then_else(aux_i32_sh[0, row] == aux_i32_sh[0, col], val, 0.0)
                        if (i % 8) < 4:
                            S0_sh[row, col] = val
                        else:
                            S2_sh[row, col] = val

            for p in T.Parallel(128):
                if p < 96:
                    g = T.min(p // 6, 15)
                    q = p % 6
                    r = T.if_then_else(q == 0, 1, T.if_then_else(q < 3, 2, 3))
                    c = T.if_then_else(q < 3, T.if_then_else(q == 2, 1, 0), T.max(q - 3, 0))
                    ri = (g * 4 + r) % 64
                    cj = (g * 4 + c) % 64
                    va = diag_pair_f[p]
                    vq = diag_aqk_f[p]
                    if use_seg:
                        same = aux_i32_sh[0, ri] == aux_i32_sh[0, cj]
                        va = T.if_then_else(same, va, 0.0)
                        vq = T.if_then_else(same, vq, 0.0)
                    S0_sh[ri, cj] = va
                    S2_sh[ri, cj] = vq
                else:
                    d0 = p % 32
                    S2_sh[d0, d0] = diag_pair_f[p]
                    S2_sh[d0 + 32, d0 + 32] = diag_aqk_f[p]
            T.sync_threads()

            # Coalesced 128B global store of Attn_qk
            for i, j in T.Parallel(64, 64):
                Attn_qk[bx, hx, t_base + i, j] = S2_sh[i, j]
            T.sync_threads()

            # 5a. Exact IEEE FP32 16x16 unit lower-triangular inverse (column-independent: zero inter-row syncs!)
            if tid < 64:
                b_inv = tid // 16
                c_inv = tid % 16
                for r0 in T.serial(15):
                    r_inv = r0 + 1
                    if c_inv < r_inv:
                        inv_acc = -S0_sh[b_inv * 16 + r_inv, b_inv * 16 + c_inv]
                        for m0 in T.serial(r_inv - c_inv - 1):
                            m = c_inv + 1 + m0
                            a_im = S0_sh[b_inv * 16 + r_inv, b_inv * 16 + m]
                            t_mc = S1_sh[b_inv * 16 + m, b_inv * 16 + c_inv]
                            inv_acc = inv_acc - a_im * t_mc
                        S1_sh[b_inv * 16 + r_inv, b_inv * 16 + c_inv] = inv_acc
            T.sync_threads()

            # 5b. 16->32 block merge using S2_sh as M_s scratch
            T.clear(M1_f)
            for m in T.serial(16):
                for rc, c in T.Parallel(32, 16):
                    b = rc // 16
                    r = rc % 16
                    M1_f[rc, c] = M1_f[rc, c] + S0_sh[b * 32 + 16 + r, b * 32 + m] * S1_sh[b * 32 + m, b * 32 + c]
            for rc, c in T.Parallel(32, 16):
                S2_sh[rc, c] = M1_f[rc, c]
            T.sync_threads()
            T.clear(M1_f)
            for m in T.serial(16):
                for rc, c in T.Parallel(32, 16):
                    b = rc // 16
                    r = rc % 16
                    M1_f[rc, c] = M1_f[rc, c] - S1_sh[b * 32 + 16 + r, b * 32 + 16 + m] * S2_sh[b * 16 + m, c]
            for rc, c in T.Parallel(32, 16):
                b = rc // 16
                r = rc % 16
                S1_sh[b * 32 + 16 + r, b * 32 + c] = M1_f[rc, c]
            T.sync_threads()

            # 5c. 32->64 block merge using S2_sh as M_s scratch
            T.clear(M2_f)
            for m in T.serial(32):
                for r, c in T.Parallel(32, 32):
                    M2_f[r, c] = M2_f[r, c] + S0_sh[32 + r, m] * S1_sh[m, c]
            for r, c in T.Parallel(32, 32):
                S2_sh[r, c] = M2_f[r, c]
            T.sync_threads()
            T.clear(M2_f)
            for m in T.serial(32):
                for r, c in T.Parallel(32, 32):
                    M2_f[r, c] = M2_f[r, c] - S1_sh[32 + r, 32 + m] * S2_sh[m, c]
            for r, c in T.Parallel(32, 32):
                S1_sh[32 + r, c] = M2_f[r, c]
            T.sync_threads()

            # Coalesced store T_mat and pack T into R_hi_sh / R_lo_sh for (X^T @ T^T)^T = T @ X
            for i, j in T.Parallel(64, 64):
                tv = S1_sh[i, j]
                T_mat[bx, hx, t_base + i, j] = tv
                thi = T.Cast(bf, tv)
                R_hi_sh[i, j] = thi
                if high_prec:
                    R_lo_sh[i, j] = T.Cast(bf, tv - T.Cast(accum, thi))
            T.sync_threads()

            # 6 & 7. Compute W = T @ (beta * exp(gc) * K_hat) and U = T @ (beta * V) via 128x64x64 tcgen05
            # Skewed column index (d + j) % 64 eliminates all 32-way SMEM bank conflicts on all transposes!
            if Kd == 128:
                # Stage W input into bank-conflict-free skewed S0_sh / S2_sh -> transpose into L_hi_sh
                for j, d in T.Parallel(64, 64):
                    sw = (d + j) % 64
                    S0_sh[j, sw] = (
                        K_hat[bx, hx, t_base + j, d]
                        * aux_f32_sh[0, j]
                        * T.exp2(T.min(G_cs[bx, hx, t_base + j, d], 0.0) * log2e)
                    )
                    S2_sh[j, sw] = (
                        K_hat[bx, hx, t_base + j, 64 + d]
                        * aux_f32_sh[0, j]
                        * T.exp2(T.min(G_cs[bx, hx, t_base + j, 64 + d], 0.0) * log2e)
                    )
                T.sync_threads()
                for d, j in T.Parallel(128, 64):
                    sw = ((d % 64) + j) % 64
                    val = T.if_then_else(d < 64, S0_sh[j, sw], S2_sh[j, sw])
                    hi = T.Cast(bf, val)
                    L_hi_sh[d, j] = hi
                    if high_prec:
                        L_lo_sh[d, j] = T.Cast(bf, val - T.Cast(accum, hi))
                T.sync_threads()

                if num_v128 >= 1:
                    # Fire W -> C_tmem and overlap V[:, 0:128] load into skewed S0_sh / S2_sh!
                    if high_prec:
                        T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(L_hi_sh, R_lo_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(L_lo_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                    else:
                        T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c[0])

                    if l_aligned:
                        for j, d in T.Parallel(64, 64):
                            sw = (d + j) % 64
                            S0_sh[j, sw] = T.Cast(accum, V[bx, hx, t_base + j, d]) * aux_f32_sh[0, j]
                            S2_sh[j, sw] = T.Cast(accum, V[bx, hx, t_base + j, 64 + d]) * aux_f32_sh[0, j]
                    else:
                        for j, d in T.Parallel(64, 64):
                            sw = (d + j) % 64
                            t = t_base + j
                            is_live = aux_i32_sh[1, j] != 0
                            v0 = T.if_then_else(is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), d]), 0.0)
                            v1 = T.if_then_else(is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), 64 + d]), 0.0)
                            S0_sh[j, sw] = v0 * aux_f32_sh[0, j]
                            S2_sh[j, sw] = v1 * aux_f32_sh[0, j]

                    T.mbarrier_wait_parity(mbar_c[0], p_c)
                    p_c = p_c ^ 1
                    T.sync_threads()

                    # Pack U[:, 0:128] -> L_hi_sh, fire U -> C34_tmem, overlap W drain+store!
                    for d, j in T.Parallel(128, 64):
                        sw = ((d % 64) + j) % 64
                        val = T.if_then_else(d < 64, S0_sh[j, sw], S2_sh[j, sw])
                        hi = T.Cast(bf, val)
                        L_hi_sh[d, j] = hi
                        if high_prec:
                            L_lo_sh[d, j] = T.Cast(bf, val - T.Cast(accum, hi))
                    T.sync_threads()

                    if high_prec:
                        T.tcgen05_gemm(L_hi_sh, R_hi_sh, C34_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c34[0])
                        T.mbarrier_wait_parity(mbar_c34[0], p_c34)
                        p_c34 = p_c34 ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(L_hi_sh, R_lo_sh, C34_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c34[0])
                        T.mbarrier_wait_parity(mbar_c34[0], p_c34)
                        p_c34 = p_c34 ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(L_lo_sh, R_hi_sh, C34_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c34[0])
                    else:
                        T.tcgen05_gemm(L_hi_sh, R_hi_sh, C34_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c34[0])

                    # Overlapped with U[0:128]: drain W from C_tmem -> skewed S0_sh/S2_sh -> coalesced W store!
                    T.copy(C_tmem, C_local)
                    for d, i in T.Parallel(128, 64):
                        sw = ((d % 64) + i) % 64
                        if d < 64:
                            S0_sh[i, sw] = C_local[d, i]
                        else:
                            S2_sh[i, sw] = C_local[d, i]
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        sw = (d + i) % 64
                        W[bx, hx, t_base + i, d] = S0_sh[i, sw]
                        W[bx, hx, t_base + i, 64 + d] = S2_sh[i, sw]

                    T.mbarrier_wait_parity(mbar_c34[0], p_c34)
                    p_c34 = p_c34 ^ 1
                    T.sync_threads()

                    # Drain U[:, 0:128] from C34_tmem -> skewed S0_sh/S2_sh -> coalesced U store
                    T.copy(C34_tmem, C_local)
                    for d, i in T.Parallel(128, 64):
                        sw = ((d % 64) + i) % 64
                        if d < 64:
                            S0_sh[i, sw] = C_local[d, i]
                        else:
                            S2_sh[i, sw] = C_local[d, i]
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        sw = (d + i) % 64
                        U[bx, hx, t_base + i, d] = S0_sh[i, sw]
                        U[bx, hx, t_base + i, 64 + d] = S2_sh[i, sw]
                    T.sync_threads()

                    if num_v128 > 1:
                        for vp_rem in T.serial(num_v128 - 1):
                            v_base = (vp_rem + 1) * 128
                            if l_aligned:
                                for j, d in T.Parallel(64, 64):
                                    sw = (d + j) % 64
                                    S0_sh[j, sw] = T.Cast(accum, V[bx, hx, t_base + j, v_base + d]) * aux_f32_sh[0, j]
                                    S2_sh[j, sw] = (
                                        T.Cast(accum, V[bx, hx, t_base + j, v_base + 64 + d]) * aux_f32_sh[0, j]
                                    )
                            else:
                                for j, d in T.Parallel(64, 64):
                                    sw = (d + j) % 64
                                    t = t_base + j
                                    is_live = aux_i32_sh[1, j] != 0
                                    v0 = T.if_then_else(
                                        is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), v_base + d]), 0.0
                                    )
                                    v1 = T.if_then_else(
                                        is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), v_base + 64 + d]), 0.0
                                    )
                                    S0_sh[j, sw] = v0 * aux_f32_sh[0, j]
                                    S2_sh[j, sw] = v1 * aux_f32_sh[0, j]
                            T.sync_threads()
                            for d, j in T.Parallel(128, 64):
                                sw = ((d % 64) + j) % 64
                                val = T.if_then_else(d < 64, S0_sh[j, sw], S2_sh[j, sw])
                                hi = T.Cast(bf, val)
                                L_hi_sh[d, j] = hi
                                if high_prec:
                                    L_lo_sh[d, j] = T.Cast(bf, val - T.Cast(accum, hi))
                            T.sync_threads()
                            T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c[0])
                            T.mbarrier_wait_parity(mbar_c[0], p_c)
                            p_c = p_c ^ 1
                            T.sync_threads()
                            if high_prec:
                                T.tcgen05_gemm(
                                    L_hi_sh, R_lo_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0]
                                )
                                T.mbarrier_wait_parity(mbar_c[0], p_c)
                                p_c = p_c ^ 1
                                T.sync_threads()
                                T.tcgen05_gemm(
                                    L_lo_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0]
                                )
                                T.mbarrier_wait_parity(mbar_c[0], p_c)
                                p_c = p_c ^ 1
                                T.sync_threads()
                            T.copy(C_tmem, C_local)
                            for d, i in T.Parallel(128, 64):
                                sw = ((d % 64) + i) % 64
                                if d < 64:
                                    S0_sh[i, sw] = C_local[d, i]
                                else:
                                    S2_sh[i, sw] = C_local[d, i]
                            T.sync_threads()
                            for i, d in T.Parallel(64, 64):
                                sw = (d + i) % 64
                                U[bx, hx, t_base + i, v_base + d] = S0_sh[i, sw]
                                U[bx, hx, t_base + i, v_base + 64 + d] = S2_sh[i, sw]
                            T.sync_threads()
                else:
                    T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c[0])
                    T.mbarrier_wait_parity(mbar_c[0], p_c)
                    p_c = p_c ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(L_hi_sh, R_lo_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(L_lo_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                    T.copy(C_tmem, C_local)
                    for d, i in T.Parallel(128, 64):
                        sw = ((d % 64) + i) % 64
                        if d < 64:
                            S0_sh[i, sw] = C_local[d, i]
                        else:
                            S2_sh[i, sw] = C_local[d, i]
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        sw = (d + i) % 64
                        W[bx, hx, t_base + i, d] = S0_sh[i, sw]
                        W[bx, hx, t_base + i, 64 + d] = S2_sh[i, sw]
                    T.sync_threads()

                if has_v64_tail:
                    v_tail = num_v128 * 128
                    if l_aligned:
                        for j, d in T.Parallel(64, 64):
                            sw = (d + j) % 64
                            S0_sh[j, sw] = T.Cast(accum, V[bx, hx, t_base + j, v_tail + d]) * aux_f32_sh[0, j]
                    else:
                        for j, d in T.Parallel(64, 64):
                            sw = (d + j) % 64
                            t = t_base + j
                            is_live = aux_i32_sh[1, j] != 0
                            v0 = T.if_then_else(is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), v_tail + d]), 0.0)
                            S0_sh[j, sw] = v0 * aux_f32_sh[0, j]
                    T.sync_threads()
                    for d, j in T.Parallel(128, 64):
                        sw = ((d % 64) + j) % 64
                        val = T.if_then_else(d < 64, S0_sh[j, sw], 0.0)
                        hi = T.Cast(bf, val)
                        L_hi_sh[d, j] = hi
                        if high_prec:
                            L_lo_sh[d, j] = T.Cast(bf, val - T.Cast(accum, hi))
                    T.sync_threads()
                    T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c[0])
                    T.mbarrier_wait_parity(mbar_c[0], p_c)
                    p_c = p_c ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(L_hi_sh, R_lo_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(L_lo_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                    T.copy(C_tmem, C_local)
                    for d, i in T.Parallel(128, 64):
                        if d < 64:
                            S0_sh[i, ((d % 64) + i) % 64] = C_local[d, i]
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        U[bx, hx, t_base + i, v_tail + d] = S0_sh[i, (d + i) % 64]
                    T.sync_threads()
            else:
                # Kd == 64: if Vd % 128 == 64, fuse W (64) + tail U (64) into ONE 128x64x64 tcgen05_gemm!
                for vp in T.serial(num_v128):
                    v_base = vp * 128
                    if l_aligned:
                        for j, d in T.Parallel(64, 64):
                            sw = (d + j) % 64
                            S0_sh[j, sw] = T.Cast(accum, V[bx, hx, t_base + j, v_base + d]) * aux_f32_sh[0, j]
                            S2_sh[j, sw] = T.Cast(accum, V[bx, hx, t_base + j, v_base + 64 + d]) * aux_f32_sh[0, j]
                    else:
                        for j, d in T.Parallel(64, 64):
                            sw = (d + j) % 64
                            t = t_base + j
                            is_live = aux_i32_sh[1, j] != 0
                            v0 = T.if_then_else(is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), v_base + d]), 0.0)
                            v1 = T.if_then_else(is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), v_base + 64 + d]), 0.0)
                            S0_sh[j, sw] = v0 * aux_f32_sh[0, j]
                            S2_sh[j, sw] = v1 * aux_f32_sh[0, j]
                    T.sync_threads()
                    for d, j in T.Parallel(128, 64):
                        sw = ((d % 64) + j) % 64
                        val = T.if_then_else(d < 64, S0_sh[j, sw], S2_sh[j, sw])
                        hi = T.Cast(bf, val)
                        L_hi_sh[d, j] = hi
                        if high_prec:
                            L_lo_sh[d, j] = T.Cast(bf, val - T.Cast(accum, hi))
                    T.sync_threads()
                    T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c[0])
                    T.mbarrier_wait_parity(mbar_c[0], p_c)
                    p_c = p_c ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(L_hi_sh, R_lo_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(L_lo_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                    T.copy(C_tmem, C_local)
                    for d, i in T.Parallel(128, 64):
                        sw = ((d % 64) + i) % 64
                        if d < 64:
                            S0_sh[i, sw] = C_local[d, i]
                        else:
                            S2_sh[i, sw] = C_local[d, i]
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        sw = (d + i) % 64
                        U[bx, hx, t_base + i, v_base + d] = S0_sh[i, sw]
                        U[bx, hx, t_base + i, v_base + 64 + d] = S2_sh[i, sw]
                    T.sync_threads()

                if fuse_k64_v64:
                    v_tail = num_v128 * 128
                    if l_aligned:
                        for j, d in T.Parallel(64, 64):
                            sw = (d + j) % 64
                            S0_sh[j, sw] = (
                                K_hat[bx, hx, t_base + j, d]
                                * aux_f32_sh[0, j]
                                * T.exp2(T.min(G_cs[bx, hx, t_base + j, d], 0.0) * log2e)
                            )
                            S2_sh[j, sw] = T.Cast(accum, V[bx, hx, t_base + j, v_tail + d]) * aux_f32_sh[0, j]
                    else:
                        for j, d in T.Parallel(64, 64):
                            sw = (d + j) % 64
                            t = t_base + j
                            is_live = aux_i32_sh[1, j] != 0
                            S0_sh[j, sw] = (
                                K_hat[bx, hx, t_base + j, d]
                                * aux_f32_sh[0, j]
                                * T.exp2(T.min(G_cs[bx, hx, t_base + j, d], 0.0) * log2e)
                            )
                            vv = T.if_then_else(is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), v_tail + d]), 0.0)
                            S2_sh[j, sw] = vv * aux_f32_sh[0, j]
                    T.sync_threads()
                    for d, j in T.Parallel(128, 64):
                        sw = ((d % 64) + j) % 64
                        val = T.if_then_else(d < 64, S0_sh[j, sw], S2_sh[j, sw])
                        hi = T.Cast(bf, val)
                        L_hi_sh[d, j] = hi
                        if high_prec:
                            L_lo_sh[d, j] = T.Cast(bf, val - T.Cast(accum, hi))
                    T.sync_threads()
                    T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c[0])
                    T.mbarrier_wait_parity(mbar_c[0], p_c)
                    p_c = p_c ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(L_hi_sh, R_lo_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(L_lo_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                    T.copy(C_tmem, C_local)
                    for d, i in T.Parallel(128, 64):
                        sw = ((d % 64) + i) % 64
                        if d < 64:
                            S0_sh[i, sw] = C_local[d, i]
                        else:
                            S2_sh[i, sw] = C_local[d, i]
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        sw = (d + i) % 64
                        W[bx, hx, t_base + i, d] = S0_sh[i, sw]
                        U[bx, hx, t_base + i, v_tail + d] = S2_sh[i, sw]
                    T.sync_threads()
                else:
                    for j, d in T.Parallel(64, 64):
                        S0_sh[j, (d + j) % 64] = (
                            K_hat[bx, hx, t_base + j, d]
                            * aux_f32_sh[0, j]
                            * T.exp2(T.min(G_cs[bx, hx, t_base + j, d], 0.0) * log2e)
                        )
                    T.sync_threads()
                    for d, j in T.Parallel(128, 64):
                        sw = ((d % 64) + j) % 64
                        val = T.if_then_else(d < 64, S0_sh[j, sw], 0.0)
                        hi = T.Cast(bf, val)
                        L_hi_sh[d, j] = hi
                        if high_prec:
                            L_lo_sh[d, j] = T.Cast(bf, val - T.Cast(accum, hi))
                    T.sync_threads()
                    T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c[0])
                    T.mbarrier_wait_parity(mbar_c[0], p_c)
                    p_c = p_c ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(L_hi_sh, R_lo_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(L_lo_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                    T.copy(C_tmem, C_local)
                    for d, i in T.Parallel(128, 64):
                        if d < 64:
                            S0_sh[i, ((d % 64) + i) % 64] = C_local[d, i]
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        W[bx, hx, t_base + i, d] = S0_sh[i, (d + i) % 64]
                    T.sync_threads()

    return kda_chunk_wy_prep_sm100_tmem


def make_kda_chunk_state_recurrence_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    chunks_per_out: int,
    emit_post_h: bool,
    use_seg: bool,
    high_prec: bool,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Stage 2 (per-channel inter-chunk state recurrence).

    Tiles ``V`` by ``BV = 64`` (2x fewer global ``W``/``K_hat``/``G_cs`` reads vs
    ``BV = 32``), uses a uniform ``64x64`` TMEM accumulator (64 cols) with
    phase-tracked ``mbar_acc``, ``T.use_swizzle(panel_size=16)``, 1:1 layout-matched
    ``(64, 64)`` state register fragments ``H_f0`` (and ``H_f1`` for ``K = 128``),
    and stages every global store through FP32 ``Out_sh (64, 64)`` (42 KiB SMEM
    ``default`` / 66 KiB ``highest`` -> 3 CTAs/SM on B300).
    """
    bf = "bfloat16"
    accum = "float32"
    log2e = _LOG2E
    B, H, L, Kd, Vd = int(batch), int(num_heads), int(seq_len), int(k_dim), int(v_dim)
    BT = int(block_t)
    eff_threads = int(threads)
    _validate_sm100_tmem_kda_args(
        block_t=BT,
        k_dim=Kd,
        v_dim=Vd,
        threads=eff_threads,
        kernel_name="kda_chunk_state_recurrence_sm100_tmem",
    )

    NC = (L + BT - 1) // BT
    CPO = int(chunks_per_out)
    NC_out = (NC + CPO - 1) // CPO
    S_pad = NC * BT
    H_pad = NC * Kd
    BV = 64
    has_k1 = Kd == 128
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else accum
    post_shape = (B * NC_out, H, Kd, Vd) if emit_post_h else (1, 1, 1, 1)

    @T.prim_func
    def kda_chunk_state_recurrence_sm100_tmem(
        W: T.Tensor((B, H, S_pad, Kd), accum),
        U: T.Tensor((B, H, S_pad, Vd), accum),
        K_hat: T.Tensor((B, H, S_pad, Kd), accum),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        H0: T.Tensor((B, H, Kd, Vd), accum),
        Hf: T.Tensor((B, H, Kd, Vd), accum),
        PrevH: T.Tensor((B, H, H_pad, Vd), accum),
        V_new_all: T.Tensor((B, H, S_pad, Vd), accum),
        PostH: T.Tensor(post_shape, accum),
    ):
        with T.Kernel(Vd // BV, H, B, threads=eff_threads) as (vbx, hx, bx):
            T.use_swizzle(panel_size=16)
            v_base = vbx * BV

            # 2D SMEM tiles FIRST (all exact 1024B multiples)
            H_hi_sh = T.alloc_shared((64, 64), bf)
            W_hi_sh = T.alloc_shared((64, 64), bf)
            V_hi_sh = T.alloc_shared((64, 64), bf)
            Out_sh = T.alloc_shared((64, 64), accum)
            if high_prec:
                H_lo_sh = T.alloc_shared((64, 64), bf)
                W_lo_sh = T.alloc_shared((64, 64), bf)
                V_lo_sh = T.alloc_shared((64, 64), bf)

            # Aux 1D SMEM packed into 1024B buffers LAST
            # aux_f32_sh: [0]=g_last_0, [1]=g_last_1
            # aux_i32_sh: [0]=lr_s
            aux_f32_sh = T.alloc_shared((4, 64), accum)
            aux_i32_sh = T.alloc_shared((4, 64), "int32")

            # Uniform 64-row Blackwell TMEM accumulator (64 cols) + phase-tracked mbarrier
            acc_tmem = T.alloc_tmem((64, 64), accum)
            mbar_acc = T.alloc_barrier(1)
            p_acc = T.alloc_var("int32")
            p_acc = 0

            H_f0 = T.alloc_fragment((64, 64), accum)
            if has_k1:
                H_f1 = T.alloc_fragment((64, 64), accum)
            tmp_f = T.alloc_fragment((64, 64), accum)

            # Coalesced initial state load
            for i, j in T.Parallel(64, 64):
                Out_sh[i, j] = H0[bx, hx, i, v_base + j]
            T.sync_threads()
            for i, j in T.Parallel(64, 64):
                H_f0[i, j] = Out_sh[i, j]
            if has_k1:
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    Out_sh[i, j] = H0[bx, hx, 64 + i, v_base + j]
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    H_f1[i, j] = Out_sh[i, j]
            T.sync_threads()

            for cx in T.serial(NC):
                t_base = cx * BT
                h_base = cx * Kd

                for d in T.Parallel(64):
                    g0 = G_cs[bx, hx, t_base + 63, d]
                    aux_f32_sh[0, d] = g0
                    aux_f32_sh[2, d] = T.exp2(T.min(g0, 0.0) * log2e)
                    if has_k1:
                        g1 = G_cs[bx, hx, t_base + 63, 64 + d]
                        aux_f32_sh[1, d] = g1
                        aux_f32_sh[3, d] = T.exp2(T.min(g1, 0.0) * log2e)
                if use_seg:
                    for i in T.Parallel(64):
                        aux_i32_sh[0, i] = LocalRun[bx, t_base + i]

                # Block k0: stage PrevH[0:64] coalesced + pack H_f0 & W[:, 0:64]
                for i, j in T.Parallel(64, 64):
                    hv = H_f0[i, j]
                    Out_sh[i, j] = hv
                    hhi = T.Cast(bf, hv)
                    H_hi_sh[i, j] = hhi
                    if high_prec:
                        H_lo_sh[i, j] = T.Cast(bf, hv - T.Cast(accum, hhi))
                for i, d in T.Parallel(64, 64):
                    wv = W[bx, hx, t_base + i, d]
                    whi = T.Cast(bf, wv)
                    W_hi_sh[i, d] = whi
                    if high_prec:
                        W_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    PrevH[bx, hx, h_base + i, v_base + j] = Out_sh[i, j]
                T.tcgen05_gemm(W_hi_sh, H_hi_sh, acc_tmem, clear_accum=True, mbar=mbar_acc[0])
                T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                p_acc = p_acc ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(W_hi_sh, H_lo_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(W_lo_sh, H_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                T.sync_threads()

                if has_k1:
                    for i, j in T.Parallel(64, 64):
                        hv = H_f1[i, j]
                        Out_sh[i, j] = hv
                        hhi = T.Cast(bf, hv)
                        H_hi_sh[i, j] = hhi
                        if high_prec:
                            H_lo_sh[i, j] = T.Cast(bf, hv - T.Cast(accum, hhi))
                    for i, d in T.Parallel(64, 64):
                        wv = W[bx, hx, t_base + i, 64 + d]
                        whi = T.Cast(bf, wv)
                        W_hi_sh[i, d] = whi
                        if high_prec:
                            W_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        PrevH[bx, hx, h_base + 64 + i, v_base + j] = Out_sh[i, j]
                    T.tcgen05_gemm(W_hi_sh, H_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(W_hi_sh, H_lo_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(W_lo_sh, H_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                    T.sync_threads()

                # V_new = U - (W @ H) * uses_state -> coalesced Out_sh store + V_hi/lo_sh
                T.copy(acc_tmem, tmp_f)
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    vp = tmp_f[i, j]
                    if use_seg:
                        vp = T.if_then_else(aux_i32_sh[0, i] == 0, vp, 0.0)
                    vn = U[bx, hx, t_base + i, v_base + j] - vp
                    Out_sh[i, j] = vn
                    vhi = T.Cast(bf, vn)
                    V_hi_sh[i, j] = vhi
                    if high_prec:
                        V_lo_sh[i, j] = T.Cast(bf, vn - T.Cast(accum, vhi))
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    V_new_all[bx, hx, t_base + i, v_base + j] = Out_sh[i, j]

                # Update H_f0 = H_f0 * exp(g_last_0) * keep_state + K_dec[:, 0:64]^T @ V_new
                for i, d in T.Parallel(64, 64):
                    val = K_hat[bx, hx, t_base + i, d] * T.exp2(
                        T.min(aux_f32_sh[0, d] - G_cs[bx, hx, t_base + i, d], 0.0) * log2e
                    )
                    if use_seg:
                        val = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], val, 0.0)
                    khi = T.Cast(bf, val)
                    W_hi_sh[i, d] = khi
                    if high_prec:
                        W_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, khi))
                T.sync_threads()
                T.tcgen05_gemm(W_hi_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=True, mbar=mbar_acc[0])
                T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                p_acc = p_acc ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(W_hi_sh, V_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(W_lo_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                T.copy(acc_tmem, tmp_f)
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    dec = aux_f32_sh[2, i]
                    if use_seg:
                        dec = T.if_then_else(aux_i32_sh[0, 63] == 0, dec, 0.0)
                    H_f0[i, j] = H_f0[i, j] * dec + tmp_f[i, j]

                if has_k1:
                    for i, d in T.Parallel(64, 64):
                        val = K_hat[bx, hx, t_base + i, 64 + d] * T.exp2(
                            T.min(aux_f32_sh[1, d] - G_cs[bx, hx, t_base + i, 64 + d], 0.0) * log2e
                        )
                        if use_seg:
                            val = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], val, 0.0)
                        khi = T.Cast(bf, val)
                        W_hi_sh[i, d] = khi
                        if high_prec:
                            W_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, khi))
                    T.sync_threads()
                    T.tcgen05_gemm(W_hi_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=True, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(W_hi_sh, V_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(W_lo_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                    T.copy(acc_tmem, tmp_f)
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        dec = aux_f32_sh[3, i]
                        if use_seg:
                            dec = T.if_then_else(aux_i32_sh[0, 63] == 0, dec, 0.0)
                        H_f1[i, j] = H_f1[i, j] * dec + tmp_f[i, j]

                if emit_post_h:
                    c_out = cx // CPO
                    is_out_chunk = T.if_then_else(((cx + 1) % CPO == 0) | (cx == NC - 1), 1, 0)
                    for _emit in T.serial(is_out_chunk):
                        for i, j in T.Parallel(64, 64):
                            Out_sh[i, j] = H_f0[i, j]
                        T.sync_threads()
                        for i, j in T.Parallel(64, 64):
                            PostH[bx * NC_out + c_out, hx, i, v_base + j] = Out_sh[i, j]
                        if has_k1:
                            T.sync_threads()
                            for i, j in T.Parallel(64, 64):
                                Out_sh[i, j] = H_f1[i, j]
                            T.sync_threads()
                            for i, j in T.Parallel(64, 64):
                                PostH[bx * NC_out + c_out, hx, 64 + i, v_base + j] = Out_sh[i, j]
                        T.sync_threads()
                T.sync_threads()

            # Coalesced final state store
            for i, j in T.Parallel(64, 64):
                Out_sh[i, j] = H_f0[i, j]
            T.sync_threads()
            for i, j in T.Parallel(64, 64):
                Hf[bx, hx, i, v_base + j] = Out_sh[i, j]
            if has_k1:
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    Out_sh[i, j] = H_f1[i, j]
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    Hf[bx, hx, 64 + i, v_base + j] = Out_sh[i, j]

    return kda_chunk_state_recurrence_sm100_tmem


def make_kda_chunk_output_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    use_seg: bool,
    high_prec: bool,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Stage 3 (parallel chunk output projection).

    Uses ``BK = 64, BV = 64`` (4x fewer tiles vs ``32x32``), dual uniform ``64x64``
    TMEM accumulators (128 cols), ``T.use_swizzle(panel_size=16)``, and FP32
    ``O_out_sh (64, 64)`` coalesced stores (49 KiB SMEM ``default`` / 81 KiB
    ``highest`` -> 2-3 CTAs/SM on B300).
    """
    bf = "bfloat16"
    accum = "float32"
    log2e = _LOG2E
    B, H, L, Kd, Vd = int(batch), int(num_heads), int(seq_len), int(k_dim), int(v_dim)
    BT = int(block_t)
    eff_threads = int(threads)
    _validate_sm100_tmem_kda_args(
        block_t=BT,
        k_dim=Kd,
        v_dim=Vd,
        threads=eff_threads,
        kernel_name="kda_chunk_output_sm100_tmem",
    )

    NC = (L + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Kd
    num_kb = Kd // 64
    num_vb = Vd // 64
    l_aligned = (L % BT) == 0
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else accum

    @T.prim_func
    def kda_chunk_output_sm100_tmem(
        Q_hat: T.Tensor((B, H, S_pad, Kd), accum),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        Attn_qk: T.Tensor((B, H, S_pad, BT), accum),
        PrevH: T.Tensor((B, H, H_pad, Vd), accum),
        V_new_all: T.Tensor((B, H, S_pad, Vd), accum),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        O: T.Tensor((B, H, L, Vd), accum),
    ):
        with T.Kernel(NC, H, B, threads=eff_threads) as (cx, hx, bx):
            T.use_swizzle(panel_size=16)
            t_base = cx * BT
            h_base = cx * Kd

            # 2D SMEM tiles FIRST (all exact 1024B multiples)
            AQK_hi_sh = T.alloc_shared((64, 64), bf)
            Q_hi_sh = T.alloc_shared((64, 64), bf)
            H_hi_sh = T.alloc_shared((64, 64), bf)
            V_hi_sh = T.alloc_shared((64, 64), bf)
            O_out_sh = T.alloc_shared((64, 64), accum)
            if high_prec:
                AQK_lo_sh = T.alloc_shared((64, 64), bf)
                Q_lo_sh = T.alloc_shared((64, 64), bf)
                H_lo_sh = T.alloc_shared((64, 64), bf)
                V_lo_sh = T.alloc_shared((64, 64), bf)

            if use_seg:
                aux_i32_sh = T.alloc_shared((4, 64), "int32")

            # Dual uniform 64-row Blackwell TMEM accumulators (128 cols <= 512)
            o_inter_tmem = T.alloc_tmem((64, 64), accum)
            o_intra_tmem = T.alloc_tmem((64, 64), accum)
            mbar_inter = T.alloc_barrier(1)
            mbar_intra = T.alloc_barrier(1)
            p_inter = T.alloc_var("int32")
            p_inter = 0
            p_intra = T.alloc_var("int32")
            p_intra = 0

            O_inter_f = T.alloc_fragment((64, 64), accum)
            O_intra_f = T.alloc_fragment((64, 64), accum)

            if use_seg:
                for i in T.Parallel(64):
                    aux_i32_sh[0, i] = LocalRun[bx, t_base + i]
            for i, j in T.Parallel(64, 64):
                av = Attn_qk[bx, hx, t_base + i, j]
                ahi = T.Cast(bf, av)
                AQK_hi_sh[i, j] = ahi
                if high_prec:
                    AQK_lo_sh[i, j] = T.Cast(bf, av - T.Cast(accum, ahi))
            T.sync_threads()

            for vb in T.serial(num_vb):
                v_base = vb * 64
                for kb in T.serial(num_kb):
                    k_base = kb * 64
                    for i, d in T.Parallel(64, 64):
                        qv = Q_hat[bx, hx, t_base + i, k_base + d] * T.exp2(
                            T.min(G_cs[bx, hx, t_base + i, k_base + d], 0.0) * log2e
                        )
                        qhi = T.Cast(bf, qv)
                        Q_hi_sh[i, d] = qhi
                        if high_prec:
                            Q_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                    for d, j in T.Parallel(64, 64):
                        hv = PrevH[bx, hx, h_base + k_base + d, v_base + j]
                        hhi = T.Cast(bf, hv)
                        H_hi_sh[d, j] = hhi
                        if high_prec:
                            H_lo_sh[d, j] = T.Cast(bf, hv - T.Cast(accum, hhi))
                    T.sync_threads()
                    T.tcgen05_gemm(Q_hi_sh, H_hi_sh, o_inter_tmem, clear_accum=(kb == 0), mbar=mbar_inter[0])
                    T.mbarrier_wait_parity(mbar_inter[0], p_inter)
                    p_inter = p_inter ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(Q_hi_sh, H_lo_sh, o_inter_tmem, clear_accum=False, mbar=mbar_inter[0])
                        T.mbarrier_wait_parity(mbar_inter[0], p_inter)
                        p_inter = p_inter ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(Q_lo_sh, H_hi_sh, o_inter_tmem, clear_accum=False, mbar=mbar_inter[0])
                        T.mbarrier_wait_parity(mbar_inter[0], p_inter)
                        p_inter = p_inter ^ 1
                    T.sync_threads()

                for i, j in T.Parallel(64, 64):
                    vv = V_new_all[bx, hx, t_base + i, v_base + j]
                    vhi = T.Cast(bf, vv)
                    V_hi_sh[i, j] = vhi
                    if high_prec:
                        V_lo_sh[i, j] = T.Cast(bf, vv - T.Cast(accum, vhi))
                T.sync_threads()
                T.tcgen05_gemm(AQK_hi_sh, V_hi_sh, o_intra_tmem, clear_accum=True, mbar=mbar_intra[0])
                T.mbarrier_wait_parity(mbar_intra[0], p_intra)
                p_intra = p_intra ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(AQK_hi_sh, V_lo_sh, o_intra_tmem, clear_accum=False, mbar=mbar_intra[0])
                    T.mbarrier_wait_parity(mbar_intra[0], p_intra)
                    p_intra = p_intra ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(AQK_lo_sh, V_hi_sh, o_intra_tmem, clear_accum=False, mbar=mbar_intra[0])
                    T.mbarrier_wait_parity(mbar_intra[0], p_intra)
                    p_intra = p_intra ^ 1
                    T.sync_threads()

                T.copy(o_inter_tmem, O_inter_f)
                T.copy(o_intra_tmem, O_intra_f)
                for i, j in T.Parallel(64, 64):
                    inter_v = O_inter_f[i, j]
                    if use_seg:
                        inter_v = T.if_then_else(aux_i32_sh[0, i] == 0, inter_v, 0.0)
                    O_out_sh[i, j] = inter_v + O_intra_f[i, j]
                T.sync_threads()
                if l_aligned:
                    for i, j in T.Parallel(64, 64):
                        O[bx, hx, t_base + i, v_base + j] = O_out_sh[i, j]
                else:
                    for i, j in T.Parallel(64, 64):
                        t = t_base + i
                        if t < L:
                            O[bx, hx, t, v_base + j] = O_out_sh[i, j]
                T.sync_threads()

    return kda_chunk_output_sm100_tmem


def make_kda_chunk_bwd_dh_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    chunks_per_out: int,
    use_seg: bool,
    use_post_grad: bool,
    high_prec: bool,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Backward Stage B1 (reverse chunk recurrence ``dH``, ``dV_new``).

    Mirror of :func:`make_kda_chunk_state_recurrence_sm100_tmem_prim_func`:
    ``BV = 64``, uniform ``64x64`` TMEM accumulator (64 cols), phase-tracked
    ``mbar_acc``, ``T.use_swizzle(panel_size=16)``, 1:1 layout-matched ``dH_f0``
    (and ``dH_f1`` for ``K = 128``), and coalesced ``Out_sh`` stores (50 KiB SMEM
    ``default`` / 82 KiB ``highest`` -> 2-3 CTAs/SM on B300).
    """
    bf = "bfloat16"
    accum = "float32"
    log2e = _LOG2E
    B, H, L, Kd, Vd = int(batch), int(num_heads), int(seq_len), int(k_dim), int(v_dim)
    BT = int(block_t)
    eff_threads = int(threads)
    _validate_sm100_tmem_kda_args(
        block_t=BT,
        k_dim=Kd,
        v_dim=Vd,
        threads=eff_threads,
        kernel_name="kda_chunk_bwd_dh_sm100_tmem",
    )

    NC = (L + BT - 1) // BT
    CPO = int(chunks_per_out)
    NC_out = (NC + CPO - 1) // CPO
    S_pad = NC * BT
    H_pad = NC * Kd
    BV = 64
    has_k1 = Kd == 128
    l_aligned = (L % BT) == 0
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else accum
    dpost_shape = (B * NC_out, H, Kd, Vd) if use_post_grad else (B, H, Kd, Vd)

    @T.prim_func
    def kda_chunk_bwd_dh_sm100_tmem(
        Q_hat: T.Tensor((B, H, S_pad, Kd), accum),
        K_hat: T.Tensor((B, H, S_pad, Kd), accum),
        W: T.Tensor((B, H, S_pad, Kd), accum),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        Attn_qk: T.Tensor((B, H, S_pad, BT), accum),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        dO: T.Tensor((B, H, L, Vd), accum),
        dHf: T.Tensor((B, H, Kd, Vd), accum),
        dPostH: T.Tensor(dpost_shape, accum),
        dH_all: T.Tensor((B, H, H_pad, Vd), accum),
        dV_new_all: T.Tensor((B, H, S_pad, Vd), accum),
        dH0: T.Tensor((B, H, Kd, Vd), accum),
    ):
        with T.Kernel(Vd // BV, H, B, threads=eff_threads) as (vbx, hx, bx):
            T.use_swizzle(panel_size=16)
            v_base = vbx * BV

            # 2D SMEM tiles FIRST (all exact 1024B multiples)
            AQK_hi_sh = T.alloc_shared((64, 64), bf)
            M_hi_sh = T.alloc_shared((64, 64), bf)
            dH_hi_sh = T.alloc_shared((64, 64), bf)
            V_hi_sh = T.alloc_shared((64, 64), bf)
            Out_sh = T.alloc_shared((64, 64), accum)
            if high_prec:
                AQK_lo_sh = T.alloc_shared((64, 64), bf)
                M_lo_sh = T.alloc_shared((64, 64), bf)
                dH_lo_sh = T.alloc_shared((64, 64), bf)
                V_lo_sh = T.alloc_shared((64, 64), bf)

            # Aux 1D SMEM packed into 1024B buffers LAST
            aux_f32_sh = T.alloc_shared((4, 64), accum)
            aux_i32_sh = T.alloc_shared((4, 64), "int32")

            # Uniform 64-row Blackwell TMEM accumulator (64 cols) + phase-tracked mbarrier
            acc_tmem = T.alloc_tmem((64, 64), accum)
            mbar_acc = T.alloc_barrier(1)
            p_acc = T.alloc_var("int32")
            p_acc = 0

            dH_f0 = T.alloc_fragment((64, 64), accum)
            if has_k1:
                dH_f1 = T.alloc_fragment((64, 64), accum)
            dVn_f = T.alloc_fragment((64, 64), accum)
            tmp_f = T.alloc_fragment((64, 64), accum)

            # Coalesced load of dHf
            for i, j in T.Parallel(64, 64):
                Out_sh[i, j] = dHf[bx, hx, i, v_base + j]
            T.sync_threads()
            for i, j in T.Parallel(64, 64):
                dH_f0[i, j] = Out_sh[i, j]
            if has_k1:
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    Out_sh[i, j] = dHf[bx, hx, 64 + i, v_base + j]
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    dH_f1[i, j] = Out_sh[i, j]
            T.sync_threads()

            for c_rev in T.serial(NC):
                cx = NC - 1 - c_rev
                t_base = cx * BT
                h_base = cx * Kd

                if use_post_grad:
                    c_out = cx // CPO
                    is_out_chunk = T.if_then_else(((cx + 1) % CPO == 0) | (cx == NC - 1), 1, 0)
                    for _pg in T.serial(is_out_chunk):
                        for i, j in T.Parallel(64, 64):
                            Out_sh[i, j] = dPostH[bx * NC_out + c_out, hx, i, v_base + j]
                        T.sync_threads()
                        for i, j in T.Parallel(64, 64):
                            dH_f0[i, j] = dH_f0[i, j] + Out_sh[i, j]
                        if has_k1:
                            T.sync_threads()
                            for i, j in T.Parallel(64, 64):
                                Out_sh[i, j] = dPostH[bx * NC_out + c_out, hx, 64 + i, v_base + j]
                            T.sync_threads()
                            for i, j in T.Parallel(64, 64):
                                dH_f1[i, j] = dH_f1[i, j] + Out_sh[i, j]
                        T.sync_threads()

                for d in T.Parallel(64):
                    g0 = G_cs[bx, hx, t_base + 63, d]
                    aux_f32_sh[0, d] = g0
                    aux_f32_sh[2, d] = T.exp2(T.min(g0, 0.0) * log2e)
                    if has_k1:
                        g1 = G_cs[bx, hx, t_base + 63, 64 + d]
                        aux_f32_sh[1, d] = g1
                        aux_f32_sh[3, d] = T.exp2(T.min(g1, 0.0) * log2e)
                if use_seg:
                    for i in T.Parallel(64):
                        aux_i32_sh[0, i] = LocalRun[bx, t_base + i]
                for i, j in T.Parallel(64, 64):
                    av = Attn_qk[bx, hx, t_base + i, j]
                    ahi = T.Cast(bf, av)
                    AQK_hi_sh[i, j] = ahi
                    if high_prec:
                        AQK_lo_sh[i, j] = T.Cast(bf, av - T.Cast(accum, ahi))
                if l_aligned:
                    for i, j in T.Parallel(64, 64):
                        dov = dO[bx, hx, t_base + i, v_base + j]
                        dohi = T.Cast(bf, dov)
                        V_hi_sh[i, j] = dohi
                        if high_prec:
                            V_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, dohi))
                else:
                    for i, j in T.Parallel(64, 64):
                        t = t_base + i
                        dov = T.if_then_else(t < L, dO[bx, hx, T.min(t, L - 1), v_base + j], 0.0)
                        dohi = T.Cast(bf, dov)
                        V_hi_sh[i, j] = dohi
                        if high_prec:
                            V_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, dohi))
                T.sync_threads()

                # dV_new part 1: Attn_qk^T @ dO
                T.tcgen05_gemm(AQK_hi_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=True, mbar=mbar_acc[0])
                T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                p_acc = p_acc ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(AQK_hi_sh, V_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(AQK_lo_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                T.sync_threads()

                # dV_new part 2 (k0): + K_dec[:, 0:64] @ dH_f0, and store dH_all[0:64] coalesced
                for i, j in T.Parallel(64, 64):
                    dhv = dH_f0[i, j]
                    Out_sh[i, j] = dhv
                    dhhi = T.Cast(bf, dhv)
                    dH_hi_sh[i, j] = dhhi
                    if high_prec:
                        dH_lo_sh[i, j] = T.Cast(bf, dhv - T.Cast(accum, dhhi))
                for i, d in T.Parallel(64, 64):
                    kv = K_hat[bx, hx, t_base + i, d] * T.exp2(
                        T.min(aux_f32_sh[0, d] - G_cs[bx, hx, t_base + i, d], 0.0) * log2e
                    )
                    if use_seg:
                        kv = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], kv, 0.0)
                    khi = T.Cast(bf, kv)
                    M_hi_sh[i, d] = khi
                    if high_prec:
                        M_lo_sh[i, d] = T.Cast(bf, kv - T.Cast(accum, khi))
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    dH_all[bx, hx, h_base + i, v_base + j] = Out_sh[i, j]
                T.tcgen05_gemm(M_hi_sh, dH_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                p_acc = p_acc ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(M_hi_sh, dH_lo_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(M_lo_sh, dH_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                T.sync_threads()

                if has_k1:
                    for i, j in T.Parallel(64, 64):
                        dhv = dH_f1[i, j]
                        Out_sh[i, j] = dhv
                        dhhi = T.Cast(bf, dhv)
                        dH_hi_sh[i, j] = dhhi
                        if high_prec:
                            dH_lo_sh[i, j] = T.Cast(bf, dhv - T.Cast(accum, dhhi))
                    for i, d in T.Parallel(64, 64):
                        kv = K_hat[bx, hx, t_base + i, 64 + d] * T.exp2(
                            T.min(aux_f32_sh[1, d] - G_cs[bx, hx, t_base + i, 64 + d], 0.0) * log2e
                        )
                        if use_seg:
                            kv = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], kv, 0.0)
                        khi = T.Cast(bf, kv)
                        M_hi_sh[i, d] = khi
                        if high_prec:
                            M_lo_sh[i, d] = T.Cast(bf, kv - T.Cast(accum, khi))
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        dH_all[bx, hx, h_base + 64 + i, v_base + j] = Out_sh[i, j]
                    T.tcgen05_gemm(M_hi_sh, dH_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(M_hi_sh, dH_lo_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(M_lo_sh, dH_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                    T.sync_threads()

                # Drain dV_new -> coalesced store
                T.copy(acc_tmem, dVn_f)
                for i, j in T.Parallel(64, 64):
                    Out_sh[i, j] = dVn_f[i, j]
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    dV_new_all[bx, hx, t_base + i, v_base + j] = Out_sh[i, j]

                # Prepare masked dO in V_hi/lo_sh (if use_seg, overwrite V_hi/lo_sh) and -dVn*uses_state in dH_hi/lo_sh
                if use_seg:
                    for i, j in T.Parallel(64, 64):
                        t = t_base + i
                        dov = T.if_then_else(
                            (t < L) & (aux_i32_sh[0, i] == 0),
                            dO[bx, hx, T.min(t, L - 1), v_base + j],
                            0.0,
                        )
                        dohi = T.Cast(bf, dov)
                        V_hi_sh[i, j] = dohi
                        if high_prec:
                            V_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, dohi))
                for i, j in T.Parallel(64, 64):
                    dvp = -dVn_f[i, j]
                    if use_seg:
                        dvp = T.if_then_else(aux_i32_sh[0, i] == 0, dvp, 0.0)
                    vhi = T.Cast(bf, dvp)
                    dH_hi_sh[i, j] = vhi
                    if high_prec:
                        dH_lo_sh[i, j] = T.Cast(bf, dvp - T.Cast(accum, vhi))

                # Update dH_f0 = dH_f0 * exp(g_last_0) * keep_state + Q_g0^T @ dO_m + W0^T @ d_vp
                for i, d in T.Parallel(64, 64):
                    qv = Q_hat[bx, hx, t_base + i, d] * T.exp2(T.min(G_cs[bx, hx, t_base + i, d], 0.0) * log2e)
                    qhi = T.Cast(bf, qv)
                    M_hi_sh[i, d] = qhi
                    if high_prec:
                        M_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                    wv = W[bx, hx, t_base + i, d]
                    whi = T.Cast(bf, wv)
                    AQK_hi_sh[i, d] = whi
                    if high_prec:
                        AQK_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                T.sync_threads()
                T.tcgen05_gemm(M_hi_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=True, mbar=mbar_acc[0])
                T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                p_acc = p_acc ^ 1
                T.sync_threads()
                T.tcgen05_gemm(AQK_hi_sh, dH_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                p_acc = p_acc ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(M_hi_sh, V_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(M_lo_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(AQK_hi_sh, dH_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(AQK_lo_sh, dH_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                T.copy(acc_tmem, tmp_f)
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    dec = aux_f32_sh[2, i]
                    if use_seg:
                        dec = T.if_then_else(aux_i32_sh[0, 63] == 0, dec, 0.0)
                    dH_f0[i, j] = dH_f0[i, j] * dec + tmp_f[i, j]

                if has_k1:
                    for i, d in T.Parallel(64, 64):
                        qv = Q_hat[bx, hx, t_base + i, 64 + d] * T.exp2(
                            T.min(G_cs[bx, hx, t_base + i, 64 + d], 0.0) * log2e
                        )
                        qhi = T.Cast(bf, qv)
                        M_hi_sh[i, d] = qhi
                        if high_prec:
                            M_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                        wv = W[bx, hx, t_base + i, 64 + d]
                        whi = T.Cast(bf, wv)
                        AQK_hi_sh[i, d] = whi
                        if high_prec:
                            AQK_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                    T.sync_threads()
                    T.tcgen05_gemm(M_hi_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=True, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(AQK_hi_sh, dH_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(M_hi_sh, V_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(M_lo_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(
                            AQK_hi_sh, dH_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0]
                        )
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(
                            AQK_lo_sh, dH_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0]
                        )
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                    T.copy(acc_tmem, tmp_f)
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        dec = aux_f32_sh[3, i]
                        if use_seg:
                            dec = T.if_then_else(aux_i32_sh[0, 63] == 0, dec, 0.0)
                        dH_f1[i, j] = dH_f1[i, j] * dec + tmp_f[i, j]
                T.sync_threads()

            # Coalesced store of dH0
            for i, j in T.Parallel(64, 64):
                Out_sh[i, j] = dH_f0[i, j]
            T.sync_threads()
            for i, j in T.Parallel(64, 64):
                dH0[bx, hx, i, v_base + j] = Out_sh[i, j]
            if has_k1:
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    Out_sh[i, j] = dH_f1[i, j]
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    dH0[bx, hx, 64 + i, v_base + j] = Out_sh[i, j]

    return kda_chunk_bwd_dh_sm100_tmem


def make_kda_chunk_bwd_intra_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    use_seg: bool,
    high_prec: bool,
    dtype,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Backward Stage B2a (intra-chunk WY adjoints).

    Uses ``BK = 64, BV = 64`` (4x fewer tiles vs ``32x32``), dual uniform ``64x64``
    TMEM accumulators (keeping ``dT`` persistent in ``mat1_tmem`` across ``V`` and
    ``K`` loops), ``T.use_swizzle(panel_size=16)``, only 3 shared BF16 tiles +
    coalesced ``Out_sh`` (42 KiB SMEM ``default`` / 66 KiB ``highest`` -> 3 CTAs/SM).
    """
    ts = _dtype_str(dtype)
    bf = "bfloat16"
    accum = "float32"
    log2e = _LOG2E
    B, H, L, Kd, Vd = int(batch), int(num_heads), int(seq_len), int(k_dim), int(v_dim)
    BT = int(block_t)
    eff_threads = int(threads)
    _validate_sm100_tmem_kda_args(
        block_t=BT,
        k_dim=Kd,
        v_dim=Vd,
        threads=eff_threads,
        kernel_name="kda_chunk_bwd_intra_sm100_tmem",
    )

    NC = (L + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Kd
    num_kb = Kd // 64
    num_vb = Vd // 64
    l_aligned = (not use_seg) and ((L % BT) == 0)
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else accum

    @T.prim_func
    def kda_chunk_bwd_intra_sm100_tmem(
        V: T.Tensor((B, H, L, Vd), ts),
        Beta: T.Tensor((B, H, L), accum),
        K_hat: T.Tensor((B, H, S_pad, Kd), accum),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        T_mat: T.Tensor((B, H, S_pad, BT), accum),
        PrevH: T.Tensor((B, H, H_pad, Vd), accum),
        dH_all: T.Tensor((B, H, H_pad, Vd), accum),
        V_new_all: T.Tensor((B, H, S_pad, Vd), accum),
        dV_new_all: T.Tensor((B, H, S_pad, Vd), accum),
        dO: T.Tensor((B, H, L, Vd), accum),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        Valid: T.Tensor(lr_shape, lr_dtype),
        dV: T.Tensor((B, H, L, Vd), ts),
        dBeta_v: T.Tensor((B, H, S_pad), accum),
        d_aqk_out: T.Tensor((B, H, S_pad, BT), accum),
        d_pair_out: T.Tensor((B, H, S_pad, BT), accum),
        d_kbeg_out: T.Tensor((B, H, S_pad, Kd), accum),
        d_gl_state: T.Tensor((B, H, NC, Kd), accum),
    ):
        with T.Kernel(NC, H, B, threads=eff_threads) as (cx, hx, bx):
            T.use_swizzle(panel_size=16)
            t_base = cx * BT
            h_base = cx * Kd

            # 2D SMEM tiles FIRST (all exact 1024B multiples)
            T_hi_sh = T.alloc_shared((64, 64), bf)
            A_hi_sh = T.alloc_shared((64, 64), bf)
            B_hi_sh = T.alloc_shared((64, 64), bf)
            Out_sh = T.alloc_shared((64, 64), accum)
            if high_prec:
                T_lo_sh = T.alloc_shared((64, 64), bf)
                A_lo_sh = T.alloc_shared((64, 64), bf)
                B_lo_sh = T.alloc_shared((64, 64), bf)

            # Aux 1D SMEM packed into 1024B buffers LAST
            aux_f32_sh = T.alloc_shared((4, 64), accum)
            aux_i32_sh = T.alloc_shared((4, 64), "int32")

            # Dual uniform 64-row Blackwell TMEM accumulators (128 cols <= 512)
            mat1_tmem = T.alloc_tmem((64, 64), accum)
            aux_tmem = T.alloc_tmem((64, 64), accum)
            mbar_mat = T.alloc_barrier(1)
            mbar_aux = T.alloc_barrier(1)
            p_mat = T.alloc_var("int32")
            p_mat = 0
            p_aux = T.alloc_var("int32")
            p_aux = 0

            tmp_f = T.alloc_fragment((64, 64), accum)
            prod_f = T.alloc_fragment((64, 64), accum)
            dbeta_acc_f = T.alloc_fragment((64,), accum)
            row_f = T.alloc_fragment((64,), accum)
            h_acc_f = T.alloc_fragment((64,), accum)

            T.clear(dbeta_acc_f)
            for i in T.Parallel(64):
                t = t_base + i
                if use_seg:
                    aux_i32_sh[0, i] = LocalRun[bx, t]
                    live_i = Valid[bx, t]
                else:
                    aux_i32_sh[0, i] = 0
                    live_i = T.if_then_else(t < L, 1, 0)
                aux_i32_sh[1, i] = live_i
                aux_f32_sh[0, i] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
            for i, j in T.Parallel(64, 64):
                tv = T_mat[bx, hx, t_base + i, j]
                thi = T.Cast(bf, tv)
                T_hi_sh[i, j] = thi
                if high_prec:
                    T_lo_sh[i, j] = T.Cast(bf, tv - T.Cast(accum, thi))
            T.sync_threads()

            # 1. d_aqk = incl_same(dO @ V_new^T)
            for vb in T.serial(num_vb):
                v_base = vb * 64
                for i, j in T.Parallel(64, 64):
                    if l_aligned:
                        dov = dO[bx, hx, t_base + i, v_base + j]
                    else:
                        t = t_base + i
                        dov = T.if_then_else(t < L, dO[bx, hx, T.min(t, L - 1), v_base + j], 0.0)
                    vnv = V_new_all[bx, hx, t_base + i, v_base + j]
                    hi1 = T.Cast(bf, dov)
                    hi2 = T.Cast(bf, vnv)
                    A_hi_sh[i, j] = hi1
                    B_hi_sh[i, j] = hi2
                    if high_prec:
                        A_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, hi1))
                        B_lo_sh[i, j] = T.Cast(bf, vnv - T.Cast(accum, hi2))
                T.sync_threads()
                T.tcgen05_gemm(A_hi_sh, B_hi_sh, mat1_tmem, transpose_B=True, clear_accum=(vb == 0), mbar=mbar_mat[0])
                T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                p_mat = p_mat ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(A_hi_sh, B_lo_sh, mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_mat[0])
                    T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                    p_mat = p_mat ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_lo_sh, B_hi_sh, mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_mat[0])
                    T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                    p_mat = p_mat ^ 1
                T.sync_threads()

            T.copy(mat1_tmem, tmp_f)
            for i, j in T.Parallel(64, 64):
                valid_pair = i >= j
                if use_seg:
                    valid_pair = valid_pair & (aux_i32_sh[0, i] == aux_i32_sh[0, j])
                Out_sh[i, j] = T.if_then_else(valid_pair, tmp_f[i, j], 0.0)
            T.sync_threads()
            for i, j in T.Parallel(64, 64):
                d_aqk_out[bx, hx, t_base + i, j] = Out_sh[i, j]
            T.sync_threads()

            # 2. dV_beta = T^T @ dVn -> dV, dBeta_v; accumulate dT = dVn @ V_beta^T in mat1_tmem
            for vb in T.serial(num_vb):
                v_base = vb * 64
                for i, j in T.Parallel(64, 64):
                    if l_aligned:
                        vv = T.Cast(accum, V[bx, hx, t_base + i, v_base + j])
                    else:
                        t = t_base + i
                        is_live = aux_i32_sh[1, i] != 0
                        vv = T.if_then_else(is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), v_base + j]), 0.0)
                    dvnv = dV_new_all[bx, hx, t_base + i, v_base + j]
                    vbv = vv * aux_f32_sh[0, i]
                    hi1 = T.Cast(bf, dvnv)
                    hi2 = T.Cast(bf, vbv)
                    A_hi_sh[i, j] = hi1
                    B_hi_sh[i, j] = hi2
                    if high_prec:
                        A_lo_sh[i, j] = T.Cast(bf, dvnv - T.Cast(accum, hi1))
                        B_lo_sh[i, j] = T.Cast(bf, vbv - T.Cast(accum, hi2))
                T.sync_threads()
                T.tcgen05_gemm(A_hi_sh, B_hi_sh, mat1_tmem, transpose_B=True, clear_accum=(vb == 0), mbar=mbar_mat[0])
                T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                p_mat = p_mat ^ 1
                T.sync_threads()
                T.tcgen05_gemm(T_hi_sh, A_hi_sh, aux_tmem, transpose_A=True, clear_accum=True, mbar=mbar_aux[0])
                T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                p_aux = p_aux ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(A_hi_sh, B_lo_sh, mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_mat[0])
                    T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                    p_mat = p_mat ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_lo_sh, B_hi_sh, mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_mat[0])
                    T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                    p_mat = p_mat ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(T_hi_sh, A_lo_sh, aux_tmem, transpose_A=True, clear_accum=False, mbar=mbar_aux[0])
                    T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                    p_aux = p_aux ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(T_lo_sh, A_hi_sh, aux_tmem, transpose_A=True, clear_accum=False, mbar=mbar_aux[0])
                    T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                    p_aux = p_aux ^ 1
                    T.sync_threads()

                T.copy(aux_tmem, tmp_f)
                if l_aligned:
                    for i, j in T.Parallel(64, 64):
                        vv = T.Cast(accum, V[bx, hx, t_base + i, v_base + j])
                        prod_f[i, j] = tmp_f[i, j] * vv
                        Out_sh[i, j] = tmp_f[i, j] * aux_f32_sh[0, i]
                else:
                    for i, j in T.Parallel(64, 64):
                        t = t_base + i
                        is_live = aux_i32_sh[1, i] != 0
                        vv = T.if_then_else(is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), v_base + j]), 0.0)
                        prod_f[i, j] = tmp_f[i, j] * vv
                        Out_sh[i, j] = T.if_then_else(is_live, tmp_f[i, j] * aux_f32_sh[0, i], 0.0)
                T.reduce_sum(prod_f, row_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    dbeta_acc_f[i] = dbeta_acc_f[i] + row_f[i]
                T.sync_threads()
                if l_aligned:
                    for i, j in T.Parallel(64, 64):
                        dV[bx, hx, t_base + i, v_base + j] = T.Cast(ts, Out_sh[i, j])
                else:
                    for i, j in T.Parallel(64, 64):
                        t = t_base + i
                        if t < L:
                            dV[bx, hx, t, v_base + j] = T.Cast(ts, Out_sh[i, j])
                T.sync_threads()

            for i in T.Parallel(64):
                dBeta_v[bx, hx, t_base + i] = dbeta_acc_f[i]

            # 3. For each kb: dW = d_vp @ S_in^T, dT += dW @ kbeg^T, d_kbeg = T^T @ dW, d_gl_state
            for kb in T.serial(num_kb):
                k_base = kb * 64
                T.clear(h_acc_f)
                for vb in T.serial(num_vb):
                    v_base = vb * 64
                    for i, j in T.Parallel(64, 64):
                        dvp = -dV_new_all[bx, hx, t_base + i, v_base + j]
                        if use_seg:
                            dvp = T.if_then_else(aux_i32_sh[0, i] == 0, dvp, 0.0)
                        hi1 = T.Cast(bf, dvp)
                        A_hi_sh[i, j] = hi1
                        if high_prec:
                            A_lo_sh[i, j] = T.Cast(bf, dvp - T.Cast(accum, hi1))
                    for d, j in T.Parallel(64, 64):
                        hv = PrevH[bx, hx, h_base + k_base + d, v_base + j]
                        dhv = dH_all[bx, hx, h_base + k_base + d, v_base + j]
                        if use_seg:
                            dhv = T.if_then_else(aux_i32_sh[0, 63] == 0, dhv, 0.0)
                        prod_f[d, j] = hv * dhv
                        hhi = T.Cast(bf, hv)
                        B_hi_sh[d, j] = hhi
                        if high_prec:
                            B_lo_sh[d, j] = T.Cast(bf, hv - T.Cast(accum, hhi))
                    T.sync_threads()
                    T.tcgen05_gemm(A_hi_sh, B_hi_sh, aux_tmem, transpose_B=True, clear_accum=(vb == 0), mbar=mbar_aux[0])
                    T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                    p_aux = p_aux ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(A_hi_sh, B_lo_sh, aux_tmem, transpose_B=True, clear_accum=False, mbar=mbar_aux[0])
                        T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                        p_aux = p_aux ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(A_lo_sh, B_hi_sh, aux_tmem, transpose_B=True, clear_accum=False, mbar=mbar_aux[0])
                        T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                        p_aux = p_aux ^ 1
                        T.sync_threads()
                    T.reduce_sum(prod_f, row_f, dim=1, clear=True)
                    for d in T.Parallel(64):
                        h_acc_f[d] = h_acc_f[d] + row_f[d]
                    T.sync_threads()

                for d in T.Parallel(64):
                    eg_last = T.exp2(T.min(G_cs[bx, hx, t_base + 63, k_base + d], 0.0) * log2e)
                    d_gl_state[bx, hx, cx, k_base + d] = h_acc_f[d] * eg_last

                T.copy(aux_tmem, tmp_f)
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    dwv = tmp_f[i, d]
                    kbegv = (
                        K_hat[bx, hx, t_base + i, k_base + d]
                        * aux_f32_sh[0, i]
                        * T.exp2(T.min(G_cs[bx, hx, t_base + i, k_base + d], 0.0) * log2e)
                    )
                    hi1 = T.Cast(bf, dwv)
                    hi2 = T.Cast(bf, kbegv)
                    A_hi_sh[i, d] = hi1
                    B_hi_sh[i, d] = hi2
                    if high_prec:
                        A_lo_sh[i, d] = T.Cast(bf, dwv - T.Cast(accum, hi1))
                        B_lo_sh[i, d] = T.Cast(bf, kbegv - T.Cast(accum, hi2))
                T.sync_threads()
                T.tcgen05_gemm(A_hi_sh, B_hi_sh, mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_mat[0])
                T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                p_mat = p_mat ^ 1
                T.sync_threads()
                T.tcgen05_gemm(T_hi_sh, A_hi_sh, aux_tmem, transpose_A=True, clear_accum=True, mbar=mbar_aux[0])
                T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                p_aux = p_aux ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(A_hi_sh, B_lo_sh, mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_mat[0])
                    T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                    p_mat = p_mat ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_lo_sh, B_hi_sh, mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_mat[0])
                    T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                    p_mat = p_mat ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(T_hi_sh, A_lo_sh, aux_tmem, transpose_A=True, clear_accum=False, mbar=mbar_aux[0])
                    T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                    p_aux = p_aux ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(T_lo_sh, A_hi_sh, aux_tmem, transpose_A=True, clear_accum=False, mbar=mbar_aux[0])
                    T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                    p_aux = p_aux ^ 1
                    T.sync_threads()

                T.copy(aux_tmem, tmp_f)
                for i, d in T.Parallel(64, 64):
                    Out_sh[i, d] = tmp_f[i, d]
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    d_kbeg_out[bx, hx, t_base + i, k_base + d] = Out_sh[i, d]
                T.sync_threads()

            # 4. d_pair = strict_same(-T^T @ dT @ T^T)
            T.copy(mat1_tmem, tmp_f)
            T.sync_threads()
            for i, j in T.Parallel(64, 64):
                mv = tmp_f[i, j]
                mhi = T.Cast(bf, mv)
                A_hi_sh[i, j] = mhi
                if high_prec:
                    A_lo_sh[i, j] = T.Cast(bf, mv - T.Cast(accum, mhi))
            T.sync_threads()
            T.tcgen05_gemm(T_hi_sh, A_hi_sh, aux_tmem, transpose_A=True, clear_accum=True, mbar=mbar_aux[0])
            T.mbarrier_wait_parity(mbar_aux[0], p_aux)
            p_aux = p_aux ^ 1
            T.sync_threads()
            if high_prec:
                T.tcgen05_gemm(T_hi_sh, A_lo_sh, aux_tmem, transpose_A=True, clear_accum=False, mbar=mbar_aux[0])
                T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                p_aux = p_aux ^ 1
                T.sync_threads()
                T.tcgen05_gemm(T_lo_sh, A_hi_sh, aux_tmem, transpose_A=True, clear_accum=False, mbar=mbar_aux[0])
                T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                p_aux = p_aux ^ 1
                T.sync_threads()
            T.copy(aux_tmem, tmp_f)
            T.sync_threads()

            for i, j in T.Parallel(64, 64):
                mv = -tmp_f[i, j]
                mhi = T.Cast(bf, mv)
                A_hi_sh[i, j] = mhi
                if high_prec:
                    A_lo_sh[i, j] = T.Cast(bf, mv - T.Cast(accum, mhi))
            T.sync_threads()
            T.tcgen05_gemm(A_hi_sh, T_hi_sh, mat1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_mat[0])
            T.mbarrier_wait_parity(mbar_mat[0], p_mat)
            p_mat = p_mat ^ 1
            T.sync_threads()
            if high_prec:
                T.tcgen05_gemm(A_hi_sh, T_lo_sh, mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_mat[0])
                T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                p_mat = p_mat ^ 1
                T.sync_threads()
                T.tcgen05_gemm(A_lo_sh, T_hi_sh, mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_mat[0])
                T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                p_mat = p_mat ^ 1
                T.sync_threads()
            T.copy(mat1_tmem, tmp_f)
            for i, j in T.Parallel(64, 64):
                valid_pair = i > j
                if use_seg:
                    valid_pair = valid_pair & (aux_i32_sh[0, i] == aux_i32_sh[0, j])
                Out_sh[i, j] = T.if_then_else(valid_pair, tmp_f[i, j], 0.0)
            T.sync_threads()
            for i, j in T.Parallel(64, 64):
                d_pair_out[bx, hx, t_base + i, j] = Out_sh[i, j]

    return kda_chunk_bwd_intra_sm100_tmem


def make_kda_chunk_bwd_dqk_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    use_seg: bool,
    high_prec: bool,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Backward Stage B2b (``dQ_pre``, ``dK_pre``, ``dBeta``, ``dDecay``).

    Uses ``BK = 64, BV = 64``, dual uniform ``64x64`` TMEM accumulators
    (``dqeg_tmem``, ``dks_tmem`` = 128 cols -> breaks the 192-col 2-CTA/SM wall by
    folding ``dqeg * eg`` directly into ``dq_a_f`` after Step 1 and reusing
    ``dqeg_tmem`` for pairwise GEMMs!), only four ``(64, 64)`` FP32 fragments
    (eliminating ``dKs_f`` -> -32 regs/thread -> 3 CTAs/SM!), 4-level overflow-free
    ``tcgen05.mma`` pairwise contractions (Level-1 ``32x32``, Level-2 ``2x(16x16)``,
    Level-3 ``4x(8x8)``, Level-4 ``8x(4x4)`` reading 100% from SMEM, with 3x-fewer
    ``T.exp2`` fused row packing), zero-exp diagonal + warp-uniform 3-step ``4x4``
    off-diagonal loop, and a 2-thread-per-column register reverse suffix sum +
    ``dks_kv_eks`` reduction (73 KiB ``l_aligned`` ``high_prec=False`` -> 3 CTAs/SM /
    89 KiB ``high_prec=True`` -> 2 CTAs/SM on B300).
    """
    bf = "bfloat16"
    accum = "float32"
    log2e = _LOG2E
    B, H, L, Kd, Vd = int(batch), int(num_heads), int(seq_len), int(k_dim), int(v_dim)
    BT = int(block_t)
    eff_threads = int(threads)
    _validate_sm100_tmem_kda_args(
        block_t=BT,
        k_dim=Kd,
        v_dim=Vd,
        threads=eff_threads,
        kernel_name="kda_chunk_bwd_dqk_sm100_tmem",
    )

    NC = (L + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Kd
    num_kb = Kd // 64
    num_vb = Vd // 64
    l_aligned = (not use_seg) and ((L % BT) == 0)
    scale = 1.0 / math.sqrt(Kd)
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else accum

    @T.prim_func
    def kda_chunk_bwd_dqk_sm100_tmem(
        Beta: T.Tensor((B, H, L), accum),
        Q_hat: T.Tensor((B, H, S_pad, Kd), accum),
        K_hat: T.Tensor((B, H, S_pad, Kd), accum),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        PrevH: T.Tensor((B, H, H_pad, Vd), accum),
        dH_all: T.Tensor((B, H, H_pad, Vd), accum),
        V_new_all: T.Tensor((B, H, S_pad, Vd), accum),
        dO: T.Tensor((B, H, L, Vd), accum),
        dBeta_v: T.Tensor((B, H, S_pad), accum),
        d_aqk: T.Tensor((B, H, S_pad, BT), accum),
        d_pair: T.Tensor((B, H, S_pad, BT), accum),
        d_kbeg: T.Tensor((B, H, S_pad, Kd), accum),
        d_gl_state: T.Tensor((B, H, NC, Kd), accum),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        Valid: T.Tensor(lr_shape, lr_dtype),
        dQ_pre: T.Tensor((B, H, S_pad, Kd), accum),
        dK_pre: T.Tensor((B, H, S_pad, Kd), accum),
        dBeta_out: T.Tensor((B, H, L), accum),
        dDecay_out: T.Tensor((B, H, L, Kd), accum),
    ):
        with T.Kernel(NC, H, B, threads=eff_threads) as (cx, hx, bx):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            t_base = cx * BT
            h_base = cx * Kd

            # 2D tcgen05 SMEM tiles allocated FIRST (exact 1024B multiples)
            # Total SMEM: 73-74 KiB (high_prec=False -> 3 CTAs/SM) / 89-90 KiB (high_prec=True -> 2 CTAs/SM)
            A_hi_sh = T.alloc_shared((64, 64), bf)
            B_hi_sh = T.alloc_shared((64, 64), bf)
            if high_prec:
                A_lo_sh = T.alloc_shared((64, 64), bf)
                B_lo_sh = T.alloc_shared((64, 64), bf)
            gc_s = T.alloc_shared((64, 64), accum)
            S0_sh = T.alloc_shared((64, 64), accum)
            S1_sh = T.alloc_shared((64, 64), accum)
            daqk_diag_s = T.alloc_shared((64, 16), accum)
            dpair_diag_s = T.alloc_shared((64, 16), accum)

            # Aux 1D SMEM packed into 1024B buffers LAST
            # aux_f32_sh: [0]=beta_s, [1]=ks_sum_lo, [2]=ks_sum_hi
            # aux_i32_sh: [0]=lr_s, [1]=val_s (omitted when l_aligned)
            aux_f32_sh = T.alloc_shared((4, 64), accum)
            if not l_aligned:
                aux_i32_sh = T.alloc_shared((4, 64), "int32")

            # Dual uniform 64-row Blackwell TMEM accumulators (128 cols -> 4 CTAs/SM TMEM cap!)
            # dqeg_tmem is drained and folded into dq_a_f right after Step 1, then reused for Step 2 pairwise GEMMs.
            dqeg_tmem = T.alloc_tmem((64, 64), accum)
            dks_tmem = T.alloc_tmem((64, 64), accum)
            mbar_dqeg = T.alloc_barrier(1)
            mbar_dks = T.alloc_barrier(1)
            p_dqeg = T.alloc_var("int32")
            p_dqeg = 0
            p_dks = T.alloc_var("int32")
            p_dks = 0

            # Scalar register accumulators for 2-thread-per-column reverse suffix sum
            suf_acc = T.alloc_var(accum)
            ks_acc = T.alloc_var(accum)

            # Four (64, 64) fragments (dropped dKs_f & dgl_ks_f -> saves 32 regs/thread -> 3 CTAs/SM!)
            dq_a_f = T.alloc_fragment((64, 64), accum)
            dkb_p_f = T.alloc_fragment((64, 64), accum)
            dk_ap_f = T.alloc_fragment((64, 64), accum)
            tmp_f = T.alloc_fragment((64, 64), accum)
            dbeta_acc_f = T.alloc_fragment((64,), accum)
            row_f = T.alloc_fragment((64,), accum)

            for i in T.Parallel(64):
                t = t_base + i
                if use_seg:
                    aux_i32_sh[0, i] = LocalRun[bx, t]
                    live_i = Valid[bx, t]
                    aux_i32_sh[1, i] = live_i
                    aux_f32_sh[0, i] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
                elif l_aligned:
                    aux_f32_sh[0, i] = Beta[bx, hx, t]
                else:
                    aux_i32_sh[0, i] = 0
                    live_i = T.if_then_else(t < L, 1, 0)
                    aux_i32_sh[1, i] = live_i
                    aux_f32_sh[0, i] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
                dbeta_acc_f[i] = dBeta_v[bx, hx, t_base + i]
            for i, c in T.Parallel(64, 16):
                col = (i // 16) * 16 + c
                daqk_diag_s[i, c] = d_aqk[bx, hx, t_base + i, col]
                dpair_diag_s[i, c] = d_pair[bx, hx, t_base + i, col]
            T.sync_threads()

            for kb in T.serial(num_kb):
                k_base = kb * 64
                # Load G_cs -> gc_s and resident K_hat -> S0_sh once per kb (eliminates global K_hat reloads)
                for i, d in T.Parallel(64, 64):
                    gc_s[i, d] = G_cs[bx, hx, t_base + i, k_base + d]
                    S0_sh[i, d] = K_hat[bx, hx, t_base + i, k_base + d]
                T.sync_threads()

                # 1. d_qeg = d_ai @ S_in^T -> dqeg_tmem; d_ks = V_new @ dH_all^T -> dks_tmem
                for vb in T.serial(num_vb):
                    v_base = vb * 64
                    if l_aligned:
                        for i, j in T.Parallel(64, 64):
                            dov = dO[bx, hx, t_base + i, v_base + j]
                            hi = T.Cast(bf, dov)
                            A_hi_sh[i, j] = hi
                            if high_prec:
                                A_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, hi))
                    else:
                        for i, j in T.Parallel(64, 64):
                            t = t_base + i
                            dov = T.if_then_else(t < L, dO[bx, hx, T.min(t, L - 1), v_base + j], 0.0)
                            if use_seg:
                                dov = T.if_then_else(aux_i32_sh[0, i] == 0, dov, 0.0)
                            hi = T.Cast(bf, dov)
                            A_hi_sh[i, j] = hi
                            if high_prec:
                                A_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, hi))
                    for d, j in T.Parallel(64, 64):
                        hv = PrevH[bx, hx, h_base + k_base + d, v_base + j]
                        hi = T.Cast(bf, hv)
                        B_hi_sh[d, j] = hi
                        if high_prec:
                            B_lo_sh[d, j] = T.Cast(bf, hv - T.Cast(accum, hi))
                    T.sync_threads()
                    T.tcgen05_gemm(
                        A_hi_sh, B_hi_sh, dqeg_tmem, transpose_B=True, clear_accum=(vb == 0), mbar=mbar_dqeg[0]
                    )
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(
                            A_hi_sh, B_lo_sh, dqeg_tmem, transpose_B=True, clear_accum=False, mbar=mbar_dqeg[0]
                        )
                        T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                        p_dqeg = p_dqeg ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(
                            A_lo_sh, B_hi_sh, dqeg_tmem, transpose_B=True, clear_accum=False, mbar=mbar_dqeg[0]
                        )
                        T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                        p_dqeg = p_dqeg ^ 1
                        T.sync_threads()

                    for i, j in T.Parallel(64, 64):
                        vnv = V_new_all[bx, hx, t_base + i, v_base + j]
                        hi = T.Cast(bf, vnv)
                        A_hi_sh[i, j] = hi
                        if high_prec:
                            A_lo_sh[i, j] = T.Cast(bf, vnv - T.Cast(accum, hi))
                    for d, j in T.Parallel(64, 64):
                        dhv = dH_all[bx, hx, h_base + k_base + d, v_base + j]
                        hi = T.Cast(bf, dhv)
                        B_hi_sh[d, j] = hi
                        if high_prec:
                            B_lo_sh[d, j] = T.Cast(bf, dhv - T.Cast(accum, hi))
                    T.sync_threads()
                    T.tcgen05_gemm(A_hi_sh, B_hi_sh, dks_tmem, transpose_B=True, clear_accum=(vb == 0), mbar=mbar_dks[0])
                    T.mbarrier_wait_parity(mbar_dks[0], p_dks)
                    p_dks = p_dks ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(A_hi_sh, B_lo_sh, dks_tmem, transpose_B=True, clear_accum=False, mbar=mbar_dks[0])
                        T.mbarrier_wait_parity(mbar_dks[0], p_dks)
                        p_dks = p_dks ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(A_lo_sh, B_hi_sh, dks_tmem, transpose_B=True, clear_accum=False, mbar=mbar_dks[0])
                        T.mbarrier_wait_parity(mbar_dks[0], p_dks)
                        p_dks = p_dks ^ 1
                        T.sync_threads()

                # Fold dqeg * eg directly into dq_a_f -> frees dqeg_tmem for reuse across all 4 pairwise levels!
                T.copy(dqeg_tmem, tmp_f)
                for i, d in T.Parallel(64, 64):
                    dq_a_f[i, d] = tmp_f[i, d] * T.exp2(T.min(gc_s[i, d], 0.0) * log2e)
                T.clear(dkb_p_f)
                T.clear(dk_ap_f)

                # 2. 4-level packed tcgen05 pairwise backward reductions (reuses dqeg_tmem; fused 3x fewer exp2s)
                # Level 1: 32x32 block (32:64, 0:32) around r32 = gc[32]
                for i, j in T.Parallel(64, 64):
                    src_r = 32 + (i % 32)
                    src_c = j % 32
                    dv = T.if_then_else(
                        j < 32,
                        T.if_then_else(
                            i < 32,
                            d_aqk[bx, hx, t_base + src_r, src_c],
                            d_pair[bx, hx, t_base + src_r, src_c],
                        ),
                        0.0,
                    )
                    hi = T.Cast(bf, dv)
                    A_hi_sh[i, j] = hi
                    if high_prec:
                        A_lo_sh[i, j] = T.Cast(bf, dv - T.Cast(accum, hi))
                for j, d in T.Parallel(64, 64):
                    if j < 32:
                        src_j = j % 32
                        b32 = T.exp2(T.min(gc_s[32, d] - gc_s[src_j, d], 0.0) * log2e)
                        kv = S0_sh[src_j, d] * b32
                        hi = T.Cast(bf, kv)
                        B_hi_sh[j, d] = hi
                        if high_prec:
                            B_lo_sh[j, d] = T.Cast(bf, kv - T.Cast(accum, hi))
                    else:
                        B_hi_sh[j, d] = T.Cast(bf, 0.0)
                        if high_prec:
                            B_lo_sh[j, d] = T.Cast(bf, 0.0)
                T.sync_threads()
                T.tcgen05_gemm(A_hi_sh, B_hi_sh, dqeg_tmem, clear_accum=True, mbar=mbar_dqeg[0])
                T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                p_dqeg = p_dqeg ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(A_hi_sh, B_lo_sh, dqeg_tmem, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_lo_sh, B_hi_sh, dqeg_tmem, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                T.copy(dqeg_tmem, tmp_f)
                for i, d in T.Parallel(64, 64):
                    S1_sh[i, d] = tmp_f[i, d]
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    if i >= 32:
                        a32 = T.exp2(T.min(gc_s[i, d] - gc_s[32, d], 0.0) * log2e)
                        dq_a_f[i, d] = dq_a_f[i, d] + S1_sh[i % 32, d] * a32
                        dkb_p_f[i, d] = dkb_p_f[i, d] + S1_sh[i, d] * a32
                # Branchless Level-1 GEMM-2 B packing (computes a32 ONCE for Q & K*beta -> 2x fewer exp2s!)
                for r, d in T.Parallel(32, 64):
                    src_r = 32 + r
                    a32 = T.exp2(T.min(gc_s[src_r, d] - gc_s[32, d], 0.0) * log2e)
                    qv = Q_hat[bx, hx, t_base + src_r, k_base + d] * a32
                    kv_b = S0_sh[src_r, d] * aux_f32_sh[0, src_r] * a32
                    qhi = T.Cast(bf, qv)
                    khi = T.Cast(bf, kv_b)
                    B_hi_sh[r, d] = qhi
                    B_hi_sh[32 + r, d] = khi
                    if high_prec:
                        B_lo_sh[r, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                        B_lo_sh[32 + r, d] = T.Cast(bf, kv_b - T.Cast(accum, khi))
                T.sync_threads()
                T.tcgen05_gemm(A_hi_sh, B_hi_sh, dqeg_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dqeg[0])
                T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                p_dqeg = p_dqeg ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(A_hi_sh, B_lo_sh, dqeg_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_lo_sh, B_hi_sh, dqeg_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                T.copy(dqeg_tmem, tmp_f)
                for i, d in T.Parallel(64, 64):
                    if i < 32:
                        b32 = T.exp2(T.min(gc_s[32, d] - gc_s[i, d], 0.0) * log2e)
                        dk_ap_f[i, d] = dk_ap_f[i, d] + tmp_f[i, d] * b32

                # Level 2: both 16x16 blocks (16:32, 0:16) and (48:64, 32:48)
                for i, j in T.Parallel(64, 64):
                    dv = T.if_then_else(
                        (i < 16) & (j < 16),
                        d_aqk[bx, hx, t_base + 16 + (i % 16), j % 16],
                        T.if_then_else(
                            (i >= 16) & (i < 32) & (j < 16),
                            d_pair[bx, hx, t_base + 16 + (i % 16), j % 16],
                            T.if_then_else(
                                (i >= 32) & (i < 48) & (j >= 16) & (j < 32),
                                d_aqk[bx, hx, t_base + 48 + (i % 16), 32 + (j % 16)],
                                T.if_then_else(
                                    (i >= 48) & (j >= 16) & (j < 32),
                                    d_pair[bx, hx, t_base + 48 + (i % 16), 32 + (j % 16)],
                                    0.0,
                                ),
                            ),
                        ),
                    )
                    hi = T.Cast(bf, dv)
                    A_hi_sh[i, j] = hi
                    if high_prec:
                        A_lo_sh[i, j] = T.Cast(bf, dv - T.Cast(accum, hi))
                for j, d in T.Parallel(64, 64):
                    if j < 32:
                        grp = (j % 32) // 16
                        ref_r = 16 + grp * 32
                        src_c = grp * 32 + (j % 16)
                        bfac = T.exp2(T.min(gc_s[ref_r, d] - gc_s[src_c, d], 0.0) * log2e)
                        kv = S0_sh[src_c, d] * bfac
                        hi = T.Cast(bf, kv)
                        B_hi_sh[j, d] = hi
                        if high_prec:
                            B_lo_sh[j, d] = T.Cast(bf, kv - T.Cast(accum, hi))
                    else:
                        B_hi_sh[j, d] = T.Cast(bf, 0.0)
                        if high_prec:
                            B_lo_sh[j, d] = T.Cast(bf, 0.0)
                T.sync_threads()
                T.tcgen05_gemm(A_hi_sh, B_hi_sh, dqeg_tmem, clear_accum=True, mbar=mbar_dqeg[0])
                T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                p_dqeg = p_dqeg ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(A_hi_sh, B_lo_sh, dqeg_tmem, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_lo_sh, B_hi_sh, dqeg_tmem, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                T.copy(dqeg_tmem, tmp_f)
                for i, d in T.Parallel(64, 64):
                    S1_sh[i, d] = tmp_f[i, d]
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    if (i >= 16) & (i < 32):
                        a1 = T.exp2(T.min(gc_s[i, d] - gc_s[16, d], 0.0) * log2e)
                        dq_a_f[i, d] = dq_a_f[i, d] + S1_sh[i % 16, d] * a1
                        dkb_p_f[i, d] = dkb_p_f[i, d] + S1_sh[i, d] * a1
                    if i >= 48:
                        a3 = T.exp2(T.min(gc_s[i, d] - gc_s[48, d], 0.0) * log2e)
                        dq_a_f[i, d] = dq_a_f[i, d] + S1_sh[32 + (i % 16), d] * a3
                        dkb_p_f[i, d] = dkb_p_f[i, d] + S1_sh[i, d] * a3
                # Branchless Level-2 GEMM-2 B packing (computes af ONCE for Q & K*beta -> 2x fewer exp2s!)
                for r, d in T.Parallel(32, 64):
                    grp = r // 16
                    ref_r = 16 + grp * 32
                    src_r = ref_r + (r % 16)
                    dst_q = grp * 32 + (r % 16)
                    dst_k = grp * 32 + 16 + (r % 16)
                    af = T.exp2(T.min(gc_s[src_r, d] - gc_s[ref_r, d], 0.0) * log2e)
                    qv = Q_hat[bx, hx, t_base + src_r, k_base + d] * af
                    kv_b = S0_sh[src_r, d] * aux_f32_sh[0, src_r] * af
                    qhi = T.Cast(bf, qv)
                    khi = T.Cast(bf, kv_b)
                    B_hi_sh[dst_q, d] = qhi
                    B_hi_sh[dst_k, d] = khi
                    if high_prec:
                        B_lo_sh[dst_q, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                        B_lo_sh[dst_k, d] = T.Cast(bf, kv_b - T.Cast(accum, khi))
                T.sync_threads()
                T.tcgen05_gemm(A_hi_sh, B_hi_sh, dqeg_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dqeg[0])
                T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                p_dqeg = p_dqeg ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(A_hi_sh, B_lo_sh, dqeg_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_lo_sh, B_hi_sh, dqeg_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                T.copy(dqeg_tmem, tmp_f)
                for j, d in T.Parallel(64, 64):
                    S1_sh[j, d] = tmp_f[j, d]
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    if i < 16:
                        b0 = T.exp2(T.min(gc_s[16, d] - gc_s[i, d], 0.0) * log2e)
                        dk_ap_f[i, d] = dk_ap_f[i, d] + S1_sh[i, d] * b0
                    if (i >= 32) & (i < 48):
                        b2 = T.exp2(T.min(gc_s[48, d] - gc_s[i, d], 0.0) * log2e)
                        dk_ap_f[i, d] = dk_ap_f[i, d] + S1_sh[16 + (i % 16), d] * b2

                # Level 3: 4x(8x8) off-diagonal blocks (100% SMEM reads from daqk_diag_s / dpair_diag_s / S0_sh)
                for i, j in T.Parallel(64, 64):
                    grp_r = i // 16
                    is_dp = (i % 16) >= 8
                    grp_c = (j % 32) // 8
                    in_blk = (j < 32) & (grp_r == grp_c)
                    src_r = grp_r * 16 + 8 + (i % 8)
                    loc_c = j % 8
                    dv = T.if_then_else(
                        in_blk,
                        T.if_then_else(is_dp, dpair_diag_s[src_r, loc_c], daqk_diag_s[src_r, loc_c]),
                        0.0,
                    )
                    hi = T.Cast(bf, dv)
                    A_hi_sh[i, j] = hi
                    if high_prec:
                        A_lo_sh[i, j] = T.Cast(bf, dv - T.Cast(accum, hi))
                for j, d in T.Parallel(64, 64):
                    if j < 32:
                        grp = (j % 32) // 8
                        ref_r = grp * 16 + 8
                        src_c = grp * 16 + (j % 8)
                        bfac = T.exp2(T.min(gc_s[ref_r, d] - gc_s[src_c, d], 0.0) * log2e)
                        kv = S0_sh[src_c, d] * bfac
                        hi = T.Cast(bf, kv)
                        B_hi_sh[j, d] = hi
                        if high_prec:
                            B_lo_sh[j, d] = T.Cast(bf, kv - T.Cast(accum, hi))
                    else:
                        B_hi_sh[j, d] = T.Cast(bf, 0.0)
                        if high_prec:
                            B_lo_sh[j, d] = T.Cast(bf, 0.0)
                T.sync_threads()
                T.tcgen05_gemm(A_hi_sh, B_hi_sh, dqeg_tmem, clear_accum=True, mbar=mbar_dqeg[0])
                T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                p_dqeg = p_dqeg ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(A_hi_sh, B_lo_sh, dqeg_tmem, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_lo_sh, B_hi_sh, dqeg_tmem, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                T.copy(dqeg_tmem, tmp_f)
                for i, d in T.Parallel(64, 64):
                    S1_sh[i, d] = tmp_f[i, d]
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    if (i % 16) >= 8:
                        grp = i // 16
                        ref_r = grp * 16 + 8
                        af = T.exp2(T.min(gc_s[i, d] - gc_s[ref_r, d], 0.0) * log2e)
                        dq_a_f[i, d] = dq_a_f[i, d] + S1_sh[grp * 16 + (i % 8), d] * af
                        dkb_p_f[i, d] = dkb_p_f[i, d] + S1_sh[i, d] * af
                # Branchless Level-3 GEMM-2 B packing (computes af ONCE for Q & K*beta -> 2x fewer exp2s!)
                for r, d in T.Parallel(32, 64):
                    grp = r // 8
                    ref_r = grp * 16 + 8
                    src_r = ref_r + (r % 8)
                    dst_q = grp * 16 + (r % 8)
                    dst_k = grp * 16 + 8 + (r % 8)
                    af = T.exp2(T.min(gc_s[src_r, d] - gc_s[ref_r, d], 0.0) * log2e)
                    qv = Q_hat[bx, hx, t_base + src_r, k_base + d] * af
                    kv_b = S0_sh[src_r, d] * aux_f32_sh[0, src_r] * af
                    qhi = T.Cast(bf, qv)
                    khi = T.Cast(bf, kv_b)
                    B_hi_sh[dst_q, d] = qhi
                    B_hi_sh[dst_k, d] = khi
                    if high_prec:
                        B_lo_sh[dst_q, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                        B_lo_sh[dst_k, d] = T.Cast(bf, kv_b - T.Cast(accum, khi))
                T.sync_threads()
                T.tcgen05_gemm(A_hi_sh, B_hi_sh, dqeg_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dqeg[0])
                T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                p_dqeg = p_dqeg ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(A_hi_sh, B_lo_sh, dqeg_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_lo_sh, B_hi_sh, dqeg_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                T.copy(dqeg_tmem, tmp_f)
                for j, d in T.Parallel(64, 64):
                    S1_sh[j, d] = tmp_f[j, d]
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    if (i % 16) < 8:
                        grp = i // 16
                        ref_r = grp * 16 + 8
                        bfac = T.exp2(T.min(gc_s[ref_r, d] - gc_s[i, d], 0.0) * log2e)
                        dk_ap_f[i, d] = dk_ap_f[i, d] + S1_sh[grp * 8 + (i % 8), d] * bfac

                # Level 4: 8x(4x4) off-diagonal blocks (100% SMEM reads from daqk_diag_s / dpair_diag_s / S0_sh)
                # Pure arithmetic masks avoid non-8-aligned uint1x8 predicates in T.if_then_else over SMEM loads.
                for i, j in T.Parallel(64, 64):
                    grp_r = i // 8
                    is_dp_f = T.Cast(accum, (i % 8) // 4)
                    diff_g = grp_r - (j // 4)
                    in_blk_f = T.Cast(accum, T.max(1 - diff_g * diff_g, 0))
                    src_r = grp_r * 8 + 4 + (i % 4)
                    loc_c = ((grp_r % 2) * 8) + (j % 4)
                    dv = (dpair_diag_s[src_r, loc_c] * is_dp_f + daqk_diag_s[src_r, loc_c] * (1.0 - is_dp_f)) * in_blk_f
                    hi = T.Cast(bf, dv)
                    A_hi_sh[i, j] = hi
                    if high_prec:
                        A_lo_sh[i, j] = T.Cast(bf, dv - T.Cast(accum, hi))
                for j, d in T.Parallel(64, 64):
                    if j < 32:
                        grp = (j % 32) // 4
                        ref_r = grp * 8 + 4
                        src_c = grp * 8 + (j % 4)
                        bfac = T.exp2(T.min(gc_s[ref_r, d] - gc_s[src_c, d], 0.0) * log2e)
                        kv = S0_sh[src_c, d] * bfac
                        hi = T.Cast(bf, kv)
                        B_hi_sh[j, d] = hi
                        if high_prec:
                            B_lo_sh[j, d] = T.Cast(bf, kv - T.Cast(accum, hi))
                    else:
                        B_hi_sh[j, d] = T.Cast(bf, 0.0)
                        if high_prec:
                            B_lo_sh[j, d] = T.Cast(bf, 0.0)
                T.sync_threads()
                T.tcgen05_gemm(A_hi_sh, B_hi_sh, dqeg_tmem, clear_accum=True, mbar=mbar_dqeg[0])
                T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                p_dqeg = p_dqeg ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(A_hi_sh, B_lo_sh, dqeg_tmem, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_lo_sh, B_hi_sh, dqeg_tmem, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                T.copy(dqeg_tmem, tmp_f)
                for i, d in T.Parallel(64, 64):
                    S1_sh[i, d] = tmp_f[i, d]
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    if (i % 8) >= 4:
                        grp = i // 8
                        ref_r = grp * 8 + 4
                        af = T.exp2(T.min(gc_s[i, d] - gc_s[ref_r, d], 0.0) * log2e)
                        dq_a_f[i, d] = dq_a_f[i, d] + S1_sh[grp * 8 + (i % 4), d] * af
                        dkb_p_f[i, d] = dkb_p_f[i, d] + S1_sh[i, d] * af
                # Branchless Level-4 GEMM-2 B packing (computes af ONCE for Q & K*beta -> 2x fewer exp2s!)
                for r, d in T.Parallel(32, 64):
                    grp = r // 4
                    ref_r = grp * 8 + 4
                    src_r = ref_r + (r % 4)
                    dst_q = grp * 8 + (r % 4)
                    dst_k = grp * 8 + 4 + (r % 4)
                    af = T.exp2(T.min(gc_s[src_r, d] - gc_s[ref_r, d], 0.0) * log2e)
                    qv = Q_hat[bx, hx, t_base + src_r, k_base + d] * af
                    kv_b = S0_sh[src_r, d] * aux_f32_sh[0, src_r] * af
                    qhi = T.Cast(bf, qv)
                    khi = T.Cast(bf, kv_b)
                    B_hi_sh[dst_q, d] = qhi
                    B_hi_sh[dst_k, d] = khi
                    if high_prec:
                        B_lo_sh[dst_q, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                        B_lo_sh[dst_k, d] = T.Cast(bf, kv_b - T.Cast(accum, khi))
                T.sync_threads()
                T.tcgen05_gemm(A_hi_sh, B_hi_sh, dqeg_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dqeg[0])
                T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                p_dqeg = p_dqeg ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(A_hi_sh, B_lo_sh, dqeg_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_lo_sh, B_hi_sh, dqeg_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                T.copy(dqeg_tmem, tmp_f)
                for j, d in T.Parallel(64, 64):
                    S1_sh[j, d] = tmp_f[j, d]
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    if (i % 8) < 4:
                        grp = i // 8
                        ref_r = grp * 8 + 4
                        bfac = T.exp2(T.min(gc_s[ref_r, d] - gc_s[i, d], 0.0) * log2e)
                        dk_ap_f[i, d] = dk_ap_f[i, d] + S1_sh[grp * 4 + (i % 4), d] * bfac
                T.sync_threads()

                # 3. Diagonal 4x4 triangles in FP32 (S0_sh holds resident K_hat; load Q_hat -> S1_sh)
                for i, d in T.Parallel(64, 64):
                    S1_sh[i, d] = Q_hat[bx, hx, t_base + i, k_base + d]
                T.sync_threads()

                # Diagonal j == i (exp(0) == 1.0 -> zero exp2 calls; d_pair is strictly lower)
                for i, d in T.Parallel(64, 64):
                    da_ii = daqk_diag_s[i, i % 16]
                    dq_a_f[i, d] = dq_a_f[i, d] + da_ii * S0_sh[i, d]
                    dk_ap_f[i, d] = dk_ap_f[i, d] + da_ii * S1_sh[i, d]

                # Warp-uniform 3-step off-diagonal 4x4 reduction (2.33x less scalar work than 8x8!)
                for off in T.serial(3):
                    for i, d in T.Parallel(64, 64):
                        blk4_base = (i // 4) * 4
                        blk16_off = ((i // 4) % 4) * 4
                        loc4 = i % 4
                        m4 = (loc4 + 1 + off) % 4
                        other = blk4_base + m4
                        diff = T.if_then_else(m4 < loc4, gc_s[i, d] - gc_s[other, d], gc_s[other, d] - gc_s[i, d])
                        e = T.exp2(T.min(diff, 0.0) * log2e)
                        if m4 < loc4:
                            k_e = S0_sh[other, d] * e
                            col16 = blk16_off + m4
                            dq_a_f[i, d] = dq_a_f[i, d] + daqk_diag_s[i, col16] * k_e
                            dkb_p_f[i, d] = dkb_p_f[i, d] + dpair_diag_s[i, col16] * k_e
                        else:
                            loc16 = i % 16
                            dk_ap_f[i, d] = (
                                dk_ap_f[i, d]
                                + (
                                    daqk_diag_s[other, loc16] * S1_sh[other, d]
                                    + dpair_diag_s[other, loc16] * S0_sh[other, d] * aux_f32_sh[0, other]
                                )
                                * e
                            )
                T.sync_threads()

                # 4. Combine dBeta first (tmp_f is free!), then drain dks_tmem -> dQ_pre, dK_pre, dgc (0 SMEM RMW!)
                for i, d in T.Parallel(64, 64):
                    eg = T.exp2(T.min(gc_s[i, d], 0.0) * log2e)
                    dkb_val = d_kbeg[bx, hx, t_base + i, k_base + d] * eg + dkb_p_f[i, d]
                    dkb_p_f[i, d] = dkb_val
                    tmp_f[i, d] = dkb_val * S0_sh[i, d]
                T.reduce_sum(tmp_f, row_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    dbeta_acc_f[i] = dbeta_acc_f[i] + row_f[i]

                T.copy(dks_tmem, tmp_f)
                for i, d in T.Parallel(64, 64):
                    kv = S0_sh[i, d]
                    qv = S1_sh[i, d]
                    eks = T.exp2(T.min(gc_s[63, d] - gc_s[i, d], 0.0) * log2e)
                    dks = tmp_f[i, d]
                    if use_seg:
                        dks = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], dks, 0.0)
                    dq_tot = dq_a_f[i, d]
                    dkb_val = dkb_p_f[i, d]
                    dkap = dk_ap_f[i, d]

                    dq_a_f[i, d] = dq_tot * scale
                    dk_ap_f[i, d] = dks * eks + dkap + dkb_val * aux_f32_sh[0, i]

                    kb_val = kv * aux_f32_sh[0, i]
                    dks_kv_eks = dks * kv * eks
                    dkb_p_f[i, d] = dks_kv_eks
                    tmp_f[i, d] = -dks_kv_eks + qv * dq_tot + kb_val * dkb_val - kv * dkap
                T.sync_threads()

                # Coalesced 128B global stores for dQ_pre and dK_pre
                for i, d in T.Parallel(64, 64):
                    S0_sh[i, d] = dq_a_f[i, d]
                    S1_sh[i, d] = dk_ap_f[i, d]
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    dQ_pre[bx, hx, t_base + i, k_base + d] = S0_sh[i, d]
                    dK_pre[bx, hx, t_base + i, k_base + d] = S1_sh[i, d]
                T.sync_threads()

                # Stage dgc -> S0_sh and (dks * kv * eks) -> S1_sh; branchless 2-thread/col reverse suffix sum
                for i, d in T.Parallel(64, 64):
                    S0_sh[i, d] = tmp_f[i, d]
                    S1_sh[i, d] = dkb_p_f[i, d]
                T.sync_threads()

                d_cs = tid % 64
                half_cs = tid // 64
                row_top = 31 + half_cs * 32
                suf_acc = 0.0
                ks_acc = 0.0
                for step in T.serial(32):
                    row = row_top - step
                    suf_acc = suf_acc + S0_sh[row, d_cs]
                    S0_sh[row, d_cs] = suf_acc
                    ks_acc = ks_acc + S1_sh[row, d_cs]
                aux_f32_sh[1 + half_cs, d_cs] = ks_acc
                T.sync_threads()

                extra = d_gl_state[bx, hx, cx, k_base + d_cs] + aux_f32_sh[1, d_cs] + aux_f32_sh[2, d_cs]
                s32_cs = S0_sh[32, d_cs]
                add_cs = extra + s32_cs * T.Cast(accum, 1 - half_cs)
                row_base = half_cs * 32
                for i_cs in T.serial(32):
                    row_cs = row_base + i_cs
                    val_cs = S0_sh[row_cs, d_cs] + add_cs
                    if l_aligned:
                        dDecay_out[bx, hx, t_base + row_cs, k_base + d_cs] = val_cs
                    else:
                        t_cs = t_base + row_cs
                        if t_cs < L:
                            is_live = aux_i32_sh[1, row_cs] != 0
                            dDecay_out[bx, hx, t_cs, k_base + d_cs] = T.if_then_else(is_live, val_cs, 0.0)
                T.sync_threads()

            if l_aligned:
                for i in T.Parallel(64):
                    dBeta_out[bx, hx, t_base + i] = dbeta_acc_f[i]
            else:
                for i in T.Parallel(64):
                    t = t_base + i
                    if t < L:
                        is_live = aux_i32_sh[1, i] != 0
                        dBeta_out[bx, hx, t] = T.if_then_else(is_live, dbeta_acc_f[i], 0.0)

    return kda_chunk_bwd_dqk_sm100_tmem
