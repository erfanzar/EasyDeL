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
    inter_dtype=None,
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
    inter_ts = _dtype_str(inter_dtype) if inter_dtype is not None else accum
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
        W: T.Tensor((B, H, S_pad, Kd), inter_ts),
        U: T.Tensor((B, H, S_pad, Vd), inter_ts),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        T_mat: T.Tensor((B, H, S_pad, BT), inter_ts),
        Attn_qk: T.Tensor((B, H, S_pad, BT), inter_ts),
        Q_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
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
                    Q_hat[bx, hx, t_base + i, k_base + d] = T.Cast(inter_ts, qv)
                    K_hat[bx, hx, t_base + i, k_base + d] = T.Cast(inter_ts, kv)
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
                            T.Cast(accum, Q_hat[bx, hx, t_base + src_r, k_base + d]) * a32,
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
                            T.Cast(accum, Q_hat[bx, hx, t_base + src_r, k_base + d]) * af,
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
                            T.Cast(accum, Q_hat[bx, hx, t_base + src_r, k_base + d]) * af,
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
                            diag_aqk_f[i, c] = (
                                diag_aqk_f[i, c] + T.Cast(accum, Q_hat[bx, hx, t_base + i, k_base + m]) * ke
                            )
                T.sync_threads()

            # 4. Assemble A_s (strict lower + same_run) and write Attn_qk (incl lower + same_run)
            for i, j in T.Parallel(BT, BT):
                A_s[i, j] = 0.0
                T_s[i, j] = T.if_then_else(i == j, 1.0, 0.0)
                Attn_qk[bx, hx, t_base + i, j] = T.Cast(inter_ts, 0.0)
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
                        Attn_qk[bx, hx, t_base + row, j] = T.Cast(inter_ts, vq)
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
                        Attn_qk[bx, hx, t_base + row, j] = T.Cast(inter_ts, vq)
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
                        Attn_qk[bx, hx, t_base + row, col] = T.Cast(inter_ts, vq)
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
                        Attn_qk[bx, hx, t_base + row, j] = T.Cast(inter_ts, vq)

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
                    Attn_qk[bx, hx, t_base + i, col] = T.Cast(inter_ts, vq)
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
                T_mat[bx, hx, t_base + i, j] = T.Cast(inter_ts, tv)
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
                        T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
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
                    W[bx, hx, t_base + i, k_base + d] = T.Cast(inter_ts, W_f[i, d])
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
                    U[bx, hx, t_base + i, v_base + d] = T.Cast(inter_ts, U_f[i, d])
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
    inter_dtype=None,
):
    """Stage 2: Per-channel inter-chunk state recurrence using Tensor-Core ``T.gemm``.

    Grid: ``T.Kernel(V // BV, H, B)`` (``BV = 32``).
    Writes ``Hf``, ``PrevH``, ``V_new_all``, and (when ``emit_post_h=True``)
    ``PostH`` (shape ``(B * NC_out, H, K, V)`` fp32; 4-byte placeholder when
    ``emit_post_h=False``).
    """
    bf = "bfloat16"
    accum = "float32"
    inter_ts = _dtype_str(inter_dtype) if inter_dtype is not None else accum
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
    lr_dtype = "int32" if use_seg else inter_ts
    post_shape = (B * NC_out, H, Kd, Vd) if emit_post_h else (1, 1, 1, 1)

    @T.prim_func
    def kda_chunk_state_recurrence(
        W: T.Tensor((B, H, S_pad, Kd), inter_ts),
        U: T.Tensor((B, H, S_pad, Vd), inter_ts),
        K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        H0: T.Tensor((B, H, Kd, Vd), accum),
        Hf: T.Tensor((B, H, Kd, Vd), accum),
        PrevH: T.Tensor((B, H, H_pad, Vd), inter_ts),
        V_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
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
                    PrevH[bx, hx, h_base + i, v_base + j] = T.Cast(inter_ts, hv)
                    hhi = T.Cast(bf, hv)
                    H_hi_sh[i, j] = hhi
                    if high_prec:
                        H_lo_sh[i, j] = T.Cast(bf, hv - T.Cast(accum, hhi))
                for i, d in T.Parallel(BT, Kd):
                    wv = T.Cast(accum, W[bx, hx, t_base + i, d])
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
                    vn = T.Cast(accum, U[bx, hx, t_base + i, v_base + j]) - vp
                    V_new_all[bx, hx, t_base + i, v_base + j] = T.Cast(inter_ts, vn)
                    vhi = T.Cast(bf, vn)
                    V_hi_sh[i, j] = vhi
                    if high_prec:
                        V_lo_sh[i, j] = T.Cast(bf, vn - T.Cast(accum, vhi))

                # Load K_dec = K_hat * exp(g_last - gc) * in_last into W_hi_sh / W_lo_sh
                for i, d in T.Parallel(BT, Kd):
                    val = T.Cast(accum, K_hat[bx, hx, t_base + i, d]) * T.exp(
                        T.min(g_last_s[d] - G_cs[bx, hx, t_base + i, d], 0.0)
                    )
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
    inter_dtype=None,
    threads: int = 128,
):
    """Stage 3: Parallel output ``O = ((Q_hat * exp(gc)) @ PrevH) * uses_state + Attn_qk @ V_new``."""
    bf = "bfloat16"
    accum = "float32"
    inter_ts = _dtype_str(inter_dtype) if inter_dtype is not None else accum
    B, H, L, Kd, Vd = batch, num_heads, seq_len, k_dim, v_dim
    BT = block_t
    NC = (L + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Kd
    BK = 32
    BV = 32
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else inter_ts

    @T.prim_func
    def kda_chunk_output(
        Q_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        Attn_qk: T.Tensor((B, H, S_pad, BT), inter_ts),
        PrevH: T.Tensor((B, H, H_pad, Vd), inter_ts),
        V_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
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
                av = T.Cast(accum, Attn_qk[bx, hx, t_base + i, j])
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
                        qv = T.Cast(accum, Q_hat[bx, hx, t_base + i, k_base + d]) * T.exp(
                            T.min(G_cs[bx, hx, t_base + i, k_base + d], 0.0)
                        )
                        qhi = T.Cast(bf, qv)
                        Q_hi_sh[i, d] = qhi
                        if high_prec:
                            Q_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                    for d, j in T.Parallel(BK, BV):
                        hv = T.Cast(accum, PrevH[bx, hx, h_base + k_base + d, v_base + j])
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
                    vv = T.Cast(accum, V_new_all[bx, hx, t_base + i, v_base + j])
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
    inter_dtype=None,
):
    """Backward Stage B1: Reverse chunk recurrence for ``dH`` and ``dV_new`` via Tensor-Core ``T.gemm``."""
    bf = "bfloat16"
    accum = "float32"
    inter_ts = _dtype_str(inter_dtype) if inter_dtype is not None else accum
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
    lr_dtype = "int32" if use_seg else inter_ts
    dpost_shape = (B * NC_out, H, Kd, Vd) if use_post_grad else (B, H, Kd, Vd)

    @T.prim_func
    def kda_chunk_bwd_dh(
        Q_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        W: T.Tensor((B, H, S_pad, Kd), inter_ts),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        Attn_qk: T.Tensor((B, H, S_pad, BT), inter_ts),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        dO: T.Tensor((B, H, L, Vd), inter_ts),
        dHf: T.Tensor((B, H, Kd, Vd), accum),
        dPostH: T.Tensor(dpost_shape, accum),
        dH_all: T.Tensor((B, H, H_pad, Vd), inter_ts),
        dV_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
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
                    dH_all[bx, hx, h_base + i, v_base + j] = T.Cast(inter_ts, dhv)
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
                    av = T.Cast(accum, Attn_qk[bx, hx, t_base + i, j])
                    ahi = T.Cast(bf, av)
                    AQK_hi_sh[i, j] = ahi
                    if high_prec:
                        AQK_lo_sh[i, j] = T.Cast(bf, av - T.Cast(accum, ahi))
                for i, j in T.Parallel(BT, BV):
                    t = t_base + i
                    dov = T.if_then_else(t < L, T.Cast(accum, dO[bx, hx, T.min(t, L - 1), v_base + j]), 0.0)
                    dohi = T.Cast(bf, dov)
                    V_hi_sh[i, j] = dohi
                    if high_prec:
                        V_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, dohi))
                T.sync_threads()

                # Load K_dec into M_hi_sh / M_lo_sh
                for i, d in T.Parallel(BT, Kd):
                    kv = T.Cast(accum, K_hat[bx, hx, t_base + i, d]) * T.exp(
                        T.min(g_last_s[d] - G_cs[bx, hx, t_base + i, d], 0.0)
                    )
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
                    dV_new_all[bx, hx, t_base + i, v_base + j] = T.Cast(inter_ts, dVn_frag[i, j])

                # dH = dH * exp(g_last)[:, None] * keep_state + Q_g^T @ d_ai + W^T @ d_vp
                for i, j in T.Parallel(Kd, BV):
                    dec = T.exp(T.min(g_last_s[i], 0.0))
                    if use_seg:
                        dec = T.if_then_else(lr_s[BT - 1] == 0, dec, 0.0)
                    dH_frag[i, j] = dH_frag[i, j] * dec
                for i, d in T.Parallel(BT, Kd):
                    qv = T.Cast(accum, Q_hat[bx, hx, t_base + i, d]) * T.exp(T.min(G_cs[bx, hx, t_base + i, d], 0.0))
                    qhi = T.Cast(bf, qv)
                    M_hi_sh[i, d] = qhi
                    if high_prec:
                        M_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                if use_seg:
                    for i, j in T.Parallel(BT, BV):
                        t = t_base + i
                        dov = T.if_then_else(
                            (t < L) & (lr_s[i] == 0), T.Cast(accum, dO[bx, hx, T.min(t, L - 1), v_base + j]), 0.0
                        )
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
                    wv = T.Cast(accum, W[bx, hx, t_base + i, d])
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
    inter_dtype=None,
    threads: int = 128,
):
    """Backward Stage B2a: Computes ``dV``, ``dBeta_v``, ``d_aqk``, ``d_pair``, ``d_kbeg``, ``d_gl_state``."""
    ts = _dtype_str(dtype)
    bf = "bfloat16"
    accum = "float32"
    inter_ts = _dtype_str(inter_dtype) if inter_dtype is not None else accum
    B, H, L, Kd, Vd = batch, num_heads, seq_len, k_dim, v_dim
    BT = block_t
    NC = (L + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Kd
    BK = 32
    BV = 32
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else inter_ts

    @T.prim_func
    def kda_chunk_bwd_intra(
        V: T.Tensor((B, H, L, Vd), ts),
        Beta: T.Tensor((B, H, L), accum),
        K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        T_mat: T.Tensor((B, H, S_pad, BT), inter_ts),
        PrevH: T.Tensor((B, H, H_pad, Vd), inter_ts),
        dH_all: T.Tensor((B, H, H_pad, Vd), inter_ts),
        V_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
        dV_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
        dO: T.Tensor((B, H, L, Vd), inter_ts),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        Valid: T.Tensor(lr_shape, lr_dtype),
        dV: T.Tensor((B, H, L, Vd), ts),
        dBeta_v: T.Tensor((B, H, S_pad), accum),
        d_aqk_out: T.Tensor((B, H, S_pad, BT), inter_ts),
        d_pair_out: T.Tensor((B, H, S_pad, BT), inter_ts),
        d_kbeg_out: T.Tensor((B, H, S_pad, Kd), inter_ts),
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
                tv = T.Cast(accum, T_mat[bx, hx, t_base + i, j])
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
                    dov = T.if_then_else(t < L, T.Cast(accum, dO[bx, hx, T.min(t, L - 1), v_base + j]), 0.0)
                    vnv = T.Cast(accum, V_new_all[bx, hx, t_base + i, v_base + j])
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
                d_aqk_out[bx, hx, t_base + i, j] = T.Cast(inter_ts, T.if_then_else(valid_pair, Mat1_f[i, j], 0.0))

            # 2. dV_beta = T^T @ dVn -> dV, dBeta_v; start dT = dVn @ V_beta^T
            T.clear(Mat1_f)
            for vb in T.serial(Vd // BV):
                v_base = vb * BV
                for i, j in T.Parallel(BT, BV):
                    t = t_base + i
                    is_live = val_s[i] != 0
                    vv = T.if_then_else(is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), v_base + j]), 0.0)
                    dvnv = T.Cast(accum, dV_new_all[bx, hx, t_base + i, v_base + j])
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
                        dvp = -T.Cast(accum, dV_new_all[bx, hx, t_base + i, v_base + j])
                        if use_seg:
                            dvp = T.if_then_else(lr_s[i] == 0, dvp, 0.0)
                        hi1 = T.Cast(bf, dvp)
                        V1_hi_sh[i, j] = hi1
                        if high_prec:
                            V1_lo_sh[i, j] = T.Cast(bf, dvp - T.Cast(accum, hi1))
                    for d, j in T.Parallel(BK, BV):
                        hv = T.Cast(accum, PrevH[bx, hx, h_base + k_base + d, v_base + j])
                        dhv = T.Cast(accum, dH_all[bx, hx, h_base + k_base + d, v_base + j])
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
                        T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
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
                    d_kbeg_out[bx, hx, t_base + i, k_base + d] = T.Cast(inter_ts, dKbeg_f[i, d])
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
                d_pair_out[bx, hx, t_base + i, j] = T.Cast(inter_ts, T.if_then_else(valid_pair, Mat1_f[i, j], 0.0))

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
    inter_dtype=None,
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
    inter_ts = _dtype_str(inter_dtype) if inter_dtype is not None else accum
    B, H, L, Kd, Vd = batch, num_heads, seq_len, k_dim, v_dim
    BT = block_t
    NC = (L + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Kd
    BK = 32
    BV = 32
    scale = 1.0 / math.sqrt(Kd)
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else inter_ts

    @T.prim_func
    def kda_chunk_bwd_dqk(
        Beta: T.Tensor((B, H, L), accum),
        Q_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        PrevH: T.Tensor((B, H, H_pad, Vd), inter_ts),
        dH_all: T.Tensor((B, H, H_pad, Vd), inter_ts),
        V_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
        dO: T.Tensor((B, H, L, Vd), inter_ts),
        dBeta_v: T.Tensor((B, H, S_pad), accum),
        d_aqk: T.Tensor((B, H, S_pad, BT), inter_ts),
        d_pair: T.Tensor((B, H, S_pad, BT), inter_ts),
        d_kbeg: T.Tensor((B, H, S_pad, Kd), inter_ts),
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
                daqk_diag_s[i, c] = T.Cast(accum, d_aqk[bx, hx, t_base + i, col])
                dpair_diag_s[i, c] = T.Cast(accum, d_pair[bx, hx, t_base + i, col])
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
                        dov = T.if_then_else(t < L, T.Cast(accum, dO[bx, hx, T.min(t, L - 1), v_base + j]), 0.0)
                        if use_seg:
                            dov = T.if_then_else(lr_s[i] == 0, dov, 0.0)
                        hi = T.Cast(bf, dov)
                        V_hi_sh[i, j] = hi
                        if high_prec:
                            V_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, hi))
                    for d, j in T.Parallel(BK, BV):
                        hv = T.Cast(accum, PrevH[bx, hx, h_base + k_base + d, v_base + j])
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
                        vnv = T.Cast(accum, V_new_all[bx, hx, t_base + i, v_base + j])
                        hi = T.Cast(bf, vnv)
                        V_hi_sh[i, j] = hi
                        if high_prec:
                            V_lo_sh[i, j] = T.Cast(bf, vnv - T.Cast(accum, hi))
                    for d, j in T.Parallel(BK, BV):
                        dhv = T.Cast(accum, dH_all[bx, hx, h_base + k_base + d, v_base + j])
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
                            T.Cast(accum, d_aqk[bx, hx, t_base + src_r, j]),
                            T.Cast(accum, d_pair[bx, hx, t_base + src_r, j]),
                        )
                        hi = T.Cast(bf, dv)
                        D_hi_sh[i, j] = hi
                        D_lo_sh[i, j] = T.Cast(bf, dv - T.Cast(accum, hi))
                    for j, d in T.Parallel(32, BK):
                        b32 = T.exp(T.min(gc_s[32, d] - gc_s[j, d], 0.0))
                        kv = T.Cast(accum, K_hat[bx, hx, t_base + j, k_base + d]) * b32
                        hi = T.Cast(bf, kv)
                        Kb_hi_sh[j, d] = hi
                        Kb_lo_sh[j, d] = T.Cast(bf, kv - T.Cast(accum, hi))
                    for i, d in T.Parallel(64, BK):
                        src_r = 32 + (i % 32)
                        a32 = T.exp(T.min(gc_s[src_r, d] - gc_s[32, d], 0.0))
                        qv = T.if_then_else(
                            i < 32,
                            T.Cast(accum, Q_hat[bx, hx, t_base + src_r, k_base + d]) * a32,
                            T.Cast(accum, K_hat[bx, hx, t_base + src_r, k_base + d]) * beta_s[src_r] * a32,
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
                            T.Cast(accum, d_aqk[bx, hx, t_base + 16 + (i % 16), j % 16]),
                            T.if_then_else(
                                (i >= 16) & (i < 32) & (j < 16),
                                T.Cast(accum, d_pair[bx, hx, t_base + 16 + (i % 16), j % 16]),
                                T.if_then_else(
                                    (i >= 32) & (i < 48) & (j >= 16),
                                    T.Cast(accum, d_aqk[bx, hx, t_base + 48 + (i % 16), 32 + (j % 16)]),
                                    T.if_then_else(
                                        (i >= 48) & (j >= 16),
                                        T.Cast(accum, d_pair[bx, hx, t_base + 48 + (i % 16), 32 + (j % 16)]),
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
                        kv = T.Cast(accum, K_hat[bx, hx, t_base + src_c, k_base + d]) * bfac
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
                            T.Cast(accum, K_hat[bx, hx, t_base + src_r, k_base + d]) * beta_s[src_r] * af,
                            T.Cast(accum, Q_hat[bx, hx, t_base + src_r, k_base + d]) * af,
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
                            T.Cast(accum, d_aqk[bx, hx, t_base + 16 + (i % 16), j % 16]),
                            T.if_then_else(
                                (i >= 16) & (j < 16),
                                T.Cast(accum, d_pair[bx, hx, t_base + 16 + (i % 16), j % 16]),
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
                        kv = T.Cast(accum, K_hat[bx, hx, t_base + src_c, k_base + d]) * bfac
                        hi = T.Cast(bf, kv)
                        Kb_hi_sh[j, d] = hi
                        Kb_lo_sh[j, d] = T.Cast(bf, kv - T.Cast(accum, hi))
                    for i, d in T.Parallel(32, BK):
                        is_kb = i >= 16
                        src_r = 16 + (i % 16)
                        a1 = T.exp(T.min(gc_s[src_r, d] - gc_s[16, d], 0.0))
                        qv = T.if_then_else(
                            is_kb,
                            T.Cast(accum, K_hat[bx, hx, t_base + src_r, k_base + d]) * beta_s[src_r] * a1,
                            T.Cast(accum, Q_hat[bx, hx, t_base + src_r, k_base + d]) * a1,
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
                    dgc_a_s[i, d] = T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
                    dgc_b_s[i, d] = T.Cast(accum, Q_hat[bx, hx, t_base + i, k_base + d])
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
                    dkbeg = T.Cast(accum, d_kbeg[bx, hx, t_base + i, k_base + d])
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
    inter_dtype=None,
    threads: int = 128,
):
    """Project FP32 ``dQ_pre, dK_pre`` through optional L2-norm backward and cast to ``dtype``."""
    ts = _dtype_str(dtype)
    accum = "float32"
    inter_ts = _dtype_str(inter_dtype) if inter_dtype is not None else accum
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
        Q_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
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
                        qn = T.Cast(accum, Q_hat[bx, hx, t_base + i, k_base + d]) * inv_scale
                        kn = T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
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
                            qn = T.Cast(accum, Q_hat[bx, hx, t_base + i, k_base + d]) * inv_scale
                            kn = T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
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
    if int(threads) not in (128, 256):
        raise ValueError(f"{kernel_name} requires threads in (128, 256), got {threads}.")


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
    inter_dtype=None,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Stage 1 (WY prep + 4-level packed pairwise decay).

    Uses dual uniform ``128x64`` TMEM accumulators (``C_tmem``, ``C34_tmem`` = 128 cols)
    with dedicated phase-tracked mbarriers and ``T.use_swizzle(panel_size=16)``:

    * 2-thread-per-column register prefix sum of ``Decay`` -> ``G_cs`` fused with
      ``Q_hat``/``K_hat`` load (2 syncs/kb instead of 8; 8x less SMEM traffic).
    * Fuses Level-1 ``(32:64, 0:32)`` + Level-2 ``2x(16x16)`` into ``C_tmem`` and
      Level-3 ``4x(8x8)`` + Level-4 ``8x(4x4)`` into ``C34_tmem`` via native
      ``128x64x64`` ``tcgen05.mma`` (sequential ``bf16x3`` passes on a single
      mbarrier per TMEM accumulator when ``high_prec=True``).
    * Overlaps 4-wide bank-conflict-free ``LDS.128`` packed ``4x4`` diagonals
      with ``C34_tmem`` ``tcgen05.mma``.
    * Zero-sync 64-thread column-independent ``16x16`` unit lower-triangular inverse
      + skewed-column transposes + overlapped ``W``/``U`` ``tcgen05.mma``.
    * Keeps every SMEM allocation an exact 1024-byte multiple (73 KiB ``l_aligned``
      ``high_prec=False`` -> 3 CTAs/SM / 97 KiB ``high_prec=True`` -> 2 CTAs/SM).
    """
    ts = _dtype_str(dtype)
    bf = "bfloat16"
    accum = "float32"
    inter_ts = _dtype_str(inter_dtype) if inter_dtype is not None else accum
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
    inter_is_bf = inter_ts == bf
    single_pass_qk = (not high_prec) and use_qk_l2norm and l_aligned and (ts == bf) and inter_is_bf and (Kd == 128)
    scale = 1.0 / math.sqrt(Kd)
    lr_shape = (B, S_pad) if use_seg else (B, H, L, Kd)
    lr_dtype = "int32" if use_seg else ts
    is_fast_bf = (not high_prec) and inter_is_bf

    if is_fast_bf:
        fast_threads = 256

        @T.prim_func
        def kda_chunk_wy_prep_sm100_tmem(
            Q: T.Tensor((B, H, L, Kd), ts),
            K: T.Tensor((B, H, L, Kd), ts),
            V: T.Tensor((B, H, L, Vd), ts),
            Beta: T.Tensor((B, H, L), accum),
            Decay: T.Tensor((B, H, L, Kd), accum),
            LocalRun: T.Tensor(lr_shape, lr_dtype),
            Valid: T.Tensor(lr_shape, lr_dtype),
            W: T.Tensor((B, H, S_pad, Kd), inter_ts),
            U: T.Tensor((B, H, S_pad, Vd), inter_ts),
            G_cs: T.Tensor((B, H, S_pad, Kd), accum),
            T_mat: T.Tensor((B, H, S_pad, BT), inter_ts),
            Attn_qk: T.Tensor((B, H, S_pad, BT), inter_ts),
            Q_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
            K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
            Q_inv: T.Tensor((B, H, S_pad), accum),
            K_inv: T.Tensor((B, H, S_pad), accum),
        ):
            with T.Kernel(NC, H, B, threads=fast_threads) as (cx, hx, bx):
                T.use_swizzle(panel_size=16)
                tid = T.get_thread_binding(0)
                t_base = cx * BT

                # 2D SMEM tiles FIRST (exact 1024B multiples; total 74 KiB aligned / 75 KiB unaligned -> 3 CTAs/SM!)
                L_hi_sh = T.alloc_shared((128, 64), bf)
                R_hi_sh = T.alloc_shared((64, 64), bf)
                S0_sh = T.alloc_shared((64, 64), accum)
                S1_sh = T.alloc_shared((64, 64), accum)
                S2_sh = T.alloc_shared((64, 64), accum)

                # Packed 1D aux LAST (3072B + optional 1024B):
                # aux_f32_sh: [0]=beta, [1]=q_inv, [2]=k_inv, [3..6]=cs_partials/red, [7]=g_mid, [8]=span_col
                aux_f32_sh = T.alloc_shared((12, 64), accum)
                if not l_aligned:
                    aux_i32_sh = T.alloc_shared((4, 64), "int32")

                # Dual uniform 128-row Blackwell TMEM accumulators (128 cols -> 4 CTAs/SM TMEM ceiling)
                # Dedicated per-stage mbarriers with static compile-time parity (zero cross-branch parity drift!).
                C_tmem = T.alloc_tmem((128, 64), accum)
                C34_tmem = T.alloc_tmem((128, 64), accum)
                mbar_r1_0 = T.alloc_barrier(1)
                if Kd == 128:
                    mbar_r1_1 = T.alloc_barrier(1)
                mbar_dy_c = T.alloc_barrier(1)
                mbar_dy_c34 = T.alloc_barrier(1)
                mbar_s5_0 = T.alloc_barrier(1)
                mbar_s5_1 = T.alloc_barrier(1)
                mbar_w = T.alloc_barrier(1)
                if Kd == 128:
                    if num_v128 >= 1:
                        mbar_u0 = T.alloc_barrier(1)
                    if num_v128 > 1:
                        mbar_u_rem = T.alloc_barrier(1)
                    if has_v64_tail:
                        mbar_u_tail = T.alloc_barrier(1)
                else:
                    if num_v128 >= 1:
                        mbar_u_vp = T.alloc_barrier(1)

                cs_acc = T.alloc_var(accum)
                inv_acc = T.alloc_var(accum)
                span0_v = T.alloc_var(accum)
                span1_v = T.alloc_var(accum)
                span0_v = 0.0
                span1_v = 0.0

                # Compact fragments at threads=256 (peak <= 34 regs/thr -> zero .local spills, 24 warps/SM!)
                C_local = T.alloc_fragment((128, 64), accum)
                dp_acc = T.alloc_var(accum)
                daq_acc = T.alloc_var(accum)
                M1_f = T.alloc_fragment((32, 16), accum)
                if use_qk_l2norm:
                    sq128_f = T.alloc_fragment((128, 64), accum)
                    row128_f = T.alloc_fragment((128,), accum)

                # 1. Load metadata & beta
                if tid < 64:
                    t = t_base + tid
                    if use_seg:
                        aux_i32_sh[0, tid] = LocalRun[bx, t]
                        live_i = Valid[bx, t]
                        aux_i32_sh[1, tid] = live_i
                        aux_f32_sh[0, tid] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
                    elif l_aligned:
                        aux_f32_sh[0, tid] = Beta[bx, hx, t]
                    else:
                        aux_i32_sh[0, tid] = 0
                        live_i = T.if_then_else(t < L, 1, 0)
                        aux_i32_sh[1, tid] = live_i
                        aux_f32_sh[0, tid] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
                T.sync_threads()

                # 2. Exact FP32 L2 norms of Q and K (single T.reduce_sum(128x64, dim=1) per tensor at 256 thr!)
                if use_qk_l2norm:
                    if Kd == 128:
                        if l_aligned:
                            for r, d in T.Parallel(128, 64):
                                qv = T.Cast(accum, Q[bx, hx, t_base + (r % 64), (r // 64) * 64 + d])
                                sq128_f[r, d] = qv * qv
                        else:
                            for r, d in T.Parallel(128, 64):
                                ri = r % 64
                                t = t_base + ri
                                is_live = aux_i32_sh[1, ri] != 0
                                qv = T.if_then_else(
                                    is_live, T.Cast(accum, Q[bx, hx, T.min(t, L - 1), (r // 64) * 64 + d]), 0.0
                                )
                                sq128_f[r, d] = qv * qv
                        T.reduce_sum(sq128_f, row128_f, dim=1, clear=True)
                        for r in T.Parallel(128):
                            aux_f32_sh[3 + r // 64, r % 64] = row128_f[r]
                        T.sync_threads()
                        if tid < 64:
                            if l_aligned:
                                qi = 1.0 / T.sqrt(aux_f32_sh[3, tid] + aux_f32_sh[4, tid] + 1e-6)
                            else:
                                qi = T.if_then_else(
                                    aux_i32_sh[1, tid] != 0,
                                    1.0 / T.sqrt(aux_f32_sh[3, tid] + aux_f32_sh[4, tid] + 1e-6),
                                    1.0,
                                )
                            aux_f32_sh[1, tid] = qi
                            Q_inv[bx, hx, t_base + tid] = qi
                        T.sync_threads()

                        if l_aligned:
                            for r, d in T.Parallel(128, 64):
                                kv = T.Cast(accum, K[bx, hx, t_base + (r % 64), (r // 64) * 64 + d])
                                sq128_f[r, d] = kv * kv
                        else:
                            for r, d in T.Parallel(128, 64):
                                ri = r % 64
                                t = t_base + ri
                                is_live = aux_i32_sh[1, ri] != 0
                                kv = T.if_then_else(
                                    is_live, T.Cast(accum, K[bx, hx, T.min(t, L - 1), (r // 64) * 64 + d]), 0.0
                                )
                                sq128_f[r, d] = kv * kv
                        T.reduce_sum(sq128_f, row128_f, dim=1, clear=True)
                        for r in T.Parallel(128):
                            aux_f32_sh[3 + r // 64, r % 64] = row128_f[r]
                        T.sync_threads()
                        if tid < 64:
                            if l_aligned:
                                ki = 1.0 / T.sqrt(aux_f32_sh[3, tid] + aux_f32_sh[4, tid] + 1e-6)
                            else:
                                ki = T.if_then_else(
                                    aux_i32_sh[1, tid] != 0,
                                    1.0 / T.sqrt(aux_f32_sh[3, tid] + aux_f32_sh[4, tid] + 1e-6),
                                    1.0,
                                )
                            aux_f32_sh[2, tid] = ki
                            K_inv[bx, hx, t_base + tid] = ki
                    else:
                        if l_aligned:
                            for r, d in T.Parallel(128, 64):
                                ri = r % 64
                                v0 = T.if_then_else(
                                    r < 64,
                                    T.Cast(accum, Q[bx, hx, t_base + ri, d]),
                                    T.Cast(accum, K[bx, hx, t_base + ri, d]),
                                )
                                sq128_f[r, d] = v0 * v0
                        else:
                            for r, d in T.Parallel(128, 64):
                                ri = r % 64
                                t = t_base + ri
                                is_live = aux_i32_sh[1, ri] != 0
                                v0 = T.if_then_else(
                                    is_live,
                                    T.if_then_else(
                                        r < 64,
                                        T.Cast(accum, Q[bx, hx, T.min(t, L - 1), d]),
                                        T.Cast(accum, K[bx, hx, T.min(t, L - 1), d]),
                                    ),
                                    0.0,
                                )
                                sq128_f[r, d] = v0 * v0
                        T.reduce_sum(sq128_f, row128_f, dim=1, clear=True)
                        for r in T.Parallel(128):
                            aux_f32_sh[3 + r // 64, r % 64] = row128_f[r]
                        T.sync_threads()
                        if tid < 64:
                            if l_aligned:
                                qi = 1.0 / T.sqrt(aux_f32_sh[3, tid] + 1e-6)
                                ki = 1.0 / T.sqrt(aux_f32_sh[4, tid] + 1e-6)
                            else:
                                is_live = aux_i32_sh[1, tid] != 0
                                qi = T.if_then_else(is_live, 1.0 / T.sqrt(aux_f32_sh[3, tid] + 1e-6), 1.0)
                                ki = T.if_then_else(is_live, 1.0 / T.sqrt(aux_f32_sh[4, tid] + 1e-6), 1.0)
                            aux_f32_sh[1, tid] = qi
                            aux_f32_sh[2, tid] = ki
                            Q_inv[bx, hx, t_base + tid] = qi
                            K_inv[bx, hx, t_base + tid] = ki
                else:
                    if tid < 64:
                        aux_f32_sh[1, tid] = 1.0
                        aux_f32_sh[2, tid] = 1.0
                        Q_inv[bx, hx, t_base + tid] = 1.0
                        K_inv[bx, hx, t_base + tid] = 1.0
                T.sync_threads()

                # 3. 4-thread-per-col 16-step G_cs prefix sum + Adaptive span<=100 Single-MMA Rank-1 Fast Path!
                d_cs = tid % 64
                q_cs = tid // 64
                row_base = q_cs * 16

                # --- kb = 0 ---
                if l_aligned:
                    T.copy(Decay[bx, hx, t_base : t_base + 64, 0:64], S0_sh)
                    T.sync_threads()
                else:
                    for i, d in T.Parallel(64, 64):
                        t = t_base + i
                        S0_sh[i, d] = T.if_then_else(aux_i32_sh[1, i] != 0, Decay[bx, hx, T.min(t, L - 1), d], 0.0)
                    T.sync_threads()
                cs_acc = 0.0
                for i_cs in T.serial(16):
                    row_cs = row_base + i_cs
                    cs_acc = cs_acc + S0_sh[row_cs, d_cs]
                    S0_sh[row_cs, d_cs] = cs_acc
                aux_f32_sh[3 + q_cs, d_cs] = cs_acc
                T.sync_threads()
                carry_cs0 = (
                    T.if_then_else(q_cs >= 1, aux_f32_sh[3, d_cs], 0.0)
                    + T.if_then_else(q_cs >= 2, aux_f32_sh[4, d_cs], 0.0)
                    + T.if_then_else(q_cs >= 3, aux_f32_sh[5, d_cs], 0.0)
                )
                for i_cs in T.serial(16):
                    row_cs = row_base + i_cs
                    S0_sh[row_cs, d_cs] = S0_sh[row_cs, d_cs] + carry_cs0
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    G_cs[bx, hx, t_base + i, d] = S0_sh[i, d]
                T.sync_threads()
                if tid < 64:
                    g_hi = S0_sh[0, tid]
                    g_lo = S0_sh[63, tid]
                    aux_f32_sh[7, tid] = 0.5 * (g_hi + g_lo)
                    aux_f32_sh[8, tid] = (g_hi - g_lo) * log2e
                T.sync_threads()
                if l_aligned:
                    for i, d in T.Parallel(64, 64):
                        qv = T.Cast(accum, Q[bx, hx, t_base + i, d]) * aux_f32_sh[1, i] * scale
                        kv = T.Cast(accum, K[bx, hx, t_base + i, d]) * aux_f32_sh[2, i]
                        Q_hat[bx, hx, t_base + i, d] = T.Cast(inter_ts, qv)
                        K_hat[bx, hx, t_base + i, d] = T.Cast(inter_ts, kv)
                        S1_sh[i, d] = qv
                        S2_sh[i, d] = kv
                else:
                    for i, d in T.Parallel(64, 64):
                        t = t_base + i
                        is_live = aux_i32_sh[1, i] != 0
                        qv = T.if_then_else(
                            is_live, T.Cast(accum, Q[bx, hx, T.min(t, L - 1), d]) * aux_f32_sh[1, i] * scale, 0.0
                        )
                        kv = T.if_then_else(
                            is_live, T.Cast(accum, K[bx, hx, T.min(t, L - 1), d]) * aux_f32_sh[2, i], 0.0
                        )
                        Q_hat[bx, hx, t_base + i, d] = T.Cast(inter_ts, qv)
                        K_hat[bx, hx, t_base + i, d] = T.Cast(inter_ts, kv)
                        S1_sh[i, d] = qv
                        S2_sh[i, d] = kv
                T.sync_threads()

                span0_v = 0.0
                for di in T.serial(64):
                    span0_v = T.max(span0_v, aux_f32_sh[8, di])
                use_r1_0 = T.if_then_else(span0_v <= 100.0, 1, 0)
                for _r1 in T.serial(use_r1_0):
                    for i, d in T.Parallel(64, 64):
                        ep = T.exp2((S0_sh[i, d] - aux_f32_sh[7, d]) * log2e)
                        en = 1.0 / ep
                        L_hi_sh[i, d] = T.Cast(bf, S2_sh[i, d] * aux_f32_sh[0, i] * ep)
                        L_hi_sh[64 + i, d] = T.Cast(bf, S1_sh[i, d] * ep)
                        R_hi_sh[i, d] = T.Cast(bf, S2_sh[i, d] * en)
                    T.sync_threads()
                    T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_r1_0[0])
                    T.mbarrier_wait_parity(mbar_r1_0[0], 0)
                    T.sync_threads()

                if Kd == 128:
                    # --- kb = 1 ---
                    if l_aligned:
                        T.copy(Decay[bx, hx, t_base : t_base + 64, 64:128], S0_sh)
                        T.sync_threads()
                    else:
                        for i, d in T.Parallel(64, 64):
                            t = t_base + i
                            S0_sh[i, d] = T.if_then_else(
                                aux_i32_sh[1, i] != 0, Decay[bx, hx, T.min(t, L - 1), 64 + d], 0.0
                            )
                        T.sync_threads()
                    cs_acc = 0.0
                    for i_cs in T.serial(16):
                        row_cs = row_base + i_cs
                        cs_acc = cs_acc + S0_sh[row_cs, d_cs]
                        S0_sh[row_cs, d_cs] = cs_acc
                    aux_f32_sh[3 + q_cs, d_cs] = cs_acc
                    T.sync_threads()
                    carry_cs1 = (
                        T.if_then_else(q_cs >= 1, aux_f32_sh[3, d_cs], 0.0)
                        + T.if_then_else(q_cs >= 2, aux_f32_sh[4, d_cs], 0.0)
                        + T.if_then_else(q_cs >= 3, aux_f32_sh[5, d_cs], 0.0)
                    )
                    for i_cs in T.serial(16):
                        row_cs = row_base + i_cs
                        S0_sh[row_cs, d_cs] = S0_sh[row_cs, d_cs] + carry_cs1
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        G_cs[bx, hx, t_base + i, 64 + d] = S0_sh[i, d]
                    T.sync_threads()
                    if tid < 64:
                        g_hi = S0_sh[0, tid]
                        g_lo = S0_sh[63, tid]
                        aux_f32_sh[7, tid] = 0.5 * (g_hi + g_lo)
                        aux_f32_sh[8, tid] = (g_hi - g_lo) * log2e
                    T.sync_threads()
                    if l_aligned:
                        for i, d in T.Parallel(64, 64):
                            qv = T.Cast(accum, Q[bx, hx, t_base + i, 64 + d]) * aux_f32_sh[1, i] * scale
                            kv = T.Cast(accum, K[bx, hx, t_base + i, 64 + d]) * aux_f32_sh[2, i]
                            Q_hat[bx, hx, t_base + i, 64 + d] = T.Cast(inter_ts, qv)
                            K_hat[bx, hx, t_base + i, 64 + d] = T.Cast(inter_ts, kv)
                            S1_sh[i, d] = qv
                            S2_sh[i, d] = kv
                    else:
                        for i, d in T.Parallel(64, 64):
                            t = t_base + i
                            is_live = aux_i32_sh[1, i] != 0
                            qv = T.if_then_else(
                                is_live,
                                T.Cast(accum, Q[bx, hx, T.min(t, L - 1), 64 + d]) * aux_f32_sh[1, i] * scale,
                                0.0,
                            )
                            kv = T.if_then_else(
                                is_live,
                                T.Cast(accum, K[bx, hx, T.min(t, L - 1), 64 + d]) * aux_f32_sh[2, i],
                                0.0,
                            )
                            Q_hat[bx, hx, t_base + i, 64 + d] = T.Cast(inter_ts, qv)
                            K_hat[bx, hx, t_base + i, 64 + d] = T.Cast(inter_ts, kv)
                            S1_sh[i, d] = qv
                            S2_sh[i, d] = kv
                    T.sync_threads()

                    span1_v = 0.0
                    for di in T.serial(64):
                        span1_v = T.max(span1_v, aux_f32_sh[8, di])
                    use_r1_all = T.if_then_else((span0_v <= 100.0) & (span1_v <= 100.0), 1, 0)
                    for _r1 in T.serial(use_r1_all):
                        for i, d in T.Parallel(64, 64):
                            ep = T.exp2((S0_sh[i, d] - aux_f32_sh[7, d]) * log2e)
                            en = 1.0 / ep
                            L_hi_sh[i, d] = T.Cast(bf, S2_sh[i, d] * aux_f32_sh[0, i] * ep)
                            L_hi_sh[64 + i, d] = T.Cast(bf, S1_sh[i, d] * ep)
                            R_hi_sh[i, d] = T.Cast(bf, S2_sh[i, d] * en)
                        T.sync_threads()
                        T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_r1_1[0])
                        T.mbarrier_wait_parity(mbar_r1_1[0], 0)
                        T.sync_threads()
                else:
                    use_r1_all = use_r1_0

                # 4a. Fast Rank-1 drain (99.99% of chunks): pure reg->SMEM drain, then unconditional 64x64 mask!
                for _r1 in T.serial(use_r1_all):
                    T.copy(C_tmem, C_local)
                    for i, j in T.Parallel(128, 64):
                        if i < 64:
                            S2_sh[i % 64, j] = C_local[i, j]
                        else:
                            S1_sh[i % 64, j] = C_local[i, j]
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        va0 = T.if_then_else(i > j, S2_sh[i, j], 0.0)
                        vq0 = T.if_then_else(i >= j, S1_sh[i, j], 0.0)
                        if use_seg:
                            same = aux_i32_sh[0, i] == aux_i32_sh[0, j]
                            S0_sh[i, j] = T.if_then_else(same, va0, 0.0)
                            R_hi_sh[i, j] = T.Cast(bf, T.if_then_else(same, vq0, 0.0))
                        else:
                            S0_sh[i, j] = va0
                            R_hi_sh[i, j] = T.Cast(bf, vq0)
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        S1_sh[i, j] = T.if_then_else(i == j, 1.0, 0.0)
                    T.sync_threads()

                # 4b. Rare extreme-decay fallback (span > 100.0): exact 4-level dyadic + 4x4 diagonal!
                for _dy in T.serial(1 - use_r1_all):
                    dp_acc = 0.0
                    daq_acc = 0.0
                    for kb in T.serial(num_kb):
                        k_base = kb * 64
                        for i, d in T.Parallel(64, 64):
                            S0_sh[i, d] = G_cs[bx, hx, t_base + i, k_base + d]
                            S1_sh[i, d] = T.Cast(accum, Q_hat[bx, hx, t_base + i, k_base + d])
                            S2_sh[i, d] = T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
                        T.sync_threads()

                        # Disjoint Level 1 (rows 0..63) and Level 2 (rows 64..127) -> provably injective, 0 data race!
                        for r, d in T.Parallel(32, 64):
                            src_r1 = 32 + r
                            af1 = T.exp2(T.min(S0_sh[src_r1, d] - S0_sh[32, d], 0.0) * log2e)
                            L_hi_sh[r, d] = T.Cast(bf, S2_sh[src_r1, d] * aux_f32_sh[0, src_r1] * af1)
                            L_hi_sh[32 + r, d] = T.Cast(bf, S1_sh[src_r1, d] * af1)
                            bf1 = T.exp2(T.min(S0_sh[32, d] - S0_sh[r, d], 0.0) * log2e)
                            R_hi_sh[r, d] = T.Cast(bf, S2_sh[r, d] * bf1)
                        for r, d in T.Parallel(32, 64):
                            g2 = r // 16
                            loc2 = r % 16
                            ref_r2 = 16 + g2 * 32
                            src_r2 = ref_r2 + loc2
                            src_c2 = g2 * 32 + loc2
                            af2 = T.exp2(T.min(S0_sh[src_r2, d] - S0_sh[ref_r2, d], 0.0) * log2e)
                            L_hi_sh[64 + g2 * 32 + loc2, d] = T.Cast(bf, S2_sh[src_r2, d] * aux_f32_sh[0, src_r2] * af2)
                            L_hi_sh[80 + g2 * 32 + loc2, d] = T.Cast(bf, S1_sh[src_r2, d] * af2)
                            bf2 = T.exp2(T.min(S0_sh[ref_r2, d] - S0_sh[src_c2, d], 0.0) * log2e)
                            R_hi_sh[32 + r, d] = T.Cast(bf, S2_sh[src_c2, d] * bf2)
                        T.sync_threads()
                        T.tcgen05_gemm(
                            L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=(kb == 0), mbar=mbar_dy_c[0]
                        )
                        T.mbarrier_wait_parity(mbar_dy_c[0], kb % 2)
                        T.sync_threads()

                        # Disjoint Level 3 (rows 0..63) and Level 4 (rows 64..127) -> provably injective, 0 data race!
                        for r, d in T.Parallel(32, 64):
                            g3 = r // 8
                            loc3 = r % 8
                            ref_r3 = g3 * 16 + 8
                            src_r3 = ref_r3 + loc3
                            src_c3 = g3 * 16 + loc3
                            af3 = T.exp2(T.min(S0_sh[src_r3, d] - S0_sh[ref_r3, d], 0.0) * log2e)
                            L_hi_sh[g3 * 16 + loc3, d] = T.Cast(bf, S2_sh[src_r3, d] * aux_f32_sh[0, src_r3] * af3)
                            L_hi_sh[g3 * 16 + 8 + loc3, d] = T.Cast(bf, S1_sh[src_r3, d] * af3)
                            bf3 = T.exp2(T.min(S0_sh[ref_r3, d] - S0_sh[src_c3, d], 0.0) * log2e)
                            R_hi_sh[r, d] = T.Cast(bf, S2_sh[src_c3, d] * bf3)
                        for r, d in T.Parallel(32, 64):
                            g4 = r // 4
                            loc4 = r % 4
                            ref_r4 = g4 * 8 + 4
                            src_r4 = ref_r4 + loc4
                            src_c4 = g4 * 8 + loc4
                            af4 = T.exp2(T.min(S0_sh[src_r4, d] - S0_sh[ref_r4, d], 0.0) * log2e)
                            L_hi_sh[64 + g4 * 8 + loc4, d] = T.Cast(bf, S2_sh[src_r4, d] * aux_f32_sh[0, src_r4] * af4)
                            L_hi_sh[64 + g4 * 8 + 4 + loc4, d] = T.Cast(bf, S1_sh[src_r4, d] * af4)
                            bf4 = T.exp2(T.min(S0_sh[ref_r4, d] - S0_sh[src_c4, d], 0.0) * log2e)
                            R_hi_sh[32 + r, d] = T.Cast(bf, S2_sh[src_c4, d] * bf4)
                        T.sync_threads()
                        T.tcgen05_gemm(
                            L_hi_sh, R_hi_sh, C34_tmem, transpose_B=True, clear_accum=(kb == 0), mbar=mbar_dy_c34[0]
                        )
                        T.mbarrier_wait_parity(mbar_dy_c34[0], kb % 2)
                        T.sync_threads()

                        for m4 in T.serial(16):
                            if tid < 128:
                                c0 = ((m4 + tid) % 16) * 4
                                if tid < 96:
                                    g = T.min(tid // 6, 15)
                                    q = tid % 6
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
                                    dp_acc = (
                                        dp_acc
                                        + (
                                            S2_sh[ri, c0] * ke0
                                            + S2_sh[ri, c0 + 1] * ke1
                                            + S2_sh[ri, c0 + 2] * ke2
                                            + S2_sh[ri, c0 + 3] * ke3
                                        )
                                        * beta_ri
                                    )
                                    daq_acc = (
                                        daq_acc
                                        + S1_sh[ri, c0] * ke0
                                        + S1_sh[ri, c0 + 1] * ke1
                                        + S1_sh[ri, c0 + 2] * ke2
                                        + S1_sh[ri, c0 + 3] * ke3
                                    )
                                else:
                                    d0 = tid % 32
                                    dp_acc = (
                                        dp_acc
                                        + S1_sh[d0, c0] * S2_sh[d0, c0]
                                        + S1_sh[d0, c0 + 1] * S2_sh[d0, c0 + 1]
                                        + S1_sh[d0, c0 + 2] * S2_sh[d0, c0 + 2]
                                        + S1_sh[d0, c0 + 3] * S2_sh[d0, c0 + 3]
                                    )
                                    daq_acc = (
                                        daq_acc
                                        + S1_sh[d0 + 32, c0] * S2_sh[d0 + 32, c0]
                                        + S1_sh[d0 + 32, c0 + 1] * S2_sh[d0 + 32, c0 + 1]
                                        + S1_sh[d0 + 32, c0 + 2] * S2_sh[d0 + 32, c0 + 2]
                                        + S1_sh[d0 + 32, c0 + 3] * S2_sh[d0 + 32, c0 + 3]
                                    )
                        T.sync_threads()

                    # Unpack unmasked A -> S1_sh and Attn_qk -> S2_sh via S0_sh bounce tile (0 data-race warnings!)
                    for i, j in T.Parallel(64, 64):
                        S1_sh[i, j] = 0.0
                        S2_sh[i, j] = 0.0
                    T.sync_threads()
                    T.copy(C_tmem, C_local)
                    for i, j in T.Parallel(128, 64):
                        if i < 64:
                            S0_sh[i % 64, j] = C_local[i, j]
                    T.sync_threads()
                    for r, c in T.Parallel(32, 32):
                        S1_sh[32 + r, c] = S0_sh[r, c]
                        S2_sh[32 + r, c] = S0_sh[32 + r, c]
                    T.sync_threads()
                    for i, j in T.Parallel(128, 64):
                        if i >= 64:
                            S0_sh[i % 64, j] = C_local[i, j]
                    T.sync_threads()
                    for r, c in T.Parallel(16, 16):
                        S1_sh[16 + r, c] = S0_sh[r, 32 + c]
                        S2_sh[16 + r, c] = S0_sh[16 + r, 32 + c]
                        S1_sh[48 + r, 32 + c] = S0_sh[32 + r, 48 + c]
                        S2_sh[48 + r, 32 + c] = S0_sh[48 + r, 48 + c]
                    T.sync_threads()
                    T.copy(C34_tmem, C_local)
                    for i, j in T.Parallel(128, 64):
                        if i < 64:
                            S0_sh[i % 64, j] = C_local[i, j]
                    T.sync_threads()
                    g3_u = tid // 64
                    r3_u = (tid // 8) % 8
                    c3_u = tid % 8
                    S1_sh[g3_u * 16 + 8 + r3_u, g3_u * 16 + c3_u] = S0_sh[g3_u * 16 + r3_u, g3_u * 8 + c3_u]
                    S2_sh[g3_u * 16 + 8 + r3_u, g3_u * 16 + c3_u] = S0_sh[g3_u * 16 + 8 + r3_u, g3_u * 8 + c3_u]
                    T.sync_threads()
                    for i, j in T.Parallel(128, 64):
                        if i >= 64:
                            S0_sh[i % 64, j] = C_local[i, j]
                    T.sync_threads()
                    if tid < 128:
                        g4_u = tid // 16
                        r4_u = (tid // 4) % 4
                        c4_u = tid % 4
                        S1_sh[g4_u * 8 + 4 + r4_u, g4_u * 8 + c4_u] = S0_sh[g4_u * 8 + r4_u, 32 + g4_u * 4 + c4_u]
                        S2_sh[g4_u * 8 + 4 + r4_u, g4_u * 8 + c4_u] = S0_sh[g4_u * 8 + 4 + r4_u, 32 + g4_u * 4 + c4_u]
                    T.sync_threads()
                    if tid < 128:
                        if tid < 96:
                            g = T.min(tid // 6, 15)
                            q = tid % 6
                            r = T.if_then_else(q == 0, 1, T.if_then_else(q < 3, 2, 3))
                            c = T.if_then_else(q < 3, T.if_then_else(q == 2, 1, 0), T.max(q - 3, 0))
                            ri = (g * 4 + r) % 64
                            cj = (g * 4 + c) % 64
                            S1_sh[ri, cj] = dp_acc
                            S2_sh[ri, cj] = daq_acc
                        else:
                            d0 = tid % 32
                            S2_sh[d0, d0] = dp_acc
                            S2_sh[d0 + 32, d0 + 32] = daq_acc
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        va0 = S1_sh[i, j]
                        vq0 = S2_sh[i, j]
                        if use_seg:
                            same = aux_i32_sh[0, i] == aux_i32_sh[0, j]
                            S0_sh[i, j] = T.if_then_else(same, va0, 0.0)
                            R_hi_sh[i, j] = T.Cast(bf, T.if_then_else(same, vq0, 0.0))
                        else:
                            S0_sh[i, j] = va0
                            R_hi_sh[i, j] = T.Cast(bf, vq0)
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        S1_sh[i, j] = T.if_then_else(i == j, 1.0, 0.0)
                    T.sync_threads()

                # Single unconditional top-level TMA store of Attn_qk (outside _r1/_dy!)
                T.copy(R_hi_sh, Attn_qk[bx, hx, t_base : t_base + 64, 0:64])
                T.sync_threads()

                # 5. (I + A)^{-1} hierarchical inversion at threads=256 (0 outer loop on 8->16, 2 regs/thr on 16->32!)
                if tid < 16:
                    r0 = tid * 4
                    l10 = S0_sh[r0 + 1, r0]
                    l20 = S0_sh[r0 + 2, r0]
                    l21 = S0_sh[r0 + 2, r0 + 1]
                    l30 = S0_sh[r0 + 3, r0]
                    l31 = S0_sh[r0 + 3, r0 + 1]
                    l32 = S0_sh[r0 + 3, r0 + 2]
                    t10 = -l10
                    t21 = -l21
                    t32 = -l32
                    t20 = -l20 - l21 * t10
                    t31 = -l31 - l32 * t21
                    t30 = -l30 - l31 * t10 - l32 * t20
                    S1_sh[r0 + 1, r0] = t10
                    S1_sh[r0 + 2, r0] = t20
                    S1_sh[r0 + 2, r0 + 1] = t21
                    S1_sh[r0 + 3, r0] = t30
                    S1_sh[r0 + 3, r0 + 1] = t31
                    S1_sh[r0 + 3, r0 + 2] = t32
                T.sync_threads()

                if tid < 128:
                    b8 = tid // 16
                    r4 = (tid // 4) % 4
                    c4 = tid % 4
                    base8 = b8 * 8
                    S2_sh[b8 * 4 + r4, c4] = (
                        S0_sh[base8 + 4 + r4, base8] * S1_sh[base8, base8 + c4]
                        + S0_sh[base8 + 4 + r4, base8 + 1] * S1_sh[base8 + 1, base8 + c4]
                        + S0_sh[base8 + 4 + r4, base8 + 2] * S1_sh[base8 + 2, base8 + c4]
                        + S0_sh[base8 + 4 + r4, base8 + 3] * S1_sh[base8 + 3, base8 + c4]
                    )
                T.sync_threads()
                if tid < 128:
                    b8 = tid // 16
                    r4 = (tid // 4) % 4
                    c4 = tid % 4
                    base8 = b8 * 8
                    S1_sh[base8 + 4 + r4, base8 + c4] = -(
                        S1_sh[base8 + 4 + r4, base8 + 4] * S2_sh[b8 * 4, c4]
                        + S1_sh[base8 + 4 + r4, base8 + 5] * S2_sh[b8 * 4 + 1, c4]
                        + S1_sh[base8 + 4 + r4, base8 + 6] * S2_sh[b8 * 4 + 2, c4]
                        + S1_sh[base8 + 4 + r4, base8 + 7] * S2_sh[b8 * 4 + 3, c4]
                    )
                T.sync_threads()

                # 8->16 merge: ALL 256 threads active (1 element per thread, zero outer loop!)
                b16 = tid // 64
                r8 = (tid // 8) % 8
                c8 = tid % 8
                base16 = b16 * 16
                inv_acc = 0.0
                for m8 in T.serial(8):
                    inv_acc = inv_acc + S0_sh[base16 + 8 + r8, base16 + m8] * S1_sh[base16 + m8, base16 + c8]
                S2_sh[b16 * 8 + r8, c8] = inv_acc
                T.sync_threads()
                inv_acc = 0.0
                for m8 in T.serial(8):
                    inv_acc = inv_acc - S1_sh[base16 + 8 + r8, base16 + 8 + m8] * S2_sh[b16 * 8 + m8, c8]
                S1_sh[base16 + 8 + r8, base16 + c8] = inv_acc
                T.sync_threads()

                # 16->32 merge in exact FP32 M1_f (2 regs/thr at 256 threads!)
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

                # 32->64 merge via TWO single-MMA bf16x3 (15-bit) 128x64x64 tcgen05_gemms!
                for i, k in T.Parallel(128, 64):
                    L_hi_sh[i, k] = T.Cast(bf, 0.0)
                for j, k in T.Parallel(64, 64):
                    R_hi_sh[j, k] = T.Cast(bf, 0.0)
                T.sync_threads()
                for r, c in T.Parallel(32, 32):
                    av = S0_sh[32 + r, c]
                    ahi = T.Cast(bf, av)
                    L_hi_sh[r, c] = ahi
                    L_hi_sh[r, 32 + c] = T.Cast(bf, av - T.Cast(accum, ahi))
                    tv = S1_sh[c, r]
                    thi = T.Cast(bf, tv)
                    R_hi_sh[r, c] = thi
                    R_hi_sh[r, 32 + c] = thi
                    R_hi_sh[32 + r, c] = T.Cast(bf, tv - T.Cast(accum, thi))
                    R_hi_sh[32 + r, 32 + c] = T.Cast(bf, 0.0)
                T.sync_threads()
                T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s5_0[0])
                T.mbarrier_wait_parity(mbar_s5_0[0], 0)
                T.sync_threads()
                T.copy(C_tmem, C_local)
                for i, j in T.Parallel(128, 64):
                    if i < 64:
                        S2_sh[i % 64, j] = C_local[i, j]
                T.sync_threads()
                for r, c in T.Parallel(32, 32):
                    tv = -S1_sh[32 + r, 32 + c]
                    thi = T.Cast(bf, tv)
                    L_hi_sh[r, c] = thi
                    L_hi_sh[r, 32 + c] = T.Cast(bf, tv - T.Cast(accum, thi))
                    mv = S2_sh[c, r] + S2_sh[c, 32 + r]
                    mhi = T.Cast(bf, mv)
                    R_hi_sh[r, c] = mhi
                    R_hi_sh[r, 32 + c] = mhi
                    R_hi_sh[32 + r, c] = T.Cast(bf, mv - T.Cast(accum, mhi))
                T.sync_threads()
                T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s5_1[0])
                T.mbarrier_wait_parity(mbar_s5_1[0], 0)
                T.sync_threads()
                T.copy(C_tmem, C_local)
                for i, j in T.Parallel(128, 64):
                    if i < 64:
                        S2_sh[i % 64, j] = C_local[i, j]
                T.sync_threads()
                for r, c in T.Parallel(32, 32):
                    S1_sh[32 + r, c] = S2_sh[r, c] + S2_sh[r, 32 + c]
                T.sync_threads()

                # TMA store T_mat and keep T in R_hi_sh for W / U!
                for i, j in T.Parallel(64, 64):
                    R_hi_sh[i, j] = T.Cast(bf, S1_sh[i, j])
                T.sync_threads()
                T.copy(R_hi_sh, T_mat[bx, hx, t_base : t_base + 64, 0:64])
                T.sync_threads()

                # 6 & 7. W = T @ (beta * exp(gc) * K_hat) and U = T @ (beta * V) via 128x64x64 tcgen05
                if Kd == 128:
                    for j, d in T.Parallel(64, 64):
                        sw = (d + j) % 64
                        S0_sh[j, sw] = (
                            T.Cast(accum, K_hat[bx, hx, t_base + j, d])
                            * aux_f32_sh[0, j]
                            * T.exp2(T.min(G_cs[bx, hx, t_base + j, d], 0.0) * log2e)
                        )
                        S2_sh[j, sw] = (
                            T.Cast(accum, K_hat[bx, hx, t_base + j, 64 + d])
                            * aux_f32_sh[0, j]
                            * T.exp2(T.min(G_cs[bx, hx, t_base + j, 64 + d], 0.0) * log2e)
                        )
                    T.sync_threads()
                    for d, j in T.Parallel(128, 64):
                        sw = ((d % 64) + j) % 64
                        L_hi_sh[d, j] = T.Cast(bf, T.if_then_else(d < 64, S0_sh[j, sw], S2_sh[j, sw]))
                    T.sync_threads()

                    T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_w[0])
                    T.mbarrier_wait_parity(mbar_w[0], 0)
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
                        W[bx, hx, t_base + i, d] = T.Cast(inter_ts, S0_sh[i, sw])
                        W[bx, hx, t_base + i, 64 + d] = T.Cast(inter_ts, S2_sh[i, sw])
                    T.sync_threads()

                    if num_v128 >= 1:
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
                                S0_sh[j, sw] = (
                                    T.if_then_else(is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), d]), 0.0)
                                    * aux_f32_sh[0, j]
                                )
                                S2_sh[j, sw] = (
                                    T.if_then_else(is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), 64 + d]), 0.0)
                                    * aux_f32_sh[0, j]
                                )
                        T.sync_threads()
                        for d, j in T.Parallel(128, 64):
                            sw = ((d % 64) + j) % 64
                            L_hi_sh[d, j] = T.Cast(bf, T.if_then_else(d < 64, S0_sh[j, sw], S2_sh[j, sw]))
                        T.sync_threads()
                        T.tcgen05_gemm(L_hi_sh, R_hi_sh, C34_tmem, transpose_B=True, clear_accum=True, mbar=mbar_u0[0])
                        T.mbarrier_wait_parity(mbar_u0[0], 0)
                        T.sync_threads()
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
                            U[bx, hx, t_base + i, d] = T.Cast(inter_ts, S0_sh[i, sw])
                            U[bx, hx, t_base + i, 64 + d] = T.Cast(inter_ts, S2_sh[i, sw])
                        T.sync_threads()

                        if num_v128 > 1:
                            for vp_rem in T.serial(num_v128 - 1):
                                v_base = (vp_rem + 1) * 128
                                for j, d in T.Parallel(64, 64):
                                    sw = (d + j) % 64
                                    if l_aligned:
                                        S0_sh[j, sw] = (
                                            T.Cast(accum, V[bx, hx, t_base + j, v_base + d]) * aux_f32_sh[0, j]
                                        )
                                        S2_sh[j, sw] = (
                                            T.Cast(accum, V[bx, hx, t_base + j, v_base + 64 + d]) * aux_f32_sh[0, j]
                                        )
                                    else:
                                        t = t_base + j
                                        is_live = aux_i32_sh[1, j] != 0
                                        S0_sh[j, sw] = (
                                            T.if_then_else(
                                                is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), v_base + d]), 0.0
                                            )
                                            * aux_f32_sh[0, j]
                                        )
                                        S2_sh[j, sw] = (
                                            T.if_then_else(
                                                is_live,
                                                T.Cast(accum, V[bx, hx, T.min(t, L - 1), v_base + 64 + d]),
                                                0.0,
                                            )
                                            * aux_f32_sh[0, j]
                                        )
                                T.sync_threads()
                                for d, j in T.Parallel(128, 64):
                                    sw = ((d % 64) + j) % 64
                                    L_hi_sh[d, j] = T.Cast(bf, T.if_then_else(d < 64, S0_sh[j, sw], S2_sh[j, sw]))
                                T.sync_threads()
                                T.tcgen05_gemm(
                                    L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_u_rem[0]
                                )
                                T.mbarrier_wait_parity(mbar_u_rem[0], vp_rem % 2)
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
                                    U[bx, hx, t_base + i, v_base + d] = T.Cast(inter_ts, S0_sh[i, sw])
                                    U[bx, hx, t_base + i, v_base + 64 + d] = T.Cast(inter_ts, S2_sh[i, sw])
                                T.sync_threads()

                    if has_v64_tail:
                        v_tail = num_v128 * 128
                        for j, d in T.Parallel(64, 64):
                            sw = (d + j) % 64
                            if l_aligned:
                                S0_sh[j, sw] = T.Cast(accum, V[bx, hx, t_base + j, v_tail + d]) * aux_f32_sh[0, j]
                            else:
                                t = t_base + j
                                is_live = aux_i32_sh[1, j] != 0
                                S0_sh[j, sw] = (
                                    T.if_then_else(is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), v_tail + d]), 0.0)
                                    * aux_f32_sh[0, j]
                                )
                        T.sync_threads()
                        for d, j in T.Parallel(128, 64):
                            sw = ((d % 64) + j) % 64
                            L_hi_sh[d, j] = T.Cast(bf, T.if_then_else(d < 64, S0_sh[j, sw], 0.0))
                        T.sync_threads()
                        T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_u_tail[0])
                        T.mbarrier_wait_parity(mbar_u_tail[0], 0)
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
                            U[bx, hx, t_base + i, v_tail + d] = T.Cast(inter_ts, S0_sh[i, (d + i) % 64])
                        T.sync_threads()
                else:
                    if num_v128 >= 1:
                        for vp in T.serial(num_v128):
                            v_base = vp * 128
                            for j, d in T.Parallel(64, 64):
                                sw = (d + j) % 64
                                if l_aligned:
                                    S0_sh[j, sw] = T.Cast(accum, V[bx, hx, t_base + j, v_base + d]) * aux_f32_sh[0, j]
                                    S2_sh[j, sw] = (
                                        T.Cast(accum, V[bx, hx, t_base + j, v_base + 64 + d]) * aux_f32_sh[0, j]
                                    )
                                else:
                                    t = t_base + j
                                    is_live = aux_i32_sh[1, j] != 0
                                    S0_sh[j, sw] = (
                                        T.if_then_else(
                                            is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), v_base + d]), 0.0
                                        )
                                        * aux_f32_sh[0, j]
                                    )
                                    S2_sh[j, sw] = (
                                        T.if_then_else(
                                            is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), v_base + 64 + d]), 0.0
                                        )
                                        * aux_f32_sh[0, j]
                                    )
                            T.sync_threads()
                            for d, j in T.Parallel(128, 64):
                                sw = ((d % 64) + j) % 64
                                L_hi_sh[d, j] = T.Cast(bf, T.if_then_else(d < 64, S0_sh[j, sw], S2_sh[j, sw]))
                            T.sync_threads()
                            T.tcgen05_gemm(
                                L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_u_vp[0]
                            )
                            T.mbarrier_wait_parity(mbar_u_vp[0], vp % 2)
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
                                U[bx, hx, t_base + i, v_base + d] = T.Cast(inter_ts, S0_sh[i, sw])
                                U[bx, hx, t_base + i, v_base + 64 + d] = T.Cast(inter_ts, S2_sh[i, sw])
                            T.sync_threads()

                    if fuse_k64_v64:
                        v_tail = num_v128 * 128
                        for j, d in T.Parallel(64, 64):
                            sw = (d + j) % 64
                            S0_sh[j, sw] = (
                                T.Cast(accum, K_hat[bx, hx, t_base + j, d])
                                * aux_f32_sh[0, j]
                                * T.exp2(T.min(G_cs[bx, hx, t_base + j, d], 0.0) * log2e)
                            )
                            if l_aligned:
                                S2_sh[j, sw] = T.Cast(accum, V[bx, hx, t_base + j, v_tail + d]) * aux_f32_sh[0, j]
                            else:
                                t = t_base + j
                                is_live = aux_i32_sh[1, j] != 0
                                S2_sh[j, sw] = (
                                    T.if_then_else(is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), v_tail + d]), 0.0)
                                    * aux_f32_sh[0, j]
                                )
                        T.sync_threads()
                        for d, j in T.Parallel(128, 64):
                            sw = ((d % 64) + j) % 64
                            L_hi_sh[d, j] = T.Cast(bf, T.if_then_else(d < 64, S0_sh[j, sw], S2_sh[j, sw]))
                        T.sync_threads()
                        T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_w[0])
                        T.mbarrier_wait_parity(mbar_w[0], 0)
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
                            W[bx, hx, t_base + i, d] = T.Cast(inter_ts, S0_sh[i, sw])
                            U[bx, hx, t_base + i, v_tail + d] = T.Cast(inter_ts, S2_sh[i, sw])
                        T.sync_threads()
                    else:
                        for j, d in T.Parallel(64, 64):
                            S0_sh[j, (d + j) % 64] = (
                                T.Cast(accum, K_hat[bx, hx, t_base + j, d])
                                * aux_f32_sh[0, j]
                                * T.exp2(T.min(G_cs[bx, hx, t_base + j, d], 0.0) * log2e)
                            )
                        T.sync_threads()
                        for d, j in T.Parallel(128, 64):
                            sw = ((d % 64) + j) % 64
                            L_hi_sh[d, j] = T.Cast(bf, T.if_then_else(d < 64, S0_sh[j, sw], 0.0))
                        T.sync_threads()
                        T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_w[0])
                        T.mbarrier_wait_parity(mbar_w[0], 0)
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
                            W[bx, hx, t_base + i, d] = T.Cast(inter_ts, S0_sh[i, (d + i) % 64])
                        T.sync_threads()

        return kda_chunk_wy_prep_sm100_tmem

    @T.prim_func
    def kda_chunk_wy_prep_sm100_tmem(
        Q: T.Tensor((B, H, L, Kd), ts),
        K: T.Tensor((B, H, L, Kd), ts),
        V: T.Tensor((B, H, L, Vd), ts),
        Beta: T.Tensor((B, H, L), accum),
        Decay: T.Tensor((B, H, L, Kd), accum),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        Valid: T.Tensor(lr_shape, lr_dtype),
        W: T.Tensor((B, H, S_pad, Kd), inter_ts),
        U: T.Tensor((B, H, S_pad, Vd), inter_ts),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        T_mat: T.Tensor((B, H, S_pad, BT), inter_ts),
        Attn_qk: T.Tensor((B, H, S_pad, BT), inter_ts),
        Q_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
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

            # Dual uniform 128-row Blackwell TMEM accumulators (128 cols <= 512) + one mbarrier per TMEM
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
            if high_prec:
                inv_acc2 = T.alloc_var(accum)
                iv0 = T.alloc_var(accum)
                iv1 = T.alloc_var(accum)
                iv2 = T.alloc_var(accum)
                iv3 = T.alloc_var(accum)
                iv4 = T.alloc_var(accum)
                iv5 = T.alloc_var(accum)
                iv6 = T.alloc_var(accum)
                iv7 = T.alloc_var(accum)

            C_local = T.alloc_fragment((128, 64), accum)
            # Packed 4x4 diagonal accumulators (slots 0..95 = 96 strict-lower pairs;
            # slots 96..127 = 64 diagonal attn_qk[i,i] split across diag_pair_f & diag_aqk_f)
            diag_pair_f = T.alloc_fragment((128,), accum)
            diag_aqk_f = T.alloc_fragment((128,), accum)
            M1_f = T.alloc_fragment((32, 16), accum)
            if high_prec:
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
            if single_pass_qk:
                # Single TMA read of Q & K (kills 2nd global Q/K pass = -537 MB/L!) + TMA store of Q_hat & K_hat!
                T.copy(Q[bx, hx, t_base : t_base + 64, 0:64], R_hi_sh)
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    q0 = T.Cast(accum, R_hi_sh[i, d])
                    S1_sh[i, d] = q0
                    sq_f[i, d] = q0 * q0
                T.sync_threads()
                T.copy(Q[bx, hx, t_base : t_base + 64, 64:128], R_hi_sh)
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    q1 = T.Cast(accum, R_hi_sh[i, d])
                    S2_sh[i, d] = q1
                    sq_f[i, d] = sq_f[i, d] + q1 * q1
                T.reduce_sum(sq_f, q_sum_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    qi = 1.0 / T.sqrt(q_sum_f[i] + 1e-6)
                    aux_f32_sh[1, i] = qi
                    Q_inv[bx, hx, t_base + i] = qi
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    R_hi_sh[i, d] = T.Cast(bf, S1_sh[i, d] * aux_f32_sh[1, i] * scale)
                T.sync_threads()
                T.copy(R_hi_sh, Q_hat[bx, hx, t_base : t_base + 64, 0:64])
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    R_hi_sh[i, d] = T.Cast(bf, S2_sh[i, d] * aux_f32_sh[1, i] * scale)
                T.sync_threads()
                T.copy(R_hi_sh, Q_hat[bx, hx, t_base : t_base + 64, 64:128])
                T.sync_threads()

                T.copy(K[bx, hx, t_base : t_base + 64, 0:64], R_hi_sh)
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    k0 = T.Cast(accum, R_hi_sh[i, d])
                    S1_sh[i, d] = k0
                    sq_f[i, d] = k0 * k0
                T.sync_threads()
                T.copy(K[bx, hx, t_base : t_base + 64, 64:128], R_hi_sh)
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    k1 = T.Cast(accum, R_hi_sh[i, d])
                    S2_sh[i, d] = k1
                    sq_f[i, d] = sq_f[i, d] + k1 * k1
                T.reduce_sum(sq_f, k_sum_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    ki = 1.0 / T.sqrt(k_sum_f[i] + 1e-6)
                    aux_f32_sh[2, i] = ki
                    K_inv[bx, hx, t_base + i] = ki
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    R_hi_sh[i, d] = T.Cast(bf, S1_sh[i, d] * aux_f32_sh[2, i])
                T.sync_threads()
                T.copy(R_hi_sh, K_hat[bx, hx, t_base : t_base + 64, 0:64])
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    R_hi_sh[i, d] = T.Cast(bf, S2_sh[i, d] * aux_f32_sh[2, i])
                T.sync_threads()
                T.copy(R_hi_sh, K_hat[bx, hx, t_base : t_base + 64, 64:128])
            elif use_qk_l2norm:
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
                # 2-thread-per-column branchless register prefix sum of Decay -> S0_sh & G_cs (TMA when l_aligned!)
                if l_aligned:
                    T.copy(Decay[bx, hx, t_base : t_base + 64, k_base : k_base + 64], S0_sh)
                    if single_pass_qk:
                        T.copy(Q_hat[bx, hx, t_base : t_base + 64, k_base : k_base + 64], R_hi_sh)
                    T.sync_threads()
                    d_cs = tid % 64
                    row_base = (tid // 64) * 32
                    cs_acc = 0.0
                    for i_cs in T.serial(32):
                        row_cs = row_base + i_cs
                        cs_acc = cs_acc + S0_sh[row_cs, d_cs]
                        S0_sh[row_cs, d_cs] = cs_acc
                    if tid < 64:
                        aux_f32_sh[3, d_cs] = cs_acc
                    if single_pass_qk:
                        for i, d in T.Parallel(64, 64):
                            S1_sh[i, d] = T.Cast(accum, R_hi_sh[i, d])
                    T.sync_threads()
                    carry_cs = T.if_then_else(tid >= 64, aux_f32_sh[3, d_cs], 0.0)
                    for i_cs in T.serial(32):
                        row_cs = row_base + i_cs
                        S0_sh[row_cs, d_cs] = S0_sh[row_cs, d_cs] + carry_cs
                    if single_pass_qk:
                        T.copy(K_hat[bx, hx, t_base : t_base + 64, k_base : k_base + 64], R_hi_sh)
                    T.sync_threads()
                    T.copy(S0_sh, G_cs[bx, hx, t_base : t_base + 64, k_base : k_base + 64])
                    if single_pass_qk:
                        for i, d in T.Parallel(64, 64):
                            S2_sh[i, d] = T.Cast(accum, R_hi_sh[i, d])
                    else:
                        for i, d in T.Parallel(64, 64):
                            qv = T.Cast(accum, Q[bx, hx, t_base + i, k_base + d]) * aux_f32_sh[1, i] * scale
                            kv = T.Cast(accum, K[bx, hx, t_base + i, k_base + d]) * aux_f32_sh[2, i]
                            Q_hat[bx, hx, t_base + i, k_base + d] = T.Cast(inter_ts, qv)
                            K_hat[bx, hx, t_base + i, k_base + d] = T.Cast(inter_ts, kv)
                            S1_sh[i, d] = qv
                            S2_sh[i, d] = kv
                    T.sync_threads()
                else:
                    d_cs = tid % 64
                    row_base = (tid // 64) * 32
                    cs_acc = 0.0
                    for i_cs in T.serial(32):
                        row_cs = row_base + i_cs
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
                    carry_cs = T.if_then_else(tid >= 64, aux_f32_sh[3, d_cs], 0.0)
                    for i_cs in T.serial(32):
                        row_cs = row_base + i_cs
                        g_val = S0_sh[row_cs, d_cs] + carry_cs
                        S0_sh[row_cs, d_cs] = g_val
                        G_cs[bx, hx, t_base + row_cs, k_base + d_cs] = g_val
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
                        Q_hat[bx, hx, t_base + i, k_base + d] = T.Cast(inter_ts, qv)
                        K_hat[bx, hx, t_base + i, k_base + d] = T.Cast(inter_ts, kv)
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

                T.tcgen05_gemm(L_hi_sh, R_hi_sh, C34_tmem, transpose_B=True, clear_accum=(kb == 0), mbar=mbar_c34[0])
                if high_prec:
                    T.mbarrier_wait_parity(mbar_c34[0], p_c34)
                    p_c34 = p_c34 ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(L_hi_sh, R_lo_sh, C34_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c34[0])
                    T.mbarrier_wait_parity(mbar_c34[0], p_c34)
                    p_c34 = p_c34 ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(L_lo_sh, R_hi_sh, C34_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c34[0])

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

            # Coalesced / TMA global store of Attn_qk
            if inter_is_bf:
                for i, j in T.Parallel(64, 64):
                    R_hi_sh[i, j] = T.Cast(bf, S2_sh[i, j])
                T.sync_threads()
                T.copy(R_hi_sh, Attn_qk[bx, hx, t_base : t_base + 64, 0:64])
                T.sync_threads()
            else:
                for i, j in T.Parallel(64, 64):
                    Attn_qk[bx, hx, t_base + i, j] = T.Cast(inter_ts, S2_sh[i, j])
                T.sync_threads()

            # 5. (I + A)^{-1} inversion: exact IEEE FP32 for high_prec=True;
            #    closed-form 4x4 + 4->8 + 8->16 + single-MMA bf16x3 tcgen05 (16->32 & 32->64) for high_prec=False!
            if high_prec:
                # 5a. Branchless register-resident exact FP32 8x8 inverse + warp-row-uniform 8->16 merge
                #     (zero S1_sh reads inside 8x8 and zero in-if sync hoisting warnings!).
                if tid < 64:
                    b8 = tid // 8
                    c8 = tid % 8
                    base8 = b8 * 8
                    iv0 = T.if_then_else(c8 == 0, 1.0, 0.0)
                    iv1 = T.if_then_else(c8 == 1, 1.0, -(S0_sh[base8 + 1, base8] * iv0))
                    iv2 = T.if_then_else(
                        c8 == 2, 1.0, -(S0_sh[base8 + 2, base8] * iv0 + S0_sh[base8 + 2, base8 + 1] * iv1)
                    )
                    iv3 = T.if_then_else(
                        c8 == 3,
                        1.0,
                        -(
                            S0_sh[base8 + 3, base8] * iv0
                            + S0_sh[base8 + 3, base8 + 1] * iv1
                            + S0_sh[base8 + 3, base8 + 2] * iv2
                        ),
                    )
                    iv4 = T.if_then_else(
                        c8 == 4,
                        1.0,
                        -(
                            S0_sh[base8 + 4, base8] * iv0
                            + S0_sh[base8 + 4, base8 + 1] * iv1
                            + S0_sh[base8 + 4, base8 + 2] * iv2
                            + S0_sh[base8 + 4, base8 + 3] * iv3
                        ),
                    )
                    iv5 = T.if_then_else(
                        c8 == 5,
                        1.0,
                        -(
                            S0_sh[base8 + 5, base8] * iv0
                            + S0_sh[base8 + 5, base8 + 1] * iv1
                            + S0_sh[base8 + 5, base8 + 2] * iv2
                            + S0_sh[base8 + 5, base8 + 3] * iv3
                            + S0_sh[base8 + 5, base8 + 4] * iv4
                        ),
                    )
                    iv6 = T.if_then_else(
                        c8 == 6,
                        1.0,
                        -(
                            S0_sh[base8 + 6, base8] * iv0
                            + S0_sh[base8 + 6, base8 + 1] * iv1
                            + S0_sh[base8 + 6, base8 + 2] * iv2
                            + S0_sh[base8 + 6, base8 + 3] * iv3
                            + S0_sh[base8 + 6, base8 + 4] * iv4
                            + S0_sh[base8 + 6, base8 + 5] * iv5
                        ),
                    )
                    iv7 = T.if_then_else(
                        c8 == 7,
                        1.0,
                        -(
                            S0_sh[base8 + 7, base8] * iv0
                            + S0_sh[base8 + 7, base8 + 1] * iv1
                            + S0_sh[base8 + 7, base8 + 2] * iv2
                            + S0_sh[base8 + 7, base8 + 3] * iv3
                            + S0_sh[base8 + 7, base8 + 4] * iv4
                            + S0_sh[base8 + 7, base8 + 5] * iv5
                            + S0_sh[base8 + 7, base8 + 6] * iv6
                        ),
                    )
                    S1_sh[base8 + 1, base8 + c8] = iv1
                    S1_sh[base8 + 2, base8 + c8] = iv2
                    S1_sh[base8 + 3, base8 + c8] = iv3
                    S1_sh[base8 + 4, base8 + c8] = iv4
                    S1_sh[base8 + 5, base8 + c8] = iv5
                    S1_sh[base8 + 6, base8 + c8] = iv6
                    S1_sh[base8 + 7, base8 + c8] = iv7
                T.sync_threads()

                b16_0 = (tid // 8) % 4
                r8_0 = (tid // 32) * 2
                c8_0 = tid % 8
                base16_0 = b16_0 * 16
                inv_acc = 0.0
                inv_acc2 = 0.0
                for m8 in T.serial(8):
                    t8_c = S1_sh[base16_0 + m8, base16_0 + c8_0]
                    inv_acc = inv_acc + S0_sh[base16_0 + 8 + r8_0, base16_0 + m8] * t8_c
                    inv_acc2 = inv_acc2 + S0_sh[base16_0 + 8 + r8_0 + 1, base16_0 + m8] * t8_c
                S2_sh[b16_0 * 8 + r8_0, c8_0] = inv_acc
                S2_sh[b16_0 * 8 + r8_0 + 1, c8_0] = inv_acc2
                T.sync_threads()
                inv_acc = 0.0
                inv_acc2 = 0.0
                for m8 in T.serial(8):
                    a8_c = S2_sh[b16_0 * 8 + m8, c8_0]
                    inv_acc = inv_acc - S1_sh[base16_0 + 8 + r8_0, base16_0 + 8 + m8] * a8_c
                    inv_acc2 = inv_acc2 - S1_sh[base16_0 + 8 + r8_0 + 1, base16_0 + 8 + m8] * a8_c
                S1_sh[base16_0 + 8 + r8_0, base16_0 + c8_0] = inv_acc
                S1_sh[base16_0 + 8 + r8_0 + 1, base16_0 + c8_0] = inv_acc2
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
            else:
                # 5a-i. Exact closed-form 4x4 unit lower-triangular inverse (16 blocks, 6 FMAs each, B300-proven!).
                if tid < 16:
                    r0 = tid * 4
                    l10 = S0_sh[r0 + 1, r0]
                    l20 = S0_sh[r0 + 2, r0]
                    l21 = S0_sh[r0 + 2, r0 + 1]
                    l30 = S0_sh[r0 + 3, r0]
                    l31 = S0_sh[r0 + 3, r0 + 1]
                    l32 = S0_sh[r0 + 3, r0 + 2]
                    t10 = -l10
                    t21 = -l21
                    t32 = -l32
                    t20 = -l20 - l21 * t10
                    t31 = -l31 - l32 * t21
                    t30 = -l30 - l31 * t10 - l32 * t20
                    S1_sh[r0 + 1, r0] = t10
                    S1_sh[r0 + 2, r0] = t20
                    S1_sh[r0 + 2, r0 + 1] = t21
                    S1_sh[r0 + 3, r0] = t30
                    S1_sh[r0 + 3, r0 + 1] = t31
                    S1_sh[r0 + 3, r0 + 2] = t32
                T.sync_threads()

                # 5a-ii. 4->8 block merge (8 blocks x 4x4 = 128 threads, 1 elem/thread, zero loops!).
                b8 = tid // 16
                r4 = (tid // 4) % 4
                c4 = tid % 4
                base8 = b8 * 8
                S2_sh[b8 * 4 + r4, c4] = (
                    S0_sh[base8 + 4 + r4, base8] * S1_sh[base8, base8 + c4]
                    + S0_sh[base8 + 4 + r4, base8 + 1] * S1_sh[base8 + 1, base8 + c4]
                    + S0_sh[base8 + 4 + r4, base8 + 2] * S1_sh[base8 + 2, base8 + c4]
                    + S0_sh[base8 + 4 + r4, base8 + 3] * S1_sh[base8 + 3, base8 + c4]
                )
                T.sync_threads()
                S1_sh[base8 + 4 + r4, base8 + c4] = -(
                    S1_sh[base8 + 4 + r4, base8 + 4] * S2_sh[b8 * 4, c4]
                    + S1_sh[base8 + 4 + r4, base8 + 5] * S2_sh[b8 * 4 + 1, c4]
                    + S1_sh[base8 + 4 + r4, base8 + 6] * S2_sh[b8 * 4 + 2, c4]
                    + S1_sh[base8 + 4 + r4, base8 + 7] * S2_sh[b8 * 4 + 3, c4]
                )
                T.sync_threads()

                # 5a-iii. 8->16 block merge (4 blocks x 8x8 = 256 elements = 2/thread, all 128 threads active!).
                for rep in T.serial(2):
                    idx16 = rep * 128 + tid
                    b16 = idx16 // 64
                    r8 = (idx16 // 8) % 8
                    c8 = idx16 % 8
                    base16 = b16 * 16
                    inv_acc = 0.0
                    for m8 in T.serial(8):
                        inv_acc = inv_acc + S0_sh[base16 + 8 + r8, base16 + m8] * S1_sh[base16 + m8, base16 + c8]
                    S2_sh[b16 * 8 + r8, c8] = inv_acc
                T.sync_threads()
                for rep in T.serial(2):
                    idx16 = rep * 128 + tid
                    b16 = idx16 // 64
                    r8 = (idx16 // 8) % 8
                    c8 = idx16 % 8
                    base16 = b16 * 16
                    inv_acc = 0.0
                    for m8 in T.serial(8):
                        inv_acc = inv_acc - S1_sh[base16 + 8 + r8, base16 + 8 + m8] * S2_sh[b16 * 8 + m8, c8]
                    S1_sh[base16 + 8 + r8, base16 + c8] = inv_acc
                T.sync_threads()

                # 5b. 16->32 block merge in exact FP32 registers (M1_f, 4 regs/thr, 2 syncs instead of 2 MMAs + 8 syncs!)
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

                # 5c. 32->64 block merge via TWO single-MMA bf16x3 (15-bit) 128x64x64 tcgen05_gemms!
                # Zero unused half of L_hi_sh/R_hi_sh once, then pack 32x32 tiles cleanly.
                for i, k in T.Parallel(128, 64):
                    L_hi_sh[i, k] = T.Cast(bf, 0.0)
                for j, k in T.Parallel(64, 64):
                    R_hi_sh[j, k] = T.Cast(bf, 0.0)
                T.sync_threads()
                # Pass 1: M2 = A_21 (S0_sh[32:64, 0:32]) @ T_11 (S1_sh[0:32, 0:32]), disjoint 32x32 tiles!
                for r, c in T.Parallel(32, 32):
                    av = S0_sh[32 + r, c]
                    ahi = T.Cast(bf, av)
                    L_hi_sh[r, c] = ahi
                    L_hi_sh[r, 32 + c] = T.Cast(bf, av - T.Cast(accum, ahi))

                    tv = S1_sh[c, r]
                    thi = T.Cast(bf, tv)
                    R_hi_sh[r, c] = thi
                    R_hi_sh[r, 32 + c] = thi
                    R_hi_sh[32 + r, c] = T.Cast(bf, tv - T.Cast(accum, thi))
                    R_hi_sh[32 + r, 32 + c] = T.Cast(bf, 0.0)
                T.sync_threads()
                T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c[0])
                T.mbarrier_wait_parity(mbar_c[0], p_c)
                p_c = p_c ^ 1
                T.sync_threads()
                T.copy(C_tmem, C_local)
                for i, j in T.Parallel(64, 64):
                    S2_sh[i, j] = C_local[i, j]
                T.sync_threads()

                # Pass 2: T_21 = -T_22 (S1_sh[32:64, 32:64]) @ M2 (R_hi_sh[32:64, 32:64] remains 0!).
                for r, c in T.Parallel(32, 32):
                    tv = -S1_sh[32 + r, 32 + c]
                    thi = T.Cast(bf, tv)
                    L_hi_sh[r, c] = thi
                    L_hi_sh[r, 32 + c] = T.Cast(bf, tv - T.Cast(accum, thi))

                    mv = S2_sh[c, r] + S2_sh[c, 32 + r]
                    mhi = T.Cast(bf, mv)
                    R_hi_sh[r, c] = mhi
                    R_hi_sh[r, 32 + c] = mhi
                    R_hi_sh[32 + r, c] = T.Cast(bf, mv - T.Cast(accum, mhi))
                T.sync_threads()
                T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c[0])
                T.mbarrier_wait_parity(mbar_c[0], p_c)
                p_c = p_c ^ 1
                T.sync_threads()
                T.copy(C_tmem, C_local)
                for i, j in T.Parallel(64, 64):
                    S2_sh[i, j] = C_local[i, j]
                T.sync_threads()
                for r, c in T.Parallel(32, 32):
                    S1_sh[32 + r, c] = S2_sh[r, c] + S2_sh[r, 32 + c]
                T.sync_threads()

            # Coalesced / TMA store T_mat and pack T into R_hi_sh / R_lo_sh for (X^T @ T^T)^T = T @ X
            for i, j in T.Parallel(64, 64):
                tv = S1_sh[i, j]
                if not inter_is_bf:
                    T_mat[bx, hx, t_base + i, j] = T.Cast(inter_ts, tv)
                thi = T.Cast(bf, tv)
                R_hi_sh[i, j] = thi
                if high_prec:
                    R_lo_sh[i, j] = T.Cast(bf, tv - T.Cast(accum, thi))
            T.sync_threads()
            if inter_is_bf:
                T.copy(R_hi_sh, T_mat[bx, hx, t_base : t_base + 64, 0:64])

            # 6 & 7. Compute W = T @ (beta * exp(gc) * K_hat) and U = T @ (beta * V) via 128x64x64 tcgen05
            # Skewed column index (d + j) % 64 eliminates all 32-way SMEM bank conflicts on all transposes!
            if Kd == 128:
                # Stage W input into bank-conflict-free skewed S0_sh / S2_sh -> transpose into L_hi_sh
                for j, d in T.Parallel(64, 64):
                    sw = (d + j) % 64
                    S0_sh[j, sw] = (
                        T.Cast(accum, K_hat[bx, hx, t_base + j, d])
                        * aux_f32_sh[0, j]
                        * T.exp2(T.min(G_cs[bx, hx, t_base + j, d], 0.0) * log2e)
                    )
                    S2_sh[j, sw] = (
                        T.Cast(accum, K_hat[bx, hx, t_base + j, 64 + d])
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
                    # Fire W -> C_tmem and overlap V[:, 0:128] load into skewed S0_sh / S2_sh with the last pass!
                    T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c[0])
                    if high_prec:
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(L_hi_sh, R_lo_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(L_lo_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])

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

                    # Pack U[:, 0:128] -> L_hi_sh, fire U -> C34_tmem, overlap W drain+store with the last pass!
                    for d, j in T.Parallel(128, 64):
                        sw = ((d % 64) + j) % 64
                        val = T.if_then_else(d < 64, S0_sh[j, sw], S2_sh[j, sw])
                        hi = T.Cast(bf, val)
                        L_hi_sh[d, j] = hi
                        if high_prec:
                            L_lo_sh[d, j] = T.Cast(bf, val - T.Cast(accum, hi))
                    T.sync_threads()

                    T.tcgen05_gemm(L_hi_sh, R_hi_sh, C34_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c34[0])
                    if high_prec:
                        T.mbarrier_wait_parity(mbar_c34[0], p_c34)
                        p_c34 = p_c34 ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(L_hi_sh, R_lo_sh, C34_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c34[0])
                        T.mbarrier_wait_parity(mbar_c34[0], p_c34)
                        p_c34 = p_c34 ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(L_lo_sh, R_hi_sh, C34_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c34[0])

                    # Wait U[0:128] cleanly BEFORE any T.sync_threads() / TMA store (zero sync inside tcgen05..wait!)
                    T.mbarrier_wait_parity(mbar_c34[0], p_c34)
                    p_c34 = p_c34 ^ 1
                    T.sync_threads()

                    # Drain W from C_tmem -> skewed S0_sh/S2_sh -> TMA or coalesced W store!
                    T.copy(C_tmem, C_local)
                    for d, i in T.Parallel(128, 64):
                        sw = ((d % 64) + i) % 64
                        if d < 64:
                            S0_sh[i, sw] = C_local[d, i]
                        else:
                            S2_sh[i, sw] = C_local[d, i]
                    T.sync_threads()
                    if inter_is_bf and (num_v128 == 1) and (not has_v64_tail):
                        for i, d in T.Parallel(64, 64):
                            R_hi_sh[i, d] = T.Cast(bf, S0_sh[i, (d + i) % 64])
                        T.sync_threads()
                        T.copy(R_hi_sh, W[bx, hx, t_base : t_base + 64, 0:64])
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            R_hi_sh[i, d] = T.Cast(bf, S2_sh[i, (d + i) % 64])
                        T.sync_threads()
                        T.copy(R_hi_sh, W[bx, hx, t_base : t_base + 64, 64:128])
                        T.sync_threads()
                    else:
                        for i, d in T.Parallel(64, 64):
                            sw = (d + i) % 64
                            W[bx, hx, t_base + i, d] = T.Cast(inter_ts, S0_sh[i, sw])
                            W[bx, hx, t_base + i, 64 + d] = T.Cast(inter_ts, S2_sh[i, sw])
                        T.sync_threads()

                    # Drain U[:, 0:128] from C34_tmem -> skewed S0_sh/S2_sh -> TMA or coalesced U store!
                    T.copy(C34_tmem, C_local)
                    for d, i in T.Parallel(128, 64):
                        sw = ((d % 64) + i) % 64
                        if d < 64:
                            S0_sh[i, sw] = C_local[d, i]
                        else:
                            S2_sh[i, sw] = C_local[d, i]
                    T.sync_threads()
                    if inter_is_bf and (num_v128 == 1) and (not has_v64_tail):
                        for i, d in T.Parallel(64, 64):
                            R_hi_sh[i, d] = T.Cast(bf, S0_sh[i, (d + i) % 64])
                        T.sync_threads()
                        T.copy(R_hi_sh, U[bx, hx, t_base : t_base + 64, 0:64])
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            R_hi_sh[i, d] = T.Cast(bf, S2_sh[i, (d + i) % 64])
                        T.sync_threads()
                        T.copy(R_hi_sh, U[bx, hx, t_base : t_base + 64, 64:128])
                        T.sync_threads()
                    else:
                        for i, d in T.Parallel(64, 64):
                            sw = (d + i) % 64
                            U[bx, hx, t_base + i, d] = T.Cast(inter_ts, S0_sh[i, sw])
                            U[bx, hx, t_base + i, 64 + d] = T.Cast(inter_ts, S2_sh[i, sw])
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
                                U[bx, hx, t_base + i, v_base + d] = T.Cast(inter_ts, S0_sh[i, sw])
                                U[bx, hx, t_base + i, v_base + 64 + d] = T.Cast(inter_ts, S2_sh[i, sw])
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
                        W[bx, hx, t_base + i, d] = T.Cast(inter_ts, S0_sh[i, sw])
                        W[bx, hx, t_base + i, 64 + d] = T.Cast(inter_ts, S2_sh[i, sw])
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
                        U[bx, hx, t_base + i, v_tail + d] = T.Cast(inter_ts, S0_sh[i, (d + i) % 64])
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
                        U[bx, hx, t_base + i, v_base + d] = T.Cast(inter_ts, S0_sh[i, sw])
                        U[bx, hx, t_base + i, v_base + 64 + d] = T.Cast(inter_ts, S2_sh[i, sw])
                    T.sync_threads()

                if fuse_k64_v64:
                    v_tail = num_v128 * 128
                    if l_aligned:
                        for j, d in T.Parallel(64, 64):
                            sw = (d + j) % 64
                            S0_sh[j, sw] = (
                                T.Cast(accum, K_hat[bx, hx, t_base + j, d])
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
                                T.Cast(accum, K_hat[bx, hx, t_base + j, d])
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
                        W[bx, hx, t_base + i, d] = T.Cast(inter_ts, S0_sh[i, sw])
                        U[bx, hx, t_base + i, v_tail + d] = T.Cast(inter_ts, S2_sh[i, sw])
                    T.sync_threads()
                else:
                    for j, d in T.Parallel(64, 64):
                        S0_sh[j, (d + j) % 64] = (
                            T.Cast(accum, K_hat[bx, hx, t_base + j, d])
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
                        W[bx, hx, t_base + i, d] = T.Cast(inter_ts, S0_sh[i, (d + i) % 64])
                    T.sync_threads()

    return kda_chunk_wy_prep_sm100_tmem


def make_kda_chunk_wy_prep_fast128_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    use_qk_l2norm: bool,
    use_seg: bool,
    dtype,
    inter_dtype="bfloat16",
    threads: int = 128,
):
    """Wave-15 v7 4-CTA/SM Swizzled 4-Wide-ILP 100%-``uint4`` Blackwell SM100 Stage 1 WY prep (``K=V=128, bf16``).

    Builds on B300-certified ``v6`` (``4.446 ms/L``) to eliminate the remaining SMEM bank-conflict
    and serial-scan bottlenecks:

    * **``make_swizzled_layout(G_s)``**: kills 32-way SMEM bank conflicts on ``G_s (64, 64) fp32``
      inside TMEM-fragment ``T.Parallel`` loops and 8x8/8->16 inversion (0 extra SMEM, preserves
      16-byte ``uint4`` ``LDG.128``/``STG.128`` on ``Decay`` & ``G_cs``).
    * **4-wide ILP ``T.serial(8)`` ``G_cs`` prefix sum + half-CTA Pass 2 (``tid >= 64``)**: hides
      4x SMEM load latency and cuts Pass-2 SMEM traffic in half (0 extra syncs).
    * **``GDR v6`` 1-sync in-place ``Q/K`` L2 scaling** (zero TMEM-fragment mix -> zero ``ConstrSet``
      risk; eliminates 3 syncs & 2 full 64x64 SMEM copy passes vs ``v6``) + 4 fewer post-``mbar_i*``
      syncs in ``5b/5c`` (exact ``GDR v6`` idiom).
    * **50 KiB SMEM (4 CTAs/SM)**, **2 FP32 fragments (64 regs/thr)**, **100% pure ``uint4``** on
      all 12 HBM tensors, and **3 2D ``exp2`` passes**.
    """
    from tilelang.layout import make_swizzled_layout

    ts = _dtype_str(dtype)
    bf = "bfloat16"
    accum = "float32"
    inter_ts = _dtype_str(inter_dtype) if inter_dtype is not None else bf
    log2e = _LOG2E
    B, H, L, Kd, Vd = int(batch), int(num_heads), int(seq_len), int(k_dim), int(v_dim)
    BT = int(block_t)
    eff_threads = int(threads)
    if Kd != 128 or Vd != 128 or BT != 64 or inter_ts != bf:
        raise ValueError(
            f"kda_chunk_wy_prep_fast128_sm100_tmem requires K=128, V=128, BT=64, inter_dtype=bfloat16; "
            f"got K={Kd}, V={Vd}, BT={BT}, inter_dtype={inter_ts}"
        )
    _validate_sm100_tmem_kda_args(
        block_t=BT,
        k_dim=Kd,
        v_dim=Vd,
        threads=eff_threads,
        kernel_name="kda_chunk_wy_prep_fast128_sm100_tmem",
    )

    NC = (L + BT - 1) // BT
    S_pad = NC * BT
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
        W: T.Tensor((B, H, S_pad, Kd), inter_ts),
        U: T.Tensor((B, H, S_pad, Vd), inter_ts),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        T_mat: T.Tensor((B, H, S_pad, BT), inter_ts),
        Attn_qk: T.Tensor((B, H, S_pad, BT), inter_ts),
        Q_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        Q_inv: T.Tensor((B, H, S_pad), accum),
        K_inv: T.Tensor((B, H, S_pad), accum),
        NeedsFix: T.Tensor((B, H, NC), "int32"),
    ):
        with T.Kernel(NC, H, B, threads=eff_threads) as (cx, hx, bx):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            t_base = cx * BT

            # 5 2D SMEM tiles FIRST (4x8 KiB bf16 + 16 KiB swizzled fp32 = 48 KiB; total 50-51 KiB -> 4 CTAs/SM!).
            W0_sh = T.alloc_shared((64, 64), bf)
            W1_sh = T.alloc_shared((64, 64), bf)
            K0_sh = T.alloc_shared((64, 64), bf)
            T_sh = T.alloc_shared((64, 64), bf)
            G_s = T.alloc_shared((64, 64), accum)
            T.annotate_layout({G_s: make_swizzled_layout(G_s)})

            # Split disjoint 1D aux LAST (2 KiB aligned / 3 KiB unaligned -> ZERO whole-buffer WAR/RAW!):
            # aux_ro: [0]=beta, [1]=q_inv, [2]=k_inv, [3]=g_mid0
            # aux_rw: [0..1]=cs carries, [2]=g_mid1, [3]=span_col
            aux_ro = T.alloc_shared((4, 64), accum)
            aux_rw = T.alloc_shared((4, 64), accum)
            if not l_aligned:
                aux_i32_sh = T.alloc_shared((4, 64), "int32")

            # Dual uniform 64-row Blackwell TMEM accumulators (128 cols -> 4 CTAs/SM TMEM ceiling)
            A_tmem = T.alloc_tmem((64, 64), accum)
            B_tmem = T.alloc_tmem((64, 64), accum)
            mbar_a0 = T.alloc_barrier(1)
            mbar_b0 = T.alloc_barrier(1)
            mbar_a1 = T.alloc_barrier(1)
            mbar_b1 = T.alloc_barrier(1)
            mbar_i0 = T.alloc_barrier(1)
            mbar_i1 = T.alloc_barrier(1)
            mbar_i2 = T.alloc_barrier(1)
            mbar_i3 = T.alloc_barrier(1)
            mbar_w0 = T.alloc_barrier(1)
            mbar_w1 = T.alloc_barrier(1)
            mbar_u0 = T.alloc_barrier(1)
            mbar_u1 = T.alloc_barrier(1)

            # ONLY 2 FP32 (64, 64) fragments (64 regs/thr -> <= 128 regs/thr -> 4 CTAs/SM, ZERO spills!).
            F0 = T.alloc_fragment((64, 64), accum)
            F1 = T.alloc_fragment((64, 64), accum)

            cs_acc = T.alloc_var(accum)
            inv_acc = T.alloc_var(accum)
            inv_acc2 = T.alloc_var(accum)
            v0 = T.alloc_var(accum)
            v1 = T.alloc_var(accum)
            v2 = T.alloc_var(accum)
            v3 = T.alloc_var(accum)
            v4 = T.alloc_var(accum)
            v5 = T.alloc_var(accum)
            v6 = T.alloc_var(accum)
            v7 = T.alloc_var(accum)
            span_v = T.alloc_var(accum)
            span_v = 0.0

            d_cs = tid % 64
            h_cs = tid // 64
            row_base = h_cs * 32

            # 0. PROLOGUE: single pure-dtype uint4 LDG.128 read of Q[0:128], K[0:128], Beta (0 TMA descriptors!).
            if tid < 64:
                t = t_base + tid
                if use_seg:
                    aux_i32_sh[0, tid] = LocalRun[bx, t]
                    live_i = Valid[bx, t]
                    aux_i32_sh[1, tid] = live_i
                    aux_ro[0, tid] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
                elif l_aligned:
                    aux_ro[0, tid] = Beta[bx, hx, t]
                else:
                    aux_i32_sh[0, tid] = 0
                    live_i = T.if_then_else(t < L, 1, 0)
                    aux_i32_sh[1, tid] = live_i
                    aux_ro[0, tid] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
            if l_aligned:
                if ts == bf:
                    for i, d in T.Parallel(64, 64):
                        W0_sh[i, d] = Q[bx, hx, t_base + i, d]
                        W1_sh[i, d] = Q[bx, hx, t_base + i, 64 + d]
                        K0_sh[i, d] = K[bx, hx, t_base + i, d]
                        T_sh[i, d] = K[bx, hx, t_base + i, 64 + d]
                else:
                    for i, d in T.Parallel(64, 64):
                        W0_sh[i, d] = T.Cast(bf, Q[bx, hx, t_base + i, d])
                        W1_sh[i, d] = T.Cast(bf, Q[bx, hx, t_base + i, 64 + d])
                        K0_sh[i, d] = T.Cast(bf, K[bx, hx, t_base + i, d])
                        T_sh[i, d] = T.Cast(bf, K[bx, hx, t_base + i, 64 + d])
            else:
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    t = t_base + i
                    tc = T.min(t, L - 1)
                    is_live = aux_i32_sh[1, i] != 0
                    W0_sh[i, d] = T.if_then_else(is_live, T.Cast(bf, Q[bx, hx, tc, d]), T.Cast(bf, 0.0))
                    W1_sh[i, d] = T.if_then_else(is_live, T.Cast(bf, Q[bx, hx, tc, 64 + d]), T.Cast(bf, 0.0))
                    K0_sh[i, d] = T.if_then_else(is_live, T.Cast(bf, K[bx, hx, tc, d]), T.Cast(bf, 0.0))
                    T_sh[i, d] = T.if_then_else(is_live, T.Cast(bf, K[bx, hx, tc, 64 + d]), T.Cast(bf, 0.0))
            T.sync_threads()

            # 1. Zero-bank-conflict 8-lane coalesced Q+K L2-norm inside G_s[:, 0:16] (0 T.reduce_sum!).
            if use_qk_l2norm:
                rn_base = tid // 8
                cn_lane = tid % 8
                cn_base = cn_lane * 8
                for rp in T.serial(4):
                    rn = rp * 16 + rn_base
                    v0 = 0.0
                    v1 = 0.0
                    for dk in T.serial(8):
                        q0v = T.Cast(accum, W0_sh[rn, cn_base + dk])
                        q1v = T.Cast(accum, W1_sh[rn, cn_base + dk])
                        k0v = T.Cast(accum, K0_sh[rn, cn_base + dk])
                        k1v = T.Cast(accum, T_sh[rn, cn_base + dk])
                        v0 = v0 + q0v * q0v + q1v * q1v
                        v1 = v1 + k0v * k0v + k1v * k1v
                    G_s[rn, cn_lane] = v0
                    G_s[rn, 8 + cn_lane] = v1
                T.sync_threads()
                if tid < 64:
                    qs8 = (
                        G_s[tid, 0]
                        + G_s[tid, 1]
                        + G_s[tid, 2]
                        + G_s[tid, 3]
                        + G_s[tid, 4]
                        + G_s[tid, 5]
                        + G_s[tid, 6]
                        + G_s[tid, 7]
                    )
                    ks8 = (
                        G_s[tid, 8]
                        + G_s[tid, 9]
                        + G_s[tid, 10]
                        + G_s[tid, 11]
                        + G_s[tid, 12]
                        + G_s[tid, 13]
                        + G_s[tid, 14]
                        + G_s[tid, 15]
                    )
                    if l_aligned:
                        qi = 1.0 / T.sqrt(qs8 + 1e-6)
                        ki = 1.0 / T.sqrt(ks8 + 1e-6)
                    else:
                        is_live = aux_i32_sh[1, tid] != 0
                        qi = T.if_then_else(is_live, 1.0 / T.sqrt(qs8 + 1e-6), 1.0)
                        ki = T.if_then_else(is_live, 1.0 / T.sqrt(ks8 + 1e-6), 1.0)
                    aux_ro[1, tid] = qi
                    aux_ro[2, tid] = ki
                    Q_inv[bx, hx, t_base + tid] = qi
                    K_inv[bx, hx, t_base + tid] = ki
                T.sync_threads()
                # GDR v6 1-sync in-place SMEM scaling (zero TMEM-fragment mix -> zero ConstrSet risk!).
                for i, d in T.Parallel(64, 64):
                    qs = aux_ro[1, i] * scale
                    ki = aux_ro[2, i]
                    W0_sh[i, d] = T.Cast(bf, T.Cast(accum, W0_sh[i, d]) * qs)
                    W1_sh[i, d] = T.Cast(bf, T.Cast(accum, W1_sh[i, d]) * qs)
                    K0_sh[i, d] = T.Cast(bf, T.Cast(accum, K0_sh[i, d]) * ki)
                    T_sh[i, d] = T.Cast(bf, T.Cast(accum, T_sh[i, d]) * ki)
            else:
                if tid < 64:
                    aux_ro[1, tid] = 1.0
                    aux_ro[2, tid] = 1.0
                    Q_inv[bx, hx, t_base + tid] = 1.0
                    K_inv[bx, hx, t_base + tid] = 1.0
                for i, d in T.Parallel(64, 64):
                    W0_sh[i, d] = T.Cast(bf, T.Cast(accum, W0_sh[i, d]) * scale)
                    W1_sh[i, d] = T.Cast(bf, T.Cast(accum, W1_sh[i, d]) * scale)
            T.sync_threads()

            # Single pure-dtype uint4 burst: Q_hat[0:128], K_hat[0:128] stores + Decay[0:64] load + F0/F1 stash!
            for i, d in T.Parallel(64, 64):
                Q_hat[bx, hx, t_base + i, d] = W0_sh[i, d]
                Q_hat[bx, hx, t_base + i, 64 + d] = W1_sh[i, d]
                K_hat[bx, hx, t_base + i, d] = K0_sh[i, d]
                K_hat[bx, hx, t_base + i, 64 + d] = T_sh[i, d]
            for i, d in T.Parallel(64, 64):
                F0[i, d] = T.Cast(accum, W1_sh[i, d])
                F1[i, d] = T.Cast(accum, T_sh[i, d])
            if l_aligned:
                for i, d in T.Parallel(64, 64):
                    G_s[i, d] = Decay[bx, hx, t_base + i, d]
            else:
                for i, d in T.Parallel(64, 64):
                    t = t_base + i
                    G_s[i, d] = T.if_then_else(aux_i32_sh[1, i] != 0, Decay[bx, hx, T.min(t, L - 1), d], 0.0)
            T.sync_threads()

            # 2. 4-wide ILP T.serial(8) G_cs[0:64] prefix sum in swizzled G_s + half-CTA Pass 2!
            cs_acc = 0.0
            for i_cs in T.serial(8):
                r_cs = row_base + i_cs * 4
                v0 = G_s[r_cs, d_cs]
                v1 = G_s[r_cs + 1, d_cs]
                v2 = G_s[r_cs + 2, d_cs]
                v3 = G_s[r_cs + 3, d_cs]
                v0 = cs_acc + v0
                v1 = v0 + v1
                v2 = v1 + v2
                v3 = v2 + v3
                G_s[r_cs, d_cs] = v0
                G_s[r_cs + 1, d_cs] = v1
                G_s[r_cs + 2, d_cs] = v2
                G_s[r_cs + 3, d_cs] = v3
                cs_acc = v3
            aux_rw[h_cs, d_cs] = cs_acc
            T.sync_threads()
            if tid >= 64:
                d_c0 = tid - 64
                carry_cs0 = aux_rw[0, d_c0]
                for i_cs in T.serial(8):
                    r_cs = 32 + i_cs * 4
                    v0 = G_s[r_cs, d_c0] + carry_cs0
                    v1 = G_s[r_cs + 1, d_c0] + carry_cs0
                    v2 = G_s[r_cs + 2, d_c0] + carry_cs0
                    v3 = G_s[r_cs + 3, d_c0] + carry_cs0
                    G_s[r_cs, d_c0] = v0
                    G_s[r_cs + 1, d_c0] = v1
                    G_s[r_cs + 2, d_c0] = v2
                    G_s[r_cs + 3, d_c0] = v3
            T.sync_threads()
            if tid < 64:
                g_hi = G_s[0, tid]
                g_lo = G_s[63, tid]
                g_mid0 = 0.5 * (g_hi + g_lo)
                aux_ro[3, tid] = g_mid0
                aux_rw[2, tid] = T.exp2(T.max(T.min(g_mid0 * log2e, 0.0), -115.0))
                aux_rw[3, tid] = T.max(T.abs(g_hi - g_lo), -g_lo) * log2e
            T.sync_threads()

            # 3a. kb = 0: W0_sh=Q_hat0, K0_sh=K_hat0 -> W1_sh=Q0*ep0, T_sh=K0*em0 -> B_tmem (Attn_qk0)!
            for i, d in T.Parallel(64, 64):
                gv = G_s[i, d]
                gl2 = T.max(T.min((gv - aux_ro[3, d]) * log2e, 115.0), -115.0)
                ep = T.exp2(gl2)
                em = 1.0 / ep
                W1_sh[i, d] = T.Cast(bf, T.Cast(accum, W0_sh[i, d]) * ep)
                T_sh[i, d] = T.Cast(bf, T.Cast(accum, K0_sh[i, d]) * em)
            T.sync_threads()
            T.tcgen05_gemm(W1_sh, T_sh, B_tmem, transpose_B=True, clear_accum=True, mbar=mbar_b0[0])
            for i, d in T.Parallel(64, 64):
                G_cs[bx, hx, t_base + i, d] = G_s[i, d]
            T.mbarrier_wait_parity(mbar_b0[0], 0)
            T.sync_threads()

            # W0_sh (Q_hat0) is NOW DEAD -> W0_sh = K_beg0 (RESIDENT!), W1_sh = K0*beta*ep0!
            for i, d in T.Parallel(64, 64):
                gv = G_s[i, d]
                gl2 = T.max(T.min((gv - aux_ro[3, d]) * log2e, 115.0), -115.0)
                ep = T.exp2(gl2)
                eg = ep * aux_rw[2, d]
                kb = T.Cast(accum, K0_sh[i, d]) * aux_ro[0, i]
                W1_sh[i, d] = T.Cast(bf, kb * ep)
                W0_sh[i, d] = T.Cast(bf, kb * eg)
            T.sync_threads()
            # Fire A_tmem (A_raw0) OVERLAPPED with pure uint4 LDG.128 Decay[64:128] -> G_s!
            T.tcgen05_gemm(W1_sh, T_sh, A_tmem, transpose_B=True, clear_accum=True, mbar=mbar_a0[0])
            if l_aligned:
                for i, d in T.Parallel(64, 64):
                    G_s[i, d] = Decay[bx, hx, t_base + i, 64 + d]
            else:
                for i, d in T.Parallel(64, 64):
                    t = t_base + i
                    G_s[i, d] = T.if_then_else(aux_i32_sh[1, i] != 0, Decay[bx, hx, T.min(t, L - 1), 64 + d], 0.0)
            T.mbarrier_wait_parity(mbar_a0[0], 0)
            T.sync_threads()

            # 3b. kb = 1: 4-wide ILP T.serial(8) G_cs[64:128] prefix sum in swizzled G_s + half-CTA Pass 2!
            cs_acc = 0.0
            for i_cs in T.serial(8):
                r_cs = row_base + i_cs * 4
                v0 = G_s[r_cs, d_cs]
                v1 = G_s[r_cs + 1, d_cs]
                v2 = G_s[r_cs + 2, d_cs]
                v3 = G_s[r_cs + 3, d_cs]
                v0 = cs_acc + v0
                v1 = v0 + v1
                v2 = v1 + v2
                v3 = v2 + v3
                G_s[r_cs, d_cs] = v0
                G_s[r_cs + 1, d_cs] = v1
                G_s[r_cs + 2, d_cs] = v2
                G_s[r_cs + 3, d_cs] = v3
                cs_acc = v3
            aux_rw[h_cs, d_cs] = cs_acc
            T.sync_threads()
            if tid >= 64:
                d_c1 = tid - 64
                carry_cs1 = aux_rw[0, d_c1]
                for i_cs in T.serial(8):
                    r_cs = 32 + i_cs * 4
                    v0 = G_s[r_cs, d_c1] + carry_cs1
                    v1 = G_s[r_cs + 1, d_c1] + carry_cs1
                    v2 = G_s[r_cs + 2, d_c1] + carry_cs1
                    v3 = G_s[r_cs + 3, d_c1] + carry_cs1
                    G_s[r_cs, d_c1] = v0
                    G_s[r_cs + 1, d_c1] = v1
                    G_s[r_cs + 2, d_c1] = v2
                    G_s[r_cs + 3, d_c1] = v3
            T.sync_threads()
            if tid < 64:
                g_hi = G_s[0, tid]
                g_lo = G_s[63, tid]
                g_mid1 = 0.5 * (g_hi + g_lo)
                aux_rw[2, tid] = g_mid1
                aux_ro[3, tid] = T.exp2(T.max(T.min(g_mid1 * log2e, 0.0), -115.0))
                aux_rw[3, tid] = T.max(aux_rw[3, tid], T.max(T.abs(g_hi - g_lo), -g_lo) * log2e)
            T.sync_threads()

            # F0=Q_hat1, F1=K_hat1 -> ONE 1-exp2 loop populates K0_sh, W1_sh, T_sh & F1=K_beg1!
            for i, d in T.Parallel(64, 64):
                gv = G_s[i, d]
                gl2 = T.max(T.min((gv - aux_rw[2, d]) * log2e, 115.0), -115.0)
                ep = T.exp2(gl2)
                em = 1.0 / ep
                eg = ep * aux_ro[3, d]
                kv = F1[i, d]
                kb = kv * aux_ro[0, i]
                K0_sh[i, d] = T.Cast(bf, kb * ep)
                W1_sh[i, d] = T.Cast(bf, F0[i, d] * ep)
                T_sh[i, d] = T.Cast(bf, kv * em)
                F1[i, d] = kb * eg
            T.sync_threads()
            # Fire BOTH kb=1 MMAs back-to-back, OVERLAPPED with G_cs[64:128] store + span_v/NeedsFix!
            T.tcgen05_gemm(K0_sh, T_sh, A_tmem, transpose_B=True, clear_accum=False, mbar=mbar_a1[0])
            T.tcgen05_gemm(W1_sh, T_sh, B_tmem, transpose_B=True, clear_accum=False, mbar=mbar_b1[0])
            for i, d in T.Parallel(64, 64):
                G_cs[bx, hx, t_base + i, 64 + d] = G_s[i, d]
            span_v = 0.0
            for di in T.serial(64):
                span_v = T.max(span_v, aux_rw[3, di])
            if tid == 0:
                NeedsFix[bx, hx, cx] = T.if_then_else(span_v > 100.0, 1, 0)
            T.mbarrier_wait_parity(mbar_a1[0], 0)
            T.mbarrier_wait_parity(mbar_b1[0], 0)
            T.sync_threads()

            # Stage K_beg1 -> W1_sh (RESIDENT until Step 6!); drain A_tmem -> F0, B_tmem -> F1!
            for i, d in T.Parallel(64, 64):
                W1_sh[i, d] = T.Cast(bf, F1[i, d])
            T.copy(A_tmem, F0)
            T.copy(B_tmem, F1)
            for i, j in T.Parallel(64, 64):
                va0 = T.if_then_else(i > j, F0[i, j], 0.0)
                vq0 = T.if_then_else(i >= j, F1[i, j], 0.0)
                if use_seg:
                    same = aux_i32_sh[0, i] == aux_i32_sh[0, j]
                    va0 = T.if_then_else(same, va0, 0.0)
                    vq0 = T.if_then_else(same, vq0, 0.0)
                G_s[i, j] = va0
                K0_sh[i, j] = T.Cast(bf, vq0)
                T_sh[i, j] = T.Cast(bf, T.if_then_else(i == j, 1.0, 0.0))
            T.sync_threads()
            for i, j in T.Parallel(64, 64):
                Attn_qk[bx, hx, t_base + i, j] = K0_sh[i, j]

            # 5a-i. Straight-line branchless 8x8 FP32 inverse -> disjoint G_s[0:16, 32:64] & T_sh!
            #       (G_s holds strictly lower-triangular A, so rows 0..23 x cols 32..63 are 100% DISJOINT!)
            if tid < 64:
                b8 = tid // 8
                c8 = tid % 8
                base8 = b8 * 8
                inv_r_off = (b8 // 4) * 8
                inv_c_off = 32 + (b8 % 4) * 8 + c8
                v0 = T.if_then_else(c8 == 0, 1.0, 0.0)
                v1 = T.if_then_else(c8 == 1, 1.0, -(G_s[base8 + 1, base8] * v0))
                v2 = T.if_then_else(c8 == 2, 1.0, -(G_s[base8 + 2, base8] * v0 + G_s[base8 + 2, base8 + 1] * v1))
                v3 = T.if_then_else(
                    c8 == 3,
                    1.0,
                    -(G_s[base8 + 3, base8] * v0 + G_s[base8 + 3, base8 + 1] * v1 + G_s[base8 + 3, base8 + 2] * v2),
                )
                v4 = T.if_then_else(
                    c8 == 4,
                    1.0,
                    -(
                        G_s[base8 + 4, base8] * v0
                        + G_s[base8 + 4, base8 + 1] * v1
                        + G_s[base8 + 4, base8 + 2] * v2
                        + G_s[base8 + 4, base8 + 3] * v3
                    ),
                )
                v5 = T.if_then_else(
                    c8 == 5,
                    1.0,
                    -(
                        G_s[base8 + 5, base8] * v0
                        + G_s[base8 + 5, base8 + 1] * v1
                        + G_s[base8 + 5, base8 + 2] * v2
                        + G_s[base8 + 5, base8 + 3] * v3
                        + G_s[base8 + 5, base8 + 4] * v4
                    ),
                )
                v6 = T.if_then_else(
                    c8 == 6,
                    1.0,
                    -(
                        G_s[base8 + 6, base8] * v0
                        + G_s[base8 + 6, base8 + 1] * v1
                        + G_s[base8 + 6, base8 + 2] * v2
                        + G_s[base8 + 6, base8 + 3] * v3
                        + G_s[base8 + 6, base8 + 4] * v4
                        + G_s[base8 + 6, base8 + 5] * v5
                    ),
                )
                v7 = T.if_then_else(
                    c8 == 7,
                    1.0,
                    -(
                        G_s[base8 + 7, base8] * v0
                        + G_s[base8 + 7, base8 + 1] * v1
                        + G_s[base8 + 7, base8 + 2] * v2
                        + G_s[base8 + 7, base8 + 3] * v3
                        + G_s[base8 + 7, base8 + 4] * v4
                        + G_s[base8 + 7, base8 + 5] * v5
                        + G_s[base8 + 7, base8 + 6] * v6
                    ),
                )
                G_s[inv_r_off + 0, inv_c_off] = v0
                G_s[inv_r_off + 1, inv_c_off] = v1
                G_s[inv_r_off + 2, inv_c_off] = v2
                G_s[inv_r_off + 3, inv_c_off] = v3
                G_s[inv_r_off + 4, inv_c_off] = v4
                G_s[inv_r_off + 5, inv_c_off] = v5
                G_s[inv_r_off + 6, inv_c_off] = v6
                G_s[inv_r_off + 7, inv_c_off] = v7
                T_sh[base8 + 1, base8 + c8] = T.Cast(bf, v1)
                T_sh[base8 + 2, base8 + c8] = T.Cast(bf, v2)
                T_sh[base8 + 3, base8 + c8] = T.Cast(bf, v3)
                T_sh[base8 + 4, base8 + c8] = T.Cast(bf, v4)
                T_sh[base8 + 5, base8 + c8] = T.Cast(bf, v5)
                T_sh[base8 + 6, base8 + c8] = T.Cast(bf, v6)
                T_sh[base8 + 7, base8 + c8] = T.Cast(bf, v7)
            T.sync_threads()

            # 5a-ii. Disjoint 8->16 merge (Inv_t in G_s[0:16, 32:64] -> Inv_a in G_s[16:24, 32:64] -> T_sh!).
            b16_0 = (tid // 8) % 4
            r8_0 = (tid // 32) * 2
            c8_0 = tid % 8
            base16_0 = b16_0 * 16
            t0_r_off = (b16_0 // 2) * 8
            t0_c_off = 32 + (b16_0 % 2) * 16 + c8_0
            t1_c_base = 32 + (b16_0 % 2) * 16 + 8
            inv_acc = 0.0
            inv_acc2 = 0.0
            for m8 in T.serial(8):
                t8_c = G_s[t0_r_off + m8, t0_c_off]
                inv_acc = inv_acc + G_s[base16_0 + 8 + r8_0, base16_0 + m8] * t8_c
                inv_acc2 = inv_acc2 + G_s[base16_0 + 8 + r8_0 + 1, base16_0 + m8] * t8_c
            G_s[16 + r8_0, 32 + b16_0 * 8 + c8_0] = inv_acc
            G_s[16 + r8_0 + 1, 32 + b16_0 * 8 + c8_0] = inv_acc2
            T.sync_threads()
            inv_acc = 0.0
            inv_acc2 = 0.0
            for m8 in T.serial(8):
                a8_c = G_s[16 + m8, 32 + b16_0 * 8 + c8_0]
                inv_acc = inv_acc - G_s[t0_r_off + r8_0, t1_c_base + m8] * a8_c
                inv_acc2 = inv_acc2 - G_s[t0_r_off + r8_0 + 1, t1_c_base + m8] * a8_c
            T_sh[base16_0 + 8 + r8_0, base16_0 + c8_0] = T.Cast(bf, inv_acc)
            T_sh[base16_0 + 8 + r8_0 + 1, base16_0 + c8_0] = T.Cast(bf, inv_acc2)
            # Also pack A_off16 -> K0_sh (K0_sh finished Attn_qk store before 5a-i sync!).
            for i, j in T.Parallel(64, 64):
                is_off16 = (((i >> 4) == 1) & ((j >> 4) == 0)) | (((i >> 4) == 3) & ((j >> 4) == 2))
                K0_sh[i, j] = T.Cast(bf, T.if_then_else(is_off16, G_s[i, j], 0.0))
            T.sync_threads()

            # 5b. 16->32 on tcgen05 Tensor Cores (2 MMAs; GDR v6 idiom: T.copy reads TMEM directly after mbar wait).
            T.tcgen05_gemm(K0_sh, T_sh, A_tmem, clear_accum=True, mbar=mbar_i0[0])
            T.mbarrier_wait_parity(mbar_i0[0], 0)
            T.copy(A_tmem, F0)
            for i, j in T.Parallel(64, 64):
                K0_sh[i, j] = T.Cast(bf, -F0[i, j])
            T.sync_threads()
            T.tcgen05_gemm(T_sh, K0_sh, A_tmem, clear_accum=True, mbar=mbar_i1[0])
            T.mbarrier_wait_parity(mbar_i1[0], 0)
            T.copy(A_tmem, F0)
            # Ping-pong: K0_sh = T_diag32 (= T_diag16 + T16_off), then T_sh = A[32:64, 0:32]!
            for i, j in T.Parallel(64, 64):
                K0_sh[i, j] = T.Cast(bf, T.Cast(accum, T_sh[i, j]) + F0[i, j])
            T.sync_threads()
            for i, j in T.Parallel(64, 64):
                T_sh[i, j] = T.Cast(bf, T.if_then_else((i >= 32) & (j < 32), G_s[i, j], 0.0))
            T.sync_threads()

            # 5c. 32->64 on tcgen05 Tensor Cores (2 MMAs; computes T_sh = T & resident F1 = T_u = T @ diag(beta)!).
            T.tcgen05_gemm(T_sh, K0_sh, A_tmem, clear_accum=True, mbar=mbar_i2[0])
            T.mbarrier_wait_parity(mbar_i2[0], 0)
            T.copy(A_tmem, F0)
            for i, j in T.Parallel(64, 64):
                T_sh[i, j] = T.Cast(bf, -F0[i, j])
            T.sync_threads()
            T.tcgen05_gemm(K0_sh, T_sh, A_tmem, clear_accum=True, mbar=mbar_i3[0])
            T.mbarrier_wait_parity(mbar_i3[0], 0)
            T.copy(A_tmem, F0)
            for i, j in T.Parallel(64, 64):
                t_val = T.Cast(accum, K0_sh[i, j]) + F0[i, j]
                T_sh[i, j] = T.Cast(bf, t_val)
                F1[i, j] = t_val * aux_ro[0, j]
            T.sync_threads()

            # 6. Fire W = T @ K_beg[0:128] (resident W0_sh/W1_sh!) OVERLAPPED with 100% pure-dtype uint4
            #    STG.128 T_mat + pure uint4 LDG.128 V[0:64] -> K0_sh!
            T.tcgen05_gemm(T_sh, W0_sh, A_tmem, clear_accum=True, mbar=mbar_w0[0])
            T.tcgen05_gemm(T_sh, W1_sh, B_tmem, clear_accum=True, mbar=mbar_w1[0])
            for i, j in T.Parallel(64, 64):
                T_mat[bx, hx, t_base + i, j] = T_sh[i, j]
            if l_aligned:
                if ts == bf:
                    for i, d in T.Parallel(64, 64):
                        K0_sh[i, d] = V[bx, hx, t_base + i, d]
                else:
                    for i, d in T.Parallel(64, 64):
                        K0_sh[i, d] = T.Cast(bf, V[bx, hx, t_base + i, d])
            else:
                for i, d in T.Parallel(64, 64):
                    t = t_base + i
                    tc = T.min(t, L - 1)
                    is_live = aux_i32_sh[1, i] != 0
                    K0_sh[i, d] = T.if_then_else(is_live, T.Cast(bf, V[bx, hx, tc, d]), T.Cast(bf, 0.0))
            T.mbarrier_wait_parity(mbar_w0[0], 0)
            T.mbarrier_wait_parity(mbar_w1[0], 0)
            T.sync_threads()

            # Stage T_u (F1) -> T_sh, W0 -> W0_sh, W1 -> W1_sh (ALL pure bf16 for 100% uint4 STG.128!).
            T.copy(A_tmem, F0)
            for i, d in T.Parallel(64, 64):
                T_sh[i, d] = T.Cast(bf, F1[i, d])
                W0_sh[i, d] = T.Cast(bf, F0[i, d])
            T.copy(B_tmem, F1)
            for i, d in T.Parallel(64, 64):
                W1_sh[i, d] = T.Cast(bf, F1[i, d])
            T.sync_threads()

            # 7a. Fire U0 = T_u @ V0 OVERLAPPED with BOTH 100% pure-dtype uint4 STG.128 W[0:128] stores!
            T.tcgen05_gemm(T_sh, K0_sh, A_tmem, clear_accum=True, mbar=mbar_u0[0])
            for i, d in T.Parallel(64, 64):
                W[bx, hx, t_base + i, d] = W0_sh[i, d]
                W[bx, hx, t_base + i, 64 + d] = W1_sh[i, d]
            T.mbarrier_wait_parity(mbar_u0[0], 0)
            T.sync_threads()

            # Stage U0 -> W0_sh IN PARALLEL with pure uint4 LDG.128 V[64:128] -> K0_sh!
            T.copy(A_tmem, F0)
            for i, d in T.Parallel(64, 64):
                W0_sh[i, d] = T.Cast(bf, F0[i, d])
            if l_aligned:
                if ts == bf:
                    for i, d in T.Parallel(64, 64):
                        K0_sh[i, d] = V[bx, hx, t_base + i, 64 + d]
                else:
                    for i, d in T.Parallel(64, 64):
                        K0_sh[i, d] = T.Cast(bf, V[bx, hx, t_base + i, 64 + d])
            else:
                for i, d in T.Parallel(64, 64):
                    t = t_base + i
                    tc = T.min(t, L - 1)
                    is_live = aux_i32_sh[1, i] != 0
                    K0_sh[i, d] = T.if_then_else(is_live, T.Cast(bf, V[bx, hx, tc, 64 + d]), T.Cast(bf, 0.0))
            T.sync_threads()

            # 7b. Fire U1 = T_u @ V1 OVERLAPPED with pure uint4 STG.128 U[0:64] -> stage & emit U[64:128]!
            T.tcgen05_gemm(T_sh, K0_sh, B_tmem, clear_accum=True, mbar=mbar_u1[0])
            for i, d in T.Parallel(64, 64):
                U[bx, hx, t_base + i, d] = W0_sh[i, d]
            T.mbarrier_wait_parity(mbar_u1[0], 0)
            T.sync_threads()
            T.copy(B_tmem, F1)
            for i, d in T.Parallel(64, 64):
                W1_sh[i, d] = T.Cast(bf, F1[i, d])
            T.sync_threads()
            for i, d in T.Parallel(64, 64):
                U[bx, hx, t_base + i, 64 + d] = W1_sh[i, d]

    return kda_chunk_wy_prep_sm100_tmem


def make_kda_chunk_wy_prep_dyadic_fixup_128_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    use_seg: bool,
    dtype,
    inter_dtype="bfloat16",
    threads: int = 128,
):
    """Persistent <=148-CTA Blackwell SM100 exact-FP32 fixup for rare ``span > 100.0`` WY prep chunks.

    Exits in ~4-5 microseconds when all ``NeedsFix == 0``; for flagged chunks, computes the
    unconditionally overflow-free exact FP32 pairwise contractions ``(A, Attn_qk)``, exact FP32
    ``(I + A)^{-1}``, ``W``, and ``U`` (compiles in ~5s with zero unrolled dyadic bloat).
    """
    ts = _dtype_str(dtype)
    bf = "bfloat16"
    accum = "float32"
    inter_ts = _dtype_str(inter_dtype) if inter_dtype is not None else bf
    log2e = _LOG2E
    B, H, L, Kd, Vd = int(batch), int(num_heads), int(seq_len), int(k_dim), int(v_dim)
    BT = int(block_t)
    eff_threads = int(threads)
    NC = (L + BT - 1) // BT
    S_pad = NC * BT
    total_chunks = B * H * NC
    num_ctas = min(total_chunks, 148)
    steps_per_cta = (total_chunks + num_ctas - 1) // num_ctas
    scan_passes = (steps_per_cta + eff_threads - 1) // eff_threads
    l_aligned = (not use_seg) and ((L % BT) == 0)
    lr_shape = (B, S_pad) if use_seg else (B, H, L, Kd)
    lr_dtype = "int32" if use_seg else ts

    @T.prim_func
    def kda_chunk_wy_prep_dyadic_fixup_128_sm100_tmem(
        V: T.Tensor((B, H, L, Vd), ts),
        Beta: T.Tensor((B, H, L), accum),
        Q_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        Valid: T.Tensor(lr_shape, lr_dtype),
        NeedsFix: T.Tensor((B, H, NC), "int32"),
        W_in: T.Tensor((B, H, S_pad, Kd), inter_ts),
        U_in: T.Tensor((B, H, S_pad, Vd), inter_ts),
        T_mat_in: T.Tensor((B, H, S_pad, BT), inter_ts),
        Attn_qk_in: T.Tensor((B, H, S_pad, BT), inter_ts),
        W: T.Tensor((B, H, S_pad, Kd), inter_ts),
        U: T.Tensor((B, H, S_pad, Vd), inter_ts),
        T_mat: T.Tensor((B, H, S_pad, BT), inter_ts),
        Attn_qk: T.Tensor((B, H, S_pad, BT), inter_ts),
    ):
        with T.Kernel(num_ctas, threads=eff_threads) as cta_id:
            tid = T.get_thread_binding(0)

            # flag_sh is exact 1024B so every subsequent 2D SMEM tile lands at base % 1024 == 0!
            flag_sh = T.alloc_shared((256,), "int32")
            W0_sh = T.alloc_shared((64, 64), bf)
            W1_sh = T.alloc_shared((64, 64), bf)
            K0_sh = T.alloc_shared((64, 64), bf)
            K1_sh = T.alloc_shared((64, 64), bf)
            T_sh = T.alloc_shared((64, 64), bf)
            A_s = T.alloc_shared((64, 64), accum)
            T_s = T.alloc_shared((64, 64), accum)
            aux_f32_sh = T.alloc_shared((4, 64), accum)
            if not l_aligned:
                aux_i32_sh = T.alloc_shared((4, 64), "int32")

            A_tmem = T.alloc_tmem((64, 64), accum)
            B_tmem = T.alloc_tmem((64, 64), accum)
            mbar_w0 = T.alloc_barrier(1)
            mbar_w1 = T.alloc_barrier(1)
            mbar_u0 = T.alloc_barrier(1)
            mbar_u1 = T.alloc_barrier(1)
            p_w0 = T.alloc_var("int32")
            p_w0 = 0
            p_w1 = T.alloc_var("int32")
            p_w1 = 0
            p_u0 = T.alloc_var("int32")
            p_u0 = 0
            p_u1 = T.alloc_var("int32")
            p_u1 = 0

            local_any = T.alloc_var("int32")
            cta_any = T.alloc_var("int32")
            inv_acc = T.alloc_var(accum)
            inv_acc2 = T.alloc_var(accum)
            acc_a = T.alloc_var(accum)
            acc_q = T.alloc_var(accum)
            v0 = T.alloc_var(accum)
            v1 = T.alloc_var(accum)
            v2 = T.alloc_var(accum)
            v3 = T.alloc_var(accum)
            v4 = T.alloc_var(accum)
            v5 = T.alloc_var(accum)
            v6 = T.alloc_var(accum)
            v7 = T.alloc_var(accum)

            loc_a = T.alloc_local((32,), accum)
            loc_q = T.alloc_local((32,), accum)
            F0 = T.alloc_fragment((64, 64), accum)
            F1 = T.alloc_fragment((64, 64), accum)

            # Fast L2-resident flag scan: exits immediately when all NeedsFix == 0 (~4-5 us).
            local_any = 0
            for p_scan in T.serial(scan_passes):
                step_s = p_scan * eff_threads + tid
                if step_s < steps_per_cta:
                    idx_s = cta_id + step_s * num_ctas
                    if idx_s < total_chunks:
                        bx_s = idx_s // (H * NC)
                        rem_s = idx_s % (H * NC)
                        hx_s = rem_s // NC
                        cx_s = rem_s % NC
                        local_any = local_any | NeedsFix[bx_s, hx_s, cx_s]
            flag_sh[tid] = local_any
            T.sync_threads()
            cta_any = 0
            for k_scan in T.serial(eff_threads):
                cta_any = cta_any | flag_sh[k_scan]
            has_work = T.if_then_else(cta_any != 0, 1, 0)

            for _do in T.serial(has_work):
                for step in T.serial(steps_per_cta):
                    idx = cta_id + step * num_ctas
                    idx_c = T.min(idx, total_chunks - 1)
                    bx = idx_c // (H * NC)
                    rem = idx_c % (H * NC)
                    hx = rem // NC
                    cx = rem % NC
                    do_chunk = T.if_then_else((idx < total_chunks) & (NeedsFix[bx, hx, cx] != 0), 1, 0)
                    for _run in T.serial(do_chunk):
                        t_base = cx * BT
                        if tid < 64:
                            t = t_base + tid
                            if use_seg:
                                aux_i32_sh[0, tid] = LocalRun[bx, t]
                                live_i = Valid[bx, t]
                                aux_i32_sh[1, tid] = live_i
                                aux_f32_sh[0, tid] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
                            elif l_aligned:
                                aux_f32_sh[0, tid] = Beta[bx, hx, t]
                            else:
                                aux_i32_sh[0, tid] = 0
                                live_i = T.if_then_else(t < L, 1, 0)
                                aux_i32_sh[1, tid] = live_i
                                aux_f32_sh[0, tid] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
                        # Load all G_cs, Q_hat, K_hat [0:128] once -> scalar tid-indexed exact FP32 contraction!
                        for i, d in T.Parallel(64, 64):
                            A_s[i, d] = G_cs[bx, hx, t_base + i, d]
                            T_s[i, d] = G_cs[bx, hx, t_base + i, 64 + d]
                            W0_sh[i, d] = Q_hat[bx, hx, t_base + i, d]
                            W1_sh[i, d] = Q_hat[bx, hx, t_base + i, 64 + d]
                            K0_sh[i, d] = K_hat[bx, hx, t_base + i, d]
                            K1_sh[i, d] = K_hat[bx, hx, t_base + i, 64 + d]
                        T.sync_threads()

                        j_fx = tid % 64
                        h_fx = tid // 64
                        for ri in T.serial(32):
                            i_fx = h_fx * 32 + ri
                            acc_q = 0.0
                            acc_a = 0.0
                            if i_fx >= j_fx:
                                bi = aux_f32_sh[0, i_fx]
                                strict_f = T.if_then_else(i_fx > j_fx, 1.0, 0.0)
                                for d in T.serial(64):
                                    e0 = T.exp2(T.min(A_s[i_fx, d] - A_s[j_fx, d], 0.0) * log2e)
                                    ke0 = T.Cast(accum, K0_sh[j_fx, d]) * e0
                                    acc_q = acc_q + T.Cast(accum, W0_sh[i_fx, d]) * ke0
                                    acc_a = acc_a + T.Cast(accum, K0_sh[i_fx, d]) * bi * ke0 * strict_f
                                    e1 = T.exp2(T.min(T_s[i_fx, d] - T_s[j_fx, d], 0.0) * log2e)
                                    ke1 = T.Cast(accum, K1_sh[j_fx, d]) * e1
                                    acc_q = acc_q + T.Cast(accum, W1_sh[i_fx, d]) * ke1
                                    acc_a = acc_a + T.Cast(accum, K1_sh[i_fx, d]) * bi * ke1 * strict_f
                            loc_q[ri] = acc_q
                            loc_a[ri] = acc_a
                        T.sync_threads()

                        # Emit A_s, T_s, T_sh (= Attn_qk) and K_beg0/K_beg1 -> W0_sh/W1_sh
                        for i, d in T.Parallel(64, 64):
                            bi = aux_f32_sh[0, i]
                            W0_sh[i, d] = T.Cast(
                                bf,
                                T.Cast(accum, K0_sh[i, d]) * bi * T.exp2(T.min(A_s[i, d], 0.0) * log2e),
                            )
                            W1_sh[i, d] = T.Cast(
                                bf,
                                T.Cast(accum, K1_sh[i, d]) * bi * T.exp2(T.min(T_s[i, d], 0.0) * log2e),
                            )
                        T.sync_threads()
                        for ri in T.serial(32):
                            i_fx = h_fx * 32 + ri
                            va0 = loc_a[ri]
                            vq0 = loc_q[ri]
                            if use_seg:
                                same = aux_i32_sh[0, i_fx] == aux_i32_sh[0, j_fx]
                                A_s[i_fx, j_fx] = T.if_then_else(same, va0, 0.0)
                                T_sh[i_fx, j_fx] = T.Cast(bf, T.if_then_else(same, vq0, 0.0))
                            else:
                                A_s[i_fx, j_fx] = va0
                                T_sh[i_fx, j_fx] = T.Cast(bf, vq0)
                            T_s[i_fx, j_fx] = T.if_then_else(i_fx == j_fx, 1.0, 0.0)
                        T.sync_threads()
                        for i, j in T.Parallel(64, 64):
                            Attn_qk[bx, hx, t_base + i, j] = T_sh[i, j]

                        # Exact FP32 branchless 8x8 -> 16 -> 32 -> 64 inversion
                        if tid < 64:
                            b8 = tid // 8
                            c8 = tid % 8
                            base8 = b8 * 8
                            v0 = T.if_then_else(c8 == 0, 1.0, 0.0)
                            v1 = T.if_then_else(c8 == 1, 1.0, -(A_s[base8 + 1, base8] * v0))
                            v2 = T.if_then_else(
                                c8 == 2, 1.0, -(A_s[base8 + 2, base8] * v0 + A_s[base8 + 2, base8 + 1] * v1)
                            )
                            v3 = T.if_then_else(
                                c8 == 3,
                                1.0,
                                -(
                                    A_s[base8 + 3, base8] * v0
                                    + A_s[base8 + 3, base8 + 1] * v1
                                    + A_s[base8 + 3, base8 + 2] * v2
                                ),
                            )
                            v4 = T.if_then_else(
                                c8 == 4,
                                1.0,
                                -(
                                    A_s[base8 + 4, base8] * v0
                                    + A_s[base8 + 4, base8 + 1] * v1
                                    + A_s[base8 + 4, base8 + 2] * v2
                                    + A_s[base8 + 4, base8 + 3] * v3
                                ),
                            )
                            v5 = T.if_then_else(
                                c8 == 5,
                                1.0,
                                -(
                                    A_s[base8 + 5, base8] * v0
                                    + A_s[base8 + 5, base8 + 1] * v1
                                    + A_s[base8 + 5, base8 + 2] * v2
                                    + A_s[base8 + 5, base8 + 3] * v3
                                    + A_s[base8 + 5, base8 + 4] * v4
                                ),
                            )
                            v6 = T.if_then_else(
                                c8 == 6,
                                1.0,
                                -(
                                    A_s[base8 + 6, base8] * v0
                                    + A_s[base8 + 6, base8 + 1] * v1
                                    + A_s[base8 + 6, base8 + 2] * v2
                                    + A_s[base8 + 6, base8 + 3] * v3
                                    + A_s[base8 + 6, base8 + 4] * v4
                                    + A_s[base8 + 6, base8 + 5] * v5
                                ),
                            )
                            v7 = T.if_then_else(
                                c8 == 7,
                                1.0,
                                -(
                                    A_s[base8 + 7, base8] * v0
                                    + A_s[base8 + 7, base8 + 1] * v1
                                    + A_s[base8 + 7, base8 + 2] * v2
                                    + A_s[base8 + 7, base8 + 3] * v3
                                    + A_s[base8 + 7, base8 + 4] * v4
                                    + A_s[base8 + 7, base8 + 5] * v5
                                    + A_s[base8 + 7, base8 + 6] * v6
                                ),
                            )
                            T_s[base8 + 1, base8 + c8] = v1
                            T_s[base8 + 2, base8 + c8] = v2
                            T_s[base8 + 3, base8 + c8] = v3
                            T_s[base8 + 4, base8 + c8] = v4
                            T_s[base8 + 5, base8 + c8] = v5
                            T_s[base8 + 6, base8 + c8] = v6
                            T_s[base8 + 7, base8 + c8] = v7
                        T.sync_threads()

                        b16_0 = (tid // 8) % 4
                        r8_0 = (tid // 32) * 2
                        c8_0 = tid % 8
                        base16_0 = b16_0 * 16
                        inv_acc = 0.0
                        inv_acc2 = 0.0
                        for m8 in T.serial(8):
                            t8_c = T_s[base16_0 + m8, base16_0 + c8_0]
                            inv_acc = inv_acc + A_s[base16_0 + 8 + r8_0, base16_0 + m8] * t8_c
                            inv_acc2 = inv_acc2 + A_s[base16_0 + 8 + r8_0 + 1, base16_0 + m8] * t8_c
                        A_s[b16_0 * 8 + r8_0, 32 + c8_0] = inv_acc
                        A_s[b16_0 * 8 + r8_0 + 1, 32 + c8_0] = inv_acc2
                        T.sync_threads()
                        inv_acc = 0.0
                        inv_acc2 = 0.0
                        for m8 in T.serial(8):
                            a8_c = A_s[b16_0 * 8 + m8, 32 + c8_0]
                            inv_acc = inv_acc - T_s[base16_0 + 8 + r8_0, base16_0 + 8 + m8] * a8_c
                            inv_acc2 = inv_acc2 - T_s[base16_0 + 8 + r8_0 + 1, base16_0 + 8 + m8] * a8_c
                        T_s[base16_0 + 8 + r8_0, base16_0 + c8_0] = inv_acc
                        T_s[base16_0 + 8 + r8_0 + 1, base16_0 + c8_0] = inv_acc2
                        T.sync_threads()

                        b16 = tid // 64
                        r16_b = ((tid // 16) % 4) * 4
                        c16 = tid % 16
                        v0 = 0.0
                        v1 = 0.0
                        v2 = 0.0
                        v3 = 0.0
                        for m16 in T.serial(16):
                            t16_c = T_s[b16 * 32 + m16, b16 * 32 + c16]
                            v0 = v0 + A_s[b16 * 32 + 16 + r16_b, b16 * 32 + m16] * t16_c
                            v1 = v1 + A_s[b16 * 32 + 16 + r16_b + 1, b16 * 32 + m16] * t16_c
                            v2 = v2 + A_s[b16 * 32 + 16 + r16_b + 2, b16 * 32 + m16] * t16_c
                            v3 = v3 + A_s[b16 * 32 + 16 + r16_b + 3, b16 * 32 + m16] * t16_c
                        A_s[b16 * 16 + r16_b, 32 + c16] = v0
                        A_s[b16 * 16 + r16_b + 1, 32 + c16] = v1
                        A_s[b16 * 16 + r16_b + 2, 32 + c16] = v2
                        A_s[b16 * 16 + r16_b + 3, 32 + c16] = v3
                        T.sync_threads()
                        v0 = 0.0
                        v1 = 0.0
                        v2 = 0.0
                        v3 = 0.0
                        for m16 in T.serial(16):
                            a16_c = A_s[b16 * 16 + m16, 32 + c16]
                            v0 = v0 - T_s[b16 * 32 + 16 + r16_b, b16 * 32 + 16 + m16] * a16_c
                            v1 = v1 - T_s[b16 * 32 + 16 + r16_b + 1, b16 * 32 + 16 + m16] * a16_c
                            v2 = v2 - T_s[b16 * 32 + 16 + r16_b + 2, b16 * 32 + 16 + m16] * a16_c
                            v3 = v3 - T_s[b16 * 32 + 16 + r16_b + 3, b16 * 32 + 16 + m16] * a16_c
                        T_s[b16 * 32 + 16 + r16_b, b16 * 32 + c16] = v0
                        T_s[b16 * 32 + 16 + r16_b + 1, b16 * 32 + c16] = v1
                        T_s[b16 * 32 + 16 + r16_b + 2, b16 * 32 + c16] = v2
                        T_s[b16 * 32 + 16 + r16_b + 3, b16 * 32 + c16] = v3
                        T.sync_threads()

                        r32_b = (tid // 32) * 8
                        c32 = tid % 32
                        v0 = 0.0
                        v1 = 0.0
                        v2 = 0.0
                        v3 = 0.0
                        v4 = 0.0
                        v5 = 0.0
                        v6 = 0.0
                        v7 = 0.0
                        for m32 in T.serial(32):
                            t32_c = T_s[m32, c32]
                            v0 = v0 + A_s[32 + r32_b, m32] * t32_c
                            v1 = v1 + A_s[32 + r32_b + 1, m32] * t32_c
                            v2 = v2 + A_s[32 + r32_b + 2, m32] * t32_c
                            v3 = v3 + A_s[32 + r32_b + 3, m32] * t32_c
                            v4 = v4 + A_s[32 + r32_b + 4, m32] * t32_c
                            v5 = v5 + A_s[32 + r32_b + 5, m32] * t32_c
                            v6 = v6 + A_s[32 + r32_b + 6, m32] * t32_c
                            v7 = v7 + A_s[32 + r32_b + 7, m32] * t32_c
                        A_s[r32_b, 32 + c32] = v0
                        A_s[r32_b + 1, 32 + c32] = v1
                        A_s[r32_b + 2, 32 + c32] = v2
                        A_s[r32_b + 3, 32 + c32] = v3
                        A_s[r32_b + 4, 32 + c32] = v4
                        A_s[r32_b + 5, 32 + c32] = v5
                        A_s[r32_b + 6, 32 + c32] = v6
                        A_s[r32_b + 7, 32 + c32] = v7
                        T.sync_threads()
                        v0 = 0.0
                        v1 = 0.0
                        v2 = 0.0
                        v3 = 0.0
                        v4 = 0.0
                        v5 = 0.0
                        v6 = 0.0
                        v7 = 0.0
                        for m32 in T.serial(32):
                            a32_c = A_s[m32, 32 + c32]
                            v0 = v0 - T_s[32 + r32_b, 32 + m32] * a32_c
                            v1 = v1 - T_s[32 + r32_b + 1, 32 + m32] * a32_c
                            v2 = v2 - T_s[32 + r32_b + 2, 32 + m32] * a32_c
                            v3 = v3 - T_s[32 + r32_b + 3, 32 + m32] * a32_c
                            v4 = v4 - T_s[32 + r32_b + 4, 32 + m32] * a32_c
                            v5 = v5 - T_s[32 + r32_b + 5, 32 + m32] * a32_c
                            v6 = v6 - T_s[32 + r32_b + 6, 32 + m32] * a32_c
                            v7 = v7 - T_s[32 + r32_b + 7, 32 + m32] * a32_c
                        T_s[32 + r32_b, c32] = v0
                        T_s[32 + r32_b + 1, c32] = v1
                        T_s[32 + r32_b + 2, c32] = v2
                        T_s[32 + r32_b + 3, c32] = v3
                        T_s[32 + r32_b + 4, c32] = v4
                        T_s[32 + r32_b + 5, c32] = v5
                        T_s[32 + r32_b + 6, c32] = v6
                        T_s[32 + r32_b + 7, c32] = v7
                        T.sync_threads()
                        for i, j in T.Parallel(64, 64):
                            T_sh[i, j] = T.Cast(bf, T_s[i, j])
                        T.sync_threads()

                        for i, j in T.Parallel(64, 64):
                            T_mat[bx, hx, t_base + i, j] = T_sh[i, j]
                        T.tcgen05_gemm(T_sh, W0_sh, A_tmem, clear_accum=True, mbar=mbar_w0[0])
                        T.tcgen05_gemm(T_sh, W1_sh, B_tmem, clear_accum=True, mbar=mbar_w1[0])
                        if l_aligned:
                            for i, d in T.Parallel(64, 64):
                                bi = aux_f32_sh[0, i]
                                K0_sh[i, d] = T.Cast(bf, T.Cast(accum, V[bx, hx, t_base + i, d]) * bi)
                                K1_sh[i, d] = T.Cast(bf, T.Cast(accum, V[bx, hx, t_base + i, 64 + d]) * bi)
                        else:
                            for i, d in T.Parallel(64, 64):
                                t = t_base + i
                                tc = T.min(t, L - 1)
                                bi = aux_f32_sh[0, i]
                                is_live = aux_i32_sh[1, i] != 0
                                K0_sh[i, d] = T.Cast(
                                    bf, T.if_then_else(is_live, T.Cast(accum, V[bx, hx, tc, d]) * bi, 0.0)
                                )
                                K1_sh[i, d] = T.Cast(
                                    bf, T.if_then_else(is_live, T.Cast(accum, V[bx, hx, tc, 64 + d]) * bi, 0.0)
                                )
                        T.mbarrier_wait_parity(mbar_w0[0], p_w0)
                        p_w0 = p_w0 ^ 1
                        T.mbarrier_wait_parity(mbar_w1[0], p_w1)
                        p_w1 = p_w1 ^ 1
                        T.sync_threads()

                        T.copy(A_tmem, F0)
                        T.copy(B_tmem, F1)
                        T.sync_threads()
                        T.tcgen05_gemm(T_sh, K0_sh, A_tmem, clear_accum=True, mbar=mbar_u0[0])
                        T.tcgen05_gemm(T_sh, K1_sh, B_tmem, clear_accum=True, mbar=mbar_u1[0])
                        for i, d in T.Parallel(64, 64):
                            W0_sh[i, d] = T.Cast(bf, F0[i, d])
                            W1_sh[i, d] = T.Cast(bf, F1[i, d])
                        T.mbarrier_wait_parity(mbar_u0[0], p_u0)
                        p_u0 = p_u0 ^ 1
                        T.mbarrier_wait_parity(mbar_u1[0], p_u1)
                        p_u1 = p_u1 ^ 1
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            W[bx, hx, t_base + i, d] = W0_sh[i, d]
                            W[bx, hx, t_base + i, 64 + d] = W1_sh[i, d]
                        T.copy(A_tmem, F0)
                        T.copy(B_tmem, F1)
                        for i, d in T.Parallel(64, 64):
                            K0_sh[i, d] = T.Cast(bf, F0[i, d])
                            K1_sh[i, d] = T.Cast(bf, F1[i, d])
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            U[bx, hx, t_base + i, d] = K0_sh[i, d]
                            U[bx, hx, t_base + i, 64 + d] = K1_sh[i, d]
                        T.sync_threads()

    return kda_chunk_wy_prep_dyadic_fixup_128_sm100_tmem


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
    inter_dtype=None,
    super_chunks: int = 1,
    super_pass: int = 0,
    threads: int = 128,
    use_bv32: bool = False,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Stage 2 (per-channel inter-chunk state recurrence).

    Supports both single-pass (``super_chunks=1, super_pass=0``) and 2-pass
    parallel super-chunk prefix scan (``super_chunks=P >= 2, super_pass in {1, 2}``,
    when ``not emit_post_h``) to saturate all 148 B300 SMs across both ``use_seg=False``
    and ``use_seg=True`` (exact segment-reset affine transition).
    """
    bf = "bfloat16"
    accum = "float32"
    inter_ts = _dtype_str(inter_dtype) if inter_dtype is not None else accum
    log2e = _LOG2E
    B, H, L, Kd, Vd = int(batch), int(num_heads), int(seq_len), int(k_dim), int(v_dim)
    BT = int(block_t)
    P = int(super_chunks)
    sp = int(super_pass)
    eff_threads = int(threads)
    if sp not in (0, 1, 2):
        raise ValueError(f"super_pass must be 0, 1, or 2; got {sp}")
    if sp != 0 and (P < 2 or emit_post_h):
        raise ValueError(f"super_pass={sp} requires super_chunks >= 2 and emit_post_h=False; got P={P}")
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
    L_sc = (NC + P - 1) // P
    if sp != 0 and (P - 1) * L_sc >= NC:
        raise ValueError(f"super_chunks={P} has empty trailing super-chunk for NC={NC} (L_sc={L_sc})")
    BV = 64
    has_k1 = Kd == 128
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else inter_ts
    post_shape = (B * NC_out, H, Kd, Vd) if emit_post_h else (1, 1, 1, 1)

    if sp == 1:

        @T.prim_func
        def kda_chunk_state_recurrence_sm100_tmem_p1(
            W: T.Tensor((B, H, S_pad, Kd), inter_ts),
            U: T.Tensor((B, H, S_pad, Vd), inter_ts),
            K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
            G_cs: T.Tensor((B, H, S_pad, Kd), accum),
            LocalRun: T.Tensor(lr_shape, lr_dtype),
            H0: T.Tensor((B, H, Kd, Vd), accum),
            B_out: T.Tensor((B, H, P - 1, Kd, Vd), accum),
            PrevH: T.Tensor((B, H, H_pad, Vd), inter_ts),
            V_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
        ):
            with T.Kernel(Vd // BV, H, B * (P - 1), threads=eff_threads) as (vbx, hx, b_sx):
                T.use_swizzle(panel_size=16)
                v_base = vbx * BV
                bx = b_sx // (P - 1)
                sx = b_sx % (P - 1)
                c_start = sx * L_sc

                H_hi_sh = T.alloc_shared((64, 64), bf)
                W_hi_sh = T.alloc_shared((64, 64), bf)
                V_hi_sh = T.alloc_shared((64, 64), bf)
                Out_sh = T.alloc_shared((64, 64), accum)
                if high_prec:
                    H_lo_sh = T.alloc_shared((64, 64), bf)
                    W_lo_sh = T.alloc_shared((64, 64), bf)
                    V_lo_sh = T.alloc_shared((64, 64), bf)
                aux_f32_sh = T.alloc_shared((4, 64), accum)
                aux_i32_sh = T.alloc_shared((4, 64), "int32")

                acc_tmem = T.alloc_tmem((64, 64), accum)
                mbar_acc = T.alloc_barrier(1)
                p_acc = T.alloc_var("int32")
                p_acc = 0
                if has_k1:
                    acc2_tmem = T.alloc_tmem((64, 64), accum)
                    mbar_b = T.alloc_barrier(1)
                    p_b = T.alloc_var("int32")
                    p_b = 0

                H_f0 = T.alloc_fragment((64, 64), accum)
                if has_k1:
                    H_f1 = T.alloc_fragment((64, 64), accum)
                tmp_f = T.alloc_fragment((64, 64), accum)

                for i, j in T.Parallel(64, 64):
                    Out_sh[i, j] = T.if_then_else(sx == 0, H0[bx, hx, i, v_base + j], 0.0)
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    H_f0[i, j] = Out_sh[i, j]
                if has_k1:
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        Out_sh[i, j] = T.if_then_else(sx == 0, H0[bx, hx, 64 + i, v_base + j], 0.0)
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        H_f1[i, j] = Out_sh[i, j]
                T.sync_threads()

                for lc in T.serial(L_sc):
                    cx = c_start + lc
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

                    for i, j in T.Parallel(64, 64):
                        hv = H_f0[i, j]
                        Out_sh[i, j] = hv
                        hhi = T.Cast(bf, hv)
                        H_hi_sh[i, j] = hhi
                        if high_prec:
                            H_lo_sh[i, j] = T.Cast(bf, hv - T.Cast(accum, hhi))
                    for i, d in T.Parallel(64, 64):
                        wv = T.Cast(accum, W[bx, hx, t_base + i, d])
                        whi = T.Cast(bf, wv)
                        W_hi_sh[i, d] = whi
                        if high_prec:
                            W_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                    T.sync_threads()
                    T.tcgen05_gemm(W_hi_sh, H_hi_sh, acc_tmem, clear_accum=True, mbar=mbar_acc[0])
                    if high_prec:
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(W_hi_sh, H_lo_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(W_lo_sh, H_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                    if sx == 0:
                        for i, j in T.Parallel(64, 64):
                            PrevH[bx, hx, h_base + i, v_base + j] = T.Cast(inter_ts, Out_sh[i, j])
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
                            wv = T.Cast(accum, W[bx, hx, t_base + i, 64 + d])
                            whi = T.Cast(bf, wv)
                            W_hi_sh[i, d] = whi
                            if high_prec:
                                W_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                        T.sync_threads()
                        T.tcgen05_gemm(W_hi_sh, H_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                        if high_prec:
                            T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                            p_acc = p_acc ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(W_hi_sh, H_lo_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                            T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                            p_acc = p_acc ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(W_lo_sh, H_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                        if sx == 0:
                            for i, j in T.Parallel(64, 64):
                                PrevH[bx, hx, h_base + 64 + i, v_base + j] = T.Cast(inter_ts, Out_sh[i, j])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()

                    T.copy(acc_tmem, tmp_f)
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        vp = tmp_f[i, j]
                        if use_seg:
                            vp = T.if_then_else(aux_i32_sh[0, i] == 0, vp, 0.0)
                        vn = T.Cast(accum, U[bx, hx, t_base + i, v_base + j]) - vp
                        Out_sh[i, j] = vn
                        vhi = T.Cast(bf, vn)
                        V_hi_sh[i, j] = vhi
                        if high_prec:
                            V_lo_sh[i, j] = T.Cast(bf, vn - T.Cast(accum, vhi))
                    for i, d in T.Parallel(64, 64):
                        val = T.Cast(accum, K_hat[bx, hx, t_base + i, d]) * T.exp2(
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
                    if high_prec:
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(W_hi_sh, V_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(W_lo_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                    if sx == 0:
                        for i, j in T.Parallel(64, 64):
                            V_new_all[bx, hx, t_base + i, v_base + j] = T.Cast(inter_ts, Out_sh[i, j])
                    for i, j in T.Parallel(64, 64):
                        dec = aux_f32_sh[2, i]
                        if use_seg:
                            dec = T.if_then_else(aux_i32_sh[0, 63] == 0, dec, 0.0)
                        H_f0[i, j] = H_f0[i, j] * dec
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()

                    if has_k1:
                        for i, d in T.Parallel(64, 64):
                            val = T.Cast(accum, K_hat[bx, hx, t_base + i, 64 + d]) * T.exp2(
                                T.min(aux_f32_sh[1, d] - G_cs[bx, hx, t_base + i, 64 + d], 0.0) * log2e
                            )
                            if use_seg:
                                val = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], val, 0.0)
                            khi = T.Cast(bf, val)
                            W_hi_sh[i, d] = khi
                            if high_prec:
                                W_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, khi))
                        T.sync_threads()
                        T.tcgen05_gemm(W_hi_sh, V_hi_sh, acc2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_b[0])
                        if high_prec:
                            T.mbarrier_wait_parity(mbar_b[0], p_b)
                            p_b = p_b ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(
                                W_hi_sh, V_lo_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0]
                            )
                            T.mbarrier_wait_parity(mbar_b[0], p_b)
                            p_b = p_b ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(
                                W_lo_sh, V_hi_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0]
                            )
                        T.copy(acc_tmem, tmp_f)
                        for i, j in T.Parallel(64, 64):
                            H_f0[i, j] = H_f0[i, j] + tmp_f[i, j]
                        for i, j in T.Parallel(64, 64):
                            dec = aux_f32_sh[3, i]
                            if use_seg:
                                dec = T.if_then_else(aux_i32_sh[0, 63] == 0, dec, 0.0)
                            H_f1[i, j] = H_f1[i, j] * dec
                        T.mbarrier_wait_parity(mbar_b[0], p_b)
                        p_b = p_b ^ 1
                        T.sync_threads()
                        T.copy(acc2_tmem, tmp_f)
                        for i, j in T.Parallel(64, 64):
                            H_f1[i, j] = H_f1[i, j] + tmp_f[i, j]
                    else:
                        T.copy(acc_tmem, tmp_f)
                        for i, j in T.Parallel(64, 64):
                            H_f0[i, j] = H_f0[i, j] + tmp_f[i, j]
                    T.sync_threads()

                # Epilogue: coalesced store of B_out[bx, hx, sx]
                for i, j in T.Parallel(64, 64):
                    Out_sh[i, j] = H_f0[i, j]
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    B_out[bx, hx, sx, i, v_base + j] = Out_sh[i, j]
                if has_k1:
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        Out_sh[i, j] = H_f1[i, j]
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        B_out[bx, hx, sx, 64 + i, v_base + j] = Out_sh[i, j]

        return kda_chunk_state_recurrence_sm100_tmem_p1

    if sp == 2:

        @T.prim_func
        def kda_chunk_state_recurrence_sm100_tmem_p2(
            W: T.Tensor((B, H, S_pad, Kd), inter_ts),
            U: T.Tensor((B, H, S_pad, Vd), inter_ts),
            K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
            G_cs: T.Tensor((B, H, S_pad, Kd), accum),
            LocalRun: T.Tensor(lr_shape, lr_dtype),
            H_starts: T.Tensor((B, H, P - 1, Kd, Vd), accum),
            PrevH_in: T.Tensor((B, H, H_pad, Vd), inter_ts),
            V_new_in: T.Tensor((B, H, S_pad, Vd), inter_ts),
            Hf: T.Tensor((B, H, Kd, Vd), accum),
            PrevH: T.Tensor((B, H, H_pad, Vd), inter_ts),
            V_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
        ):
            with T.Kernel(Vd // BV, H, B * (P - 1), threads=eff_threads) as (vbx, hx, b_sx):
                T.use_swizzle(panel_size=16)
                v_base = vbx * BV
                bx = b_sx // (P - 1)
                sx = (b_sx % (P - 1)) + 1
                c_start = sx * L_sc
                n_chunks = T.min(L_sc, NC - c_start)

                H_hi_sh = T.alloc_shared((64, 64), bf)
                W_hi_sh = T.alloc_shared((64, 64), bf)
                V_hi_sh = T.alloc_shared((64, 64), bf)
                Out_sh = T.alloc_shared((64, 64), accum)
                if high_prec:
                    H_lo_sh = T.alloc_shared((64, 64), bf)
                    W_lo_sh = T.alloc_shared((64, 64), bf)
                    V_lo_sh = T.alloc_shared((64, 64), bf)
                aux_f32_sh = T.alloc_shared((4, 64), accum)
                aux_i32_sh = T.alloc_shared((4, 64), "int32")

                acc_tmem = T.alloc_tmem((64, 64), accum)
                mbar_acc = T.alloc_barrier(1)
                p_acc = T.alloc_var("int32")
                p_acc = 0
                if has_k1:
                    acc2_tmem = T.alloc_tmem((64, 64), accum)
                    mbar_b = T.alloc_barrier(1)
                    p_b = T.alloc_var("int32")
                    p_b = 0

                H_f0 = T.alloc_fragment((64, 64), accum)
                if has_k1:
                    H_f1 = T.alloc_fragment((64, 64), accum)
                tmp_f = T.alloc_fragment((64, 64), accum)

                for i, j in T.Parallel(64, 64):
                    Out_sh[i, j] = H_starts[bx, hx, sx - 1, i, v_base + j]
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    H_f0[i, j] = Out_sh[i, j]
                if has_k1:
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        Out_sh[i, j] = H_starts[bx, hx, sx - 1, 64 + i, v_base + j]
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        H_f1[i, j] = Out_sh[i, j]
                T.sync_threads()

                for lc in T.serial(n_chunks):
                    cx = c_start + lc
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

                    for i, j in T.Parallel(64, 64):
                        hv = H_f0[i, j]
                        Out_sh[i, j] = hv
                        hhi = T.Cast(bf, hv)
                        H_hi_sh[i, j] = hhi
                        if high_prec:
                            H_lo_sh[i, j] = T.Cast(bf, hv - T.Cast(accum, hhi))
                    for i, d in T.Parallel(64, 64):
                        wv = T.Cast(accum, W[bx, hx, t_base + i, d])
                        whi = T.Cast(bf, wv)
                        W_hi_sh[i, d] = whi
                        if high_prec:
                            W_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                    T.sync_threads()
                    T.tcgen05_gemm(W_hi_sh, H_hi_sh, acc_tmem, clear_accum=True, mbar=mbar_acc[0])
                    if high_prec:
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(W_hi_sh, H_lo_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(W_lo_sh, H_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                    for i, j in T.Parallel(64, 64):
                        PrevH[bx, hx, h_base + i, v_base + j] = T.Cast(inter_ts, Out_sh[i, j])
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
                            wv = T.Cast(accum, W[bx, hx, t_base + i, 64 + d])
                            whi = T.Cast(bf, wv)
                            W_hi_sh[i, d] = whi
                            if high_prec:
                                W_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                        T.sync_threads()
                        T.tcgen05_gemm(W_hi_sh, H_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                        if high_prec:
                            T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                            p_acc = p_acc ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(W_hi_sh, H_lo_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                            T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                            p_acc = p_acc ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(W_lo_sh, H_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                        for i, j in T.Parallel(64, 64):
                            PrevH[bx, hx, h_base + 64 + i, v_base + j] = T.Cast(inter_ts, Out_sh[i, j])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()

                    T.copy(acc_tmem, tmp_f)
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        vp = tmp_f[i, j]
                        if use_seg:
                            vp = T.if_then_else(aux_i32_sh[0, i] == 0, vp, 0.0)
                        vn = T.Cast(accum, U[bx, hx, t_base + i, v_base + j]) - vp
                        Out_sh[i, j] = vn
                        vhi = T.Cast(bf, vn)
                        V_hi_sh[i, j] = vhi
                        if high_prec:
                            V_lo_sh[i, j] = T.Cast(bf, vn - T.Cast(accum, vhi))
                    for i, d in T.Parallel(64, 64):
                        val = T.Cast(accum, K_hat[bx, hx, t_base + i, d]) * T.exp2(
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
                    if high_prec:
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(W_hi_sh, V_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(W_lo_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                    for i, j in T.Parallel(64, 64):
                        V_new_all[bx, hx, t_base + i, v_base + j] = T.Cast(inter_ts, Out_sh[i, j])
                    for i, j in T.Parallel(64, 64):
                        dec = aux_f32_sh[2, i]
                        if use_seg:
                            dec = T.if_then_else(aux_i32_sh[0, 63] == 0, dec, 0.0)
                        H_f0[i, j] = H_f0[i, j] * dec
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()

                    if has_k1:
                        for i, d in T.Parallel(64, 64):
                            val = T.Cast(accum, K_hat[bx, hx, t_base + i, 64 + d]) * T.exp2(
                                T.min(aux_f32_sh[1, d] - G_cs[bx, hx, t_base + i, 64 + d], 0.0) * log2e
                            )
                            if use_seg:
                                val = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], val, 0.0)
                            khi = T.Cast(bf, val)
                            W_hi_sh[i, d] = khi
                            if high_prec:
                                W_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, khi))
                        T.sync_threads()
                        T.tcgen05_gemm(W_hi_sh, V_hi_sh, acc2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_b[0])
                        if high_prec:
                            T.mbarrier_wait_parity(mbar_b[0], p_b)
                            p_b = p_b ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(
                                W_hi_sh, V_lo_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0]
                            )
                            T.mbarrier_wait_parity(mbar_b[0], p_b)
                            p_b = p_b ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(
                                W_lo_sh, V_hi_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0]
                            )
                        T.copy(acc_tmem, tmp_f)
                        for i, j in T.Parallel(64, 64):
                            H_f0[i, j] = H_f0[i, j] + tmp_f[i, j]
                        for i, j in T.Parallel(64, 64):
                            dec = aux_f32_sh[3, i]
                            if use_seg:
                                dec = T.if_then_else(aux_i32_sh[0, 63] == 0, dec, 0.0)
                            H_f1[i, j] = H_f1[i, j] * dec
                        T.mbarrier_wait_parity(mbar_b[0], p_b)
                        p_b = p_b ^ 1
                        T.sync_threads()
                        T.copy(acc2_tmem, tmp_f)
                        for i, j in T.Parallel(64, 64):
                            H_f1[i, j] = H_f1[i, j] + tmp_f[i, j]
                    else:
                        T.copy(acc_tmem, tmp_f)
                        for i, j in T.Parallel(64, 64):
                            H_f0[i, j] = H_f0[i, j] + tmp_f[i, j]
                    T.sync_threads()

                # Epilogue: only trailing super-chunk sx == P - 1 writes Hf (SMEM staging unconditional!).
                for i, j in T.Parallel(64, 64):
                    Out_sh[i, j] = H_f0[i, j]
                T.sync_threads()
                if sx == P - 1:
                    for i, j in T.Parallel(64, 64):
                        Hf[bx, hx, i, v_base + j] = Out_sh[i, j]
                if has_k1:
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        Out_sh[i, j] = H_f1[i, j]
                    T.sync_threads()
                    if sx == P - 1:
                        for i, j in T.Parallel(64, 64):
                            Hf[bx, hx, 64 + i, v_base + j] = Out_sh[i, j]

        return kda_chunk_state_recurrence_sm100_tmem_p2

    if (not high_prec) and (Kd == 128) and (inter_ts == bf) and use_bv32 and ((Vd % 32) == 0):
        BV32 = 32

        @T.prim_func
        def kda_chunk_state_recurrence_sm100_bv32(
            W: T.Tensor((B, H, S_pad, Kd), inter_ts),
            U: T.Tensor((B, H, S_pad, Vd), inter_ts),
            K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
            G_cs: T.Tensor((B, H, S_pad, Kd), accum),
            LocalRun: T.Tensor(lr_shape, lr_dtype),
            H0: T.Tensor((B, H, Kd, Vd), accum),
            Hf: T.Tensor((B, H, Kd, Vd), accum),
            PrevH: T.Tensor((B, H, H_pad, Vd), inter_ts),
            V_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
            PostH: T.Tensor(post_shape, accum),
        ):
            with T.Kernel(Vd // BV32, H, B, threads=eff_threads) as (vbx, hx, bx):
                v_base = vbx * BV32

                # 81-82 KiB SMEM (2 CTAs/SM), 48 frag regs/thr, 128 CTAs at B=1 H=32 V=128 (86.5% B300 SMs!)
                W_sh = T.alloc_shared((64, 128), bf)
                K_sh = T.alloc_shared((64, 128), bf)
                H_sh = T.alloc_shared((128, BV32), bf)
                V_sh = T.alloc_shared((64, BV32), bf)
                U_sh = T.alloc_shared((64, BV32), bf)
                G0_sh = T.alloc_shared((64, 64), accum)
                G1_sh = T.alloc_shared((64, 64), accum)
                aux_dec = T.alloc_shared((2, 128), accum)
                if use_seg:
                    aux_i32_sh = T.alloc_shared((4, 64), "int32")

                H_frag = T.alloc_fragment((128, BV32), accum)
                VP_frag = T.alloc_fragment((64, BV32), accum)
                if use_seg:
                    keep_st_v = T.alloc_var(accum)
                    keep_st_v = 1.0

                # Prologue: load H0 + pure-dtype LDG.128 prefetch of chunk 0 (W, U, G_cs[0:128], LocalRun).
                for i, j in T.Parallel(128, BV32):
                    H_frag[i, j] = H0[bx, hx, i, v_base + j]
                for i, d in T.Parallel(64, 128):
                    W_sh[i, d] = W[bx, hx, i, d]
                for i, j in T.Parallel(64, BV32):
                    U_sh[i, j] = U[bx, hx, i, v_base + j]
                for i, d in T.Parallel(64, 64):
                    G0_sh[i, d] = G_cs[bx, hx, i, d]
                    G1_sh[i, d] = G_cs[bx, hx, i, 64 + d]
                if use_seg:
                    for i in T.Parallel(64):
                        aux_i32_sh[0, i] = LocalRun[bx, i]
                T.sync_threads()

                # 3-sync/chunk loop: direct register-accum T.gemm, 0 TMEM drains, 0 blocking TMA waits!
                for cx in T.serial(NC):
                    t_base = cx * BT
                    h_base = cx * 128
                    next_t = T.min(cx + 1, NC - 1) * BT

                    # 1. Stage H -> H_sh + per-channel chunk-end decay exp2.
                    for i, j in T.Parallel(128, BV32):
                        H_sh[i, j] = T.Cast(bf, H_frag[i, j])
                    for d in T.Parallel(64):
                        aux_dec[0, d] = T.exp2(T.min(G0_sh[63, d], 0.0) * log2e)
                        aux_dec[0, 64 + d] = T.exp2(T.min(G1_sh[63, d], 0.0) * log2e)
                    T.sync_threads()

                    # 2. VP = W_sh @ H_sh, STG.128 PrevH, compute V_sh, load K_hat -> K_sh (decayed).
                    T.clear(VP_frag)
                    T.gemm(W_sh, H_sh, VP_frag)
                    for i, j in T.Parallel(128, BV32):
                        PrevH[bx, hx, h_base + i, v_base + j] = H_sh[i, j]
                    if use_seg:
                        keep_st_v = T.if_then_else(aux_i32_sh[0, 63] == 0, 1.0, 0.0)
                    for i, j in T.Parallel(64, BV32):
                        vp = VP_frag[i, j]
                        if use_seg:
                            vp = T.if_then_else(aux_i32_sh[0, i] == 0, vp, 0.0)
                        V_sh[i, j] = T.Cast(bf, T.Cast(accum, U_sh[i, j]) - vp)
                    for i, d in T.Parallel(64, 64):
                        kv0 = T.Cast(accum, K_hat[bx, hx, t_base + i, d]) * T.exp2(
                            T.min(G0_sh[63, d] - G0_sh[i, d], 0.0) * log2e
                        )
                        kv1 = T.Cast(accum, K_hat[bx, hx, t_base + i, 64 + d]) * T.exp2(
                            T.min(G1_sh[63, d] - G1_sh[i, d], 0.0) * log2e
                        )
                        if use_seg:
                            in_last = aux_i32_sh[0, i] == aux_i32_sh[0, 63]
                            kv0 = T.if_then_else(in_last, kv0, 0.0)
                            kv1 = T.if_then_else(in_last, kv1, 0.0)
                        K_sh[i, d] = T.Cast(bf, kv0)
                        K_sh[i, 64 + d] = T.Cast(bf, kv1)
                    T.sync_threads()

                    # 3. H = dec * H + K_sh^T @ V_sh, STG.128 V_new_all, pure-dtype LDG.128 next-chunk prefetch!
                    for i, j in T.Parallel(128, BV32):
                        dec = aux_dec[0, i]
                        if use_seg:
                            dec = dec * keep_st_v
                        H_frag[i, j] = H_frag[i, j] * dec
                    T.gemm(K_sh, V_sh, H_frag, transpose_A=True)
                    for i, j in T.Parallel(64, BV32):
                        V_new_all[bx, hx, t_base + i, v_base + j] = V_sh[i, j]
                    for i, d in T.Parallel(64, 128):
                        W_sh[i, d] = W[bx, hx, next_t + i, d]
                    for i, j in T.Parallel(64, BV32):
                        U_sh[i, j] = U[bx, hx, next_t + i, v_base + j]
                    for i, d in T.Parallel(64, 64):
                        G0_sh[i, d] = G_cs[bx, hx, next_t + i, d]
                        G1_sh[i, d] = G_cs[bx, hx, next_t + i, 64 + d]
                    if use_seg:
                        for i in T.Parallel(64):
                            aux_i32_sh[0, i] = LocalRun[bx, next_t + i]
                    if emit_post_h:
                        c_out = cx // CPO
                        is_out_chunk = T.if_then_else(((cx + 1) % CPO == 0) | (cx == NC - 1), 1, 0)
                        for _emit in T.serial(is_out_chunk):
                            for i, j in T.Parallel(128, BV32):
                                PostH[bx * NC_out + c_out, hx, i, v_base + j] = H_frag[i, j]
                    T.sync_threads()

                # Epilogue: coalesced final state store.
                for i, j in T.Parallel(128, BV32):
                    Hf[bx, hx, i, v_base + j] = H_frag[i, j]

        return kda_chunk_state_recurrence_sm100_bv32

    if (not high_prec) and (Kd == 128) and (inter_ts == bf):

        @T.prim_func
        def kda_chunk_state_recurrence_sm100_tmem(
            W: T.Tensor((B, H, S_pad, Kd), inter_ts),
            U: T.Tensor((B, H, S_pad, Vd), inter_ts),
            K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
            G_cs: T.Tensor((B, H, S_pad, Kd), accum),
            LocalRun: T.Tensor(lr_shape, lr_dtype),
            H0: T.Tensor((B, H, Kd, Vd), accum),
            Hf: T.Tensor((B, H, Kd, Vd), accum),
            PrevH: T.Tensor((B, H, H_pad, Vd), inter_ts),
            V_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
            PostH: T.Tensor(post_shape, accum),
        ):
            with T.Kernel(Vd // BV, H, B, threads=eff_threads) as (vbx, hx, bx):
                T.use_swizzle(panel_size=16)
                v_base = vbx * BV

                # W11's B300-proven 2.68 ms/L (B=2) TMA BV=64 architecture (81-82 KiB <= 113.5 KiB -> 2 CTAs/SM!)
                # upgraded with overlapped STG.128 PrevH/V_new inside tcgen05 MMAs & hardware TMA loads!
                W_sh = T.alloc_shared((64, 128), bf)
                H_sh = T.alloc_shared((128, 64), bf)
                V_sh = T.alloc_shared((64, 64), bf)
                U_sh = T.alloc_shared((64, 64), bf)
                K0_sh = T.alloc_shared((64, 64), bf)
                K1_sh = T.alloc_shared((64, 64), bf)
                G_sh = T.alloc_shared((64, 64), accum)

                aux_dec = T.alloc_shared((4, 64), accum)
                if use_seg:
                    aux_i32_sh = T.alloc_shared((4, 64), "int32")

                acc_tmem = T.alloc_tmem((64, 64), accum)
                acc2_tmem = T.alloc_tmem((64, 64), accum)
                mbar_acc = T.alloc_barrier(1)
                mbar_b = T.alloc_barrier(1)
                p_acc = T.alloc_var("int32")
                p_acc = 0
                p_b = T.alloc_var("int32")
                p_b = 0

                H_f0 = T.alloc_fragment((64, 64), accum)
                H_f1 = T.alloc_fragment((64, 64), accum)
                tmp_f = T.alloc_fragment((64, 64), accum)

                # TMA initial state load
                T.copy(H0[bx, hx, 0:64, v_base : v_base + 64], G_sh)
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    hv0 = G_sh[i, j]
                    H_f0[i, j] = hv0
                    H_sh[i, j] = T.Cast(bf, hv0)
                T.sync_threads()
                T.copy(H0[bx, hx, 64:128, v_base : v_base + 64], G_sh)
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    hv1 = G_sh[i, j]
                    H_f1[i, j] = hv1
                    H_sh[64 + i, j] = T.Cast(bf, hv1)
                T.sync_threads()

                for cx in T.serial(NC):
                    t_base = cx * BT
                    h_base = cx * 128

                    # Stage 1: hardware TMA W & U loads + single K=128 W_sh @ H_sh overlapped with STG.128 PrevH!
                    T.copy(W[bx, hx, t_base : t_base + 64, 0:128], W_sh)
                    T.copy(U[bx, hx, t_base : t_base + 64, v_base : v_base + 64], U_sh)
                    if use_seg:
                        for i in T.Parallel(64):
                            aux_i32_sh[0, i] = LocalRun[bx, t_base + i]
                    T.sync_threads()
                    T.tcgen05_gemm(W_sh, H_sh, acc_tmem, clear_accum=True, mbar=mbar_acc[0])
                    for i, j in T.Parallel(128, 64):
                        PrevH[bx, hx, h_base + i, v_base + j] = H_sh[i, j]
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()

                    # Stage 2: V_new = U - (W @ H) -> V_sh; hardware TMA K_hat & G_cs -> K0_sh, K1_sh!
                    T.copy(acc_tmem, tmp_f)
                    for i, j in T.Parallel(64, 64):
                        vp = tmp_f[i, j]
                        if use_seg:
                            vp = T.if_then_else(aux_i32_sh[0, i] == 0, vp, 0.0)
                        V_sh[i, j] = T.Cast(bf, T.Cast(accum, U_sh[i, j]) - vp)
                    T.copy(K_hat[bx, hx, t_base : t_base + 64, 0:128], W_sh)
                    T.copy(G_cs[bx, hx, t_base : t_base + 64, 0:64], G_sh)
                    T.sync_threads()
                    for d in T.Parallel(64):
                        aux_dec[0, d] = T.exp2(T.min(G_sh[63, d], 0.0) * log2e)
                    for i, d in T.Parallel(64, 64):
                        kv0 = T.Cast(accum, W_sh[i, d]) * T.exp2(T.min(G_sh[63, d] - G_sh[i, d], 0.0) * log2e)
                        if use_seg:
                            kv0 = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], kv0, 0.0)
                        K0_sh[i, d] = T.Cast(bf, kv0)
                    T.sync_threads()
                    T.copy(G_cs[bx, hx, t_base : t_base + 64, 64:128], G_sh)
                    T.sync_threads()
                    for d in T.Parallel(64):
                        aux_dec[1, d] = T.exp2(T.min(G_sh[63, d], 0.0) * log2e)
                    for i, d in T.Parallel(64, 64):
                        kv1 = T.Cast(accum, W_sh[i, 64 + d]) * T.exp2(T.min(G_sh[63, d] - G_sh[i, d], 0.0) * log2e)
                        if use_seg:
                            kv1 = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], kv1, 0.0)
                        K1_sh[i, d] = T.Cast(bf, kv1)
                    T.sync_threads()

                    # Fire BOTH K0^T/K1^T @ V_sh back-to-back, overlapped with STG.128 V_new_all + H decay!
                    T.tcgen05_gemm(K0_sh, V_sh, acc_tmem, transpose_A=True, clear_accum=True, mbar=mbar_acc[0])
                    T.tcgen05_gemm(K1_sh, V_sh, acc2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_b[0])
                    for i, j in T.Parallel(64, 64):
                        V_new_all[bx, hx, t_base + i, v_base + j] = V_sh[i, j]
                    for i, j in T.Parallel(64, 64):
                        dec0 = aux_dec[0, i]
                        dec1 = aux_dec[1, i]
                        if use_seg:
                            dec0 = T.if_then_else(aux_i32_sh[0, 63] == 0, dec0, 0.0)
                            dec1 = T.if_then_else(aux_i32_sh[0, 63] == 0, dec1, 0.0)
                        H_f0[i, j] = H_f0[i, j] * dec0
                        H_f1[i, j] = H_f1[i, j] * dec1
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.mbarrier_wait_parity(mbar_b[0], p_b)
                    p_b = p_b ^ 1
                    T.sync_threads()

                    T.copy(acc_tmem, tmp_f)
                    for i, j in T.Parallel(64, 64):
                        hv0 = H_f0[i, j] + tmp_f[i, j]
                        H_f0[i, j] = hv0
                        H_sh[i, j] = T.Cast(bf, hv0)
                    T.copy(acc2_tmem, tmp_f)
                    for i, j in T.Parallel(64, 64):
                        hv1 = H_f1[i, j] + tmp_f[i, j]
                        H_f1[i, j] = hv1
                        H_sh[64 + i, j] = T.Cast(bf, hv1)

                    if emit_post_h:
                        c_out = cx // CPO
                        is_out_chunk = T.if_then_else(((cx + 1) % CPO == 0) | (cx == NC - 1), 1, 0)
                        for _emit in T.serial(is_out_chunk):
                            for i, j in T.Parallel(64, 64):
                                PostH[bx * NC_out + c_out, hx, i, v_base + j] = H_f0[i, j]
                                PostH[bx * NC_out + c_out, hx, 64 + i, v_base + j] = H_f1[i, j]
                    T.sync_threads()

                # TMA final state store
                for i, j in T.Parallel(64, 64):
                    G_sh[i, j] = H_f0[i, j]
                T.sync_threads()
                T.copy(G_sh, Hf[bx, hx, 0:64, v_base : v_base + 64])
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    G_sh[i, j] = H_f1[i, j]
                T.sync_threads()
                T.copy(G_sh, Hf[bx, hx, 64:128, v_base : v_base + 64])

        return kda_chunk_state_recurrence_sm100_tmem

    @T.prim_func
    def kda_chunk_state_recurrence_sm100_tmem(
        W: T.Tensor((B, H, S_pad, Kd), inter_ts),
        U: T.Tensor((B, H, S_pad, Vd), inter_ts),
        K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        H0: T.Tensor((B, H, Kd, Vd), accum),
        Hf: T.Tensor((B, H, Kd, Vd), accum),
        PrevH: T.Tensor((B, H, H_pad, Vd), inter_ts),
        V_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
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
            # aux_f32_sh: [0]=g_last_0, [1]=g_last_1, [2]=exp(g_last_0), [3]=exp(g_last_1)
            # aux_i32_sh: [0]=lr_s
            aux_f32_sh = T.alloc_shared((4, 64), accum)
            aux_i32_sh = T.alloc_shared((4, 64), "int32")

            # Dual uniform 64-row Blackwell TMEM accumulators (<= 128 cols -> 4 CTAs/SM TMEM ceiling)
            acc_tmem = T.alloc_tmem((64, 64), accum)
            mbar_acc = T.alloc_barrier(1)
            p_acc = T.alloc_var("int32")
            p_acc = 0
            if has_k1:
                acc2_tmem = T.alloc_tmem((64, 64), accum)
                mbar_b = T.alloc_barrier(1)
                p_b = T.alloc_var("int32")
                p_b = 0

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

                # Block k0: stage PrevH[0:64] coalesced + pack H_f0 & W[:, 0:64]; overlap PrevH store with MMA burst!
                for i, j in T.Parallel(64, 64):
                    hv = H_f0[i, j]
                    Out_sh[i, j] = hv
                    hhi = T.Cast(bf, hv)
                    H_hi_sh[i, j] = hhi
                    if high_prec:
                        H_lo_sh[i, j] = T.Cast(bf, hv - T.Cast(accum, hhi))
                for i, d in T.Parallel(64, 64):
                    wv = T.Cast(accum, W[bx, hx, t_base + i, d])
                    whi = T.Cast(bf, wv)
                    W_hi_sh[i, d] = whi
                    if high_prec:
                        W_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                T.sync_threads()
                T.tcgen05_gemm(W_hi_sh, H_hi_sh, acc_tmem, clear_accum=True, mbar=mbar_acc[0])
                if high_prec:
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(W_hi_sh, H_lo_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(W_lo_sh, H_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                for i, j in T.Parallel(64, 64):
                    PrevH[bx, hx, h_base + i, v_base + j] = T.Cast(inter_ts, Out_sh[i, j])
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
                        wv = T.Cast(accum, W[bx, hx, t_base + i, 64 + d])
                        whi = T.Cast(bf, wv)
                        W_hi_sh[i, d] = whi
                        if high_prec:
                            W_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                    T.sync_threads()
                    T.tcgen05_gemm(W_hi_sh, H_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                    if high_prec:
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(W_hi_sh, H_lo_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(W_lo_sh, H_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                    for i, j in T.Parallel(64, 64):
                        PrevH[bx, hx, h_base + 64 + i, v_base + j] = T.Cast(inter_ts, Out_sh[i, j])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()

                # V_new = U - (W @ H) * uses_state -> stage Out_sh & V_hi/lo_sh; pack K_dec[:, 0:64] into W_hi/lo_sh
                T.copy(acc_tmem, tmp_f)
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    vp = tmp_f[i, j]
                    if use_seg:
                        vp = T.if_then_else(aux_i32_sh[0, i] == 0, vp, 0.0)
                    vn = T.Cast(accum, U[bx, hx, t_base + i, v_base + j]) - vp
                    Out_sh[i, j] = vn
                    vhi = T.Cast(bf, vn)
                    V_hi_sh[i, j] = vhi
                    if high_prec:
                        V_lo_sh[i, j] = T.Cast(bf, vn - T.Cast(accum, vhi))
                for i, d in T.Parallel(64, 64):
                    val = T.Cast(accum, K_hat[bx, hx, t_base + i, d]) * T.exp2(
                        T.min(aux_f32_sh[0, d] - G_cs[bx, hx, t_base + i, d], 0.0) * log2e
                    )
                    if use_seg:
                        val = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], val, 0.0)
                    khi = T.Cast(bf, val)
                    W_hi_sh[i, d] = khi
                    if high_prec:
                        W_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, khi))
                T.sync_threads()

                # Fire K_dec0^T @ V_new -> acc_tmem, overlapped with V_new_all store + H_f0 decay!
                T.tcgen05_gemm(W_hi_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=True, mbar=mbar_acc[0])
                if high_prec:
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(W_hi_sh, V_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(W_lo_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                for i, j in T.Parallel(64, 64):
                    V_new_all[bx, hx, t_base + i, v_base + j] = T.Cast(inter_ts, Out_sh[i, j])
                for i, j in T.Parallel(64, 64):
                    dec = aux_f32_sh[2, i]
                    if use_seg:
                        dec = T.if_then_else(aux_i32_sh[0, 63] == 0, dec, 0.0)
                    H_f0[i, j] = H_f0[i, j] * dec
                T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                p_acc = p_acc ^ 1
                T.sync_threads()

                if has_k1:
                    # Pack K_dec1 -> W_hi/lo_sh, fire acc2_tmem, overlap H_f0 add + H_f1 decay!
                    for i, d in T.Parallel(64, 64):
                        val = T.Cast(accum, K_hat[bx, hx, t_base + i, 64 + d]) * T.exp2(
                            T.min(aux_f32_sh[1, d] - G_cs[bx, hx, t_base + i, 64 + d], 0.0) * log2e
                        )
                        if use_seg:
                            val = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], val, 0.0)
                        khi = T.Cast(bf, val)
                        W_hi_sh[i, d] = khi
                        if high_prec:
                            W_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, khi))
                    T.sync_threads()
                    T.tcgen05_gemm(W_hi_sh, V_hi_sh, acc2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_b[0])
                    if high_prec:
                        T.mbarrier_wait_parity(mbar_b[0], p_b)
                        p_b = p_b ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(W_hi_sh, V_lo_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0])
                        T.mbarrier_wait_parity(mbar_b[0], p_b)
                        p_b = p_b ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(W_lo_sh, V_hi_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0])
                    T.copy(acc_tmem, tmp_f)
                    for i, j in T.Parallel(64, 64):
                        H_f0[i, j] = H_f0[i, j] + tmp_f[i, j]
                    for i, j in T.Parallel(64, 64):
                        dec = aux_f32_sh[3, i]
                        if use_seg:
                            dec = T.if_then_else(aux_i32_sh[0, 63] == 0, dec, 0.0)
                        H_f1[i, j] = H_f1[i, j] * dec
                    T.mbarrier_wait_parity(mbar_b[0], p_b)
                    p_b = p_b ^ 1
                    T.sync_threads()
                    T.copy(acc2_tmem, tmp_f)
                    for i, j in T.Parallel(64, 64):
                        H_f1[i, j] = H_f1[i, j] + tmp_f[i, j]
                else:
                    T.copy(acc_tmem, tmp_f)
                    for i, j in T.Parallel(64, 64):
                        H_f0[i, j] = H_f0[i, j] + tmp_f[i, j]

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


def make_kda_chunk_state_mat_pass1_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    use_seg: bool,
    high_prec: bool,
    super_chunks: int,
    inter_dtype=None,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` super-chunk KDA transition matrix kernel ``M^{(s)}``.

    Computes ``M^{(s)} = prod_{c in super-chunk s} (D_c - K_{dec,c}^T W_c)`` for
    ``s in 1 .. P - 2`` (``P >= 3``) across both ``use_seg=False`` and ``use_seg=True``
    (exact segment resets) and both ``high_prec=False`` and ``high_prec=True`` with
    ZERO ``U``/``PrevH``/``V_new`` HBM traffic. Saved in VJP residual so backward
    ``bwd_dh`` reuses ``(M^{(s)})^T`` with zero recomputation.

    Grid: ``T.Kernel(Kd // 64, H, B * (P - 2), threads=128)``.
    """
    bf = "bfloat16"
    accum = "float32"
    inter_ts = _dtype_str(inter_dtype) if inter_dtype is not None else accum
    log2e = _LOG2E
    B, H, L, Kd, Vd = int(batch), int(num_heads), int(seq_len), int(k_dim), int(v_dim)
    BT = int(block_t)
    P = int(super_chunks)
    eff_threads = int(threads)
    if P < 3:
        raise ValueError(f"make_kda_chunk_state_mat_pass1_sm100_tmem_prim_func requires super_chunks >= 3; got {P}")
    _validate_sm100_tmem_kda_args(
        block_t=BT,
        k_dim=Kd,
        v_dim=Vd,
        threads=eff_threads,
        kernel_name="kda_chunk_state_mat_pass1_sm100_tmem",
    )

    NC = (L + BT - 1) // BT
    S_pad = NC * BT
    L_sc = (NC + P - 1) // P
    has_k1 = Kd == 128
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else inter_ts

    @T.prim_func
    def kda_chunk_state_mat_pass1_sm100_tmem(
        W: T.Tensor((B, H, S_pad, Kd), inter_ts),
        K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        M_out: T.Tensor((B, H, P - 2, Kd, Kd), accum),
    ):
        with T.Kernel(Kd // 64, H, B * (P - 2), threads=eff_threads) as (cbx, hx, b_sx):
            T.use_swizzle(panel_size=16)
            col_base = cbx * 64
            bx = b_sx // (P - 2)
            sx = (b_sx % (P - 2)) + 1
            c_start = sx * L_sc

            # 2D SMEM tiles FIRST (26 KiB default -> 4 CTAs/SM; 50 KiB highest -> 4 CTAs/SM!)
            H_hi_sh = T.alloc_shared((64, 64), bf)
            W_hi_sh = T.alloc_shared((64, 64), bf)
            V_hi_sh = T.alloc_shared((64, 64), bf)
            if high_prec:
                H_lo_sh = T.alloc_shared((64, 64), bf)
                W_lo_sh = T.alloc_shared((64, 64), bf)
                V_lo_sh = T.alloc_shared((64, 64), bf)
            aux_f32_sh = T.alloc_shared((4, 64), accum)
            aux_i32_sh = T.alloc_shared((4, 64), "int32")

            acc_tmem = T.alloc_tmem((64, 64), accum)
            mbar_acc = T.alloc_barrier(1)
            p_acc = T.alloc_var("int32")
            p_acc = 0
            if has_k1:
                acc2_tmem = T.alloc_tmem((64, 64), accum)
                mbar_b = T.alloc_barrier(1)
                p_b = T.alloc_var("int32")
                p_b = 0

            M_f0 = T.alloc_fragment((64, 64), accum)
            if has_k1:
                M_f1 = T.alloc_fragment((64, 64), accum)
            tmp_f = T.alloc_fragment((64, 64), accum)

            # Initialize M = I[:, col_base : col_base + 64]
            for i, j in T.Parallel(64, 64):
                M_f0[i, j] = T.if_then_else(i == col_base + j, 1.0, 0.0)
            if has_k1:
                for i, j in T.Parallel(64, 64):
                    M_f1[i, j] = T.if_then_else(64 + i == col_base + j, 1.0, 0.0)

            for lc in T.serial(L_sc):
                cx = c_start + lc
                t_base = cx * BT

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

                # VP = W @ M
                for i, j in T.Parallel(64, 64):
                    mv = M_f0[i, j]
                    mhi = T.Cast(bf, mv)
                    H_hi_sh[i, j] = mhi
                    if high_prec:
                        H_lo_sh[i, j] = T.Cast(bf, mv - T.Cast(accum, mhi))
                for i, d in T.Parallel(64, 64):
                    wv = T.Cast(accum, W[bx, hx, t_base + i, d])
                    whi = T.Cast(bf, wv)
                    W_hi_sh[i, d] = whi
                    if high_prec:
                        W_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                T.sync_threads()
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
                        mv = M_f1[i, j]
                        mhi = T.Cast(bf, mv)
                        H_hi_sh[i, j] = mhi
                        if high_prec:
                            H_lo_sh[i, j] = T.Cast(bf, mv - T.Cast(accum, mhi))
                    for i, d in T.Parallel(64, 64):
                        wv = T.Cast(accum, W[bx, hx, t_base + i, 64 + d])
                        whi = T.Cast(bf, wv)
                        W_hi_sh[i, d] = whi
                        if high_prec:
                            W_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                    T.sync_threads()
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

                # P = -VP * (lr == 0)
                T.copy(acc_tmem, tmp_f)
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    vp = -tmp_f[i, j]
                    if use_seg:
                        vp = T.if_then_else(aux_i32_sh[0, i] == 0, vp, 0.0)
                    vhi = T.Cast(bf, vp)
                    V_hi_sh[i, j] = vhi
                    if high_prec:
                        V_lo_sh[i, j] = T.Cast(bf, vp - T.Cast(accum, vhi))
                for i, d in T.Parallel(64, 64):
                    val = T.Cast(accum, K_hat[bx, hx, t_base + i, d]) * T.exp2(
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
                if high_prec:
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(W_hi_sh, V_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(W_lo_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                for i, j in T.Parallel(64, 64):
                    dec = aux_f32_sh[2, i]
                    if use_seg:
                        dec = T.if_then_else(aux_i32_sh[0, 63] == 0, dec, 0.0)
                    M_f0[i, j] = M_f0[i, j] * dec
                T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                p_acc = p_acc ^ 1
                T.sync_threads()

                if has_k1:
                    for i, d in T.Parallel(64, 64):
                        val = T.Cast(accum, K_hat[bx, hx, t_base + i, 64 + d]) * T.exp2(
                            T.min(aux_f32_sh[1, d] - G_cs[bx, hx, t_base + i, 64 + d], 0.0) * log2e
                        )
                        if use_seg:
                            val = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], val, 0.0)
                        khi = T.Cast(bf, val)
                        W_hi_sh[i, d] = khi
                        if high_prec:
                            W_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, khi))
                    T.sync_threads()
                    T.tcgen05_gemm(W_hi_sh, V_hi_sh, acc2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_b[0])
                    if high_prec:
                        T.mbarrier_wait_parity(mbar_b[0], p_b)
                        p_b = p_b ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(W_hi_sh, V_lo_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0])
                        T.mbarrier_wait_parity(mbar_b[0], p_b)
                        p_b = p_b ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(W_lo_sh, V_hi_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0])
                    T.copy(acc_tmem, tmp_f)
                    for i, j in T.Parallel(64, 64):
                        M_f0[i, j] = M_f0[i, j] + tmp_f[i, j]
                    for i, j in T.Parallel(64, 64):
                        dec = aux_f32_sh[3, i]
                        if use_seg:
                            dec = T.if_then_else(aux_i32_sh[0, 63] == 0, dec, 0.0)
                        M_f1[i, j] = M_f1[i, j] * dec
                    T.mbarrier_wait_parity(mbar_b[0], p_b)
                    p_b = p_b ^ 1
                    T.sync_threads()
                    T.copy(acc2_tmem, tmp_f)
                    for i, j in T.Parallel(64, 64):
                        M_f1[i, j] = M_f1[i, j] + tmp_f[i, j]
                else:
                    T.copy(acc_tmem, tmp_f)
                    for i, j in T.Parallel(64, 64):
                        M_f0[i, j] = M_f0[i, j] + tmp_f[i, j]
                T.sync_threads()

            # Epilogue: store M_out[bx, hx, sx - 1, :, col_base : col_base + 64]
            for i, j in T.Parallel(64, 64):
                M_out[bx, hx, sx - 1, i, col_base + j] = M_f0[i, j]
            if has_k1:
                for i, j in T.Parallel(64, 64):
                    M_out[bx, hx, sx - 1, 64 + i, col_base + j] = M_f1[i, j]

    return kda_chunk_state_mat_pass1_sm100_tmem


def make_kda_chunk_state_bridge_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    k_dim: int,
    v_dim: int,
    super_chunks: int,
    reverse: bool = False,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` super-chunk prefix/suffix bridge kernel for KDA.

    Applies ``P - 2`` sequential ``bf16x3`` ``tcgen05`` matrix updates using 1 TMEM
    (64 cols) and 1 mbarrier (<= 1 in-flight MMA):
    ``reverse=False`` -> ``H = M @ H + B``; ``reverse=True`` -> ``dH = M^T @ dH + R``.
    Grid: ``T.Kernel(Vd // 64, H, B, threads=128)``.
    """
    accum = "float32"
    bf16 = "bfloat16"
    B, H, Kd, Vd = int(batch), int(num_heads), int(k_dim), int(v_dim)
    P = int(super_chunks)
    if P < 3:
        raise ValueError(f"make_kda_chunk_state_bridge_sm100_tmem_prim_func requires super_chunks >= 3; got {P}")
    if Kd not in (64, 128) or Vd < 64 or (Vd % 64) != 0:
        raise ValueError(f"KDA bridge requires Kd in {{64, 128}} and Vd % 64 == 0; got Kd={Kd}, Vd={Vd}")
    has_k1 = Kd == 128
    init_idx = (P - 2) if reverse else 0
    rev_i = 1 if reverse else 0
    fwd_i = 1 - rev_i

    @T.prim_func
    def kda_chunk_state_bridge_sm100_tmem(
        M_all: T.Tensor((B, H, P - 2, Kd, Kd), accum),
        B_in: T.Tensor((B, H, P - 1, Kd, Vd), accum),
        H_starts: T.Tensor((B, H, P - 1, Kd, Vd), accum),
    ):
        with T.Kernel(Vd // 64, H, B, threads=threads) as (vbx, hx, bx):
            T.use_swizzle(panel_size=16)
            v_base = vbx * 64

            M_hi_sh = T.alloc_shared((64, 64), bf16)
            M_lo_sh = T.alloc_shared((64, 64), bf16)
            H_hi_sh = T.alloc_shared((64, 64), bf16)
            H_lo_sh = T.alloc_shared((64, 64), bf16)

            Acc_tmem = T.alloc_tmem((64, 64), accum)
            mbar = T.alloc_barrier(1)
            p_m = T.alloc_var("int32")
            p_m = 0

            H0_f = T.alloc_fragment((64, 64), accum)
            New0_f = T.alloc_fragment((64, 64), accum)
            if has_k1:
                H1_f = T.alloc_fragment((64, 64), accum)
                Tmp_f = T.alloc_fragment((64, 64), accum)

            for i, j in T.Parallel(64, 64):
                v0 = B_in[bx, hx, init_idx, i, v_base + j]
                H0_f[i, j] = v0
                H_starts[bx, hx, init_idx, i, v_base + j] = v0
            if has_k1:
                for i, j in T.Parallel(64, 64):
                    v1 = B_in[bx, hx, init_idx, 64 + i, v_base + j]
                    H1_f[i, j] = v1
                    H_starts[bx, hx, init_idx, 64 + i, v_base + j] = v1

            for step in T.serial(P - 2):
                m_idx = rev_i * ((P - 3) - step) + fwd_i * step
                out_idx = rev_i * ((P - 3) - step) + fwd_i * (step + 1)

                # Row 0, col 0
                for i, j in T.Parallel(64, 64):
                    mv = M_all[bx, hx, m_idx, i, j]
                    mhi = T.Cast(bf16, mv)
                    M_hi_sh[i, j] = mhi
                    M_lo_sh[i, j] = T.Cast(bf16, mv - T.Cast(accum, mhi))
                for i, j in T.Parallel(64, 64):
                    hv = H0_f[i, j]
                    hhi = T.Cast(bf16, hv)
                    H_hi_sh[i, j] = hhi
                    H_lo_sh[i, j] = T.Cast(bf16, hv - T.Cast(accum, hhi))
                T.sync_threads()
                T.tcgen05_gemm(M_hi_sh, H_hi_sh, Acc_tmem, transpose_A=reverse, clear_accum=True, mbar=mbar[0])
                T.mbarrier_wait_parity(mbar[0], p_m)
                p_m = p_m ^ 1
                T.sync_threads()
                T.tcgen05_gemm(M_lo_sh, H_hi_sh, Acc_tmem, transpose_A=reverse, clear_accum=False, mbar=mbar[0])
                T.mbarrier_wait_parity(mbar[0], p_m)
                p_m = p_m ^ 1
                T.sync_threads()
                T.tcgen05_gemm(M_hi_sh, H_lo_sh, Acc_tmem, transpose_A=reverse, clear_accum=False, mbar=mbar[0])
                T.mbarrier_wait_parity(mbar[0], p_m)
                p_m = p_m ^ 1
                T.sync_threads()

                if has_k1:
                    # Row 0, col 1
                    for i, j in T.Parallel(64, 64):
                        if reverse:
                            mv = M_all[bx, hx, m_idx, 64 + i, j]
                        else:
                            mv = M_all[bx, hx, m_idx, i, 64 + j]
                        mhi = T.Cast(bf16, mv)
                        M_hi_sh[i, j] = mhi
                        M_lo_sh[i, j] = T.Cast(bf16, mv - T.Cast(accum, mhi))
                    for i, j in T.Parallel(64, 64):
                        hv = H1_f[i, j]
                        hhi = T.Cast(bf16, hv)
                        H_hi_sh[i, j] = hhi
                        H_lo_sh[i, j] = T.Cast(bf16, hv - T.Cast(accum, hhi))
                    T.sync_threads()
                    T.tcgen05_gemm(M_hi_sh, H_hi_sh, Acc_tmem, transpose_A=reverse, clear_accum=False, mbar=mbar[0])
                    T.mbarrier_wait_parity(mbar[0], p_m)
                    p_m = p_m ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(M_lo_sh, H_hi_sh, Acc_tmem, transpose_A=reverse, clear_accum=False, mbar=mbar[0])
                    T.mbarrier_wait_parity(mbar[0], p_m)
                    p_m = p_m ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(M_hi_sh, H_lo_sh, Acc_tmem, transpose_A=reverse, clear_accum=False, mbar=mbar[0])
                    T.mbarrier_wait_parity(mbar[0], p_m)
                    p_m = p_m ^ 1
                    T.sync_threads()

                T.copy(Acc_tmem, New0_f)
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    New0_f[i, j] = New0_f[i, j] + B_in[bx, hx, out_idx, i, v_base + j]

                if has_k1:
                    # Row 1, col 0
                    for i, j in T.Parallel(64, 64):
                        if reverse:
                            mv = M_all[bx, hx, m_idx, i, 64 + j]
                        else:
                            mv = M_all[bx, hx, m_idx, 64 + i, j]
                        mhi = T.Cast(bf16, mv)
                        M_hi_sh[i, j] = mhi
                        M_lo_sh[i, j] = T.Cast(bf16, mv - T.Cast(accum, mhi))
                    for i, j in T.Parallel(64, 64):
                        hv = H0_f[i, j]
                        hhi = T.Cast(bf16, hv)
                        H_hi_sh[i, j] = hhi
                        H_lo_sh[i, j] = T.Cast(bf16, hv - T.Cast(accum, hhi))
                    T.sync_threads()
                    T.tcgen05_gemm(M_hi_sh, H_hi_sh, Acc_tmem, transpose_A=reverse, clear_accum=True, mbar=mbar[0])
                    T.mbarrier_wait_parity(mbar[0], p_m)
                    p_m = p_m ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(M_lo_sh, H_hi_sh, Acc_tmem, transpose_A=reverse, clear_accum=False, mbar=mbar[0])
                    T.mbarrier_wait_parity(mbar[0], p_m)
                    p_m = p_m ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(M_hi_sh, H_lo_sh, Acc_tmem, transpose_A=reverse, clear_accum=False, mbar=mbar[0])
                    T.mbarrier_wait_parity(mbar[0], p_m)
                    p_m = p_m ^ 1
                    T.sync_threads()

                    # Row 1, col 1
                    for i, j in T.Parallel(64, 64):
                        mv = M_all[bx, hx, m_idx, 64 + i, 64 + j]
                        mhi = T.Cast(bf16, mv)
                        M_hi_sh[i, j] = mhi
                        M_lo_sh[i, j] = T.Cast(bf16, mv - T.Cast(accum, mhi))
                    for i, j in T.Parallel(64, 64):
                        hv = H1_f[i, j]
                        hhi = T.Cast(bf16, hv)
                        H_hi_sh[i, j] = hhi
                        H_lo_sh[i, j] = T.Cast(bf16, hv - T.Cast(accum, hhi))
                    T.sync_threads()
                    T.tcgen05_gemm(M_hi_sh, H_hi_sh, Acc_tmem, transpose_A=reverse, clear_accum=False, mbar=mbar[0])
                    T.mbarrier_wait_parity(mbar[0], p_m)
                    p_m = p_m ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(M_lo_sh, H_hi_sh, Acc_tmem, transpose_A=reverse, clear_accum=False, mbar=mbar[0])
                    T.mbarrier_wait_parity(mbar[0], p_m)
                    p_m = p_m ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(M_hi_sh, H_lo_sh, Acc_tmem, transpose_A=reverse, clear_accum=False, mbar=mbar[0])
                    T.mbarrier_wait_parity(mbar[0], p_m)
                    p_m = p_m ^ 1
                    T.sync_threads()

                    T.copy(Acc_tmem, Tmp_f)
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        v1 = Tmp_f[i, j] + B_in[bx, hx, out_idx, 64 + i, v_base + j]
                        H1_f[i, j] = v1
                        H_starts[bx, hx, out_idx, 64 + i, v_base + j] = v1

                for i, j in T.Parallel(64, 64):
                    v0 = New0_f[i, j]
                    H0_f[i, j] = v0
                    H_starts[bx, hx, out_idx, i, v_base + j] = v0

    return kda_chunk_state_bridge_sm100_tmem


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
    inter_dtype=None,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Stage 3 (parallel chunk output projection).

    Uses ``BK = 64, BV = 64``, dual uniform ``64x64`` TMEM accumulators (128 cols)
    with one phase-tracked mbarrier per TMEM accumulator, ``T.use_swizzle(panel_size=16)``,
    and overlaps ``o_intra = Attn_qk @ V_new`` with ``o_inter = Q_g @ PrevH``.
    """
    bf = "bfloat16"
    accum = "float32"
    inter_ts = _dtype_str(inter_dtype) if inter_dtype is not None else accum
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
    lr_dtype = "int32" if use_seg else inter_ts

    if (not high_prec) and (Kd == 128) and (inter_ts == bf):

        @T.prim_func
        def kda_chunk_output_sm100_tmem(
            Q_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
            G_cs: T.Tensor((B, H, S_pad, Kd), accum),
            Attn_qk: T.Tensor((B, H, S_pad, BT), inter_ts),
            PrevH: T.Tensor((B, H, H_pad, Vd), inter_ts),
            V_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
            LocalRun: T.Tensor(lr_shape, lr_dtype),
            O: T.Tensor((B, H, L, Vd), accum),
        ):
            with T.Kernel(NC, H, B, threads=eff_threads) as (cx, hx, bx):
                T.use_swizzle(panel_size=16)
                t_base = cx * BT
                h_base = cx * 128

                # 2D SMEM tiles FIRST (all exact 1024B multiples; total 64-65 KiB <= 76 KiB -> 3 CTAs/SM!)
                AQK_sh = T.alloc_shared((64, 64), bf)
                Qg_sh = T.alloc_shared((64, 128), bf)
                H_sh = T.alloc_shared((128, 64), bf)
                V_sh = T.alloc_shared((64, 64), bf)
                O_out_sh = T.alloc_shared((64, 64), accum)
                if use_seg:
                    aux_i32_sh = T.alloc_shared((4, 64), "int32")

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

                # Hardware TMA loads (W11 B300-proven 0.98 ms B=1 / 1.95 ms B=2, 64-65 KiB -> 3 CTAs/SM!).
                if use_seg:
                    for i in T.Parallel(64):
                        aux_i32_sh[0, i] = LocalRun[bx, t_base + i]
                T.copy(Attn_qk[bx, hx, t_base : t_base + 64, 0:64], AQK_sh)
                T.copy(Q_hat[bx, hx, t_base : t_base + 64, 0:64], V_sh)
                T.copy(G_cs[bx, hx, t_base : t_base + 64, 0:64], O_out_sh)
                T.copy(PrevH[bx, hx, h_base : h_base + 128, 0:64], H_sh)
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    qv0 = T.Cast(accum, V_sh[i, d]) * T.exp2(T.min(O_out_sh[i, d], 0.0) * log2e)
                    if use_seg:
                        qv0 = T.if_then_else(aux_i32_sh[0, i] == 0, qv0, 0.0)
                    Qg_sh[i, d] = T.Cast(bf, qv0)
                T.sync_threads()
                T.copy(Q_hat[bx, hx, t_base : t_base + 64, 64:128], V_sh)
                T.copy(G_cs[bx, hx, t_base : t_base + 64, 64:128], O_out_sh)
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    qv1 = T.Cast(accum, V_sh[i, d]) * T.exp2(T.min(O_out_sh[i, d], 0.0) * log2e)
                    if use_seg:
                        qv1 = T.if_then_else(aux_i32_sh[0, i] == 0, qv1, 0.0)
                    Qg_sh[i, 64 + d] = T.Cast(bf, qv1)
                T.sync_threads()

                # vb = 0: TMA load V_new[0:64] (PrevH[0:64] already resident!) -> back-to-back MMAs!
                T.copy(V_new_all[bx, hx, t_base : t_base + 64, 0:64], V_sh)
                T.sync_threads()
                T.tcgen05_gemm(Qg_sh, H_sh, o_inter_tmem, clear_accum=True, mbar=mbar_inter[0])
                T.tcgen05_gemm(AQK_sh, V_sh, o_intra_tmem, clear_accum=True, mbar=mbar_intra[0])
                T.mbarrier_wait_parity(mbar_inter[0], p_inter)
                p_inter = p_inter ^ 1
                T.mbarrier_wait_parity(mbar_intra[0], p_intra)
                p_intra = p_intra ^ 1
                T.sync_threads()
                T.copy(o_inter_tmem, O_inter_f)
                T.copy(o_intra_tmem, O_intra_f)
                for i, j in T.Parallel(64, 64):
                    O_out_sh[i, j] = O_inter_f[i, j] + O_intra_f[i, j]
                if num_vb == 2:
                    T.copy(PrevH[bx, hx, h_base : h_base + 128, 64:128], H_sh)
                    T.copy(V_new_all[bx, hx, t_base : t_base + 64, 64:128], V_sh)
                    T.sync_threads()
                    T.tcgen05_gemm(Qg_sh, H_sh, o_inter_tmem, clear_accum=True, mbar=mbar_inter[0])
                    T.tcgen05_gemm(AQK_sh, V_sh, o_intra_tmem, clear_accum=True, mbar=mbar_intra[0])
                    if l_aligned:
                        for i, j in T.Parallel(64, 64):
                            O[bx, hx, t_base + i, j] = O_out_sh[i, j]
                    else:
                        for i, j in T.Parallel(64, 64):
                            t = t_base + i
                            if t < L:
                                O[bx, hx, t, j] = O_out_sh[i, j]
                    T.mbarrier_wait_parity(mbar_inter[0], p_inter)
                    p_inter = p_inter ^ 1
                    T.mbarrier_wait_parity(mbar_intra[0], p_intra)
                    p_intra = p_intra ^ 1
                    T.sync_threads()
                    T.copy(o_inter_tmem, O_inter_f)
                    T.copy(o_intra_tmem, O_intra_f)
                    for i, j in T.Parallel(64, 64):
                        O_out_sh[i, j] = O_inter_f[i, j] + O_intra_f[i, j]
                    T.sync_threads()
                    if l_aligned:
                        T.copy(O_out_sh, O[bx, hx, t_base : t_base + 64, 64:128])
                    else:
                        for i, j in T.Parallel(64, 64):
                            t = t_base + i
                            if t < L:
                                O[bx, hx, t, 64 + j] = O_out_sh[i, j]
                else:
                    T.sync_threads()
                    if l_aligned:
                        T.copy(O_out_sh, O[bx, hx, t_base : t_base + 64, 0:64])
                    else:
                        for i, j in T.Parallel(64, 64):
                            t = t_base + i
                            if t < L:
                                O[bx, hx, t, j] = O_out_sh[i, j]
                    if num_vb > 2:
                        T.sync_threads()
                        for vb_rem in T.serial(num_vb - 1):
                            v_base = (vb_rem + 1) * 64
                            T.copy(PrevH[bx, hx, h_base : h_base + 128, v_base : v_base + 64], H_sh)
                            T.copy(V_new_all[bx, hx, t_base : t_base + 64, v_base : v_base + 64], V_sh)
                            T.sync_threads()
                            T.tcgen05_gemm(Qg_sh, H_sh, o_inter_tmem, clear_accum=True, mbar=mbar_inter[0])
                            T.tcgen05_gemm(AQK_sh, V_sh, o_intra_tmem, clear_accum=True, mbar=mbar_intra[0])
                            T.mbarrier_wait_parity(mbar_inter[0], p_inter)
                            p_inter = p_inter ^ 1
                            T.mbarrier_wait_parity(mbar_intra[0], p_intra)
                            p_intra = p_intra ^ 1
                            T.sync_threads()
                            T.copy(o_inter_tmem, O_inter_f)
                            T.copy(o_intra_tmem, O_intra_f)
                            for i, j in T.Parallel(64, 64):
                                O_out_sh[i, j] = O_inter_f[i, j] + O_intra_f[i, j]
                            T.sync_threads()
                            if l_aligned:
                                T.copy(O_out_sh, O[bx, hx, t_base : t_base + 64, v_base : v_base + 64])
                            else:
                                for i, j in T.Parallel(64, 64):
                                    t = t_base + i
                                    if t < L:
                                        O[bx, hx, t, v_base + j] = O_out_sh[i, j]
                            T.sync_threads()

        return kda_chunk_output_sm100_tmem

    @T.prim_func
    def kda_chunk_output_sm100_tmem(
        Q_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        Attn_qk: T.Tensor((B, H, S_pad, BT), inter_ts),
        PrevH: T.Tensor((B, H, H_pad, Vd), inter_ts),
        V_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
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

            # Dual uniform 64-row Blackwell TMEM accumulators (128 cols <= 512) + one mbarrier per TMEM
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
                av = T.Cast(accum, Attn_qk[bx, hx, t_base + i, j])
                ahi = T.Cast(bf, av)
                AQK_hi_sh[i, j] = ahi
                if high_prec:
                    AQK_lo_sh[i, j] = T.Cast(bf, av - T.Cast(accum, ahi))
            T.sync_threads()

            for vb in T.serial(num_vb):
                v_base = vb * 64
                # Preload V_new and launch o_intra = Attn_qk @ V_new BEFORE kb loop so it overlaps with o_inter!
                for i, j in T.Parallel(64, 64):
                    vv = T.Cast(accum, V_new_all[bx, hx, t_base + i, v_base + j])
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

                for kb in T.serial(num_kb):
                    k_base = kb * 64
                    for i, d in T.Parallel(64, 64):
                        qv = T.Cast(accum, Q_hat[bx, hx, t_base + i, k_base + d]) * T.exp2(
                            T.min(G_cs[bx, hx, t_base + i, k_base + d], 0.0) * log2e
                        )
                        qhi = T.Cast(bf, qv)
                        Q_hi_sh[i, d] = qhi
                        if high_prec:
                            Q_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                    for d, j in T.Parallel(64, 64):
                        hv = T.Cast(accum, PrevH[bx, hx, h_base + k_base + d, v_base + j])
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
    inter_dtype=None,
    super_chunks: int = 1,
    super_pass: int = 0,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Backward Stage B1 (reverse chunk recurrence ``dH``, ``dV_new``).

    Supports both single-pass (``super_chunks=1, super_pass=0``) and 2-pass
    parallel super-chunk reverse scan (``super_chunks=P >= 2, super_pass in {1, 2}``,
    when ``not use_post_grad``) reusing forward ``M^{(s)}`` via exact transpose ``(M^{(s)})^T``.
    """
    bf = "bfloat16"
    accum = "float32"
    inter_ts = _dtype_str(inter_dtype) if inter_dtype is not None else accum
    log2e = _LOG2E
    B, H, L, Kd, Vd = int(batch), int(num_heads), int(seq_len), int(k_dim), int(v_dim)
    BT = int(block_t)
    P = int(super_chunks)
    sp = int(super_pass)
    eff_threads = int(threads)
    if sp not in (0, 1, 2):
        raise ValueError(f"super_pass must be 0, 1, or 2; got {sp}")
    if sp != 0 and (P < 2 or use_post_grad):
        raise ValueError(f"super_pass={sp} requires super_chunks >= 2 and use_post_grad=False; got P={P}")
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
    L_sc = (NC + P - 1) // P
    if sp != 0 and (P - 1) * L_sc >= NC:
        raise ValueError(f"super_chunks={P} has empty trailing super-chunk for NC={NC} (L_sc={L_sc})")
    BV = 64
    has_k1 = Kd == 128
    l_aligned = (L % BT) == 0
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else inter_ts
    dpost_shape = (B * NC_out, H, Kd, Vd) if use_post_grad else (B, H, Kd, Vd)

    if sp == 1:

        @T.prim_func
        def kda_chunk_bwd_dh_sm100_tmem_p1(
            Q_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
            K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
            W: T.Tensor((B, H, S_pad, Kd), inter_ts),
            G_cs: T.Tensor((B, H, S_pad, Kd), accum),
            Attn_qk: T.Tensor((B, H, S_pad, BT), inter_ts),
            LocalRun: T.Tensor(lr_shape, lr_dtype),
            dO: T.Tensor((B, H, L, Vd), inter_ts),
            dHf: T.Tensor((B, H, Kd, Vd), accum),
            dH_all: T.Tensor((B, H, H_pad, Vd), inter_ts),
            dV_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
            R_out: T.Tensor((B, H, P - 1, Kd, Vd), accum),
        ):
            with T.Kernel(Vd // BV, H, B * (P - 1), threads=eff_threads) as (vbx, hx, b_sx):
                T.use_swizzle(panel_size=16)
                v_base = vbx * BV
                bx = b_sx // (P - 1)
                sx = (b_sx % (P - 1)) + 1
                c_start = sx * L_sc
                n_chunks = T.min(L_sc, NC - c_start)
                c_end = c_start + n_chunks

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
                aux_f32_sh = T.alloc_shared((4, 64), accum)
                aux_i32_sh = T.alloc_shared((4, 64), "int32")

                acc_tmem = T.alloc_tmem((64, 64), accum)
                mbar_a = T.alloc_barrier(1)
                p_a = T.alloc_var("int32")
                p_a = 0
                if has_k1:
                    acc2_tmem = T.alloc_tmem((64, 64), accum)
                    mbar_b = T.alloc_barrier(1)
                    p_b = T.alloc_var("int32")
                    p_b = 0

                dH_f0 = T.alloc_fragment((64, 64), accum)
                if has_k1:
                    dH_f1 = T.alloc_fragment((64, 64), accum)
                dVn_f = T.alloc_fragment((64, 64), accum)
                tmp_f = T.alloc_fragment((64, 64), accum)

                for i, j in T.Parallel(64, 64):
                    Out_sh[i, j] = T.if_then_else(sx == P - 1, dHf[bx, hx, i, v_base + j], 0.0)
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    dH_f0[i, j] = Out_sh[i, j]
                if has_k1:
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        Out_sh[i, j] = T.if_then_else(sx == P - 1, dHf[bx, hx, 64 + i, v_base + j], 0.0)
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        dH_f1[i, j] = Out_sh[i, j]
                T.sync_threads()

                for c_rev in T.serial(n_chunks):
                    cx = c_end - 1 - c_rev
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
                    for i, j in T.Parallel(64, 64):
                        av = T.Cast(accum, Attn_qk[bx, hx, t_base + i, j])
                        ahi = T.Cast(bf, av)
                        AQK_hi_sh[i, j] = ahi
                        if high_prec:
                            AQK_lo_sh[i, j] = T.Cast(bf, av - T.Cast(accum, ahi))
                    if l_aligned:
                        for i, j in T.Parallel(64, 64):
                            dov = T.Cast(accum, dO[bx, hx, t_base + i, v_base + j])
                            dohi = T.Cast(bf, dov)
                            V_hi_sh[i, j] = dohi
                            if high_prec:
                                V_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, dohi))
                    else:
                        for i, j in T.Parallel(64, 64):
                            t = t_base + i
                            dov = T.if_then_else(t < L, T.Cast(accum, dO[bx, hx, T.min(t, L - 1), v_base + j]), 0.0)
                            dohi = T.Cast(bf, dov)
                            V_hi_sh[i, j] = dohi
                            if high_prec:
                                V_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, dohi))
                    T.sync_threads()

                    T.tcgen05_gemm(AQK_hi_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=True, mbar=mbar_a[0])
                    T.mbarrier_wait_parity(mbar_a[0], p_a)
                    p_a = p_a ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(AQK_hi_sh, V_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0])
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(AQK_lo_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0])
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()

                    for i, j in T.Parallel(64, 64):
                        dhv = dH_f0[i, j]
                        Out_sh[i, j] = dhv
                        dhhi = T.Cast(bf, dhv)
                        dH_hi_sh[i, j] = dhhi
                        if high_prec:
                            dH_lo_sh[i, j] = T.Cast(bf, dhv - T.Cast(accum, dhhi))
                    for i, d in T.Parallel(64, 64):
                        kv = T.Cast(accum, K_hat[bx, hx, t_base + i, d]) * T.exp2(
                            T.min(aux_f32_sh[0, d] - G_cs[bx, hx, t_base + i, d], 0.0) * log2e
                        )
                        if use_seg:
                            kv = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], kv, 0.0)
                        khi = T.Cast(bf, kv)
                        M_hi_sh[i, d] = khi
                        if high_prec:
                            M_lo_sh[i, d] = T.Cast(bf, kv - T.Cast(accum, khi))
                    T.sync_threads()
                    T.tcgen05_gemm(M_hi_sh, dH_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_a[0])
                    if high_prec:
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(M_hi_sh, dH_lo_sh, acc_tmem, clear_accum=False, mbar=mbar_a[0])
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(M_lo_sh, dH_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_a[0])
                    if sx == P - 1:
                        for i, j in T.Parallel(64, 64):
                            dH_all[bx, hx, h_base + i, v_base + j] = T.Cast(inter_ts, Out_sh[i, j])
                    T.mbarrier_wait_parity(mbar_a[0], p_a)
                    p_a = p_a ^ 1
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
                            kv = T.Cast(accum, K_hat[bx, hx, t_base + i, 64 + d]) * T.exp2(
                                T.min(aux_f32_sh[1, d] - G_cs[bx, hx, t_base + i, 64 + d], 0.0) * log2e
                            )
                            if use_seg:
                                kv = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], kv, 0.0)
                            khi = T.Cast(bf, kv)
                            M_hi_sh[i, d] = khi
                            if high_prec:
                                M_lo_sh[i, d] = T.Cast(bf, kv - T.Cast(accum, khi))
                        T.sync_threads()
                        T.tcgen05_gemm(M_hi_sh, dH_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_a[0])
                        if high_prec:
                            T.mbarrier_wait_parity(mbar_a[0], p_a)
                            p_a = p_a ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(M_hi_sh, dH_lo_sh, acc_tmem, clear_accum=False, mbar=mbar_a[0])
                            T.mbarrier_wait_parity(mbar_a[0], p_a)
                            p_a = p_a ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(M_lo_sh, dH_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_a[0])
                        if sx == P - 1:
                            for i, j in T.Parallel(64, 64):
                                dH_all[bx, hx, h_base + 64 + i, v_base + j] = T.Cast(inter_ts, Out_sh[i, j])
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()

                    T.copy(acc_tmem, dVn_f)
                    for i, j in T.Parallel(64, 64):
                        Out_sh[i, j] = dVn_f[i, j]
                    if use_seg:
                        for i, j in T.Parallel(64, 64):
                            t = t_base + i
                            dov = T.if_then_else(
                                (t < L) & (aux_i32_sh[0, i] == 0),
                                T.Cast(accum, dO[bx, hx, T.min(t, L - 1), v_base + j]),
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
                    for i, d in T.Parallel(64, 64):
                        qv = T.Cast(accum, Q_hat[bx, hx, t_base + i, d]) * T.exp2(
                            T.min(G_cs[bx, hx, t_base + i, d], 0.0) * log2e
                        )
                        qhi = T.Cast(bf, qv)
                        M_hi_sh[i, d] = qhi
                        if high_prec:
                            M_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                        wv = T.Cast(accum, W[bx, hx, t_base + i, d])
                        whi = T.Cast(bf, wv)
                        AQK_hi_sh[i, d] = whi
                        if high_prec:
                            AQK_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                    T.sync_threads()

                    T.tcgen05_gemm(M_hi_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=True, mbar=mbar_a[0])
                    T.mbarrier_wait_parity(mbar_a[0], p_a)
                    p_a = p_a ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(M_hi_sh, V_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0])
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(M_lo_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0])
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()
                    T.tcgen05_gemm(AQK_hi_sh, dH_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0])
                    if high_prec:
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(
                            AQK_hi_sh, dH_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0]
                        )
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(
                            AQK_lo_sh, dH_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0]
                        )
                    if sx == P - 1:
                        for i, j in T.Parallel(64, 64):
                            dV_new_all[bx, hx, t_base + i, v_base + j] = T.Cast(inter_ts, Out_sh[i, j])
                    for i, j in T.Parallel(64, 64):
                        dec = aux_f32_sh[2, i]
                        if use_seg:
                            dec = T.if_then_else(aux_i32_sh[0, 63] == 0, dec, 0.0)
                        dH_f0[i, j] = dH_f0[i, j] * dec
                    T.mbarrier_wait_parity(mbar_a[0], p_a)
                    p_a = p_a ^ 1
                    T.sync_threads()

                    if has_k1:
                        for i, d in T.Parallel(64, 64):
                            qv = T.Cast(accum, Q_hat[bx, hx, t_base + i, 64 + d]) * T.exp2(
                                T.min(G_cs[bx, hx, t_base + i, 64 + d], 0.0) * log2e
                            )
                            qhi = T.Cast(bf, qv)
                            M_hi_sh[i, d] = qhi
                            if high_prec:
                                M_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                            wv = T.Cast(accum, W[bx, hx, t_base + i, 64 + d])
                            whi = T.Cast(bf, wv)
                            AQK_hi_sh[i, d] = whi
                            if high_prec:
                                AQK_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                        T.sync_threads()
                        T.tcgen05_gemm(M_hi_sh, V_hi_sh, acc2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_b[0])
                        T.copy(acc_tmem, tmp_f)
                        for i, j in T.Parallel(64, 64):
                            dH_f0[i, j] = dH_f0[i, j] + tmp_f[i, j]
                        for i, j in T.Parallel(64, 64):
                            dec = aux_f32_sh[3, i]
                            if use_seg:
                                dec = T.if_then_else(aux_i32_sh[0, 63] == 0, dec, 0.0)
                            dH_f1[i, j] = dH_f1[i, j] * dec
                        T.mbarrier_wait_parity(mbar_b[0], p_b)
                        p_b = p_b ^ 1
                        T.sync_threads()
                        if high_prec:
                            T.tcgen05_gemm(
                                M_hi_sh, V_lo_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0]
                            )
                            T.mbarrier_wait_parity(mbar_b[0], p_b)
                            p_b = p_b ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(
                                M_lo_sh, V_hi_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0]
                            )
                            T.mbarrier_wait_parity(mbar_b[0], p_b)
                            p_b = p_b ^ 1
                            T.sync_threads()
                        T.tcgen05_gemm(
                            AQK_hi_sh, dH_hi_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0]
                        )
                        T.mbarrier_wait_parity(mbar_b[0], p_b)
                        p_b = p_b ^ 1
                        T.sync_threads()
                        if high_prec:
                            T.tcgen05_gemm(
                                AQK_hi_sh, dH_lo_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0]
                            )
                            T.mbarrier_wait_parity(mbar_b[0], p_b)
                            p_b = p_b ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(
                                AQK_lo_sh, dH_hi_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0]
                            )
                            T.mbarrier_wait_parity(mbar_b[0], p_b)
                            p_b = p_b ^ 1
                            T.sync_threads()
                        T.copy(acc2_tmem, tmp_f)
                        for i, j in T.Parallel(64, 64):
                            dH_f1[i, j] = dH_f1[i, j] + tmp_f[i, j]
                    else:
                        T.copy(acc_tmem, tmp_f)
                        for i, j in T.Parallel(64, 64):
                            dH_f0[i, j] = dH_f0[i, j] + tmp_f[i, j]
                    T.sync_threads()

                # Epilogue: coalesced store of R_out[bx, hx, sx - 1]
                for i, j in T.Parallel(64, 64):
                    Out_sh[i, j] = dH_f0[i, j]
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    R_out[bx, hx, sx - 1, i, v_base + j] = Out_sh[i, j]
                if has_k1:
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        Out_sh[i, j] = dH_f1[i, j]
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        R_out[bx, hx, sx - 1, 64 + i, v_base + j] = Out_sh[i, j]

        return kda_chunk_bwd_dh_sm100_tmem_p1

    if sp == 2:

        @T.prim_func
        def kda_chunk_bwd_dh_sm100_tmem_p2(
            Q_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
            K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
            W: T.Tensor((B, H, S_pad, Kd), inter_ts),
            G_cs: T.Tensor((B, H, S_pad, Kd), accum),
            Attn_qk: T.Tensor((B, H, S_pad, BT), inter_ts),
            LocalRun: T.Tensor(lr_shape, lr_dtype),
            dO: T.Tensor((B, H, L, Vd), inter_ts),
            dH_starts: T.Tensor((B, H, P - 1, Kd, Vd), accum),
            dH_all_in: T.Tensor((B, H, H_pad, Vd), inter_ts),
            dV_new_in: T.Tensor((B, H, S_pad, Vd), inter_ts),
            dH_all: T.Tensor((B, H, H_pad, Vd), inter_ts),
            dV_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
            dH0: T.Tensor((B, H, Kd, Vd), accum),
        ):
            with T.Kernel(Vd // BV, H, B * (P - 1), threads=eff_threads) as (vbx, hx, b_sx):
                T.use_swizzle(panel_size=16)
                v_base = vbx * BV
                bx = b_sx // (P - 1)
                sx = b_sx % (P - 1)
                c_start = sx * L_sc
                c_end = c_start + L_sc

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
                aux_f32_sh = T.alloc_shared((4, 64), accum)
                aux_i32_sh = T.alloc_shared((4, 64), "int32")

                acc_tmem = T.alloc_tmem((64, 64), accum)
                mbar_a = T.alloc_barrier(1)
                p_a = T.alloc_var("int32")
                p_a = 0
                if has_k1:
                    acc2_tmem = T.alloc_tmem((64, 64), accum)
                    mbar_b = T.alloc_barrier(1)
                    p_b = T.alloc_var("int32")
                    p_b = 0

                dH_f0 = T.alloc_fragment((64, 64), accum)
                if has_k1:
                    dH_f1 = T.alloc_fragment((64, 64), accum)
                dVn_f = T.alloc_fragment((64, 64), accum)
                tmp_f = T.alloc_fragment((64, 64), accum)

                for i, j in T.Parallel(64, 64):
                    Out_sh[i, j] = dH_starts[bx, hx, sx, i, v_base + j]
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    dH_f0[i, j] = Out_sh[i, j]
                if has_k1:
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        Out_sh[i, j] = dH_starts[bx, hx, sx, 64 + i, v_base + j]
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        dH_f1[i, j] = Out_sh[i, j]
                T.sync_threads()

                for c_rev in T.serial(L_sc):
                    cx = c_end - 1 - c_rev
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
                    for i, j in T.Parallel(64, 64):
                        av = T.Cast(accum, Attn_qk[bx, hx, t_base + i, j])
                        ahi = T.Cast(bf, av)
                        AQK_hi_sh[i, j] = ahi
                        if high_prec:
                            AQK_lo_sh[i, j] = T.Cast(bf, av - T.Cast(accum, ahi))
                    if l_aligned:
                        for i, j in T.Parallel(64, 64):
                            dov = T.Cast(accum, dO[bx, hx, t_base + i, v_base + j])
                            dohi = T.Cast(bf, dov)
                            V_hi_sh[i, j] = dohi
                            if high_prec:
                                V_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, dohi))
                    else:
                        for i, j in T.Parallel(64, 64):
                            t = t_base + i
                            dov = T.if_then_else(t < L, T.Cast(accum, dO[bx, hx, T.min(t, L - 1), v_base + j]), 0.0)
                            dohi = T.Cast(bf, dov)
                            V_hi_sh[i, j] = dohi
                            if high_prec:
                                V_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, dohi))
                    T.sync_threads()

                    T.tcgen05_gemm(AQK_hi_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=True, mbar=mbar_a[0])
                    T.mbarrier_wait_parity(mbar_a[0], p_a)
                    p_a = p_a ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(AQK_hi_sh, V_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0])
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(AQK_lo_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0])
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()

                    for i, j in T.Parallel(64, 64):
                        dhv = dH_f0[i, j]
                        Out_sh[i, j] = dhv
                        dhhi = T.Cast(bf, dhv)
                        dH_hi_sh[i, j] = dhhi
                        if high_prec:
                            dH_lo_sh[i, j] = T.Cast(bf, dhv - T.Cast(accum, dhhi))
                    for i, d in T.Parallel(64, 64):
                        kv = T.Cast(accum, K_hat[bx, hx, t_base + i, d]) * T.exp2(
                            T.min(aux_f32_sh[0, d] - G_cs[bx, hx, t_base + i, d], 0.0) * log2e
                        )
                        if use_seg:
                            kv = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], kv, 0.0)
                        khi = T.Cast(bf, kv)
                        M_hi_sh[i, d] = khi
                        if high_prec:
                            M_lo_sh[i, d] = T.Cast(bf, kv - T.Cast(accum, khi))
                    T.sync_threads()
                    T.tcgen05_gemm(M_hi_sh, dH_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_a[0])
                    if high_prec:
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(M_hi_sh, dH_lo_sh, acc_tmem, clear_accum=False, mbar=mbar_a[0])
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(M_lo_sh, dH_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_a[0])
                    for i, j in T.Parallel(64, 64):
                        dH_all[bx, hx, h_base + i, v_base + j] = T.Cast(inter_ts, Out_sh[i, j])
                    T.mbarrier_wait_parity(mbar_a[0], p_a)
                    p_a = p_a ^ 1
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
                            kv = T.Cast(accum, K_hat[bx, hx, t_base + i, 64 + d]) * T.exp2(
                                T.min(aux_f32_sh[1, d] - G_cs[bx, hx, t_base + i, 64 + d], 0.0) * log2e
                            )
                            if use_seg:
                                kv = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], kv, 0.0)
                            khi = T.Cast(bf, kv)
                            M_hi_sh[i, d] = khi
                            if high_prec:
                                M_lo_sh[i, d] = T.Cast(bf, kv - T.Cast(accum, khi))
                        T.sync_threads()
                        T.tcgen05_gemm(M_hi_sh, dH_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_a[0])
                        if high_prec:
                            T.mbarrier_wait_parity(mbar_a[0], p_a)
                            p_a = p_a ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(M_hi_sh, dH_lo_sh, acc_tmem, clear_accum=False, mbar=mbar_a[0])
                            T.mbarrier_wait_parity(mbar_a[0], p_a)
                            p_a = p_a ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(M_lo_sh, dH_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_a[0])
                        for i, j in T.Parallel(64, 64):
                            dH_all[bx, hx, h_base + 64 + i, v_base + j] = T.Cast(inter_ts, Out_sh[i, j])
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()

                    T.copy(acc_tmem, dVn_f)
                    for i, j in T.Parallel(64, 64):
                        Out_sh[i, j] = dVn_f[i, j]
                    if use_seg:
                        for i, j in T.Parallel(64, 64):
                            t = t_base + i
                            dov = T.if_then_else(
                                (t < L) & (aux_i32_sh[0, i] == 0),
                                T.Cast(accum, dO[bx, hx, T.min(t, L - 1), v_base + j]),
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
                    for i, d in T.Parallel(64, 64):
                        qv = T.Cast(accum, Q_hat[bx, hx, t_base + i, d]) * T.exp2(
                            T.min(G_cs[bx, hx, t_base + i, d], 0.0) * log2e
                        )
                        qhi = T.Cast(bf, qv)
                        M_hi_sh[i, d] = qhi
                        if high_prec:
                            M_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                        wv = T.Cast(accum, W[bx, hx, t_base + i, d])
                        whi = T.Cast(bf, wv)
                        AQK_hi_sh[i, d] = whi
                        if high_prec:
                            AQK_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                    T.sync_threads()

                    T.tcgen05_gemm(M_hi_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=True, mbar=mbar_a[0])
                    T.mbarrier_wait_parity(mbar_a[0], p_a)
                    p_a = p_a ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(M_hi_sh, V_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0])
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(M_lo_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0])
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()
                    T.tcgen05_gemm(AQK_hi_sh, dH_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0])
                    if high_prec:
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(
                            AQK_hi_sh, dH_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0]
                        )
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(
                            AQK_lo_sh, dH_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0]
                        )
                    for i, j in T.Parallel(64, 64):
                        dV_new_all[bx, hx, t_base + i, v_base + j] = T.Cast(inter_ts, Out_sh[i, j])
                    for i, j in T.Parallel(64, 64):
                        dec = aux_f32_sh[2, i]
                        if use_seg:
                            dec = T.if_then_else(aux_i32_sh[0, 63] == 0, dec, 0.0)
                        dH_f0[i, j] = dH_f0[i, j] * dec
                    T.mbarrier_wait_parity(mbar_a[0], p_a)
                    p_a = p_a ^ 1
                    T.sync_threads()

                    if has_k1:
                        for i, d in T.Parallel(64, 64):
                            qv = T.Cast(accum, Q_hat[bx, hx, t_base + i, 64 + d]) * T.exp2(
                                T.min(G_cs[bx, hx, t_base + i, 64 + d], 0.0) * log2e
                            )
                            qhi = T.Cast(bf, qv)
                            M_hi_sh[i, d] = qhi
                            if high_prec:
                                M_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                            wv = T.Cast(accum, W[bx, hx, t_base + i, 64 + d])
                            whi = T.Cast(bf, wv)
                            AQK_hi_sh[i, d] = whi
                            if high_prec:
                                AQK_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                        T.sync_threads()
                        T.tcgen05_gemm(M_hi_sh, V_hi_sh, acc2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_b[0])
                        T.copy(acc_tmem, tmp_f)
                        for i, j in T.Parallel(64, 64):
                            dH_f0[i, j] = dH_f0[i, j] + tmp_f[i, j]
                        for i, j in T.Parallel(64, 64):
                            dec = aux_f32_sh[3, i]
                            if use_seg:
                                dec = T.if_then_else(aux_i32_sh[0, 63] == 0, dec, 0.0)
                            dH_f1[i, j] = dH_f1[i, j] * dec
                        T.mbarrier_wait_parity(mbar_b[0], p_b)
                        p_b = p_b ^ 1
                        T.sync_threads()
                        if high_prec:
                            T.tcgen05_gemm(
                                M_hi_sh, V_lo_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0]
                            )
                            T.mbarrier_wait_parity(mbar_b[0], p_b)
                            p_b = p_b ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(
                                M_lo_sh, V_hi_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0]
                            )
                            T.mbarrier_wait_parity(mbar_b[0], p_b)
                            p_b = p_b ^ 1
                            T.sync_threads()
                        T.tcgen05_gemm(
                            AQK_hi_sh, dH_hi_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0]
                        )
                        T.mbarrier_wait_parity(mbar_b[0], p_b)
                        p_b = p_b ^ 1
                        T.sync_threads()
                        if high_prec:
                            T.tcgen05_gemm(
                                AQK_hi_sh, dH_lo_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0]
                            )
                            T.mbarrier_wait_parity(mbar_b[0], p_b)
                            p_b = p_b ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(
                                AQK_lo_sh, dH_hi_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0]
                            )
                            T.mbarrier_wait_parity(mbar_b[0], p_b)
                            p_b = p_b ^ 1
                            T.sync_threads()
                        T.copy(acc2_tmem, tmp_f)
                        for i, j in T.Parallel(64, 64):
                            dH_f1[i, j] = dH_f1[i, j] + tmp_f[i, j]
                    else:
                        T.copy(acc_tmem, tmp_f)
                        for i, j in T.Parallel(64, 64):
                            dH_f0[i, j] = dH_f0[i, j] + tmp_f[i, j]
                    T.sync_threads()

                # Epilogue: only sx == 0 writes dH0 (SMEM staging unconditional!).
                for i, j in T.Parallel(64, 64):
                    Out_sh[i, j] = dH_f0[i, j]
                T.sync_threads()
                if sx == 0:
                    for i, j in T.Parallel(64, 64):
                        dH0[bx, hx, i, v_base + j] = Out_sh[i, j]
                if has_k1:
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        Out_sh[i, j] = dH_f1[i, j]
                    T.sync_threads()
                    if sx == 0:
                        for i, j in T.Parallel(64, 64):
                            dH0[bx, hx, 64 + i, v_base + j] = Out_sh[i, j]

        return kda_chunk_bwd_dh_sm100_tmem_p2

    if (not high_prec) and (Kd == 128) and (inter_ts == bf):

        @T.prim_func
        def kda_chunk_bwd_dh_sm100_tmem(
            Q_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
            K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
            W: T.Tensor((B, H, S_pad, Kd), inter_ts),
            G_cs: T.Tensor((B, H, S_pad, Kd), accum),
            Attn_qk: T.Tensor((B, H, S_pad, BT), inter_ts),
            LocalRun: T.Tensor(lr_shape, lr_dtype),
            dO: T.Tensor((B, H, L, Vd), inter_ts),
            dHf: T.Tensor((B, H, Kd, Vd), accum),
            dPostH: T.Tensor(dpost_shape, accum),
            dH_all: T.Tensor((B, H, H_pad, Vd), inter_ts),
            dV_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
            dH0: T.Tensor((B, H, Kd, Vd), accum),
        ):
            with T.Kernel(Vd // BV, H, B, threads=eff_threads) as (vbx, hx, bx):
                T.use_swizzle(panel_size=16)
                v_base = vbx * BV

                # Wave-15 v3 TMA BV=64 TMEM (153-154 KiB << 228 KiB -> 1 CTA/SM on 128 CTAs @ B=2):
                # - ALL 8 chunk inputs loaded in ONE hardware TMA burst (0 T.Parallel HBM reads!)
                # - 1 exp2/elem when g_floor >= -70.0 (2x fewer SFU ops!)
                # - Zero blocking TMA stores (STG.128 dH_all & dV_new_all overlapped inside tcgen05 MMAs!)
                # - ALL 4 Stage-2 MMAs back-to-back!
                AQK_sh = T.alloc_shared((64, 64), bf)
                dO_sh = T.alloc_shared((64, 64), bf)
                dH_sh = T.alloc_shared((128, 64), bf)
                Kdec_sh = T.alloc_shared((64, 128), bf)
                Ktmp_sh = T.alloc_shared((64, 128), bf)
                Qtmp_sh = T.alloc_shared((64, 128), bf)
                Qg0_sh = T.alloc_shared((64, 64), bf)
                Qg1_sh = T.alloc_shared((64, 64), bf)
                W0_sh = T.alloc_shared((64, 64), bf)
                W1_sh = T.alloc_shared((64, 64), bf)
                dVn_sh = T.alloc_shared((64, 64), bf)
                G_sh = T.alloc_shared((64, 64), accum)
                G1_sh = T.alloc_shared((64, 64), accum)

                aux_dec = T.alloc_shared((4, 64), accum)
                if use_seg:
                    aux_i32_sh = T.alloc_shared((4, 64), "int32")

                acc_tmem = T.alloc_tmem((64, 64), accum)
                acc2_tmem = T.alloc_tmem((64, 64), accum)
                mbar_a0 = T.alloc_barrier(1)
                mbar_a1 = T.alloc_barrier(1)
                mbar_b0 = T.alloc_barrier(1)
                mbar_b1 = T.alloc_barrier(1)
                p_a0 = T.alloc_var("int32")
                p_a0 = 0
                p_a1 = T.alloc_var("int32")
                p_a1 = 0
                p_b0 = T.alloc_var("int32")
                p_b0 = 0
                p_b1 = T.alloc_var("int32")
                p_b1 = 0

                dH_f0 = T.alloc_fragment((64, 64), accum)
                dH_f1 = T.alloc_fragment((64, 64), accum)
                dVn_f = T.alloc_fragment((64, 64), accum)
                tmp_f = T.alloc_fragment((64, 64), accum)
                g_floor_v = T.alloc_var(accum)
                g_floor_v = 0.0
                if use_seg:
                    keep_st_v = T.alloc_var(accum)
                    keep_st_v = 1.0

                # Prologue: TMA dHf load + single hardware TMA burst for chunk NC - 1!
                t0_rev = (NC - 1) * BT
                T.copy(dHf[bx, hx, 0:64, v_base : v_base + 64], G_sh)
                T.copy(dHf[bx, hx, 64:128, v_base : v_base + 64], G1_sh)
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    dH_f0[i, j] = G_sh[i, j]
                    dH_f1[i, j] = G1_sh[i, j]
                T.sync_threads()
                T.copy(G_cs[bx, hx, t0_rev : t0_rev + 64, 0:64], G_sh)
                T.copy(G_cs[bx, hx, t0_rev : t0_rev + 64, 64:128], G1_sh)
                T.copy(K_hat[bx, hx, t0_rev : t0_rev + 64, 0:128], Ktmp_sh)
                T.copy(Q_hat[bx, hx, t0_rev : t0_rev + 64, 0:128], Qtmp_sh)
                T.copy(W[bx, hx, t0_rev : t0_rev + 64, 0:64], W0_sh)
                T.copy(W[bx, hx, t0_rev : t0_rev + 64, 64:128], W1_sh)
                T.copy(Attn_qk[bx, hx, t0_rev : t0_rev + 64, 0:64], AQK_sh)
                if l_aligned:
                    T.copy(dO[bx, hx, t0_rev : t0_rev + 64, v_base : v_base + 64], dO_sh)
                else:
                    for i, j in T.Parallel(64, 64):
                        t = t0_rev + i
                        dO_sh[i, j] = T.if_then_else(t < L, dO[bx, hx, T.min(t, L - 1), v_base + j], T.Cast(bf, 0.0))
                if use_seg:
                    for i in T.Parallel(64):
                        aux_i32_sh[0, i] = LocalRun[bx, t0_rev + i]
                T.sync_threads()

                for c_rev in T.serial(NC):
                    cx = NC - 1 - c_rev
                    t_base = cx * BT
                    h_base = cx * 128
                    next_t = T.max(cx - 1, 0) * BT

                    if use_post_grad:
                        c_out = cx // CPO
                        is_out_chunk = T.if_then_else(((cx + 1) % CPO == 0) | (cx == NC - 1), 1, 0)
                        for _pg in T.serial(is_out_chunk):
                            for i, j in T.Parallel(64, 64):
                                dH_f0[i, j] = dH_f0[i, j] + dPostH[bx * NC_out + c_out, hx, i, v_base + j]
                                dH_f1[i, j] = dH_f1[i, j] + dPostH[bx * NC_out + c_out, hx, 64 + i, v_base + j]

                    # Prep: 100% SMEM-only, 1 exp2/elem when g_floor >= -70.0, stages Kdec/Qg0/Qg1/dH_sh!
                    for d in T.Parallel(64):
                        g0_l = G_sh[63, d]
                        g1_l = G1_sh[63, d]
                        aux_dec[0, d] = g0_l
                        aux_dec[1, d] = g1_l
                        aux_dec[2, d] = T.exp2(T.min(g0_l, 0.0) * log2e)
                        aux_dec[3, d] = T.exp2(T.min(g1_l, 0.0) * log2e)
                    for i, j in T.Parallel(64, 64):
                        dH_sh[i, j] = T.Cast(bf, dH_f0[i, j])
                        dH_sh[64 + i, j] = T.Cast(bf, dH_f1[i, j])
                    if use_seg:
                        keep_st_v = T.if_then_else(aux_i32_sh[0, 63] == 0, 1.0, 0.0)
                    T.sync_threads()
                    g_floor_v = 0.0
                    for gd in T.serial(64):
                        g_floor_v = T.min(g_floor_v, T.min(aux_dec[0, gd], aux_dec[1, gd]))
                    if g_floor_v >= -70.0:
                        for i, d in T.Parallel(64, 64):
                            eg0 = T.exp2(T.min(G_sh[i, d], 0.0) * log2e)
                            eg1 = T.exp2(T.min(G1_sh[i, d], 0.0) * log2e)
                            kv0 = T.Cast(accum, Ktmp_sh[i, d]) * T.min(aux_dec[2, d] / eg0, 1.0)
                            kv1 = T.Cast(accum, Ktmp_sh[i, 64 + d]) * T.min(aux_dec[3, d] / eg1, 1.0)
                            qv0 = T.Cast(accum, Qtmp_sh[i, d]) * eg0
                            qv1 = T.Cast(accum, Qtmp_sh[i, 64 + d]) * eg1
                            if use_seg:
                                in_last = aux_i32_sh[0, i] == aux_i32_sh[0, 63]
                                use_st = aux_i32_sh[0, i] == 0
                                kv0 = T.if_then_else(in_last, kv0, 0.0)
                                kv1 = T.if_then_else(in_last, kv1, 0.0)
                                qv0 = T.if_then_else(use_st, qv0, 0.0)
                                qv1 = T.if_then_else(use_st, qv1, 0.0)
                            Kdec_sh[i, d] = T.Cast(bf, kv0)
                            Kdec_sh[i, 64 + d] = T.Cast(bf, kv1)
                            Qg0_sh[i, d] = T.Cast(bf, qv0)
                            Qg1_sh[i, d] = T.Cast(bf, qv1)
                    else:
                        for i, d in T.Parallel(64, 64):
                            g0 = G_sh[i, d]
                            g1 = G1_sh[i, d]
                            kv0 = T.Cast(accum, Ktmp_sh[i, d]) * T.exp2(T.min(aux_dec[0, d] - g0, 0.0) * log2e)
                            kv1 = T.Cast(accum, Ktmp_sh[i, 64 + d]) * T.exp2(T.min(aux_dec[1, d] - g1, 0.0) * log2e)
                            qv0 = T.Cast(accum, Qtmp_sh[i, d]) * T.exp2(T.min(g0, 0.0) * log2e)
                            qv1 = T.Cast(accum, Qtmp_sh[i, 64 + d]) * T.exp2(T.min(g1, 0.0) * log2e)
                            if use_seg:
                                in_last = aux_i32_sh[0, i] == aux_i32_sh[0, 63]
                                use_st = aux_i32_sh[0, i] == 0
                                kv0 = T.if_then_else(in_last, kv0, 0.0)
                                kv1 = T.if_then_else(in_last, kv1, 0.0)
                                qv0 = T.if_then_else(use_st, qv0, 0.0)
                                qv1 = T.if_then_else(use_st, qv1, 0.0)
                            Kdec_sh[i, d] = T.Cast(bf, kv0)
                            Kdec_sh[i, 64 + d] = T.Cast(bf, kv1)
                            Qg0_sh[i, d] = T.Cast(bf, qv0)
                            Qg1_sh[i, d] = T.Cast(bf, qv1)
                    T.sync_threads()

                    # Stage 1: dV_new = AQK^T @ dO + Kdec @ dH OVERLAPPED with STG.128 dH_all + dH decay!
                    T.tcgen05_gemm(AQK_sh, dO_sh, acc_tmem, transpose_A=True, clear_accum=True, mbar=mbar_a0[0])
                    T.tcgen05_gemm(Kdec_sh, dH_sh, acc2_tmem, clear_accum=True, mbar=mbar_b0[0])
                    for i, j in T.Parallel(128, 64):
                        dH_all[bx, hx, h_base + i, v_base + j] = dH_sh[i, j]
                    for i, j in T.Parallel(64, 64):
                        dec0 = aux_dec[2, i]
                        dec1 = aux_dec[3, i]
                        if use_seg:
                            dec0 = dec0 * keep_st_v
                            dec1 = dec1 * keep_st_v
                        dH_f0[i, j] = dH_f0[i, j] * dec0
                        dH_f1[i, j] = dH_f1[i, j] * dec1
                    T.mbarrier_wait_parity(mbar_a0[0], p_a0)
                    p_a0 = p_a0 ^ 1
                    T.mbarrier_wait_parity(mbar_b0[0], p_b0)
                    p_b0 = p_b0 ^ 1
                    T.sync_threads()

                    T.copy(acc_tmem, dVn_f)
                    T.copy(acc2_tmem, tmp_f)
                    for i, j in T.Parallel(64, 64):
                        vn_v = dVn_f[i, j] + tmp_f[i, j]
                        dVn_sh[i, j] = T.Cast(bf, vn_v)
                        dvp = -vn_v
                        if use_seg:
                            dvp = T.if_then_else(aux_i32_sh[0, i] == 0, dvp, 0.0)
                        AQK_sh[i, j] = T.Cast(bf, dvp)
                    T.sync_threads()

                    # Stage 2: ALL 4 dH MMAs back-to-back, OVERLAPPED with STG.128 dV_new_all!
                    T.tcgen05_gemm(Qg0_sh, dO_sh, acc_tmem, transpose_A=True, clear_accum=True, mbar=mbar_a0[0])
                    T.tcgen05_gemm(W0_sh, AQK_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a1[0])
                    T.tcgen05_gemm(Qg1_sh, dO_sh, acc2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_b0[0])
                    T.tcgen05_gemm(W1_sh, AQK_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b1[0])
                    for i, j in T.Parallel(64, 64):
                        dV_new_all[bx, hx, t_base + i, v_base + j] = dVn_sh[i, j]
                    T.mbarrier_wait_parity(mbar_a0[0], p_a0)
                    p_a0 = p_a0 ^ 1
                    T.mbarrier_wait_parity(mbar_a1[0], p_a1)
                    p_a1 = p_a1 ^ 1
                    T.mbarrier_wait_parity(mbar_b0[0], p_b0)
                    p_b0 = p_b0 ^ 1
                    T.mbarrier_wait_parity(mbar_b1[0], p_b1)
                    p_b1 = p_b1 ^ 1
                    T.sync_threads()

                    # Drain dH updates + ONE hardware TMA burst for ALL 8 inputs of next_t!
                    T.copy(acc_tmem, tmp_f)
                    for i, j in T.Parallel(64, 64):
                        dH_f0[i, j] = dH_f0[i, j] + tmp_f[i, j]
                    T.copy(acc2_tmem, tmp_f)
                    for i, j in T.Parallel(64, 64):
                        dH_f1[i, j] = dH_f1[i, j] + tmp_f[i, j]
                    T.copy(G_cs[bx, hx, next_t : next_t + 64, 0:64], G_sh)
                    T.copy(G_cs[bx, hx, next_t : next_t + 64, 64:128], G1_sh)
                    T.copy(K_hat[bx, hx, next_t : next_t + 64, 0:128], Ktmp_sh)
                    T.copy(Q_hat[bx, hx, next_t : next_t + 64, 0:128], Qtmp_sh)
                    T.copy(W[bx, hx, next_t : next_t + 64, 0:64], W0_sh)
                    T.copy(W[bx, hx, next_t : next_t + 64, 64:128], W1_sh)
                    T.copy(Attn_qk[bx, hx, next_t : next_t + 64, 0:64], AQK_sh)
                    if l_aligned:
                        T.copy(dO[bx, hx, next_t : next_t + 64, v_base : v_base + 64], dO_sh)
                    else:
                        for i, j in T.Parallel(64, 64):
                            t = next_t + i
                            dO_sh[i, j] = T.if_then_else(t < L, dO[bx, hx, T.min(t, L - 1), v_base + j], T.Cast(bf, 0.0))
                    if use_seg:
                        for i in T.Parallel(64):
                            aux_i32_sh[0, i] = LocalRun[bx, next_t + i]
                    T.sync_threads()

                # TMA final dH0 store
                for i, j in T.Parallel(64, 64):
                    G_sh[i, j] = dH_f0[i, j]
                    G1_sh[i, j] = dH_f1[i, j]
                T.sync_threads()
                T.copy(G_sh, dH0[bx, hx, 0:64, v_base : v_base + 64])
                T.copy(G1_sh, dH0[bx, hx, 64:128, v_base : v_base + 64])

        return kda_chunk_bwd_dh_sm100_tmem

    @T.prim_func
    def kda_chunk_bwd_dh_sm100_tmem(
        Q_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        W: T.Tensor((B, H, S_pad, Kd), inter_ts),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        Attn_qk: T.Tensor((B, H, S_pad, BT), inter_ts),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        dO: T.Tensor((B, H, L, Vd), inter_ts),
        dHf: T.Tensor((B, H, Kd, Vd), accum),
        dPostH: T.Tensor(dpost_shape, accum),
        dH_all: T.Tensor((B, H, H_pad, Vd), inter_ts),
        dV_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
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

            # Dual uniform 64-row Blackwell TMEM accumulators (<= 128 cols) + one mbarrier per TMEM
            acc_tmem = T.alloc_tmem((64, 64), accum)
            mbar_a = T.alloc_barrier(1)
            p_a = T.alloc_var("int32")
            p_a = 0
            if has_k1:
                acc2_tmem = T.alloc_tmem((64, 64), accum)
                mbar_b = T.alloc_barrier(1)
                p_b = T.alloc_var("int32")
                p_b = 0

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
                    av = T.Cast(accum, Attn_qk[bx, hx, t_base + i, j])
                    ahi = T.Cast(bf, av)
                    AQK_hi_sh[i, j] = ahi
                    if high_prec:
                        AQK_lo_sh[i, j] = T.Cast(bf, av - T.Cast(accum, ahi))
                if l_aligned:
                    for i, j in T.Parallel(64, 64):
                        dov = T.Cast(accum, dO[bx, hx, t_base + i, v_base + j])
                        dohi = T.Cast(bf, dov)
                        V_hi_sh[i, j] = dohi
                        if high_prec:
                            V_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, dohi))
                else:
                    for i, j in T.Parallel(64, 64):
                        t = t_base + i
                        dov = T.if_then_else(t < L, T.Cast(accum, dO[bx, hx, T.min(t, L - 1), v_base + j]), 0.0)
                        dohi = T.Cast(bf, dov)
                        V_hi_sh[i, j] = dohi
                        if high_prec:
                            V_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, dohi))
                T.sync_threads()

                # dV_new part 1: Attn_qk^T @ dO
                T.tcgen05_gemm(AQK_hi_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=True, mbar=mbar_a[0])
                T.mbarrier_wait_parity(mbar_a[0], p_a)
                p_a = p_a ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(AQK_hi_sh, V_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0])
                    T.mbarrier_wait_parity(mbar_a[0], p_a)
                    p_a = p_a ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(AQK_lo_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0])
                    T.mbarrier_wait_parity(mbar_a[0], p_a)
                    p_a = p_a ^ 1
                    T.sync_threads()

                # dV_new part 2 (k0): + K_dec[:, 0:64] @ dH_f0 overlapped with dH_all[0:64] store!
                for i, j in T.Parallel(64, 64):
                    dhv = dH_f0[i, j]
                    Out_sh[i, j] = dhv
                    dhhi = T.Cast(bf, dhv)
                    dH_hi_sh[i, j] = dhhi
                    if high_prec:
                        dH_lo_sh[i, j] = T.Cast(bf, dhv - T.Cast(accum, dhhi))
                for i, d in T.Parallel(64, 64):
                    kv = T.Cast(accum, K_hat[bx, hx, t_base + i, d]) * T.exp2(
                        T.min(aux_f32_sh[0, d] - G_cs[bx, hx, t_base + i, d], 0.0) * log2e
                    )
                    if use_seg:
                        kv = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], kv, 0.0)
                    khi = T.Cast(bf, kv)
                    M_hi_sh[i, d] = khi
                    if high_prec:
                        M_lo_sh[i, d] = T.Cast(bf, kv - T.Cast(accum, khi))
                T.sync_threads()
                T.tcgen05_gemm(M_hi_sh, dH_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_a[0])
                if high_prec:
                    T.mbarrier_wait_parity(mbar_a[0], p_a)
                    p_a = p_a ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(M_hi_sh, dH_lo_sh, acc_tmem, clear_accum=False, mbar=mbar_a[0])
                    T.mbarrier_wait_parity(mbar_a[0], p_a)
                    p_a = p_a ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(M_lo_sh, dH_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_a[0])
                for i, j in T.Parallel(64, 64):
                    dH_all[bx, hx, h_base + i, v_base + j] = T.Cast(inter_ts, Out_sh[i, j])
                T.mbarrier_wait_parity(mbar_a[0], p_a)
                p_a = p_a ^ 1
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
                        kv = T.Cast(accum, K_hat[bx, hx, t_base + i, 64 + d]) * T.exp2(
                            T.min(aux_f32_sh[1, d] - G_cs[bx, hx, t_base + i, 64 + d], 0.0) * log2e
                        )
                        if use_seg:
                            kv = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], kv, 0.0)
                        khi = T.Cast(bf, kv)
                        M_hi_sh[i, d] = khi
                        if high_prec:
                            M_lo_sh[i, d] = T.Cast(bf, kv - T.Cast(accum, khi))
                    T.sync_threads()
                    T.tcgen05_gemm(M_hi_sh, dH_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_a[0])
                    if high_prec:
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(M_hi_sh, dH_lo_sh, acc_tmem, clear_accum=False, mbar=mbar_a[0])
                        T.mbarrier_wait_parity(mbar_a[0], p_a)
                        p_a = p_a ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(M_lo_sh, dH_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_a[0])
                    for i, j in T.Parallel(64, 64):
                        dH_all[bx, hx, h_base + 64 + i, v_base + j] = T.Cast(inter_ts, Out_sh[i, j])
                    T.mbarrier_wait_parity(mbar_a[0], p_a)
                    p_a = p_a ^ 1
                    T.sync_threads()

                # Drain dV_new -> stage into Out_sh & -dVn*uses_state into dH_hi/lo_sh; pack Q_g0 & W0!
                T.copy(acc_tmem, dVn_f)
                for i, j in T.Parallel(64, 64):
                    Out_sh[i, j] = dVn_f[i, j]
                if use_seg:
                    for i, j in T.Parallel(64, 64):
                        t = t_base + i
                        dov = T.if_then_else(
                            (t < L) & (aux_i32_sh[0, i] == 0),
                            T.Cast(accum, dO[bx, hx, T.min(t, L - 1), v_base + j]),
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
                for i, d in T.Parallel(64, 64):
                    qv = T.Cast(accum, Q_hat[bx, hx, t_base + i, d]) * T.exp2(
                        T.min(G_cs[bx, hx, t_base + i, d], 0.0) * log2e
                    )
                    qhi = T.Cast(bf, qv)
                    M_hi_sh[i, d] = qhi
                    if high_prec:
                        M_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                    wv = T.Cast(accum, W[bx, hx, t_base + i, d])
                    whi = T.Cast(bf, wv)
                    AQK_hi_sh[i, d] = whi
                    if high_prec:
                        AQK_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                T.sync_threads()

                # dH_f0 -> acc_tmem (1 MMA in flight at a time on mbar_a), overlapped with dV_new_all + dH_f0 decay!
                T.tcgen05_gemm(M_hi_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=True, mbar=mbar_a[0])
                T.mbarrier_wait_parity(mbar_a[0], p_a)
                p_a = p_a ^ 1
                T.sync_threads()
                if high_prec:
                    T.tcgen05_gemm(M_hi_sh, V_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0])
                    T.mbarrier_wait_parity(mbar_a[0], p_a)
                    p_a = p_a ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(M_lo_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0])
                    T.mbarrier_wait_parity(mbar_a[0], p_a)
                    p_a = p_a ^ 1
                    T.sync_threads()
                T.tcgen05_gemm(AQK_hi_sh, dH_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0])
                if high_prec:
                    T.mbarrier_wait_parity(mbar_a[0], p_a)
                    p_a = p_a ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(AQK_hi_sh, dH_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0])
                    T.mbarrier_wait_parity(mbar_a[0], p_a)
                    p_a = p_a ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(AQK_lo_sh, dH_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_a[0])
                for i, j in T.Parallel(64, 64):
                    dV_new_all[bx, hx, t_base + i, v_base + j] = T.Cast(inter_ts, Out_sh[i, j])
                for i, j in T.Parallel(64, 64):
                    dec = aux_f32_sh[2, i]
                    if use_seg:
                        dec = T.if_then_else(aux_i32_sh[0, 63] == 0, dec, 0.0)
                    dH_f0[i, j] = dH_f0[i, j] * dec
                T.mbarrier_wait_parity(mbar_a[0], p_a)
                p_a = p_a ^ 1
                T.sync_threads()

                if has_k1:
                    # Pack Q_g1 & W1, fire dH_f1 -> acc2_tmem, overlap acc_tmem drain + dH_f0 add + dH_f1 decay!
                    for i, d in T.Parallel(64, 64):
                        qv = T.Cast(accum, Q_hat[bx, hx, t_base + i, 64 + d]) * T.exp2(
                            T.min(G_cs[bx, hx, t_base + i, 64 + d], 0.0) * log2e
                        )
                        qhi = T.Cast(bf, qv)
                        M_hi_sh[i, d] = qhi
                        if high_prec:
                            M_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                        wv = T.Cast(accum, W[bx, hx, t_base + i, 64 + d])
                        whi = T.Cast(bf, wv)
                        AQK_hi_sh[i, d] = whi
                        if high_prec:
                            AQK_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                    T.sync_threads()
                    T.tcgen05_gemm(M_hi_sh, V_hi_sh, acc2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_b[0])
                    T.copy(acc_tmem, tmp_f)
                    for i, j in T.Parallel(64, 64):
                        dH_f0[i, j] = dH_f0[i, j] + tmp_f[i, j]
                    for i, j in T.Parallel(64, 64):
                        dec = aux_f32_sh[3, i]
                        if use_seg:
                            dec = T.if_then_else(aux_i32_sh[0, 63] == 0, dec, 0.0)
                        dH_f1[i, j] = dH_f1[i, j] * dec
                    T.mbarrier_wait_parity(mbar_b[0], p_b)
                    p_b = p_b ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(M_hi_sh, V_lo_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0])
                        T.mbarrier_wait_parity(mbar_b[0], p_b)
                        p_b = p_b ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(M_lo_sh, V_hi_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0])
                        T.mbarrier_wait_parity(mbar_b[0], p_b)
                        p_b = p_b ^ 1
                        T.sync_threads()
                    T.tcgen05_gemm(AQK_hi_sh, dH_hi_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0])
                    T.mbarrier_wait_parity(mbar_b[0], p_b)
                    p_b = p_b ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(
                            AQK_hi_sh, dH_lo_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0]
                        )
                        T.mbarrier_wait_parity(mbar_b[0], p_b)
                        p_b = p_b ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(
                            AQK_lo_sh, dH_hi_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_b[0]
                        )
                        T.mbarrier_wait_parity(mbar_b[0], p_b)
                        p_b = p_b ^ 1
                        T.sync_threads()
                    T.copy(acc2_tmem, tmp_f)
                    for i, j in T.Parallel(64, 64):
                        dH_f1[i, j] = dH_f1[i, j] + tmp_f[i, j]
                else:
                    T.copy(acc_tmem, tmp_f)
                    for i, j in T.Parallel(64, 64):
                        dH_f0[i, j] = dH_f0[i, j] + tmp_f[i, j]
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
    inter_dtype=None,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Backward Stage B2a (intra-chunk WY adjoints).

    Uses ``BK = 64, BV = 64``, dual uniform ``64x64`` TMEM accumulators (128 cols)
    with one phase-tracked mbarrier per TMEM accumulator, ``T.use_swizzle(panel_size=16)``,
    dual-TMEM overlap in Steps 2 & 3b (overlapping ``aux_tmem`` epilogues with
    ``mat1_tmem``), overlapped ``PrevH * dH`` reduction in Step 3, and 42 KiB
    ``default`` / 66 KiB ``highest`` SMEM (3 CTAs/SM).
    """
    ts = _dtype_str(dtype)
    bf = "bfloat16"
    accum = "float32"
    inter_ts = _dtype_str(inter_dtype) if inter_dtype is not None else accum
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
    inter_is_bf = inter_ts == bf
    is_fast_v128 = (not high_prec) and (Vd == 128) and inter_is_bf
    l_aligned = (not use_seg) and ((L % BT) == 0)
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else inter_ts

    @T.prim_func
    def kda_chunk_bwd_intra_sm100_tmem(
        V: T.Tensor((B, H, L, Vd), ts),
        Beta: T.Tensor((B, H, L), accum),
        K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        T_mat: T.Tensor((B, H, S_pad, BT), inter_ts),
        PrevH: T.Tensor((B, H, H_pad, Vd), inter_ts),
        dH_all: T.Tensor((B, H, H_pad, Vd), inter_ts),
        V_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
        dV_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
        dO: T.Tensor((B, H, L, Vd), inter_ts),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        Valid: T.Tensor(lr_shape, lr_dtype),
        dV: T.Tensor((B, H, L, Vd), ts),
        dBeta_v: T.Tensor((B, H, S_pad), accum),
        d_aqk_out: T.Tensor((B, H, S_pad, BT), inter_ts),
        d_pair_out: T.Tensor((B, H, S_pad, BT), inter_ts),
        d_kbeg_out: T.Tensor((B, H, S_pad, Kd), inter_ts),
        d_gl_state: T.Tensor((B, H, NC, Kd), accum),
    ):
        with T.Kernel(NC, H, B, threads=eff_threads) as (cx, hx, bx):
            T.use_swizzle(panel_size=16)
            t_base = cx * BT
            h_base = cx * Kd

            # 2D SMEM tiles FIRST (all exact 1024B multiples):
            # 58 KiB (default Vd=128 with resident Vn0_sh/Vn1_sh -> 3 CTAs/SM) / 42 KiB / 66 KiB (highest -> 3 CTAs/SM)
            T_hi_sh = T.alloc_shared((64, 64), bf)
            A_hi_sh = T.alloc_shared((64, 64), bf)
            B_hi_sh = T.alloc_shared((64, 64), bf)
            Out_sh = T.alloc_shared((64, 64), accum)
            if is_fast_v128:
                Vn0_sh = T.alloc_shared((64, 64), bf)
                Vn1_sh = T.alloc_shared((64, 64), bf)
            if high_prec:
                T_lo_sh = T.alloc_shared((64, 64), bf)
                A_lo_sh = T.alloc_shared((64, 64), bf)
                B_lo_sh = T.alloc_shared((64, 64), bf)

            # Aux 1D SMEM packed into 1024B buffers LAST
            aux_f32_sh = T.alloc_shared((4, 64), accum)
            aux_i32_sh = T.alloc_shared((4, 64), "int32")

            # Dual uniform 64-row Blackwell TMEM accumulators (128 cols <= 512) + one mbarrier per TMEM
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
            if inter_is_bf and (not high_prec):
                T.copy(T_mat[bx, hx, t_base : t_base + 64, 0:64], T_hi_sh)
            else:
                for i, j in T.Parallel(64, 64):
                    tv = T.Cast(accum, T_mat[bx, hx, t_base + i, j])
                    thi = T.Cast(bf, tv)
                    T_hi_sh[i, j] = thi
                    if high_prec:
                        T_lo_sh[i, j] = T.Cast(bf, tv - T.Cast(accum, thi))
            T.sync_threads()

            # 1. d_aqk = incl_same(dO @ V_new^T)
            for vb in T.serial(num_vb):
                v_base = vb * 64
                if inter_is_bf and (not high_prec):
                    if l_aligned:
                        T.copy(dO[bx, hx, t_base : t_base + 64, v_base : v_base + 64], A_hi_sh)
                    else:
                        for i, j in T.Parallel(64, 64):
                            t = t_base + i
                            A_hi_sh[i, j] = T.if_then_else(
                                t < L, dO[bx, hx, T.min(t, L - 1), v_base + j], T.Cast(bf, 0.0)
                            )
                    T.copy(V_new_all[bx, hx, t_base : t_base + 64, v_base : v_base + 64], B_hi_sh)
                else:
                    for i, j in T.Parallel(64, 64):
                        if l_aligned:
                            dov = T.Cast(accum, dO[bx, hx, t_base + i, v_base + j])
                        else:
                            t = t_base + i
                            dov = T.if_then_else(t < L, T.Cast(accum, dO[bx, hx, T.min(t, L - 1), v_base + j]), 0.0)
                        vnv = T.Cast(accum, V_new_all[bx, hx, t_base + i, v_base + j])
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
            if inter_is_bf:
                for i, j in T.Parallel(64, 64):
                    valid_pair = i >= j
                    if use_seg:
                        valid_pair = valid_pair & (aux_i32_sh[0, i] == aux_i32_sh[0, j])
                    A_hi_sh[i, j] = T.Cast(bf, T.if_then_else(valid_pair, tmp_f[i, j], 0.0))
                T.sync_threads()
                T.copy(A_hi_sh, d_aqk_out[bx, hx, t_base : t_base + 64, 0:64])
                T.sync_threads()
            else:
                for i, j in T.Parallel(64, 64):
                    valid_pair = i >= j
                    if use_seg:
                        valid_pair = valid_pair & (aux_i32_sh[0, i] == aux_i32_sh[0, j])
                    Out_sh[i, j] = T.if_then_else(valid_pair, tmp_f[i, j], 0.0)
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    d_aqk_out[bx, hx, t_base + i, j] = T.Cast(inter_ts, Out_sh[i, j])
                T.sync_threads()

            # 2. Back-to-back dT (mat1_tmem) + dV_beta (aux_tmem); keep dV_new resident in Vn0_sh/Vn1_sh!
            if is_fast_v128:
                # vb = 0 -> TMA load dV_new[:, 0:64] into Vn0_sh & V[:, 0:64] into A_hi_sh (when ts==bf & l_aligned)
                T.copy(dV_new_all[bx, hx, t_base : t_base + 64, 0:64], Vn0_sh)
                if l_aligned and (ts == bf):
                    T.copy(V[bx, hx, t_base : t_base + 64, 0:64], A_hi_sh)
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        vv = T.Cast(accum, A_hi_sh[i, j])
                        Out_sh[i, j] = vv
                        B_hi_sh[i, j] = T.Cast(bf, vv * aux_f32_sh[0, i])
                else:
                    for i, j in T.Parallel(64, 64):
                        if l_aligned:
                            vv = T.Cast(accum, V[bx, hx, t_base + i, j])
                        else:
                            t = t_base + i
                            is_live = aux_i32_sh[1, i] != 0
                            vv = T.if_then_else(is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), j]), 0.0)
                        Out_sh[i, j] = vv
                        B_hi_sh[i, j] = T.Cast(bf, vv * aux_f32_sh[0, i])
                T.sync_threads()
                T.tcgen05_gemm(Vn0_sh, B_hi_sh, mat1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_mat[0])
                T.tcgen05_gemm(T_hi_sh, Vn0_sh, aux_tmem, transpose_A=True, clear_accum=True, mbar=mbar_aux[0])
                T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                p_aux = p_aux ^ 1
                T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                p_mat = p_mat ^ 1
                T.sync_threads()
                T.copy(aux_tmem, tmp_f)
                for i, j in T.Parallel(64, 64):
                    prod_f[i, j] = tmp_f[i, j] * Out_sh[i, j]
                T.reduce_sum(prod_f, row_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    dbeta_acc_f[i] = dbeta_acc_f[i] + row_f[i]
                if l_aligned and (ts == bf):
                    for i, j in T.Parallel(64, 64):
                        A_hi_sh[i, j] = T.Cast(bf, tmp_f[i, j] * aux_f32_sh[0, i])
                    T.sync_threads()
                    T.copy(A_hi_sh, dV[bx, hx, t_base : t_base + 64, 0:64])
                    T.sync_threads()
                else:
                    if l_aligned:
                        for i, j in T.Parallel(64, 64):
                            Out_sh[i, j] = tmp_f[i, j] * aux_f32_sh[0, i]
                    else:
                        for i, j in T.Parallel(64, 64):
                            is_live = aux_i32_sh[1, i] != 0
                            Out_sh[i, j] = T.if_then_else(is_live, tmp_f[i, j] * aux_f32_sh[0, i], 0.0)
                    T.sync_threads()
                    if l_aligned:
                        for i, j in T.Parallel(64, 64):
                            dV[bx, hx, t_base + i, j] = T.Cast(ts, Out_sh[i, j])
                    else:
                        for i, j in T.Parallel(64, 64):
                            t = t_base + i
                            if t < L:
                                dV[bx, hx, t, j] = T.Cast(ts, Out_sh[i, j])
                    T.sync_threads()

                # vb = 1 -> TMA load dV_new[:, 64:128] into Vn1_sh & V[:, 64:128] into A_hi_sh
                T.copy(dV_new_all[bx, hx, t_base : t_base + 64, 64:128], Vn1_sh)
                if l_aligned and (ts == bf):
                    T.copy(V[bx, hx, t_base : t_base + 64, 64:128], A_hi_sh)
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        vv = T.Cast(accum, A_hi_sh[i, j])
                        Out_sh[i, j] = vv
                        B_hi_sh[i, j] = T.Cast(bf, vv * aux_f32_sh[0, i])
                else:
                    for i, j in T.Parallel(64, 64):
                        if l_aligned:
                            vv = T.Cast(accum, V[bx, hx, t_base + i, 64 + j])
                        else:
                            t = t_base + i
                            is_live = aux_i32_sh[1, i] != 0
                            vv = T.if_then_else(is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), 64 + j]), 0.0)
                        Out_sh[i, j] = vv
                        B_hi_sh[i, j] = T.Cast(bf, vv * aux_f32_sh[0, i])
                T.sync_threads()
                T.tcgen05_gemm(Vn1_sh, B_hi_sh, mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_mat[0])
                T.tcgen05_gemm(T_hi_sh, Vn1_sh, aux_tmem, transpose_A=True, clear_accum=True, mbar=mbar_aux[0])
                T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                p_aux = p_aux ^ 1
                T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                p_mat = p_mat ^ 1
                T.sync_threads()
                T.copy(aux_tmem, tmp_f)
                for i, j in T.Parallel(64, 64):
                    prod_f[i, j] = tmp_f[i, j] * Out_sh[i, j]
                T.reduce_sum(prod_f, row_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    dbeta_acc_f[i] = dbeta_acc_f[i] + row_f[i]
                if l_aligned and (ts == bf):
                    for i, j in T.Parallel(64, 64):
                        A_hi_sh[i, j] = T.Cast(bf, tmp_f[i, j] * aux_f32_sh[0, i])
                    T.sync_threads()
                    T.copy(A_hi_sh, dV[bx, hx, t_base : t_base + 64, 64:128])
                    T.sync_threads()
                else:
                    if l_aligned:
                        for i, j in T.Parallel(64, 64):
                            Out_sh[i, j] = tmp_f[i, j] * aux_f32_sh[0, i]
                    else:
                        for i, j in T.Parallel(64, 64):
                            is_live = aux_i32_sh[1, i] != 0
                            Out_sh[i, j] = T.if_then_else(is_live, tmp_f[i, j] * aux_f32_sh[0, i], 0.0)
                    T.sync_threads()
                    if l_aligned:
                        for i, j in T.Parallel(64, 64):
                            dV[bx, hx, t_base + i, 64 + j] = T.Cast(ts, Out_sh[i, j])
                    else:
                        for i, j in T.Parallel(64, 64):
                            t = t_base + i
                            if t < L:
                                dV[bx, hx, t, 64 + j] = T.Cast(ts, Out_sh[i, j])
                    T.sync_threads()
                # Negate (& mask for use_seg) resident Vn0_sh/Vn1_sh ONCE via A_hi_sh/B_hi_sh (0 RMW!) so Step 3
                # can TMA-load PrevH directly into B_hi_sh/A_hi_sh without negation!
                for i, j in T.Parallel(64, 64):
                    v0n = -T.Cast(accum, Vn0_sh[i, j])
                    v1n = -T.Cast(accum, Vn1_sh[i, j])
                    if use_seg:
                        use_st = aux_i32_sh[0, i] == 0
                        v0n = T.if_then_else(use_st, v0n, 0.0)
                        v1n = T.if_then_else(use_st, v1n, 0.0)
                    A_hi_sh[i, j] = T.Cast(bf, v0n)
                    B_hi_sh[i, j] = T.Cast(bf, v1n)
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    Vn0_sh[i, j] = A_hi_sh[i, j]
                    Vn1_sh[i, j] = B_hi_sh[i, j]
                T.sync_threads()
            else:
                for vb in T.serial(num_vb):
                    v_base = vb * 64
                    for i, j in T.Parallel(64, 64):
                        if l_aligned:
                            vv = T.Cast(accum, V[bx, hx, t_base + i, v_base + j])
                        else:
                            t = t_base + i
                            is_live = aux_i32_sh[1, i] != 0
                            vv = T.if_then_else(is_live, T.Cast(accum, V[bx, hx, T.min(t, L - 1), v_base + j]), 0.0)
                        Out_sh[i, j] = vv
                        dvnv = T.Cast(accum, dV_new_all[bx, hx, t_base + i, v_base + j])
                        vbv = vv * aux_f32_sh[0, i]
                        hi1 = T.Cast(bf, dvnv)
                        hi2 = T.Cast(bf, vbv)
                        A_hi_sh[i, j] = hi1
                        B_hi_sh[i, j] = hi2
                        if high_prec:
                            A_lo_sh[i, j] = T.Cast(bf, dvnv - T.Cast(accum, hi1))
                            B_lo_sh[i, j] = T.Cast(bf, vbv - T.Cast(accum, hi2))
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(
                            A_hi_sh, B_hi_sh, mat1_tmem, transpose_B=True, clear_accum=(vb == 0), mbar=mbar_mat[0]
                        )
                        T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                        p_mat = p_mat ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(
                            A_hi_sh, B_lo_sh, mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_mat[0]
                        )
                        T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                        p_mat = p_mat ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(
                            A_lo_sh, B_hi_sh, mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_mat[0]
                        )
                        T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                        p_mat = p_mat ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(T_hi_sh, A_hi_sh, aux_tmem, transpose_A=True, clear_accum=True, mbar=mbar_aux[0])
                        T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                        p_aux = p_aux ^ 1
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
                        for i, j in T.Parallel(64, 64):
                            prod_f[i, j] = tmp_f[i, j] * Out_sh[i, j]
                        T.reduce_sum(prod_f, row_f, dim=1, clear=True)
                        for i in T.Parallel(64):
                            dbeta_acc_f[i] = dbeta_acc_f[i] + row_f[i]
                    else:
                        T.tcgen05_gemm(
                            A_hi_sh, B_hi_sh, mat1_tmem, transpose_B=True, clear_accum=(vb == 0), mbar=mbar_mat[0]
                        )
                        T.tcgen05_gemm(T_hi_sh, A_hi_sh, aux_tmem, transpose_A=True, clear_accum=True, mbar=mbar_aux[0])
                        T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                        p_aux = p_aux ^ 1
                        T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                        p_mat = p_mat ^ 1
                        T.sync_threads()
                        T.copy(aux_tmem, tmp_f)
                        for i, j in T.Parallel(64, 64):
                            prod_f[i, j] = tmp_f[i, j] * Out_sh[i, j]
                        T.reduce_sum(prod_f, row_f, dim=1, clear=True)
                        for i in T.Parallel(64):
                            dbeta_acc_f[i] = dbeta_acc_f[i] + row_f[i]

                    if l_aligned:
                        for i, j in T.Parallel(64, 64):
                            Out_sh[i, j] = tmp_f[i, j] * aux_f32_sh[0, i]
                    else:
                        for i, j in T.Parallel(64, 64):
                            is_live = aux_i32_sh[1, i] != 0
                            Out_sh[i, j] = T.if_then_else(is_live, tmp_f[i, j] * aux_f32_sh[0, i], 0.0)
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

            # 3. For each kb: dW = d_vp @ S_in^T (overlapped with PrevH*dH reduce_sum!),
            #    then back-to-back d_kbeg (aux_tmem) + dT (mat1_tmem) with overlapped d_kbeg_out store!
            for kb in T.serial(num_kb):
                k_base = kb * 64
                T.clear(h_acc_f)
                if is_fast_v128:
                    # TMA load PrevH & dH_all halves -> fire Vn0 @ PrevH0^T then Vn1 @ PrevH1^T!
                    T.copy(PrevH[bx, hx, h_base + k_base : h_base + k_base + 64, 0:64], B_hi_sh)
                    T.copy(dH_all[bx, hx, h_base + k_base : h_base + k_base + 64, 0:64], A_hi_sh)
                    T.sync_threads()
                    for d, j in T.Parallel(64, 64):
                        dhv0 = T.Cast(accum, A_hi_sh[d, j])
                        if use_seg:
                            dhv0 = T.if_then_else(aux_i32_sh[0, 63] == 0, dhv0, 0.0)
                        prod_f[d, j] = T.Cast(accum, B_hi_sh[d, j]) * dhv0
                    T.tcgen05_gemm(Vn0_sh, B_hi_sh, aux_tmem, transpose_B=True, clear_accum=True, mbar=mbar_aux[0])
                    T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                    p_aux = p_aux ^ 1
                    T.sync_threads()
                    T.reduce_sum(prod_f, row_f, dim=1, clear=True)
                    for d in T.Parallel(64):
                        h_acc_f[d] = h_acc_f[d] + row_f[d]
                    T.copy(PrevH[bx, hx, h_base + k_base : h_base + k_base + 64, 64:128], B_hi_sh)
                    T.copy(dH_all[bx, hx, h_base + k_base : h_base + k_base + 64, 64:128], A_hi_sh)
                    T.sync_threads()
                    for d, j in T.Parallel(64, 64):
                        dhv1 = T.Cast(accum, A_hi_sh[d, j])
                        if use_seg:
                            dhv1 = T.if_then_else(aux_i32_sh[0, 63] == 0, dhv1, 0.0)
                        prod_f[d, j] = T.Cast(accum, B_hi_sh[d, j]) * dhv1
                    T.tcgen05_gemm(Vn1_sh, B_hi_sh, aux_tmem, transpose_B=True, clear_accum=False, mbar=mbar_aux[0])
                    T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                    p_aux = p_aux ^ 1
                    T.sync_threads()
                    T.reduce_sum(prod_f, row_f, dim=1, clear=True)
                    for d in T.Parallel(64):
                        h_acc_f[d] = h_acc_f[d] + row_f[d]
                else:
                    for vb in T.serial(num_vb):
                        v_base = vb * 64
                        for i, j in T.Parallel(64, 64):
                            dvp = -T.Cast(accum, dV_new_all[bx, hx, t_base + i, v_base + j])
                            if use_seg:
                                dvp = T.if_then_else(aux_i32_sh[0, i] == 0, dvp, 0.0)
                            hi1 = T.Cast(bf, dvp)
                            A_hi_sh[i, j] = hi1
                            if high_prec:
                                A_lo_sh[i, j] = T.Cast(bf, dvp - T.Cast(accum, hi1))
                        for d, j in T.Parallel(64, 64):
                            hv = T.Cast(accum, PrevH[bx, hx, h_base + k_base + d, v_base + j])
                            dhv = T.Cast(accum, dH_all[bx, hx, h_base + k_base + d, v_base + j])
                            if use_seg:
                                dhv = T.if_then_else(aux_i32_sh[0, 63] == 0, dhv, 0.0)
                            prod_f[d, j] = hv * dhv
                            hhi = T.Cast(bf, hv)
                            B_hi_sh[d, j] = hhi
                            if high_prec:
                                B_lo_sh[d, j] = T.Cast(bf, hv - T.Cast(accum, hhi))
                        T.sync_threads()
                        T.tcgen05_gemm(
                            A_hi_sh, B_hi_sh, aux_tmem, transpose_B=True, clear_accum=(vb == 0), mbar=mbar_aux[0]
                        )
                        if high_prec:
                            T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                            p_aux = p_aux ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(
                                A_hi_sh, B_lo_sh, aux_tmem, transpose_B=True, clear_accum=False, mbar=mbar_aux[0]
                            )
                            T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                            p_aux = p_aux ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(
                                A_lo_sh, B_hi_sh, aux_tmem, transpose_B=True, clear_accum=False, mbar=mbar_aux[0]
                            )
                        T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                        p_aux = p_aux ^ 1
                        T.sync_threads()
                        T.reduce_sum(prod_f, row_f, dim=1, clear=True)
                        for d in T.Parallel(64):
                            h_acc_f[d] = h_acc_f[d] + row_f[d]

                for d in T.Parallel(64):
                    eg_last = T.exp2(T.min(G_cs[bx, hx, t_base + 63, k_base + d], 0.0) * log2e)
                    d_gl_state[bx, hx, cx, k_base + d] = h_acc_f[d] * eg_last

                T.copy(aux_tmem, tmp_f)
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    dwv = tmp_f[i, d]
                    kbegv = (
                        T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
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
                if high_prec:
                    T.tcgen05_gemm(A_hi_sh, B_hi_sh, mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_mat[0])
                    T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                    p_mat = p_mat ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_hi_sh, B_lo_sh, mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_mat[0])
                    T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                    p_mat = p_mat ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_lo_sh, B_hi_sh, mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_mat[0])
                    T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                    p_mat = p_mat ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(T_hi_sh, A_hi_sh, aux_tmem, transpose_A=True, clear_accum=True, mbar=mbar_aux[0])
                    T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                    p_aux = p_aux ^ 1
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
                else:
                    T.tcgen05_gemm(A_hi_sh, B_hi_sh, mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_mat[0])
                    T.tcgen05_gemm(T_hi_sh, A_hi_sh, aux_tmem, transpose_A=True, clear_accum=True, mbar=mbar_aux[0])
                    T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                    p_aux = p_aux ^ 1
                    T.mbarrier_wait_parity(mbar_mat[0], p_mat)
                    p_mat = p_mat ^ 1
                    T.sync_threads()
                    T.copy(aux_tmem, tmp_f)
                    if inter_is_bf:
                        for i, d in T.Parallel(64, 64):
                            A_hi_sh[i, d] = T.Cast(bf, tmp_f[i, d])
                        T.sync_threads()
                        T.copy(A_hi_sh, d_kbeg_out[bx, hx, t_base : t_base + 64, k_base : k_base + 64])
                        T.sync_threads()
                    else:
                        for i, d in T.Parallel(64, 64):
                            Out_sh[i, d] = tmp_f[i, d]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            d_kbeg_out[bx, hx, t_base + i, k_base + d] = T.Cast(inter_ts, Out_sh[i, d])
                        T.sync_threads()
                if high_prec:
                    for i, d in T.Parallel(64, 64):
                        d_kbeg_out[bx, hx, t_base + i, k_base + d] = T.Cast(inter_ts, Out_sh[i, d])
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
            if inter_is_bf:
                for i, j in T.Parallel(64, 64):
                    valid_pair = i > j
                    if use_seg:
                        valid_pair = valid_pair & (aux_i32_sh[0, i] == aux_i32_sh[0, j])
                    A_hi_sh[i, j] = T.Cast(bf, T.if_then_else(valid_pair, tmp_f[i, j], 0.0))
                T.sync_threads()
                T.copy(A_hi_sh, d_pair_out[bx, hx, t_base : t_base + 64, 0:64])
            else:
                for i, j in T.Parallel(64, 64):
                    valid_pair = i > j
                    if use_seg:
                        valid_pair = valid_pair & (aux_i32_sh[0, i] == aux_i32_sh[0, j])
                    Out_sh[i, j] = T.if_then_else(valid_pair, tmp_f[i, j], 0.0)
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    d_pair_out[bx, hx, t_base + i, j] = T.Cast(inter_ts, Out_sh[i, j])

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
    use_qk_l2norm: bool = True,
    dtype="bfloat16",
    inter_dtype=None,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Backward Stage B2b + Fused L2-Norm Backward.

    Emits final ``(dQ_out, dK_out, dBeta_out, dDecay_out)`` directly (eliminating the
    separate ``kda_l2norm_bwd`` kernel launch and 2.69 GB/layer FP32 ``dQ_pre/dK_pre``
    HBM traffic):

    * Fast path ``(not high_prec) and (Kd == 128) and (inter_ts == bf16)``:
      - Three uniform ``64x64`` TMEM accumulators (192 cols -> 2 CTAs/SM) + 110-111 KiB
        exact-1024B-multiple SMEM (<= 113 KiB -> 2 CTAs/SM) with exact FP32 ``dQ0_s/dK0_s``.
      - Packed back-to-back **L1+L2** and **L3+L4** GEMM-1 bursts (cuts wait points 2x).
      - Warp-uniform 3-``T.exp2`` 4x4 diagonal recurrence via ``S1_sh`` (4x fewer SFUs,
        zero ``T.exp2`` inside ``T.Parallel(64, 64)``).
      - 4D hardware TMA ``T.copy`` for ``G_cs``, ``K_hat``, ``Q_hat``, ``PrevH``,
        ``dH_all``, ``V_new_all``, ``dO``, ``dQ_out``, ``dK_out``, and ``dDecay_out``.
    * Exact ``high_prec=True`` / ``Kd == 64`` path: preserves exact ``bf16x3`` math,
      adds 4D ``T.copy`` for ``G_cs``/``dDecay_out``, and fuses exact FP32 L2-norm bwd.
    """
    ts = _dtype_str(dtype)
    bf = "bfloat16"
    accum = "float32"
    inter_ts = _dtype_str(inter_dtype) if inter_dtype is not None else accum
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
    inter_is_bf = inter_ts == bf
    ts_is_bf = ts == bf
    is_fast_128 = (not high_prec) and (Kd == 128) and inter_is_bf
    scale = 1.0 / math.sqrt(Kd)
    inv_scale = math.sqrt(Kd)
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else inter_ts

    if is_fast_128:
        fast_threads = 256

        @T.prim_func
        def kda_chunk_bwd_dqk_sm100_tmem(
            Beta: T.Tensor((B, H, L), accum),
            Q_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
            K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
            Q_inv: T.Tensor((B, H, S_pad), accum),
            K_inv: T.Tensor((B, H, S_pad), accum),
            G_cs: T.Tensor((B, H, S_pad, Kd), accum),
            PrevH: T.Tensor((B, H, H_pad, Vd), inter_ts),
            dH_all: T.Tensor((B, H, H_pad, Vd), inter_ts),
            V_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
            dO: T.Tensor((B, H, L, Vd), inter_ts),
            dBeta_v: T.Tensor((B, H, S_pad), accum),
            d_aqk: T.Tensor((B, H, S_pad, BT), inter_ts),
            d_pair: T.Tensor((B, H, S_pad, BT), inter_ts),
            d_kbeg: T.Tensor((B, H, S_pad, Kd), inter_ts),
            d_gl_state: T.Tensor((B, H, NC, Kd), accum),
            LocalRun: T.Tensor(lr_shape, lr_dtype),
            Valid: T.Tensor(lr_shape, lr_dtype),
            dQ_out: T.Tensor((B, H, L, Kd), ts),
            dK_out: T.Tensor((B, H, L, Kd), ts),
            dBeta_out: T.Tensor((B, H, L), accum),
            dDecay_out: T.Tensor((B, H, L, Kd), accum),
        ):
            with T.Kernel(NC, H, B, threads=fast_threads) as (cx, hx, bx):
                T.use_swizzle(panel_size=16)
                tid = T.get_thread_binding(0)
                t_base = cx * BT
                h_base = cx * Kd

                # 2D SMEM tiles FIRST (1024B multiples; total 111 KiB aligned / 112 KiB unaligned -> 2 CTAs/SM!)
                A128_sh = T.alloc_shared((128, 64), bf)
                B64_sh = T.alloc_shared((64, 64), bf)
                K_hat_s = T.alloc_shared((64, 64), bf)
                Q_hat_s = T.alloc_shared((64, 64), bf)
                daqk_diag_s = T.alloc_shared((64, 16), bf)
                dpair_diag_s = T.alloc_shared((64, 16), bf)
                gc_s = T.alloc_shared((64, 64), accum)
                S1_sh = T.alloc_shared((64, 64), accum)
                if use_qk_l2norm:
                    dQ0_s = T.alloc_shared((64, 64), accum)
                    dK0_s = T.alloc_shared((64, 64), accum)

                # Packed 1D aux SMEM LAST (3072B + optional 1024B):
                # [0]=beta, [1]=q_inv, [2]=k_inv, [3]=dotq, [4]=dotk,
                # [5]=g_mid/suf1, [6]=eg_mid/suf2, [7]=span/suf3, [8]=red_lo/ep63, [9]=red_hi, [10]=dbeta_acc
                aux_f32_sh = T.alloc_shared((12, 64), accum)
                if not l_aligned:
                    aux_i32_sh = T.alloc_shared((4, 64), "int32")

                # Three uniform 128-row Blackwell TMEM accumulators (192 cols <= 256 -> 2 CTAs/SM)
                # Dedicated per-stage mbarriers (zero cross-branch parity drift across kb / _r1 / _dy!).
                T0_tmem = T.alloc_tmem((128, 64), accum)
                T1_tmem = T.alloc_tmem((128, 64), accum)
                T2_tmem = T.alloc_tmem((128, 64), accum)
                mbar_qeg = T.alloc_barrier(1)
                mbar_ks = T.alloc_barrier(1)
                mbar_r1_0 = T.alloc_barrier(1)
                mbar_r1_2 = T.alloc_barrier(1)
                mbar_dy = T.alloc_barrier(1)
                p_r1_2 = T.alloc_var("int32")
                p_r1_2 = 0

                suf_acc = T.alloc_var(accum)
                ks_acc = T.alloc_var(accum)
                span_max = T.alloc_var(accum)
                dbeta_t = T.alloc_var(accum)
                dotq_t = T.alloc_var(accum)
                dotk_t = T.alloc_var(accum)
                dbeta_t = 0.0
                dotq_t = 0.0
                dotk_t = 0.0

                # Compact fragments at threads=256 (16+16+16+32+1 = 81 regs/thr -> zero .local spills, 16 warps/SM!)
                dq_a_f = T.alloc_fragment((64, 64), accum)
                dkb_p_f = T.alloc_fragment((64, 64), accum)
                dk_ap_f = T.alloc_fragment((64, 64), accum)
                F128_tmp = T.alloc_fragment((128, 64), accum)
                row128_f = T.alloc_fragment((128,), accum)

                if tid < 64:
                    t = t_base + tid
                    if use_seg:
                        aux_i32_sh[0, tid] = LocalRun[bx, t]
                        live_i = Valid[bx, t]
                        aux_i32_sh[1, tid] = live_i
                        aux_f32_sh[0, tid] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
                    elif l_aligned:
                        aux_f32_sh[0, tid] = Beta[bx, hx, t]
                    else:
                        aux_i32_sh[0, tid] = 0
                        live_i = T.if_then_else(t < L, 1, 0)
                        aux_i32_sh[1, tid] = live_i
                        aux_f32_sh[0, tid] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
                    if use_qk_l2norm:
                        aux_f32_sh[1, tid] = Q_inv[bx, hx, t]
                        aux_f32_sh[2, tid] = K_inv[bx, hx, t]
                    dbeta_t = dBeta_v[bx, hx, t]
                for i, c in T.Parallel(64, 16):
                    col = (i // 16) * 16 + c
                    daqk_diag_s[i, c] = d_aqk[bx, hx, t_base + i, col]
                    dpair_diag_s[i, c] = d_pair[bx, hx, t_base + i, col]
                T.sync_threads()

                for kb in T.serial(2):
                    k_base = kb * 64
                    # Hardware 4D TMA loads of G_cs, K_hat, Q_hat ONCE per kb
                    T.copy(G_cs[bx, hx, t_base : t_base + 64, k_base : k_base + 64], gc_s)
                    T.copy(K_hat[bx, hx, t_base : t_base + 64, k_base : k_base + 64], K_hat_s)
                    T.copy(Q_hat[bx, hx, t_base : t_base + 64, k_base : k_base + 64], Q_hat_s)
                    T.sync_threads()

                    # 1. d_qeg = dO @ PrevH^T -> T0_tmem[0:64]; d_ks = V_new @ dH_all^T -> T1_tmem[64:128]!
                    for vb in T.serial(num_vb):
                        v_base = vb * 64
                        if l_aligned:
                            for i, j in T.Parallel(64, 64):
                                A128_sh[i, j] = dO[bx, hx, t_base + i, v_base + j]
                                A128_sh[64 + i, j] = V_new_all[bx, hx, t_base + i, v_base + j]
                        else:
                            for i, j in T.Parallel(64, 64):
                                t = t_base + i
                                dov0 = T.if_then_else(t < L, T.Cast(accum, dO[bx, hx, T.min(t, L - 1), v_base + j]), 0.0)
                                if use_seg:
                                    A128_sh[i, j] = T.Cast(bf, T.if_then_else(aux_i32_sh[0, i] == 0, dov0, 0.0))
                                else:
                                    A128_sh[i, j] = T.Cast(bf, dov0)
                                A128_sh[64 + i, j] = V_new_all[bx, hx, t_base + i, v_base + j]
                        T.copy(PrevH[bx, hx, h_base + k_base : h_base + k_base + 64, v_base : v_base + 64], B64_sh)
                        T.sync_threads()
                        T.tcgen05_gemm(
                            A128_sh, B64_sh, T0_tmem, transpose_B=True, clear_accum=(vb == 0), mbar=mbar_qeg[0]
                        )
                        T.mbarrier_wait_parity(mbar_qeg[0], (kb * num_vb + vb) % 2)
                        T.sync_threads()
                        T.copy(dH_all[bx, hx, h_base + k_base : h_base + k_base + 64, v_base : v_base + 64], B64_sh)
                        T.sync_threads()
                        T.tcgen05_gemm(
                            A128_sh, B64_sh, T1_tmem, transpose_B=True, clear_accum=(vb == 0), mbar=mbar_ks[0]
                        )
                        T.mbarrier_wait_parity(mbar_ks[0], (kb * num_vb + vb) % 2)
                        T.sync_threads()

                    # Compute per-channel midpoint & span_max -> choose 3-MMA Rank-1 Fast Path vs 4-Level Dyadic!
                    # Stage SMEM reads into T.alloc_var registers unconditionally before the tid < 64 write
                    # so ThreadSync("shared.dyn") never sees SMEM read+write inside a divergent if (B300 deadlock).
                    d_mid = tid % 64
                    suf_acc = gc_s[0, d_mid]
                    ks_acc = gc_s[63, d_mid]
                    span_max = 0.5 * (suf_acc + ks_acc)
                    ks_acc = (suf_acc - ks_acc) * log2e
                    suf_acc = T.exp2(T.min(span_max, 0.0) * log2e)
                    T.sync_threads()
                    if tid < 64:
                        aux_f32_sh[5, tid] = span_max
                        aux_f32_sh[6, tid] = suf_acc
                        aux_f32_sh[7, tid] = ks_acc
                    T.sync_threads()
                    span_max = 0.0
                    for di in T.serial(64):
                        span_max = T.max(span_max, aux_f32_sh[7, di])
                    use_r1 = T.if_then_else(span_max <= 100.0, 1, 0)

                    # 2A. FAST PATH (span_max <= 100.0, 99.99% of Kimi-K3):
                    #     ONLY 4,096 T.exp2 ops + 3 tcgen05 MMAs + ZERO 4x4 scalar loop + ZERO divergent SMEM hazards!
                    for _r1 in T.serial(use_r1):
                        for i, d in T.Parallel(64, 64):
                            S1_sh[i, d] = T.exp2((gc_s[i, d] - aux_f32_sh[5, d]) * log2e)
                        T.sync_threads()
                        # gc_s is now FREE FP32 scratch (eg = S1_sh * eg_mid, eks = S1_sh[63]/S1_sh)!
                        T.copy(T0_tmem, F128_tmp)
                        for i, d in T.Parallel(128, 64):
                            if i < 64:
                                gc_s[i % 64, d] = F128_tmp[i, d]
                        T.sync_threads()
                        # GEMM-1: [d_aqk; d_pair] @ (K * e_neg) -> T0_tmem (128x64x64), fused with dq_a_f init!
                        # Split SMEM->reg (using dead dkb_p_f) from reg/GMEM->swizzled SMEM (zero loop-internal syncs).
                        for i, d in T.Parallel(64, 64):
                            ep = S1_sh[i, d]
                            dq_a_f[i, d] = gc_s[i, d] * (ep * aux_f32_sh[6, d])
                            dkb_p_f[i, d] = T.Cast(accum, K_hat_s[i, d]) / ep
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            A128_sh[i, d] = d_aqk[bx, hx, t_base + i, d]
                            A128_sh[64 + i, d] = d_pair[bx, hx, t_base + i, d]
                            B64_sh[i, d] = T.Cast(bf, dkb_p_f[i, d])
                        T.sync_threads()
                        T.tcgen05_gemm(A128_sh, B64_sh, T0_tmem, clear_accum=True, mbar=mbar_r1_0[0])
                        T.mbarrier_wait_parity(mbar_r1_0[0], 0)
                        T.sync_threads()
                        T.copy(T0_tmem, F128_tmp)
                        for i, d in T.Parallel(128, 64):
                            if i < 64:
                                gc_s[i % 64, d] = F128_tmp[i, d]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            dq_a_f[i, d] = dq_a_f[i, d] + gc_s[i, d] * S1_sh[i, d]
                        T.sync_threads()
                        for i, d in T.Parallel(128, 64):
                            if i >= 64:
                                gc_s[i % 64, d] = F128_tmp[i, d]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            dkb_p_f[i, d] = gc_s[i, d] * S1_sh[i, d]
                        T.sync_threads()
                        # In-SMEM transpose resident d_aqk & d_pair inside A128_sh (0 global re-reads!)
                        for i, j in T.Parallel(64, 64):
                            B64_sh[i, j] = A128_sh[j, i]
                        T.sync_threads()
                        for i, j in T.Parallel(64, 64):
                            A128_sh[i, j] = B64_sh[i, j]
                        T.sync_threads()
                        for i, j in T.Parallel(64, 64):
                            B64_sh[i, j] = A128_sh[64 + j, i]
                        T.sync_threads()
                        for i, j in T.Parallel(64, 64):
                            A128_sh[64 + i, j] = B64_sh[i, j]
                        T.sync_threads()

                        # GEMM-2a: A128_sh[0:64] (=d_aqk^T) @ (Q * e_pos) -> T2_tmem[0:64] (stage via dead dk_ap_f)
                        for i, d in T.Parallel(64, 64):
                            dk_ap_f[i, d] = T.Cast(accum, Q_hat_s[i, d]) * S1_sh[i, d]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            B64_sh[i, d] = T.Cast(bf, dk_ap_f[i, d])
                        T.sync_threads()
                        T.tcgen05_gemm(A128_sh, B64_sh, T2_tmem, clear_accum=True, mbar=mbar_r1_2[0])
                        T.mbarrier_wait_parity(mbar_r1_2[0], p_r1_2)
                        p_r1_2 = p_r1_2 ^ 1
                        T.sync_threads()
                        # GEMM-2b: A128_sh[64:128] (=d_pair^T) @ (beta * K * e_pos) -> T0_tmem[64:128]
                        for i, d in T.Parallel(64, 64):
                            dk_ap_f[i, d] = T.Cast(accum, K_hat_s[i, d]) * aux_f32_sh[0, i] * S1_sh[i, d]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            B64_sh[i, d] = T.Cast(bf, dk_ap_f[i, d])
                        T.sync_threads()
                        T.tcgen05_gemm(A128_sh, B64_sh, T0_tmem, clear_accum=True, mbar=mbar_r1_0[0])
                        T.mbarrier_wait_parity(mbar_r1_0[0], 1)
                        T.sync_threads()
                        T.copy(T2_tmem, F128_tmp)
                        for i, d in T.Parallel(128, 64):
                            if i < 64:
                                gc_s[i % 64, d] = F128_tmp[i, d]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            dk_ap_f[i, d] = gc_s[i, d] / S1_sh[i, d]
                        T.sync_threads()
                        T.copy(T0_tmem, F128_tmp)
                        for i, d in T.Parallel(128, 64):
                            if i >= 64:
                                gc_s[i % 64, d] = F128_tmp[i, d]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            dk_ap_f[i, d] = dk_ap_f[i, d] + gc_s[i, d] / S1_sh[i, d]
                        T.sync_threads()

                        # Handoff to common Step 4: gc_s = eg, S1_sh = eks (0 extra exp2, 0 divergent SMEM hazards!)
                        for i, d in T.Parallel(64, 64):
                            gc_s[i, d] = S1_sh[i, d] * aux_f32_sh[6, d]
                        T.sync_threads()
                        for r, d in T.Parallel(128, 64):
                            F128_tmp[r, d] = T.min(S1_sh[63, d] / S1_sh[r % 64, d], 1.0)
                        T.sync_threads()
                        for r, d in T.Parallel(128, 64):
                            if r < 64:
                                S1_sh[r % 64, d] = F128_tmp[r, d]
                        T.sync_threads()

                    # 2B. FALLBACK PATH (span_max > 100.0): exact 4-level dyadic + 4x4 diagonal (dedicated mbar_dy!)
                    for _dy in T.serial(1 - use_r1):
                        T.copy(T0_tmem, F128_tmp)
                        for i, d in T.Parallel(128, 64):
                            if i < 64:
                                S1_sh[i % 64, d] = F128_tmp[i, d]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            dq_a_f[i, d] = S1_sh[i, d] * T.exp2(T.min(gc_s[i, d], 0.0) * log2e)
                        T.clear(dkb_p_f)
                        T.clear(dk_ap_f)
                        T.sync_threads()

                        # Level 1 (32x32)
                        for i, j in T.Parallel(64, 32):
                            A128_sh[i, 32 + j] = T.Cast(bf, 0.0)
                            A128_sh[64 + i, j] = T.Cast(bf, 0.0)
                            A128_sh[64 + i, 32 + j] = T.Cast(bf, 0.0)
                        for r, c in T.Parallel(32, 32):
                            A128_sh[r, c] = d_aqk[bx, hx, t_base + 32 + r, c]
                            A128_sh[32 + r, c] = d_pair[bx, hx, t_base + 32 + r, c]
                        for j, d in T.Parallel(32, 64):
                            b32 = T.exp2(T.min(gc_s[32, d] - gc_s[j, d], 0.0) * log2e)
                            B64_sh[j, d] = T.Cast(bf, T.Cast(accum, K_hat_s[j, d]) * b32)
                            B64_sh[32 + j, d] = T.Cast(bf, 0.0)
                        T.sync_threads()
                        T.tcgen05_gemm(A128_sh, B64_sh, T0_tmem, clear_accum=True, mbar=mbar_dy[0])
                        T.mbarrier_wait_parity(mbar_dy[0], 0)
                        T.sync_threads()
                        T.copy(T0_tmem, F128_tmp)
                        for i, d in T.Parallel(128, 64):
                            if i < 64:
                                S1_sh[i % 64, d] = F128_tmp[i, d]
                        T.sync_threads()
                        for r, d in T.Parallel(32, 64):
                            src_r = 32 + r
                            a32 = T.exp2(T.min(gc_s[src_r, d] - gc_s[32, d], 0.0) * log2e)
                            B64_sh[r, d] = T.Cast(bf, T.Cast(accum, Q_hat_s[src_r, d]) * a32)
                            B64_sh[src_r, d] = T.Cast(bf, T.Cast(accum, K_hat_s[src_r, d]) * aux_f32_sh[0, src_r] * a32)
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            if i >= 32:
                                a32 = T.exp2(T.min(gc_s[i, d] - gc_s[32, d], 0.0) * log2e)
                                dq_a_f[i, d] = dq_a_f[i, d] + S1_sh[i % 32, d] * a32
                                dkb_p_f[i, d] = dkb_p_f[i, d] + S1_sh[i, d] * a32
                        T.sync_threads()
                        for i, j in T.Parallel(64, 64):
                            S1_sh[i, j] = T.Cast(accum, A128_sh[j, i])
                        T.sync_threads()
                        for i, j in T.Parallel(64, 64):
                            A128_sh[i, j] = T.Cast(bf, S1_sh[i, j])
                            A128_sh[64 + i, j] = T.Cast(bf, 0.0)
                        T.sync_threads()
                        T.tcgen05_gemm(A128_sh, B64_sh, T0_tmem, clear_accum=True, mbar=mbar_dy[0])
                        T.mbarrier_wait_parity(mbar_dy[0], 1)
                        T.sync_threads()
                        T.copy(T0_tmem, F128_tmp)
                        for i, d in T.Parallel(128, 64):
                            if i < 64:
                                S1_sh[i % 64, d] = F128_tmp[i, d]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            if i < 32:
                                b32 = T.exp2(T.min(gc_s[32, d] - gc_s[i, d], 0.0) * log2e)
                                dk_ap_f[i, d] = dk_ap_f[i, d] + S1_sh[i, d] * b32
                        T.sync_threads()

                        # Level 2 (2x 16x16)
                        for i, j in T.Parallel(64, 64):
                            A128_sh[i, j] = T.Cast(bf, 0.0)
                            A128_sh[64 + i, j] = T.Cast(bf, 0.0)
                        T.sync_threads()
                        for rc, c in T.Parallel(32, 16):
                            grp = rc // 16
                            r = rc % 16
                            src_r = 16 + grp * 32 + r
                            src_c = grp * 32 + c
                            A128_sh[grp * 32 + r, grp * 16 + c] = d_aqk[bx, hx, t_base + src_r, src_c]
                            A128_sh[grp * 32 + 16 + r, grp * 16 + c] = d_pair[bx, hx, t_base + src_r, src_c]
                        for j, d in T.Parallel(32, 64):
                            grp = j // 16
                            ref_r = 16 + grp * 32
                            src_c = grp * 32 + (j % 16)
                            b16 = T.exp2(T.min(gc_s[ref_r, d] - gc_s[src_c, d], 0.0) * log2e)
                            B64_sh[j, d] = T.Cast(bf, T.Cast(accum, K_hat_s[src_c, d]) * b16)
                            B64_sh[32 + j, d] = T.Cast(bf, 0.0)
                        T.sync_threads()
                        T.tcgen05_gemm(A128_sh, B64_sh, T0_tmem, clear_accum=True, mbar=mbar_dy[0])
                        T.mbarrier_wait_parity(mbar_dy[0], 0)
                        T.sync_threads()
                        T.copy(T0_tmem, F128_tmp)
                        for i, d in T.Parallel(128, 64):
                            if i < 64:
                                S1_sh[i % 64, d] = F128_tmp[i, d]
                        T.sync_threads()
                        for r, d in T.Parallel(32, 64):
                            grp = r // 16
                            ref_r = 16 + grp * 32
                            src_r = ref_r + (r % 16)
                            dst_q = grp * 32 + (r % 16)
                            dst_k = grp * 32 + 16 + (r % 16)
                            af = T.exp2(T.min(gc_s[src_r, d] - gc_s[ref_r, d], 0.0) * log2e)
                            B64_sh[dst_q, d] = T.Cast(bf, T.Cast(accum, Q_hat_s[src_r, d]) * af)
                            B64_sh[dst_k, d] = T.Cast(bf, T.Cast(accum, K_hat_s[src_r, d]) * aux_f32_sh[0, src_r] * af)
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            if (i >= 16) & (i < 32):
                                af0 = T.exp2(T.min(gc_s[i, d] - gc_s[16, d], 0.0) * log2e)
                                dq_a_f[i, d] = dq_a_f[i, d] + S1_sh[i % 16, d] * af0
                                dkb_p_f[i, d] = dkb_p_f[i, d] + S1_sh[i, d] * af0
                            if i >= 48:
                                af1 = T.exp2(T.min(gc_s[i, d] - gc_s[48, d], 0.0) * log2e)
                                dq_a_f[i, d] = dq_a_f[i, d] + S1_sh[32 + (i % 16), d] * af1
                                dkb_p_f[i, d] = dkb_p_f[i, d] + S1_sh[i, d] * af1
                        T.sync_threads()
                        for i, j in T.Parallel(64, 64):
                            S1_sh[i, j] = T.Cast(accum, A128_sh[j, i])
                        T.sync_threads()
                        for i, j in T.Parallel(64, 64):
                            A128_sh[i, j] = T.Cast(bf, S1_sh[i, j])
                            A128_sh[64 + i, j] = T.Cast(bf, 0.0)
                        T.sync_threads()
                        T.tcgen05_gemm(A128_sh, B64_sh, T0_tmem, clear_accum=True, mbar=mbar_dy[0])
                        T.mbarrier_wait_parity(mbar_dy[0], 1)
                        T.sync_threads()
                        T.copy(T0_tmem, F128_tmp)
                        for i, d in T.Parallel(128, 64):
                            if i < 64:
                                S1_sh[i % 64, d] = F128_tmp[i, d]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            if i < 16:
                                b0 = T.exp2(T.min(gc_s[16, d] - gc_s[i, d], 0.0) * log2e)
                                dk_ap_f[i, d] = dk_ap_f[i, d] + S1_sh[i, d] * b0
                            if (i >= 32) & (i < 48):
                                b2 = T.exp2(T.min(gc_s[48, d] - gc_s[i, d], 0.0) * log2e)
                                dk_ap_f[i, d] = dk_ap_f[i, d] + S1_sh[16 + (i % 16), d] * b2
                        T.sync_threads()

                        # Level 3 (4x 8x8)
                        for i, j in T.Parallel(64, 32):
                            grp_r3 = i // 16
                            is_dp3 = T.Cast(accum, (i % 16) // 8)
                            diff_g3 = grp_r3 - (j // 8)
                            in_blk3 = T.Cast(accum, T.max(1 - diff_g3 * diff_g3, 0))
                            src_r3 = grp_r3 * 16 + 8 + (i % 8)
                            loc_c3 = j % 8
                            dv3 = (
                                T.Cast(accum, dpair_diag_s[src_r3, loc_c3]) * is_dp3
                                + T.Cast(accum, daqk_diag_s[src_r3, loc_c3]) * (1.0 - is_dp3)
                            ) * in_blk3
                            A128_sh[i, j] = T.Cast(bf, dv3)
                            A128_sh[i, 32 + j] = T.Cast(bf, 0.0)
                            A128_sh[64 + i, j] = T.Cast(bf, 0.0)
                            A128_sh[64 + i, 32 + j] = T.Cast(bf, 0.0)
                        for j, d in T.Parallel(32, 64):
                            grp3 = j // 8
                            ref3 = grp3 * 16 + 8
                            src3 = grp3 * 16 + (j % 8)
                            b3 = T.exp2(T.min(gc_s[ref3, d] - gc_s[src3, d], 0.0) * log2e)
                            B64_sh[j, d] = T.Cast(bf, T.Cast(accum, K_hat_s[src3, d]) * b3)
                            B64_sh[32 + j, d] = T.Cast(bf, 0.0)
                        T.sync_threads()
                        T.tcgen05_gemm(A128_sh, B64_sh, T0_tmem, clear_accum=True, mbar=mbar_dy[0])
                        T.mbarrier_wait_parity(mbar_dy[0], 0)
                        T.sync_threads()
                        T.copy(T0_tmem, F128_tmp)
                        for i, d in T.Parallel(128, 64):
                            if i < 64:
                                S1_sh[i % 64, d] = F128_tmp[i, d]
                        T.sync_threads()
                        for r, d in T.Parallel(32, 64):
                            grp = r // 8
                            ref_r = grp * 16 + 8
                            src_r = ref_r + (r % 8)
                            dst_q = grp * 16 + (r % 8)
                            dst_k = grp * 16 + 8 + (r % 8)
                            af = T.exp2(T.min(gc_s[src_r, d] - gc_s[ref_r, d], 0.0) * log2e)
                            B64_sh[dst_q, d] = T.Cast(bf, T.Cast(accum, Q_hat_s[src_r, d]) * af)
                            B64_sh[dst_k, d] = T.Cast(bf, T.Cast(accum, K_hat_s[src_r, d]) * aux_f32_sh[0, src_r] * af)
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            if (i % 16) >= 8:
                                grp = i // 16
                                af = T.exp2(T.min(gc_s[i, d] - gc_s[grp * 16 + 8, d], 0.0) * log2e)
                                dq_a_f[i, d] = dq_a_f[i, d] + S1_sh[grp * 16 + (i % 8), d] * af
                                dkb_p_f[i, d] = dkb_p_f[i, d] + S1_sh[i, d] * af
                        T.sync_threads()
                        for i, j in T.Parallel(64, 64):
                            S1_sh[i, j] = T.Cast(accum, A128_sh[j, i])
                        T.sync_threads()
                        for i, j in T.Parallel(64, 64):
                            A128_sh[i, j] = T.Cast(bf, S1_sh[i, j])
                            A128_sh[64 + i, j] = T.Cast(bf, 0.0)
                        T.sync_threads()
                        T.tcgen05_gemm(A128_sh, B64_sh, T0_tmem, clear_accum=True, mbar=mbar_dy[0])
                        T.mbarrier_wait_parity(mbar_dy[0], 1)
                        T.sync_threads()
                        T.copy(T0_tmem, F128_tmp)
                        for i, d in T.Parallel(128, 64):
                            if i < 64:
                                S1_sh[i % 64, d] = F128_tmp[i, d]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            if (i % 16) < 8:
                                grp = i // 16
                                b_idx = grp * 8 + (i % 8)
                                ref_r = grp * 16 + 8
                                bfac = T.exp2(T.min(gc_s[ref_r, d] - gc_s[i, d], 0.0) * log2e)
                                dk_ap_f[i, d] = dk_ap_f[i, d] + S1_sh[b_idx, d] * bfac
                        T.sync_threads()

                        # Level 4 (8x 4x4)
                        for i, j in T.Parallel(64, 32):
                            grp_r4 = i // 8
                            is_dp4 = T.Cast(accum, (i % 8) // 4)
                            diff_g4 = grp_r4 - (j // 4)
                            in_blk4 = T.Cast(accum, T.max(1 - diff_g4 * diff_g4, 0))
                            src_r4 = grp_r4 * 8 + 4 + (i % 4)
                            loc_c4 = ((grp_r4 % 2) * 8) + (j % 4)
                            dv4 = (
                                T.Cast(accum, dpair_diag_s[src_r4, loc_c4]) * is_dp4
                                + T.Cast(accum, daqk_diag_s[src_r4, loc_c4]) * (1.0 - is_dp4)
                            ) * in_blk4
                            A128_sh[i, j] = T.Cast(bf, dv4)
                            A128_sh[i, 32 + j] = T.Cast(bf, 0.0)
                            A128_sh[64 + i, j] = T.Cast(bf, 0.0)
                            A128_sh[64 + i, 32 + j] = T.Cast(bf, 0.0)
                        for j, d in T.Parallel(32, 64):
                            grp4 = j // 4
                            ref4 = grp4 * 8 + 4
                            src4 = grp4 * 8 + (j % 4)
                            b4 = T.exp2(T.min(gc_s[ref4, d] - gc_s[src4, d], 0.0) * log2e)
                            B64_sh[j, d] = T.Cast(bf, T.Cast(accum, K_hat_s[src4, d]) * b4)
                            B64_sh[32 + j, d] = T.Cast(bf, 0.0)
                        T.sync_threads()
                        T.tcgen05_gemm(A128_sh, B64_sh, T0_tmem, clear_accum=True, mbar=mbar_dy[0])
                        T.mbarrier_wait_parity(mbar_dy[0], 0)
                        T.sync_threads()
                        T.copy(T0_tmem, F128_tmp)
                        for i, d in T.Parallel(128, 64):
                            if i < 64:
                                S1_sh[i % 64, d] = F128_tmp[i, d]
                        T.sync_threads()
                        for r, d in T.Parallel(32, 64):
                            grp = r // 4
                            ref_r = grp * 8 + 4
                            src_r = ref_r + (r % 4)
                            dst_q = grp * 8 + (r % 4)
                            dst_k = grp * 8 + 4 + (r % 4)
                            af = T.exp2(T.min(gc_s[src_r, d] - gc_s[ref_r, d], 0.0) * log2e)
                            B64_sh[dst_q, d] = T.Cast(bf, T.Cast(accum, Q_hat_s[src_r, d]) * af)
                            B64_sh[dst_k, d] = T.Cast(bf, T.Cast(accum, K_hat_s[src_r, d]) * aux_f32_sh[0, src_r] * af)
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            if (i % 8) >= 4:
                                grp = i // 8
                                af = T.exp2(T.min(gc_s[i, d] - gc_s[grp * 8 + 4, d], 0.0) * log2e)
                                dq_a_f[i, d] = dq_a_f[i, d] + S1_sh[grp * 8 + (i % 4), d] * af
                                dkb_p_f[i, d] = dkb_p_f[i, d] + S1_sh[i, d] * af
                        T.sync_threads()
                        for i, j in T.Parallel(64, 64):
                            S1_sh[i, j] = T.Cast(accum, A128_sh[j, i])
                        T.sync_threads()
                        for i, j in T.Parallel(64, 64):
                            A128_sh[i, j] = T.Cast(bf, S1_sh[i, j])
                            A128_sh[64 + i, j] = T.Cast(bf, 0.0)
                        T.sync_threads()
                        T.tcgen05_gemm(A128_sh, B64_sh, T0_tmem, clear_accum=True, mbar=mbar_dy[0])
                        T.mbarrier_wait_parity(mbar_dy[0], 1)
                        T.sync_threads()
                        T.copy(T0_tmem, F128_tmp)
                        for i, d in T.Parallel(128, 64):
                            if i < 64:
                                S1_sh[i % 64, d] = F128_tmp[i, d]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            if (i % 8) < 4:
                                grp = i // 8
                                b_idx = grp * 4 + (i % 4)
                                ref_r = grp * 8 + 4
                                bfac = T.exp2(T.min(gc_s[ref_r, d] - gc_s[i, d], 0.0) * log2e)
                                dk_ap_f[i, d] = dk_ap_f[i, d] + S1_sh[b_idx, d] * bfac
                        T.sync_threads()

                        # 3-exp2 4x4 diagonal recurrence
                        for blk4, d in T.Parallel(16, 64):
                            r0 = blk4 * 4
                            S1_sh[blk4, d] = T.exp2(T.min(gc_s[r0 + 1, d] - gc_s[r0, d], 0.0) * log2e)
                            S1_sh[16 + blk4, d] = T.exp2(T.min(gc_s[r0 + 2, d] - gc_s[r0 + 1, d], 0.0) * log2e)
                            S1_sh[32 + blk4, d] = T.exp2(T.min(gc_s[r0 + 3, d] - gc_s[r0 + 2, d], 0.0) * log2e)
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            da_ii = T.Cast(accum, daqk_diag_s[i, i % 16])
                            dq_a_f[i, d] = dq_a_f[i, d] + da_ii * T.Cast(accum, K_hat_s[i, d])
                            dk_ap_f[i, d] = dk_ap_f[i, d] + da_ii * T.Cast(accum, Q_hat_s[i, d])
                            blk4 = i // 4
                            blk4_base = blk4 * 4
                            blk16_off = (blk4 % 4) * 4
                            loc4 = i % 4
                            loc16 = i % 16
                            e10 = S1_sh[blk4, d]
                            e21 = S1_sh[16 + blk4, d]
                            e32 = S1_sh[32 + blk4, d]
                            e20 = e21 * e10
                            e31 = e32 * e21
                            e30 = e32 * e20
                            for off in range(3):
                                m4 = (loc4 + 1 + off) % 4
                                other = blk4_base + m4
                                lo = T.min(loc4, m4)
                                hi = T.max(loc4, m4)
                                span = hi - lo
                                e_s1 = T.if_then_else(lo == 0, e10, T.if_then_else(lo == 1, e21, e32))
                                e_s2 = T.if_then_else(lo == 0, e20, e31)
                                e = T.if_then_else(span == 1, e_s1, T.if_then_else(span == 2, e_s2, e30))
                                if m4 < loc4:
                                    k_e = T.Cast(accum, K_hat_s[other, d]) * e
                                    col16 = blk16_off + m4
                                    dq_a_f[i, d] = dq_a_f[i, d] + T.Cast(accum, daqk_diag_s[i, col16]) * k_e
                                    dkb_p_f[i, d] = dkb_p_f[i, d] + T.Cast(accum, dpair_diag_s[i, col16]) * k_e
                                else:
                                    q_other = T.Cast(accum, Q_hat_s[other, d])
                                    dk_ap_f[i, d] = (
                                        dk_ap_f[i, d]
                                        + (
                                            T.Cast(accum, daqk_diag_s[other, loc16]) * q_other
                                            + T.Cast(accum, dpair_diag_s[other, loc16])
                                            * T.Cast(accum, K_hat_s[other, d])
                                            * aux_f32_sh[0, other]
                                        )
                                        * e
                                    )
                        T.sync_threads()

                        # Handoff to common Step 4: S1_sh = eks, gc_s = eg (0 SMEM RMW, 0 divergent SMEM hazards!)
                        for i, d in T.Parallel(64, 64):
                            S1_sh[i, d] = T.exp2(T.min(gc_s[63, d] - gc_s[i, d], 0.0) * log2e)
                        T.sync_threads()
                        for r, d in T.Parallel(128, 64):
                            F128_tmp[r, d] = T.exp2(T.min(gc_s[r % 64, d], 0.0) * log2e)
                        T.sync_threads()
                        for r, d in T.Parallel(128, 64):
                            if r < 64:
                                gc_s[r % 64, d] = F128_tmp[r, d]
                        T.sync_threads()

                    # Step 4 (common, outside _r1/_dy, 0 SMEM RMW, 0 divergent SMEM hazards): gc_s=eg, S1_sh=eks!
                    T.copy(d_kbeg[bx, hx, t_base : t_base + 64, k_base : k_base + 64], B64_sh)
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        dkb_p_f[i, d] = T.Cast(accum, B64_sh[i, d]) * gc_s[i, d] + dkb_p_f[i, d]
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        gc_s[i, d] = dkb_p_f[i, d]
                    T.sync_threads()
                    for r, d in T.Parallel(128, 64):
                        ri = r % 64
                        F128_tmp[r, d] = T.if_then_else(r < 64, gc_s[ri, d] * T.Cast(accum, K_hat_s[ri, d]), 0.0)
                    T.reduce_sum(F128_tmp, row128_f, dim=1, clear=True)
                    for r in T.Parallel(128):
                        aux_f32_sh[8 + r // 64, r % 64] = row128_f[r]
                    T.sync_threads()
                    if tid < 64:
                        dbeta_t = dbeta_t + aux_f32_sh[8, tid]
                    T.sync_threads()

                    T.copy(T1_tmem, F128_tmp)
                    for i, d in T.Parallel(128, 64):
                        if i >= 64:
                            gc_s[i % 64, d] = F128_tmp[i, d]
                    T.sync_threads()
                    # Pure SMEM->reg stage (ZERO SMEM writes -> zero S1_sh/gc_s RMW in T.Parallel!)
                    for r, d in T.Parallel(128, 64):
                        ri = r % 64
                        if use_seg:
                            dks_r = T.if_then_else(aux_i32_sh[0, ri] == aux_i32_sh[0, 63], gc_s[ri, d], 0.0)
                            F128_tmp[r, d] = dks_r * S1_sh[ri, d] * T.Cast(accum, K_hat_s[ri, d])
                        else:
                            F128_tmp[r, d] = gc_s[ri, d] * S1_sh[ri, d] * T.Cast(accum, K_hat_s[ri, d])
                    for i, d in T.Parallel(64, 64):
                        kv = T.Cast(accum, K_hat_s[i, d])
                        qv = T.Cast(accum, Q_hat_s[i, d])
                        if use_seg:
                            dks_e = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], gc_s[i, d], 0.0) * S1_sh[i, d]
                        else:
                            dks_e = gc_s[i, d] * S1_sh[i, d]
                        dq_tot = dq_a_f[i, d]
                        dkb_val = dkb_p_f[i, d]
                        dkap = dk_ap_f[i, d]
                        dq_a_f[i, d] = dq_tot * scale
                        dk_ap_f[i, d] = dks_e + dkap + dkb_val * aux_f32_sh[0, i]
                        kb_val = kv * aux_f32_sh[0, i]
                        dkb_p_f[i, d] = -dks_e * kv + qv * dq_tot + kb_val * dkb_val - kv * dkap
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        gc_s[i, d] = dkb_p_f[i, d]
                    T.sync_threads()
                    for r, d in T.Parallel(128, 64):
                        if r < 64:
                            S1_sh[r % 64, d] = F128_tmp[r, d]
                    T.sync_threads()

                    # Common 4-thread-per-col 16-step reverse suffix sum at threads=256 -> coalesced store dDecay_out!
                    d_cs = tid % 64
                    q_cs = tid // 64
                    row_top = q_cs * 16 + 15
                    suf_acc = 0.0
                    ks_acc = 0.0
                    for step in T.serial(16):
                        row = row_top - step
                        suf_acc = suf_acc + gc_s[row, d_cs]
                        gc_s[row, d_cs] = suf_acc
                        ks_acc = ks_acc + S1_sh[row, d_cs]
                    T.sync_threads()
                    S1_sh[q_cs, d_cs] = ks_acc
                    aux_f32_sh[5 + q_cs, d_cs] = suf_acc
                    T.sync_threads()
                    extra = (
                        d_gl_state[bx, hx, cx, k_base + d_cs]
                        + S1_sh[0, d_cs]
                        + S1_sh[1, d_cs]
                        + S1_sh[2, d_cs]
                        + S1_sh[3, d_cs]
                    )
                    carry_suf = (
                        T.if_then_else(q_cs < 3, aux_f32_sh[8, d_cs], 0.0)
                        + T.if_then_else(q_cs < 2, aux_f32_sh[7, d_cs], 0.0)
                        + T.if_then_else(q_cs < 1, aux_f32_sh[6, d_cs], 0.0)
                    )
                    add_cs = extra + carry_suf
                    row_base = q_cs * 16
                    for i_cs in T.serial(16):
                        row_cs = row_base + i_cs
                        gc_s[row_cs, d_cs] = gc_s[row_cs, d_cs] + add_cs
                    T.sync_threads()
                    if l_aligned:
                        for i, d in T.Parallel(64, 64):
                            dDecay_out[bx, hx, t_base + i, k_base + d] = gc_s[i, d]
                    else:
                        for i, d in T.Parallel(64, 64):
                            t = t_base + i
                            if t < L:
                                is_live = aux_i32_sh[1, i] != 0
                                dDecay_out[bx, hx, t, k_base + d] = T.if_then_else(is_live, gc_s[i, d], 0.0)
                    T.sync_threads()

                    # Fused L2-norm backward accumulation or direct TMA store when not use_qk_l2norm
                    if use_qk_l2norm:
                        for i, d in T.Parallel(64, 64):
                            gc_s[i, d] = dq_a_f[i, d]
                            S1_sh[i, d] = dk_ap_f[i, d]
                        T.sync_threads()
                        for r, d in T.Parallel(128, 64):
                            ri = r % 64
                            F128_tmp[r, d] = T.if_then_else(
                                r < 64,
                                gc_s[ri, d] * (T.Cast(accum, Q_hat_s[ri, d]) * inv_scale),
                                S1_sh[ri, d] * T.Cast(accum, K_hat_s[ri, d]),
                            )
                        T.reduce_sum(F128_tmp, row128_f, dim=1, clear=True)
                        for r in T.Parallel(128):
                            aux_f32_sh[8 + r // 64, r % 64] = row128_f[r]
                        T.sync_threads()
                        if tid < 64:
                            dotq_t = dotq_t + aux_f32_sh[8, tid]
                            dotk_t = dotk_t + aux_f32_sh[9, tid]
                        T.sync_threads()
                        if kb == 0:
                            for i, d in T.Parallel(64, 64):
                                dQ0_s[i, d] = dq_a_f[i, d]
                                dK0_s[i, d] = dk_ap_f[i, d]
                        T.sync_threads()
                    else:
                        if l_aligned and ts_is_bf:
                            for i, d in T.Parallel(64, 64):
                                B64_sh[i, d] = T.Cast(bf, dq_a_f[i, d])
                            T.sync_threads()
                            T.copy(B64_sh, dQ_out[bx, hx, t_base : t_base + 64, k_base : k_base + 64])
                            T.sync_threads()
                            for i, d in T.Parallel(64, 64):
                                B64_sh[i, d] = T.Cast(bf, dk_ap_f[i, d])
                            T.sync_threads()
                            T.copy(B64_sh, dK_out[bx, hx, t_base : t_base + 64, k_base : k_base + 64])
                            T.sync_threads()
                        else:
                            for i, d in T.Parallel(64, 64):
                                gc_s[i, d] = dq_a_f[i, d]
                                S1_sh[i, d] = dk_ap_f[i, d]
                            T.sync_threads()
                            for i, d in T.Parallel(64, 64):
                                t = t_base + i
                                if l_aligned:
                                    dQ_out[bx, hx, t, k_base + d] = T.Cast(ts, gc_s[i, d])
                                    dK_out[bx, hx, t, k_base + d] = T.Cast(ts, S1_sh[i, d])
                                elif t < L:
                                    is_live = aux_i32_sh[1, i] != 0
                                    dQ_out[bx, hx, t, k_base + d] = T.Cast(ts, T.if_then_else(is_live, gc_s[i, d], 0.0))
                                    dK_out[bx, hx, t, k_base + d] = T.Cast(ts, T.if_then_else(is_live, S1_sh[i, d], 0.0))
                            T.sync_threads()

                # Epilogue: flush register dotq/dotk/dbeta + fused L2-norm projection -> TMA store!
                if use_qk_l2norm:
                    if tid < 64:
                        aux_f32_sh[3, tid] = dotq_t
                        aux_f32_sh[4, tid] = dotk_t
                    T.sync_threads()
                if tid < 64:
                    t = t_base + tid
                    if l_aligned:
                        dBeta_out[bx, hx, t] = dbeta_t
                    elif t < L:
                        is_live = aux_i32_sh[1, tid] != 0
                        dBeta_out[bx, hx, t] = T.if_then_else(is_live, dbeta_t, 0.0)
                T.sync_threads()
                if use_qk_l2norm:
                    if l_aligned and ts_is_bf:
                        # Split SMEM->reg (dq_a_f/dk_ap_f) from reg->swizzled B64_sh + sync after every TMA store.
                        for i, d in T.Parallel(64, 64):
                            qn = T.Cast(accum, Q_hat_s[i, d]) * inv_scale
                            kn = T.Cast(accum, K_hat_s[i, d])
                            dq_a_f[i, d] = aux_f32_sh[1, i] * (dq_a_f[i, d] - qn * aux_f32_sh[3, i])
                            dk_ap_f[i, d] = aux_f32_sh[2, i] * (dk_ap_f[i, d] - kn * aux_f32_sh[4, i])
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            B64_sh[i, d] = T.Cast(bf, dq_a_f[i, d])
                        T.sync_threads()
                        T.copy(B64_sh, dQ_out[bx, hx, t_base : t_base + 64, 64:128])
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            B64_sh[i, d] = T.Cast(bf, dk_ap_f[i, d])
                        T.sync_threads()
                        T.copy(B64_sh, dK_out[bx, hx, t_base : t_base + 64, 64:128])
                        T.sync_threads()
                        T.copy(Q_hat[bx, hx, t_base : t_base + 64, 0:64], Q_hat_s)
                        T.copy(K_hat[bx, hx, t_base : t_base + 64, 0:64], K_hat_s)
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            qn = T.Cast(accum, Q_hat_s[i, d]) * inv_scale
                            kn = T.Cast(accum, K_hat_s[i, d])
                            dq_a_f[i, d] = aux_f32_sh[1, i] * (dQ0_s[i, d] - qn * aux_f32_sh[3, i])
                            dk_ap_f[i, d] = aux_f32_sh[2, i] * (dK0_s[i, d] - kn * aux_f32_sh[4, i])
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            B64_sh[i, d] = T.Cast(bf, dq_a_f[i, d])
                        T.sync_threads()
                        T.copy(B64_sh, dQ_out[bx, hx, t_base : t_base + 64, 0:64])
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            B64_sh[i, d] = T.Cast(bf, dk_ap_f[i, d])
                        T.sync_threads()
                        T.copy(B64_sh, dK_out[bx, hx, t_base : t_base + 64, 0:64])
                        T.sync_threads()
                    else:
                        for i, d in T.Parallel(64, 64):
                            qn = T.Cast(accum, Q_hat_s[i, d]) * inv_scale
                            kn = T.Cast(accum, K_hat_s[i, d])
                            dq_a_f[i, d] = aux_f32_sh[1, i] * (dq_a_f[i, d] - qn * aux_f32_sh[3, i])
                            dk_ap_f[i, d] = aux_f32_sh[2, i] * (dk_ap_f[i, d] - kn * aux_f32_sh[4, i])
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            gc_s[i, d] = dq_a_f[i, d]
                            S1_sh[i, d] = dk_ap_f[i, d]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            t = t_base + i
                            if l_aligned:
                                dQ_out[bx, hx, t, 64 + d] = T.Cast(ts, gc_s[i, d])
                                dK_out[bx, hx, t, 64 + d] = T.Cast(ts, S1_sh[i, d])
                            elif t < L:
                                is_live = aux_i32_sh[1, i] != 0
                                dQ_out[bx, hx, t, 64 + d] = T.Cast(ts, T.if_then_else(is_live, gc_s[i, d], 0.0))
                                dK_out[bx, hx, t, 64 + d] = T.Cast(ts, T.if_then_else(is_live, S1_sh[i, d], 0.0))
                        T.sync_threads()
                        T.copy(Q_hat[bx, hx, t_base : t_base + 64, 0:64], Q_hat_s)
                        T.copy(K_hat[bx, hx, t_base : t_base + 64, 0:64], K_hat_s)
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            qn = T.Cast(accum, Q_hat_s[i, d]) * inv_scale
                            kn = T.Cast(accum, K_hat_s[i, d])
                            dq_a_f[i, d] = aux_f32_sh[1, i] * (dQ0_s[i, d] - qn * aux_f32_sh[3, i])
                            dk_ap_f[i, d] = aux_f32_sh[2, i] * (dK0_s[i, d] - kn * aux_f32_sh[4, i])
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            gc_s[i, d] = dq_a_f[i, d]
                            S1_sh[i, d] = dk_ap_f[i, d]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            t = t_base + i
                            if l_aligned:
                                dQ_out[bx, hx, t, d] = T.Cast(ts, gc_s[i, d])
                                dK_out[bx, hx, t, d] = T.Cast(ts, S1_sh[i, d])
                            elif t < L:
                                is_live = aux_i32_sh[1, i] != 0
                                dQ_out[bx, hx, t, d] = T.Cast(ts, T.if_then_else(is_live, gc_s[i, d], 0.0))
                                dK_out[bx, hx, t, d] = T.Cast(ts, T.if_then_else(is_live, S1_sh[i, d], 0.0))
                        T.sync_threads()

        return kda_chunk_bwd_dqk_sm100_tmem

    @T.prim_func
    def kda_chunk_bwd_dqk_sm100_tmem(
        Beta: T.Tensor((B, H, L), accum),
        Q_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        Q_inv: T.Tensor((B, H, S_pad), accum),
        K_inv: T.Tensor((B, H, S_pad), accum),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        PrevH: T.Tensor((B, H, H_pad, Vd), inter_ts),
        dH_all: T.Tensor((B, H, H_pad, Vd), inter_ts),
        V_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
        dO: T.Tensor((B, H, L, Vd), inter_ts),
        dBeta_v: T.Tensor((B, H, S_pad), accum),
        d_aqk: T.Tensor((B, H, S_pad, BT), inter_ts),
        d_pair: T.Tensor((B, H, S_pad, BT), inter_ts),
        d_kbeg: T.Tensor((B, H, S_pad, Kd), inter_ts),
        d_gl_state: T.Tensor((B, H, NC, Kd), accum),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        Valid: T.Tensor(lr_shape, lr_dtype),
        dQ_out: T.Tensor((B, H, L, Kd), ts),
        dK_out: T.Tensor((B, H, L, Kd), ts),
        dBeta_out: T.Tensor((B, H, L), accum),
        dDecay_out: T.Tensor((B, H, L, Kd), accum),
    ):
        with T.Kernel(NC, H, B, threads=eff_threads) as (cx, hx, bx):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            t_base = cx * BT
            h_base = cx * Kd

            # 2D tcgen05 SMEM tiles allocated FIRST (exact 1024B multiples)
            A_hi_sh = T.alloc_shared((64, 64), bf)
            B_hi_sh = T.alloc_shared((64, 64), bf)
            if high_prec:
                A_lo_sh = T.alloc_shared((64, 64), bf)
                B_lo_sh = T.alloc_shared((64, 64), bf)
            gc_s = T.alloc_shared((64, 64), accum)
            S1_sh = T.alloc_shared((64, 64), accum)
            K_hat_s = T.alloc_shared((64, 64), inter_ts)
            Q_hat_s = T.alloc_shared((64, 64), inter_ts)
            daqk_diag_s = T.alloc_shared((64, 16), inter_ts)
            dpair_diag_s = T.alloc_shared((64, 16), inter_ts)
            if not high_prec:
                Bfac_sh = T.alloc_shared((32, 64), bf)
            if use_qk_l2norm and (Kd == 128):
                dQ0_s = T.alloc_shared((64, 64), accum)
                dK0_s = T.alloc_shared((64, 64), accum)

            # Aux 1D SMEM packed into 1024B buffers LAST
            # aux_f32_sh: [0]=beta_s, [1]=ks_sum_lo, [2]=ks_sum_hi, [3]=q_inv, [4]=k_inv, [5]=dotq, [6]=dotk
            aux_f32_sh = T.alloc_shared((8, 64), accum)
            if not l_aligned:
                aux_i32_sh = T.alloc_shared((4, 64), "int32")

            # Dual uniform 64-row Blackwell TMEM accumulators (128 cols) + one mbarrier per TMEM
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

            dq_a_f = T.alloc_fragment((64, 64), accum)
            dkb_p_f = T.alloc_fragment((64, 64), accum)
            dk_ap_f = T.alloc_fragment((64, 64), accum)
            tmp_f = T.alloc_fragment((64, 64), accum)
            dbeta_acc_f = T.alloc_fragment((64,), accum)
            row_f = T.alloc_fragment((64,), accum)
            if use_qk_l2norm:
                dotq_acc_f = T.alloc_fragment((64,), accum)
                dotk_acc_f = T.alloc_fragment((64,), accum)
                T.clear(dotq_acc_f)
                T.clear(dotk_acc_f)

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
                if use_qk_l2norm:
                    aux_f32_sh[3, i] = Q_inv[bx, hx, t]
                    aux_f32_sh[4, i] = K_inv[bx, hx, t]
                dbeta_acc_f[i] = dBeta_v[bx, hx, t_base + i]
            for i, c in T.Parallel(64, 16):
                col = (i // 16) * 16 + c
                daqk_diag_s[i, c] = d_aqk[bx, hx, t_base + i, col]
                dpair_diag_s[i, c] = d_pair[bx, hx, t_base + i, col]
            T.sync_threads()

            for kb in T.serial(num_kb):
                k_base = kb * 64
                # Load G_cs (TMA), K_hat -> K_hat_s, Q_hat -> Q_hat_s ONCE per kb
                T.copy(G_cs[bx, hx, t_base : t_base + 64, k_base : k_base + 64], gc_s)
                T.copy(K_hat[bx, hx, t_base : t_base + 64, k_base : k_base + 64], K_hat_s)
                T.copy(Q_hat[bx, hx, t_base : t_base + 64, k_base : k_base + 64], Q_hat_s)
                T.sync_threads()

                # 1. d_qeg = d_ai @ S_in^T -> dqeg_tmem; d_ks = V_new @ dH_all^T -> dks_tmem
                for vb in T.serial(num_vb):
                    v_base = vb * 64
                    if l_aligned:
                        for i, j in T.Parallel(64, 64):
                            dov = T.Cast(accum, dO[bx, hx, t_base + i, v_base + j])
                            hi = T.Cast(bf, dov)
                            A_hi_sh[i, j] = hi
                            if high_prec:
                                A_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, hi))
                    else:
                        for i, j in T.Parallel(64, 64):
                            t = t_base + i
                            dov = T.if_then_else(t < L, T.Cast(accum, dO[bx, hx, T.min(t, L - 1), v_base + j]), 0.0)
                            if use_seg:
                                dov = T.if_then_else(aux_i32_sh[0, i] == 0, dov, 0.0)
                            hi = T.Cast(bf, dov)
                            A_hi_sh[i, j] = hi
                            if high_prec:
                                A_lo_sh[i, j] = T.Cast(bf, dov - T.Cast(accum, hi))
                    for d, j in T.Parallel(64, 64):
                        hv = T.Cast(accum, PrevH[bx, hx, h_base + k_base + d, v_base + j])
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
                        vnv = T.Cast(accum, V_new_all[bx, hx, t_base + i, v_base + j])
                        hi = T.Cast(bf, vnv)
                        A_hi_sh[i, j] = hi
                        if high_prec:
                            A_lo_sh[i, j] = T.Cast(bf, vnv - T.Cast(accum, hi))
                    for d, j in T.Parallel(64, 64):
                        dhv = T.Cast(accum, dH_all[bx, hx, h_base + k_base + d, v_base + j])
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

                # 2. 4-level packed tcgen05 pairwise backward reductions:
                #    - 100% branchless B packing caches bfac -> Bfac_sh (kills 16,384 redundant T.exp2 ops/CTA!)
                #    - 100% resident Q_hat_s & K_hat_s (kills all 10 global Q_hat reloads/CTA!)
                # Level 1: 32x32 block (32:64, 0:32) around r32 = gc[32] (disjoint tiles, 4x fewer reads!)
                for i, j in T.Parallel(64, 32):
                    A_hi_sh[i, 32 + j] = T.Cast(bf, 0.0)
                    if high_prec:
                        A_lo_sh[i, 32 + j] = T.Cast(bf, 0.0)
                for r, c in T.Parallel(32, 32):
                    dv_q = T.Cast(accum, d_aqk[bx, hx, t_base + 32 + r, c])
                    hi_q = T.Cast(bf, dv_q)
                    A_hi_sh[r, c] = hi_q
                    dv_p = T.Cast(accum, d_pair[bx, hx, t_base + 32 + r, c])
                    hi_p = T.Cast(bf, dv_p)
                    A_hi_sh[32 + r, c] = hi_p
                    if high_prec:
                        A_lo_sh[r, c] = T.Cast(bf, dv_q - T.Cast(accum, hi_q))
                        A_lo_sh[32 + r, c] = T.Cast(bf, dv_p - T.Cast(accum, hi_p))
                for j, d in T.Parallel(32, 64):
                    b32 = T.exp2(T.min(gc_s[32, d] - gc_s[j, d], 0.0) * log2e)
                    if not high_prec:
                        Bfac_sh[j, d] = T.Cast(bf, b32)
                    kv = T.Cast(accum, K_hat_s[j, d]) * b32
                    hi = T.Cast(bf, kv)
                    B_hi_sh[j, d] = hi
                    B_hi_sh[32 + j, d] = T.Cast(bf, 0.0)
                    if high_prec:
                        B_lo_sh[j, d] = T.Cast(bf, kv - T.Cast(accum, hi))
                        B_lo_sh[32 + j, d] = T.Cast(bf, 0.0)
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
                # Branchless Level-1 GEMM-2 B packing + in-place S1_sh * a32 scaling (computes a32 ONCE, zero if!)
                for r, d in T.Parallel(32, 64):
                    src_r = 32 + r
                    a32 = T.exp2(T.min(gc_s[src_r, d] - gc_s[32, d], 0.0) * log2e)
                    S1_sh[r, d] = S1_sh[r, d] * a32
                    S1_sh[src_r, d] = S1_sh[src_r, d] * a32
                    qv = T.Cast(accum, Q_hat_s[src_r, d]) * a32
                    kv_b = T.Cast(accum, K_hat_s[src_r, d]) * aux_f32_sh[0, src_r] * a32
                    qhi = T.Cast(bf, qv)
                    khi = T.Cast(bf, kv_b)
                    B_hi_sh[r, d] = qhi
                    B_hi_sh[src_r, d] = khi
                    if high_prec:
                        B_lo_sh[r, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                        B_lo_sh[src_r, d] = T.Cast(bf, kv_b - T.Cast(accum, khi))
                T.sync_threads()
                T.tcgen05_gemm(A_hi_sh, B_hi_sh, dqeg_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dqeg[0])
                if high_prec:
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_hi_sh, B_lo_sh, dqeg_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_lo_sh, B_hi_sh, dqeg_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dqeg[0])
                # Overlapped with Level-1 GEMM-2: pure SMEM read -> fragment add (zero exp2, zero SMEM writes!)
                for i, d in T.Parallel(64, 64):
                    if i >= 32:
                        dq_a_f[i, d] = dq_a_f[i, d] + S1_sh[i % 32, d]
                        dkb_p_f[i, d] = dkb_p_f[i, d] + S1_sh[i, d]
                T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                p_dqeg = p_dqeg ^ 1
                T.sync_threads()
                T.copy(dqeg_tmem, tmp_f)
                for i, d in T.Parallel(64, 64):
                    if i < 32:
                        if high_prec:
                            b32 = T.exp2(T.min(gc_s[32, d] - gc_s[i, d], 0.0) * log2e)
                        else:
                            b32 = T.Cast(accum, Bfac_sh[i % 32, d])
                        dk_ap_f[i, d] = dk_ap_f[i, d] + tmp_f[i, d] * b32

                # Level 2: both 16x16 blocks (16:32, 0:16) & (48:64, 32:48) (disjoint tiles, T.Parallel(32, 16)!)
                for i, j in T.Parallel(64, 32):
                    A_hi_sh[i, 32 + j] = T.Cast(bf, 0.0)
                    if high_prec:
                        A_lo_sh[i, 32 + j] = T.Cast(bf, 0.0)
                for r, c in T.Parallel(32, 16):
                    A_hi_sh[r, 16 + c] = T.Cast(bf, 0.0)
                    A_hi_sh[32 + r, c] = T.Cast(bf, 0.0)
                    if high_prec:
                        A_lo_sh[r, 16 + c] = T.Cast(bf, 0.0)
                        A_lo_sh[32 + r, c] = T.Cast(bf, 0.0)
                for rc, c in T.Parallel(32, 16):
                    grp = rc // 16
                    r = rc % 16
                    src_r = 16 + grp * 32 + r
                    src_c = grp * 32 + c
                    dst_q = grp * 32 + r
                    dst_p = grp * 32 + 16 + r
                    dst_c = grp * 16 + c
                    dv_q = T.Cast(accum, d_aqk[bx, hx, t_base + src_r, src_c])
                    hi_q = T.Cast(bf, dv_q)
                    A_hi_sh[dst_q, dst_c] = hi_q
                    dv_p = T.Cast(accum, d_pair[bx, hx, t_base + src_r, src_c])
                    hi_p = T.Cast(bf, dv_p)
                    A_hi_sh[dst_p, dst_c] = hi_p
                    if high_prec:
                        A_lo_sh[dst_q, dst_c] = T.Cast(bf, dv_q - T.Cast(accum, hi_q))
                        A_lo_sh[dst_p, dst_c] = T.Cast(bf, dv_p - T.Cast(accum, hi_p))
                for j, d in T.Parallel(32, 64):
                    grp = j // 16
                    ref_r = 16 + grp * 32
                    src_c = grp * 32 + (j % 16)
                    bfac = T.exp2(T.min(gc_s[ref_r, d] - gc_s[src_c, d], 0.0) * log2e)
                    if not high_prec:
                        Bfac_sh[j, d] = T.Cast(bf, bfac)
                    kv = T.Cast(accum, K_hat_s[src_c, d]) * bfac
                    hi = T.Cast(bf, kv)
                    B_hi_sh[j, d] = hi
                    B_hi_sh[32 + j, d] = T.Cast(bf, 0.0)
                    if high_prec:
                        B_lo_sh[j, d] = T.Cast(bf, kv - T.Cast(accum, hi))
                        B_lo_sh[32 + j, d] = T.Cast(bf, 0.0)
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
                # Branchless Level-2 GEMM-2 B packing + in-place S1_sh * af scaling (computes af ONCE, zero if!)
                for r, d in T.Parallel(32, 64):
                    grp = r // 16
                    ref_r = 16 + grp * 32
                    src_r = ref_r + (r % 16)
                    dst_q = grp * 32 + (r % 16)
                    dst_k = grp * 32 + 16 + (r % 16)
                    af = T.exp2(T.min(gc_s[src_r, d] - gc_s[ref_r, d], 0.0) * log2e)
                    S1_sh[dst_q, d] = S1_sh[dst_q, d] * af
                    S1_sh[dst_k, d] = S1_sh[dst_k, d] * af
                    qv = T.Cast(accum, Q_hat_s[src_r, d]) * af
                    kv_b = T.Cast(accum, K_hat_s[src_r, d]) * aux_f32_sh[0, src_r] * af
                    qhi = T.Cast(bf, qv)
                    khi = T.Cast(bf, kv_b)
                    B_hi_sh[dst_q, d] = qhi
                    B_hi_sh[dst_k, d] = khi
                    if high_prec:
                        B_lo_sh[dst_q, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                        B_lo_sh[dst_k, d] = T.Cast(bf, kv_b - T.Cast(accum, khi))
                T.sync_threads()
                T.tcgen05_gemm(A_hi_sh, B_hi_sh, dqeg_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dqeg[0])
                if high_prec:
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_hi_sh, B_lo_sh, dqeg_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_lo_sh, B_hi_sh, dqeg_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dqeg[0])
                # Overlapped with Level-2 GEMM-2: pure SMEM read -> fragment add (zero exp2, zero SMEM writes!)
                for i, d in T.Parallel(64, 64):
                    if (i >= 16) & (i < 32):
                        dq_a_f[i, d] = dq_a_f[i, d] + S1_sh[i % 16, d]
                        dkb_p_f[i, d] = dkb_p_f[i, d] + S1_sh[i, d]
                    if i >= 48:
                        dq_a_f[i, d] = dq_a_f[i, d] + S1_sh[32 + (i % 16), d]
                        dkb_p_f[i, d] = dkb_p_f[i, d] + S1_sh[i, d]
                T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                p_dqeg = p_dqeg ^ 1
                T.sync_threads()
                T.copy(dqeg_tmem, tmp_f)
                for j, d in T.Parallel(64, 64):
                    S1_sh[j, d] = tmp_f[j, d]
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    if i < 16:
                        if high_prec:
                            b0 = T.exp2(T.min(gc_s[16, d] - gc_s[i, d], 0.0) * log2e)
                        else:
                            b0 = T.Cast(accum, Bfac_sh[i % 16, d])
                        dk_ap_f[i, d] = dk_ap_f[i, d] + S1_sh[i, d] * b0
                    if (i >= 32) & (i < 48):
                        if high_prec:
                            b2 = T.exp2(T.min(gc_s[48, d] - gc_s[i, d], 0.0) * log2e)
                        else:
                            b2 = T.Cast(accum, Bfac_sh[16 + (i % 16), d])
                        dk_ap_f[i, d] = dk_ap_f[i, d] + S1_sh[16 + (i % 16), d] * b2

                # Level 3: 4x(8x8) off-diagonal blocks (100% SMEM reads, pure arithmetic mask -> zero uint1x8 mismatch!)
                for i, j in T.Parallel(64, 32):
                    grp_r = i // 16
                    is_dp_f = T.Cast(accum, (i % 16) // 8)
                    diff_g = grp_r - (j // 8)
                    in_blk_f = T.Cast(accum, T.max(1 - diff_g * diff_g, 0))
                    src_r = grp_r * 16 + 8 + (i % 8)
                    loc_c = j % 8
                    dv = (
                        T.Cast(accum, dpair_diag_s[src_r, loc_c]) * is_dp_f
                        + T.Cast(accum, daqk_diag_s[src_r, loc_c]) * (1.0 - is_dp_f)
                    ) * in_blk_f
                    hi = T.Cast(bf, dv)
                    A_hi_sh[i, j] = hi
                    A_hi_sh[i, 32 + j] = T.Cast(bf, 0.0)
                    if high_prec:
                        A_lo_sh[i, j] = T.Cast(bf, dv - T.Cast(accum, hi))
                        A_lo_sh[i, 32 + j] = T.Cast(bf, 0.0)
                for j, d in T.Parallel(32, 64):
                    grp = j // 8
                    ref_r = grp * 16 + 8
                    src_c = grp * 16 + (j % 8)
                    bfac = T.exp2(T.min(gc_s[ref_r, d] - gc_s[src_c, d], 0.0) * log2e)
                    if not high_prec:
                        Bfac_sh[j, d] = T.Cast(bf, bfac)
                    kv = T.Cast(accum, K_hat_s[src_c, d]) * bfac
                    hi = T.Cast(bf, kv)
                    B_hi_sh[j, d] = hi
                    B_hi_sh[32 + j, d] = T.Cast(bf, 0.0)
                    if high_prec:
                        B_lo_sh[j, d] = T.Cast(bf, kv - T.Cast(accum, hi))
                        B_lo_sh[32 + j, d] = T.Cast(bf, 0.0)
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
                # Branchless Level-3 GEMM-2 B packing + in-place S1_sh * af scaling (computes af ONCE, zero if!)
                for r, d in T.Parallel(32, 64):
                    grp = r // 8
                    ref_r = grp * 16 + 8
                    src_r = ref_r + (r % 8)
                    dst_q = grp * 16 + (r % 8)
                    dst_k = grp * 16 + 8 + (r % 8)
                    af = T.exp2(T.min(gc_s[src_r, d] - gc_s[ref_r, d], 0.0) * log2e)
                    S1_sh[dst_q, d] = S1_sh[dst_q, d] * af
                    S1_sh[dst_k, d] = S1_sh[dst_k, d] * af
                    qv = T.Cast(accum, Q_hat_s[src_r, d]) * af
                    kv_b = T.Cast(accum, K_hat_s[src_r, d]) * aux_f32_sh[0, src_r] * af
                    qhi = T.Cast(bf, qv)
                    khi = T.Cast(bf, kv_b)
                    B_hi_sh[dst_q, d] = qhi
                    B_hi_sh[dst_k, d] = khi
                    if high_prec:
                        B_lo_sh[dst_q, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                        B_lo_sh[dst_k, d] = T.Cast(bf, kv_b - T.Cast(accum, khi))
                T.sync_threads()
                T.tcgen05_gemm(A_hi_sh, B_hi_sh, dqeg_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dqeg[0])
                if high_prec:
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_hi_sh, B_lo_sh, dqeg_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_lo_sh, B_hi_sh, dqeg_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dqeg[0])
                # Overlapped with Level-3 GEMM-2: pure SMEM read -> fragment add (zero exp2, zero SMEM writes!)
                for i, d in T.Parallel(64, 64):
                    if (i % 16) >= 8:
                        grp = i // 16
                        dq_a_f[i, d] = dq_a_f[i, d] + S1_sh[grp * 16 + (i % 8), d]
                        dkb_p_f[i, d] = dkb_p_f[i, d] + S1_sh[i, d]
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
                        b_idx = grp * 8 + (i % 8)
                        if high_prec:
                            ref_r = grp * 16 + 8
                            bfac = T.exp2(T.min(gc_s[ref_r, d] - gc_s[i, d], 0.0) * log2e)
                        else:
                            bfac = T.Cast(accum, Bfac_sh[b_idx, d])
                        dk_ap_f[i, d] = dk_ap_f[i, d] + S1_sh[b_idx, d] * bfac

                # Level 4: 8x(4x4) off-diagonal blocks (100% SMEM reads from daqk_diag_s / dpair_diag_s / K_hat_s)
                # Pure arithmetic masks avoid non-8-aligned uint1x8 predicates in T.if_then_else over SMEM loads.
                for i, j in T.Parallel(64, 64):
                    grp_r = i // 8
                    is_dp_f = T.Cast(accum, (i % 8) // 4)
                    diff_g = grp_r - (j // 4)
                    in_blk_f = T.Cast(accum, T.max(1 - diff_g * diff_g, 0))
                    src_r = grp_r * 8 + 4 + (i % 4)
                    loc_c = ((grp_r % 2) * 8) + (j % 4)
                    dv = (
                        T.Cast(accum, dpair_diag_s[src_r, loc_c]) * is_dp_f
                        + T.Cast(accum, daqk_diag_s[src_r, loc_c]) * (1.0 - is_dp_f)
                    ) * in_blk_f
                    hi = T.Cast(bf, dv)
                    A_hi_sh[i, j] = hi
                    if high_prec:
                        A_lo_sh[i, j] = T.Cast(bf, dv - T.Cast(accum, hi))
                for j, d in T.Parallel(32, 64):
                    grp = j // 4
                    ref_r = grp * 8 + 4
                    src_c = grp * 8 + (j % 4)
                    bfac = T.exp2(T.min(gc_s[ref_r, d] - gc_s[src_c, d], 0.0) * log2e)
                    if not high_prec:
                        Bfac_sh[j, d] = T.Cast(bf, bfac)
                    kv = T.Cast(accum, K_hat_s[src_c, d]) * bfac
                    hi = T.Cast(bf, kv)
                    B_hi_sh[j, d] = hi
                    B_hi_sh[32 + j, d] = T.Cast(bf, 0.0)
                    if high_prec:
                        B_lo_sh[j, d] = T.Cast(bf, kv - T.Cast(accum, hi))
                        B_lo_sh[32 + j, d] = T.Cast(bf, 0.0)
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
                # Branchless Level-4 GEMM-2 B packing + in-place S1_sh * af scaling (computes af ONCE, zero if!)
                for r, d in T.Parallel(32, 64):
                    grp = r // 4
                    ref_r = grp * 8 + 4
                    src_r = ref_r + (r % 4)
                    dst_q = grp * 8 + (r % 4)
                    dst_k = grp * 8 + 4 + (r % 4)
                    af = T.exp2(T.min(gc_s[src_r, d] - gc_s[ref_r, d], 0.0) * log2e)
                    S1_sh[dst_q, d] = S1_sh[dst_q, d] * af
                    S1_sh[dst_k, d] = S1_sh[dst_k, d] * af
                    qv = T.Cast(accum, Q_hat_s[src_r, d]) * af
                    kv_b = T.Cast(accum, K_hat_s[src_r, d]) * aux_f32_sh[0, src_r] * af
                    qhi = T.Cast(bf, qv)
                    khi = T.Cast(bf, kv_b)
                    B_hi_sh[dst_q, d] = qhi
                    B_hi_sh[dst_k, d] = khi
                    if high_prec:
                        B_lo_sh[dst_q, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                        B_lo_sh[dst_k, d] = T.Cast(bf, kv_b - T.Cast(accum, khi))
                T.sync_threads()
                T.tcgen05_gemm(A_hi_sh, B_hi_sh, dqeg_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dqeg[0])
                if high_prec:
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_hi_sh, B_lo_sh, dqeg_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dqeg[0])
                    T.mbarrier_wait_parity(mbar_dqeg[0], p_dqeg)
                    p_dqeg = p_dqeg ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(A_lo_sh, B_hi_sh, dqeg_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dqeg[0])
                # Overlapped with Level-4 GEMM-2: pure SMEM read -> fragment add (zero exp2, zero SMEM writes!)
                for i, d in T.Parallel(64, 64):
                    if (i % 8) >= 4:
                        grp = i // 8
                        dq_a_f[i, d] = dq_a_f[i, d] + S1_sh[grp * 8 + (i % 4), d]
                        dkb_p_f[i, d] = dkb_p_f[i, d] + S1_sh[i, d]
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
                        b_idx = grp * 4 + (i % 4)
                        if high_prec:
                            ref_r = grp * 8 + 4
                            bfac = T.exp2(T.min(gc_s[ref_r, d] - gc_s[i, d], 0.0) * log2e)
                        else:
                            bfac = T.Cast(accum, Bfac_sh[b_idx, d])
                        dk_ap_f[i, d] = dk_ap_f[i, d] + S1_sh[b_idx, d] * bfac
                T.sync_threads()

                # 3. Diagonal 4x4 triangles in FP32 (K_hat_s & Q_hat_s BOTH already resident in SMEM!)
                # Diagonal j == i (exp(0) == 1.0 -> zero exp2 calls; d_pair is strictly lower)
                for i, d in T.Parallel(64, 64):
                    da_ii = T.Cast(accum, daqk_diag_s[i, i % 16])
                    dq_a_f[i, d] = dq_a_f[i, d] + da_ii * T.Cast(accum, K_hat_s[i, d])
                    dk_ap_f[i, d] = dk_ap_f[i, d] + da_ii * T.Cast(accum, Q_hat_s[i, d])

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
                            k_e = T.Cast(accum, K_hat_s[other, d]) * e
                            col16 = blk16_off + m4
                            dq_a_f[i, d] = dq_a_f[i, d] + T.Cast(accum, daqk_diag_s[i, col16]) * k_e
                            dkb_p_f[i, d] = dkb_p_f[i, d] + T.Cast(accum, dpair_diag_s[i, col16]) * k_e
                        else:
                            loc16 = i % 16
                            q_other = T.Cast(accum, Q_hat_s[other, d])
                            dk_ap_f[i, d] = (
                                dk_ap_f[i, d]
                                + (
                                    T.Cast(accum, daqk_diag_s[other, loc16]) * q_other
                                    + T.Cast(accum, dpair_diag_s[other, loc16])
                                    * T.Cast(accum, K_hat_s[other, d])
                                    * aux_f32_sh[0, other]
                                )
                                * e
                            )
                T.sync_threads()

                # 4. Combine dBeta first (tmp_f is free!), then drain dks_tmem -> dQ_pre, dK_pre, dgc (0 SMEM RMW!)
                for i, d in T.Parallel(64, 64):
                    eg = T.exp2(T.min(gc_s[i, d], 0.0) * log2e)
                    dkb_val = T.Cast(accum, d_kbeg[bx, hx, t_base + i, k_base + d]) * eg + dkb_p_f[i, d]
                    dkb_p_f[i, d] = dkb_val
                    tmp_f[i, d] = dkb_val * T.Cast(accum, K_hat_s[i, d])
                T.reduce_sum(tmp_f, row_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    dbeta_acc_f[i] = dbeta_acc_f[i] + row_f[i]

                T.copy(dks_tmem, tmp_f)
                for i, d in T.Parallel(64, 64):
                    kv = T.Cast(accum, K_hat_s[i, d])
                    qv = T.Cast(accum, Q_hat_s[i, d])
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

                # Reverse suffix sum -> TMA store dDecay_out!
                for i, d in T.Parallel(64, 64):
                    gc_s[i, d] = tmp_f[i, d]
                    S1_sh[i, d] = dkb_p_f[i, d]
                T.sync_threads()

                d_cs = tid % 64
                half_cs = tid // 64
                row_top = 31 + half_cs * 32
                suf_acc = 0.0
                ks_acc = 0.0
                for step in T.serial(32):
                    row = row_top - step
                    suf_acc = suf_acc + gc_s[row, d_cs]
                    gc_s[row, d_cs] = suf_acc
                    ks_acc = ks_acc + S1_sh[row, d_cs]
                aux_f32_sh[1 + half_cs, d_cs] = ks_acc
                T.sync_threads()

                extra = d_gl_state[bx, hx, cx, k_base + d_cs] + aux_f32_sh[1, d_cs] + aux_f32_sh[2, d_cs]
                s32_cs = gc_s[32, d_cs]
                add_cs = extra + s32_cs * T.Cast(accum, 1 - half_cs)
                row_base = half_cs * 32
                for i_cs in T.serial(32):
                    row_cs = row_base + i_cs
                    gc_s[row_cs, d_cs] = gc_s[row_cs, d_cs] + add_cs
                T.sync_threads()
                if l_aligned:
                    T.copy(gc_s, dDecay_out[bx, hx, t_base : t_base + 64, k_base : k_base + 64])
                else:
                    for i, d in T.Parallel(64, 64):
                        t = t_base + i
                        if t < L:
                            is_live = aux_i32_sh[1, i] != 0
                            dDecay_out[bx, hx, t, k_base + d] = T.if_then_else(is_live, gc_s[i, d], 0.0)
                T.sync_threads()

                # Fused L2-norm backward accumulation or direct store when not use_qk_l2norm
                if use_qk_l2norm:
                    for i, d in T.Parallel(64, 64):
                        tmp_f[i, d] = dq_a_f[i, d] * (T.Cast(accum, Q_hat_s[i, d]) * inv_scale)
                    T.reduce_sum(tmp_f, row_f, dim=1, clear=True)
                    for i in T.Parallel(64):
                        dotq_acc_f[i] = dotq_acc_f[i] + row_f[i]
                    for i, d in T.Parallel(64, 64):
                        tmp_f[i, d] = dk_ap_f[i, d] * T.Cast(accum, K_hat_s[i, d])
                    T.reduce_sum(tmp_f, row_f, dim=1, clear=True)
                    for i in T.Parallel(64):
                        dotk_acc_f[i] = dotk_acc_f[i] + row_f[i]
                    if Kd == 128:
                        if kb == 0:
                            for i, d in T.Parallel(64, 64):
                                dQ0_s[i, d] = dq_a_f[i, d]
                                dK0_s[i, d] = dk_ap_f[i, d]
                    T.sync_threads()
                else:
                    for i, d in T.Parallel(64, 64):
                        gc_s[i, d] = dq_a_f[i, d]
                        S1_sh[i, d] = dk_ap_f[i, d]
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        t = t_base + i
                        if l_aligned:
                            dQ_out[bx, hx, t, k_base + d] = T.Cast(ts, gc_s[i, d])
                            dK_out[bx, hx, t, k_base + d] = T.Cast(ts, S1_sh[i, d])
                        elif t < L:
                            is_live = aux_i32_sh[1, i] != 0
                            dQ_out[bx, hx, t, k_base + d] = T.Cast(ts, T.if_then_else(is_live, gc_s[i, d], 0.0))
                            dK_out[bx, hx, t, k_base + d] = T.Cast(ts, T.if_then_else(is_live, S1_sh[i, d], 0.0))
                    T.sync_threads()

            # Epilogue: fused exact FP32 L2-norm projection for last kb slice (+ kb=0 slice when Kd == 128)
            if use_qk_l2norm:
                k_last = (num_kb - 1) * 64
                for i in T.Parallel(64):
                    aux_f32_sh[5, i] = dotq_acc_f[i]
                    aux_f32_sh[6, i] = dotk_acc_f[i]
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    qn = T.Cast(accum, Q_hat_s[i, d]) * inv_scale
                    kn = T.Cast(accum, K_hat_s[i, d])
                    gc_s[i, d] = aux_f32_sh[3, i] * (dq_a_f[i, d] - qn * aux_f32_sh[5, i])
                    S1_sh[i, d] = aux_f32_sh[4, i] * (dk_ap_f[i, d] - kn * aux_f32_sh[6, i])
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    t = t_base + i
                    if l_aligned:
                        dQ_out[bx, hx, t, k_last + d] = T.Cast(ts, gc_s[i, d])
                        dK_out[bx, hx, t, k_last + d] = T.Cast(ts, S1_sh[i, d])
                    elif t < L:
                        is_live = aux_i32_sh[1, i] != 0
                        dQ_out[bx, hx, t, k_last + d] = T.Cast(ts, T.if_then_else(is_live, gc_s[i, d], 0.0))
                        dK_out[bx, hx, t, k_last + d] = T.Cast(ts, T.if_then_else(is_live, S1_sh[i, d], 0.0))
                if Kd == 128:
                    T.sync_threads()
                    T.copy(Q_hat[bx, hx, t_base : t_base + 64, 0:64], Q_hat_s)
                    T.copy(K_hat[bx, hx, t_base : t_base + 64, 0:64], K_hat_s)
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        qn = T.Cast(accum, Q_hat_s[i, d]) * inv_scale
                        kn = T.Cast(accum, K_hat_s[i, d])
                        gc_s[i, d] = aux_f32_sh[3, i] * (dQ0_s[i, d] - qn * aux_f32_sh[5, i])
                        S1_sh[i, d] = aux_f32_sh[4, i] * (dK0_s[i, d] - kn * aux_f32_sh[6, i])
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        t = t_base + i
                        if l_aligned:
                            dQ_out[bx, hx, t, d] = T.Cast(ts, gc_s[i, d])
                            dK_out[bx, hx, t, d] = T.Cast(ts, S1_sh[i, d])
                        elif t < L:
                            is_live = aux_i32_sh[1, i] != 0
                            dQ_out[bx, hx, t, d] = T.Cast(ts, T.if_then_else(is_live, gc_s[i, d], 0.0))
                            dK_out[bx, hx, t, d] = T.Cast(ts, T.if_then_else(is_live, S1_sh[i, d], 0.0))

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


def make_kda_chunk_bwd_fused_128_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    use_seg: bool,
    use_qk_l2norm: bool = True,
    dtype="bfloat16",
    inter_dtype="bfloat16",
    threads: int = 128,
):
    """Wave-15 v7 Zero-Spill Swizzled 3-Fragment 2-``exp2`` Blackwell SM100 fused backward (``K=V=128``).

    Targets the 2.2x gap vs ``gdr_chunk_bwd_fused_128`` (``10.66 -> < 7.0 ms/L``) by attacking every
    measured SM100 bottleneck simultaneously without adding syncs or activation memory:

    * **``make_swizzled_layout(G_sh)``**: kills 32-way SMEM bank conflicts on ``G_sh (64, 64) fp32``
      across all TMEM-fragment ``T.Parallel`` loops (0 extra SMEM bytes, preserves 16-byte ``uint4``).
    * **Algebraic ``-dA = (T^T dT_v) T^T + (T^T dW_0) W_0^T + (T^T dW_1) W_1^T``** (using ``W`` already
      saved in VJP residuals): deletes ``K_beg0`` and ``K_beg1`` (**ONLY 2 2D ``exp2`` passes** in the
      entire kernel!), eliminates the ``537 MB/L`` scalar FP32 ``G_cs[64:128]`` HBM re-read, cuts
      ``12 -> 11`` serial MMA waves and ``50 -> 47`` ``T.sync_threads()`` barriers.
    * **ONLY 3 FP32 fragments (``F0, F1, F2 = 96`` regs/thr — ``Red_f`` deleted!)** with **split
      ``aux_ro (8, 64)`` + ``aux_rw (8, 64)``** (zero whole-buffer ``aux`` sync injection, ``100.0 KiB``
      SMEM -> guaranteed 2 CTAs/SM, zero ``.local`` spills).
    * **4-lane coalesced zero-bank-conflict ``d_gl_state``** (replaces 3 bank-conflicted ``T.serial(32)``
      loops) + **4-wide ILP ``T.serial(8)``** for ``ks_acc`` & ``suf_acc`` + single-pass ``dDecay_out``.
    """
    from tilelang.layout import make_swizzled_layout

    ts = _dtype_str(dtype)
    bf = "bfloat16"
    accum = "float32"
    inter_ts = _dtype_str(inter_dtype) if inter_dtype is not None else bf
    log2e = _LOG2E
    B, H, L, Kd, Vd = int(batch), int(num_heads), int(seq_len), int(k_dim), int(v_dim)
    BT = int(block_t)
    eff_threads = int(threads)
    if Kd != 128 or Vd != 128 or BT != 64 or inter_ts != bf:
        raise ValueError(
            f"kda_chunk_bwd_fused_128_sm100_tmem requires K=128, V=128, BT=64, inter_dtype=bfloat16; "
            f"got K={Kd}, V={Vd}, BT={BT}, inter_dtype={inter_ts}"
        )
    _validate_sm100_tmem_kda_args(
        block_t=BT,
        k_dim=Kd,
        v_dim=Vd,
        threads=eff_threads,
        kernel_name="kda_chunk_bwd_fused_128_sm100_tmem",
    )

    NC = (L + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Kd
    l_aligned = (not use_seg) and ((L % BT) == 0)
    scale = 1.0 / math.sqrt(Kd)
    inv_scale = math.sqrt(Kd)
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else inter_ts

    @T.prim_func
    def kda_chunk_bwd_fused_128_sm100_tmem(
        V: T.Tensor((B, H, L, Vd), ts),
        Beta: T.Tensor((B, H, L), accum),
        Q_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        Q_inv: T.Tensor((B, H, S_pad), accum),
        K_inv: T.Tensor((B, H, S_pad), accum),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        T_mat: T.Tensor((B, H, S_pad, BT), inter_ts),
        W: T.Tensor((B, H, S_pad, Kd), inter_ts),
        PrevH: T.Tensor((B, H, H_pad, Vd), inter_ts),
        dH_all: T.Tensor((B, H, H_pad, Vd), inter_ts),
        V_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
        dV_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
        dO: T.Tensor((B, H, L, Vd), inter_ts),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        Valid: T.Tensor(lr_shape, lr_dtype),
        dQ_out: T.Tensor((B, H, L, Kd), ts),
        dK_out: T.Tensor((B, H, L, Kd), ts),
        dV_out: T.Tensor((B, H, L, Vd), ts),
        dBeta_out: T.Tensor((B, H, L), accum),
        dDecay_out: T.Tensor((B, H, L, Kd), accum),
        NeedsFix: T.Tensor((B, H, NC), "int32"),
    ):
        with T.Kernel(NC, H, B, threads=eff_threads) as (cx, hx, bx):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            t_base = cx * BT
            h_base = cx * Kd

            # 11 2D SMEM tiles FIRST (10 bf16 = 80 KiB + 1 swizzled fp32 = 16 KiB -> 96 KiB + 4 KiB aux = 100.0 KiB!
            # ALL 11 tiles unconditionally populated in Prologue BEFORE first T.reduce_sum -> base % 1024 == 0!).
            T_sh = T.alloc_shared((64, 64), bf)
            C_sh = T.alloc_shared((64, 64), bf)
            X0_sh = T.alloc_shared((64, 64), bf)
            X1_sh = T.alloc_shared((64, 64), bf)
            Y0_sh = T.alloc_shared((64, 64), bf)
            Z0_sh = T.alloc_shared((64, 64), bf)
            Z1_sh = T.alloc_shared((64, 64), bf)
            P0_sh = T.alloc_shared((64, 64), bf)
            P1_sh = T.alloc_shared((64, 64), bf)
            H0_sh = T.alloc_shared((64, 64), bf)
            G_sh = T.alloc_shared((64, 64), accum)
            T.annotate_layout({G_sh: make_swizzled_layout(G_sh)})

            # Split disjoint 1D aux LAST (2x 2048B = 4 KiB -> ZERO whole-buffer aux WAR/RAW hazards!):
            # aux_ro: [0]=beta, [1]=q_inv, [2]=k_inv, [3]=exp_last_mid0, [4]=exp_last_mid1,
            #         [5]=d_gl_state_0, [6]=d_gl_state_1, [7]=eg_last1 -> dbeta_k0
            # aux_rw: [0]=dbeta_v, [1]=exp_mid0 -> dot_q0, [2]=lane0 -> dot_k0,
            #         [3]=lane1 -> red_tmp (dot_q1 / dbeta_k1 / dot_k1),
            #         [4]=lane2 -> ks0_0 -> span1_col -> ks1_0,
            #         [5]=lane3 -> ks0_1 -> exp_mid1 -> ks1_1,
            #         [6]=g_mid0 -> suf0_0 -> g_mid1 -> suf1_0,
            #         [7]=span0_col -> suf0_1 -> suf1_1
            aux_ro = T.alloc_shared((8, 64), accum)
            aux_rw = T.alloc_shared((8, 64), accum)
            if not l_aligned:
                aux_i32_sh = T.alloc_shared((4, 64), "int32")

            # Uniform 64-row Blackwell TMEM accumulators (4 x 64 = 256 cols -> 2 CTAs/SM)
            T0_tmem = T.alloc_tmem((64, 64), accum)
            T1_tmem = T.alloc_tmem((64, 64), accum)
            T2_tmem = T.alloc_tmem((64, 64), accum)
            T3_tmem = T.alloc_tmem((64, 64), accum)
            mbar_t0a = T.alloc_barrier(1)
            mbar_t0b = T.alloc_barrier(1)
            mbar_t0c = T.alloc_barrier(1)
            mbar_t1a = T.alloc_barrier(1)
            mbar_t1b = T.alloc_barrier(1)
            mbar_t2a = T.alloc_barrier(1)
            mbar_t2b = T.alloc_barrier(1)
            mbar_t3a = T.alloc_barrier(1)
            mbar_t3b = T.alloc_barrier(1)
            p_t0a = T.alloc_var("int32")
            p_t0a = 0
            p_t0b = T.alloc_var("int32")
            p_t0b = 0
            p_t0c = T.alloc_var("int32")
            p_t0c = 0
            p_t1a = T.alloc_var("int32")
            p_t1a = 0
            p_t1b = T.alloc_var("int32")
            p_t1b = 0
            p_t2a = T.alloc_var("int32")
            p_t2a = 0
            p_t2b = T.alloc_var("int32")
            p_t2b = 0
            p_t3a = T.alloc_var("int32")
            p_t3a = 0
            p_t3b = T.alloc_var("int32")
            p_t3b = 0

            # ONLY 3 FP32 (64, 64) fragments (96 frag regs/thr -> ZERO .local spills, exact GDR v6 ceiling!).
            F0 = T.alloc_fragment((64, 64), accum)
            F1 = T.alloc_fragment((64, 64), accum)
            F2 = T.alloc_fragment((64, 64), accum)
            row_f = T.alloc_fragment((64,), accum)

            suf_acc = T.alloc_var(accum)
            a0 = T.alloc_var(accum)
            a1 = T.alloc_var(accum)
            a2 = T.alloc_var(accum)
            a3 = T.alloc_var(accum)
            span0_v = T.alloc_var(accum)
            span1_v = T.alloc_var(accum)
            s_v0 = T.alloc_var(accum)
            s_v1 = T.alloc_var(accum)

            d_cs = tid % 64
            h_cs = tid // 64
            row_top = h_cs * 32 + 31
            rn_base = tid // 4
            cn_lane = tid % 4
            cn_base = cn_lane * 16

            # ==================================================================
            # 0. PROLOGUE: populate ALL 11 2D SMEM tiles in ONE pure uint4 LDG.128 burst (0 TMA!).
            # ==================================================================
            if tid < 64:
                t = t_base + tid
                if use_seg:
                    aux_i32_sh[0, tid] = LocalRun[bx, t]
                    live_i = Valid[bx, t]
                    aux_i32_sh[1, tid] = live_i
                    aux_ro[0, tid] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
                elif l_aligned:
                    aux_ro[0, tid] = Beta[bx, hx, t]
                else:
                    aux_i32_sh[0, tid] = 0
                    live_i = T.if_then_else(t < L, 1, 0)
                    aux_i32_sh[1, tid] = live_i
                    aux_ro[0, tid] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
                if use_qk_l2norm:
                    aux_ro[1, tid] = Q_inv[bx, hx, t]
                    aux_ro[2, tid] = K_inv[bx, hx, t]
                else:
                    aux_ro[1, tid] = 1.0
                    aux_ro[2, tid] = 1.0
                aux_ro[7, tid] = T.exp2(T.min(G_cs[bx, hx, t_base + 63, 64 + tid], 0.0) * log2e)
            for i, d in T.Parallel(64, 64):
                T_sh[i, d] = T_mat[bx, hx, t_base + i, d]
                X0_sh[i, d] = dV_new_all[bx, hx, t_base + i, d]
                X1_sh[i, d] = dV_new_all[bx, hx, t_base + i, 64 + d]
                Z0_sh[i, d] = V_new_all[bx, hx, t_base + i, d]
                Z1_sh[i, d] = V_new_all[bx, hx, t_base + i, 64 + d]
                P0_sh[i, d] = PrevH[bx, hx, h_base + i, d]
                P1_sh[i, d] = PrevH[bx, hx, h_base + i, 64 + d]
                H0_sh[i, d] = dH_all[bx, hx, h_base + i, d]
                C_sh[i, d] = dH_all[bx, hx, h_base + i, 64 + d]
            for i, d in T.Parallel(64, 64):
                G_sh[i, d] = G_cs[bx, hx, t_base + i, d]
            if l_aligned:
                if ts == bf:
                    for i, d in T.Parallel(64, 64):
                        Y0_sh[i, d] = V[bx, hx, t_base + i, d]
                else:
                    for i, d in T.Parallel(64, 64):
                        Y0_sh[i, d] = T.Cast(bf, V[bx, hx, t_base + i, d])
            else:
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    t = t_base + i
                    tc = T.min(t, L - 1)
                    Y0_sh[i, d] = T.if_then_else(aux_i32_sh[1, i] != 0, T.Cast(bf, V[bx, hx, tc, d]), T.Cast(bf, 0.0))
            T.sync_threads()

            # ==================================================================
            # WAVE 1 (4/6 MMAs): T0=dV_beta0, T1=dV_beta1, T3=d_ks0 (+ T2=-dW0 if not use_seg)
            #   Overlapped: 4-lane coalesced zero-bank-conflict d_gl_state_0 (16 contiguous bf16s/lane)!
            # ==================================================================
            T.tcgen05_gemm(T_sh, X0_sh, T0_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t0a[0])
            T.tcgen05_gemm(T_sh, X1_sh, T1_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t1a[0])
            T.tcgen05_gemm(Z0_sh, H0_sh, T3_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t3a[0])
            T.tcgen05_gemm(Z1_sh, C_sh, T3_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t3b[0])
            if not use_seg:
                T.tcgen05_gemm(X0_sh, P0_sh, T2_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t2a[0])
                T.tcgen05_gemm(X1_sh, P1_sh, T2_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t2b[0])
            s_v0 = 0.0
            s_v1 = 0.0
            for jr in T.serial(16):
                s_v0 = (
                    s_v0
                    + T.Cast(accum, P0_sh[rn_base, cn_base + jr]) * T.Cast(accum, H0_sh[rn_base, cn_base + jr])
                    + T.Cast(accum, P1_sh[rn_base, cn_base + jr]) * T.Cast(accum, C_sh[rn_base, cn_base + jr])
                )
                s_v1 = (
                    s_v1
                    + T.Cast(accum, P0_sh[32 + rn_base, cn_base + jr]) * T.Cast(accum, H0_sh[32 + rn_base, cn_base + jr])
                    + T.Cast(accum, P1_sh[32 + rn_base, cn_base + jr]) * T.Cast(accum, C_sh[32 + rn_base, cn_base + jr])
                )
            T.mbarrier_wait_parity(mbar_t0a[0], p_t0a)
            p_t0a = p_t0a ^ 1
            T.mbarrier_wait_parity(mbar_t1a[0], p_t1a)
            p_t1a = p_t1a ^ 1
            T.mbarrier_wait_parity(mbar_t3a[0], p_t3a)
            p_t3a = p_t3a ^ 1
            T.mbarrier_wait_parity(mbar_t3b[0], p_t3b)
            p_t3b = p_t3b ^ 1
            if not use_seg:
                T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
                p_t2a = p_t2a ^ 1
                T.mbarrier_wait_parity(mbar_t2b[0], p_t2b)
                p_t2b = p_t2b ^ 1
            T.sync_threads()

            # H0_sh & C_sh (dH_all[0:64]) DEAD -> write 4-lane d_gl_state_0, g_mid0/span0, pure uint4 V[64:128]!
            aux_rw[2 + cn_lane, rn_base] = s_v0
            aux_rw[2 + cn_lane, 32 + rn_base] = s_v1
            if tid < 64:
                g0_0 = G_sh[0, tid]
                g63_0 = G_sh[63, tid]
                g_mid0 = 0.5 * (g0_0 + g63_0)
                aux_rw[6, tid] = g_mid0
                aux_rw[7, tid] = T.max(T.abs(g0_0 - g63_0), -g63_0) * log2e
                aux_ro[3, tid] = T.exp2(T.max(T.min((g63_0 - g_mid0) * log2e, 115.0), -115.0))
                aux_rw[1, tid] = T.exp2(T.max(T.min(g_mid0 * log2e, 0.0), -115.0))
            if l_aligned:
                if ts == bf:
                    for i, d in T.Parallel(64, 64):
                        C_sh[i, d] = V[bx, hx, t_base + i, 64 + d]
                else:
                    for i, d in T.Parallel(64, 64):
                        C_sh[i, d] = T.Cast(bf, V[bx, hx, t_base + i, 64 + d])
            else:
                for i, d in T.Parallel(64, 64):
                    t = t_base + i
                    tc = T.min(t, L - 1)
                    C_sh[i, d] = T.if_then_else(
                        aux_i32_sh[1, i] != 0, T.Cast(bf, V[bx, hx, tc, 64 + d]), T.Cast(bf, 0.0)
                    )
            T.sync_threads()

            # Keep d_ks0 in T3_tmem until after dBeta_v so F2 is FREE for dBeta_v reduction (3 frags)!
            T.copy(T0_tmem, F0)
            T.copy(T1_tmem, F1)
            for i, d in T.Parallel(64, 64):
                v0 = T.Cast(accum, Y0_sh[i, d])
                v1 = T.Cast(accum, C_sh[i, d])
                bi = aux_ro[0, i]
                F2[i, d] = F0[i, d] * v0 + F1[i, d] * v1
                if l_aligned:
                    H0_sh[i, d] = T.Cast(bf, F0[i, d] * bi)
                    F1[i, d] = F1[i, d] * bi
                else:
                    is_live = aux_i32_sh[1, i] != 0
                    H0_sh[i, d] = T.Cast(bf, T.if_then_else(is_live, F0[i, d] * bi, 0.0))
                    F1[i, d] = T.if_then_else(is_live, F1[i, d] * bi, 0.0)
                F0[i, d] = v0 * bi
            # First T.reduce_sum — ALL 11 2D SMEM tiles are ALREADY live (strict 1024B alignment)!
            T.reduce_sum(F2, row_f, dim=1, clear=True)
            for i in T.Parallel(64):
                aux_rw[0, i] = row_f[i]
            T.sync_threads()
            if l_aligned:
                if ts == bf:
                    for i, d in T.Parallel(64, 64):
                        dV_out[bx, hx, t_base + i, d] = H0_sh[i, d]
                else:
                    for i, d in T.Parallel(64, 64):
                        dV_out[bx, hx, t_base + i, d] = T.Cast(ts, H0_sh[i, d])
            else:
                for i, d in T.Parallel(64, 64):
                    t = t_base + i
                    if t < L:
                        dV_out[bx, hx, t, d] = T.Cast(ts, H0_sh[i, d])
            for i, d in T.Parallel(64, 64):
                Y0_sh[i, d] = T.Cast(bf, F0[i, d])
                F0[i, d] = T.Cast(accum, C_sh[i, d]) * aux_ro[0, i]
            T.sync_threads()
            for i, d in T.Parallel(64, 64):
                C_sh[i, d] = T.Cast(bf, F0[i, d])
                H0_sh[i, d] = T.Cast(bf, F1[i, d])
            T.copy(T3_tmem, F2)  # F2 = d_ks0; F0 & F1 FREE!
            T.sync_threads()

            # ==================================================================
            # WAVE 2 (2 MMAs): T0 = dT_v (kept in T0_tmem until post-Wave 4!)
            #   Overlapped: pure uint4 STG.128 dV_out[64:128] + d_gl_state_0 finish + span0_v!
            # ==================================================================
            T.tcgen05_gemm(X0_sh, Y0_sh, T0_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t0a[0])
            T.tcgen05_gemm(X1_sh, C_sh, T0_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t0b[0])
            if l_aligned:
                if ts == bf:
                    for i, d in T.Parallel(64, 64):
                        dV_out[bx, hx, t_base + i, 64 + d] = H0_sh[i, d]
                else:
                    for i, d in T.Parallel(64, 64):
                        dV_out[bx, hx, t_base + i, 64 + d] = T.Cast(ts, H0_sh[i, d])
            else:
                for i, d in T.Parallel(64, 64):
                    t = t_base + i
                    if t < L:
                        dV_out[bx, hx, t, 64 + d] = T.Cast(ts, H0_sh[i, d])
            if tid < 64:
                gl0 = (aux_rw[2, tid] + aux_rw[3, tid] + aux_rw[4, tid] + aux_rw[5, tid]) * T.exp2(
                    T.min(G_sh[63, tid], 0.0) * log2e
                )
                if use_seg:
                    gl0 = T.if_then_else(aux_i32_sh[0, 63] == 0, gl0, 0.0)
                aux_ro[5, tid] = gl0
            span0_v = 0.0
            for di in T.serial(64):
                span0_v = T.max(span0_v, aux_rw[7, di])
            T.mbarrier_wait_parity(mbar_t0a[0], p_t0a)
            p_t0a = p_t0a ^ 1
            T.mbarrier_wait_parity(mbar_t0b[0], p_t0b)
            p_t0b = p_t0b ^ 1
            T.sync_threads()

            # Load dO[0:128] -> Y0_sh/C_sh & dH_all[64:128, 0:64] -> H0_sh in ONE pure uint4 LDG.128 burst!
            if use_seg:
                for i, d in T.Parallel(64, 64):
                    use_st = aux_i32_sh[0, i] == 0
                    F0[i, d] = T.if_then_else(use_st, T.Cast(accum, X0_sh[i, d]), 0.0)
                    F1[i, d] = T.if_then_else(use_st, T.Cast(accum, X1_sh[i, d]), 0.0)
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    X0_sh[i, d] = T.Cast(bf, F0[i, d])
                    X1_sh[i, d] = T.Cast(bf, F1[i, d])
                for i, d in T.Parallel(64, 64):
                    t = t_base + i
                    tc = T.min(t, L - 1)
                    use_st = (t < L) & (aux_i32_sh[0, i] == 0)
                    Y0_sh[i, d] = T.if_then_else(use_st, dO[bx, hx, tc, d], T.Cast(bf, 0.0))
                    C_sh[i, d] = T.if_then_else(use_st, dO[bx, hx, tc, 64 + d], T.Cast(bf, 0.0))
            elif l_aligned:
                for i, d in T.Parallel(64, 64):
                    Y0_sh[i, d] = dO[bx, hx, t_base + i, d]
                    C_sh[i, d] = dO[bx, hx, t_base + i, 64 + d]
            else:
                for i, d in T.Parallel(64, 64):
                    t = t_base + i
                    tc = T.min(t, L - 1)
                    Y0_sh[i, d] = T.if_then_else(t < L, dO[bx, hx, tc, d], T.Cast(bf, 0.0))
                    C_sh[i, d] = T.if_then_else(t < L, dO[bx, hx, tc, 64 + d], T.Cast(bf, 0.0))
            for i, d in T.Parallel(64, 64):
                H0_sh[i, d] = dH_all[bx, hx, h_base + 64 + i, d]
            T.sync_threads()

            # ==================================================================
            # WAVE 3 (3/5 MMAs): T1=d_qeg0, T3=Z0@dH1_0^T (+ T2=-dW0 if use_seg); T0 preserves dT_v!
            # ==================================================================
            T.tcgen05_gemm(Y0_sh, P0_sh, T1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t1a[0])
            T.tcgen05_gemm(C_sh, P1_sh, T1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t1b[0])
            T.tcgen05_gemm(Z0_sh, H0_sh, T3_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t3a[0])
            if use_seg:
                T.tcgen05_gemm(X0_sh, P0_sh, T2_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t2a[0])
                T.tcgen05_gemm(X1_sh, P1_sh, T2_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t2b[0])
            T.mbarrier_wait_parity(mbar_t1a[0], p_t1a)
            p_t1a = p_t1a ^ 1
            T.mbarrier_wait_parity(mbar_t1b[0], p_t1b)
            p_t1b = p_t1b ^ 1
            T.mbarrier_wait_parity(mbar_t3a[0], p_t3a)
            p_t3a = p_t3a ^ 1
            if use_seg:
                T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
                p_t2a = p_t2a ^ 1
                T.mbarrier_wait_parity(mbar_t2b[0], p_t2b)
                p_t2b = p_t2b ^ 1
            T.sync_threads()

            # Drain d_qeg0 -> F0, -dW0 -> F1; load PrevH[64:128] -> P0_sh/P1_sh!
            T.copy(T1_tmem, F0)
            T.copy(T2_tmem, F1)
            for i, d in T.Parallel(64, 64):
                P0_sh[i, d] = PrevH[bx, hx, h_base + 64 + i, d]
                P1_sh[i, d] = PrevH[bx, hx, h_base + 64 + i, 64 + d]
            T.sync_threads()
            # 4-lane coalesced 1st half of d_gl_state_1 (P0_sh * dH1_0), then load dH1_1 -> H0_sh!
            s_v0 = 0.0
            s_v1 = 0.0
            for jr in T.serial(16):
                s_v0 = s_v0 + T.Cast(accum, P0_sh[rn_base, cn_base + jr]) * T.Cast(accum, H0_sh[rn_base, cn_base + jr])
                s_v1 = s_v1 + T.Cast(accum, P0_sh[32 + rn_base, cn_base + jr]) * T.Cast(
                    accum, H0_sh[32 + rn_base, cn_base + jr]
                )
            T.sync_threads()
            for i, d in T.Parallel(64, 64):
                H0_sh[i, d] = dH_all[bx, hx, h_base + 64 + i, 64 + d]
            T.sync_threads()

            # ==================================================================
            # WAVE 4 (5 MMAs): T1=d_qeg1 (kept until Wave 10!), T2=-dW1, T3+=Z1@dH1_1^T (d_ks1!)
            #   Overlapped: 4-lane coalesced 2nd half of d_gl_state_1!
            # ==================================================================
            T.tcgen05_gemm(Y0_sh, P0_sh, T1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t1a[0])
            T.tcgen05_gemm(C_sh, P1_sh, T1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t1b[0])
            T.tcgen05_gemm(X0_sh, P0_sh, T2_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t2a[0])
            T.tcgen05_gemm(X1_sh, P1_sh, T2_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t2b[0])
            T.tcgen05_gemm(Z1_sh, H0_sh, T3_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t3b[0])
            for jr in T.serial(16):
                s_v0 = s_v0 + T.Cast(accum, P1_sh[rn_base, cn_base + jr]) * T.Cast(accum, H0_sh[rn_base, cn_base + jr])
                s_v1 = s_v1 + T.Cast(accum, P1_sh[32 + rn_base, cn_base + jr]) * T.Cast(
                    accum, H0_sh[32 + rn_base, cn_base + jr]
                )
            T.mbarrier_wait_parity(mbar_t1a[0], p_t1a)
            p_t1a = p_t1a ^ 1
            T.mbarrier_wait_parity(mbar_t1b[0], p_t1b)
            p_t1b = p_t1b ^ 1
            T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
            p_t2a = p_t2a ^ 1
            T.mbarrier_wait_parity(mbar_t2b[0], p_t2b)
            p_t2b = p_t2b ^ 1
            T.mbarrier_wait_parity(mbar_t3b[0], p_t3b)
            p_t3b = p_t3b ^ 1
            T.sync_threads()

            # PrevH, dH_all, dV_new DEAD! Stage dW0 -> X0_sh, dW1 -> X1_sh, dT_v (T0) -> H0_sh, load K_hat[0:128]!
            aux_rw[2 + cn_lane, rn_base] = s_v0
            aux_rw[2 + cn_lane, 32 + rn_base] = s_v1
            for i, d in T.Parallel(64, 64):
                X0_sh[i, d] = T.Cast(bf, -F1[i, d])
            T.copy(T2_tmem, F1)
            for i, d in T.Parallel(64, 64):
                X1_sh[i, d] = T.Cast(bf, -F1[i, d])
            T.copy(T0_tmem, F1)
            for i, d in T.Parallel(64, 64):
                H0_sh[i, d] = T.Cast(bf, F1[i, d])  # H0_sh = dT_v!
            for i, d in T.Parallel(64, 64):
                P0_sh[i, d] = K_hat[bx, hx, t_base + i, d]
                P1_sh[i, d] = K_hat[bx, hx, t_base + i, 64 + d]
            if use_seg:
                for i, d in T.Parallel(64, 64):
                    t = t_base + i
                    tc = T.min(t, L - 1)
                    Y0_sh[i, d] = T.if_then_else(t < L, dO[bx, hx, tc, d], T.Cast(bf, 0.0))
                    C_sh[i, d] = T.if_then_else(t < L, dO[bx, hx, tc, 64 + d], T.Cast(bf, 0.0))
            T.sync_threads()

            # ==================================================================
            # WAVE 5 (3 BACK-TO-BACK MMAs): T2 = d_aqk = dO @ V_new^T, T0 = T^T @ dT_v!
            #   Overlapped: finish d_gl_state_1 -> aux_ro[6] (frees aux_ro[7] & aux_rw[2..5]!)
            # ==================================================================
            T.tcgen05_gemm(Y0_sh, Z0_sh, T2_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t2a[0])
            T.tcgen05_gemm(C_sh, Z1_sh, T2_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t2b[0])
            T.tcgen05_gemm(T_sh, H0_sh, T0_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t0a[0])
            if tid < 64:
                gl1 = (aux_rw[2, tid] + aux_rw[3, tid] + aux_rw[4, tid] + aux_rw[5, tid]) * aux_ro[7, tid]
                if use_seg:
                    gl1 = T.if_then_else(aux_i32_sh[0, 63] == 0, gl1, 0.0)
                aux_ro[6, tid] = gl1
            T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
            p_t2a = p_t2a ^ 1
            T.mbarrier_wait_parity(mbar_t2b[0], p_t2b)
            p_t2b = p_t2b ^ 1
            T.mbarrier_wait_parity(mbar_t0a[0], p_t0a)
            p_t0a = p_t0a ^ 1
            T.sync_threads()

            # dO, V_new, dT_v DEAD! Mask d_aqk -> C_sh, T^T@dT_v -> Y0_sh; pure uint4 Q_hat[0:64] & W[0:128]!
            T.copy(T2_tmem, F1)
            for i, j in T.Parallel(64, 64):
                valid_pair = i >= j
                if use_seg:
                    valid_pair = valid_pair & (aux_i32_sh[0, i] == aux_i32_sh[0, j])
                C_sh[i, j] = T.Cast(bf, T.if_then_else(valid_pair, F1[i, j], 0.0))
            T.copy(T0_tmem, F1)
            for i, j in T.Parallel(64, 64):
                Y0_sh[i, j] = T.Cast(bf, F1[i, j])  # Y0_sh = T^T @ dT_v!
            for i, d in T.Parallel(64, 64):
                Z0_sh[i, d] = Q_hat[bx, hx, t_base + i, d]
                H0_sh[i, d] = W[bx, hx, t_base + i, d]
                Z1_sh[i, d] = W[bx, hx, t_base + i, 64 + d]
            T.sync_threads()

            # ==================================================================
            # WAVE 6 (2 MMAs): BOTH d_kbeg0 = T^T @ dW0 (T0) & d_kbeg1 = T^T @ dW1 (T2) in ONE wave!
            #   Overlapped: ONLY 1-exp2 kb=0 prep (F0=d_qeg0*eg0, F2=dks_e0, F1=ep0) — ZERO K_beg0/1!
            # ==================================================================
            T.tcgen05_gemm(T_sh, X0_sh, T0_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t0a[0])
            T.tcgen05_gemm(T_sh, X1_sh, T2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t2a[0])
            for i, d in T.Parallel(64, 64):
                gv = G_sh[i, d]
                gl2 = T.max(T.min((gv - aux_rw[6, d]) * log2e, 115.0), -115.0)
                ep = T.exp2(gl2)
                em = 1.0 / ep
                eg = ep * aux_rw[1, d]
                eks = aux_ro[3, d] * em
                if use_seg:
                    dks_e = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], F2[i, d] * eks, 0.0)
                else:
                    dks_e = F2[i, d] * eks
                F0[i, d] = F0[i, d] * eg
                F2[i, d] = dks_e
                F1[i, d] = ep
            T.mbarrier_wait_parity(mbar_t0a[0], p_t0a)
            p_t0a = p_t0a ^ 1
            T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
            p_t2a = p_t2a ^ 1
            T.sync_threads()

            # G_sh (G_cs[0:64]) DEAD -> 4-wide ks_acc0 in swizzled G_sh -> cache ep0 -> G_sh; stage d_kbeg0/1!
            for i, d in T.Parallel(64, 64):
                G_sh[i, d] = F2[i, d] * T.Cast(accum, P0_sh[i, d])
            T.sync_threads()
            a0 = 0.0
            a1 = 0.0
            a2 = 0.0
            a3 = 0.0
            for step in T.serial(8):
                r_k = row_top - step * 4
                a0 = a0 + G_sh[r_k, d_cs]
                a1 = a1 + G_sh[r_k - 1, d_cs]
                a2 = a2 + G_sh[r_k - 2, d_cs]
                a3 = a3 + G_sh[r_k - 3, d_cs]
            aux_rw[4 + h_cs, d_cs] = (a0 + a1) + (a2 + a3)
            T.sync_threads()
            for i, d in T.Parallel(64, 64):
                G_sh[i, d] = F1[i, d]  # G_sh = cached ep0; F1 FREE!
            T.copy(T0_tmem, F1)
            for i, d in T.Parallel(64, 64):
                X0_sh[i, d] = T.Cast(bf, F1[i, d])  # X0_sh = d_kbeg0
            T.copy(T2_tmem, F1)
            for i, d in T.Parallel(64, 64):
                X1_sh[i, d] = T.Cast(bf, F1[i, d])  # X1_sh = d_kbeg1 (resident until kb=1!)
            T.sync_threads()

            # ==================================================================
            # WAVE 7 (3 IN-PLACE MMAs ON T0_tmem): -dA = (T^T dT_v)T^T + d_kbeg0@W0^T + d_kbeg1@W1^T!
            #   (Replaces old Waves 6-8 + K_beg0/1 + G_cs[64:128] re-read with 1 fused wave!)
            # ==================================================================
            T.tcgen05_gemm(Y0_sh, T_sh, T0_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t0a[0])
            T.tcgen05_gemm(X0_sh, H0_sh, T0_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t0b[0])
            T.tcgen05_gemm(X1_sh, Z1_sh, T0_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t0c[0])
            T.mbarrier_wait_parity(mbar_t0a[0], p_t0a)
            p_t0a = p_t0a ^ 1
            T.mbarrier_wait_parity(mbar_t0b[0], p_t0b)
            p_t0b = p_t0b ^ 1
            T.mbarrier_wait_parity(mbar_t0c[0], p_t0c)
            p_t0c = p_t0c ^ 1
            T.sync_threads()

            # Negate & mask -dA -> T_sh (d_pair); prep K0/ep0 -> H0_sh, d_kbeg0*eg0 -> Y0_sh, Q0*ep0 -> X0_sh!
            T.copy(T0_tmem, F1)
            for i, j in T.Parallel(64, 64):
                valid_pair = i > j
                if use_seg:
                    valid_pair = valid_pair & (aux_i32_sh[0, i] == aux_i32_sh[0, j])
                T_sh[i, j] = T.Cast(bf, T.if_then_else(valid_pair, -F1[i, j], 0.0))
            for i, d in T.Parallel(64, 64):
                ep = G_sh[i, d]
                H0_sh[i, d] = T.Cast(bf, T.Cast(accum, P0_sh[i, d]) / ep)
                Y0_sh[i, d] = T.Cast(bf, T.Cast(accum, X0_sh[i, d]) * (ep * aux_rw[1, d]))
                F1[i, d] = T.Cast(accum, Z0_sh[i, d]) * ep
            T.sync_threads()
            for i, d in T.Parallel(64, 64):
                X0_sh[i, d] = T.Cast(bf, F1[i, d])
            for i, d in T.Parallel(64, 64):
                Z1_sh[i, d] = Q_hat[bx, hx, t_base + i, 64 + d]  # pure uint4 LDG.128!
            T.sync_threads()

            # ==================================================================
            # PHASE B (kb = 0, 3 FRAGS F0/F1/F2): ZERO HBM loads, ZERO exp2s!
            #   WAVE 8: T0 = d_aqk @ (K0*em0), T2 = d_pair @ (K0*em0) (T2 kept across Wave 9!)
            # ==================================================================
            T.tcgen05_gemm(C_sh, H0_sh, T0_tmem, clear_accum=True, mbar=mbar_t0a[0])
            T.tcgen05_gemm(T_sh, H0_sh, T2_tmem, clear_accum=True, mbar=mbar_t2a[0])
            T.mbarrier_wait_parity(mbar_t0a[0], p_t0a)
            p_t0a = p_t0a ^ 1
            T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
            p_t2a = p_t2a ^ 1
            T.sync_threads()
            T.copy(T0_tmem, F1)
            for i, d in T.Parallel(64, 64):
                dq0 = F0[i, d] + F1[i, d] * G_sh[i, d]
                F0[i, d] = dq0  # F0 = dq_tot_0 (pure FP32!)
                H0_sh[i, d] = Y0_sh[i, d]  # H0_sh = d_kbeg0 * eg0
                if use_qk_l2norm:
                    F1[i, d] = dq0 * T.Cast(accum, Z0_sh[i, d])
            if use_qk_l2norm:
                T.reduce_sum(F1, row_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    aux_rw[1, i] = row_f[i]  # dot_q0 (exp_mid0 DEAD!)
            T.sync_threads()
            for i, d in T.Parallel(64, 64):
                Y0_sh[i, d] = T.Cast(bf, T.Cast(accum, P0_sh[i, d]) * aux_ro[0, i] * G_sh[i, d])
            T.sync_threads()

            # WAVE 9 (FUSED dK_ap0): T0 = d_aqk^T @ (Q0*ep0) + d_pair^T @ (K0*beta*ep0); T2 stays resident!
            T.tcgen05_gemm(C_sh, X0_sh, T0_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t0a[0])
            T.tcgen05_gemm(T_sh, Y0_sh, T0_tmem, transpose_A=True, clear_accum=False, mbar=mbar_t0b[0])
            T.mbarrier_wait_parity(mbar_t0a[0], p_t0a)
            p_t0a = p_t0a ^ 1
            T.mbarrier_wait_parity(mbar_t0b[0], p_t0b)
            p_t0b = p_t0b ^ 1
            T.sync_threads()

            # Step 9.2 (ZERO Red_f, 100% pure FP32!): combine dK_ap0 & dKb_intra0 using ONLY F1!
            T.copy(T0_tmem, F1)
            for i, d in T.Parallel(64, 64):
                F2[i, d] = F2[i, d] + F1[i, d] / G_sh[i, d]  # F2 = dks_e0 + dkap0!
            T.copy(T2_tmem, F1)
            for i, d in T.Parallel(64, 64):
                F1[i, d] = T.Cast(accum, H0_sh[i, d]) + F1[i, d] * G_sh[i, d]  # F1 = dkb_val_0!
            T.sync_threads()
            # G_sh (ep0) DEAD -> write g_term_0 DIRECTLY to swizzled G_sh, finalize F0=dQ0_pre & F2=dK0_pre!
            for i, d in T.Parallel(64, 64):
                dkb_val = F1[i, d]
                kv = T.Cast(accum, P0_sh[i, d])
                qv = T.Cast(accum, Z0_sh[i, d])
                bi = aux_ro[0, i]
                dk0_base = F2[i, d]
                G_sh[i, d] = qv * F0[i, d] - kv * dk0_base + (kv * bi) * dkb_val
                F0[i, d] = F0[i, d] * scale  # F0 = dQ0_pre
                F2[i, d] = dk0_base + dkb_val * bi  # F2 = dK0_pre
                F1[i, d] = dkb_val * kv
            T.reduce_sum(F1, row_f, dim=1, clear=True)
            for i in T.Parallel(64):
                aux_ro[7, i] = row_f[i]  # dbeta_k0 (eg_last1 DEAD -> ZERO WAR sync!)
            T.sync_threads()

            # 4-wide ILP T.serial(8) reverse suffix sum in swizzled G_sh -> single-pass dDecay_out[0:64]!
            suf_acc = 0.0
            for step in T.serial(8):
                r_s = row_top - step * 4
                a0 = G_sh[r_s, d_cs]
                a1 = G_sh[r_s - 1, d_cs]
                a2 = G_sh[r_s - 2, d_cs]
                a3 = G_sh[r_s - 3, d_cs]
                a0 = suf_acc + a0
                a1 = a0 + a1
                a2 = a1 + a2
                a3 = a2 + a3
                G_sh[r_s, d_cs] = a0
                G_sh[r_s - 1, d_cs] = a1
                G_sh[r_s - 2, d_cs] = a2
                G_sh[r_s - 3, d_cs] = a3
                suf_acc = a3
            aux_rw[6 + h_cs, d_cs] = suf_acc
            T.sync_threads()
            if l_aligned:
                for i, d in T.Parallel(64, 64):
                    add_i = aux_ro[5, d] + aux_rw[4, d] + aux_rw[5, d] + T.if_then_else(i < 32, aux_rw[7, d], 0.0)
                    dDecay_out[bx, hx, t_base + i, d] = G_sh[i, d] + add_i
            else:
                for i, d in T.Parallel(64, 64):
                    t = t_base + i
                    if t < L:
                        is_live = aux_i32_sh[1, i] != 0
                        add_i = aux_ro[5, d] + aux_rw[4, d] + aux_rw[5, d] + T.if_then_else(i < 32, aux_rw[7, d], 0.0)
                        dDecay_out[bx, hx, t, d] = T.if_then_else(is_live, G_sh[i, d] + add_i, 0.0)

            if use_qk_l2norm:
                for i, d in T.Parallel(64, 64):
                    F1[i, d] = F2[i, d] * T.Cast(accum, P0_sh[i, d])
                T.reduce_sum(F1, row_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    aux_rw[2, i] = row_f[i]  # dot_k0!
                T.sync_threads()
            else:
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    q0v = F0[i, d]
                    k0v = F2[i, d]
                    if not l_aligned:
                        is_live = aux_i32_sh[1, i] != 0
                        q0v = T.if_then_else(is_live, q0v, 0.0)
                        k0v = T.if_then_else(is_live, k0v, 0.0)
                    if ts == bf:
                        Y0_sh[i, d] = T.Cast(bf, q0v)
                        H0_sh[i, d] = T.Cast(bf, k0v)
                    else:
                        G_sh[i, d] = q0v
                T.sync_threads()
                if ts == bf:
                    if l_aligned:
                        for i, d in T.Parallel(64, 64):
                            dQ_out[bx, hx, t_base + i, d] = Y0_sh[i, d]
                            dK_out[bx, hx, t_base + i, d] = H0_sh[i, d]
                    else:
                        for i, d in T.Parallel(64, 64):
                            t = t_base + i
                            if t < L:
                                dQ_out[bx, hx, t, d] = Y0_sh[i, d]
                                dK_out[bx, hx, t, d] = H0_sh[i, d]
                else:
                    if l_aligned:
                        for i, d in T.Parallel(64, 64):
                            dQ_out[bx, hx, t_base + i, d] = T.Cast(ts, G_sh[i, d])
                    else:
                        for i, d in T.Parallel(64, 64):
                            t = t_base + i
                            if t < L:
                                dQ_out[bx, hx, t, d] = T.Cast(ts, G_sh[i, d])
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        k0v = F2[i, d]
                        if not l_aligned:
                            k0v = T.if_then_else(aux_i32_sh[1, i] != 0, k0v, 0.0)
                        G_sh[i, d] = k0v
                    T.sync_threads()
                    if l_aligned:
                        for i, d in T.Parallel(64, 64):
                            dK_out[bx, hx, t_base + i, d] = T.Cast(ts, G_sh[i, d])
                    else:
                        for i, d in T.Parallel(64, 64):
                            t = t_base + i
                            if t < L:
                                dK_out[bx, hx, t, d] = T.Cast(ts, G_sh[i, d])
                T.sync_threads()

            # ==================================================================
            # PHASE B (kb = 1, ONLY 3 FRAGS): ONLY 1 HBM load (G_cs[64:128], FIRST & ONLY read!); F1 FREE!
            # ==================================================================
            for i, d in T.Parallel(64, 64):
                G_sh[i, d] = G_cs[bx, hx, t_base + i, 64 + d]
            T.sync_threads()
            if tid < 64:
                g0_1 = G_sh[0, tid]
                g63_1 = G_sh[63, tid]
                g_mid1 = 0.5 * (g0_1 + g63_1)
                aux_rw[6, tid] = g_mid1
                aux_rw[4, tid] = T.max(T.abs(g0_1 - g63_1), -g63_1) * log2e
                aux_ro[4, tid] = T.exp2(T.max(T.min((g63_1 - g_mid1) * log2e, 115.0), -115.0))
                aux_rw[5, tid] = T.exp2(T.max(T.min(g_mid1 * log2e, 0.0), -115.0))
            T.sync_threads()

            # 2nd and FINAL 2D exp2 pass of entire kernel (kb=1 prep)!
            for i, d in T.Parallel(64, 64):
                gv = G_sh[i, d]
                gl2 = T.max(T.min((gv - aux_rw[6, d]) * log2e, 115.0), -115.0)
                ep = T.exp2(gl2)
                em = 1.0 / ep
                eg = ep * aux_rw[5, d]
                kv = T.Cast(accum, P1_sh[i, d])
                qv = T.Cast(accum, Z1_sh[i, d])
                F1[i, d] = ep
                Y0_sh[i, d] = T.Cast(bf, T.Cast(accum, X1_sh[i, d]) * eg)
                H0_sh[i, d] = T.Cast(bf, kv * em)
                X0_sh[i, d] = T.Cast(bf, qv * ep)
            T.sync_threads()

            # WAVE 10 (kb=1 #1): T0 = d_aqk @ (K1*em1), T2 = d_pair @ (K1*em1) — ONLY F0 & F2 (64 regs!) live!
            T.tcgen05_gemm(C_sh, H0_sh, T0_tmem, clear_accum=True, mbar=mbar_t0a[0])
            T.tcgen05_gemm(T_sh, H0_sh, T2_tmem, clear_accum=True, mbar=mbar_t2a[0])
            for i, d in T.Parallel(64, 64):
                G_sh[i, d] = F1[i, d]  # G_sh = cached ep1; F1 DEAD!
                X1_sh[i, d] = Y0_sh[i, d]  # X1_sh = d_kbeg1 * eg1
            span1_v = 0.0
            for di in T.serial(64):
                span1_v = T.max(span1_v, aux_rw[4, di])
            if tid == 0:
                NeedsFix[bx, hx, cx] = T.if_then_else((span0_v > 100.0) | (span1_v > 100.0), 1, 0)
            T.mbarrier_wait_parity(mbar_t0a[0], p_t0a)
            p_t0a = p_t0a ^ 1
            T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
            p_t2a = p_t2a ^ 1
            T.sync_threads()

            # Drain T1 (d_qeg1) -> H0_sh (bf16), then non-destructive T0_tmem -> F1 (ZERO Red_f!)
            T.copy(T1_tmem, F1)
            for i, d in T.Parallel(64, 64):
                H0_sh[i, d] = T.Cast(bf, F1[i, d] * (G_sh[i, d] * aux_rw[5, d]))
            T.sync_threads()
            if use_qk_l2norm:
                T.copy(T0_tmem, F1)
                for i, d in T.Parallel(64, 64):
                    F1[i, d] = (T.Cast(accum, H0_sh[i, d]) + F1[i, d] * G_sh[i, d]) * T.Cast(accum, Z1_sh[i, d])
                T.reduce_sum(F1, row_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    aux_rw[3, i] = row_f[i]  # dot_q1 (writes aux_rw; next loop reads aux_ro -> 0 sync needed!)
                T.copy(T0_tmem, F1)
                for i, d in T.Parallel(64, 64):
                    ep = G_sh[i, d]
                    F1[i, d] = T.Cast(accum, H0_sh[i, d]) + F1[i, d] * ep  # F1 = dq_tot_1!
                    Y0_sh[i, d] = T.Cast(bf, T.Cast(accum, P1_sh[i, d]) * aux_ro[0, i] * ep)
                T.sync_threads()
                if ts == bf:
                    for i, d in T.Parallel(64, 64):
                        dot_q = aux_rw[1, i] + aux_rw[3, i]
                        qn1 = T.Cast(accum, Z1_sh[i, d]) * inv_scale
                        qn0 = T.Cast(accum, Z0_sh[i, d]) * inv_scale
                        dq1v = aux_ro[1, i] * (F1[i, d] * scale - qn1 * dot_q)
                        dq0v = aux_ro[1, i] * (F0[i, d] - qn0 * dot_q)
                        if not l_aligned:
                            is_live = aux_i32_sh[1, i] != 0
                            dq1v = T.if_then_else(is_live, dq1v, 0.0)
                            dq0v = T.if_then_else(is_live, dq0v, 0.0)
                        H0_sh[i, d] = T.Cast(bf, dq1v)
                        F0[i, d] = dq0v
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        Z0_sh[i, d] = T.Cast(bf, F0[i, d])  # Z0_sh (Q0) DEAD; F0 NOW FREE!
                else:
                    for i, d in T.Parallel(64, 64):
                        t = t_base + i
                        if t < L:
                            dot_q = aux_rw[1, i] + aux_rw[3, i]
                            qn1 = T.Cast(accum, Z1_sh[i, d]) * inv_scale
                            qn0 = T.Cast(accum, Z0_sh[i, d]) * inv_scale
                            dq1v = aux_ro[1, i] * (F1[i, d] * scale - qn1 * dot_q)
                            dq0v = aux_ro[1, i] * (F0[i, d] - qn0 * dot_q)
                            if not l_aligned:
                                is_live = aux_i32_sh[1, i] != 0
                                dq1v = T.if_then_else(is_live, dq1v, 0.0)
                                dq0v = T.if_then_else(is_live, dq0v, 0.0)
                            dQ_out[bx, hx, t, 64 + d] = T.Cast(ts, dq1v)
                            dQ_out[bx, hx, t, d] = T.Cast(ts, dq0v)
            else:
                T.copy(T0_tmem, F1)
                for i, d in T.Parallel(64, 64):
                    ep = G_sh[i, d]
                    F1[i, d] = T.Cast(accum, H0_sh[i, d]) + F1[i, d] * ep
                    Y0_sh[i, d] = T.Cast(bf, T.Cast(accum, P1_sh[i, d]) * aux_ro[0, i] * ep)
                T.sync_threads()
                if ts == bf:
                    for i, d in T.Parallel(64, 64):
                        dq1v = F1[i, d] * scale
                        if not l_aligned:
                            dq1v = T.if_then_else(aux_i32_sh[1, i] != 0, dq1v, 0.0)
                        H0_sh[i, d] = T.Cast(bf, dq1v)
                else:
                    for i, d in T.Parallel(64, 64):
                        t = t_base + i
                        if t < L:
                            dq1v = F1[i, d] * scale
                            if not l_aligned:
                                dq1v = T.if_then_else(aux_i32_sh[1, i] != 0, dq1v, 0.0)
                            dQ_out[bx, hx, t, 64 + d] = T.Cast(ts, dq1v)
            T.sync_threads()

            # ==================================================================
            # WAVE 11 (FINAL FUSED dK_ap1): ONLY F1 (dq_tot_1) & F2 (dK0_pre) = 64 regs live; F0 FREE!
            #   Overlapped: pure uint4 STG.128 dQ_out[0:128] store!
            # ==================================================================
            T.tcgen05_gemm(C_sh, X0_sh, T0_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t0a[0])
            T.tcgen05_gemm(T_sh, Y0_sh, T0_tmem, transpose_A=True, clear_accum=False, mbar=mbar_t0b[0])
            if ts == bf:
                if l_aligned:
                    for i, d in T.Parallel(64, 64):
                        dQ_out[bx, hx, t_base + i, 64 + d] = H0_sh[i, d]
                        if use_qk_l2norm:
                            dQ_out[bx, hx, t_base + i, d] = Z0_sh[i, d]
                else:
                    for i, d in T.Parallel(64, 64):
                        t = t_base + i
                        if t < L:
                            dQ_out[bx, hx, t, 64 + d] = H0_sh[i, d]
                            if use_qk_l2norm:
                                dQ_out[bx, hx, t, d] = Z0_sh[i, d]
            T.mbarrier_wait_parity(mbar_t0a[0], p_t0a)
            p_t0a = p_t0a ^ 1
            T.mbarrier_wait_parity(mbar_t0b[0], p_t0b)
            p_t0b = p_t0b ^ 1
            T.sync_threads()

            # Step 11.2 (ZERO Red_f!, split aux_ro/aux_rw -> 0 extra sync!):
            T.copy(T0_tmem, F0)
            for i, d in T.Parallel(64, 64):
                H0_sh[i, d] = T.Cast(bf, F0[i, d] / G_sh[i, d])
            T.copy(T2_tmem, F0)
            for i, d in T.Parallel(64, 64):
                dkb_val = T.Cast(accum, X1_sh[i, d]) + F0[i, d] * G_sh[i, d]
                Y0_sh[i, d] = T.Cast(bf, dkb_val)
                F0[i, d] = dkb_val * T.Cast(accum, P1_sh[i, d])
            T.reduce_sum(F0, row_f, dim=1, clear=True)
            for i in T.Parallel(64):
                aux_rw[3, i] = row_f[i]  # dbeta_k1 (writes aux_rw; next loop reads aux_ro[4] -> 0 sync!)
            T.copy(T3_tmem, F0)
            for i, d in T.Parallel(64, 64):
                eks = aux_ro[4, d] / G_sh[i, d]
                if use_seg:
                    F0[i, d] = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], F0[i, d] * eks, 0.0)
                else:
                    F0[i, d] = F0[i, d] * eks
            T.sync_threads()

            # Emit dBeta_out = dbeta_v + dbeta_k0 + dbeta_k1; G_sh (ep1) DEAD -> ks_term_1, g_term_1, dK1_pre!
            if tid < 64:
                t = t_base + tid
                s_b = aux_rw[0, tid] + aux_ro[7, tid] + aux_rw[3, tid]
                if l_aligned:
                    dBeta_out[bx, hx, t] = s_b
                elif t < L:
                    dBeta_out[bx, hx, t] = T.if_then_else(aux_i32_sh[1, tid] != 0, s_b, 0.0)
            for i, d in T.Parallel(64, 64):
                dks_e = F0[i, d]
                kv = T.Cast(accum, P1_sh[i, d])
                qv = T.Cast(accum, Z1_sh[i, d])
                bi = aux_ro[0, i]
                dkap = T.Cast(accum, H0_sh[i, d])
                dkb_val = T.Cast(accum, Y0_sh[i, d])
                G_sh[i, d] = dks_e * kv
                F1[i, d] = -dks_e * kv + qv * F1[i, d] + (kv * bi) * dkb_val - kv * dkap
                F0[i, d] = dks_e + dkap + dkb_val * bi  # F0 = FINAL dK1_pre!
            T.sync_threads()

            # 4-wide ILP ks_acc1 + 4-wide ILP reverse suffix sum in swizzled G_sh -> single-pass dDecay_out[64:128]!
            a0 = 0.0
            a1 = 0.0
            a2 = 0.0
            a3 = 0.0
            for step in T.serial(8):
                r_k = row_top - step * 4
                a0 = a0 + G_sh[r_k, d_cs]
                a1 = a1 + G_sh[r_k - 1, d_cs]
                a2 = a2 + G_sh[r_k - 2, d_cs]
                a3 = a3 + G_sh[r_k - 3, d_cs]
            aux_rw[4 + h_cs, d_cs] = (a0 + a1) + (a2 + a3)
            T.sync_threads()
            for i, d in T.Parallel(64, 64):
                G_sh[i, d] = F1[i, d]  # F1 NOW FREE!
            T.sync_threads()
            suf_acc = 0.0
            for step in T.serial(8):
                r_s = row_top - step * 4
                a0 = G_sh[r_s, d_cs]
                a1 = G_sh[r_s - 1, d_cs]
                a2 = G_sh[r_s - 2, d_cs]
                a3 = G_sh[r_s - 3, d_cs]
                a0 = suf_acc + a0
                a1 = a0 + a1
                a2 = a1 + a2
                a3 = a2 + a3
                G_sh[r_s, d_cs] = a0
                G_sh[r_s - 1, d_cs] = a1
                G_sh[r_s - 2, d_cs] = a2
                G_sh[r_s - 3, d_cs] = a3
                suf_acc = a3
            aux_rw[6 + h_cs, d_cs] = suf_acc
            T.sync_threads()
            if l_aligned:
                for i, d in T.Parallel(64, 64):
                    add_i = aux_ro[6, d] + aux_rw[4, d] + aux_rw[5, d] + T.if_then_else(i < 32, aux_rw[7, d], 0.0)
                    dDecay_out[bx, hx, t_base + i, 64 + d] = G_sh[i, d] + add_i
            else:
                for i, d in T.Parallel(64, 64):
                    t = t_base + i
                    if t < L:
                        is_live = aux_i32_sh[1, i] != 0
                        add_i = aux_ro[6, d] + aux_rw[4, d] + aux_rw[5, d] + T.if_then_else(i < 32, aux_rw[7, d], 0.0)
                        dDecay_out[bx, hx, t, 64 + d] = T.if_then_else(is_live, G_sh[i, d] + add_i, 0.0)

            # ==================================================================
            # EPILOGUE: dK_out ONLY via resident P0_sh/P1_sh (F0=dK1_pre, F2=dK0_pre, F1=FREE!) -> pure uint4!
            # ==================================================================
            if use_qk_l2norm:
                for i, d in T.Parallel(64, 64):
                    F1[i, d] = F0[i, d] * T.Cast(accum, P1_sh[i, d])
                T.reduce_sum(F1, row_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    aux_rw[3, i] = row_f[i]  # dot_k1!
                T.sync_threads()

                if ts == bf:
                    for i, d in T.Parallel(64, 64):
                        dot_k = aux_rw[2, i] + aux_rw[3, i]
                        kn1 = T.Cast(accum, P1_sh[i, d])
                        kn0 = T.Cast(accum, P0_sh[i, d])
                        dk1v = aux_ro[2, i] * (F0[i, d] - kn1 * dot_k)
                        dk0v = aux_ro[2, i] * (F2[i, d] - kn0 * dot_k)
                        if not l_aligned:
                            is_live = aux_i32_sh[1, i] != 0
                            dk1v = T.if_then_else(is_live, dk1v, 0.0)
                            dk0v = T.if_then_else(is_live, dk0v, 0.0)
                        Y0_sh[i, d] = T.Cast(bf, dk1v)
                        Z0_sh[i, d] = T.Cast(bf, dk0v)
                    T.sync_threads()
                    if l_aligned:
                        for i, d in T.Parallel(64, 64):
                            dK_out[bx, hx, t_base + i, 64 + d] = Y0_sh[i, d]
                            dK_out[bx, hx, t_base + i, d] = Z0_sh[i, d]
                    else:
                        for i, d in T.Parallel(64, 64):
                            t = t_base + i
                            if t < L:
                                dK_out[bx, hx, t, 64 + d] = Y0_sh[i, d]
                                dK_out[bx, hx, t, d] = Z0_sh[i, d]
                else:
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        dot_k = aux_rw[2, i] + aux_rw[3, i]
                        kn1 = T.Cast(accum, P1_sh[i, d])
                        dk1v = aux_ro[2, i] * (F0[i, d] - kn1 * dot_k)
                        if not l_aligned:
                            dk1v = T.if_then_else(aux_i32_sh[1, i] != 0, dk1v, 0.0)
                        G_sh[i, d] = dk1v
                    T.sync_threads()
                    if l_aligned:
                        for i, d in T.Parallel(64, 64):
                            dK_out[bx, hx, t_base + i, 64 + d] = T.Cast(ts, G_sh[i, d])
                    else:
                        for i, d in T.Parallel(64, 64):
                            t = t_base + i
                            if t < L:
                                dK_out[bx, hx, t, 64 + d] = T.Cast(ts, G_sh[i, d])
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        dot_k = aux_rw[2, i] + aux_rw[3, i]
                        kn0 = T.Cast(accum, P0_sh[i, d])
                        dk0v = aux_ro[2, i] * (F2[i, d] - kn0 * dot_k)
                        if not l_aligned:
                            dk0v = T.if_then_else(aux_i32_sh[1, i] != 0, dk0v, 0.0)
                        G_sh[i, d] = dk0v
                    T.sync_threads()
                    if l_aligned:
                        for i, d in T.Parallel(64, 64):
                            dK_out[bx, hx, t_base + i, d] = T.Cast(ts, G_sh[i, d])
                    else:
                        for i, d in T.Parallel(64, 64):
                            t = t_base + i
                            if t < L:
                                dK_out[bx, hx, t, d] = T.Cast(ts, G_sh[i, d])
            else:
                if ts == bf:
                    for i, d in T.Parallel(64, 64):
                        dk1v = F0[i, d]
                        if not l_aligned:
                            dk1v = T.if_then_else(aux_i32_sh[1, i] != 0, dk1v, 0.0)
                        Y0_sh[i, d] = T.Cast(bf, dk1v)
                    T.sync_threads()
                    if l_aligned:
                        for i, d in T.Parallel(64, 64):
                            dK_out[bx, hx, t_base + i, 64 + d] = Y0_sh[i, d]
                    else:
                        for i, d in T.Parallel(64, 64):
                            t = t_base + i
                            if t < L:
                                dK_out[bx, hx, t, 64 + d] = Y0_sh[i, d]
                else:
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        dk1v = F0[i, d]
                        if not l_aligned:
                            dk1v = T.if_then_else(aux_i32_sh[1, i] != 0, dk1v, 0.0)
                        G_sh[i, d] = dk1v
                    T.sync_threads()
                    if l_aligned:
                        for i, d in T.Parallel(64, 64):
                            dK_out[bx, hx, t_base + i, 64 + d] = T.Cast(ts, G_sh[i, d])
                    else:
                        for i, d in T.Parallel(64, 64):
                            t = t_base + i
                            if t < L:
                                dK_out[bx, hx, t, 64 + d] = T.Cast(ts, G_sh[i, d])

    return kda_chunk_bwd_fused_128_sm100_tmem


def make_kda_chunk_bwd_dyadic_fixup_128_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    use_seg: bool,
    use_qk_l2norm: bool = True,
    dtype="bfloat16",
    inter_dtype="bfloat16",
    threads: int = 128,
):
    """Persistent <=148-CTA Blackwell SM100 exact-FP32 fixup for rare ``span > 100.0`` fused-backward chunks.

    Exits in ~4-5 microseconds when all ``NeedsFix == 0``; for flagged chunks, computes the
    unconditionally overflow-free exact FP32 intra-chunk contractions via compact direct loops
    (~10s compile vs 117s unrolled dyadic!) and overwrites ``dQ_out, dK_out, dBeta_out, dDecay_out`` in place.
    """
    ts = _dtype_str(dtype)
    bf = "bfloat16"
    accum = "float32"
    inter_ts = _dtype_str(inter_dtype) if inter_dtype is not None else bf
    log2e = _LOG2E
    B, H, L, Kd, Vd = int(batch), int(num_heads), int(seq_len), int(k_dim), int(v_dim)
    BT = int(block_t)
    eff_threads = int(threads)
    NC = (L + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Kd
    total_chunks = B * H * NC
    num_ctas = min(total_chunks, 148)
    steps_per_cta = (total_chunks + num_ctas - 1) // num_ctas
    scan_passes = (steps_per_cta + eff_threads - 1) // eff_threads
    l_aligned = (not use_seg) and ((L % BT) == 0)
    scale = 1.0 / math.sqrt(Kd)
    inv_scale = math.sqrt(Kd)
    lr_shape = (B, S_pad) if use_seg else (B, H, S_pad, Kd)
    lr_dtype = "int32" if use_seg else inter_ts

    @T.prim_func
    def kda_chunk_bwd_dyadic_fixup_128_sm100_tmem(
        V: T.Tensor((B, H, L, Vd), ts),
        Beta: T.Tensor((B, H, L), accum),
        Q_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        K_hat: T.Tensor((B, H, S_pad, Kd), inter_ts),
        Q_inv: T.Tensor((B, H, S_pad), accum),
        K_inv: T.Tensor((B, H, S_pad), accum),
        G_cs: T.Tensor((B, H, S_pad, Kd), accum),
        T_mat: T.Tensor((B, H, S_pad, BT), inter_ts),
        PrevH: T.Tensor((B, H, H_pad, Vd), inter_ts),
        dH_all: T.Tensor((B, H, H_pad, Vd), inter_ts),
        V_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
        dV_new_all: T.Tensor((B, H, S_pad, Vd), inter_ts),
        dO: T.Tensor((B, H, L, Vd), inter_ts),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        Valid: T.Tensor(lr_shape, lr_dtype),
        NeedsFix: T.Tensor((B, H, NC), "int32"),
        dQ_in: T.Tensor((B, H, L, Kd), ts),
        dK_in: T.Tensor((B, H, L, Kd), ts),
        dBeta_in: T.Tensor((B, H, L), accum),
        dDecay_in: T.Tensor((B, H, L, Kd), accum),
        dQ_out: T.Tensor((B, H, L, Kd), ts),
        dK_out: T.Tensor((B, H, L, Kd), ts),
        dBeta_out: T.Tensor((B, H, L), accum),
        dDecay_out: T.Tensor((B, H, L, Kd), accum),
    ):
        with T.Kernel(num_ctas, threads=eff_threads) as cta_id:
            tid = T.get_thread_binding(0)

            # flag_sh is exact 1024B so every subsequent 2D SMEM tile lands at base % 1024 == 0!
            flag_sh = T.alloc_shared((256,), "int32")
            T_sh = T.alloc_shared((64, 64), bf)
            C_sh = T.alloc_shared((64, 64), bf)
            X0_sh = T.alloc_shared((64, 64), bf)
            X1_sh = T.alloc_shared((64, 64), bf)
            Y0_sh = T.alloc_shared((64, 64), bf)
            Y1_sh = T.alloc_shared((64, 64), bf)
            Z0_sh = T.alloc_shared((64, 64), bf)
            Z1_sh = T.alloc_shared((64, 64), bf)
            G_sh = T.alloc_shared((64, 64), accum)
            S_sh = T.alloc_shared((64, 64), accum)

            aux_f32_sh = T.alloc_shared((12, 64), accum)
            if not l_aligned:
                aux_i32_sh = T.alloc_shared((4, 64), "int32")

            T0_tmem = T.alloc_tmem((64, 64), accum)
            T1_tmem = T.alloc_tmem((64, 64), accum)
            T2_tmem = T.alloc_tmem((64, 64), accum)
            T3_tmem = T.alloc_tmem((64, 64), accum)
            mbar_t0a = T.alloc_barrier(1)
            mbar_t0b = T.alloc_barrier(1)
            mbar_t1a = T.alloc_barrier(1)
            mbar_t1b = T.alloc_barrier(1)
            mbar_t2a = T.alloc_barrier(1)
            mbar_t2b = T.alloc_barrier(1)
            mbar_t3a = T.alloc_barrier(1)
            mbar_t3b = T.alloc_barrier(1)
            p_t0a = T.alloc_var("int32")
            p_t0a = 0
            p_t0b = T.alloc_var("int32")
            p_t0b = 0
            p_t1a = T.alloc_var("int32")
            p_t1a = 0
            p_t1b = T.alloc_var("int32")
            p_t1b = 0
            p_t2a = T.alloc_var("int32")
            p_t2a = 0
            p_t2b = T.alloc_var("int32")
            p_t2b = 0
            p_t3a = T.alloc_var("int32")
            p_t3a = 0
            p_t3b = T.alloc_var("int32")
            p_t3b = 0

            F0 = T.alloc_fragment((64, 64), accum)
            F1 = T.alloc_fragment((64, 64), accum)
            F2 = T.alloc_fragment((64, 64), accum)
            F3 = T.alloc_fragment((64, 64), accum)
            Red_f = T.alloc_fragment((64, 64), accum)
            row_f = T.alloc_fragment((64,), accum)

            local_any = T.alloc_var("int32")
            cta_any = T.alloc_var("int32")
            suf_acc = T.alloc_var(accum)
            ks_acc = T.alloc_var(accum)
            s_v0 = T.alloc_var(accum)
            s_v1 = T.alloc_var(accum)
            dq_v = T.alloc_var(accum)
            dkb_v = T.alloc_var(accum)
            dkap_v = T.alloc_var(accum)
            loc_dq = T.alloc_local((32,), accum)
            loc_dkb = T.alloc_local((32,), accum)
            loc_dkap = T.alloc_local((32,), accum)

            d_cs = tid % 64
            h_cs = tid // 64

            # Fast L2-resident flag scan: exits immediately when all NeedsFix == 0 (~4-5 us).
            local_any = 0
            for p_scan in T.serial(scan_passes):
                step_s = p_scan * eff_threads + tid
                if step_s < steps_per_cta:
                    idx_s = cta_id + step_s * num_ctas
                    if idx_s < total_chunks:
                        bx_s = idx_s // (H * NC)
                        rem_s = idx_s % (H * NC)
                        hx_s = rem_s // NC
                        cx_s = rem_s % NC
                        local_any = local_any | NeedsFix[bx_s, hx_s, cx_s]
            flag_sh[tid] = local_any
            T.sync_threads()
            cta_any = 0
            for k_scan in T.serial(eff_threads):
                cta_any = cta_any | flag_sh[k_scan]
            has_work = T.if_then_else(cta_any != 0, 1, 0)

            for _do in T.serial(has_work):
                for step in T.serial(steps_per_cta):
                    idx = cta_id + step * num_ctas
                    idx_c = T.min(idx, total_chunks - 1)
                    bx = idx_c // (H * NC)
                    rem = idx_c % (H * NC)
                    hx = rem // NC
                    cx = rem % NC
                    do_chunk = T.if_then_else((idx < total_chunks) & (NeedsFix[bx, hx, cx] != 0), 1, 0)
                    for _run in T.serial(do_chunk):
                        t_base = cx * BT
                        h_base = cx * Kd

                        # Prologue (touches all 10 2D SMEM tiles strictly before first T.reduce_sum!)
                        if tid < 64:
                            t = t_base + tid
                            if use_seg:
                                aux_i32_sh[0, tid] = LocalRun[bx, t]
                                live_i = Valid[bx, t]
                                aux_i32_sh[1, tid] = live_i
                                aux_f32_sh[0, tid] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
                            elif l_aligned:
                                aux_f32_sh[0, tid] = Beta[bx, hx, t]
                            else:
                                aux_i32_sh[0, tid] = 0
                                live_i = T.if_then_else(t < L, 1, 0)
                                aux_i32_sh[1, tid] = live_i
                                aux_f32_sh[0, tid] = T.if_then_else(live_i != 0, Beta[bx, hx, T.min(t, L - 1)], 0.0)
                            if use_qk_l2norm:
                                aux_f32_sh[1, tid] = Q_inv[bx, hx, t]
                                aux_f32_sh[2, tid] = K_inv[bx, hx, t]
                            else:
                                aux_f32_sh[1, tid] = 1.0
                                aux_f32_sh[2, tid] = 1.0
                        for i, d in T.Parallel(64, 64):
                            T_sh[i, d] = T_mat[bx, hx, t_base + i, d]
                            X0_sh[i, d] = dV_new_all[bx, hx, t_base + i, d]
                            X1_sh[i, d] = dV_new_all[bx, hx, t_base + i, 64 + d]
                            G_sh[i, d] = G_cs[bx, hx, t_base + i, d]
                            S_sh[i, d] = G_cs[bx, hx, t_base + i, 64 + d]
                        if l_aligned:
                            for i, d in T.Parallel(64, 64):
                                Y0_sh[i, d] = T.Cast(bf, V[bx, hx, t_base + i, d])
                                Y1_sh[i, d] = T.Cast(bf, V[bx, hx, t_base + i, 64 + d])
                                C_sh[i, d] = dO[bx, hx, t_base + i, d]
                        else:
                            T.sync_threads()
                            for i, d in T.Parallel(64, 64):
                                t = t_base + i
                                tc = T.min(t, L - 1)
                                is_live = aux_i32_sh[1, i] != 0
                                Y0_sh[i, d] = T.if_then_else(is_live, T.Cast(bf, V[bx, hx, tc, d]), T.Cast(bf, 0.0))
                                Y1_sh[i, d] = T.if_then_else(is_live, T.Cast(bf, V[bx, hx, tc, 64 + d]), T.Cast(bf, 0.0))
                                C_sh[i, d] = T.if_then_else(t < L, dO[bx, hx, tc, d], T.Cast(bf, 0.0))
                        T.sync_threads()

                        # Wave 1: dV_beta = T_mat^T @ dV_new -> dBeta_v + V_beta
                        T.tcgen05_gemm(T_sh, X0_sh, T0_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t0a[0])
                        T.tcgen05_gemm(T_sh, X1_sh, T1_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t1a[0])
                        T.mbarrier_wait_parity(mbar_t0a[0], p_t0a)
                        p_t0a = p_t0a ^ 1
                        T.mbarrier_wait_parity(mbar_t1a[0], p_t1a)
                        p_t1a = p_t1a ^ 1
                        T.sync_threads()
                        T.copy(T0_tmem, F0)
                        T.copy(T1_tmem, F1)
                        for i, d in T.Parallel(64, 64):
                            v0 = T.Cast(accum, Y0_sh[i, d])
                            v1 = T.Cast(accum, Y1_sh[i, d])
                            bi = aux_f32_sh[0, i]
                            Red_f[i, d] = F0[i, d] * v0 + F1[i, d] * v1
                            Z0_sh[i, d] = T.Cast(bf, v0 * bi)
                            Z1_sh[i, d] = T.Cast(bf, v1 * bi)
                        T.reduce_sum(Red_f, row_f, dim=1, clear=True)
                        for i in T.Parallel(64):
                            aux_f32_sh[5, i] = row_f[i]
                        T.sync_threads()

                        # Wave 2: dT_v = dV_new @ V_beta^T -> T3 -> F2!
                        T.tcgen05_gemm(X0_sh, Z0_sh, T3_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t3a[0])
                        T.tcgen05_gemm(X1_sh, Z1_sh, T3_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t3b[0])
                        T.mbarrier_wait_parity(mbar_t3a[0], p_t3a)
                        p_t3a = p_t3a ^ 1
                        T.mbarrier_wait_parity(mbar_t3b[0], p_t3b)
                        p_t3b = p_t3b ^ 1
                        T.sync_threads()
                        T.copy(T3_tmem, F2)

                        if use_seg:
                            for i, d in T.Parallel(64, 64):
                                use_st = aux_i32_sh[0, i] == 0
                                F0[i, d] = T.if_then_else(use_st, T.Cast(accum, X0_sh[i, d]), 0.0)
                                F1[i, d] = T.if_then_else(use_st, T.Cast(accum, X1_sh[i, d]), 0.0)
                                Y0_sh[i, d] = T.if_then_else(use_st, C_sh[i, d], T.Cast(bf, 0.0))
                            T.sync_threads()
                            for i, d in T.Parallel(64, 64):
                                X0_sh[i, d] = T.Cast(bf, F0[i, d])
                                X1_sh[i, d] = T.Cast(bf, F1[i, d])
                            for i, d in T.Parallel(64, 64):
                                t = t_base + i
                                use_st = (t < L) & (aux_i32_sh[0, i] == 0)
                                Y1_sh[i, d] = T.if_then_else(
                                    use_st, dO[bx, hx, T.min(t, L - 1), 64 + d], T.Cast(bf, 0.0)
                                )
                        else:
                            for i, d in T.Parallel(64, 64):
                                Y0_sh[i, d] = C_sh[i, d]
                            if l_aligned:
                                for i, d in T.Parallel(64, 64):
                                    Y1_sh[i, d] = dO[bx, hx, t_base + i, 64 + d]
                            else:
                                for i, d in T.Parallel(64, 64):
                                    t = t_base + i
                                    Y1_sh[i, d] = T.if_then_else(
                                        t < L, dO[bx, hx, T.min(t, L - 1), 64 + d], T.Cast(bf, 0.0)
                                    )
                        for i, d in T.Parallel(64, 64):
                            Z0_sh[i, d] = PrevH[bx, hx, h_base + i, d]
                            Z1_sh[i, d] = PrevH[bx, hx, h_base + i, 64 + d]
                        T.sync_threads()

                        # Wave 3: T0=d_qeg0, T2=-dW0 + d_gl_state[0:64]
                        T.tcgen05_gemm(Y0_sh, Z0_sh, T0_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t0a[0])
                        T.tcgen05_gemm(Y1_sh, Z1_sh, T0_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t0b[0])
                        T.tcgen05_gemm(X0_sh, Z0_sh, T2_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t2a[0])
                        T.tcgen05_gemm(X1_sh, Z1_sh, T2_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t2b[0])
                        for i, d in T.Parallel(64, 64):
                            C_sh[i, d] = dH_all[bx, hx, h_base + i, d]
                        T.mbarrier_wait_parity(mbar_t0a[0], p_t0a)
                        p_t0a = p_t0a ^ 1
                        T.mbarrier_wait_parity(mbar_t0b[0], p_t0b)
                        p_t0b = p_t0b ^ 1
                        T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
                        p_t2a = p_t2a ^ 1
                        T.mbarrier_wait_parity(mbar_t2b[0], p_t2b)
                        p_t2b = p_t2b ^ 1
                        T.sync_threads()

                        for d, j in T.Parallel(64, 64):
                            dhv0 = T.Cast(accum, C_sh[d, j])
                            if use_seg:
                                dhv0 = T.if_then_else(aux_i32_sh[0, 63] == 0, dhv0, 0.0)
                            Red_f[d, j] = T.Cast(accum, Z0_sh[d, j]) * dhv0
                        T.sync_threads()
                        for d, j in T.Parallel(64, 64):
                            C_sh[d, j] = dH_all[bx, hx, h_base + d, 64 + j]
                        T.sync_threads()
                        for d, j in T.Parallel(64, 64):
                            dhv1 = T.Cast(accum, C_sh[d, j])
                            if use_seg:
                                dhv1 = T.if_then_else(aux_i32_sh[0, 63] == 0, dhv1, 0.0)
                            Red_f[d, j] = Red_f[d, j] + T.Cast(accum, Z1_sh[d, j]) * dhv1
                        T.reduce_sum(Red_f, row_f, dim=1, clear=True)
                        for d in T.Parallel(64):
                            aux_f32_sh[9, d] = row_f[d] * T.exp2(T.min(G_sh[63, d], 0.0) * log2e)
                        T.sync_threads()

                        for i, d in T.Parallel(64, 64):
                            Z0_sh[i, d] = PrevH[bx, hx, h_base + 64 + i, d]
                            Z1_sh[i, d] = PrevH[bx, hx, h_base + 64 + i, 64 + d]
                            C_sh[i, d] = dH_all[bx, hx, h_base + 64 + i, d]
                        T.sync_threads()

                        # Wave 4: T1=d_qeg1, T3=-dW1 + d_gl_state[64:128]
                        T.tcgen05_gemm(Y0_sh, Z0_sh, T1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t1a[0])
                        T.tcgen05_gemm(Y1_sh, Z1_sh, T1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t1b[0])
                        T.tcgen05_gemm(X0_sh, Z0_sh, T3_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t3a[0])
                        T.tcgen05_gemm(X1_sh, Z1_sh, T3_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t3b[0])
                        T.mbarrier_wait_parity(mbar_t1a[0], p_t1a)
                        p_t1a = p_t1a ^ 1
                        T.mbarrier_wait_parity(mbar_t1b[0], p_t1b)
                        p_t1b = p_t1b ^ 1
                        T.mbarrier_wait_parity(mbar_t3a[0], p_t3a)
                        p_t3a = p_t3a ^ 1
                        T.mbarrier_wait_parity(mbar_t3b[0], p_t3b)
                        p_t3b = p_t3b ^ 1
                        T.sync_threads()

                        for d, j in T.Parallel(64, 64):
                            dhv0 = T.Cast(accum, C_sh[d, j])
                            if use_seg:
                                dhv0 = T.if_then_else(aux_i32_sh[0, 63] == 0, dhv0, 0.0)
                            Red_f[d, j] = T.Cast(accum, Z0_sh[d, j]) * dhv0
                        T.sync_threads()
                        for d, j in T.Parallel(64, 64):
                            C_sh[d, j] = dH_all[bx, hx, h_base + 64 + d, 64 + j]
                        T.sync_threads()
                        for d, j in T.Parallel(64, 64):
                            dhv1 = T.Cast(accum, C_sh[d, j])
                            if use_seg:
                                dhv1 = T.if_then_else(aux_i32_sh[0, 63] == 0, dhv1, 0.0)
                            Red_f[d, j] = Red_f[d, j] + T.Cast(accum, Z1_sh[d, j]) * dhv1
                        T.reduce_sum(Red_f, row_f, dim=1, clear=True)
                        for d in T.Parallel(64):
                            aux_f32_sh[10, d] = row_f[d] * T.exp2(T.min(S_sh[63, d], 0.0) * log2e)
                        T.sync_threads()

                        # Waves 5-8: dW, d_aqk -> C_sh, dT, d_pair -> T_sh, d_kbeg0 -> F3, d_kbeg1 -> X1_sh
                        T.copy(T2_tmem, F0)
                        T.copy(T3_tmem, F1)
                        for i, d in T.Parallel(64, 64):
                            X0_sh[i, d] = T.Cast(bf, -F0[i, d])
                            X1_sh[i, d] = T.Cast(bf, -F1[i, d])
                            Z0_sh[i, d] = V_new_all[bx, hx, t_base + i, d]
                            Z1_sh[i, d] = V_new_all[bx, hx, t_base + i, 64 + d]
                        if use_seg:
                            for i, d in T.Parallel(64, 64):
                                t = t_base + i
                                tc = T.min(t, L - 1)
                                Y0_sh[i, d] = T.if_then_else(t < L, dO[bx, hx, tc, d], T.Cast(bf, 0.0))
                                Y1_sh[i, d] = T.if_then_else(t < L, dO[bx, hx, tc, 64 + d], T.Cast(bf, 0.0))
                        T.sync_threads()

                        T.tcgen05_gemm(Y0_sh, Z0_sh, T2_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t2a[0])
                        T.tcgen05_gemm(Y1_sh, Z1_sh, T2_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t2b[0])
                        T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
                        p_t2a = p_t2a ^ 1
                        T.mbarrier_wait_parity(mbar_t2b[0], p_t2b)
                        p_t2b = p_t2b ^ 1
                        T.sync_threads()
                        T.copy(T2_tmem, F0)
                        for i, j in T.Parallel(64, 64):
                            valid_pair = i >= j
                            if use_seg:
                                valid_pair = valid_pair & (aux_i32_sh[0, i] == aux_i32_sh[0, j])
                            C_sh[i, j] = T.Cast(bf, T.if_then_else(valid_pair, F0[i, j], 0.0))
                        for i, d in T.Parallel(64, 64):
                            bi = aux_f32_sh[0, i]
                            Y0_sh[i, d] = T.Cast(
                                bf,
                                T.Cast(accum, K_hat[bx, hx, t_base + i, d])
                                * bi
                                * T.exp2(T.min(G_sh[i, d], 0.0) * log2e),
                            )
                            Y1_sh[i, d] = T.Cast(
                                bf,
                                T.Cast(accum, K_hat[bx, hx, t_base + i, 64 + d])
                                * bi
                                * T.exp2(T.min(S_sh[i, d], 0.0) * log2e),
                            )
                        T.sync_threads()

                        T.tcgen05_gemm(X0_sh, Y0_sh, T2_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t2a[0])
                        T.tcgen05_gemm(X1_sh, Y1_sh, T2_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t2b[0])
                        T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
                        p_t2a = p_t2a ^ 1
                        T.mbarrier_wait_parity(mbar_t2b[0], p_t2b)
                        p_t2b = p_t2b ^ 1
                        T.sync_threads()
                        T.copy(T2_tmem, F0)
                        for i, j in T.Parallel(64, 64):
                            Y0_sh[i, j] = T.Cast(bf, F0[i, j] + F2[i, j])
                        T.sync_threads()

                        T.tcgen05_gemm(T_sh, Y0_sh, T2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t2a[0])
                        T.tcgen05_gemm(T_sh, X0_sh, T3_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t3a[0])
                        T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
                        p_t2a = p_t2a ^ 1
                        T.mbarrier_wait_parity(mbar_t3a[0], p_t3a)
                        p_t3a = p_t3a ^ 1
                        T.sync_threads()
                        T.copy(T2_tmem, F0)
                        T.copy(T3_tmem, F3)
                        for i, j in T.Parallel(64, 64):
                            Y0_sh[i, j] = T.Cast(bf, -F0[i, j])
                        T.sync_threads()

                        T.tcgen05_gemm(Y0_sh, T_sh, T2_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t2a[0])
                        T.tcgen05_gemm(T_sh, X1_sh, T3_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t3a[0])
                        T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
                        p_t2a = p_t2a ^ 1
                        T.mbarrier_wait_parity(mbar_t3a[0], p_t3a)
                        p_t3a = p_t3a ^ 1
                        T.sync_threads()
                        T.copy(T2_tmem, F0)
                        T.copy(T3_tmem, F1)
                        for i, j in T.Parallel(64, 64):
                            valid_pair = i > j
                            if use_seg:
                                valid_pair = valid_pair & (aux_i32_sh[0, i] == aux_i32_sh[0, j])
                            T_sh[i, j] = T.Cast(bf, T.if_then_else(valid_pair, F0[i, j], 0.0))
                            X1_sh[i, j] = T.Cast(bf, F1[i, j])

                        # ======================================================
                        # PHASE B (kb = 0): compact exact FP32 direct intra-chunk loop (~10s compile!)
                        # ======================================================
                        for i, d in T.Parallel(64, 64):
                            Y0_sh[i, d] = dH_all[bx, hx, h_base + i, d]
                            Y1_sh[i, d] = dH_all[bx, hx, h_base + i, 64 + d]
                            X0_sh[i, d] = K_hat[bx, hx, t_base + i, d]
                        T.sync_threads()
                        T.tcgen05_gemm(Z0_sh, Y0_sh, T2_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t2a[0])
                        T.tcgen05_gemm(Z1_sh, Y1_sh, T2_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t2b[0])
                        T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
                        p_t2a = p_t2a ^ 1
                        T.mbarrier_wait_parity(mbar_t2b[0], p_t2b)
                        p_t2b = p_t2b ^ 1
                        T.sync_threads()
                        T.copy(T0_tmem, F0)
                        T.copy(T2_tmem, F1)
                        for i, d in T.Parallel(64, 64):
                            Y0_sh[i, d] = Q_hat[bx, hx, t_base + i, d]
                        T.sync_threads()

                        # Branchless scalar tid-indexed exact FP32 intra-chunk sums (0 Z3/T.Parallel hazards!)
                        for ri in T.serial(32):
                            i_fx = h_cs * 32 + ri
                            dq_v = 0.0
                            dkb_v = 0.0
                            dkap_v = 0.0
                            gi = G_sh[i_fx, d_cs]
                            for j in T.serial(64):
                                gj = G_sh[j, d_cs]
                                e_ij = T.exp2(T.min(gi - gj, 0.0) * log2e)
                                ke = T.Cast(accum, X0_sh[j, d_cs]) * e_ij
                                dq_v = dq_v + T.Cast(accum, C_sh[i_fx, j]) * ke
                                dkb_v = dkb_v + T.Cast(accum, T_sh[i_fx, j]) * ke
                                e_ji = T.exp2(T.min(gj - gi, 0.0) * log2e)
                                dkap_v = (
                                    dkap_v
                                    + (
                                        T.Cast(accum, C_sh[j, i_fx]) * T.Cast(accum, Y0_sh[j, d_cs])
                                        + T.Cast(accum, T_sh[j, i_fx]) * T.Cast(accum, X0_sh[j, d_cs]) * aux_f32_sh[0, j]
                                    )
                                    * e_ji
                                )
                            loc_dq[ri] = dq_v
                            loc_dkb[ri] = dkb_v
                            loc_dkap[ri] = dkap_v
                        for ri in T.serial(32):
                            S_sh[h_cs * 32 + ri, d_cs] = loc_dq[ri]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            eg = T.exp2(T.min(G_sh[i, d], 0.0) * log2e)
                            F0[i, d] = F0[i, d] * eg + S_sh[i, d]
                        T.sync_threads()
                        for ri in T.serial(32):
                            S_sh[h_cs * 32 + ri, d_cs] = loc_dkb[ri]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            eg = T.exp2(T.min(G_sh[i, d], 0.0) * log2e)
                            F3[i, d] = F3[i, d] * eg + S_sh[i, d]
                        T.sync_threads()
                        for ri in T.serial(32):
                            S_sh[h_cs * 32 + ri, d_cs] = loc_dkap[ri]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            F2[i, d] = S_sh[i, d]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            Red_f[i, d] = T.exp2(T.min(G_sh[63, d] - G_sh[i, d], 0.0) * log2e)
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            G_sh[i, d] = Red_f[i, d]
                        T.sync_threads()

                        # kb=0 Step 4
                        for i, d in T.Parallel(64, 64):
                            Red_f[i, d] = F3[i, d] * T.Cast(accum, X0_sh[i, d])
                        T.reduce_sum(Red_f, row_f, dim=1, clear=True)
                        for i in T.Parallel(64):
                            aux_f32_sh[11, i] = row_f[i]
                        T.sync_threads()
                        s_v0 = aux_f32_sh[5, d_cs] + aux_f32_sh[11, d_cs]
                        T.sync_threads()
                        if tid < 64:
                            aux_f32_sh[5, tid] = s_v0
                        T.sync_threads()

                        for i, d in T.Parallel(64, 64):
                            kv = T.Cast(accum, X0_sh[i, d])
                            qv = T.Cast(accum, Y0_sh[i, d])
                            bi = aux_f32_sh[0, i]
                            if use_seg:
                                dks_e = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], F1[i, d], 0.0) * G_sh[i, d]
                            else:
                                dks_e = F1[i, d] * G_sh[i, d]
                            dq_tot = F0[i, d]
                            dkb_val = F3[i, d]
                            dkap = F2[i, d]
                            F0[i, d] = dq_tot * scale
                            F1[i, d] = dks_e + dkap + dkb_val * bi
                            S_sh[i, d] = -dks_e * kv + qv * dq_tot + (kv * bi) * dkb_val - kv * dkap
                            Red_f[i, d] = dks_e * kv
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            G_sh[i, d] = Red_f[i, d]
                        T.sync_threads()

                        row_top_0 = h_cs * 32 + 31
                        suf_acc = 0.0
                        ks_acc = 0.0
                        for st_s in T.serial(32):
                            row = row_top_0 - st_s
                            suf_acc = suf_acc + S_sh[row, d_cs]
                            S_sh[row, d_cs] = suf_acc
                            ks_acc = ks_acc + G_sh[row, d_cs]
                        T.sync_threads()
                        G_sh[h_cs, d_cs] = ks_acc
                        aux_f32_sh[6 + h_cs, d_cs] = suf_acc
                        T.sync_threads()
                        add_cs_0 = (
                            aux_f32_sh[9, d_cs]
                            + G_sh[0, d_cs]
                            + G_sh[1, d_cs]
                            + T.if_then_else(h_cs == 0, aux_f32_sh[7, d_cs], 0.0)
                        )
                        row_base_0 = h_cs * 32
                        for i_cs in T.serial(32):
                            row_cs = row_base_0 + i_cs
                            S_sh[row_cs, d_cs] = S_sh[row_cs, d_cs] + add_cs_0
                        T.sync_threads()
                        if l_aligned:
                            for i, d in T.Parallel(64, 64):
                                dDecay_out[bx, hx, t_base + i, d] = S_sh[i, d]
                        else:
                            for i, d in T.Parallel(64, 64):
                                t = t_base + i
                                if t < L:
                                    is_live = aux_i32_sh[1, i] != 0
                                    dDecay_out[bx, hx, t, d] = T.if_then_else(is_live, S_sh[i, d], 0.0)
                        T.sync_threads()

                        if use_qk_l2norm:
                            for i, d in T.Parallel(64, 64):
                                Red_f[i, d] = F0[i, d] * (T.Cast(accum, Y0_sh[i, d]) * inv_scale)
                            T.reduce_sum(Red_f, row_f, dim=1, clear=True)
                            for i in T.Parallel(64):
                                aux_f32_sh[3, i] = row_f[i]
                            for i, d in T.Parallel(64, 64):
                                Red_f[i, d] = F1[i, d] * T.Cast(accum, X0_sh[i, d])
                            T.reduce_sum(Red_f, row_f, dim=1, clear=True)
                            for i in T.Parallel(64):
                                aux_f32_sh[4, i] = row_f[i]
                            T.sync_threads()
                        else:
                            for i, d in T.Parallel(64, 64):
                                G_sh[i, d] = F0[i, d]
                                S_sh[i, d] = F1[i, d]
                            T.sync_threads()
                            if l_aligned:
                                for i, d in T.Parallel(64, 64):
                                    dQ_out[bx, hx, t_base + i, d] = T.Cast(ts, G_sh[i, d])
                                    dK_out[bx, hx, t_base + i, d] = T.Cast(ts, S_sh[i, d])
                            else:
                                for i, d in T.Parallel(64, 64):
                                    t = t_base + i
                                    if t < L:
                                        is_live = aux_i32_sh[1, i] != 0
                                        dQ_out[bx, hx, t, d] = T.Cast(ts, T.if_then_else(is_live, G_sh[i, d], 0.0))
                                        dK_out[bx, hx, t, d] = T.Cast(ts, T.if_then_else(is_live, S_sh[i, d], 0.0))
                            T.sync_threads()

                        # ======================================================
                        # PHASE B (kb = 1): compact exact FP32 direct intra-chunk loop!
                        # ======================================================
                        for i, d in T.Parallel(64, 64):
                            G_sh[i, d] = G_cs[bx, hx, t_base + i, 64 + d]
                            X0_sh[i, d] = K_hat[bx, hx, t_base + i, 64 + d]
                            Y0_sh[i, d] = dH_all[bx, hx, h_base + 64 + i, d]
                            Y1_sh[i, d] = dH_all[bx, hx, h_base + 64 + i, 64 + d]
                        T.sync_threads()
                        T.tcgen05_gemm(Z0_sh, Y0_sh, T3_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t3a[0])
                        T.tcgen05_gemm(Z1_sh, Y1_sh, T3_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t3b[0])
                        T.mbarrier_wait_parity(mbar_t3a[0], p_t3a)
                        p_t3a = p_t3a ^ 1
                        T.mbarrier_wait_parity(mbar_t3b[0], p_t3b)
                        p_t3b = p_t3b ^ 1
                        T.sync_threads()
                        T.copy(T1_tmem, F2)
                        for i, d in T.Parallel(64, 64):
                            Z0_sh[i, d] = Q_hat[bx, hx, t_base + i, 64 + d]
                        T.sync_threads()

                        # Branchless scalar tid-indexed exact FP32 intra-chunk sums (kb=1)!
                        for ri in T.serial(32):
                            i_fx = h_cs * 32 + ri
                            dq_v = 0.0
                            dkb_v = 0.0
                            dkap_v = 0.0
                            gi = G_sh[i_fx, d_cs]
                            for j in T.serial(64):
                                gj = G_sh[j, d_cs]
                                e_ij = T.exp2(T.min(gi - gj, 0.0) * log2e)
                                ke = T.Cast(accum, X0_sh[j, d_cs]) * e_ij
                                dq_v = dq_v + T.Cast(accum, C_sh[i_fx, j]) * ke
                                dkb_v = dkb_v + T.Cast(accum, T_sh[i_fx, j]) * ke
                                e_ji = T.exp2(T.min(gj - gi, 0.0) * log2e)
                                dkap_v = (
                                    dkap_v
                                    + (
                                        T.Cast(accum, C_sh[j, i_fx]) * T.Cast(accum, Z0_sh[j, d_cs])
                                        + T.Cast(accum, T_sh[j, i_fx]) * T.Cast(accum, X0_sh[j, d_cs]) * aux_f32_sh[0, j]
                                    )
                                    * e_ji
                                )
                            loc_dq[ri] = dq_v
                            loc_dkb[ri] = dkb_v
                            loc_dkap[ri] = dkap_v
                        for ri in T.serial(32):
                            S_sh[h_cs * 32 + ri, d_cs] = loc_dq[ri]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            eg = T.exp2(T.min(G_sh[i, d], 0.0) * log2e)
                            F2[i, d] = F2[i, d] * eg + S_sh[i, d]
                        T.sync_threads()
                        for ri in T.serial(32):
                            S_sh[h_cs * 32 + ri, d_cs] = loc_dkb[ri]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            eg = T.exp2(T.min(G_sh[i, d], 0.0) * log2e)
                            F3[i, d] = T.Cast(accum, X1_sh[i, d]) * eg + S_sh[i, d]
                        T.sync_threads()
                        for ri in T.serial(32):
                            S_sh[h_cs * 32 + ri, d_cs] = loc_dkap[ri]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            Red_f[i, d] = T.exp2(T.min(G_sh[63, d] - G_sh[i, d], 0.0) * log2e)
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            G_sh[i, d] = Red_f[i, d]
                        T.sync_threads()

                        # kb=1 Step 4 + Epilogue
                        for i, d in T.Parallel(64, 64):
                            Red_f[i, d] = F3[i, d] * T.Cast(accum, X0_sh[i, d])
                        T.reduce_sum(Red_f, row_f, dim=1, clear=True)
                        for i in T.Parallel(64):
                            aux_f32_sh[11, i] = row_f[i]
                        T.sync_threads()
                        if l_aligned:
                            s_v0 = aux_f32_sh[5, d_cs] + aux_f32_sh[11, d_cs]
                        else:
                            s_v0 = T.if_then_else(
                                aux_i32_sh[1, d_cs] != 0, aux_f32_sh[5, d_cs] + aux_f32_sh[11, d_cs], 0.0
                            )
                        T.sync_threads()
                        if tid < 64:
                            t = t_base + tid
                            if l_aligned:
                                dBeta_out[bx, hx, t] = s_v0
                            elif t < L:
                                dBeta_out[bx, hx, t] = s_v0
                        T.sync_threads()

                        T.copy(T3_tmem, Red_f)
                        for i, d in T.Parallel(64, 64):
                            if use_seg:
                                dks_e = (
                                    T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], Red_f[i, d], 0.0) * G_sh[i, d]
                                )
                            else:
                                dks_e = Red_f[i, d] * G_sh[i, d]
                            Red_f[i, d] = dks_e
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            G_sh[i, d] = Red_f[i, d] * T.Cast(accum, X0_sh[i, d])
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            kv = T.Cast(accum, X0_sh[i, d])
                            qv = T.Cast(accum, Z0_sh[i, d])
                            bi = aux_f32_sh[0, i]
                            dks_e = Red_f[i, d]
                            dq_tot = F2[i, d]
                            dkb_val = F3[i, d]
                            dkap = S_sh[i, d]
                            F2[i, d] = dq_tot * scale
                            F3[i, d] = dks_e + dkap + dkb_val * bi
                            Red_f[i, d] = -G_sh[i, d] + qv * dq_tot + (kv * bi) * dkb_val - kv * dkap
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            S_sh[i, d] = Red_f[i, d]
                        T.sync_threads()

                        row_top_1 = h_cs * 32 + 31
                        suf_acc = 0.0
                        ks_acc = 0.0
                        for st_s in T.serial(32):
                            row = row_top_1 - st_s
                            suf_acc = suf_acc + S_sh[row, d_cs]
                            S_sh[row, d_cs] = suf_acc
                            ks_acc = ks_acc + G_sh[row, d_cs]
                        T.sync_threads()
                        G_sh[h_cs, d_cs] = ks_acc
                        aux_f32_sh[6 + h_cs, d_cs] = suf_acc
                        T.sync_threads()
                        add_cs_1 = (
                            aux_f32_sh[10, d_cs]
                            + G_sh[0, d_cs]
                            + G_sh[1, d_cs]
                            + T.if_then_else(h_cs == 0, aux_f32_sh[7, d_cs], 0.0)
                        )
                        row_base_1 = h_cs * 32
                        for i_cs in T.serial(32):
                            row_cs = row_base_1 + i_cs
                            S_sh[row_cs, d_cs] = S_sh[row_cs, d_cs] + add_cs_1
                        T.sync_threads()
                        if l_aligned:
                            for i, d in T.Parallel(64, 64):
                                dDecay_out[bx, hx, t_base + i, 64 + d] = S_sh[i, d]
                        else:
                            for i, d in T.Parallel(64, 64):
                                t = t_base + i
                                if t < L:
                                    is_live = aux_i32_sh[1, i] != 0
                                    dDecay_out[bx, hx, t, 64 + d] = T.if_then_else(is_live, S_sh[i, d], 0.0)
                        T.sync_threads()

                        if use_qk_l2norm:
                            for i, d in T.Parallel(64, 64):
                                Red_f[i, d] = F2[i, d] * (T.Cast(accum, Z0_sh[i, d]) * inv_scale)
                            T.reduce_sum(Red_f, row_f, dim=1, clear=True)
                            for i in T.Parallel(64):
                                aux_f32_sh[11, i] = row_f[i]
                            T.sync_threads()
                            s_v0 = aux_f32_sh[3, d_cs] + aux_f32_sh[11, d_cs]
                            T.sync_threads()
                            if tid < 64:
                                aux_f32_sh[3, tid] = s_v0
                            T.sync_threads()

                            for i, d in T.Parallel(64, 64):
                                Red_f[i, d] = F3[i, d] * T.Cast(accum, X0_sh[i, d])
                            T.reduce_sum(Red_f, row_f, dim=1, clear=True)
                            for i in T.Parallel(64):
                                aux_f32_sh[11, i] = row_f[i]
                            T.sync_threads()
                            s_v1 = aux_f32_sh[4, d_cs] + aux_f32_sh[11, d_cs]
                            T.sync_threads()
                            if tid < 64:
                                aux_f32_sh[4, tid] = s_v1
                            T.sync_threads()

                            for i, d in T.Parallel(64, 64):
                                qn1 = T.Cast(accum, Z0_sh[i, d]) * inv_scale
                                kn1 = T.Cast(accum, X0_sh[i, d])
                                G_sh[i, d] = aux_f32_sh[1, i] * (F2[i, d] - qn1 * aux_f32_sh[3, i])
                                S_sh[i, d] = aux_f32_sh[2, i] * (F3[i, d] - kn1 * aux_f32_sh[4, i])
                            T.sync_threads()
                            if l_aligned:
                                for i, d in T.Parallel(64, 64):
                                    dQ_out[bx, hx, t_base + i, 64 + d] = T.Cast(ts, G_sh[i, d])
                                    dK_out[bx, hx, t_base + i, 64 + d] = T.Cast(ts, S_sh[i, d])
                            else:
                                for i, d in T.Parallel(64, 64):
                                    t = t_base + i
                                    if t < L:
                                        is_live = aux_i32_sh[1, i] != 0
                                        dQ_out[bx, hx, t, 64 + d] = T.Cast(ts, T.if_then_else(is_live, G_sh[i, d], 0.0))
                                        dK_out[bx, hx, t, 64 + d] = T.Cast(ts, T.if_then_else(is_live, S_sh[i, d], 0.0))
                            T.sync_threads()

                            for i, d in T.Parallel(64, 64):
                                Y0_sh[i, d] = Q_hat[bx, hx, t_base + i, d]
                                X0_sh[i, d] = K_hat[bx, hx, t_base + i, d]
                            T.sync_threads()
                            for i, d in T.Parallel(64, 64):
                                qn0 = T.Cast(accum, Y0_sh[i, d]) * inv_scale
                                kn0 = T.Cast(accum, X0_sh[i, d])
                                G_sh[i, d] = aux_f32_sh[1, i] * (F0[i, d] - qn0 * aux_f32_sh[3, i])
                                S_sh[i, d] = aux_f32_sh[2, i] * (F1[i, d] - kn0 * aux_f32_sh[4, i])
                            T.sync_threads()
                            if l_aligned:
                                for i, d in T.Parallel(64, 64):
                                    dQ_out[bx, hx, t_base + i, d] = T.Cast(ts, G_sh[i, d])
                                    dK_out[bx, hx, t_base + i, d] = T.Cast(ts, S_sh[i, d])
                            else:
                                for i, d in T.Parallel(64, 64):
                                    t = t_base + i
                                    if t < L:
                                        is_live = aux_i32_sh[1, i] != 0
                                        dQ_out[bx, hx, t, d] = T.Cast(ts, T.if_then_else(is_live, G_sh[i, d], 0.0))
                                        dK_out[bx, hx, t, d] = T.Cast(ts, T.if_then_else(is_live, S_sh[i, d], 0.0))
                            T.sync_threads()
                        else:
                            for i, d in T.Parallel(64, 64):
                                G_sh[i, d] = F2[i, d]
                                S_sh[i, d] = F3[i, d]
                            T.sync_threads()
                            if l_aligned:
                                for i, d in T.Parallel(64, 64):
                                    dQ_out[bx, hx, t_base + i, 64 + d] = T.Cast(ts, G_sh[i, d])
                                    dK_out[bx, hx, t_base + i, 64 + d] = T.Cast(ts, S_sh[i, d])
                            else:
                                for i, d in T.Parallel(64, 64):
                                    t = t_base + i
                                    if t < L:
                                        is_live = aux_i32_sh[1, i] != 0
                                        dQ_out[bx, hx, t, 64 + d] = T.Cast(ts, T.if_then_else(is_live, G_sh[i, d], 0.0))
                                        dK_out[bx, hx, t, 64 + d] = T.Cast(ts, T.if_then_else(is_live, S_sh[i, d], 0.0))
                            T.sync_threads()

    return kda_chunk_bwd_dyadic_fixup_128_sm100_tmem
