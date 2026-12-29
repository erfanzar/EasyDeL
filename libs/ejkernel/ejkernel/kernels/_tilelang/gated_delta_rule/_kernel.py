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

"""TileLang prim_funcs for SOTA Chunked WY-Representation GDR/KDA + fast serial fallback.

Chunked WY-Representation Tensor-Core path (used for ``S > 16`` and tileable
head dimensions ``Dq, Dv >= 32`` multiples of 32 with ``Dq <= 128``):

* :func:`make_chunk_wy_prep_prim_func` (Stage 1) - parallel over ``(NC, H_v, B)``.
  Normalizes Q/K, computes chunk prefix sums ``G_cs`` via ping-pong Hillis-Steele
  in SMEM, forms ``A[i, j] = (i > j) ? beta[i] * exp(g[i] - g[j]) * (k_i . k_j) : 0``
  using Tensor-Core ``T.gemm``, inverts ``T = (I + A)^{-1}`` in IEEE FP32 inside
  SMEM via 16x16 forward substitution + block-recursive 16->32 and 32->64 merges
  (zero HBM roundtrips), and computes WY factors ``W = T @ (beta * exp(g) * K)``
  and ``U = T @ (beta * V)`` using Tensor-Core ``T.gemm``.
* :func:`make_chunk_state_recurrence_prim_func` (Stage 2) - parallel over
  ``(Dv // BV, H_v, B)``. Loops over ``NC = ceil(S / BT)`` chunks (64x fewer
  sequential steps!) with 100% Tensor-Core ``T.gemm`` for ``V_new = U - W @ H``
  and ``H = exp(g_end) * H + K_dec^T @ V_new`` while keeping ``H`` in FP32
  registers.
* :func:`make_chunk_output_prim_func` (Stage 3) - parallel over ``(NC, H_v, B)``.
  Computes ``QK = Q @ K^T`` with causal decay mask and
  ``O = Q_g @ PrevH + QK_m @ V_new`` via Tensor-Core ``T.gemm``.
* :func:`make_chunk_bwd_dh_prim_func` (Backward Stage B1) - reverse chunk
  recurrence over ``NC`` chunks using Tensor-Core ``T.gemm`` for ``dV_new`` and
  ``dH`` propagation (64x lower memory than per-step ``HScan``).
* :func:`make_chunk_bwd_intra_prim_func` (Backward Stage B2a) &
  :func:`make_chunk_bwd_dqk_prim_func` (Backward Stage B2b) - fully parallel
  over ``(NC, H_v, B)`` Tensor-Core WY adjoint for ``(dQ, dK, dV, dBeta, dDecay)``.
* :func:`make_reduce_grouped_qk_prim_func` - reduces grouped Q/K gradients from
  ``H_v`` back to ``H_q`` when ``H_v > H_q`` (Qwen4 grouped GDR).

Serial fallback path (used for ``S <= 16``, ``use_chunked=False``, or small /
unaligned ``Dq, Dv``):

* :func:`make_init_state_prim_func`
* :func:`make_fwd_states_prim_func`
* :func:`make_bwd_prim_func`

All kernels keep 1D vectors used inside 2D ``T.Parallel`` loops in
``T.alloc_shared`` and avoid in-place shared-memory RMW so TileLang layout
inference never triggers ``InverseAffineIterMap`` failures on SM100/B300.
"""

import jax.numpy as jnp
import tilelang.language as T

_LOG2E: float = 1.4426950408889634
_EXP_CAP: float = 20.0


def _dtype_str(dtype) -> str:
    """Convert a NumPy/JAX dtype to the TileLang string identifier."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang gated_delta_rule: {dtype}")
    return mapping[canonical]


def _pick_chunk_tile(seq_len: int, chunk_size: int) -> int:
    """Select the Tensor-Core chunk tile size ``BT`` in ``{32, 64}``."""
    if chunk_size <= 32 or seq_len <= 32:
        return 32
    return 64


def _pick_state_bv(dq: int, dv: int, ts: str) -> int:
    """Select column tile ``BV`` for Stage 2 / B1 keeping SMEM <= 88 KB."""
    if ts == "float32" and dq > 64 and dv >= 32:
        return 32
    return 64 if dv >= 64 else 32


def _pick_inner_bk(dq: int, ts: str) -> int:
    """Select inner tile ``BK`` along ``Dq`` in ``{32, 64}``."""
    if ts == "float32" and dq >= 32:
        return 32
    return 64 if dq >= 64 else 32


def _pick_inner_bv(dv: int, ts: str) -> int:
    """Select inner tile ``BV`` along ``Dv`` in ``{32, 64}``."""
    if ts == "float32" and dv >= 32:
        return 32
    return 64 if dv >= 64 else 32


def make_init_state_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    dtype,
    num_qk_heads: int | None = None,
    threads: int = 128,
):
    """Build a TileLang prim_func that returns a zero float32 hidden state."""
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, H, Dq, Dv = batch, seq_len, num_heads, qk_head_dim, v_head_dim
    Hq = H if num_qk_heads is None else num_qk_heads

    @T.prim_func
    def gdr_init_state(
        Q: T.Tensor((B, S, Hq, Dq), ts),
        H0: T.Tensor((B, H, Dq, Dv), accum),
    ):
        with T.Kernel(H, B, threads=threads) as (hx, bx):
            _ts_ref = T.alloc_var(ts)
            _seq_ref = T.alloc_var("int32")
            _ts_ref = Q[0, 0, 0, 0]
            _seq_ref = S
            for i, j in T.Parallel(Dq, Dv):
                H0[bx, hx, i, j] = 0.0

    return gdr_init_state


def make_reduce_grouped_qk_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_qk_heads: int,
    num_value_heads: int,
    qk_head_dim: int,
    dtype,
    threads: int = 128,
):
    """Build a TileLang prim_func reducing grouped Q/K gradients from ``H_v`` to ``H_q``."""
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, Hq, Hv, Dq = batch, seq_len, num_qk_heads, num_value_heads, qk_head_dim
    ratio = Hv // Hq
    BT = 32

    @T.prim_func
    def gdr_reduce_grouped_qk(
        dQ_exp: T.Tensor((B, S, Hv, Dq), ts),
        dK_exp: T.Tensor((B, S, Hv, Dq), ts),
        dQ: T.Tensor((B, S, Hq, Dq), ts),
        dK: T.Tensor((B, S, Hq, Dq), ts),
    ):
        with T.Kernel(T.ceildiv(S, BT), Hq, B, threads=threads) as (tx, qh, bx):
            dq_acc = T.alloc_fragment((BT, Dq), accum)
            dk_acc = T.alloc_fragment((BT, Dq), accum)
            T.clear(dq_acc)
            T.clear(dk_acc)
            for r in T.serial(ratio):
                for i, d in T.Parallel(BT, Dq):
                    t = tx * BT + i
                    if t < S:
                        dq_acc[i, d] = dq_acc[i, d] + T.Cast(accum, dQ_exp[bx, t, qh * ratio + r, d])
                        dk_acc[i, d] = dk_acc[i, d] + T.Cast(accum, dK_exp[bx, t, qh * ratio + r, d])
            for i, d in T.Parallel(BT, Dq):
                t = tx * BT + i
                if t < S:
                    dQ[bx, t, qh, d] = T.Cast(ts, dq_acc[i, d])
                    dK[bx, t, qh, d] = T.Cast(ts, dk_acc[i, d])

    return gdr_reduce_grouped_qk


# ==============================================================================
# SOTA CHUNKED WY-REPRESENTATION TENSOR-CORE GDR KERNELS (FWD + BWD)
# ==============================================================================


def make_chunk_wy_prep_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_qk_heads: int,
    num_value_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    block_t: int,
    softmax_scale: float,
    use_decay: bool,
    use_qk_l2norm: bool,
    dtype,
    threads: int = 128,
):
    """Stage 1: Chunk WY preparation with Tensor-Core ``T.gemm`` and exact FP32 ``(I + A)^{-1}``.

    Grid: ``T.Kernel(NC, H_v, B)`` where ``NC = ceil(S / BT)``.
    All intermediate chunk outputs use 4D layouts ``(B, H_v, NC * BT, ...)`` so
    subsequent stages can load tiles with contiguous 4D ``T.copy``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, Hq, Hv, Dq, Dv = batch, seq_len, num_qk_heads, num_value_heads, qk_head_dim, v_head_dim
    BT = block_t
    NC = (S + BT - 1) // BT
    S_pad = NC * BT
    ratio = Hv // Hq
    scale = float(softmax_scale)
    BK = _pick_inner_bk(Dq, ts)
    BV = _pick_inner_bv(Dv, ts)
    NB16 = BT // 16
    N32 = BT // 32

    @T.prim_func
    def gdr_chunk_wy_prep(
        Q: T.Tensor((B, S, Hq, Dq), ts),
        K: T.Tensor((B, S, Hq, Dq), ts),
        V: T.Tensor((B, S, Hv, Dv), ts),
        Beta: T.Tensor((B, S, Hv), ts),
        Decay: T.Tensor((B, S, Hv), ts),
        W: T.Tensor((B, Hv, S_pad, Dq), ts),
        U: T.Tensor((B, Hv, S_pad, Dv), ts),
        G_cs: T.Tensor((B, Hv, S_pad), accum),
        T_mat: T.Tensor((B, Hv, S_pad, BT), accum),
        K_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        Q_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        Q_inv: T.Tensor((B, Hv, S_pad), accum),
        K_inv: T.Tensor((B, Hv, S_pad), accum),
    ):
        with T.Kernel(NC, Hv, B, threads=threads) as (cx, hx, bx):
            qh = hx // ratio
            t_base = cx * BT

            # 1D shared vectors (never index 1D fragments inside 2D T.Parallel!)
            beta_s = T.alloc_shared((BT,), accum)
            g_a_s = T.alloc_shared((BT,), accum)
            g_b_s = T.alloc_shared((BT,), accum)
            q_inv_s = T.alloc_shared((BT,), accum)
            k_inv_s = T.alloc_shared((BT,), accum)

            # 2D shared tiles for Tensor-Core T.gemm and exact FP32 inverse
            A_s = T.alloc_shared((BT, BT), accum)
            T_s = T.alloc_shared((BT, BT), accum)
            M_s = T.alloc_shared((32, 32), accum)
            T_sh = T.alloc_shared((BT, BT), ts)
            K_sh = T.alloc_shared((BT, BK), ts)
            KB_sh = T.alloc_shared((BT, BK), ts)
            VB_sh = T.alloc_shared((BT, BV), ts)

            A_frag = T.alloc_fragment((BT, BT), accum)
            W_frag = T.alloc_fragment((BT, BK), accum)
            U_frag = T.alloc_fragment((BT, BV), accum)
            row_acc = T.alloc_fragment((NB16, 16), accum)
            M1_f = T.alloc_fragment((N32 * 16, 16), accum)
            M2_f = T.alloc_fragment((32, 32), accum)
            sq_q_f = T.alloc_fragment((BT, BK), accum)
            sq_k_f = T.alloc_fragment((BT, BK), accum)
            q_norm_f = T.alloc_fragment((BT,), accum)
            k_norm_f = T.alloc_fragment((BT,), accum)
            q_sum_f = T.alloc_fragment((BT,), accum)
            k_sum_f = T.alloc_fragment((BT,), accum)

            # 1. Load beta & decay; compute chunk prefix sum G_cs via Hillis-Steele ping-pong.
            for i in T.Parallel(BT):
                t = t_base + i
                in_b = t < S
                beta_s[i] = T.if_then_else(in_b, T.Cast(accum, Beta[bx, T.min(t, S - 1), hx]), 0.0)
                if use_decay:
                    g_a_s[i] = T.if_then_else(in_b, T.Cast(accum, Decay[bx, T.min(t, S - 1), hx]), 0.0)
                else:
                    g_a_s[i] = 0.0
            T.sync_threads()

            if use_decay:
                # Ping-pong Hillis-Steele prefix sum in SMEM (zero RMW hazard).
                for i in T.Parallel(BT):
                    g_b_s[i] = T.if_then_else(i >= 1, g_a_s[i] + g_a_s[T.max(i - 1, 0)], g_a_s[i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    g_a_s[i] = T.if_then_else(i >= 2, g_b_s[i] + g_b_s[T.max(i - 2, 0)], g_b_s[i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    g_b_s[i] = T.if_then_else(i >= 4, g_a_s[i] + g_a_s[T.max(i - 4, 0)], g_a_s[i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    g_a_s[i] = T.if_then_else(i >= 8, g_b_s[i] + g_b_s[T.max(i - 8, 0)], g_b_s[i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    g_b_s[i] = T.if_then_else(i >= 16, g_a_s[i] + g_a_s[T.max(i - 16, 0)], g_a_s[i])
                T.sync_threads()
                if BT == 64:
                    for i in T.Parallel(BT):
                        g_a_s[i] = T.if_then_else(i >= 32, g_b_s[i] + g_b_s[T.max(i - 32, 0)], g_b_s[i])
                    T.sync_threads()
                else:
                    for i in T.Parallel(BT):
                        g_a_s[i] = g_b_s[i]
                    T.sync_threads()

            for i in T.Parallel(BT):
                G_cs[bx, hx, t_base + i] = g_a_s[i]

            # 2. Compute L2 norms of Q and K across tiled Dq.
            if use_qk_l2norm:
                T.clear(q_sum_f)
                T.clear(k_sum_f)
                for kb in T.serial(Dq // BK):
                    for i, d in T.Parallel(BT, BK):
                        t = t_base + i
                        in_b = t < S
                        qv = T.if_then_else(in_b, T.Cast(accum, Q[bx, T.min(t, S - 1), qh, kb * BK + d]), 0.0)
                        kv = T.if_then_else(in_b, T.Cast(accum, K[bx, T.min(t, S - 1), qh, kb * BK + d]), 0.0)
                        sq_q_f[i, d] = qv * qv
                        sq_k_f[i, d] = kv * kv
                    T.reduce_sum(sq_q_f, q_norm_f, dim=1, clear=True)
                    T.reduce_sum(sq_k_f, k_norm_f, dim=1, clear=True)
                    for i in T.Parallel(BT):
                        q_sum_f[i] = q_sum_f[i] + q_norm_f[i]
                        k_sum_f[i] = k_sum_f[i] + k_norm_f[i]
                for i in T.Parallel(BT):
                    t = t_base + i
                    in_b = t < S
                    qi = T.if_then_else(in_b, 1.0 / T.sqrt(q_sum_f[i] + 1e-6), 1.0)
                    ki = T.if_then_else(in_b, 1.0 / T.sqrt(k_sum_f[i] + 1e-6), 1.0)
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

            # 3. Store contiguous normalized Q_hat / K_hat and accumulate A_frag = (beta * K_hat) @ K_hat^T via T.gemm.
            T.clear(A_frag)
            for kb in T.serial(Dq // BK):
                for i, d in T.Parallel(BT, BK):
                    t = t_base + i
                    in_b = t < S
                    qv = T.if_then_else(
                        in_b,
                        T.Cast(accum, Q[bx, T.min(t, S - 1), qh, kb * BK + d]) * q_inv_s[i] * scale,
                        0.0,
                    )
                    kv = T.if_then_else(
                        in_b,
                        T.Cast(accum, K[bx, T.min(t, S - 1), qh, kb * BK + d]) * k_inv_s[i],
                        0.0,
                    )
                    Q_hat[bx, hx, t_base + i, kb * BK + d] = T.Cast(ts, qv)
                    K_hat[bx, hx, t_base + i, kb * BK + d] = T.Cast(ts, kv)
                    K_sh[i, d] = T.Cast(ts, kv)
                    KB_sh[i, d] = T.Cast(ts, kv * beta_s[i])
                T.sync_threads()
                T.gemm(KB_sh, K_sh, A_frag, transpose_B=True)
                T.sync_threads()

            # 4. Mask A_frag to strictly lower-triangular with causal decay -> A_s (FP32).
            for i, j in T.Parallel(BT, BT):
                valid_pair = i > j
                if use_decay:
                    diff = T.if_then_else(valid_pair, T.min(g_a_s[i] - g_a_s[j], 20.0), -80.0)
                    A_s[i, j] = T.if_then_else(valid_pair, A_frag[i, j] * T.exp(diff), 0.0)
                else:
                    A_s[i, j] = T.if_then_else(valid_pair, A_frag[i, j], 0.0)
                T_s[i, j] = T.if_then_else(i == j, 1.0, 0.0)
            T.sync_threads()

            # 5. Exact IEEE FP32 unit lower-triangular inverse T_s = (I + A_s)^{-1} inside SMEM.
            # Step 5a: 16x16 diagonal blocks via forward substitution (15 steps, all NB16 blocks in parallel).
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

            # Step 5b: Merge 16 -> 32.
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

            # Step 5c: Merge 32 -> 64 (only for BT == 64).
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
                T_mat[bx, hx, t_base + i, j] = T_s[i, j]
                T_sh[i, j] = T.Cast(ts, T_s[i, j])
            T.sync_threads()

            # 6. WY factor W = T @ (beta * exp(g_cs) * K_hat) via T.gemm.
            for kb in T.serial(Dq // BK):
                for i, d in T.Parallel(BT, BK):
                    kv = T.Cast(accum, K_hat[bx, hx, t_base + i, kb * BK + d])
                    if use_decay:
                        eg = T.exp(T.min(g_a_s[i], 20.0))
                        KB_sh[i, d] = T.Cast(ts, kv * beta_s[i] * eg)
                    else:
                        KB_sh[i, d] = T.Cast(ts, kv * beta_s[i])
                T.sync_threads()
                T.clear(W_frag)
                T.gemm(T_sh, KB_sh, W_frag)
                for i, d in T.Parallel(BT, BK):
                    W[bx, hx, t_base + i, kb * BK + d] = T.Cast(ts, W_frag[i, d])
                T.sync_threads()

            # 7. WY factor U = T @ (beta * V) via T.gemm.
            for vb in T.serial(Dv // BV):
                for i, d in T.Parallel(BT, BV):
                    t = t_base + i
                    in_b = t < S
                    vv = T.if_then_else(in_b, T.Cast(accum, V[bx, T.min(t, S - 1), hx, vb * BV + d]), 0.0)
                    VB_sh[i, d] = T.Cast(ts, vv * beta_s[i])
                T.sync_threads()
                T.clear(U_frag)
                T.gemm(T_sh, VB_sh, U_frag)
                for i, d in T.Parallel(BT, BV):
                    U[bx, hx, t_base + i, vb * BV + d] = T.Cast(ts, U_frag[i, d])
                T.sync_threads()

    return gdr_chunk_wy_prep


def make_chunk_state_recurrence_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_value_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    block_t: int,
    use_decay: bool,
    dtype,
):
    """Stage 2: Inter-chunk state recurrence using 100% Tensor-Core ``T.gemm``.

    Grid: ``T.Kernel(Dv // BV, H_v, B)`` — independent across V columns!
    Loops over ``NC = ceil(S / BT)`` chunks, keeping ``H`` in FP32 registers.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, Hv, Dq, Dv = batch, seq_len, num_value_heads, qk_head_dim, v_head_dim
    BT = block_t
    NC = (S + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Dq
    BV = _pick_state_bv(Dq, Dv, ts)
    threads = 256 if (Dq * BV > 4096) else 128

    @T.prim_func
    def gdr_chunk_state_recurrence(
        W: T.Tensor((B, Hv, S_pad, Dq), ts),
        U: T.Tensor((B, Hv, S_pad, Dv), ts),
        K_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        G_cs: T.Tensor((B, Hv, S_pad), accum),
        H0: T.Tensor((B, Hv, Dq, Dv), accum),
        Hf: T.Tensor((B, Hv, Dq, Dv), accum),
        PrevH: T.Tensor((B, Hv, H_pad, Dv), accum),
        V_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
    ):
        with T.Kernel(Dv // BV, Hv, B, threads=threads) as (vbx, hx, bx):
            H_frag = T.alloc_fragment((Dq, BV), accum)
            VP_frag = T.alloc_fragment((BT, BV), accum)
            H_sh = T.alloc_shared((Dq, BV), ts)
            W_sh = T.alloc_shared((BT, Dq), ts)
            K_dec_sh = T.alloc_shared((BT, Dq), ts)
            V_new_sh = T.alloc_shared((BT, BV), ts)
            g_cs_s = T.alloc_shared((BT,), accum)
            g_end_exp = T.alloc_var(accum)
            v_base = vbx * BV

            for i, j in T.Parallel(Dq, BV):
                H_frag[i, j] = H0[bx, hx, i, v_base + j]

            for cx in T.serial(NC):
                t_base = cx * BT
                h_base = cx * Dq

                for i, j in T.Parallel(Dq, BV):
                    PrevH[bx, hx, h_base + i, v_base + j] = H_frag[i, j]
                    H_sh[i, j] = T.Cast(ts, H_frag[i, j])
                for i in T.Parallel(BT):
                    g_cs_s[i] = G_cs[bx, hx, t_base + i]
                T.copy(W[bx, hx, cx * BT : (cx + 1) * BT, :], W_sh)
                T.sync_threads()

                # V_new = U - W @ H (Tensor-Core T.gemm)
                T.clear(VP_frag)
                T.gemm(W_sh, H_sh, VP_frag)
                for i, j in T.Parallel(BT, BV):
                    vn = T.Cast(accum, U[bx, hx, t_base + i, v_base + j]) - VP_frag[i, j]
                    V_new_all[bx, hx, t_base + i, v_base + j] = T.Cast(ts, vn)
                    V_new_sh[i, j] = T.Cast(ts, vn)

                if use_decay:
                    g_end_exp = T.exp(T.min(g_cs_s[BT - 1], 20.0))
                    for i, d in T.Parallel(BT, Dq):
                        K_dec_sh[i, d] = T.Cast(
                            ts,
                            T.Cast(accum, K_hat[bx, hx, t_base + i, d]) * T.exp(T.min(g_cs_s[BT - 1] - g_cs_s[i], 20.0)),
                        )
                else:
                    g_end_exp = 1.0
                    T.copy(K_hat[bx, hx, cx * BT : (cx + 1) * BT, :], K_dec_sh)
                T.sync_threads()

                # H = exp(g_end) * H + K_dec^T @ V_new (Tensor-Core T.gemm accumulating directly into H_frag)
                if use_decay:
                    for i, j in T.Parallel(Dq, BV):
                        H_frag[i, j] = H_frag[i, j] * g_end_exp
                T.gemm(K_dec_sh, V_new_sh, H_frag, transpose_A=True)
                T.sync_threads()

            for i, j in T.Parallel(Dq, BV):
                Hf[bx, hx, i, v_base + j] = H_frag[i, j]

    return gdr_chunk_state_recurrence


def make_chunk_output_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_value_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    block_t: int,
    use_decay: bool,
    dtype,
    threads: int = 128,
):
    """Stage 3: Parallel intra/inter-chunk output ``O = Q_g @ PrevH + QK_m @ V_new`` via ``T.gemm``.

    Grid: ``T.Kernel(NC, H_v, B)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, Hv, Dq, Dv = batch, seq_len, num_value_heads, qk_head_dim, v_head_dim
    BT = block_t
    NC = (S + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Dq
    BK = _pick_inner_bk(Dq, ts)
    BV = _pick_inner_bv(Dv, ts)

    @T.prim_func
    def gdr_chunk_output(
        Q_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        K_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        G_cs: T.Tensor((B, Hv, S_pad), accum),
        PrevH: T.Tensor((B, Hv, H_pad, Dv), accum),
        V_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
        O: T.Tensor((B, S, Hv, Dv), ts),
    ):
        with T.Kernel(NC, Hv, B, threads=threads) as (cx, hx, bx):
            t_base = cx * BT
            h_base = cx * Dq

            g_cs_s = T.alloc_shared((BT,), accum)
            Q_sh = T.alloc_shared((BT, BK), ts)
            K_sh = T.alloc_shared((BT, BK), ts)
            QK_sh = T.alloc_shared((BT, BT), ts)
            H_sh = T.alloc_shared((BK, BV), ts)
            V_sh = T.alloc_shared((BT, BV), ts)
            QK_frag = T.alloc_fragment((BT, BT), accum)
            O_frag = T.alloc_fragment((BT, BV), accum)

            for i in T.Parallel(BT):
                g_cs_s[i] = G_cs[bx, hx, t_base + i]
            T.sync_threads()

            # 1. QK = Q_hat @ K_hat^T via Tensor-Core T.gemm
            T.clear(QK_frag)
            for kb in T.serial(Dq // BK):
                T.copy(Q_hat[bx, hx, cx * BT : (cx + 1) * BT, kb * BK : (kb + 1) * BK], Q_sh)
                T.copy(K_hat[bx, hx, cx * BT : (cx + 1) * BT, kb * BK : (kb + 1) * BK], K_sh)
                T.gemm(Q_sh, K_sh, QK_frag, transpose_B=True)
                T.sync_threads()

            for i, j in T.Parallel(BT, BT):
                valid_pair = i >= j
                if use_decay:
                    diff = T.if_then_else(valid_pair, T.min(g_cs_s[i] - g_cs_s[j], 20.0), -80.0)
                    QK_sh[i, j] = T.Cast(ts, T.if_then_else(valid_pair, QK_frag[i, j] * T.exp(diff), 0.0))
                else:
                    QK_sh[i, j] = T.Cast(ts, T.if_then_else(valid_pair, QK_frag[i, j], 0.0))
            T.sync_threads()

            # 2. O = Q_g @ PrevH + QK_m @ V_new via Tensor-Core T.gemm
            for vb in T.serial(Dv // BV):
                v_base = vb * BV
                T.clear(O_frag)
                for kb in T.serial(Dq // BK):
                    k_base = kb * BK
                    for i, d in T.Parallel(BT, BK):
                        qv = T.Cast(accum, Q_hat[bx, hx, t_base + i, k_base + d])
                        if use_decay:
                            Q_sh[i, d] = T.Cast(ts, qv * T.exp(T.min(g_cs_s[i], 20.0)))
                        else:
                            Q_sh[i, d] = T.Cast(ts, qv)
                    for d, j in T.Parallel(BK, BV):
                        H_sh[d, j] = T.Cast(ts, PrevH[bx, hx, h_base + k_base + d, v_base + j])
                    T.sync_threads()
                    T.gemm(Q_sh, H_sh, O_frag)
                    T.sync_threads()

                T.copy(V_new_all[bx, hx, cx * BT : (cx + 1) * BT, vb * BV : (vb + 1) * BV], V_sh)
                T.gemm(QK_sh, V_sh, O_frag)
                T.sync_threads()

                for i, j in T.Parallel(BT, BV):
                    t = t_base + i
                    if t < S:
                        O[bx, t, hx, v_base + j] = T.Cast(ts, O_frag[i, j])

    return gdr_chunk_output


def make_chunk_bwd_dh_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_value_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    block_t: int,
    use_decay: bool,
    dtype,
):
    """Backward Stage B1: Reverse chunk recurrence for ``dH`` and ``dV_new`` via ``T.gemm``.

    Grid: ``T.Kernel(Dv // BV, H_v, B)`` — independent across V columns!
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, Hv, Dq, Dv = batch, seq_len, num_value_heads, qk_head_dim, v_head_dim
    BT = block_t
    NC = (S + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Dq
    BV = _pick_state_bv(Dq, Dv, ts)
    BK = _pick_inner_bk(Dq, ts)
    threads = 256 if (Dq * BV > 4096) else 128

    @T.prim_func
    def gdr_chunk_bwd_dh(
        Q_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        K_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        W: T.Tensor((B, Hv, S_pad, Dq), ts),
        G_cs: T.Tensor((B, Hv, S_pad), accum),
        dO: T.Tensor((B, S, Hv, Dv), ts),
        dHf: T.Tensor((B, Hv, Dq, Dv), accum),
        dH_all: T.Tensor((B, Hv, H_pad, Dv), accum),
        dV_new_all: T.Tensor((B, Hv, S_pad, Dv), accum),
        dH0: T.Tensor((B, Hv, Dq, Dv), accum),
    ):
        with T.Kernel(Dv // BV, Hv, B, threads=threads) as (vbx, hx, bx):
            v_base = vbx * BV

            dH_frag = T.alloc_fragment((Dq, BV), accum)
            dVn_frag = T.alloc_fragment((BT, BV), accum)
            QK_frag = T.alloc_fragment((BT, BT), accum)
            dH_sh = T.alloc_shared((Dq, BV), ts)
            M_sh = T.alloc_shared((BT, Dq), ts)
            Q_tile_sh = T.alloc_shared((BT, BK), ts)
            K_tile_sh = T.alloc_shared((BT, BK), ts)
            QK_sh = T.alloc_shared((BT, BT), ts)
            V_sh = T.alloc_shared((BT, BV), ts)
            g_cs_s = T.alloc_shared((BT,), accum)
            g_end_exp = T.alloc_var(accum)

            for i, j in T.Parallel(Dq, BV):
                dH_frag[i, j] = dHf[bx, hx, i, v_base + j]

            for c_rev in T.serial(NC):
                cx = NC - 1 - c_rev
                t_base = cx * BT
                h_base = cx * Dq

                for i, j in T.Parallel(Dq, BV):
                    dH_all[bx, hx, h_base + i, v_base + j] = dH_frag[i, j]
                    dH_sh[i, j] = T.Cast(ts, dH_frag[i, j])
                for i in T.Parallel(BT):
                    g_cs_s[i] = G_cs[bx, hx, t_base + i]
                T.sync_threads()

                # 1. Recompute QK_m_sh = causal_decay(Q_hat @ K_hat^T)
                T.clear(QK_frag)
                for kb in T.serial(Dq // BK):
                    T.copy(Q_hat[bx, hx, cx * BT : (cx + 1) * BT, kb * BK : (kb + 1) * BK], Q_tile_sh)
                    T.copy(K_hat[bx, hx, cx * BT : (cx + 1) * BT, kb * BK : (kb + 1) * BK], K_tile_sh)
                    T.gemm(Q_tile_sh, K_tile_sh, QK_frag, transpose_B=True)
                    T.sync_threads()

                for i, j in T.Parallel(BT, BT):
                    valid_pair = i >= j
                    if use_decay:
                        diff = T.if_then_else(valid_pair, T.min(g_cs_s[i] - g_cs_s[j], 20.0), -80.0)
                        QK_sh[i, j] = T.Cast(ts, T.if_then_else(valid_pair, QK_frag[i, j] * T.exp(diff), 0.0))
                    else:
                        QK_sh[i, j] = T.Cast(ts, T.if_then_else(valid_pair, QK_frag[i, j], 0.0))

                # Load dO into V_sh (zero-padded for t >= S)
                for i, j in T.Parallel(BT, BV):
                    t = t_base + i
                    V_sh[i, j] = T.if_then_else(t < S, dO[bx, T.min(t, S - 1), hx, v_base + j], T.Cast(ts, 0.0))

                # Load K_dec into M_sh
                if use_decay:
                    g_end_exp = T.exp(T.min(g_cs_s[BT - 1], 20.0))
                    for i, d in T.Parallel(BT, Dq):
                        M_sh[i, d] = T.Cast(
                            ts,
                            T.Cast(accum, K_hat[bx, hx, t_base + i, d]) * T.exp(T.min(g_cs_s[BT - 1] - g_cs_s[i], 20.0)),
                        )
                else:
                    g_end_exp = 1.0
                    T.copy(K_hat[bx, hx, cx * BT : (cx + 1) * BT, :], M_sh)
                T.sync_threads()

                # 2. dV_new = QK_m^T @ dO + K_dec @ dH_next
                T.clear(dVn_frag)
                T.gemm(QK_sh, V_sh, dVn_frag, transpose_A=True)
                T.gemm(M_sh, dH_sh, dVn_frag)
                T.sync_threads()

                for i, j in T.Parallel(BT, BV):
                    dV_new_all[bx, hx, t_base + i, v_base + j] = dVn_frag[i, j]

                # 3. dH = exp(g_end) * dH + Q_g^T @ dO - W^T @ dV_new
                if use_decay:
                    for i, j in T.Parallel(Dq, BV):
                        dH_frag[i, j] = dH_frag[i, j] * g_end_exp
                    for i, d in T.Parallel(BT, Dq):
                        M_sh[i, d] = T.Cast(
                            ts,
                            T.Cast(accum, Q_hat[bx, hx, t_base + i, d]) * T.exp(T.min(g_cs_s[i], 20.0)),
                        )
                else:
                    T.copy(Q_hat[bx, hx, cx * BT : (cx + 1) * BT, :], M_sh)
                T.sync_threads()
                T.gemm(M_sh, V_sh, dH_frag, transpose_A=True)
                T.sync_threads()

                # Load W into M_sh and -dV_new into V_sh, then accumulate + W^T @ (-dV_new)
                T.copy(W[bx, hx, cx * BT : (cx + 1) * BT, :], M_sh)
                for i, j in T.Parallel(BT, BV):
                    V_sh[i, j] = T.Cast(ts, -dVn_frag[i, j])
                T.sync_threads()
                T.gemm(M_sh, V_sh, dH_frag, transpose_A=True)
                T.sync_threads()

            for i, j in T.Parallel(Dq, BV):
                dH0[bx, hx, i, v_base + j] = dH_frag[i, j]

    return gdr_chunk_bwd_dh


def make_chunk_bwd_intra_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_value_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    block_t: int,
    use_decay: bool,
    dtype,
    threads: int = 128,
):
    """Backward Stage B2a: Parallel intra-chunk WY adjoints ``(dV, dBeta_v, dQK_raw, dKK, dK_beta_g, dg_part1)``.

    Grid: ``T.Kernel(NC, H_v, B)``. 100% Tensor-Core ``T.gemm``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, Hv, Dq, Dv = batch, seq_len, num_value_heads, qk_head_dim, v_head_dim
    BT = block_t
    NC = (S + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Dq
    BK = _pick_inner_bk(Dq, ts)
    BV = _pick_inner_bv(Dv, ts)
    F_cols = max(BT, BK, BV)

    @T.prim_func
    def gdr_chunk_bwd_intra(
        V: T.Tensor((B, S, Hv, Dv), ts),
        Beta: T.Tensor((B, S, Hv), ts),
        Q_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        K_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        G_cs: T.Tensor((B, Hv, S_pad), accum),
        T_mat: T.Tensor((B, Hv, S_pad, BT), accum),
        PrevH: T.Tensor((B, Hv, H_pad, Dv), accum),
        dH_all: T.Tensor((B, Hv, H_pad, Dv), accum),
        V_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
        dV_new_all: T.Tensor((B, Hv, S_pad, Dv), accum),
        dO: T.Tensor((B, S, Hv, Dv), ts),
        dV: T.Tensor((B, S, Hv, Dv), ts),
        dBeta_v: T.Tensor((B, Hv, S_pad), accum),
        dQK_raw_out: T.Tensor((B, Hv, S_pad, BT), accum),
        dKK_out: T.Tensor((B, Hv, S_pad, BT), accum),
        dK_beta_g_out: T.Tensor((B, Hv, S_pad, Dq), accum),
        dg_part1: T.Tensor((B, Hv, S_pad), accum),
    ):
        with T.Kernel(NC, Hv, B, threads=threads) as (cx, hx, bx):
            t_base = cx * BT
            h_base = cx * Dq

            g_cs_s = T.alloc_shared((BT,), accum)
            beta_s = T.alloc_shared((BT,), accum)

            # Shared staging tile decouples MMA T.gemm fragments from row/col reductions on SM100.
            F_s = T.alloc_shared((BT, F_cols), accum)
            T_sh = T.alloc_shared((BT, BT), ts)
            M_sh = T.alloc_shared((BT, BT), ts)
            A_sh = T.alloc_shared((BT, BK), ts)
            B_sh = T.alloc_shared((BT, BK), ts)
            V1_sh = T.alloc_shared((BT, BV), ts)
            V2_sh = T.alloc_shared((BT, BV), ts)
            H_sh = T.alloc_shared((BK, BV), ts)

            Mat1_f = T.alloc_fragment((BT, BT), accum)
            Mat2_f = T.alloc_fragment((BT, BT), accum)
            dW_f = T.alloc_fragment((BT, BK), accum)
            dKbg_f = T.alloc_fragment((BT, BK), accum)
            dVb_f = T.alloc_fragment((BT, BV), accum)
            dbeta_acc_f = T.alloc_fragment((BT,), accum)
            if use_decay:
                prod_h_f = T.alloc_fragment((BK, BV), accum)
                dg_acc_f = T.alloc_fragment((BT,), accum)
                h_row_f = T.alloc_fragment((BK,), accum)
                h_row_s = T.alloc_shared((BK,), accum)
                dg_end_v = T.alloc_var(accum)
                T.clear(dg_acc_f)
                dg_end_v = 0.0

            T.clear(dbeta_acc_f)
            for i in T.Parallel(BT):
                t = t_base + i
                g_cs_s[i] = G_cs[bx, hx, t_base + i]
                beta_s[i] = T.if_then_else(t < S, T.Cast(accum, Beta[bx, T.min(t, S - 1), hx]), 0.0)
            for i, j in T.Parallel(BT, BT):
                T_sh[i, j] = T.Cast(ts, T_mat[bx, hx, t_base + i, j])
            T.sync_threads()

            # 1. dQK_m = lower_incl(dO @ V_new^T), qk_raw = Q_hat @ K_hat^T -> dQK_raw & F_qk decay grad.
            T.clear(Mat1_f)
            for vb in T.serial(Dv // BV):
                v_base = vb * BV
                for i, j in T.Parallel(BT, BV):
                    t = t_base + i
                    V1_sh[i, j] = T.if_then_else(t < S, dO[bx, T.min(t, S - 1), hx, v_base + j], T.Cast(ts, 0.0))
                T.copy(V_new_all[bx, hx, cx * BT : (cx + 1) * BT, vb * BV : (vb + 1) * BV], V2_sh)
                T.sync_threads()
                T.gemm(V1_sh, V2_sh, Mat1_f, transpose_B=True)
                T.sync_threads()

            if use_decay:
                T.clear(Mat2_f)
                for kb in T.serial(Dq // BK):
                    T.copy(Q_hat[bx, hx, cx * BT : (cx + 1) * BT, kb * BK : (kb + 1) * BK], A_sh)
                    T.copy(K_hat[bx, hx, cx * BT : (cx + 1) * BT, kb * BK : (kb + 1) * BK], B_sh)
                    T.gemm(A_sh, B_sh, Mat2_f, transpose_B=True)
                    T.sync_threads()

            for i, j in T.Parallel(BT, BT):
                valid_pair = i >= j
                if use_decay:
                    diff = T.if_then_else(valid_pair, T.min(g_cs_s[i] - g_cs_s[j], 20.0), -80.0)
                    dqk_raw = T.if_then_else(valid_pair, Mat1_f[i, j] * T.exp(diff), 0.0)
                    dQK_raw_out[bx, hx, t_base + i, j] = dqk_raw
                    F_s[i, j] = dqk_raw * Mat2_f[i, j]
                else:
                    dQK_raw_out[bx, hx, t_base + i, j] = T.if_then_else(valid_pair, Mat1_f[i, j], 0.0)
            if use_decay:
                T.sync_threads()
                for j in T.serial(BT):
                    for i in T.Parallel(BT):
                        dg_acc_f[i] = dg_acc_f[i] + F_s[i, j] - F_s[j, i]
                T.sync_threads()

            # 2. dV_beta = T^T @ dVn -> dV, dBeta_v; accumulate dT = dVn @ V_beta^T + dW @ K_beta_g^T.
            T.clear(Mat1_f)
            for vb in T.serial(Dv // BV):
                v_base = vb * BV
                for i, j in T.Parallel(BT, BV):
                    t = t_base + i
                    vv = T.if_then_else(t < S, T.Cast(accum, V[bx, T.min(t, S - 1), hx, v_base + j]), 0.0)
                    V1_sh[i, j] = T.Cast(ts, dV_new_all[bx, hx, t_base + i, v_base + j])
                    V2_sh[i, j] = T.Cast(ts, vv * beta_s[i])
                T.sync_threads()
                T.gemm(V1_sh, V2_sh, Mat1_f, transpose_B=True)
                T.clear(dVb_f)
                T.gemm(T_sh, V1_sh, dVb_f, transpose_A=True)
                for i, j in T.Parallel(BT, BV):
                    t = t_base + i
                    vv = T.if_then_else(t < S, T.Cast(accum, V[bx, T.min(t, S - 1), hx, v_base + j]), 0.0)
                    F_s[i, j] = dVb_f[i, j] * vv
                    if t < S:
                        dV[bx, t, hx, v_base + j] = T.Cast(ts, dVb_f[i, j] * beta_s[i])
                T.sync_threads()
                for j in T.serial(BV):
                    for i in T.Parallel(BT):
                        dbeta_acc_f[i] = dbeta_acc_f[i] + F_s[i, j]
                T.sync_threads()

            for i in T.Parallel(BT):
                dBeta_v[bx, hx, t_base + i] = dbeta_acc_f[i]

            # 3. For each kb tile: dW = -dVn @ H^T, dT += dW @ K_beta_g^T, dK_beta_g = T^T @ dW, dg_end += exp*sum(dH*H)
            for kb in T.serial(Dq // BK):
                k_base = kb * BK
                T.clear(dW_f)
                for vb in T.serial(Dv // BV):
                    v_base = vb * BV
                    for i, j in T.Parallel(BT, BV):
                        V1_sh[i, j] = T.Cast(ts, -dV_new_all[bx, hx, t_base + i, v_base + j])
                    for d, j in T.Parallel(BK, BV):
                        hv = PrevH[bx, hx, h_base + k_base + d, v_base + j]
                        H_sh[d, j] = T.Cast(ts, hv)
                        if use_decay:
                            prod_h_f[d, j] = hv * dH_all[bx, hx, h_base + k_base + d, v_base + j]
                    T.sync_threads()
                    T.gemm(V1_sh, H_sh, dW_f, transpose_B=True)
                    if use_decay:
                        T.reduce_sum(prod_h_f, h_row_f, dim=1, clear=True)
                        for d in T.Parallel(BK):
                            h_row_s[d] = h_row_f[d]
                        T.sync_threads()
                        for d in T.serial(BK):
                            dg_end_v = dg_end_v + h_row_s[d]
                    T.sync_threads()

                for i, d in T.Parallel(BT, BK):
                    A_sh[i, d] = T.Cast(ts, dW_f[i, d])
                    kv = T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
                    if use_decay:
                        eg = T.exp(T.min(g_cs_s[i], 20.0))
                        B_sh[i, d] = T.Cast(ts, kv * beta_s[i] * eg)
                    else:
                        B_sh[i, d] = T.Cast(ts, kv * beta_s[i])
                T.sync_threads()

                T.gemm(A_sh, B_sh, Mat1_f, transpose_B=True)
                T.clear(dKbg_f)
                T.gemm(T_sh, A_sh, dKbg_f, transpose_A=True)
                for i, d in T.Parallel(BT, BK):
                    dK_beta_g_out[bx, hx, t_base + i, k_base + d] = dKbg_f[i, d]
                    if use_decay:
                        kv = T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
                        eg = T.exp(T.min(g_cs_s[i], 20.0))
                        F_s[i, d] = dKbg_f[i, d] * kv * beta_s[i] * eg
                if use_decay:
                    T.sync_threads()
                    for d in T.serial(BK):
                        for i in T.Parallel(BT):
                            dg_acc_f[i] = dg_acc_f[i] + F_s[i, d]
                T.sync_threads()

            # 4. dA = strict_lower(-T^T @ dT @ T^T) via two Tensor-Core T.gemm calls; dKK = dA * E_a & F_a decay grad.
            for i, j in T.Parallel(BT, BT):
                M_sh[i, j] = T.Cast(ts, Mat1_f[i, j])
            T.sync_threads()
            T.clear(Mat2_f)
            T.gemm(T_sh, M_sh, Mat2_f, transpose_A=True)
            T.sync_threads()
            for i, j in T.Parallel(BT, BT):
                M_sh[i, j] = T.Cast(ts, -Mat2_f[i, j])
            T.sync_threads()
            T.clear(Mat1_f)
            T.gemm(M_sh, T_sh, Mat1_f, transpose_B=True)
            T.sync_threads()

            # kk_raw = (beta * K_hat) @ K_hat^T for F_a decay grad
            if use_decay:
                T.clear(Mat2_f)
                for kb in T.serial(Dq // BK):
                    k_base = kb * BK
                    for i, d in T.Parallel(BT, BK):
                        kv = T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
                        A_sh[i, d] = T.Cast(ts, kv * beta_s[i])
                        B_sh[i, d] = T.Cast(ts, kv)
                    T.sync_threads()
                    T.gemm(A_sh, B_sh, Mat2_f, transpose_B=True)
                    T.sync_threads()

            for i, j in T.Parallel(BT, BT):
                valid_pair = i > j
                if use_decay:
                    diff = T.if_then_else(valid_pair, T.min(g_cs_s[i] - g_cs_s[j], 20.0), -80.0)
                    dkk = T.if_then_else(valid_pair, Mat1_f[i, j] * T.exp(diff), 0.0)
                    dKK_out[bx, hx, t_base + i, j] = dkk
                    F_s[i, j] = dkk * Mat2_f[i, j]
                else:
                    dKK_out[bx, hx, t_base + i, j] = T.if_then_else(valid_pair, Mat1_f[i, j], 0.0)

            if use_decay:
                T.sync_threads()
                for j in T.serial(BT):
                    for i in T.Parallel(BT):
                        dg_acc_f[i] = dg_acc_f[i] + F_s[i, j] - F_s[j, i]
                for i in T.Parallel(BT):
                    g_end_e = T.exp(T.min(g_cs_s[BT - 1], 20.0))
                    extra = T.if_then_else(i == BT - 1, dg_end_v * g_end_e, 0.0)
                    dg_part1[bx, hx, t_base + i] = dg_acc_f[i] + extra
            else:
                for i in T.Parallel(BT):
                    dg_part1[bx, hx, t_base + i] = 0.0

    return gdr_chunk_bwd_intra


def make_chunk_bwd_dqk_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_value_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    block_t: int,
    softmax_scale: float,
    use_decay: bool,
    use_qk_l2norm: bool,
    dtype,
    threads: int = 128,
):
    """Backward Stage B2b: Parallel ``dQ``, ``dK``, ``dBeta``, ``dDecay`` via Tensor-Core ``T.gemm``.

    Grid: ``T.Kernel(NC, H_v, B)``. Supports exact L2-norm backward across the
    full ``Dq`` dimension and Hillis-Steele reverse cumsum for ``dDecay``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, Hv, Dq, Dv = batch, seq_len, num_value_heads, qk_head_dim, v_head_dim
    BT = block_t
    NC = (S + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Dq
    scale = float(softmax_scale)
    BK = _pick_inner_bk(Dq, ts)
    BV = _pick_inner_bv(Dv, ts)

    @T.prim_func
    def gdr_chunk_bwd_dqk(
        Beta: T.Tensor((B, S, Hv), ts),
        Q_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        K_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        Q_inv: T.Tensor((B, Hv, S_pad), accum),
        K_inv: T.Tensor((B, Hv, S_pad), accum),
        G_cs: T.Tensor((B, Hv, S_pad), accum),
        PrevH: T.Tensor((B, Hv, H_pad, Dv), accum),
        dH_all: T.Tensor((B, Hv, H_pad, Dv), accum),
        V_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
        dO: T.Tensor((B, S, Hv, Dv), ts),
        dBeta_v: T.Tensor((B, Hv, S_pad), accum),
        dQK_raw: T.Tensor((B, Hv, S_pad, BT), accum),
        dKK: T.Tensor((B, Hv, S_pad, BT), accum),
        dK_beta_g: T.Tensor((B, Hv, S_pad, Dq), accum),
        dg_part1: T.Tensor((B, Hv, S_pad), accum),
        dQ_out: T.Tensor((B, S, Hv, Dq), ts),
        dK_out: T.Tensor((B, S, Hv, Dq), ts),
        dBeta_out: T.Tensor((B, S, Hv), ts),
        dDecay_out: T.Tensor((B, S, Hv), ts),
    ):
        with T.Kernel(NC, Hv, B, threads=threads) as (cx, hx, bx):
            t_base = cx * BT
            h_base = cx * Dq

            g_cs_s = T.alloc_shared((BT,), accum)
            eg_s = T.alloc_shared((BT,), accum)
            ed_s = T.alloc_shared((BT,), accum)
            beta_s = T.alloc_shared((BT,), accum)
            dg_a_s = T.alloc_shared((BT,), accum)
            dg_b_s = T.alloc_shared((BT,), accum)
            dot_s = T.alloc_shared((BT,), accum)
            q_inv_s = T.alloc_shared((BT,), accum)
            k_inv_s = T.alloc_shared((BT,), accum)
            pkd_row_s = T.alloc_shared((BT,), accum)

            # Single (BT, Dq) FP32 shared buffer sequentially reused for dQ then dK (exact L2-norm bwd, <= 32 KB).
            tmp_s = T.alloc_shared((BT, Dq), accum)
            # Shared staging tile decouples MMA T.gemm fragments from row reductions on SM100.
            red_s = T.alloc_shared((BT, BK), accum)
            dQK_sh = T.alloc_shared((BT, BT), ts)
            dKK_sh = T.alloc_shared((BT, BT), ts)
            A_sh = T.alloc_shared((BT, BK), ts)
            V_sh = T.alloc_shared((BT, BV), ts)
            H_sh = T.alloc_shared((BK, BV), ts)

            dQg_f = T.alloc_fragment((BT, BK), accum)
            dKd_f = T.alloc_fragment((BT, BK), accum)
            dQ_intra_f = T.alloc_fragment((BT, BK), accum)
            dK_intra_f = T.alloc_fragment((BT, BK), accum)
            dKb_f = T.alloc_fragment((BT, BK), accum)
            dbeta_acc_f = T.alloc_fragment((BT,), accum)
            if use_qk_l2norm:
                dot_acc_f = T.alloc_fragment((BT,), accum)
            if use_decay:
                dg_acc_f = T.alloc_fragment((BT,), accum)
                pkd_f = T.alloc_fragment((BT,), accum)
                dg_end_pkd_v = T.alloc_var(accum)
                dg_end_pkd_v = 0.0

            for i in T.Parallel(BT):
                t = t_base + i
                g_cs_s[i] = G_cs[bx, hx, t_base + i]
                beta_s[i] = T.if_then_else(t < S, T.Cast(accum, Beta[bx, T.min(t, S - 1), hx]), 0.0)
                if use_decay:
                    dg_acc_f[i] = dg_part1[bx, hx, t_base + i]
                dbeta_acc_f[i] = dBeta_v[bx, hx, t_base + i]
                q_inv_s[i] = Q_inv[bx, hx, t_base + i]
                k_inv_s[i] = K_inv[bx, hx, t_base + i]
            for i, j in T.Parallel(BT, BT):
                dQK_sh[i, j] = T.Cast(ts, dQK_raw[bx, hx, t_base + i, j])
                dKK_sh[i, j] = T.Cast(ts, dKK[bx, hx, t_base + i, j])
            T.sync_threads()

            # Precompute per-row exp factors once into SMEM (avoids ast.IfExp and repeated exp calls).
            for i in T.Parallel(BT):
                if use_decay:
                    eg_s[i] = T.exp(T.min(g_cs_s[i], 20.0))
                    ed_s[i] = T.exp(T.min(g_cs_s[BT - 1] - g_cs_s[i], 20.0))
                else:
                    eg_s[i] = 1.0
                    ed_s[i] = 1.0
            T.sync_threads()

            # Pass 1: dQ = (dQ_g * exp(g) + dQK_raw @ K_hat) * scale (+ L2-norm bwd if enabled)
            if use_qk_l2norm:
                T.clear(dot_acc_f)
            inv_scale = 1.0 / scale
            for kb in T.serial(Dq // BK):
                k_base = kb * BK
                T.clear(dQg_f)
                for vb in T.serial(Dv // BV):
                    v_base = vb * BV
                    for i, j in T.Parallel(BT, BV):
                        t = t_base + i
                        V_sh[i, j] = T.if_then_else(t < S, dO[bx, T.min(t, S - 1), hx, v_base + j], T.Cast(ts, 0.0))
                    for d, j in T.Parallel(BK, BV):
                        H_sh[d, j] = T.Cast(ts, PrevH[bx, hx, h_base + k_base + d, v_base + j])
                    T.sync_threads()
                    T.gemm(V_sh, H_sh, dQg_f, transpose_B=True)
                    T.sync_threads()

                T.copy(K_hat[bx, hx, cx * BT : (cx + 1) * BT, kb * BK : (kb + 1) * BK], A_sh)
                T.sync_threads()
                T.clear(dQ_intra_f)
                T.gemm(dQK_sh, A_sh, dQ_intra_f)
                T.sync_threads()

                if use_decay:
                    for i, d in T.Parallel(BT, BK):
                        qv = T.Cast(accum, Q_hat[bx, hx, t_base + i, k_base + d])
                        red_s[i, d] = dQg_f[i, d] * qv * eg_s[i]
                    T.sync_threads()
                    for d in T.serial(BK):
                        for i in T.Parallel(BT):
                            dg_acc_f[i] = dg_acc_f[i] + red_s[i, d]
                    T.sync_threads()

                for i, d in T.Parallel(BT, BK):
                    dq_val = (dQg_f[i, d] * eg_s[i] + dQ_intra_f[i, d]) * scale
                    if use_qk_l2norm:
                        tmp_s[i, k_base + d] = dq_val
                        qn = T.Cast(accum, Q_hat[bx, hx, t_base + i, k_base + d]) * inv_scale
                        red_s[i, d] = dq_val * qn
                    else:
                        t = t_base + i
                        if t < S:
                            dQ_out[bx, t, hx, k_base + d] = T.Cast(ts, dq_val)
                if use_qk_l2norm:
                    T.sync_threads()
                    for d in T.serial(BK):
                        for i in T.Parallel(BT):
                            dot_acc_f[i] = dot_acc_f[i] + red_s[i, d]
                T.sync_threads()

            if use_qk_l2norm:
                for i in T.Parallel(BT):
                    dot_s[i] = dot_acc_f[i]
                T.sync_threads()
                for i, d in T.Parallel(BT, Dq):
                    t = t_base + i
                    if t < S:
                        qn = T.Cast(accum, Q_hat[bx, hx, t_base + i, d]) * inv_scale
                        dQ_out[bx, t, hx, d] = T.Cast(ts, q_inv_s[i] * (tmp_s[i, d] - qn * dot_s[i]))
                T.sync_threads()

            # Pass 2: dK, dBeta, dg_pkd (+ L2-norm bwd reusing tmp_s)
            if use_qk_l2norm:
                T.clear(dot_acc_f)
            for kb in T.serial(Dq // BK):
                k_base = kb * BK
                T.clear(dKd_f)
                for vb in T.serial(Dv // BV):
                    v_base = vb * BV
                    T.copy(V_new_all[bx, hx, cx * BT : (cx + 1) * BT, vb * BV : (vb + 1) * BV], V_sh)
                    for d, j in T.Parallel(BK, BV):
                        H_sh[d, j] = T.Cast(ts, dH_all[bx, hx, h_base + k_base + d, v_base + j])
                    T.sync_threads()
                    T.gemm(V_sh, H_sh, dKd_f, transpose_B=True)
                    T.sync_threads()

                # dK_beta_intra = dKK @ K_hat
                T.copy(K_hat[bx, hx, cx * BT : (cx + 1) * BT, kb * BK : (kb + 1) * BK], A_sh)
                T.sync_threads()
                T.clear(dKb_f)
                T.gemm(dKK_sh, A_sh, dKb_f)
                T.sync_threads()

                # dK_intra = dQK_raw^T @ Q_hat + dKK^T @ (beta * K_hat)
                T.copy(Q_hat[bx, hx, cx * BT : (cx + 1) * BT, kb * BK : (kb + 1) * BK], A_sh)
                T.sync_threads()
                T.clear(dK_intra_f)
                T.gemm(dQK_sh, A_sh, dK_intra_f, transpose_A=True)
                T.sync_threads()

                for i, d in T.Parallel(BT, BK):
                    A_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d]) * beta_s[i])
                T.sync_threads()
                T.gemm(dKK_sh, A_sh, dK_intra_f, transpose_A=True)
                T.sync_threads()

                if use_decay:
                    for i, d in T.Parallel(BT, BK):
                        kv = T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
                        red_s[i, d] = dKd_f[i, d] * kv * ed_s[i]
                    T.sync_threads()
                    T.clear(pkd_f)
                    for d in T.serial(BK):
                        for i in T.Parallel(BT):
                            pkd_f[i] = pkd_f[i] + red_s[i, d]
                    for i in T.Parallel(BT):
                        pkd_row_s[i] = pkd_f[i]
                        dg_acc_f[i] = dg_acc_f[i] - pkd_f[i]
                    T.sync_threads()
                    for i in T.serial(BT):
                        dg_end_pkd_v = dg_end_pkd_v + pkd_row_s[i]
                    T.sync_threads()

                for i, d in T.Parallel(BT, BK):
                    kv = T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
                    dk_beta_val = dK_beta_g[bx, hx, t_base + i, k_base + d] * eg_s[i] + dKb_f[i, d]
                    dk_val = dK_intra_f[i, d] + dKd_f[i, d] * ed_s[i] + dk_beta_val * beta_s[i]
                    red_s[i, d] = dk_beta_val * kv
                    if use_qk_l2norm:
                        tmp_s[i, k_base + d] = dk_val
                    else:
                        t = t_base + i
                        if t < S:
                            dK_out[bx, t, hx, k_base + d] = T.Cast(ts, dk_val)
                T.sync_threads()
                for d in T.serial(BK):
                    for i in T.Parallel(BT):
                        dbeta_acc_f[i] = dbeta_acc_f[i] + red_s[i, d]
                if use_qk_l2norm:
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        kn = T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
                        red_s[i, d] = tmp_s[i, k_base + d] * kn
                    T.sync_threads()
                    for d in T.serial(BK):
                        for i in T.Parallel(BT):
                            dot_acc_f[i] = dot_acc_f[i] + red_s[i, d]
                T.sync_threads()

            if use_qk_l2norm:
                for i in T.Parallel(BT):
                    dot_s[i] = dot_acc_f[i]
                T.sync_threads()
                for i, d in T.Parallel(BT, Dq):
                    t = t_base + i
                    if t < S:
                        kn = T.Cast(accum, K_hat[bx, hx, t_base + i, d])
                        dK_out[bx, t, hx, d] = T.Cast(ts, k_inv_s[i] * (tmp_s[i, d] - kn * dot_s[i]))

            # Write dBeta and suffix-sum dDecay
            for i in T.Parallel(BT):
                t = t_base + i
                if t < S:
                    dBeta_out[bx, t, hx] = T.Cast(ts, dbeta_acc_f[i])

            if use_decay:
                for i in T.Parallel(BT):
                    dg_a_s[i] = T.if_then_else(i == BT - 1, dg_acc_f[i] + dg_end_pkd_v, dg_acc_f[i])
                T.sync_threads()
                # Ping-pong Hillis-Steele suffix sum in SMEM (zero RMW hazard).
                for i in T.Parallel(BT):
                    dg_b_s[i] = T.if_then_else(i + 1 < BT, dg_a_s[i] + dg_a_s[T.min(i + 1, BT - 1)], dg_a_s[i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    dg_a_s[i] = T.if_then_else(i + 2 < BT, dg_b_s[i] + dg_b_s[T.min(i + 2, BT - 1)], dg_b_s[i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    dg_b_s[i] = T.if_then_else(i + 4 < BT, dg_a_s[i] + dg_a_s[T.min(i + 4, BT - 1)], dg_a_s[i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    dg_a_s[i] = T.if_then_else(i + 8 < BT, dg_b_s[i] + dg_b_s[T.min(i + 8, BT - 1)], dg_b_s[i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    dg_b_s[i] = T.if_then_else(i + 16 < BT, dg_a_s[i] + dg_a_s[T.min(i + 16, BT - 1)], dg_a_s[i])
                T.sync_threads()
                if BT == 64:
                    for i in T.Parallel(BT):
                        dg_a_s[i] = T.if_then_else(i + 32 < BT, dg_b_s[i] + dg_b_s[T.min(i + 32, BT - 1)], dg_b_s[i])
                    T.sync_threads()
                else:
                    for i in T.Parallel(BT):
                        dg_a_s[i] = dg_b_s[i]
                    T.sync_threads()
                for i in T.Parallel(BT):
                    t = t_base + i
                    if t < S:
                        dDecay_out[bx, t, hx] = T.Cast(ts, dg_a_s[i])
            else:
                for i in T.Parallel(BT):
                    t = t_base + i
                    if t < S:
                        dDecay_out[bx, t, hx] = T.Cast(ts, 0.0)

    return gdr_chunk_bwd_dqk


# ==============================================================================
# FAST SERIAL RECURRENT PATH (S <= 16 OR SMALL / UNALIGNED Dq, Dv)
# ==============================================================================


def make_fwd_states_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    softmax_scale: float,
    use_decay: bool,
    use_qk_l2norm: bool,
    dtype,
    num_qk_heads: int | None = None,
    threads: int = 128,
):
    """Build the TileLang serial forward prim_func for short / small-dim GDR scans."""
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, H, Dq, Dv = batch, seq_len, num_heads, qk_head_dim, v_head_dim
    Hq = H if num_qk_heads is None else num_qk_heads
    ratio = H // Hq
    HS = S + 1 + (S % 2)
    scale = float(softmax_scale)

    @T.prim_func
    def gdr_fwd_states(
        Q: T.Tensor((B, S, Hq, Dq), ts),
        K: T.Tensor((B, S, Hq, Dq), ts),
        V: T.Tensor((B, S, H, Dv), ts),
        Beta: T.Tensor((B, S, H), ts),
        Decay: T.Tensor((B, S, H), ts),
        H0: T.Tensor((B, H, Dq, Dv), accum),
        O: T.Tensor((B, S, H, Dv), ts),
        Hf: T.Tensor((B, H, Dq, Dv), accum),
        HScan: T.Tensor((B, HS, H, Dq, Dv), accum),
    ):
        with T.Kernel(H, B, threads=threads) as (hx, bx):
            qh = hx // ratio
            q_norm_v = T.alloc_var(accum)
            k_norm_v = T.alloc_var(accum)
            inv_q_v = T.alloc_var(accum)
            inv_k_v = T.alloc_var(accum)
            beta_v = T.alloc_var(accum)
            g_exp_v = T.alloc_var(accum)

            h_state = T.alloc_fragment((Dq, Dv), accum)
            prod_2d = T.alloc_fragment((Dq, Dv), accum)
            q_raw_s = T.alloc_shared((Dq,), accum)
            k_raw_s = T.alloc_shared((Dq,), accum)
            q_s = T.alloc_shared((Dq,), accum)
            k_s = T.alloc_shared((Dq,), accum)
            v_s = T.alloc_shared((Dv,), accum)
            k_state_s = T.alloc_shared((Dv,), accum)
            delta_s = T.alloc_shared((Dv,), accum)
            k_state = T.alloc_fragment((Dv,), accum)
            out_acc = T.alloc_fragment((Dv,), accum)

            for i, j in T.Parallel(Dq, Dv):
                h_state[i, j] = H0[bx, hx, i, j]
                HScan[bx, 0, hx, i, j] = h_state[i, j]

            for t in T.serial(S):
                for i in T.Parallel(Dq):
                    q_raw_s[i] = T.Cast(accum, Q[bx, t, qh, i])
                    k_raw_s[i] = T.Cast(accum, K[bx, t, qh, i])
                for j in T.Parallel(Dv):
                    v_s[j] = T.Cast(accum, V[bx, t, hx, j])
                T.sync_threads()

                if use_qk_l2norm:
                    q_norm_v = 0.0
                    k_norm_v = 0.0
                    for i in T.serial(Dq):
                        q_norm_v = q_norm_v + q_raw_s[i] * q_raw_s[i]
                        k_norm_v = k_norm_v + k_raw_s[i] * k_raw_s[i]
                    inv_q_v = 1.0 / T.sqrt(q_norm_v + 1e-6)
                    inv_k_v = 1.0 / T.sqrt(k_norm_v + 1e-6)
                    for i in T.Parallel(Dq):
                        q_s[i] = q_raw_s[i] * inv_q_v * scale
                        k_s[i] = k_raw_s[i] * inv_k_v
                else:
                    for i in T.Parallel(Dq):
                        q_s[i] = q_raw_s[i] * scale
                        k_s[i] = k_raw_s[i]
                T.sync_threads()

                beta_v = T.Cast(accum, Beta[bx, t, hx])
                if use_decay:
                    g_exp_v = T.exp(T.Cast(accum, Decay[bx, t, hx]))
                else:
                    g_exp_v = 1.0

                for i, j in T.Parallel(Dq, Dv):
                    h_state[i, j] = h_state[i, j] * g_exp_v
                    prod_2d[i, j] = h_state[i, j] * k_s[i]
                T.reduce_sum(prod_2d, k_state, dim=0, clear=True)
                for j in T.Parallel(Dv):
                    k_state_s[j] = k_state[j]
                T.sync_threads()

                for j in T.Parallel(Dv):
                    delta_s[j] = beta_v * (v_s[j] - k_state_s[j])
                T.sync_threads()

                for i, j in T.Parallel(Dq, Dv):
                    h_state[i, j] = h_state[i, j] + k_s[i] * delta_s[j]
                    prod_2d[i, j] = h_state[i, j] * q_s[i]
                T.reduce_sum(prod_2d, out_acc, dim=0, clear=True)

                for j in T.Parallel(Dv):
                    O[bx, t, hx, j] = T.Cast(ts, out_acc[j])
                for i, j in T.Parallel(Dq, Dv):
                    HScan[bx, t + 1, hx, i, j] = h_state[i, j]
                T.sync_threads()

            for i, j in T.Parallel(Dq, Dv):
                Hf[bx, hx, i, j] = h_state[i, j]

    return gdr_fwd_states


def make_bwd_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    softmax_scale: float,
    use_decay: bool,
    use_qk_l2norm: bool,
    dtype,
    num_qk_heads: int | None = None,
    threads: int = 128,
):
    """Build the TileLang serial backward prim_func for short / small-dim GDR scans."""
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, H, Dq, Dv = batch, seq_len, num_heads, qk_head_dim, v_head_dim
    Hq = H if num_qk_heads is None else num_qk_heads
    ratio = H // Hq
    HS = S + 1 + (S % 2)
    scale = float(softmax_scale)

    @T.prim_func
    def gdr_bwd(
        Q: T.Tensor((B, S, Hq, Dq), ts),
        K: T.Tensor((B, S, Hq, Dq), ts),
        V: T.Tensor((B, S, H, Dv), ts),
        Beta: T.Tensor((B, S, H), ts),
        Decay: T.Tensor((B, S, H), ts),
        HScan: T.Tensor((B, HS, H, Dq, Dv), accum),
        dO: T.Tensor((B, S, H, Dv), ts),
        dH_final: T.Tensor((B, H, Dq, Dv), accum),
        dQ: T.Tensor((B, S, H, Dq), ts),
        dK: T.Tensor((B, S, H, Dq), ts),
        dV: T.Tensor((B, S, H, Dv), ts),
        dBeta: T.Tensor((B, S, H), ts),
        dDecay: T.Tensor((B, S, H), ts),
        dH0: T.Tensor((B, H, Dq, Dv), accum),
    ):
        with T.Kernel(H, B, threads=threads) as (hx, bx):
            tid = T.get_thread_binding(0)
            qh = hx // ratio
            q_norm_v = T.alloc_var(accum)
            k_norm_v = T.alloc_var(accum)
            inv_q_v = T.alloc_var(accum)
            inv_k_v = T.alloc_var(accum)
            beta_v = T.alloc_var(accum)
            g_exp_v = T.alloc_var(accum)
            dbeta_acc_v = T.alloc_var(accum)
            dg_acc_v = T.alloc_var(accum)
            dotq_v = T.alloc_var(accum)
            dotk_v = T.alloc_var(accum)

            dh = T.alloc_fragment((Dq, Dv), accum)
            dh_pre = T.alloc_fragment((Dq, Dv), accum)
            h_prev = T.alloc_fragment((Dq, Dv), accum)
            prod_2d = T.alloc_fragment((Dq, Dv), accum)

            q_raw_s = T.alloc_shared((Dq,), accum)
            k_raw_s = T.alloc_shared((Dq,), accum)
            q_s = T.alloc_shared((Dq,), accum)
            k_s = T.alloc_shared((Dq,), accum)
            v_s = T.alloc_shared((Dv,), accum)
            do_s = T.alloc_shared((Dv,), accum)
            kv_mem_s = T.alloc_shared((Dv,), accum)
            delta_s = T.alloc_shared((Dv,), accum)
            ddelta_s = T.alloc_shared((Dv,), accum)
            dkv_s = T.alloc_shared((Dv,), accum)
            dv_s = T.alloc_shared((Dv,), accum)
            dq_s = T.alloc_shared((Dq,), accum)
            dk1_s = T.alloc_shared((Dq,), accum)
            dk_s = T.alloc_shared((Dq,), accum)
            dg_rows_s = T.alloc_shared((Dq,), accum)

            kv_mem_f = T.alloc_fragment((Dv,), accum)
            dq_f = T.alloc_fragment((Dq,), accum)
            dk1_f = T.alloc_fragment((Dq,), accum)
            ddelta_f = T.alloc_fragment((Dv,), accum)
            dk2_f = T.alloc_fragment((Dq,), accum)
            dg_rows_f = T.alloc_fragment((Dq,), accum)

            for i, j in T.Parallel(Dq, Dv):
                dh[i, j] = dH_final[bx, hx, i, j]

            for t_iter in T.serial(S):
                t = S - 1 - t_iter
                for i in T.Parallel(Dq):
                    q_raw_s[i] = T.Cast(accum, Q[bx, t, qh, i])
                    k_raw_s[i] = T.Cast(accum, K[bx, t, qh, i])
                for j in T.Parallel(Dv):
                    v_s[j] = T.Cast(accum, V[bx, t, hx, j])
                    do_s[j] = T.Cast(accum, dO[bx, t, hx, j])
                T.sync_threads()

                if use_qk_l2norm:
                    q_norm_v = 0.0
                    k_norm_v = 0.0
                    for i in T.serial(Dq):
                        q_norm_v = q_norm_v + q_raw_s[i] * q_raw_s[i]
                        k_norm_v = k_norm_v + k_raw_s[i] * k_raw_s[i]
                    inv_q_v = 1.0 / T.sqrt(q_norm_v + 1e-6)
                    inv_k_v = 1.0 / T.sqrt(k_norm_v + 1e-6)
                    for i in T.Parallel(Dq):
                        q_s[i] = q_raw_s[i] * inv_q_v
                        k_s[i] = k_raw_s[i] * inv_k_v
                else:
                    inv_q_v = 1.0
                    inv_k_v = 1.0
                    for i in T.Parallel(Dq):
                        q_s[i] = q_raw_s[i]
                        k_s[i] = k_raw_s[i]
                T.sync_threads()

                beta_v = T.Cast(accum, Beta[bx, t, hx])
                if use_decay:
                    g_exp_v = T.exp(T.Cast(accum, Decay[bx, t, hx]))
                else:
                    g_exp_v = 1.0

                for i, j in T.Parallel(Dq, Dv):
                    h_prev[i, j] = HScan[bx, t, hx, i, j]
                    prod_2d[i, j] = h_prev[i, j] * g_exp_v * k_s[i]
                T.reduce_sum(prod_2d, kv_mem_f, dim=0, clear=True)
                for j in T.Parallel(Dv):
                    kv_mem_s[j] = kv_mem_f[j]
                T.sync_threads()

                for j in T.Parallel(Dv):
                    delta_s[j] = beta_v * (v_s[j] - kv_mem_s[j])
                T.sync_threads()

                for i, j in T.Parallel(Dq, Dv):
                    prod_2d[i, j] = HScan[bx, t + 1, hx, i, j] * do_s[j]
                T.reduce_sum(prod_2d, dq_f, dim=1, clear=True)
                for i in T.Parallel(Dq):
                    dq_s[i] = dq_f[i] * scale

                for i, j in T.Parallel(Dq, Dv):
                    dh_pre[i, j] = dh[i, j] + q_s[i] * scale * do_s[j]
                    prod_2d[i, j] = dh_pre[i, j] * delta_s[j]
                T.reduce_sum(prod_2d, dk1_f, dim=1, clear=True)
                for i in T.Parallel(Dq):
                    dk1_s[i] = dk1_f[i]

                for i, j in T.Parallel(Dq, Dv):
                    prod_2d[i, j] = dh_pre[i, j] * k_s[i]
                T.reduce_sum(prod_2d, ddelta_f, dim=0, clear=True)
                for j in T.Parallel(Dv):
                    ddelta_s[j] = ddelta_f[j]
                T.sync_threads()

                for j in T.Parallel(Dv):
                    dv_s[j] = ddelta_s[j] * beta_v
                    dkv_s[j] = -ddelta_s[j] * beta_v
                dbeta_acc_v = 0.0
                for j in T.serial(Dv):
                    dbeta_acc_v = dbeta_acc_v + ddelta_s[j] * (v_s[j] - kv_mem_s[j])
                T.sync_threads()

                for i, j in T.Parallel(Dq, Dv):
                    dh_pre[i, j] = dh_pre[i, j] + dkv_s[j] * k_s[i]
                    prod_2d[i, j] = dkv_s[j] * h_prev[i, j] * g_exp_v
                T.reduce_sum(prod_2d, dk2_f, dim=1, clear=True)
                for i in T.Parallel(Dq):
                    dk_s[i] = dk1_s[i] + dk2_f[i]
                T.sync_threads()

                dg_acc_v = 0.0
                if use_decay:
                    for i, j in T.Parallel(Dq, Dv):
                        prod_2d[i, j] = dh_pre[i, j] * h_prev[i, j]
                    T.reduce_sum(prod_2d, dg_rows_f, dim=1, clear=True)
                    for i in T.Parallel(Dq):
                        dg_rows_s[i] = dg_rows_f[i]
                    T.sync_threads()
                    for i in T.serial(Dq):
                        dg_acc_v = dg_acc_v + dg_rows_s[i]

                if use_qk_l2norm:
                    dotq_v = 0.0
                    dotk_v = 0.0
                    for i in T.serial(Dq):
                        dotq_v = dotq_v + dq_s[i] * q_s[i]
                        dotk_v = dotk_v + dk_s[i] * k_s[i]
                    for i in T.Parallel(Dq):
                        dQ[bx, t, hx, i] = T.Cast(ts, inv_q_v * (dq_s[i] - q_s[i] * dotq_v))
                        dK[bx, t, hx, i] = T.Cast(ts, inv_k_v * (dk_s[i] - k_s[i] * dotk_v))
                else:
                    for i in T.Parallel(Dq):
                        dQ[bx, t, hx, i] = T.Cast(ts, dq_s[i])
                        dK[bx, t, hx, i] = T.Cast(ts, dk_s[i])

                for j in T.Parallel(Dv):
                    dV[bx, t, hx, j] = T.Cast(ts, dv_s[j])
                if tid == 0:
                    dBeta[bx, t, hx] = T.Cast(ts, dbeta_acc_v)
                    if use_decay:
                        dDecay[bx, t, hx] = T.Cast(ts, dg_acc_v * g_exp_v)
                    else:
                        dDecay[bx, t, hx] = T.Cast(ts, 0.0)

                for i, j in T.Parallel(Dq, Dv):
                    dh[i, j] = dh_pre[i, j] * g_exp_v
                T.sync_threads()

            for i, j in T.Parallel(Dq, Dv):
                dH0[bx, hx, i, j] = dh[i, j]

    return gdr_bwd


# ==============================================================================
# BLACKWELL SM100/SM103 TMEM + TCGEN05 CHUNKED WY GDR KERNELS (FWD + BWD)
# ==============================================================================


def _validate_sm100_tmem_gdr_args(
    *,
    ts: str,
    block_t: int,
    qk_head_dim: int,
    v_head_dim: int,
    kernel_name: str,
) -> None:
    """Validate Blackwell SM100 TMEM + ``tcgen05`` invariants for chunked GDR kernels."""
    if ts not in ("float16", "bfloat16"):
        raise ValueError(f"{kernel_name} supports float16/bfloat16 only, got {ts!r}.")
    if int(block_t) != 64:
        raise ValueError(f"{kernel_name} requires block_t == 64, got {block_t}.")
    if int(qk_head_dim) not in (64, 128):
        raise ValueError(f"{kernel_name} requires qk_head_dim in (64, 128), got {qk_head_dim}.")
    if int(v_head_dim) < 64 or (int(v_head_dim) % 64) != 0:
        raise ValueError(f"{kernel_name} requires v_head_dim >= 64 and divisible by 64, got {v_head_dim}.")


def make_chunk_wy_prep_sm100_tmem_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_qk_heads: int,
    num_value_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    block_t: int,
    softmax_scale: float,
    use_decay: bool,
    use_qk_l2norm: bool,
    dtype,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Stage 1: WY preparation + exact FP32 ``(I + A)^{-1}``.

    Uses dual uniform 64-row TMEM accumulators (``A_tmem``, ``B_tmem`` <= 128 cols ->
    4 CTAs/SM), dedicated phase-tracked mbarriers (``p ^= 1``), 1024B-aligned SMEM
    tiles (58 KiB raw / <= 50 KiB merged -> 3-4 CTAs/SM, 2D tiles first, packed 1D
    ``aux_s`` last), ``T.use_swizzle(16)``, zero-sync column-independent 16x16
    forward substitution (eliminating 14 CTA barriers + 8.4x fewer FMAs), dead
    upper-right ``A_s[0:32, 32:64]`` scratch reuse (eliminating ``M_s``), resident
    ``K_sh`` reuse across Steps 3->6 (halving ``K_hat`` reloads), precomputed 1D
    ``beta * exp2(g)`` (128x fewer SFU ops), and overlapped dual-TMEM ``W``/``U``
    ``tcgen05`` pipelining.

    Grid: ``T.Kernel(NC, H_v, B, threads=128)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, Hq, Hv, Dq, Dv = (
        int(batch),
        int(seq_len),
        int(num_qk_heads),
        int(num_value_heads),
        int(qk_head_dim),
        int(v_head_dim),
    )
    BT = int(block_t)
    _validate_sm100_tmem_gdr_args(
        ts=ts,
        block_t=BT,
        qk_head_dim=Dq,
        v_head_dim=Dv,
        kernel_name="gdr_chunk_wy_prep_sm100_tmem",
    )
    NC = (S + BT - 1) // BT
    S_pad = NC * BT
    ratio = Hv // Hq
    scale = float(softmax_scale)
    BK = 64
    BV = 64
    N32 = BT // 32
    s_aligned = (S % BT) == 0
    is_128x128 = (Dq == 128) and (Dv == 128)
    is_64x64 = (Dq == 64) and (Dv == 64)
    use_dual_tmem = is_128x128 or is_64x64
    log2e = _LOG2E
    exp_cap_log2 = _EXP_CAP * _LOG2E

    @T.prim_func
    def gdr_chunk_wy_prep_sm100_tmem(
        Q: T.Tensor((B, S, Hq, Dq), ts),
        K: T.Tensor((B, S, Hq, Dq), ts),
        V: T.Tensor((B, S, Hv, Dv), ts),
        Beta: T.Tensor((B, S, Hv), ts),
        Decay: T.Tensor((B, S, Hv), ts),
        W: T.Tensor((B, Hv, S_pad, Dq), ts),
        U: T.Tensor((B, Hv, S_pad, Dv), ts),
        G_cs: T.Tensor((B, Hv, S_pad), accum),
        T_mat: T.Tensor((B, Hv, S_pad, BT), accum),
        K_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        Q_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        Q_inv: T.Tensor((B, Hv, S_pad), accum),
        K_inv: T.Tensor((B, Hv, S_pad), accum),
    ):
        with T.Kernel(NC, Hv, B, threads=threads) as (cx, hx, bx):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            qh = hx // ratio
            t_base = cx * BT

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples; total 58 KiB raw)
            # Dead upper-right quadrant A_s[0:32, 32:64] serves as Step-5 merge scratch (zero M_s).
            A_s = T.alloc_shared((BT, BT), accum)
            T_s = T.alloc_shared((BT, BT), accum)
            T_sh = T.alloc_shared((BT, BT), ts)
            K_sh = T.alloc_shared((BT, BK), ts)
            KB_sh = T.alloc_shared((BT, BK), ts)

            # Auxiliary 1D SMEM packed into 1024B-aligned 2D buffer LAST:
            # aux_s: [0]=beta, [1]=g_a/g_cs, [2]=g_b, [3]=q_inv, [4]=k_inv, [5]=beta_eg, [6]=g_log2 (2 KiB)
            aux_s = T.alloc_shared((8, BT), accum)

            # Uniform 64-row Blackwell TMEM accumulators (<= 128 cols -> 4 CTAs/SM) + dedicated mbarriers
            A_tmem = T.alloc_tmem((BT, BT), accum)
            if use_dual_tmem:
                B_tmem = T.alloc_tmem((BT, BT), accum)
            mbar_a = T.alloc_barrier(1)
            mbar_w0 = T.alloc_barrier(1)
            mbar_u0 = T.alloc_barrier(1)
            p_a = T.alloc_var("int32")
            p_a = 0
            p_w0 = T.alloc_var("int32")
            p_w0 = 0
            p_u0 = T.alloc_var("int32")
            p_u0 = 0
            if is_128x128:
                mbar_w1 = T.alloc_barrier(1)
                mbar_u1 = T.alloc_barrier(1)
                p_w1 = T.alloc_var("int32")
                p_w1 = 0
                p_u1 = T.alloc_var("int32")
                p_u1 = 0

            inv_acc = T.alloc_var(accum)

            # Register fragments (single sq_f saves 32 regs/thr; no row_acc needed)
            A_frag = T.alloc_fragment((BT, BT), accum)
            M1_f = T.alloc_fragment((N32 * 16, 16), accum)
            M2_f = T.alloc_fragment((32, 32), accum)
            if use_qk_l2norm:
                sq_f = T.alloc_fragment((BT, BK), accum)
                norm_f = T.alloc_fragment((BT,), accum)
                q_sum_f = T.alloc_fragment((BT,), accum)
                k_sum_f = T.alloc_fragment((BT,), accum)

            # 1. Load beta & decay; compute chunk prefix sum G_cs via Hillis-Steele ping-pong.
            for i in T.Parallel(BT):
                t = t_base + i
                in_b = t < S
                aux_s[0, i] = T.if_then_else(in_b, T.Cast(accum, Beta[bx, T.min(t, S - 1), hx]), 0.0)
                if use_decay:
                    aux_s[1, i] = T.if_then_else(in_b, T.Cast(accum, Decay[bx, T.min(t, S - 1), hx]), 0.0)
                else:
                    aux_s[1, i] = 0.0
            T.sync_threads()

            if use_decay:
                for i in T.Parallel(BT):
                    aux_s[2, i] = T.if_then_else(i >= 1, aux_s[1, i] + aux_s[1, T.max(i - 1, 0)], aux_s[1, i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    aux_s[1, i] = T.if_then_else(i >= 2, aux_s[2, i] + aux_s[2, T.max(i - 2, 0)], aux_s[2, i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    aux_s[2, i] = T.if_then_else(i >= 4, aux_s[1, i] + aux_s[1, T.max(i - 4, 0)], aux_s[1, i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    aux_s[1, i] = T.if_then_else(i >= 8, aux_s[2, i] + aux_s[2, T.max(i - 8, 0)], aux_s[2, i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    aux_s[2, i] = T.if_then_else(i >= 16, aux_s[1, i] + aux_s[1, T.max(i - 16, 0)], aux_s[1, i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    aux_s[1, i] = T.if_then_else(i >= 32, aux_s[2, i] + aux_s[2, T.max(i - 32, 0)], aux_s[2, i])
                T.sync_threads()

            for i in T.Parallel(BT):
                g_val = aux_s[1, i]
                G_cs[bx, hx, t_base + i] = g_val
                if use_decay:
                    g_l2 = g_val * log2e
                    aux_s[6, i] = g_l2
                    aux_s[5, i] = aux_s[0, i] * T.exp2(T.min(g_l2, exp_cap_log2))
                else:
                    aux_s[6, i] = 0.0
                    aux_s[5, i] = aux_s[0, i]

            # 2. Compute L2 norms of Q and K across tiled Dq using single sq_f fragment.
            if use_qk_l2norm:
                T.clear(q_sum_f)
                T.clear(k_sum_f)
                for kb in T.serial(Dq // BK):
                    k_base = kb * BK
                    if s_aligned:
                        for i, d in T.Parallel(BT, BK):
                            qv = T.Cast(accum, Q[bx, t_base + i, qh, k_base + d])
                            sq_f[i, d] = qv * qv
                        T.reduce_sum(sq_f, norm_f, dim=1, clear=True)
                        for i in T.Parallel(BT):
                            q_sum_f[i] = q_sum_f[i] + norm_f[i]
                        for i, d in T.Parallel(BT, BK):
                            kv = T.Cast(accum, K[bx, t_base + i, qh, k_base + d])
                            sq_f[i, d] = kv * kv
                        T.reduce_sum(sq_f, norm_f, dim=1, clear=True)
                        for i in T.Parallel(BT):
                            k_sum_f[i] = k_sum_f[i] + norm_f[i]
                    else:
                        for i, d in T.Parallel(BT, BK):
                            t = t_base + i
                            in_b = t < S
                            qv = T.if_then_else(in_b, T.Cast(accum, Q[bx, T.min(t, S - 1), qh, k_base + d]), 0.0)
                            sq_f[i, d] = qv * qv
                        T.reduce_sum(sq_f, norm_f, dim=1, clear=True)
                        for i in T.Parallel(BT):
                            q_sum_f[i] = q_sum_f[i] + norm_f[i]
                        for i, d in T.Parallel(BT, BK):
                            t = t_base + i
                            in_b = t < S
                            kv = T.if_then_else(in_b, T.Cast(accum, K[bx, T.min(t, S - 1), qh, k_base + d]), 0.0)
                            sq_f[i, d] = kv * kv
                        T.reduce_sum(sq_f, norm_f, dim=1, clear=True)
                        for i in T.Parallel(BT):
                            k_sum_f[i] = k_sum_f[i] + norm_f[i]
                for i in T.Parallel(BT):
                    t = t_base + i
                    in_b = t < S
                    qi = T.if_then_else(in_b, 1.0 / T.sqrt(q_sum_f[i] + 1e-6), 1.0)
                    ki = T.if_then_else(in_b, 1.0 / T.sqrt(k_sum_f[i] + 1e-6), 1.0)
                    aux_s[3, i] = qi
                    aux_s[4, i] = ki
                    Q_inv[bx, hx, t_base + i] = qi
                    K_inv[bx, hx, t_base + i] = ki
            else:
                for i in T.Parallel(BT):
                    aux_s[3, i] = 1.0
                    aux_s[4, i] = 1.0
                    Q_inv[bx, hx, t_base + i] = 1.0
                    K_inv[bx, hx, t_base + i] = 1.0
            T.sync_threads()

            # 3. Store Q_hat directly, pack K_sh & KB_sh, and overlap K_hat store with A = (beta * K_hat) @ K_hat^T.
            # Leaves last kb slice of K_hat resident in K_sh through Steps 4-5 for Step 6 reuse.
            for kb in T.serial(Dq // BK):
                k_base = kb * BK
                if s_aligned:
                    for i, d in T.Parallel(BT, BK):
                        qv = T.Cast(accum, Q[bx, t_base + i, qh, k_base + d]) * aux_s[3, i] * scale
                        kv = T.Cast(accum, K[bx, t_base + i, qh, k_base + d]) * aux_s[4, i]
                        Q_hat[bx, hx, t_base + i, k_base + d] = T.Cast(ts, qv)
                        K_sh[i, d] = T.Cast(ts, kv)
                        KB_sh[i, d] = T.Cast(ts, kv * aux_s[0, i])
                else:
                    for i, d in T.Parallel(BT, BK):
                        t = t_base + i
                        in_b = t < S
                        qv = T.if_then_else(
                            in_b,
                            T.Cast(accum, Q[bx, T.min(t, S - 1), qh, k_base + d]) * aux_s[3, i] * scale,
                            0.0,
                        )
                        kv = T.if_then_else(
                            in_b,
                            T.Cast(accum, K[bx, T.min(t, S - 1), qh, k_base + d]) * aux_s[4, i],
                            0.0,
                        )
                        Q_hat[bx, hx, t_base + i, k_base + d] = T.Cast(ts, qv)
                        K_sh[i, d] = T.Cast(ts, kv)
                        KB_sh[i, d] = T.Cast(ts, kv * aux_s[0, i])
                T.sync_threads()
                T.tcgen05_gemm(KB_sh, K_sh, A_tmem, transpose_B=True, clear_accum=(kb == 0), mbar=mbar_a[0])
                for i, d in T.Parallel(BT, BK):
                    K_hat[bx, hx, t_base + i, k_base + d] = K_sh[i, d]
                T.mbarrier_wait_parity(mbar_a[0], p_a)
                p_a = p_a ^ 1
                T.sync_threads()

            # 4. Drain A_tmem and mask strictly lower-triangular with causal decay -> A_s (FP32).
            T.copy(A_tmem, A_frag)
            for i, j in T.Parallel(BT, BT):
                valid_pair = i > j
                if use_decay:
                    diff_l2 = T.if_then_else(valid_pair, T.min(aux_s[6, i] - aux_s[6, j], exp_cap_log2), -115.0)
                    A_s[i, j] = T.if_then_else(valid_pair, A_frag[i, j] * T.exp2(diff_l2), 0.0)
                else:
                    A_s[i, j] = T.if_then_else(valid_pair, A_frag[i, j], 0.0)
                T_s[i, j] = T.if_then_else(i == j, 1.0, 0.0)
            T.sync_threads()

            # 5a. Exact IEEE FP32 16x16 unit lower-triangular inversion (column-independent: zero inter-row syncs!).
            if tid < 64:
                b_inv = tid // 16
                c_inv = tid % 16
                for r0 in T.serial(15):
                    r_inv = r0 + 1
                    if c_inv < r_inv:
                        inv_acc = -A_s[b_inv * 16 + r_inv, b_inv * 16 + c_inv]
                        for m0 in T.serial(r_inv - c_inv - 1):
                            m = c_inv + 1 + m0
                            a_im = A_s[b_inv * 16 + r_inv, b_inv * 16 + m]
                            t_mc = T_s[b_inv * 16 + m, b_inv * 16 + c_inv]
                            inv_acc = inv_acc - a_im * t_mc
                        T_s[b_inv * 16 + r_inv, b_inv * 16 + c_inv] = inv_acc
            T.sync_threads()

            # 5b. 16->32 block merge using dead upper-right A_s[0:32, 32:48] as scratch (zero M_s).
            T.clear(M1_f)
            for m in T.serial(16):
                for rc, c in T.Parallel(N32 * 16, 16):
                    b = rc // 16
                    r = rc % 16
                    M1_f[rc, c] = M1_f[rc, c] + A_s[b * 32 + 16 + r, b * 32 + m] * T_s[b * 32 + m, b * 32 + c]
            for rc, c in T.Parallel(N32 * 16, 16):
                A_s[rc, 32 + c] = M1_f[rc, c]
            T.sync_threads()
            T.clear(M1_f)
            for m in T.serial(16):
                for rc, c in T.Parallel(N32 * 16, 16):
                    b = rc // 16
                    r = rc % 16
                    M1_f[rc, c] = M1_f[rc, c] - T_s[b * 32 + 16 + r, b * 32 + 16 + m] * A_s[b * 16 + m, 32 + c]
            for rc, c in T.Parallel(N32 * 16, 16):
                b = rc // 16
                r = rc % 16
                T_s[b * 32 + 16 + r, b * 32 + c] = M1_f[rc, c]
            T.sync_threads()

            # 5c. 32->64 block merge using dead upper-right A_s[0:32, 32:64] as scratch.
            T.clear(M2_f)
            for m in T.serial(32):
                for r, c in T.Parallel(32, 32):
                    M2_f[r, c] = M2_f[r, c] + A_s[32 + r, m] * T_s[m, c]
            for r, c in T.Parallel(32, 32):
                A_s[r, 32 + c] = M2_f[r, c]
            T.sync_threads()
            T.clear(M2_f)
            for m in T.serial(32):
                for r, c in T.Parallel(32, 32):
                    M2_f[r, c] = M2_f[r, c] - T_s[32 + r, 32 + m] * A_s[m, 32 + c]
            for r, c in T.Parallel(32, 32):
                T_s[32 + r, c] = M2_f[r, c]
            T.sync_threads()

            for i, j in T.Parallel(BT, BT):
                T_mat[bx, hx, t_base + i, j] = T_s[i, j]
                T_sh[i, j] = T.Cast(ts, T_s[i, j])

            # 6 & 7. Overlapped dual-TMEM WY factors W = T @ (beta * exp(g) * K_hat) and U = T @ (beta * V).
            if is_128x128:
                # K_sh still holds K_hat[:, 64:128] from Step 3; load only K_hat[:, 0:64] into KB_sh.
                for i, d in T.Parallel(BT, BK):
                    KB_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, hx, t_base + i, d]) * aux_s[5, i])
                    K_sh[i, d] = T.Cast(ts, T.Cast(accum, K_sh[i, d]) * aux_s[5, i])
                T.sync_threads()

                # Fire W0 -> A_tmem and W1 -> B_tmem back-to-back!
                T.tcgen05_gemm(T_sh, KB_sh, A_tmem, clear_accum=True, mbar=mbar_w0[0])
                T.tcgen05_gemm(T_sh, K_sh, B_tmem, clear_accum=True, mbar=mbar_w1[0])

                # Drain W0, store W[:, 0:64], load V[:, 0:64] * beta into KB_sh, fire U0 -> A_tmem!
                T.mbarrier_wait_parity(mbar_w0[0], p_w0)
                p_w0 = p_w0 ^ 1
                T.copy(A_tmem, A_frag)
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    KB_sh[i, d] = T.Cast(ts, A_frag[i, d])
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    W[bx, hx, t_base + i, d] = KB_sh[i, d]
                T.sync_threads()
                if s_aligned:
                    for i, d in T.Parallel(BT, BV):
                        KB_sh[i, d] = T.Cast(ts, T.Cast(accum, V[bx, t_base + i, hx, d]) * aux_s[0, i])
                else:
                    for i, d in T.Parallel(BT, BV):
                        t = t_base + i
                        vv = T.if_then_else(t < S, T.Cast(accum, V[bx, T.min(t, S - 1), hx, d]), 0.0)
                        KB_sh[i, d] = T.Cast(ts, vv * aux_s[0, i])
                T.sync_threads()
                T.tcgen05_gemm(T_sh, KB_sh, A_tmem, clear_accum=True, mbar=mbar_u0[0])

                # Overlapped with U0: drain W1, store W[:, 64:128], load V[:, 64:128] * beta into K_sh, fire U1!
                T.mbarrier_wait_parity(mbar_w1[0], p_w1)
                p_w1 = p_w1 ^ 1
                T.copy(B_tmem, A_frag)
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    K_sh[i, d] = T.Cast(ts, A_frag[i, d])
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    W[bx, hx, t_base + i, BK + d] = K_sh[i, d]
                T.sync_threads()
                if s_aligned:
                    for i, d in T.Parallel(BT, BV):
                        K_sh[i, d] = T.Cast(ts, T.Cast(accum, V[bx, t_base + i, hx, BV + d]) * aux_s[0, i])
                else:
                    for i, d in T.Parallel(BT, BV):
                        t = t_base + i
                        vv = T.if_then_else(t < S, T.Cast(accum, V[bx, T.min(t, S - 1), hx, BV + d]), 0.0)
                        K_sh[i, d] = T.Cast(ts, vv * aux_s[0, i])
                T.sync_threads()
                T.tcgen05_gemm(T_sh, K_sh, B_tmem, clear_accum=True, mbar=mbar_u1[0])

                # Overlapped with U1: drain U0 and store U[:, 0:64]!
                T.mbarrier_wait_parity(mbar_u0[0], p_u0)
                p_u0 = p_u0 ^ 1
                T.copy(A_tmem, A_frag)
                T.sync_threads()
                for i, d in T.Parallel(BT, BV):
                    KB_sh[i, d] = T.Cast(ts, A_frag[i, d])
                T.sync_threads()
                for i, d in T.Parallel(BT, BV):
                    U[bx, hx, t_base + i, d] = KB_sh[i, d]

                # Drain U1 and store U[:, 64:128]!
                T.mbarrier_wait_parity(mbar_u1[0], p_u1)
                p_u1 = p_u1 ^ 1
                T.copy(B_tmem, A_frag)
                T.sync_threads()
                for i, d in T.Parallel(BT, BV):
                    K_sh[i, d] = T.Cast(ts, A_frag[i, d])
                T.sync_threads()
                for i, d in T.Parallel(BT, BV):
                    U[bx, hx, t_base + i, BV + d] = K_sh[i, d]
            elif is_64x64:
                # K_sh still holds all of K_hat[:, 0:64]; load V[:, 0:64] * beta into KB_sh and fire W0 + U0 together!
                for i, d in T.Parallel(BT, BK):
                    K_sh[i, d] = T.Cast(ts, T.Cast(accum, K_sh[i, d]) * aux_s[5, i])
                if s_aligned:
                    for i, d in T.Parallel(BT, BV):
                        KB_sh[i, d] = T.Cast(ts, T.Cast(accum, V[bx, t_base + i, hx, d]) * aux_s[0, i])
                else:
                    for i, d in T.Parallel(BT, BV):
                        t = t_base + i
                        vv = T.if_then_else(t < S, T.Cast(accum, V[bx, T.min(t, S - 1), hx, d]), 0.0)
                        KB_sh[i, d] = T.Cast(ts, vv * aux_s[0, i])
                T.sync_threads()
                T.tcgen05_gemm(T_sh, K_sh, A_tmem, clear_accum=True, mbar=mbar_w0[0])
                T.tcgen05_gemm(T_sh, KB_sh, B_tmem, clear_accum=True, mbar=mbar_u0[0])
                T.mbarrier_wait_parity(mbar_w0[0], p_w0)
                p_w0 = p_w0 ^ 1
                T.copy(A_tmem, A_frag)
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    K_sh[i, d] = T.Cast(ts, A_frag[i, d])
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    W[bx, hx, t_base + i, d] = K_sh[i, d]
                T.mbarrier_wait_parity(mbar_u0[0], p_u0)
                p_u0 = p_u0 ^ 1
                T.copy(B_tmem, A_frag)
                T.sync_threads()
                for i, d in T.Parallel(BT, BV):
                    KB_sh[i, d] = T.Cast(ts, A_frag[i, d])
                T.sync_threads()
                for i, d in T.Parallel(BT, BV):
                    U[bx, hx, t_base + i, d] = KB_sh[i, d]
            else:
                T.sync_threads()
                for kb in T.serial(Dq // BK):
                    k_base = kb * BK
                    for i, d in T.Parallel(BT, BK):
                        kv = T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
                        KB_sh[i, d] = T.Cast(ts, kv * aux_s[5, i])
                    T.sync_threads()
                    T.tcgen05_gemm(T_sh, KB_sh, A_tmem, clear_accum=True, mbar=mbar_w0[0])
                    T.mbarrier_wait_parity(mbar_w0[0], p_w0)
                    p_w0 = p_w0 ^ 1
                    T.copy(A_tmem, A_frag)
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        K_sh[i, d] = T.Cast(ts, A_frag[i, d])
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        W[bx, hx, t_base + i, k_base + d] = K_sh[i, d]
                    T.sync_threads()

                for vb in T.serial(Dv // BV):
                    v_base = vb * BV
                    if s_aligned:
                        for i, d in T.Parallel(BT, BV):
                            vv = T.Cast(accum, V[bx, t_base + i, hx, v_base + d])
                            KB_sh[i, d] = T.Cast(ts, vv * aux_s[0, i])
                    else:
                        for i, d in T.Parallel(BT, BV):
                            t = t_base + i
                            in_b = t < S
                            vv = T.if_then_else(in_b, T.Cast(accum, V[bx, T.min(t, S - 1), hx, v_base + d]), 0.0)
                            KB_sh[i, d] = T.Cast(ts, vv * aux_s[0, i])
                    T.sync_threads()
                    T.tcgen05_gemm(T_sh, KB_sh, A_tmem, clear_accum=True, mbar=mbar_u0[0])
                    T.mbarrier_wait_parity(mbar_u0[0], p_u0)
                    p_u0 = p_u0 ^ 1
                    T.copy(A_tmem, A_frag)
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BV):
                        K_sh[i, d] = T.Cast(ts, A_frag[i, d])
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BV):
                        U[bx, hx, t_base + i, v_base + d] = K_sh[i, d]
                    T.sync_threads()

    return gdr_chunk_wy_prep_sm100_tmem


def make_chunk_state_recurrence_sm100_tmem_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_value_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    block_t: int,
    use_decay: bool,
    dtype,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Stage 2: inter-chunk state recurrence.

    Grid-aware 2-tier Blackwell ``tcgen05.mma`` dispatch with uniform TMEM rows
    (all ``tcgen05`` MMAs satisfy ``M in {64, 128}`` and ``N >= 64``):

    * ``m128`` (``BV = 128``, ``threads = 256``) when ``Dq == 128``, ``Dv % 128 == 0``,
      and ``B * Hv >= 128`` (so the grid already saturates >= 128 SMs).
    * ``m64`` (``BV = 64``, ``threads = 128``) otherwise: keeps SMEM at 97 KiB
      (2 CTAs/SM) and TMEM at 128 cols (4 CTAs/SM TMEM ceiling), fuses
      ``VP = W @ H`` into a single full-``K = Dq`` ``tcgen05_gemm`` overlapped with
      ``PrevH`` store + ``U``/``K_dec`` loads, issues ``H_upd0`` & ``H_upd1``
      back-to-back overlapped with ``V_new_all`` store + ``H`` decay + next-chunk
      ``W``/``G_cs`` prefetch, and cuts barriers 3x (12 -> 4/chunk) and SFU ``exp2``
      126x (8,193 -> 65/chunk).
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, Hv, Dq, Dv = int(batch), int(seq_len), int(num_value_heads), int(qk_head_dim), int(v_head_dim)
    BT = int(block_t)
    _validate_sm100_tmem_gdr_args(
        ts=ts,
        block_t=BT,
        qk_head_dim=Dq,
        v_head_dim=Dv,
        kernel_name="gdr_chunk_state_recurrence_sm100_tmem",
    )
    NC = (S + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Dq
    log2e = _LOG2E
    exp_cap_log2 = _EXP_CAP * _LOG2E

    use_m128 = (Dq == 128) and ((Dv % 128) == 0) and (B * Hv >= 128)

    if use_m128:
        BV = 128
        threads = 256

        @T.prim_func
        def gdr_chunk_state_recurrence_sm100_m128(
            W: T.Tensor((B, Hv, S_pad, Dq), ts),
            U: T.Tensor((B, Hv, S_pad, Dv), ts),
            K_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
            G_cs: T.Tensor((B, Hv, S_pad), accum),
            H0: T.Tensor((B, Hv, Dq, Dv), accum),
            Hf: T.Tensor((B, Hv, Dq, Dv), accum),
            PrevH: T.Tensor((B, Hv, H_pad, Dv), accum),
            V_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
        ):
            with T.Kernel(Dv // BV, Hv, B, threads=threads) as (vbx, hx, bx):
                T.use_swizzle(panel_size=16)
                v_base = vbx * BV

                # 2D SMEM tiles allocated FIRST (all exact 1024B multiples; total 129 KiB)
                W_sh = T.alloc_shared((BT, Dq), ts)
                H_T_sh = T.alloc_shared((BV, Dq), ts)
                V_new_sh = T.alloc_shared((BT, BV), ts)
                State_f32_sh = T.alloc_shared((Dq, BV), accum)
                aux_s = T.alloc_shared((4, BT), accum)

                # Uniform 128-row Blackwell TMEM accumulators (192 cols <= 512)
                VPt_tmem = T.alloc_tmem((BV, BT), accum)
                H_upd_tmem = T.alloc_tmem((Dq, BV), accum)
                mbar_vp = T.alloc_barrier(1)
                mbar_h = T.alloc_barrier(1)
                p_vp = T.alloc_var("int32")
                p_vp = 0
                p_h = T.alloc_var("int32")
                p_h = 0

                H_frag = T.alloc_fragment((Dq, BV), accum)
                H_upd_f = T.alloc_fragment((Dq, BV), accum)
                VPt_f = T.alloc_fragment((BV, BT), accum)
                g_end_exp = T.alloc_var(accum)

                # Coalesced initial state load via State_f32_sh
                for i, j in T.Parallel(Dq, BV):
                    State_f32_sh[i, j] = H0[bx, hx, i, v_base + j]
                T.sync_threads()
                for i, j in T.Parallel(Dq, BV):
                    H_frag[i, j] = State_f32_sh[i, j]
                T.sync_threads()

                for cx in T.serial(NC):
                    t_base = cx * BT
                    h_base = cx * Dq

                    for i, j in T.Parallel(Dq, BV):
                        hv = H_frag[i, j]
                        State_f32_sh[i, j] = hv
                        H_T_sh[j, i] = T.Cast(ts, hv)
                    if use_decay:
                        for i in T.Parallel(BT):
                            aux_s[0, i] = G_cs[bx, hx, t_base + i] * log2e
                    for i, d in T.Parallel(BT, Dq):
                        W_sh[i, d] = W[bx, hx, t_base + i, d]
                    T.sync_threads()

                    # VP^T = H_T @ W^T on tcgen05, overlapped with coalesced PrevH store + 1D exp2!
                    T.tcgen05_gemm(H_T_sh, W_sh, VPt_tmem, transpose_B=True, clear_accum=True, mbar=mbar_vp[0])
                    for i, j in T.Parallel(Dq, BV):
                        PrevH[bx, hx, h_base + i, v_base + j] = State_f32_sh[i, j]
                    if use_decay:
                        g_end_exp = T.exp2(T.min(aux_s[0, BT - 1], exp_cap_log2))
                        for i in T.Parallel(BT):
                            aux_s[1, i] = T.exp2(T.min(aux_s[0, BT - 1] - aux_s[0, i], exp_cap_log2))
                    else:
                        g_end_exp = 1.0
                    T.mbarrier_wait_parity(mbar_vp[0], p_vp)
                    p_vp = p_vp ^ 1
                    T.copy(VPt_tmem, VPt_f)
                    T.sync_threads()

                    for j, i in T.Parallel(BV, BT):
                        State_f32_sh[i, j] = VPt_f[j, i]
                    if use_decay:
                        for i, d in T.Parallel(BT, Dq):
                            W_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, hx, t_base + i, d]) * aux_s[1, i])
                    else:
                        for i, d in T.Parallel(BT, Dq):
                            W_sh[i, d] = K_hat[bx, hx, t_base + i, d]
                    T.sync_threads()
                    for i, j in T.Parallel(BT, BV):
                        V_new_sh[i, j] = T.Cast(
                            ts, T.Cast(accum, U[bx, hx, t_base + i, v_base + j]) - State_f32_sh[i, j]
                        )
                    T.sync_threads()

                    # H_upd = K_dec^T @ V_new on tcgen05, overlapped with V_new_all store + H decay!
                    T.tcgen05_gemm(W_sh, V_new_sh, H_upd_tmem, transpose_A=True, clear_accum=True, mbar=mbar_h[0])
                    for i, j in T.Parallel(BT, BV):
                        V_new_all[bx, hx, t_base + i, v_base + j] = V_new_sh[i, j]
                    if use_decay:
                        for i, j in T.Parallel(Dq, BV):
                            H_frag[i, j] = H_frag[i, j] * g_end_exp
                    T.mbarrier_wait_parity(mbar_h[0], p_h)
                    p_h = p_h ^ 1
                    T.copy(H_upd_tmem, H_upd_f)
                    for i, j in T.Parallel(Dq, BV):
                        H_frag[i, j] = H_frag[i, j] + H_upd_f[i, j]
                    T.sync_threads()

                for i, j in T.Parallel(Dq, BV):
                    State_f32_sh[i, j] = H_frag[i, j]
                T.sync_threads()
                for i, j in T.Parallel(Dq, BV):
                    Hf[bx, hx, i, v_base + j] = State_f32_sh[i, j]

        return gdr_chunk_state_recurrence_sm100_m128

    BV = 64
    BK = 64
    threads = 128
    is_dq128 = Dq == 128

    @T.prim_func
    def gdr_chunk_state_recurrence_sm100_m64(
        W: T.Tensor((B, Hv, S_pad, Dq), ts),
        U: T.Tensor((B, Hv, S_pad, Dv), ts),
        K_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        G_cs: T.Tensor((B, Hv, S_pad), accum),
        H0: T.Tensor((B, Hv, Dq, Dv), accum),
        Hf: T.Tensor((B, Hv, Dq, Dv), accum),
        PrevH: T.Tensor((B, Hv, H_pad, Dv), accum),
        V_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
    ):
        with T.Kernel(Dv // BV, Hv, B, threads=threads) as (vbx, hx, bx):
            T.use_swizzle(panel_size=16)
            v_base = vbx * BV

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples):
            # Dq=128, BV=64: 16+8+8+16+8+8+32+1 = 97 KiB (2 CTAs/SM);
            # Dq=64,  BV=64: 8+8+8+8+8+16+1 = 57 KiB (4 CTAs/SM).
            W_sh = T.alloc_shared((BT, Dq), ts)
            K0_sh = T.alloc_shared((BT, BK), ts)
            if is_dq128:
                K1_sh = T.alloc_shared((BT, BK), ts)
            H_sh = T.alloc_shared((Dq, BV), ts)
            V_new_sh = T.alloc_shared((BT, BV), ts)
            U_sh = T.alloc_shared((BT, BV), ts)
            State_f32_sh = T.alloc_shared((Dq, BV), accum)

            # Packed 1D aux buffer LAST (1024B): [0]=g_log2, [1]=exp2(g_end - g)
            aux_s = T.alloc_shared((4, BT), accum)

            # Uniform 64-row Blackwell TMEM accumulators (128 cols -> 4 CTAs/SM TMEM ceiling)
            VP_tmem = T.alloc_tmem((BT, BV), accum)
            H_upd_tmem = T.alloc_tmem((BK, BV), accum)
            mbar_vp = T.alloc_barrier(1)
            mbar_h0 = T.alloc_barrier(1)
            p_vp = T.alloc_var("int32")
            p_vp = 0
            p_h0 = T.alloc_var("int32")
            p_h0 = 0
            if is_dq128:
                mbar_h1 = T.alloc_barrier(1)
                p_h1 = T.alloc_var("int32")
                p_h1 = 0

            H0_frag = T.alloc_fragment((BK, BV), accum)
            if is_dq128:
                H1_frag = T.alloc_fragment((BK, BV), accum)
            Tmp_f = T.alloc_fragment((BT, BV), accum)
            g_end_exp = T.alloc_var(accum)

            # Prologue: coalesced initial state load + prefetch chunk 0 W & G_cs.
            for i, j in T.Parallel(Dq, BV):
                State_f32_sh[i, j] = H0[bx, hx, i, v_base + j]
            for i, d in T.Parallel(BT, Dq):
                W_sh[i, d] = W[bx, hx, i, d]
            if use_decay:
                for i in T.Parallel(BT):
                    aux_s[0, i] = G_cs[bx, hx, i] * log2e
            T.sync_threads()
            for i, j in T.Parallel(BK, BV):
                H0_frag[i, j] = State_f32_sh[i, j]
            if is_dq128:
                for i, j in T.Parallel(BK, BV):
                    H1_frag[i, j] = State_f32_sh[BK + i, j]
            T.sync_threads()

            for cx in T.serial(NC):
                t_base = cx * BT
                h_base = cx * Dq
                next_t = T.min(cx + 1, NC - 1) * BT

                # 1. Stage H -> State_f32_sh & H_sh; precompute 1D exp2(g_end - g) & scalar g_end_exp.
                for i, j in T.Parallel(BK, BV):
                    hv0 = H0_frag[i, j]
                    State_f32_sh[i, j] = hv0
                    H_sh[i, j] = T.Cast(ts, hv0)
                if is_dq128:
                    for i, j in T.Parallel(BK, BV):
                        hv1 = H1_frag[i, j]
                        State_f32_sh[BK + i, j] = hv1
                        H_sh[BK + i, j] = T.Cast(ts, hv1)
                if use_decay:
                    g_end_exp = T.exp2(T.min(aux_s[0, BT - 1], exp_cap_log2))
                    for i in T.Parallel(BT):
                        aux_s[1, i] = T.exp2(T.min(aux_s[0, BT - 1] - aux_s[0, i], exp_cap_log2))
                else:
                    g_end_exp = 1.0
                T.sync_threads()

                # 2. Single full-K=Dq VP = W_sh @ H_sh on tcgen05, overlapped with PrevH store + U/K_dec loads!
                T.tcgen05_gemm(W_sh, H_sh, VP_tmem, clear_accum=True, mbar=mbar_vp[0])
                for i, j in T.Parallel(Dq, BV):
                    PrevH[bx, hx, h_base + i, v_base + j] = State_f32_sh[i, j]
                for i, j in T.Parallel(BT, BV):
                    U_sh[i, j] = U[bx, hx, t_base + i, v_base + j]
                if use_decay:
                    for i, d in T.Parallel(BT, BK):
                        K0_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, hx, t_base + i, d]) * aux_s[1, i])
                    if is_dq128:
                        for i, d in T.Parallel(BT, BK):
                            K1_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, hx, t_base + i, BK + d]) * aux_s[1, i])
                else:
                    for i, d in T.Parallel(BT, BK):
                        K0_sh[i, d] = K_hat[bx, hx, t_base + i, d]
                    if is_dq128:
                        for i, d in T.Parallel(BT, BK):
                            K1_sh[i, d] = K_hat[bx, hx, t_base + i, BK + d]

                T.mbarrier_wait_parity(mbar_vp[0], p_vp)
                p_vp = p_vp ^ 1
                T.sync_threads()

                # 3. Drain VP_tmem -> compute V_new_sh = U - VP.
                T.copy(VP_tmem, Tmp_f)
                for i, j in T.Parallel(BT, BV):
                    V_new_sh[i, j] = T.Cast(ts, T.Cast(accum, U_sh[i, j]) - Tmp_f[i, j])
                T.sync_threads()

                # 4. Fire H_upd0 (-> H_upd_tmem) and H_upd1 (-> dead VP_tmem) back-to-back!
                # Overlapped with V_new_all store + H0/H1 decay + next-chunk W_sh & G_cs prefetch!
                T.tcgen05_gemm(K0_sh, V_new_sh, H_upd_tmem, transpose_A=True, clear_accum=True, mbar=mbar_h0[0])
                if is_dq128:
                    T.tcgen05_gemm(K1_sh, V_new_sh, VP_tmem, transpose_A=True, clear_accum=True, mbar=mbar_h1[0])
                for i, j in T.Parallel(BT, BV):
                    V_new_all[bx, hx, t_base + i, v_base + j] = V_new_sh[i, j]
                if use_decay:
                    for i, j in T.Parallel(BK, BV):
                        H0_frag[i, j] = H0_frag[i, j] * g_end_exp
                    if is_dq128:
                        for i, j in T.Parallel(BK, BV):
                            H1_frag[i, j] = H1_frag[i, j] * g_end_exp
                for i, d in T.Parallel(BT, Dq):
                    W_sh[i, d] = W[bx, hx, next_t + i, d]
                if use_decay:
                    for i in T.Parallel(BT):
                        aux_s[0, i] = G_cs[bx, hx, next_t + i] * log2e

                T.mbarrier_wait_parity(mbar_h0[0], p_h0)
                p_h0 = p_h0 ^ 1
                T.copy(H_upd_tmem, Tmp_f)
                for i, j in T.Parallel(BK, BV):
                    H0_frag[i, j] = H0_frag[i, j] + Tmp_f[i, j]
                if is_dq128:
                    T.mbarrier_wait_parity(mbar_h1[0], p_h1)
                    p_h1 = p_h1 ^ 1
                    T.copy(VP_tmem, Tmp_f)
                    for i, j in T.Parallel(BK, BV):
                        H1_frag[i, j] = H1_frag[i, j] + Tmp_f[i, j]
                T.sync_threads()

            # Epilogue: coalesced final state store via State_f32_sh.
            for i, j in T.Parallel(BK, BV):
                State_f32_sh[i, j] = H0_frag[i, j]
            if is_dq128:
                for i, j in T.Parallel(BK, BV):
                    State_f32_sh[BK + i, j] = H1_frag[i, j]
            T.sync_threads()
            for i, j in T.Parallel(Dq, BV):
                Hf[bx, hx, i, v_base + j] = State_f32_sh[i, j]

    return gdr_chunk_state_recurrence_sm100_m64


def make_chunk_output_sm100_tmem_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_value_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    block_t: int,
    use_decay: bool,
    dtype,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Stage 3: ``O = Q_g @ PrevH + QK_m @ V_new``.

    Uses uniform 64-row TMEM accumulators (``QK_tmem (64, 64)`` +
    ``O_tmem (64, 64)`` = 128 cols), 1024B-aligned SMEM (65 KiB raw / 49 KiB
    merged -> 3-4 CTAs/SM), single-load resident ``Q_sh (64, Dq)`` scaled
    in-place to ``Q_g`` once (3x fewer ``Q_hat`` reads, 256x fewer SFU ``exp2``),
    full-``K=Dq`` ``tcgen05_gemm`` for ``QK`` and ``Q_g @ PrevH``, back-to-back
    ``Q_g @ PrevH`` + ``QK_m @ V_new`` into ``O_tmem``, and dead ``V_sh`` reuse
    for coalesced ``O`` stores (8 ``T.sync_threads()`` total vs 21).

    Grid: ``T.Kernel(NC, H_v, B, threads=128)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, Hv, Dq, Dv = int(batch), int(seq_len), int(num_value_heads), int(qk_head_dim), int(v_head_dim)
    BT = int(block_t)
    _validate_sm100_tmem_gdr_args(
        ts=ts,
        block_t=BT,
        qk_head_dim=Dq,
        v_head_dim=Dv,
        kernel_name="gdr_chunk_output_sm100_tmem",
    )
    NC = (S + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Dq
    BV = 64
    s_aligned = (S % BT) == 0
    log2e = _LOG2E
    exp_cap_log2 = _EXP_CAP * _LOG2E

    @T.prim_func
    def gdr_chunk_output_sm100_tmem(
        Q_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        K_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        G_cs: T.Tensor((B, Hv, S_pad), accum),
        PrevH: T.Tensor((B, Hv, H_pad, Dv), accum),
        V_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
        O: T.Tensor((B, S, Hv, Dv), ts),
    ):
        with T.Kernel(NC, Hv, B, threads=threads) as (cx, hx, bx):
            T.use_swizzle(panel_size=16)
            t_base = cx * BT
            h_base = cx * Dq

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples; 65 KiB raw / 49 KiB merged)
            Q_sh = T.alloc_shared((BT, Dq), ts)
            K_sh = T.alloc_shared((BT, Dq), ts)
            QK_sh = T.alloc_shared((BT, BT), ts)
            H_sh = T.alloc_shared((Dq, BV), ts)
            V_sh = T.alloc_shared((BT, BV), ts)
            # Packed 1D aux LAST (1024B): [0]=g_log2, [1]=exp2(g)
            aux_s = T.alloc_shared((4, BT), accum)

            # Uniform 64-row Blackwell TMEM accumulators (128 cols -> 4 CTAs/SM)
            QK_tmem = T.alloc_tmem((BT, BT), accum)
            O_tmem = T.alloc_tmem((BT, BV), accum)
            mbar_qk = T.alloc_barrier(1)
            mbar_o0 = T.alloc_barrier(1)
            mbar_o1 = T.alloc_barrier(1)
            p_qk = T.alloc_var("int32")
            p_qk = 0
            p_o0 = T.alloc_var("int32")
            p_o0 = 0
            p_o1 = T.alloc_var("int32")
            p_o1 = 0

            QK_frag = T.alloc_fragment((BT, BT), accum)
            O_frag = T.alloc_fragment((BT, BV), accum)

            # 1. Load G_cs (pre-scaled to log2), Q_hat, K_hat ONCE -> single full-K=Dq QK = Q_hat @ K_hat^T!
            if use_decay:
                for i in T.Parallel(BT):
                    g_l2 = G_cs[bx, hx, t_base + i] * log2e
                    aux_s[0, i] = g_l2
                    aux_s[1, i] = T.exp2(T.min(g_l2, exp_cap_log2))
            for i, d in T.Parallel(BT, Dq):
                Q_sh[i, d] = Q_hat[bx, hx, t_base + i, d]
                K_sh[i, d] = K_hat[bx, hx, t_base + i, d]
            T.sync_threads()

            T.tcgen05_gemm(Q_sh, K_sh, QK_tmem, transpose_B=True, clear_accum=True, mbar=mbar_qk[0])
            T.mbarrier_wait_parity(mbar_qk[0], p_qk)
            p_qk = p_qk ^ 1
            T.copy(QK_tmem, QK_frag)
            T.sync_threads()

            # Mask QK -> QK_sh AND scale resident Q_sh -> Q_g in-place ONCE for all vb tiles!
            for i, j in T.Parallel(BT, BT):
                valid_pair = i >= j
                if use_decay:
                    diff_l2 = T.if_then_else(valid_pair, T.min(aux_s[0, i] - aux_s[0, j], exp_cap_log2), -115.0)
                    qkv = T.if_then_else(valid_pair, QK_frag[i, j] * T.exp2(diff_l2), 0.0)
                else:
                    qkv = T.if_then_else(valid_pair, QK_frag[i, j], 0.0)
                QK_sh[i, j] = T.Cast(ts, qkv)
            if use_decay:
                for i, d in T.Parallel(BT, Dq):
                    Q_sh[i, d] = T.Cast(ts, T.Cast(accum, Q_sh[i, d]) * aux_s[1, i])

            # 2. O = Q_g @ PrevH + QK_m @ V_new via back-to-back full-K=Dq tcgen05 MMAs!
            for vb in T.serial(Dv // BV):
                v_base = vb * BV
                for d, j in T.Parallel(Dq, BV):
                    H_sh[d, j] = T.Cast(ts, PrevH[bx, hx, h_base + d, v_base + j])
                for i, j in T.Parallel(BT, BV):
                    V_sh[i, j] = V_new_all[bx, hx, t_base + i, v_base + j]
                T.sync_threads()

                T.tcgen05_gemm(Q_sh, H_sh, O_tmem, clear_accum=True, mbar=mbar_o0[0])
                T.tcgen05_gemm(QK_sh, V_sh, O_tmem, clear_accum=False, mbar=mbar_o1[0])
                T.mbarrier_wait_parity(mbar_o0[0], p_o0)
                p_o0 = p_o0 ^ 1
                T.mbarrier_wait_parity(mbar_o1[0], p_o1)
                p_o1 = p_o1 ^ 1
                T.copy(O_tmem, O_frag)
                T.sync_threads()

                # Reuse dead V_sh as coalesced output staging buffer.
                for i, j in T.Parallel(BT, BV):
                    V_sh[i, j] = T.Cast(ts, O_frag[i, j])
                T.sync_threads()

                if s_aligned:
                    for i, j in T.Parallel(BT, BV):
                        O[bx, t_base + i, hx, v_base + j] = V_sh[i, j]
                else:
                    for i, j in T.Parallel(BT, BV):
                        t = t_base + i
                        if t < S:
                            O[bx, t, hx, v_base + j] = V_sh[i, j]
                T.sync_threads()

    return gdr_chunk_output_sm100_tmem


def make_chunk_bwd_dh_sm100_tmem_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_value_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    block_t: int,
    use_decay: bool,
    dtype,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Backward Stage B1: reverse ``dH`` / ``dV_new``.

    Uses ``BV = 64`` (all ``tcgen05`` MMAs are exact ``64 x 64 x 64``), uniform 64-row
    TMEM at exactly ``128`` cols (down from 192 -> 256 cols -> 4 CTAs/SM TMEM ceiling),
    1024B-aligned SMEM at 81 KiB (``Dq=128``, 2 CTAs/SM; reusing dead ``QK_sh`` for
    ``-dVn``) / 65 KiB (``Dq=64``, 3 CTAs/SM), unified ``Tmp_f`` fragment (96 regs/thr
    vs 160), resident ``Q_hat``/``K_hat`` across ``QK`` -> ``dVn`` -> ``dH`` (2x fewer
    global reads), precomputed 1D ``exp2`` once per chunk (127x fewer SFU ops),
    overlapped ``dH_all`` & ``dV_new_all`` stores with ``tcgen05`` MMAs, and all 4
    ``dH`` MMAs issued back-to-back into dual TMEM accumulators (7 syncs/chunk vs 21;
    4 TMEM drains/chunk vs 6).

    Grid: ``T.Kernel(Dv // 64, H_v, B, threads=128)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, Hv, Dq, Dv = int(batch), int(seq_len), int(num_value_heads), int(qk_head_dim), int(v_head_dim)
    BT = int(block_t)
    _validate_sm100_tmem_gdr_args(
        ts=ts,
        block_t=BT,
        qk_head_dim=Dq,
        v_head_dim=Dv,
        kernel_name="gdr_chunk_bwd_dh_sm100_tmem",
    )
    NC = (S + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Dq
    BK = 64
    BV = 64
    is_dq128 = Dq == 128
    s_aligned = (S % BT) == 0
    log2e = _LOG2E
    exp_cap_log2 = _EXP_CAP * _LOG2E

    @T.prim_func
    def gdr_chunk_bwd_dh_sm100_tmem(
        Q_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        K_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        W: T.Tensor((B, Hv, S_pad, Dq), ts),
        G_cs: T.Tensor((B, Hv, S_pad), accum),
        dO: T.Tensor((B, S, Hv, Dv), ts),
        dHf: T.Tensor((B, Hv, Dq, Dv), accum),
        dH_all: T.Tensor((B, Hv, H_pad, Dv), accum),
        dV_new_all: T.Tensor((B, Hv, S_pad, Dv), accum),
        dH0: T.Tensor((B, Hv, Dq, Dv), accum),
    ):
        with T.Kernel(Dv // BV, Hv, B, threads=threads) as (vbx, hx, bx):
            T.use_swizzle(panel_size=16)
            v_base = vbx * BV

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples):
            # Dq=128, BV=64: 8*8 + 16 + 1 = 81 KiB (2 CTAs/SM; QK_sh reused for -dVn in Phases 6-7)
            # Dq=64,  BV=64: 5*8 + 16 + 1 = 57 KiB (4 CTAs/SM)
            Q0_sh = T.alloc_shared((BT, BK), ts)
            K0_sh = T.alloc_shared((BT, BK), ts)
            if is_dq128:
                Q1_sh = T.alloc_shared((BT, BK), ts)
                K1_sh = T.alloc_shared((BT, BK), ts)
            QK_sh = T.alloc_shared((BT, BT), ts)
            V_sh = T.alloc_shared((BT, BV), ts)
            dH0_sh = T.alloc_shared((BK, BV), ts)
            if is_dq128:
                dH1_sh = T.alloc_shared((BK, BV), ts)
            Out_f32_sh = T.alloc_shared((BK, BV), accum)

            # Packed 1D aux LAST (1024B): [0]=g_log2, [1]=exp2(g), [2]=exp2(g_end - g)
            aux_s = T.alloc_shared((4, BT), accum)

            # Uniform 64-row Blackwell TMEM accumulators (exact 128 cols -> 4 CTAs/SM TMEM ceiling)
            QK_tmem = T.alloc_tmem((BT, BT), accum)
            dVn_tmem = T.alloc_tmem((BT, BV), accum)

            mbar_qk0 = T.alloc_barrier(1)
            mbar_dv0 = T.alloc_barrier(1)
            mbar_dv1 = T.alloc_barrier(1)
            mbar_dh0a = T.alloc_barrier(1)
            mbar_dh0b = T.alloc_barrier(1)
            p_qk0 = T.alloc_var("int32")
            p_qk0 = 0
            p_dv0 = T.alloc_var("int32")
            p_dv0 = 0
            p_dv1 = T.alloc_var("int32")
            p_dv1 = 0
            p_dh0a = T.alloc_var("int32")
            p_dh0a = 0
            p_dh0b = T.alloc_var("int32")
            p_dh0b = 0
            if is_dq128:
                mbar_qk1 = T.alloc_barrier(1)
                mbar_dv2 = T.alloc_barrier(1)
                mbar_dh1a = T.alloc_barrier(1)
                mbar_dh1b = T.alloc_barrier(1)
                p_qk1 = T.alloc_var("int32")
                p_qk1 = 0
                p_dv2 = T.alloc_var("int32")
                p_dv2 = 0
                p_dh1a = T.alloc_var("int32")
                p_dh1a = 0
                p_dh1b = T.alloc_var("int32")
                p_dh1b = 0

            # Unified Tmp_f fragment (96 regs/thr total vs 160 -> zero spilling!)
            dH0_frag = T.alloc_fragment((BK, BV), accum)
            if is_dq128:
                dH1_frag = T.alloc_fragment((BK, BV), accum)
            Tmp_f = T.alloc_fragment((BT, BV), accum)
            g_end_exp = T.alloc_var(accum)

            # Prologue: coalesced load of dHf into dH0_frag / dH1_frag.
            for i, j in T.Parallel(BK, BV):
                Out_f32_sh[i, j] = dHf[bx, hx, i, v_base + j]
            T.sync_threads()
            for i, j in T.Parallel(BK, BV):
                dH0_frag[i, j] = Out_f32_sh[i, j]
            if is_dq128:
                T.sync_threads()
                for i, j in T.Parallel(BK, BV):
                    Out_f32_sh[i, j] = dHf[bx, hx, BK + i, v_base + j]
                T.sync_threads()
                for i, j in T.Parallel(BK, BV):
                    dH1_frag[i, j] = Out_f32_sh[i, j]
            T.sync_threads()

            for c_rev in T.serial(NC):
                cx = NC - 1 - c_rev
                t_base = cx * BT
                h_base = cx * Dq

                # Phase 1: Load G_cs, Q_hat, K_hat ONCE; stage dH0 -> Out_f32_sh & dH0_sh/dH1_sh.
                if use_decay:
                    for i in T.Parallel(BT):
                        aux_s[0, i] = G_cs[bx, hx, t_base + i] * log2e
                for i, d in T.Parallel(BT, BK):
                    Q0_sh[i, d] = Q_hat[bx, hx, t_base + i, d]
                    K0_sh[i, d] = K_hat[bx, hx, t_base + i, d]
                if is_dq128:
                    for i, d in T.Parallel(BT, BK):
                        Q1_sh[i, d] = Q_hat[bx, hx, t_base + i, BK + d]
                        K1_sh[i, d] = K_hat[bx, hx, t_base + i, BK + d]
                for i, j in T.Parallel(BK, BV):
                    dh0v = dH0_frag[i, j]
                    Out_f32_sh[i, j] = dh0v
                    dH0_sh[i, j] = T.Cast(ts, dh0v)
                if is_dq128:
                    for i, j in T.Parallel(BK, BV):
                        dH1_sh[i, j] = T.Cast(ts, dH1_frag[i, j])
                T.sync_threads()

                # Phase 2: Back-to-back QK = Q0 @ K0^T + Q1 @ K1^T overlapped with dH_all[0:64] + dO + 1D exp2!
                T.tcgen05_gemm(Q0_sh, K0_sh, QK_tmem, transpose_B=True, clear_accum=True, mbar=mbar_qk0[0])
                if is_dq128:
                    T.tcgen05_gemm(Q1_sh, K1_sh, QK_tmem, transpose_B=True, clear_accum=False, mbar=mbar_qk1[0])
                for i, j in T.Parallel(BK, BV):
                    dH_all[bx, hx, h_base + i, v_base + j] = Out_f32_sh[i, j]
                if s_aligned:
                    for i, j in T.Parallel(BT, BV):
                        V_sh[i, j] = dO[bx, t_base + i, hx, v_base + j]
                else:
                    for i, j in T.Parallel(BT, BV):
                        t = t_base + i
                        if t < S:
                            V_sh[i, j] = dO[bx, t, hx, v_base + j]
                        else:
                            V_sh[i, j] = T.Cast(ts, 0.0)
                if use_decay:
                    g_end_exp = T.exp2(T.min(aux_s[0, BT - 1], exp_cap_log2))
                    for i in T.Parallel(BT):
                        aux_s[1, i] = T.exp2(T.min(aux_s[0, i], exp_cap_log2))
                        aux_s[2, i] = T.exp2(T.min(aux_s[0, BT - 1] - aux_s[0, i], exp_cap_log2))
                else:
                    g_end_exp = 1.0

                T.mbarrier_wait_parity(mbar_qk0[0], p_qk0)
                p_qk0 = p_qk0 ^ 1
                if is_dq128:
                    T.mbarrier_wait_parity(mbar_qk1[0], p_qk1)
                    p_qk1 = p_qk1 ^ 1
                T.copy(QK_tmem, Tmp_f)
                T.sync_threads()

                # Phase 3: Mask QK -> QK_sh; stage dH1_frag -> Out_f32_sh for overlapped store.
                for i, j in T.Parallel(BT, BT):
                    valid_pair = i >= j
                    if use_decay:
                        diff_l2 = T.if_then_else(valid_pair, T.min(aux_s[0, i] - aux_s[0, j], exp_cap_log2), -115.0)
                        qkv = T.if_then_else(valid_pair, Tmp_f[i, j] * T.exp2(diff_l2), 0.0)
                    else:
                        qkv = T.if_then_else(valid_pair, Tmp_f[i, j], 0.0)
                    QK_sh[i, j] = T.Cast(ts, qkv)
                if is_dq128:
                    for i, j in T.Parallel(BK, BV):
                        Out_f32_sh[i, j] = dH1_frag[i, j]
                T.sync_threads()

                # Phase 4: dVn = QK_m^T @ dO overlapped with dH_all[64:128] store + in-place K/Q decay scaling!
                T.tcgen05_gemm(QK_sh, V_sh, dVn_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dv0[0])
                if is_dq128:
                    for i, j in T.Parallel(BK, BV):
                        dH_all[bx, hx, h_base + BK + i, v_base + j] = Out_f32_sh[i, j]
                if use_decay:
                    for i, d in T.Parallel(BT, BK):
                        K0_sh[i, d] = T.Cast(ts, T.Cast(accum, K0_sh[i, d]) * aux_s[2, i])
                        Q0_sh[i, d] = T.Cast(ts, T.Cast(accum, Q0_sh[i, d]) * aux_s[1, i])
                    if is_dq128:
                        for i, d in T.Parallel(BT, BK):
                            K1_sh[i, d] = T.Cast(ts, T.Cast(accum, K1_sh[i, d]) * aux_s[2, i])
                            Q1_sh[i, d] = T.Cast(ts, T.Cast(accum, Q1_sh[i, d]) * aux_s[1, i])
                T.mbarrier_wait_parity(mbar_dv0[0], p_dv0)
                p_dv0 = p_dv0 ^ 1
                T.sync_threads()

                # Phase 5: Back-to-back dVn += K0_dec @ dH0_sh + K1_dec @ dH1_sh -> drain dVn_tmem!
                T.tcgen05_gemm(K0_sh, dH0_sh, dVn_tmem, clear_accum=False, mbar=mbar_dv1[0])
                if is_dq128:
                    T.tcgen05_gemm(K1_sh, dH1_sh, dVn_tmem, clear_accum=False, mbar=mbar_dv2[0])
                T.mbarrier_wait_parity(mbar_dv1[0], p_dv1)
                p_dv1 = p_dv1 ^ 1
                if is_dq128:
                    T.mbarrier_wait_parity(mbar_dv2[0], p_dv2)
                    p_dv2 = p_dv2 ^ 1
                T.copy(dVn_tmem, Tmp_f)
                T.sync_threads()

                # Phase 6: Stage dVn -> Out_f32_sh & -dVn -> dead QK_sh; load W into dead K0_sh / K1_sh.
                for i, j in T.Parallel(BT, BV):
                    Out_f32_sh[i, j] = Tmp_f[i, j]
                    QK_sh[i, j] = T.Cast(ts, -Tmp_f[i, j])
                for i, d in T.Parallel(BT, BK):
                    K0_sh[i, d] = W[bx, hx, t_base + i, d]
                if is_dq128:
                    for i, d in T.Parallel(BT, BK):
                        K1_sh[i, d] = W[bx, hx, t_base + i, BK + d]
                T.sync_threads()

                # Phase 7: Fire ALL 4 dH MMAs back-to-back into dual TMEM accumulators (QK_tmem & dVn_tmem)!
                # Overlapped with coalesced dV_new_all store + dH0_frag / dH1_frag decay scaling!
                T.tcgen05_gemm(Q0_sh, V_sh, QK_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh0a[0])
                T.tcgen05_gemm(K0_sh, QK_sh, QK_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dh0b[0])
                if is_dq128:
                    T.tcgen05_gemm(Q1_sh, V_sh, dVn_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh1a[0])
                    T.tcgen05_gemm(K1_sh, QK_sh, dVn_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dh1b[0])

                for i, j in T.Parallel(BT, BV):
                    dV_new_all[bx, hx, t_base + i, v_base + j] = Out_f32_sh[i, j]
                if use_decay:
                    for i, j in T.Parallel(BK, BV):
                        dH0_frag[i, j] = dH0_frag[i, j] * g_end_exp
                    if is_dq128:
                        for i, j in T.Parallel(BK, BV):
                            dH1_frag[i, j] = dH1_frag[i, j] * g_end_exp

                T.mbarrier_wait_parity(mbar_dh0a[0], p_dh0a)
                p_dh0a = p_dh0a ^ 1
                T.mbarrier_wait_parity(mbar_dh0b[0], p_dh0b)
                p_dh0b = p_dh0b ^ 1
                T.copy(QK_tmem, Tmp_f)
                for i, j in T.Parallel(BK, BV):
                    dH0_frag[i, j] = dH0_frag[i, j] + Tmp_f[i, j]
                if is_dq128:
                    T.mbarrier_wait_parity(mbar_dh1a[0], p_dh1a)
                    p_dh1a = p_dh1a ^ 1
                    T.mbarrier_wait_parity(mbar_dh1b[0], p_dh1b)
                    p_dh1b = p_dh1b ^ 1
                    T.copy(dVn_tmem, Tmp_f)
                    for i, j in T.Parallel(BK, BV):
                        dH1_frag[i, j] = dH1_frag[i, j] + Tmp_f[i, j]
                T.sync_threads()

            # Epilogue: coalesced store of dH0 via Out_f32_sh.
            for i, j in T.Parallel(BK, BV):
                Out_f32_sh[i, j] = dH0_frag[i, j]
            T.sync_threads()
            for i, j in T.Parallel(BK, BV):
                dH0[bx, hx, i, v_base + j] = Out_f32_sh[i, j]
            if is_dq128:
                T.sync_threads()
                for i, j in T.Parallel(BK, BV):
                    Out_f32_sh[i, j] = dH1_frag[i, j]
                T.sync_threads()
                for i, j in T.Parallel(BK, BV):
                    dH0[bx, hx, BK + i, v_base + j] = Out_f32_sh[i, j]

    return gdr_chunk_bwd_dh_sm100_tmem


def make_chunk_bwd_intra_sm100_tmem_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_value_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    block_t: int,
    use_decay: bool,
    dtype,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Backward Stage B2a: parallel WY intra-chunk adjoints.

    Doubles B300 CTA occupancy (2 -> 4 CTAs/SM):
    * Shrinks TMEM from 192 cols (which rounded up to 256 cols -> hard 2 CTAs/SM cap!)
      to **128 cols** (``Mat1_tmem``, ``Aux_tmem`` -> 4 CTAs/SM).
    * Shrinks SMEM from 57 KiB to **41 KiB** (eliminating redundant ``M_sh`` & ``H_sh``,
      all exact 1024B multiples -> 4 CTAs/SM).
    * Collapses 4 ``(64, 64)`` fragments to 2 (64 regs/thr -> spill-free at 4 CTAs/SM).
    * Replaces all 4 serial half-CTA bank-conflicted ``F_s`` reductions with warp-shuffle
      ``T.reduce_sum(..., dim=1)``, issues back-to-back ``Mat1_tmem`` + ``Aux_tmem`` MMAs
      in Steps 2 & 3, overlaps ``PrevH * dH`` reduction with ``dW`` MMA, hoists the
      ``dg_end_v`` sum out of ``(kb, vb)``, and precomputes 1D ``exp2(g)`` once.

    Grid: ``T.Kernel(NC, H_v, B, threads=128)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, Hv, Dq, Dv = int(batch), int(seq_len), int(num_value_heads), int(qk_head_dim), int(v_head_dim)
    BT = int(block_t)
    _validate_sm100_tmem_gdr_args(
        ts=ts,
        block_t=BT,
        qk_head_dim=Dq,
        v_head_dim=Dv,
        kernel_name="gdr_chunk_bwd_intra_sm100_tmem",
    )
    NC = (S + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Dq
    BK = 64
    BV = 64
    s_aligned = (S % BT) == 0
    log2e = _LOG2E
    exp_cap_log2 = _EXP_CAP * _LOG2E

    @T.prim_func
    def gdr_chunk_bwd_intra_sm100_tmem(
        V: T.Tensor((B, S, Hv, Dv), ts),
        Beta: T.Tensor((B, S, Hv), ts),
        Q_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        K_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        G_cs: T.Tensor((B, Hv, S_pad), accum),
        T_mat: T.Tensor((B, Hv, S_pad, BT), accum),
        PrevH: T.Tensor((B, Hv, H_pad, Dv), accum),
        dH_all: T.Tensor((B, Hv, H_pad, Dv), accum),
        V_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
        dV_new_all: T.Tensor((B, Hv, S_pad, Dv), accum),
        dO: T.Tensor((B, S, Hv, Dv), ts),
        dV: T.Tensor((B, S, Hv, Dv), ts),
        dBeta_v: T.Tensor((B, Hv, S_pad), accum),
        dQK_raw_out: T.Tensor((B, Hv, S_pad, BT), accum),
        dKK_out: T.Tensor((B, Hv, S_pad, BT), accum),
        dK_beta_g_out: T.Tensor((B, Hv, S_pad, Dq), accum),
        dg_part1: T.Tensor((B, Hv, S_pad), accum),
    ):
        with T.Kernel(NC, Hv, B, threads=threads) as (cx, hx, bx):
            T.use_swizzle(panel_size=16)
            t_base = cx * BT
            h_base = cx * Dq

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples; total 41 KiB -> 4 CTAs/SM!)
            F_s = T.alloc_shared((BT, BT), accum)
            T_sh = T.alloc_shared((BT, BT), ts)
            A_sh = T.alloc_shared((BT, BK), ts)
            B_sh = T.alloc_shared((BT, BK), ts)

            # Auxiliary 1D SMEM packed into 1024B-aligned 2D buffer LAST:
            # aux_s: [0]=g_log2, [1]=beta, [2]=exp2(g), [3]=h_row (1 KiB)
            aux_s = T.alloc_shared((4, BT), accum)

            # Dual uniform 64-row Blackwell TMEM accumulators (128 cols -> 4 CTAs/SM!)
            Mat1_tmem = T.alloc_tmem((BT, BT), accum)
            Aux_tmem = T.alloc_tmem((BT, BK), accum)
            mbar_m1 = T.alloc_barrier(1)
            mbar_aux = T.alloc_barrier(1)
            p_m1 = T.alloc_var("int32")
            p_m1 = 0
            p_aux = T.alloc_var("int32")
            p_aux = 0

            # Only 2 (64, 64) fragments (64 regs/thr -> zero spilling at 4 CTAs/SM!)
            Mat1_f = T.alloc_fragment((BT, BT), accum)
            Aux_f = T.alloc_fragment((BT, BK), accum)
            row_f = T.alloc_fragment((BT,), accum)
            dbeta_acc_f = T.alloc_fragment((BT,), accum)
            if use_decay:
                h_acc_f = T.alloc_fragment((BK,), accum)
                dg_acc_f = T.alloc_fragment((BT,), accum)
                dg_end_v = T.alloc_var(accum)
                T.clear(h_acc_f)
                T.clear(dg_acc_f)
                dg_end_v = 0.0

            T.clear(dbeta_acc_f)
            for i in T.Parallel(BT):
                t = t_base + i
                aux_s[1, i] = T.if_then_else(t < S, T.Cast(accum, Beta[bx, T.min(t, S - 1), hx]), 0.0)
                if use_decay:
                    g_l2 = G_cs[bx, hx, t_base + i] * log2e
                    aux_s[0, i] = g_l2
                    aux_s[2, i] = T.exp2(T.min(g_l2, exp_cap_log2))
                else:
                    aux_s[0, i] = 0.0
                    aux_s[2, i] = 1.0
            for i, j in T.Parallel(BT, BT):
                T_sh[i, j] = T.Cast(ts, T_mat[bx, hx, t_base + i, j])
            T.sync_threads()

            # 1. dQK_m = lower_incl(dO @ V_new^T), qk_raw = Q_hat @ K_hat^T -> dQK_raw & F_qk decay grad.
            for vb in T.serial(Dv // BV):
                v_base = vb * BV
                if s_aligned:
                    for i, j in T.Parallel(BT, BV):
                        A_sh[i, j] = dO[bx, t_base + i, hx, v_base + j]
                else:
                    for i, j in T.Parallel(BT, BV):
                        t = t_base + i
                        if t < S:
                            A_sh[i, j] = dO[bx, t, hx, v_base + j]
                        else:
                            A_sh[i, j] = T.Cast(ts, 0.0)
                for i, j in T.Parallel(BT, BV):
                    B_sh[i, j] = V_new_all[bx, hx, t_base + i, v_base + j]
                T.sync_threads()
                T.tcgen05_gemm(A_sh, B_sh, Mat1_tmem, transpose_B=True, clear_accum=(vb == 0), mbar=mbar_m1[0])
                T.mbarrier_wait_parity(mbar_m1[0], p_m1)
                p_m1 = p_m1 ^ 1
                T.sync_threads()

            if use_decay:
                for kb in T.serial(Dq // BK):
                    k_base = kb * BK
                    for i, d in T.Parallel(BT, BK):
                        A_sh[i, d] = Q_hat[bx, hx, t_base + i, k_base + d]
                        B_sh[i, d] = K_hat[bx, hx, t_base + i, k_base + d]
                    T.sync_threads()
                    T.tcgen05_gemm(A_sh, B_sh, Aux_tmem, transpose_B=True, clear_accum=(kb == 0), mbar=mbar_aux[0])
                    T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                    p_aux = p_aux ^ 1
                    T.sync_threads()
                T.copy(Aux_tmem, Aux_f)

            T.copy(Mat1_tmem, Mat1_f)
            for i, j in T.Parallel(BT, BT):
                valid_pair = i >= j
                if use_decay:
                    diff_l2 = T.if_then_else(valid_pair, T.min(aux_s[0, i] - aux_s[0, j], exp_cap_log2), -115.0)
                    dqk_v = T.if_then_else(valid_pair, Mat1_f[i, j] * T.exp2(diff_l2), 0.0)
                    F_s[i, j] = dqk_v
                    Mat1_f[i, j] = dqk_v * Aux_f[i, j]
                else:
                    F_s[i, j] = T.if_then_else(valid_pair, Mat1_f[i, j], 0.0)
            T.sync_threads()
            for i, j in T.Parallel(BT, BT):
                dQK_raw_out[bx, hx, t_base + i, j] = F_s[i, j]
            if use_decay:
                T.sync_threads()
                for i, j in T.Parallel(BT, BT):
                    F_s[i, j] = Mat1_f[i, j]
                T.sync_threads()
                for i, j in T.Parallel(BT, BT):
                    Mat1_f[i, j] = F_s[i, j] - F_s[j, i]
                T.reduce_sum(Mat1_f, row_f, dim=1, clear=True)
                for i in T.Parallel(BT):
                    dg_acc_f[i] = dg_acc_f[i] + row_f[i]
            T.sync_threads()

            # 2. Back-to-back dT = dVn @ V_beta^T (Mat1_tmem) + dV_beta = T^T @ dVn (Aux_tmem) -> dV, dBeta_v.
            for vb in T.serial(Dv // BV):
                v_base = vb * BV
                if s_aligned:
                    for i, j in T.Parallel(BT, BV):
                        vv = T.Cast(accum, V[bx, t_base + i, hx, v_base + j])
                        A_sh[i, j] = T.Cast(ts, dV_new_all[bx, hx, t_base + i, v_base + j])
                        B_sh[i, j] = T.Cast(ts, vv * aux_s[1, i])
                else:
                    for i, j in T.Parallel(BT, BV):
                        t = t_base + i
                        vv = T.if_then_else(t < S, T.Cast(accum, V[bx, T.min(t, S - 1), hx, v_base + j]), 0.0)
                        A_sh[i, j] = T.Cast(ts, dV_new_all[bx, hx, t_base + i, v_base + j])
                        B_sh[i, j] = T.Cast(ts, vv * aux_s[1, i])
                T.sync_threads()
                T.tcgen05_gemm(A_sh, B_sh, Mat1_tmem, transpose_B=True, clear_accum=(vb == 0), mbar=mbar_m1[0])
                T.tcgen05_gemm(T_sh, A_sh, Aux_tmem, transpose_A=True, clear_accum=True, mbar=mbar_aux[0])

                T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                p_aux = p_aux ^ 1
                T.copy(Aux_tmem, Aux_f)
                if s_aligned:
                    for i, j in T.Parallel(BT, BV):
                        Mat1_f[i, j] = Aux_f[i, j] * T.Cast(accum, V[bx, t_base + i, hx, v_base + j])
                else:
                    for i, j in T.Parallel(BT, BV):
                        t = t_base + i
                        vv = T.if_then_else(t < S, T.Cast(accum, V[bx, T.min(t, S - 1), hx, v_base + j]), 0.0)
                        Mat1_f[i, j] = Aux_f[i, j] * vv
                T.reduce_sum(Mat1_f, row_f, dim=1, clear=True)
                for i in T.Parallel(BT):
                    dbeta_acc_f[i] = dbeta_acc_f[i] + row_f[i]

                T.mbarrier_wait_parity(mbar_m1[0], p_m1)
                p_m1 = p_m1 ^ 1
                T.sync_threads()
                for i, j in T.Parallel(BT, BV):
                    B_sh[i, j] = T.Cast(ts, Aux_f[i, j] * aux_s[1, i])
                T.sync_threads()
                if s_aligned:
                    for i, j in T.Parallel(BT, BV):
                        dV[bx, t_base + i, hx, v_base + j] = B_sh[i, j]
                else:
                    for i, j in T.Parallel(BT, BV):
                        t = t_base + i
                        if t < S:
                            dV[bx, t, hx, v_base + j] = B_sh[i, j]
                T.sync_threads()

            for i in T.Parallel(BT):
                dBeta_v[bx, hx, t_base + i] = dbeta_acc_f[i]

            # 3. For each kb: dW = -dVn @ H^T (overlapped with PrevH*dH reduce_sum),
            #    then back-to-back dT += dW @ K_beta_g^T (Mat1_tmem) + dK_beta_g = T^T @ dW (Aux_tmem).
            for kb in T.serial(Dq // BK):
                k_base = kb * BK
                for vb in T.serial(Dv // BV):
                    v_base = vb * BV
                    for i, j in T.Parallel(BT, BV):
                        A_sh[i, j] = T.Cast(ts, -dV_new_all[bx, hx, t_base + i, v_base + j])
                    for d, j in T.Parallel(BK, BV):
                        hv = PrevH[bx, hx, h_base + k_base + d, v_base + j]
                        B_sh[d, j] = T.Cast(ts, hv)
                        if use_decay:
                            Mat1_f[d, j] = hv * dH_all[bx, hx, h_base + k_base + d, v_base + j]
                    T.sync_threads()
                    T.tcgen05_gemm(A_sh, B_sh, Aux_tmem, transpose_B=True, clear_accum=(vb == 0), mbar=mbar_aux[0])
                    if use_decay:
                        T.reduce_sum(Mat1_f, row_f, dim=1, clear=True)
                        for d in T.Parallel(BK):
                            h_acc_f[d] = h_acc_f[d] + row_f[d]
                    T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                    p_aux = p_aux ^ 1
                    T.sync_threads()

                T.copy(Aux_tmem, Aux_f)
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    A_sh[i, d] = T.Cast(ts, Aux_f[i, d])
                    kv = T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
                    B_sh[i, d] = T.Cast(ts, kv * aux_s[1, i] * aux_s[2, i])
                T.sync_threads()

                T.tcgen05_gemm(A_sh, B_sh, Mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_m1[0])
                T.tcgen05_gemm(T_sh, A_sh, Aux_tmem, transpose_A=True, clear_accum=True, mbar=mbar_aux[0])

                T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                p_aux = p_aux ^ 1
                T.copy(Aux_tmem, Aux_f)
                for i, d in T.Parallel(BT, BK):
                    F_s[i, d] = Aux_f[i, d]
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    dK_beta_g_out[bx, hx, t_base + i, k_base + d] = F_s[i, d]
                if use_decay:
                    for i, d in T.Parallel(BT, BK):
                        kv = T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
                        Mat1_f[i, d] = Aux_f[i, d] * kv * aux_s[1, i] * aux_s[2, i]
                    T.reduce_sum(Mat1_f, row_f, dim=1, clear=True)
                    for i in T.Parallel(BT):
                        dg_acc_f[i] = dg_acc_f[i] + row_f[i]
                T.mbarrier_wait_parity(mbar_m1[0], p_m1)
                p_m1 = p_m1 ^ 1
                T.sync_threads()

            # 4. dA = strict_lower(-T^T @ dT @ T^T) via two tcgen05 MMAs; dKK = dA * E_a & F_a decay grad.
            T.copy(Mat1_tmem, Mat1_f)
            for i, j in T.Parallel(BT, BT):
                A_sh[i, j] = T.Cast(ts, Mat1_f[i, j])
            T.sync_threads()
            T.tcgen05_gemm(T_sh, A_sh, Aux_tmem, transpose_A=True, clear_accum=True, mbar=mbar_aux[0])
            T.mbarrier_wait_parity(mbar_aux[0], p_aux)
            p_aux = p_aux ^ 1
            T.copy(Aux_tmem, Aux_f)
            T.sync_threads()
            for i, j in T.Parallel(BT, BT):
                A_sh[i, j] = T.Cast(ts, -Aux_f[i, j])
            T.sync_threads()
            T.tcgen05_gemm(A_sh, T_sh, Mat1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_m1[0])
            T.mbarrier_wait_parity(mbar_m1[0], p_m1)
            p_m1 = p_m1 ^ 1
            T.copy(Mat1_tmem, Mat1_f)
            T.sync_threads()

            if use_decay:
                for d in T.Parallel(BK):
                    aux_s[3, d] = h_acc_f[d]
                for kb in T.serial(Dq // BK):
                    k_base = kb * BK
                    for i, d in T.Parallel(BT, BK):
                        kv = K_hat[bx, hx, t_base + i, k_base + d]
                        B_sh[i, d] = kv
                        A_sh[i, d] = T.Cast(ts, T.Cast(accum, kv) * aux_s[1, i])
                    T.sync_threads()
                    T.tcgen05_gemm(A_sh, B_sh, Aux_tmem, transpose_B=True, clear_accum=(kb == 0), mbar=mbar_aux[0])
                    T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                    p_aux = p_aux ^ 1
                    T.sync_threads()
                T.copy(Aux_tmem, Aux_f)
                for d in T.serial(BK):
                    dg_end_v = dg_end_v + aux_s[3, d]

            for i, j in T.Parallel(BT, BT):
                valid_pair = i > j
                if use_decay:
                    diff_l2 = T.if_then_else(valid_pair, T.min(aux_s[0, i] - aux_s[0, j], exp_cap_log2), -115.0)
                    dkk_v = T.if_then_else(valid_pair, Mat1_f[i, j] * T.exp2(diff_l2), 0.0)
                    F_s[i, j] = dkk_v
                    Mat1_f[i, j] = dkk_v * Aux_f[i, j]
                else:
                    F_s[i, j] = T.if_then_else(valid_pair, Mat1_f[i, j], 0.0)
            T.sync_threads()
            for i, j in T.Parallel(BT, BT):
                dKK_out[bx, hx, t_base + i, j] = F_s[i, j]

            if use_decay:
                T.sync_threads()
                for i, j in T.Parallel(BT, BT):
                    F_s[i, j] = Mat1_f[i, j]
                T.sync_threads()
                for i, j in T.Parallel(BT, BT):
                    Mat1_f[i, j] = F_s[i, j] - F_s[j, i]
                T.reduce_sum(Mat1_f, row_f, dim=1, clear=True)
                for i in T.Parallel(BT):
                    extra = T.if_then_else(i == BT - 1, dg_end_v * aux_s[2, BT - 1], 0.0)
                    dg_part1[bx, hx, t_base + i] = dg_acc_f[i] + row_f[i] + extra
            else:
                for i in T.Parallel(BT):
                    dg_part1[bx, hx, t_base + i] = 0.0

    return gdr_chunk_bwd_intra_sm100_tmem


def make_chunk_bwd_dqk_sm100_tmem_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_value_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    block_t: int,
    softmax_scale: float,
    use_decay: bool,
    use_qk_l2norm: bool,
    dtype,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Backward Stage B2b: ``dQ``, ``dK``, ``dBeta``, ``dDecay``.

    Eliminates the 91 KiB occupancy wall (2 -> 3-4 CTAs/SM) and all 10 serial half-CTA
    ``red_s`` reductions:
    * Deletes ``red_s (64, 64)`` (16 KiB) via warp-shuffle ``T.reduce_sum(..., dim=1)``.
    * Shrinks ``tmp_s`` from ``(64, 128)`` (32 KiB) to ``(64, 64)`` (16 KiB, only when
      ``use_qk_l2norm and Dq == 128``), keeping the final ``kb`` tile in registers.
    * Adds resident ``K_sh (64, 64)`` (+8 KiB) and resident ``A_sh`` to cut 6 redundant
      global ``Q_hat``/``K_hat`` reloads per chunk, bringing SMEM to **66 KiB**
      (``Dq=128, l2norm=True`` -> **3 CTAs/SM**) or **50 KiB** (``Dq=64`` / no l2norm
      -> **4 CTAs/SM**), with **128 TMEM cols** (4 CTAs/SM).
    * Peels ``vb = 0`` at compile time to issue independent ``Acc1_tmem`` + ``Acc2_tmem``
      ``tcgen05`` MMAs back-to-back in both Pass 1 and Pass 2 while overlapping ``Q_hat``
      loads and fusing the Pass 2 ``dK`` / ``dBeta`` / ``dg_pkd`` elementwise pass.

    Grid: ``T.Kernel(NC, H_v, B, threads=128)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, Hv, Dq, Dv = int(batch), int(seq_len), int(num_value_heads), int(qk_head_dim), int(v_head_dim)
    BT = int(block_t)
    _validate_sm100_tmem_gdr_args(
        ts=ts,
        block_t=BT,
        qk_head_dim=Dq,
        v_head_dim=Dv,
        kernel_name="gdr_chunk_bwd_dqk_sm100_tmem",
    )
    NC = (S + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Dq
    scale = float(softmax_scale)
    inv_scale = 1.0 / scale
    BK = 64
    BV = 64
    num_kb = Dq // BK
    num_vb = Dv // BV
    is_dq128 = Dq == 128
    need_tmp_s = use_qk_l2norm and is_dq128
    last_k_base = (num_kb - 1) * BK
    s_aligned = (S % BT) == 0
    log2e = _LOG2E
    exp_cap_log2 = _EXP_CAP * _LOG2E

    @T.prim_func
    def gdr_chunk_bwd_dqk_sm100_tmem(
        Beta: T.Tensor((B, S, Hv), ts),
        Q_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        K_hat: T.Tensor((B, Hv, S_pad, Dq), ts),
        Q_inv: T.Tensor((B, Hv, S_pad), accum),
        K_inv: T.Tensor((B, Hv, S_pad), accum),
        G_cs: T.Tensor((B, Hv, S_pad), accum),
        PrevH: T.Tensor((B, Hv, H_pad, Dv), accum),
        dH_all: T.Tensor((B, Hv, H_pad, Dv), accum),
        V_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
        dO: T.Tensor((B, S, Hv, Dv), ts),
        dBeta_v: T.Tensor((B, Hv, S_pad), accum),
        dQK_raw: T.Tensor((B, Hv, S_pad, BT), accum),
        dKK: T.Tensor((B, Hv, S_pad, BT), accum),
        dK_beta_g: T.Tensor((B, Hv, S_pad, Dq), accum),
        dg_part1: T.Tensor((B, Hv, S_pad), accum),
        dQ_out: T.Tensor((B, S, Hv, Dq), ts),
        dK_out: T.Tensor((B, S, Hv, Dq), ts),
        dBeta_out: T.Tensor((B, S, Hv), ts),
        dDecay_out: T.Tensor((B, S, Hv), ts),
    ):
        with T.Kernel(NC, Hv, B, threads=threads) as (cx, hx, bx):
            T.use_swizzle(panel_size=16)
            t_base = cx * BT
            h_base = cx * Dq

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples):
            # 66 KiB (Dq=128, l2norm=True -> 3 CTAs/SM) / 50 KiB (Dq=64 or no l2norm -> 4 CTAs/SM)
            if need_tmp_s:
                tmp_s = T.alloc_shared((BT, BK), accum)
            dQK_sh = T.alloc_shared((BT, BT), ts)
            dKK_sh = T.alloc_shared((BT, BT), ts)
            K_sh = T.alloc_shared((BT, BK), ts)
            A_sh = T.alloc_shared((BT, BK), ts)
            V_sh = T.alloc_shared((BT, BV), ts)
            H_sh = T.alloc_shared((BK, BV), ts)

            # Auxiliary 1D SMEM packed into 1024B-aligned 2D buffer LAST (2 KiB):
            # aux_s: [0]=g_log2, [1]=eg, [2]=ed, [3]=beta,
            #        [4]=q_inv (then dg_a), [5]=k_inv (then dg_b), [6]=dot, [7]=pkd_row
            aux_s = T.alloc_shared((8, BT), accum)

            # Uniform 64-row Blackwell TMEM accumulators (128 cols -> 4 CTAs/SM)
            Acc1_tmem = T.alloc_tmem((BT, BK), accum)
            Acc2_tmem = T.alloc_tmem((BT, BK), accum)
            mbar_1 = T.alloc_barrier(1)
            mbar_2 = T.alloc_barrier(1)
            p_1 = T.alloc_var("int32")
            p_1 = 0
            p_2 = T.alloc_var("int32")
            p_2 = 0

            Acc1_f = T.alloc_fragment((BT, BK), accum)
            Acc2_f = T.alloc_fragment((BT, BK), accum)
            dKb_f = T.alloc_fragment((BT, BK), accum)
            row_f = T.alloc_fragment((BT,), accum)
            dbeta_acc_f = T.alloc_fragment((BT,), accum)
            if use_qk_l2norm:
                dot_acc_f = T.alloc_fragment((BT,), accum)
            if use_decay:
                dg_acc_f = T.alloc_fragment((BT,), accum)
                pkd_sum_f = T.alloc_fragment((BT,), accum)
                dg_end_pkd_v = T.alloc_var(accum)
                dg_end_pkd_v = 0.0

            for i in T.Parallel(BT):
                t = t_base + i
                aux_s[3, i] = T.if_then_else(t < S, T.Cast(accum, Beta[bx, T.min(t, S - 1), hx]), 0.0)
                if use_decay:
                    aux_s[0, i] = G_cs[bx, hx, t_base + i] * log2e
                    dg_acc_f[i] = dg_part1[bx, hx, t_base + i]
                else:
                    aux_s[0, i] = 0.0
                dbeta_acc_f[i] = dBeta_v[bx, hx, t_base + i]
                aux_s[4, i] = Q_inv[bx, hx, t_base + i]
                aux_s[5, i] = K_inv[bx, hx, t_base + i]
            for i, j in T.Parallel(BT, BT):
                dQK_sh[i, j] = T.Cast(ts, dQK_raw[bx, hx, t_base + i, j])
                dKK_sh[i, j] = T.Cast(ts, dKK[bx, hx, t_base + i, j])
            T.sync_threads()

            for i in T.Parallel(BT):
                if use_decay:
                    aux_s[1, i] = T.exp2(T.min(aux_s[0, i], exp_cap_log2))
                    aux_s[2, i] = T.exp2(T.min(aux_s[0, BT - 1] - aux_s[0, i], exp_cap_log2))
                else:
                    aux_s[1, i] = 1.0
                    aux_s[2, i] = 1.0
            T.sync_threads()

            # Pass 1: dQ = (dQ_g * exp(g) + dQK_raw @ K_hat) * scale (+ L2-norm bwd if enabled)
            if use_qk_l2norm:
                T.clear(dot_acc_f)
            for kb in T.serial(num_kb):
                k_base = kb * BK
                # Peel vb=0: fire Acc1 (dO @ PrevH^T) and Acc2 (dQK @ K_hat) back-to-back,
                # overlapped with resident Q_hat -> A_sh load!
                for i, d in T.Parallel(BT, BK):
                    K_sh[i, d] = K_hat[bx, hx, t_base + i, k_base + d]
                if s_aligned:
                    for i, j in T.Parallel(BT, BV):
                        V_sh[i, j] = dO[bx, t_base + i, hx, j]
                else:
                    for i, j in T.Parallel(BT, BV):
                        t = t_base + i
                        if t < S:
                            V_sh[i, j] = dO[bx, t, hx, j]
                        else:
                            V_sh[i, j] = T.Cast(ts, 0.0)
                for d, j in T.Parallel(BK, BV):
                    H_sh[d, j] = T.Cast(ts, PrevH[bx, hx, h_base + k_base + d, j])
                T.sync_threads()

                T.tcgen05_gemm(V_sh, H_sh, Acc1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_1[0])
                T.tcgen05_gemm(dQK_sh, K_sh, Acc2_tmem, clear_accum=True, mbar=mbar_2[0])
                for i, d in T.Parallel(BT, BK):
                    A_sh[i, d] = Q_hat[bx, hx, t_base + i, k_base + d]
                T.mbarrier_wait_parity(mbar_1[0], p_1)
                p_1 = p_1 ^ 1

                if num_vb > 1:
                    for vb_rest in T.serial(num_vb - 1):
                        v_base = (vb_rest + 1) * BV
                        T.sync_threads()
                        if s_aligned:
                            for i, j in T.Parallel(BT, BV):
                                V_sh[i, j] = dO[bx, t_base + i, hx, v_base + j]
                        else:
                            for i, j in T.Parallel(BT, BV):
                                t = t_base + i
                                if t < S:
                                    V_sh[i, j] = dO[bx, t, hx, v_base + j]
                                else:
                                    V_sh[i, j] = T.Cast(ts, 0.0)
                        for d, j in T.Parallel(BK, BV):
                            H_sh[d, j] = T.Cast(ts, PrevH[bx, hx, h_base + k_base + d, v_base + j])
                        T.sync_threads()
                        T.tcgen05_gemm(V_sh, H_sh, Acc1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_1[0])
                        T.mbarrier_wait_parity(mbar_1[0], p_1)
                        p_1 = p_1 ^ 1

                T.mbarrier_wait_parity(mbar_2[0], p_2)
                p_2 = p_2 ^ 1
                T.copy(Acc1_tmem, Acc1_f)
                T.copy(Acc2_tmem, Acc2_f)
                T.sync_threads()

                if use_decay:
                    for i, d in T.Parallel(BT, BK):
                        dKb_f[i, d] = Acc1_f[i, d] * T.Cast(accum, A_sh[i, d]) * aux_s[1, i]
                    T.reduce_sum(dKb_f, row_f, dim=1, clear=True)
                    for i in T.Parallel(BT):
                        dg_acc_f[i] = dg_acc_f[i] + row_f[i]

                for i, d in T.Parallel(BT, BK):
                    dq_val = (Acc1_f[i, d] * aux_s[1, i] + Acc2_f[i, d]) * scale
                    if use_qk_l2norm:
                        Acc1_f[i, d] = dq_val
                        if need_tmp_s:
                            if kb == 0:
                                tmp_s[i, d] = dq_val
                        dKb_f[i, d] = dq_val * (T.Cast(accum, A_sh[i, d]) * inv_scale)
                    else:
                        K_sh[i, d] = T.Cast(ts, dq_val)
                if use_qk_l2norm:
                    T.reduce_sum(dKb_f, row_f, dim=1, clear=True)
                    for i in T.Parallel(BT):
                        dot_acc_f[i] = dot_acc_f[i] + row_f[i]
                else:
                    T.sync_threads()
                    if s_aligned:
                        for i, d in T.Parallel(BT, BK):
                            dQ_out[bx, t_base + i, hx, k_base + d] = K_sh[i, d]
                    else:
                        for i, d in T.Parallel(BT, BK):
                            t = t_base + i
                            if t < S:
                                dQ_out[bx, t, hx, k_base + d] = K_sh[i, d]
                T.sync_threads()

            if use_qk_l2norm:
                for i in T.Parallel(BT):
                    aux_s[6, i] = dot_acc_f[i]
                T.sync_threads()
                # Final kb tile is already in Acc1_f and A_sh (zero Q_hat reload!).
                for i, d in T.Parallel(BT, BK):
                    qn = T.Cast(accum, A_sh[i, d]) * inv_scale
                    K_sh[i, d] = T.Cast(ts, aux_s[4, i] * (Acc1_f[i, d] - qn * aux_s[6, i]))
                T.sync_threads()
                if s_aligned:
                    for i, d in T.Parallel(BT, BK):
                        dQ_out[bx, t_base + i, hx, last_k_base + d] = K_sh[i, d]
                else:
                    for i, d in T.Parallel(BT, BK):
                        t = t_base + i
                        if t < S:
                            dQ_out[bx, t, hx, last_k_base + d] = K_sh[i, d]
                if need_tmp_s:
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        qn = T.Cast(accum, Q_hat[bx, hx, t_base + i, d]) * inv_scale
                        A_sh[i, d] = T.Cast(ts, aux_s[4, i] * (tmp_s[i, d] - qn * aux_s[6, i]))
                    T.sync_threads()
                    if s_aligned:
                        for i, d in T.Parallel(BT, BK):
                            dQ_out[bx, t_base + i, hx, d] = A_sh[i, d]
                    else:
                        for i, d in T.Parallel(BT, BK):
                            t = t_base + i
                            if t < S:
                                dQ_out[bx, t, hx, d] = A_sh[i, d]
                T.sync_threads()

            # Pass 2: dK, dBeta, dg_pkd (+ L2-norm bwd reusing tmp_s)
            if use_qk_l2norm:
                T.clear(dot_acc_f)
            if use_decay:
                T.clear(pkd_sum_f)
            for kb in T.serial(num_kb):
                k_base = kb * BK
                # Load K_hat ONCE into resident K_sh; peel vb=0 back-to-back with dKK @ K_sh,
                # overlapped with Q_hat -> A_sh load!
                for i, d in T.Parallel(BT, BK):
                    K_sh[i, d] = K_hat[bx, hx, t_base + i, k_base + d]
                for i, j in T.Parallel(BT, BV):
                    V_sh[i, j] = V_new_all[bx, hx, t_base + i, j]
                for d, j in T.Parallel(BK, BV):
                    H_sh[d, j] = T.Cast(ts, dH_all[bx, hx, h_base + k_base + d, j])
                T.sync_threads()

                T.tcgen05_gemm(V_sh, H_sh, Acc1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_1[0])
                T.tcgen05_gemm(dKK_sh, K_sh, Acc2_tmem, clear_accum=True, mbar=mbar_2[0])
                for i, d in T.Parallel(BT, BK):
                    A_sh[i, d] = Q_hat[bx, hx, t_base + i, k_base + d]
                T.mbarrier_wait_parity(mbar_2[0], p_2)
                p_2 = p_2 ^ 1
                T.copy(Acc2_tmem, dKb_f)
                T.mbarrier_wait_parity(mbar_1[0], p_1)
                p_1 = p_1 ^ 1
                T.sync_threads()

                if num_vb > 1:
                    # Overlap Acc1 (vb=1) with Acc2 (dQK^T @ Q_hat + dKK^T @ (beta * K_sh))!
                    for i, j in T.Parallel(BT, BV):
                        V_sh[i, j] = V_new_all[bx, hx, t_base + i, BV + j]
                    for d, j in T.Parallel(BK, BV):
                        H_sh[d, j] = T.Cast(ts, dH_all[bx, hx, h_base + k_base + d, BV + j])
                    T.sync_threads()
                    T.tcgen05_gemm(V_sh, H_sh, Acc1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_1[0])
                    T.tcgen05_gemm(dQK_sh, A_sh, Acc2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_2[0])
                    T.mbarrier_wait_parity(mbar_2[0], p_2)
                    p_2 = p_2 ^ 1
                    T.sync_threads()

                    # Scale resident K_sh by beta -> A_sh (zero global K_hat reload!).
                    for i, d in T.Parallel(BT, BK):
                        A_sh[i, d] = T.Cast(ts, T.Cast(accum, K_sh[i, d]) * aux_s[3, i])
                    T.sync_threads()
                    T.tcgen05_gemm(dKK_sh, A_sh, Acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_2[0])
                    T.mbarrier_wait_parity(mbar_1[0], p_1)
                    p_1 = p_1 ^ 1

                    if num_vb > 2:
                        for vb_rest in T.serial(num_vb - 2):
                            v_base = (vb_rest + 2) * BV
                            T.sync_threads()
                            for i, j in T.Parallel(BT, BV):
                                V_sh[i, j] = V_new_all[bx, hx, t_base + i, v_base + j]
                            for d, j in T.Parallel(BK, BV):
                                H_sh[d, j] = T.Cast(ts, dH_all[bx, hx, h_base + k_base + d, v_base + j])
                            T.sync_threads()
                            T.tcgen05_gemm(V_sh, H_sh, Acc1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_1[0])
                            T.mbarrier_wait_parity(mbar_1[0], p_1)
                            p_1 = p_1 ^ 1

                    T.mbarrier_wait_parity(mbar_2[0], p_2)
                    p_2 = p_2 ^ 1
                else:
                    T.tcgen05_gemm(dQK_sh, A_sh, Acc2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_2[0])
                    T.mbarrier_wait_parity(mbar_2[0], p_2)
                    p_2 = p_2 ^ 1
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        A_sh[i, d] = T.Cast(ts, T.Cast(accum, K_sh[i, d]) * aux_s[3, i])
                    T.sync_threads()
                    T.tcgen05_gemm(dKK_sh, A_sh, Acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_2[0])
                    T.mbarrier_wait_parity(mbar_2[0], p_2)
                    p_2 = p_2 ^ 1

                T.copy(Acc1_tmem, Acc1_f)
                T.copy(Acc2_tmem, Acc2_f)
                T.sync_threads()

                # Single fused elementwise pass using resident K_sh: dK, dBeta, dg_pkd!
                for i, d in T.Parallel(BT, BK):
                    kv = T.Cast(accum, K_sh[i, d])
                    dk_beta_val = dK_beta_g[bx, hx, t_base + i, k_base + d] * aux_s[1, i] + dKb_f[i, d]
                    a1_ed = Acc1_f[i, d] * aux_s[2, i]
                    dk_val = Acc2_f[i, d] + a1_ed + dk_beta_val * aux_s[3, i]
                    Acc2_f[i, d] = dk_val
                    dKb_f[i, d] = dk_beta_val * kv
                    if use_decay:
                        Acc1_f[i, d] = a1_ed * kv
                    if need_tmp_s:
                        if kb == 0:
                            tmp_s[i, d] = dk_val
                    if not use_qk_l2norm:
                        A_sh[i, d] = T.Cast(ts, dk_val)

                if use_decay:
                    T.reduce_sum(Acc1_f, row_f, dim=1, clear=True)
                    for i in T.Parallel(BT):
                        dg_acc_f[i] = dg_acc_f[i] - row_f[i]
                        pkd_sum_f[i] = pkd_sum_f[i] + row_f[i]
                T.reduce_sum(dKb_f, row_f, dim=1, clear=True)
                for i in T.Parallel(BT):
                    dbeta_acc_f[i] = dbeta_acc_f[i] + row_f[i]

                if use_qk_l2norm:
                    for i, d in T.Parallel(BT, BK):
                        Acc1_f[i, d] = Acc2_f[i, d] * T.Cast(accum, K_sh[i, d])
                    T.reduce_sum(Acc1_f, row_f, dim=1, clear=True)
                    for i in T.Parallel(BT):
                        dot_acc_f[i] = dot_acc_f[i] + row_f[i]
                else:
                    T.sync_threads()
                    if s_aligned:
                        for i, d in T.Parallel(BT, BK):
                            dK_out[bx, t_base + i, hx, k_base + d] = A_sh[i, d]
                    else:
                        for i, d in T.Parallel(BT, BK):
                            t = t_base + i
                            if t < S:
                                dK_out[bx, t, hx, k_base + d] = A_sh[i, d]
                T.sync_threads()

            if use_qk_l2norm:
                for i in T.Parallel(BT):
                    aux_s[6, i] = dot_acc_f[i]
                T.sync_threads()
                # Final kb tile is already in Acc2_f and resident K_sh (zero K_hat reload!).
                for i, d in T.Parallel(BT, BK):
                    kn = T.Cast(accum, K_sh[i, d])
                    A_sh[i, d] = T.Cast(ts, aux_s[5, i] * (Acc2_f[i, d] - kn * aux_s[6, i]))
                T.sync_threads()
                if s_aligned:
                    for i, d in T.Parallel(BT, BK):
                        dK_out[bx, t_base + i, hx, last_k_base + d] = A_sh[i, d]
                else:
                    for i, d in T.Parallel(BT, BK):
                        t = t_base + i
                        if t < S:
                            dK_out[bx, t, hx, last_k_base + d] = A_sh[i, d]
                if need_tmp_s:
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        kn = T.Cast(accum, K_hat[bx, hx, t_base + i, d])
                        A_sh[i, d] = T.Cast(ts, aux_s[5, i] * (tmp_s[i, d] - kn * aux_s[6, i]))
                    T.sync_threads()
                    if s_aligned:
                        for i, d in T.Parallel(BT, BK):
                            dK_out[bx, t_base + i, hx, d] = A_sh[i, d]
                    else:
                        for i, d in T.Parallel(BT, BK):
                            t = t_base + i
                            if t < S:
                                dK_out[bx, t, hx, d] = A_sh[i, d]
                T.sync_threads()

            # Write dBeta and suffix-sum dDecay (aux_s[4, 5] now dead and reused as dg_a / dg_b)
            for i in T.Parallel(BT):
                t = t_base + i
                if t < S:
                    dBeta_out[bx, t, hx] = T.Cast(ts, dbeta_acc_f[i])

            if use_decay:
                for i in T.Parallel(BT):
                    aux_s[7, i] = pkd_sum_f[i]
                T.sync_threads()
                for i in T.serial(BT):
                    dg_end_pkd_v = dg_end_pkd_v + aux_s[7, i]
                for i in T.Parallel(BT):
                    aux_s[4, i] = T.if_then_else(i == BT - 1, dg_acc_f[i] + dg_end_pkd_v, dg_acc_f[i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    aux_s[5, i] = T.if_then_else(i + 1 < BT, aux_s[4, i] + aux_s[4, T.min(i + 1, BT - 1)], aux_s[4, i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    aux_s[4, i] = T.if_then_else(i + 2 < BT, aux_s[5, i] + aux_s[5, T.min(i + 2, BT - 1)], aux_s[5, i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    aux_s[5, i] = T.if_then_else(i + 4 < BT, aux_s[4, i] + aux_s[4, T.min(i + 4, BT - 1)], aux_s[4, i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    aux_s[4, i] = T.if_then_else(i + 8 < BT, aux_s[5, i] + aux_s[5, T.min(i + 8, BT - 1)], aux_s[5, i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    aux_s[5, i] = T.if_then_else(i + 16 < BT, aux_s[4, i] + aux_s[4, T.min(i + 16, BT - 1)], aux_s[4, i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    aux_s[4, i] = T.if_then_else(i + 32 < BT, aux_s[5, i] + aux_s[5, T.min(i + 32, BT - 1)], aux_s[5, i])
                T.sync_threads()
                for i in T.Parallel(BT):
                    t = t_base + i
                    if t < S:
                        dDecay_out[bx, t, hx] = T.Cast(ts, aux_s[4, i])
            else:
                for i in T.Parallel(BT):
                    t = t_base + i
                    if t < S:
                        dDecay_out[bx, t, hx] = T.Cast(ts, 0.0)

    return gdr_chunk_bwd_dqk_sm100_tmem
