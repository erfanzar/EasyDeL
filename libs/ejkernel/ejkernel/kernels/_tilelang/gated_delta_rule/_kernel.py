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

    Uses a uniform 64-row TMEM accumulator ``A_tmem (64, 64)`` with dedicated
    phase-tracked mbarriers (``p ^= 1``), 1024B-aligned SMEM tiles (2D tiles
    allocated first, packed 1D aux buffer last), ``T.use_swizzle(16)``, and
    coalesced SMEM-staged ``T.Parallel`` loads/stores (eliminating 16x TMEM scatter).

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
    NB16 = BT // 16
    N32 = BT // 32
    s_aligned = (S % BT) == 0
    log2e = _LOG2E
    exp_cap = _EXP_CAP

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
            qh = hx // ratio
            t_base = cx * BT

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples; total 70 KiB)
            A_s = T.alloc_shared((BT, BT), accum)
            T_s = T.alloc_shared((BT, BT), accum)
            M_s = T.alloc_shared((32, 32), accum)
            T_sh = T.alloc_shared((BT, BT), ts)
            K_sh = T.alloc_shared((BT, BK), ts)
            KB_sh = T.alloc_shared((BT, BK), ts)
            Out_sh = T.alloc_shared((BT, BK), ts)

            # Auxiliary 1D SMEM packed into 1024B-aligned 2D buffer LAST:
            # aux_s: [0]=beta, [1]=g_a, [2]=g_b, [3]=q_inv, [4]=k_inv (2 KiB)
            aux_s = T.alloc_shared((8, BT), accum)

            # Uniform 64-row Blackwell TMEM accumulator + dedicated phase-tracked mbarriers
            A_tmem = T.alloc_tmem((BT, BT), accum)
            mbar_a = T.alloc_barrier(1)
            mbar_w = T.alloc_barrier(1)
            mbar_u = T.alloc_barrier(1)
            p_a = T.alloc_var("int32")
            p_a = 0
            p_w = T.alloc_var("int32")
            p_w = 0
            p_u = T.alloc_var("int32")
            p_u = 0

            # Register fragments
            A_frag = T.alloc_fragment((BT, BT), accum)
            row_acc = T.alloc_fragment((NB16, 16), accum)
            M1_f = T.alloc_fragment((N32 * 16, 16), accum)
            M2_f = T.alloc_fragment((32, 32), accum)
            if use_qk_l2norm:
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
                G_cs[bx, hx, t_base + i] = aux_s[1, i]

            # 2. Compute L2 norms of Q and K across tiled Dq.
            if use_qk_l2norm:
                T.clear(q_sum_f)
                T.clear(k_sum_f)
                for kb in T.serial(Dq // BK):
                    k_base = kb * BK
                    if s_aligned:
                        for i, d in T.Parallel(BT, BK):
                            qv = T.Cast(accum, Q[bx, t_base + i, qh, k_base + d])
                            kv = T.Cast(accum, K[bx, t_base + i, qh, k_base + d])
                            sq_q_f[i, d] = qv * qv
                            sq_k_f[i, d] = kv * kv
                    else:
                        for i, d in T.Parallel(BT, BK):
                            t = t_base + i
                            in_b = t < S
                            qv = T.if_then_else(in_b, T.Cast(accum, Q[bx, T.min(t, S - 1), qh, k_base + d]), 0.0)
                            kv = T.if_then_else(in_b, T.Cast(accum, K[bx, T.min(t, S - 1), qh, k_base + d]), 0.0)
                            sq_q_f[i, d] = qv * qv
                            sq_k_f[i, d] = kv * kv
                    T.reduce_sum(sq_q_f, q_norm_f, dim=1, clear=True)
                    T.reduce_sum(sq_k_f, k_norm_f, dim=1, clear=True)
                    for i in T.Parallel(BT):
                        q_sum_f[i] = q_sum_f[i] + q_norm_f[i]
                        k_sum_f[i] = k_sum_f[i] + k_norm_f[i]
                    T.sync_threads()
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

            # 3. Store normalized Q_hat / K_hat via coalesced T.Parallel and compute A = (beta * K_hat) @ K_hat^T.
            for kb in T.serial(Dq // BK):
                k_base = kb * BK
                if s_aligned:
                    for i, d in T.Parallel(BT, BK):
                        qv = T.Cast(accum, Q[bx, t_base + i, qh, k_base + d]) * aux_s[3, i] * scale
                        kv = T.Cast(accum, K[bx, t_base + i, qh, k_base + d]) * aux_s[4, i]
                        Out_sh[i, d] = T.Cast(ts, qv)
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
                        Out_sh[i, d] = T.Cast(ts, qv)
                        K_sh[i, d] = T.Cast(ts, kv)
                        KB_sh[i, d] = T.Cast(ts, kv * aux_s[0, i])
                T.sync_threads()
                T.tcgen05_gemm(KB_sh, K_sh, A_tmem, transpose_B=True, clear_accum=(kb == 0), mbar=mbar_a[0])
                T.mbarrier_wait_parity(mbar_a[0], p_a)
                p_a = p_a ^ 1
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    Q_hat[bx, hx, t_base + i, k_base + d] = Out_sh[i, d]
                    K_hat[bx, hx, t_base + i, k_base + d] = K_sh[i, d]
                T.sync_threads()

            # 4. Drain A_tmem and mask strictly lower-triangular with causal decay -> A_s (FP32).
            T.copy(A_tmem, A_frag)
            for i, j in T.Parallel(BT, BT):
                valid_pair = i > j
                if use_decay:
                    diff = T.if_then_else(valid_pair, T.min(aux_s[1, i] - aux_s[1, j], exp_cap), -80.0)
                    A_s[i, j] = T.if_then_else(valid_pair, A_frag[i, j] * T.exp2(diff * log2e), 0.0)
                else:
                    A_s[i, j] = T.if_then_else(valid_pair, A_frag[i, j], 0.0)
                T_s[i, j] = T.if_then_else(i == j, 1.0, 0.0)
            T.sync_threads()

            # 5. Exact IEEE FP32 unit lower-triangular inverse T_s = (I + A_s)^{-1} inside SMEM.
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

            # 6. WY factor W = T @ (beta * exp(g_cs) * K_hat) via tcgen05 + coalesced Out_sh store.
            for kb in T.serial(Dq // BK):
                k_base = kb * BK
                for i, d in T.Parallel(BT, BK):
                    kv = T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
                    if use_decay:
                        eg = T.exp2(T.min(aux_s[1, i], exp_cap) * log2e)
                        KB_sh[i, d] = T.Cast(ts, kv * aux_s[0, i] * eg)
                    else:
                        KB_sh[i, d] = T.Cast(ts, kv * aux_s[0, i])
                T.sync_threads()
                T.tcgen05_gemm(T_sh, KB_sh, A_tmem, clear_accum=True, mbar=mbar_w[0])
                T.mbarrier_wait_parity(mbar_w[0], p_w)
                p_w = p_w ^ 1
                T.copy(A_tmem, A_frag)
                for i, d in T.Parallel(BT, BK):
                    Out_sh[i, d] = T.Cast(ts, A_frag[i, d])
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    W[bx, hx, t_base + i, k_base + d] = Out_sh[i, d]
                T.sync_threads()

            # 7. WY factor U = T @ (beta * V) via tcgen05 + coalesced Out_sh store.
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
                T.tcgen05_gemm(T_sh, KB_sh, A_tmem, clear_accum=True, mbar=mbar_u[0])
                T.mbarrier_wait_parity(mbar_u[0], p_u)
                p_u = p_u ^ 1
                T.copy(A_tmem, A_frag)
                for i, d in T.Parallel(BT, BV):
                    Out_sh[i, d] = T.Cast(ts, A_frag[i, d])
                T.sync_threads()
                for i, d in T.Parallel(BT, BV):
                    U[bx, hx, t_base + i, v_base + d] = Out_sh[i, d]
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

    Uses native Blackwell ``tcgen05.mma`` with uniform TMEM rows:

    * When ``Dq == 128``, ``Dv % 128 == 0``, and ``B * Hv >= 64``: uses 128-row
      uniform TMEM (``VPt_tmem (128, 64)`` + ``H_upd_tmem (128, 128)``, 192 cols,
      ``threads = 256``), computing ``VP^T = H_T_sh @ W_sh^T`` and
      ``H_upd = K_dec^T @ V_new`` in 2 single ``tcgen05`` MMAs per chunk while
      overlapping state decay scaling with ``H_upd``.
    * Otherwise (``Dq == 64`` or ``BV = 64``): uses 64-row uniform TMEM
      (``VP_tmem (64, 64)`` + ``H_upd_tmem (64, 64)``, 128 cols, ``threads = 128``)
      with 49 KiB SMEM (3-4 CTAs/SM) and coalesced ``State_f32_sh`` / ``V_new_sh``
      ``T.Parallel`` stores (eliminating 16x TMEM scatter).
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
    exp_cap = _EXP_CAP

    use_m128 = (Dq == 128) and ((Dv % 128) == 0) and (B * Hv >= 64)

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
                    for i in T.Parallel(BT):
                        aux_s[0, i] = G_cs[bx, hx, t_base + i]
                    for i, d in T.Parallel(BT, Dq):
                        W_sh[i, d] = W[bx, hx, t_base + i, d]
                    T.sync_threads()

                    # VP^T = H_T @ W^T on tcgen05, then coalesced PrevH store
                    T.tcgen05_gemm(H_T_sh, W_sh, VPt_tmem, transpose_B=True, clear_accum=True, mbar=mbar_vp[0])
                    T.mbarrier_wait_parity(mbar_vp[0], p_vp)
                    p_vp = p_vp ^ 1
                    T.sync_threads()
                    for i, j in T.Parallel(Dq, BV):
                        PrevH[bx, hx, h_base + i, v_base + j] = State_f32_sh[i, j]
                    T.sync_threads()

                    T.copy(VPt_tmem, VPt_f)
                    for j, i in T.Parallel(BV, BT):
                        State_f32_sh[i, j] = VPt_f[j, i]
                    T.sync_threads()
                    for i, j in T.Parallel(BT, BV):
                        V_new_sh[i, j] = T.Cast(
                            ts, T.Cast(accum, U[bx, hx, t_base + i, v_base + j]) - State_f32_sh[i, j]
                        )
                    T.sync_threads()
                    for i, j in T.Parallel(BT, BV):
                        V_new_all[bx, hx, t_base + i, v_base + j] = V_new_sh[i, j]

                    if use_decay:
                        g_end_exp = T.exp2(T.min(aux_s[0, BT - 1], exp_cap) * log2e)
                        for i, d in T.Parallel(BT, Dq):
                            dec = T.exp2(T.min(aux_s[0, BT - 1] - aux_s[0, i], exp_cap) * log2e)
                            W_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, hx, t_base + i, d]) * dec)
                    else:
                        g_end_exp = 1.0
                        for i, d in T.Parallel(BT, Dq):
                            W_sh[i, d] = K_hat[bx, hx, t_base + i, d]
                    T.sync_threads()

                    # H_upd = K_dec^T @ V_new on tcgen05, overlapped with H decay scaling!
                    T.tcgen05_gemm(W_sh, V_new_sh, H_upd_tmem, transpose_A=True, clear_accum=True, mbar=mbar_h[0])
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

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples; total 41 KiB)
            W_sh = T.alloc_shared((BT, BK), ts)
            H_sh = T.alloc_shared((BK, BV), ts)
            V_new_sh = T.alloc_shared((BT, BV), ts)
            State_f32_sh = T.alloc_shared((BK, BV), accum)
            aux_s = T.alloc_shared((4, BT), accum)

            # Uniform 64-row Blackwell TMEM accumulators (128 cols <= 512)
            VP_tmem = T.alloc_tmem((BT, BV), accum)
            H_upd_tmem = T.alloc_tmem((BK, BV), accum)
            mbar_vp = T.alloc_barrier(1)
            mbar_h = T.alloc_barrier(1)
            p_vp = T.alloc_var("int32")
            p_vp = 0
            p_h = T.alloc_var("int32")
            p_h = 0

            H0_frag = T.alloc_fragment((BK, BV), accum)
            if is_dq128:
                H1_frag = T.alloc_fragment((BK, BV), accum)
            Tmp_f = T.alloc_fragment((BT, BV), accum)
            g_end_exp = T.alloc_var(accum)

            for i, j in T.Parallel(BK, BV):
                State_f32_sh[i, j] = H0[bx, hx, i, v_base + j]
            T.sync_threads()
            for i, j in T.Parallel(BK, BV):
                H0_frag[i, j] = State_f32_sh[i, j]
            if is_dq128:
                T.sync_threads()
                for i, j in T.Parallel(BK, BV):
                    State_f32_sh[i, j] = H0[bx, hx, BK + i, v_base + j]
                T.sync_threads()
                for i, j in T.Parallel(BK, BV):
                    H1_frag[i, j] = State_f32_sh[i, j]
            T.sync_threads()

            for cx in T.serial(NC):
                t_base = cx * BT
                h_base = cx * Dq

                for i in T.Parallel(BT):
                    aux_s[0, i] = G_cs[bx, hx, t_base + i]

                # Half 0: PrevH[0:64] + VP = W0 @ H0
                for i, j in T.Parallel(BK, BV):
                    hv = H0_frag[i, j]
                    State_f32_sh[i, j] = hv
                    H_sh[i, j] = T.Cast(ts, hv)
                for i, d in T.Parallel(BT, BK):
                    W_sh[i, d] = W[bx, hx, t_base + i, d]
                T.sync_threads()

                T.tcgen05_gemm(W_sh, H_sh, VP_tmem, clear_accum=True, mbar=mbar_vp[0])
                T.mbarrier_wait_parity(mbar_vp[0], p_vp)
                p_vp = p_vp ^ 1
                T.sync_threads()
                for i, j in T.Parallel(BK, BV):
                    PrevH[bx, hx, h_base + i, v_base + j] = State_f32_sh[i, j]
                T.sync_threads()

                if is_dq128:
                    # Half 1: PrevH[64:128] + VP += W1 @ H1
                    for i, j in T.Parallel(BK, BV):
                        hv = H1_frag[i, j]
                        State_f32_sh[i, j] = hv
                        H_sh[i, j] = T.Cast(ts, hv)
                    for i, d in T.Parallel(BT, BK):
                        W_sh[i, d] = W[bx, hx, t_base + i, BK + d]
                    T.sync_threads()

                    T.tcgen05_gemm(W_sh, H_sh, VP_tmem, clear_accum=False, mbar=mbar_vp[0])
                    T.mbarrier_wait_parity(mbar_vp[0], p_vp)
                    p_vp = p_vp ^ 1
                    T.sync_threads()
                    for i, j in T.Parallel(BK, BV):
                        PrevH[bx, hx, h_base + BK + i, v_base + j] = State_f32_sh[i, j]
                    T.sync_threads()

                # V_new = U - VP -> V_new_sh -> coalesced V_new_all store
                T.copy(VP_tmem, Tmp_f)
                for i, j in T.Parallel(BT, BV):
                    V_new_sh[i, j] = T.Cast(ts, T.Cast(accum, U[bx, hx, t_base + i, v_base + j]) - Tmp_f[i, j])
                T.sync_threads()
                for i, j in T.Parallel(BT, BV):
                    V_new_all[bx, hx, t_base + i, v_base + j] = V_new_sh[i, j]

                if use_decay:
                    g_end_exp = T.exp2(T.min(aux_s[0, BT - 1], exp_cap) * log2e)
                else:
                    g_end_exp = 1.0

                # Update Half 0: H0 = exp(g_end) * H0 + K0_dec^T @ V_new
                if use_decay:
                    for i, d in T.Parallel(BT, BK):
                        dec = T.exp2(T.min(aux_s[0, BT - 1] - aux_s[0, i], exp_cap) * log2e)
                        W_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, hx, t_base + i, d]) * dec)
                else:
                    for i, d in T.Parallel(BT, BK):
                        W_sh[i, d] = K_hat[bx, hx, t_base + i, d]
                T.sync_threads()
                T.tcgen05_gemm(W_sh, V_new_sh, H_upd_tmem, transpose_A=True, clear_accum=True, mbar=mbar_h[0])
                if use_decay:
                    for i, j in T.Parallel(BK, BV):
                        H0_frag[i, j] = H0_frag[i, j] * g_end_exp
                T.mbarrier_wait_parity(mbar_h[0], p_h)
                p_h = p_h ^ 1
                T.copy(H_upd_tmem, Tmp_f)
                for i, j in T.Parallel(BK, BV):
                    H0_frag[i, j] = H0_frag[i, j] + Tmp_f[i, j]
                T.sync_threads()

                if is_dq128:
                    # Update Half 1: H1 = exp(g_end) * H1 + K1_dec^T @ V_new
                    if use_decay:
                        for i, d in T.Parallel(BT, BK):
                            dec = T.exp2(T.min(aux_s[0, BT - 1] - aux_s[0, i], exp_cap) * log2e)
                            W_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, hx, t_base + i, BK + d]) * dec)
                    else:
                        for i, d in T.Parallel(BT, BK):
                            W_sh[i, d] = K_hat[bx, hx, t_base + i, BK + d]
                    T.sync_threads()
                    T.tcgen05_gemm(W_sh, V_new_sh, H_upd_tmem, transpose_A=True, clear_accum=True, mbar=mbar_h[0])
                    if use_decay:
                        for i, j in T.Parallel(BK, BV):
                            H1_frag[i, j] = H1_frag[i, j] * g_end_exp
                    T.mbarrier_wait_parity(mbar_h[0], p_h)
                    p_h = p_h ^ 1
                    T.copy(H_upd_tmem, Tmp_f)
                    for i, j in T.Parallel(BK, BV):
                        H1_frag[i, j] = H1_frag[i, j] + Tmp_f[i, j]
                    T.sync_threads()

            for i, j in T.Parallel(BK, BV):
                State_f32_sh[i, j] = H0_frag[i, j]
            T.sync_threads()
            for i, j in T.Parallel(BK, BV):
                Hf[bx, hx, i, v_base + j] = State_f32_sh[i, j]
            if is_dq128:
                T.sync_threads()
                for i, j in T.Parallel(BK, BV):
                    State_f32_sh[i, j] = H1_frag[i, j]
                T.sync_threads()
                for i, j in T.Parallel(BK, BV):
                    Hf[bx, hx, BK + i, v_base + j] = State_f32_sh[i, j]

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
    ``O_tmem (64, 64)``, 128 cols), 1024B-aligned SMEM (49 KiB -> 3 CTAs/SM),
    ``T.use_swizzle(16)``, and coalesced ``Out_sh`` stores.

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
    BK = 64
    BV = 64
    s_aligned = (S % BT) == 0
    log2e = _LOG2E
    exp_cap = _EXP_CAP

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

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples; total 49 KiB)
            Q_sh = T.alloc_shared((BT, BK), ts)
            K_sh = T.alloc_shared((BT, BK), ts)
            QK_sh = T.alloc_shared((BT, BT), ts)
            H_sh = T.alloc_shared((BK, BV), ts)
            V_sh = T.alloc_shared((BT, BV), ts)
            Out_sh = T.alloc_shared((BT, BV), ts)
            aux_s = T.alloc_shared((4, BT), accum)

            # Uniform 64-row Blackwell TMEM accumulators (128 cols <= 512)
            QK_tmem = T.alloc_tmem((BT, BT), accum)
            O_tmem = T.alloc_tmem((BT, BV), accum)
            mbar_qk = T.alloc_barrier(1)
            mbar_o = T.alloc_barrier(1)
            p_qk = T.alloc_var("int32")
            p_qk = 0
            p_o = T.alloc_var("int32")
            p_o = 0

            QK_frag = T.alloc_fragment((BT, BT), accum)
            O_frag = T.alloc_fragment((BT, BV), accum)

            for i in T.Parallel(BT):
                aux_s[0, i] = G_cs[bx, hx, t_base + i]
            T.sync_threads()

            # 1. QK = Q_hat @ K_hat^T on tcgen05
            for kb in T.serial(Dq // BK):
                k_base = kb * BK
                for i, d in T.Parallel(BT, BK):
                    Q_sh[i, d] = Q_hat[bx, hx, t_base + i, k_base + d]
                    K_sh[i, d] = K_hat[bx, hx, t_base + i, k_base + d]
                T.sync_threads()
                T.tcgen05_gemm(Q_sh, K_sh, QK_tmem, transpose_B=True, clear_accum=(kb == 0), mbar=mbar_qk[0])
                T.mbarrier_wait_parity(mbar_qk[0], p_qk)
                p_qk = p_qk ^ 1
                T.sync_threads()

            T.copy(QK_tmem, QK_frag)
            for i, j in T.Parallel(BT, BT):
                valid_pair = i >= j
                if use_decay:
                    diff = T.if_then_else(valid_pair, T.min(aux_s[0, i] - aux_s[0, j], exp_cap), -80.0)
                    qkv = T.if_then_else(valid_pair, QK_frag[i, j] * T.exp2(diff * log2e), 0.0)
                else:
                    qkv = T.if_then_else(valid_pair, QK_frag[i, j], 0.0)
                QK_sh[i, j] = T.Cast(ts, qkv)
            T.sync_threads()

            # 2. O = Q_g @ PrevH + QK_m @ V_new accumulated directly in O_tmem
            for vb in T.serial(Dv // BV):
                v_base = vb * BV
                for kb in T.serial(Dq // BK):
                    k_base = kb * BK
                    if use_decay:
                        for i, d in T.Parallel(BT, BK):
                            eg = T.exp2(T.min(aux_s[0, i], exp_cap) * log2e)
                            Q_sh[i, d] = T.Cast(ts, T.Cast(accum, Q_hat[bx, hx, t_base + i, k_base + d]) * eg)
                    else:
                        for i, d in T.Parallel(BT, BK):
                            Q_sh[i, d] = Q_hat[bx, hx, t_base + i, k_base + d]
                    for d, j in T.Parallel(BK, BV):
                        H_sh[d, j] = T.Cast(ts, PrevH[bx, hx, h_base + k_base + d, v_base + j])
                    T.sync_threads()
                    T.tcgen05_gemm(Q_sh, H_sh, O_tmem, clear_accum=(kb == 0), mbar=mbar_o[0])
                    T.mbarrier_wait_parity(mbar_o[0], p_o)
                    p_o = p_o ^ 1
                    T.sync_threads()

                for i, j in T.Parallel(BT, BV):
                    V_sh[i, j] = V_new_all[bx, hx, t_base + i, v_base + j]
                T.sync_threads()
                T.tcgen05_gemm(QK_sh, V_sh, O_tmem, clear_accum=False, mbar=mbar_o[0])
                T.mbarrier_wait_parity(mbar_o[0], p_o)
                p_o = p_o ^ 1
                T.copy(O_tmem, O_frag)
                for i, j in T.Parallel(BT, BV):
                    Out_sh[i, j] = T.Cast(ts, O_frag[i, j])
                T.sync_threads()

                if s_aligned:
                    for i, j in T.Parallel(BT, BV):
                        O[bx, t_base + i, hx, v_base + j] = Out_sh[i, j]
                else:
                    for i, j in T.Parallel(BT, BV):
                        t = t_base + i
                        if t < S:
                            O[bx, t, hx, v_base + j] = Out_sh[i, j]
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

    Uses uniform 64-row TMEM accumulators (``QK_tmem``, ``dVn_tmem``,
    ``dH_upd_tmem``, 192 cols <= 512), 1024B-aligned SMEM (57 KiB -> 3 CTAs/SM),
    ``T.use_swizzle(16)``, and coalesced ``Out_f32_sh`` ``T.Parallel`` stores.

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
    exp_cap = _EXP_CAP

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

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples; total 57 KiB)
            M_sh = T.alloc_shared((BT, BK), ts)
            N_sh = T.alloc_shared((BT, BK), ts)
            QK_sh = T.alloc_shared((BT, BT), ts)
            V_sh = T.alloc_shared((BT, BV), ts)
            dH_sh = T.alloc_shared((BK, BV), ts)
            Out_f32_sh = T.alloc_shared((BK, BV), accum)
            aux_s = T.alloc_shared((4, BT), accum)

            # Uniform 64-row Blackwell TMEM accumulators (192 cols <= 512)
            QK_tmem = T.alloc_tmem((BT, BT), accum)
            dVn_tmem = T.alloc_tmem((BT, BV), accum)
            dH_upd_tmem = T.alloc_tmem((BK, BV), accum)
            mbar_qk = T.alloc_barrier(1)
            mbar_dv = T.alloc_barrier(1)
            mbar_dh = T.alloc_barrier(1)
            p_qk = T.alloc_var("int32")
            p_qk = 0
            p_dv = T.alloc_var("int32")
            p_dv = 0
            p_dh = T.alloc_var("int32")
            p_dh = 0

            dH0_frag = T.alloc_fragment((BK, BV), accum)
            if is_dq128:
                dH1_frag = T.alloc_fragment((BK, BV), accum)
            dVn_frag = T.alloc_fragment((BT, BV), accum)
            Tmp_f = T.alloc_fragment((BT, BV), accum)
            g_end_exp = T.alloc_var(accum)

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

                for i in T.Parallel(BT):
                    aux_s[0, i] = G_cs[bx, hx, t_base + i]

                # Store dH_all coalesced via Out_f32_sh
                for i, j in T.Parallel(BK, BV):
                    Out_f32_sh[i, j] = dH0_frag[i, j]
                T.sync_threads()
                for i, j in T.Parallel(BK, BV):
                    dH_all[bx, hx, h_base + i, v_base + j] = Out_f32_sh[i, j]
                if is_dq128:
                    T.sync_threads()
                    for i, j in T.Parallel(BK, BV):
                        Out_f32_sh[i, j] = dH1_frag[i, j]
                    T.sync_threads()
                    for i, j in T.Parallel(BK, BV):
                        dH_all[bx, hx, h_base + BK + i, v_base + j] = Out_f32_sh[i, j]
                T.sync_threads()

                # 1. Recompute QK_m = causal_decay(Q_hat @ K_hat^T) on tcgen05
                for kb in T.serial(Dq // BK):
                    k_base = kb * BK
                    for i, d in T.Parallel(BT, BK):
                        M_sh[i, d] = Q_hat[bx, hx, t_base + i, k_base + d]
                        N_sh[i, d] = K_hat[bx, hx, t_base + i, k_base + d]
                    T.sync_threads()
                    T.tcgen05_gemm(M_sh, N_sh, QK_tmem, transpose_B=True, clear_accum=(kb == 0), mbar=mbar_qk[0])
                    T.mbarrier_wait_parity(mbar_qk[0], p_qk)
                    p_qk = p_qk ^ 1
                    T.sync_threads()

                T.copy(QK_tmem, Tmp_f)
                for i, j in T.Parallel(BT, BT):
                    valid_pair = i >= j
                    if use_decay:
                        diff = T.if_then_else(valid_pair, T.min(aux_s[0, i] - aux_s[0, j], exp_cap), -80.0)
                        qkv = T.if_then_else(valid_pair, Tmp_f[i, j] * T.exp2(diff * log2e), 0.0)
                    else:
                        qkv = T.if_then_else(valid_pair, Tmp_f[i, j], 0.0)
                    QK_sh[i, j] = T.Cast(ts, qkv)

                # Load dO into V_sh (zero-padded for t >= S without float16 if_then_else broadcast)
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
                T.sync_threads()

                # 2. dV_new = QK_m^T @ dO + K_dec @ dH_next accumulated in dVn_tmem
                T.tcgen05_gemm(QK_sh, V_sh, dVn_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dv[0])
                T.mbarrier_wait_parity(mbar_dv[0], p_dv)
                p_dv = p_dv ^ 1
                T.sync_threads()

                if use_decay:
                    g_end_exp = T.exp2(T.min(aux_s[0, BT - 1], exp_cap) * log2e)
                else:
                    g_end_exp = 1.0

                # Half 0: dVn += K0_dec @ dH0
                if use_decay:
                    for i, d in T.Parallel(BT, BK):
                        dec = T.exp2(T.min(aux_s[0, BT - 1] - aux_s[0, i], exp_cap) * log2e)
                        M_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, hx, t_base + i, d]) * dec)
                else:
                    for i, d in T.Parallel(BT, BK):
                        M_sh[i, d] = K_hat[bx, hx, t_base + i, d]
                for i, j in T.Parallel(BK, BV):
                    dH_sh[i, j] = T.Cast(ts, dH0_frag[i, j])
                T.sync_threads()
                T.tcgen05_gemm(M_sh, dH_sh, dVn_tmem, clear_accum=False, mbar=mbar_dv[0])
                T.mbarrier_wait_parity(mbar_dv[0], p_dv)
                p_dv = p_dv ^ 1
                T.sync_threads()

                if is_dq128:
                    # Half 1: dVn += K1_dec @ dH1
                    if use_decay:
                        for i, d in T.Parallel(BT, BK):
                            dec = T.exp2(T.min(aux_s[0, BT - 1] - aux_s[0, i], exp_cap) * log2e)
                            M_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, hx, t_base + i, BK + d]) * dec)
                    else:
                        for i, d in T.Parallel(BT, BK):
                            M_sh[i, d] = K_hat[bx, hx, t_base + i, BK + d]
                    for i, j in T.Parallel(BK, BV):
                        dH_sh[i, j] = T.Cast(ts, dH1_frag[i, j])
                    T.sync_threads()
                    T.tcgen05_gemm(M_sh, dH_sh, dVn_tmem, clear_accum=False, mbar=mbar_dv[0])
                    T.mbarrier_wait_parity(mbar_dv[0], p_dv)
                    p_dv = p_dv ^ 1
                    T.sync_threads()

                # Drain dVn_tmem -> coalesced store dV_new_all via Out_f32_sh
                T.copy(dVn_tmem, dVn_frag)
                for i, j in T.Parallel(BT, BV):
                    Out_f32_sh[i, j] = dVn_frag[i, j]
                T.sync_threads()
                for i, j in T.Parallel(BT, BV):
                    dV_new_all[bx, hx, t_base + i, v_base + j] = Out_f32_sh[i, j]

                # 3. dH = exp(g_end) * dH + Q_g^T @ dO - W^T @ dV_new
                # 3a: Q0_g^T @ dO (V_sh still holds dO!)
                if use_decay:
                    for i, d in T.Parallel(BT, BK):
                        eg = T.exp2(T.min(aux_s[0, i], exp_cap) * log2e)
                        M_sh[i, d] = T.Cast(ts, T.Cast(accum, Q_hat[bx, hx, t_base + i, d]) * eg)
                else:
                    for i, d in T.Parallel(BT, BK):
                        M_sh[i, d] = Q_hat[bx, hx, t_base + i, d]
                T.sync_threads()
                T.tcgen05_gemm(M_sh, V_sh, dH_upd_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh[0])
                if use_decay:
                    for i, j in T.Parallel(BK, BV):
                        dH0_frag[i, j] = dH0_frag[i, j] * g_end_exp
                T.mbarrier_wait_parity(mbar_dh[0], p_dh)
                p_dh = p_dh ^ 1
                T.copy(dH_upd_tmem, Tmp_f)
                for i, j in T.Parallel(BK, BV):
                    dH0_frag[i, j] = dH0_frag[i, j] + Tmp_f[i, j]
                T.sync_threads()

                if is_dq128:
                    # 3a half 1: Q1_g^T @ dO
                    if use_decay:
                        for i, d in T.Parallel(BT, BK):
                            eg = T.exp2(T.min(aux_s[0, i], exp_cap) * log2e)
                            M_sh[i, d] = T.Cast(ts, T.Cast(accum, Q_hat[bx, hx, t_base + i, BK + d]) * eg)
                    else:
                        for i, d in T.Parallel(BT, BK):
                            M_sh[i, d] = Q_hat[bx, hx, t_base + i, BK + d]
                    T.sync_threads()
                    T.tcgen05_gemm(M_sh, V_sh, dH_upd_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh[0])
                    if use_decay:
                        for i, j in T.Parallel(BK, BV):
                            dH1_frag[i, j] = dH1_frag[i, j] * g_end_exp
                    T.mbarrier_wait_parity(mbar_dh[0], p_dh)
                    p_dh = p_dh ^ 1
                    T.copy(dH_upd_tmem, Tmp_f)
                    for i, j in T.Parallel(BK, BV):
                        dH1_frag[i, j] = dH1_frag[i, j] + Tmp_f[i, j]
                    T.sync_threads()

                # 3b: -W^T @ dV_new = W^T @ (-dV_new)
                for i, j in T.Parallel(BT, BV):
                    V_sh[i, j] = T.Cast(ts, -dVn_frag[i, j])
                for i, d in T.Parallel(BT, BK):
                    M_sh[i, d] = W[bx, hx, t_base + i, d]
                T.sync_threads()
                T.tcgen05_gemm(M_sh, V_sh, dH_upd_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh[0])
                T.mbarrier_wait_parity(mbar_dh[0], p_dh)
                p_dh = p_dh ^ 1
                T.copy(dH_upd_tmem, Tmp_f)
                for i, j in T.Parallel(BK, BV):
                    dH0_frag[i, j] = dH0_frag[i, j] + Tmp_f[i, j]
                T.sync_threads()

                if is_dq128:
                    for i, d in T.Parallel(BT, BK):
                        M_sh[i, d] = W[bx, hx, t_base + i, BK + d]
                    T.sync_threads()
                    T.tcgen05_gemm(M_sh, V_sh, dH_upd_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh[0])
                    T.mbarrier_wait_parity(mbar_dh[0], p_dh)
                    p_dh = p_dh ^ 1
                    T.copy(dH_upd_tmem, Tmp_f)
                    for i, j in T.Parallel(BK, BV):
                        dH1_frag[i, j] = dH1_frag[i, j] + Tmp_f[i, j]
                    T.sync_threads()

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

    Uses uniform 64-row TMEM accumulators (``Mat1_tmem``, ``Mat2_tmem``,
    ``Out_tmem``, 192 cols <= 512), 1024B-aligned SMEM (57 KiB -> 3 CTAs/SM),
    ``T.use_swizzle(16)``, explicit ``p ^= 1`` parity tracking, and coalesced
    SMEM-staged stores for ``dV``, ``dQK_raw_out``, ``dKK_out``, and ``dK_beta_g_out``.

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
    exp_cap = _EXP_CAP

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

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples; total 57 KiB)
            F_s = T.alloc_shared((BT, BT), accum)
            T_sh = T.alloc_shared((BT, BT), ts)
            M_sh = T.alloc_shared((BT, BT), ts)
            A_sh = T.alloc_shared((BT, BK), ts)
            B_sh = T.alloc_shared((BT, BK), ts)
            H_sh = T.alloc_shared((BK, BV), ts)

            # Auxiliary 1D SMEM packed into 1024B-aligned 2D buffer LAST:
            # aux_s: [0]=g_cs, [1]=beta, [2]=h_row (1 KiB)
            aux_s = T.alloc_shared((4, BT), accum)

            # Uniform 64-row Blackwell TMEM accumulators (192 cols <= 512)
            Mat1_tmem = T.alloc_tmem((BT, BT), accum)
            Mat2_tmem = T.alloc_tmem((BT, BT), accum)
            Out_tmem = T.alloc_tmem((BT, BK), accum)
            mbar_m1 = T.alloc_barrier(1)
            mbar_m2 = T.alloc_barrier(1)
            mbar_out = T.alloc_barrier(1)
            p_m1 = T.alloc_var("int32")
            p_m1 = 0
            p_m2 = T.alloc_var("int32")
            p_m2 = 0
            p_out = T.alloc_var("int32")
            p_out = 0

            Mat1_f = T.alloc_fragment((BT, BT), accum)
            Mat2_f = T.alloc_fragment((BT, BT), accum)
            Out_f = T.alloc_fragment((BT, BK), accum)
            dbeta_acc_f = T.alloc_fragment((BT,), accum)
            if use_decay:
                prod_h_f = T.alloc_fragment((BK, BV), accum)
                h_row_f = T.alloc_fragment((BK,), accum)
                dg_acc_f = T.alloc_fragment((BT,), accum)
                dg_end_v = T.alloc_var(accum)
                T.clear(dg_acc_f)
                dg_end_v = 0.0

            T.clear(dbeta_acc_f)
            for i in T.Parallel(BT):
                t = t_base + i
                aux_s[0, i] = G_cs[bx, hx, t_base + i]
                aux_s[1, i] = T.if_then_else(t < S, T.Cast(accum, Beta[bx, T.min(t, S - 1), hx]), 0.0)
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
                    T.tcgen05_gemm(A_sh, B_sh, Mat2_tmem, transpose_B=True, clear_accum=(kb == 0), mbar=mbar_m2[0])
                    T.mbarrier_wait_parity(mbar_m2[0], p_m2)
                    p_m2 = p_m2 ^ 1
                    T.sync_threads()
                T.copy(Mat2_tmem, Mat2_f)

            T.copy(Mat1_tmem, Mat1_f)
            for i, j in T.Parallel(BT, BT):
                valid_pair = i >= j
                if use_decay:
                    diff = T.if_then_else(valid_pair, T.min(aux_s[0, i] - aux_s[0, j], exp_cap), -80.0)
                    dqk_v = T.if_then_else(valid_pair, Mat1_f[i, j] * T.exp2(diff * log2e), 0.0)
                    F_s[i, j] = dqk_v
                    Mat1_f[i, j] = dqk_v * Mat2_f[i, j]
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
                for j in T.serial(BT):
                    for i in T.Parallel(BT):
                        dg_acc_f[i] = dg_acc_f[i] + F_s[i, j] - F_s[j, i]
            T.sync_threads()

            # 2. dV_beta = T^T @ dVn -> dV, dBeta_v; accumulate dT = dVn @ V_beta^T (+ dW @ K_beta_g^T in step 3).
            for vb in T.serial(Dv // BV):
                v_base = vb * BV
                for i, j in T.Parallel(BT, BV):
                    t = t_base + i
                    vv = T.if_then_else(t < S, T.Cast(accum, V[bx, T.min(t, S - 1), hx, v_base + j]), 0.0)
                    A_sh[i, j] = T.Cast(ts, dV_new_all[bx, hx, t_base + i, v_base + j])
                    B_sh[i, j] = T.Cast(ts, vv * aux_s[1, i])
                T.sync_threads()
                T.tcgen05_gemm(A_sh, B_sh, Mat1_tmem, transpose_B=True, clear_accum=(vb == 0), mbar=mbar_m1[0])
                T.mbarrier_wait_parity(mbar_m1[0], p_m1)
                p_m1 = p_m1 ^ 1
                T.tcgen05_gemm(T_sh, A_sh, Out_tmem, transpose_A=True, clear_accum=True, mbar=mbar_out[0])
                T.mbarrier_wait_parity(mbar_out[0], p_out)
                p_out = p_out ^ 1
                T.sync_threads()
                T.copy(Out_tmem, Out_f)
                for i, j in T.Parallel(BT, BV):
                    t = t_base + i
                    vv = T.if_then_else(t < S, T.Cast(accum, V[bx, T.min(t, S - 1), hx, v_base + j]), 0.0)
                    F_s[i, j] = Out_f[i, j] * vv
                    B_sh[i, j] = T.Cast(ts, Out_f[i, j] * aux_s[1, i])
                T.sync_threads()
                if s_aligned:
                    for i, j in T.Parallel(BT, BV):
                        dV[bx, t_base + i, hx, v_base + j] = B_sh[i, j]
                else:
                    for i, j in T.Parallel(BT, BV):
                        t = t_base + i
                        if t < S:
                            dV[bx, t, hx, v_base + j] = B_sh[i, j]
                for j in T.serial(BV):
                    for i in T.Parallel(BT):
                        dbeta_acc_f[i] = dbeta_acc_f[i] + F_s[i, j]
                T.sync_threads()

            for i in T.Parallel(BT):
                dBeta_v[bx, hx, t_base + i] = dbeta_acc_f[i]

            # 3. For each kb: dW = -dVn @ H^T, dT += dW @ K_beta_g^T, dK_beta_g = T^T @ dW, dg_end += sum(dH * H).
            for kb in T.serial(Dq // BK):
                k_base = kb * BK
                for vb in T.serial(Dv // BV):
                    v_base = vb * BV
                    for i, j in T.Parallel(BT, BV):
                        A_sh[i, j] = T.Cast(ts, -dV_new_all[bx, hx, t_base + i, v_base + j])
                    for d, j in T.Parallel(BK, BV):
                        hv = PrevH[bx, hx, h_base + k_base + d, v_base + j]
                        H_sh[d, j] = T.Cast(ts, hv)
                        if use_decay:
                            prod_h_f[d, j] = hv * dH_all[bx, hx, h_base + k_base + d, v_base + j]
                    T.sync_threads()
                    T.tcgen05_gemm(A_sh, H_sh, Out_tmem, transpose_B=True, clear_accum=(vb == 0), mbar=mbar_out[0])
                    T.mbarrier_wait_parity(mbar_out[0], p_out)
                    p_out = p_out ^ 1
                    if use_decay:
                        T.reduce_sum(prod_h_f, h_row_f, dim=1, clear=True)
                        for d in T.Parallel(BK):
                            aux_s[2, d] = h_row_f[d]
                        T.sync_threads()
                        for d in T.serial(BK):
                            dg_end_v = dg_end_v + aux_s[2, d]
                    T.sync_threads()

                T.copy(Out_tmem, Out_f)
                for i, d in T.Parallel(BT, BK):
                    A_sh[i, d] = T.Cast(ts, Out_f[i, d])
                    kv = T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
                    if use_decay:
                        eg = T.exp2(T.min(aux_s[0, i], exp_cap) * log2e)
                        B_sh[i, d] = T.Cast(ts, kv * aux_s[1, i] * eg)
                    else:
                        B_sh[i, d] = T.Cast(ts, kv * aux_s[1, i])
                T.sync_threads()

                # Accumulate into Mat1_tmem (dT) and compute dK_beta_g = T^T @ dW on tcgen05
                T.tcgen05_gemm(A_sh, B_sh, Mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_m1[0])
                T.mbarrier_wait_parity(mbar_m1[0], p_m1)
                p_m1 = p_m1 ^ 1
                T.tcgen05_gemm(T_sh, A_sh, Out_tmem, transpose_A=True, clear_accum=True, mbar=mbar_out[0])
                T.mbarrier_wait_parity(mbar_out[0], p_out)
                p_out = p_out ^ 1
                T.copy(Out_tmem, Out_f)

                for i, d in T.Parallel(BT, BK):
                    F_s[i, d] = Out_f[i, d]
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    dK_beta_g_out[bx, hx, t_base + i, k_base + d] = F_s[i, d]
                if use_decay:
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        kv = T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
                        eg = T.exp2(T.min(aux_s[0, i], exp_cap) * log2e)
                        F_s[i, d] = Out_f[i, d] * kv * aux_s[1, i] * eg
                    T.sync_threads()
                    for d in T.serial(BK):
                        for i in T.Parallel(BT):
                            dg_acc_f[i] = dg_acc_f[i] + F_s[i, d]
                T.sync_threads()

            # 4. dA = strict_lower(-T^T @ dT @ T^T) via two tcgen05 MMAs; dKK = dA * E_a & F_a decay grad.
            T.copy(Mat1_tmem, Mat1_f)
            for i, j in T.Parallel(BT, BT):
                M_sh[i, j] = T.Cast(ts, Mat1_f[i, j])
            T.sync_threads()
            T.tcgen05_gemm(T_sh, M_sh, Mat2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_m2[0])
            T.mbarrier_wait_parity(mbar_m2[0], p_m2)
            p_m2 = p_m2 ^ 1
            T.sync_threads()
            T.copy(Mat2_tmem, Mat2_f)
            for i, j in T.Parallel(BT, BT):
                M_sh[i, j] = T.Cast(ts, -Mat2_f[i, j])
            T.sync_threads()
            T.tcgen05_gemm(M_sh, T_sh, Mat1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_m1[0])
            T.mbarrier_wait_parity(mbar_m1[0], p_m1)
            p_m1 = p_m1 ^ 1
            T.sync_threads()

            if use_decay:
                for kb in T.serial(Dq // BK):
                    k_base = kb * BK
                    for i, d in T.Parallel(BT, BK):
                        kv = K_hat[bx, hx, t_base + i, k_base + d]
                        B_sh[i, d] = kv
                        A_sh[i, d] = T.Cast(ts, T.Cast(accum, kv) * aux_s[1, i])
                    T.sync_threads()
                    T.tcgen05_gemm(A_sh, B_sh, Mat2_tmem, transpose_B=True, clear_accum=(kb == 0), mbar=mbar_m2[0])
                    T.mbarrier_wait_parity(mbar_m2[0], p_m2)
                    p_m2 = p_m2 ^ 1
                    T.sync_threads()
                T.copy(Mat2_tmem, Mat2_f)

            T.copy(Mat1_tmem, Mat1_f)
            for i, j in T.Parallel(BT, BT):
                valid_pair = i > j
                if use_decay:
                    diff = T.if_then_else(valid_pair, T.min(aux_s[0, i] - aux_s[0, j], exp_cap), -80.0)
                    dkk_v = T.if_then_else(valid_pair, Mat1_f[i, j] * T.exp2(diff * log2e), 0.0)
                    F_s[i, j] = dkk_v
                    Mat1_f[i, j] = dkk_v * Mat2_f[i, j]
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
                for j in T.serial(BT):
                    for i in T.Parallel(BT):
                        dg_acc_f[i] = dg_acc_f[i] + F_s[i, j] - F_s[j, i]
                for i in T.Parallel(BT):
                    g_end_e = T.exp2(T.min(aux_s[0, BT - 1], exp_cap) * log2e)
                    extra = T.if_then_else(i == BT - 1, dg_end_v * g_end_e, 0.0)
                    dg_part1[bx, hx, t_base + i] = dg_acc_f[i] + extra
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

    Uses uniform 64-row TMEM accumulators (``Acc1_tmem``, ``Acc2_tmem``, 128 cols),
    1024B-aligned SMEM (75-91 KiB -> 2 CTAs/SM), ``T.use_swizzle(16)``, explicit
    ``p ^= 1`` parity tracking, and coalesced ``A_sh`` stores for ``dQ_out`` / ``dK_out``.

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
    s_aligned = (S % BT) == 0
    log2e = _LOG2E
    exp_cap = _EXP_CAP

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

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples)
            tmp_s = T.alloc_shared((BT, Dq), accum)
            red_s = T.alloc_shared((BT, BK), accum)
            dQK_sh = T.alloc_shared((BT, BT), ts)
            dKK_sh = T.alloc_shared((BT, BT), ts)
            A_sh = T.alloc_shared((BT, BK), ts)
            V_sh = T.alloc_shared((BT, BV), ts)
            H_sh = T.alloc_shared((BK, BV), ts)

            # Auxiliary 1D SMEM packed into 1024B-aligned 2D buffer LAST:
            # aux_s: [0]=g_cs, [1]=eg, [2]=ed, [3]=beta, [4]=dg_a, [5]=dg_b,
            #        [6]=dot, [7]=q_inv, [8]=k_inv, [9]=pkd_row (3 KiB)
            aux_s = T.alloc_shared((12, BT), accum)

            # Uniform 64-row Blackwell TMEM accumulators (128 cols <= 512)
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
                aux_s[0, i] = G_cs[bx, hx, t_base + i]
                aux_s[3, i] = T.if_then_else(t < S, T.Cast(accum, Beta[bx, T.min(t, S - 1), hx]), 0.0)
                if use_decay:
                    dg_acc_f[i] = dg_part1[bx, hx, t_base + i]
                dbeta_acc_f[i] = dBeta_v[bx, hx, t_base + i]
                aux_s[7, i] = Q_inv[bx, hx, t_base + i]
                aux_s[8, i] = K_inv[bx, hx, t_base + i]
            for i, j in T.Parallel(BT, BT):
                dQK_sh[i, j] = T.Cast(ts, dQK_raw[bx, hx, t_base + i, j])
                dKK_sh[i, j] = T.Cast(ts, dKK[bx, hx, t_base + i, j])
            T.sync_threads()

            for i in T.Parallel(BT):
                if use_decay:
                    aux_s[1, i] = T.exp2(T.min(aux_s[0, i], exp_cap) * log2e)
                    aux_s[2, i] = T.exp2(T.min(aux_s[0, BT - 1] - aux_s[0, i], exp_cap) * log2e)
                else:
                    aux_s[1, i] = 1.0
                    aux_s[2, i] = 1.0
            T.sync_threads()

            # Pass 1: dQ = (dQ_g * exp(g) + dQK_raw @ K_hat) * scale (+ L2-norm bwd if enabled)
            if use_qk_l2norm:
                T.clear(dot_acc_f)
            for kb in T.serial(Dq // BK):
                k_base = kb * BK
                for vb in T.serial(Dv // BV):
                    v_base = vb * BV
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
                    T.tcgen05_gemm(V_sh, H_sh, Acc1_tmem, transpose_B=True, clear_accum=(vb == 0), mbar=mbar_1[0])
                    T.mbarrier_wait_parity(mbar_1[0], p_1)
                    p_1 = p_1 ^ 1
                    T.sync_threads()

                for i, d in T.Parallel(BT, BK):
                    A_sh[i, d] = K_hat[bx, hx, t_base + i, k_base + d]
                T.sync_threads()
                T.tcgen05_gemm(dQK_sh, A_sh, Acc2_tmem, clear_accum=True, mbar=mbar_2[0])
                T.mbarrier_wait_parity(mbar_2[0], p_2)
                p_2 = p_2 ^ 1
                T.sync_threads()

                T.copy(Acc1_tmem, Acc1_f)
                T.copy(Acc2_tmem, Acc2_f)

                if use_decay:
                    for i, d in T.Parallel(BT, BK):
                        qv = T.Cast(accum, Q_hat[bx, hx, t_base + i, k_base + d])
                        red_s[i, d] = Acc1_f[i, d] * qv * aux_s[1, i]
                    T.sync_threads()
                    for d in T.serial(BK):
                        for i in T.Parallel(BT):
                            dg_acc_f[i] = dg_acc_f[i] + red_s[i, d]
                    T.sync_threads()

                for i, d in T.Parallel(BT, BK):
                    dq_val = (Acc1_f[i, d] * aux_s[1, i] + Acc2_f[i, d]) * scale
                    if use_qk_l2norm:
                        tmp_s[i, k_base + d] = dq_val
                        qn = T.Cast(accum, Q_hat[bx, hx, t_base + i, k_base + d]) * inv_scale
                        red_s[i, d] = dq_val * qn
                    else:
                        A_sh[i, d] = T.Cast(ts, dq_val)
                T.sync_threads()
                if use_qk_l2norm:
                    for d in T.serial(BK):
                        for i in T.Parallel(BT):
                            dot_acc_f[i] = dot_acc_f[i] + red_s[i, d]
                else:
                    if s_aligned:
                        for i, d in T.Parallel(BT, BK):
                            dQ_out[bx, t_base + i, hx, k_base + d] = A_sh[i, d]
                    else:
                        for i, d in T.Parallel(BT, BK):
                            t = t_base + i
                            if t < S:
                                dQ_out[bx, t, hx, k_base + d] = A_sh[i, d]
                T.sync_threads()

            if use_qk_l2norm:
                for i in T.Parallel(BT):
                    aux_s[6, i] = dot_acc_f[i]
                T.sync_threads()
                for kb in T.serial(Dq // BK):
                    k_base = kb * BK
                    for i, d in T.Parallel(BT, BK):
                        qn = T.Cast(accum, Q_hat[bx, hx, t_base + i, k_base + d]) * inv_scale
                        A_sh[i, d] = T.Cast(ts, aux_s[7, i] * (tmp_s[i, k_base + d] - qn * aux_s[6, i]))
                    T.sync_threads()
                    if s_aligned:
                        for i, d in T.Parallel(BT, BK):
                            dQ_out[bx, t_base + i, hx, k_base + d] = A_sh[i, d]
                    else:
                        for i, d in T.Parallel(BT, BK):
                            t = t_base + i
                            if t < S:
                                dQ_out[bx, t, hx, k_base + d] = A_sh[i, d]
                    T.sync_threads()

            # Pass 2: dK, dBeta, dg_pkd (+ L2-norm bwd reusing tmp_s)
            if use_qk_l2norm:
                T.clear(dot_acc_f)
            for kb in T.serial(Dq // BK):
                k_base = kb * BK
                for vb in T.serial(Dv // BV):
                    v_base = vb * BV
                    for i, j in T.Parallel(BT, BV):
                        V_sh[i, j] = V_new_all[bx, hx, t_base + i, v_base + j]
                    for d, j in T.Parallel(BK, BV):
                        H_sh[d, j] = T.Cast(ts, dH_all[bx, hx, h_base + k_base + d, v_base + j])
                    T.sync_threads()
                    T.tcgen05_gemm(V_sh, H_sh, Acc1_tmem, transpose_B=True, clear_accum=(vb == 0), mbar=mbar_1[0])
                    T.mbarrier_wait_parity(mbar_1[0], p_1)
                    p_1 = p_1 ^ 1
                    T.sync_threads()

                # dK_beta_intra = dKK @ K_hat
                for i, d in T.Parallel(BT, BK):
                    A_sh[i, d] = K_hat[bx, hx, t_base + i, k_base + d]
                T.sync_threads()
                T.tcgen05_gemm(dKK_sh, A_sh, Acc2_tmem, clear_accum=True, mbar=mbar_2[0])
                T.mbarrier_wait_parity(mbar_2[0], p_2)
                p_2 = p_2 ^ 1
                T.copy(Acc2_tmem, dKb_f)
                T.sync_threads()

                # dK_intra = dQK_raw^T @ Q_hat + dKK^T @ (beta * K_hat) accumulated in Acc2_tmem
                for i, d in T.Parallel(BT, BK):
                    A_sh[i, d] = Q_hat[bx, hx, t_base + i, k_base + d]
                T.sync_threads()
                T.tcgen05_gemm(dQK_sh, A_sh, Acc2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_2[0])
                T.mbarrier_wait_parity(mbar_2[0], p_2)
                p_2 = p_2 ^ 1
                T.sync_threads()

                for i, d in T.Parallel(BT, BK):
                    A_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d]) * aux_s[3, i])
                T.sync_threads()
                T.tcgen05_gemm(dKK_sh, A_sh, Acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_2[0])
                T.mbarrier_wait_parity(mbar_2[0], p_2)
                p_2 = p_2 ^ 1
                T.sync_threads()

                T.copy(Acc1_tmem, Acc1_f)
                T.copy(Acc2_tmem, Acc2_f)

                if use_decay:
                    for i, d in T.Parallel(BT, BK):
                        kv = T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
                        red_s[i, d] = Acc1_f[i, d] * kv * aux_s[2, i]
                    T.sync_threads()
                    T.clear(pkd_f)
                    for d in T.serial(BK):
                        for i in T.Parallel(BT):
                            pkd_f[i] = pkd_f[i] + red_s[i, d]
                    for i in T.Parallel(BT):
                        aux_s[9, i] = pkd_f[i]
                        dg_acc_f[i] = dg_acc_f[i] - pkd_f[i]
                    T.sync_threads()
                    for i in T.serial(BT):
                        dg_end_pkd_v = dg_end_pkd_v + aux_s[9, i]
                    T.sync_threads()

                for i, d in T.Parallel(BT, BK):
                    kv = T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
                    dk_beta_val = dK_beta_g[bx, hx, t_base + i, k_base + d] * aux_s[1, i] + dKb_f[i, d]
                    dk_val = Acc2_f[i, d] + Acc1_f[i, d] * aux_s[2, i] + dk_beta_val * aux_s[3, i]
                    red_s[i, d] = dk_beta_val * kv
                    if use_qk_l2norm:
                        tmp_s[i, k_base + d] = dk_val
                    else:
                        A_sh[i, d] = T.Cast(ts, dk_val)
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
                else:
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
                for kb in T.serial(Dq // BK):
                    k_base = kb * BK
                    for i, d in T.Parallel(BT, BK):
                        kn = T.Cast(accum, K_hat[bx, hx, t_base + i, k_base + d])
                        A_sh[i, d] = T.Cast(ts, aux_s[8, i] * (tmp_s[i, k_base + d] - kn * aux_s[6, i]))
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

            # Write dBeta and suffix-sum dDecay
            for i in T.Parallel(BT):
                t = t_base + i
                if t < S:
                    dBeta_out[bx, t, hx] = T.Cast(ts, dbeta_acc_f[i])

            if use_decay:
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
