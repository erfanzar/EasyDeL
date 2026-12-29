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
        T_mat: T.Tensor((B, Hv, S_pad, BT), ts),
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
                tv = T.Cast(ts, T_s[i, j])
                T_mat[bx, hx, t_base + i, j] = tv
                T_sh[i, j] = tv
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
    state_dtype=None,
):
    """Stage 2: Inter-chunk state recurrence using 100% Tensor-Core ``T.gemm``.

    Grid: ``T.Kernel(Dv // BV, H_v, B)`` — independent across V columns!
    Loops over ``NC = ceil(S / BT)`` chunks, keeping ``H`` in FP32 registers.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    st_ts = _dtype_str(state_dtype) if state_dtype is not None else accum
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
        PrevH: T.Tensor((B, Hv, H_pad, Dv), st_ts),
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
                    PrevH[bx, hx, h_base + i, v_base + j] = T.Cast(st_ts, H_frag[i, j])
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
    state_dtype=None,
    threads: int = 128,
):
    """Stage 3: Parallel intra/inter-chunk output ``O = Q_g @ PrevH + QK_m @ V_new`` via ``T.gemm``.

    Grid: ``T.Kernel(NC, H_v, B)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    st_ts = _dtype_str(state_dtype) if state_dtype is not None else accum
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
        PrevH: T.Tensor((B, Hv, H_pad, Dv), st_ts),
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
    state_dtype=None,
):
    """Backward Stage B1: Reverse chunk recurrence for ``dH`` and ``dV_new`` via ``T.gemm``.

    Grid: ``T.Kernel(Dv // BV, H_v, B)`` — independent across V columns!
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    st_ts = _dtype_str(state_dtype) if state_dtype is not None else accum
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
        dH_all: T.Tensor((B, Hv, H_pad, Dv), st_ts),
        dV_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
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
                    dH_all[bx, hx, h_base + i, v_base + j] = T.Cast(st_ts, dH_frag[i, j])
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
                    dV_new_all[bx, hx, t_base + i, v_base + j] = T.Cast(ts, dVn_frag[i, j])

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
    state_dtype=None,
    threads: int = 128,
):
    """Backward Stage B2a: Parallel intra-chunk WY adjoints ``(dV, dBeta_v, dQK_raw, dKK, dK_beta_g, dg_part1)``.

    Grid: ``T.Kernel(NC, H_v, B)``. 100% Tensor-Core ``T.gemm``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    st_ts = _dtype_str(state_dtype) if state_dtype is not None else accum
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
        T_mat: T.Tensor((B, Hv, S_pad, BT), ts),
        PrevH: T.Tensor((B, Hv, H_pad, Dv), st_ts),
        dH_all: T.Tensor((B, Hv, H_pad, Dv), st_ts),
        V_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
        dV_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
        dO: T.Tensor((B, S, Hv, Dv), ts),
        dV: T.Tensor((B, S, Hv, Dv), ts),
        dBeta_v: T.Tensor((B, Hv, S_pad), accum),
        dQK_raw_out: T.Tensor((B, Hv, S_pad, BT), ts),
        dKK_out: T.Tensor((B, Hv, S_pad, BT), ts),
        dK_beta_g_out: T.Tensor((B, Hv, S_pad, Dq), st_ts),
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
                T_sh[i, j] = T_mat[bx, hx, t_base + i, j]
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
                    dQK_raw_out[bx, hx, t_base + i, j] = T.Cast(ts, dqk_raw)
                    F_s[i, j] = dqk_raw * Mat2_f[i, j]
                else:
                    dQK_raw_out[bx, hx, t_base + i, j] = T.Cast(ts, T.if_then_else(valid_pair, Mat1_f[i, j], 0.0))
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
                        V1_sh[i, j] = T.Cast(ts, -T.Cast(accum, dV_new_all[bx, hx, t_base + i, v_base + j]))
                    for d, j in T.Parallel(BK, BV):
                        hv = T.Cast(accum, PrevH[bx, hx, h_base + k_base + d, v_base + j])
                        H_sh[d, j] = T.Cast(ts, hv)
                        if use_decay:
                            prod_h_f[d, j] = hv * T.Cast(accum, dH_all[bx, hx, h_base + k_base + d, v_base + j])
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
                    kv = T.Cast(accum, K_hat[bx, qh, t_base + i, k_base + d])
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
                    dK_beta_g_out[bx, hx, t_base + i, k_base + d] = T.Cast(st_ts, dKbg_f[i, d])
                    if use_decay:
                        kv = T.Cast(accum, K_hat[bx, qh, t_base + i, k_base + d])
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
                        kv = T.Cast(accum, K_hat[bx, qh, t_base + i, k_base + d])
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
                    dKK_out[bx, hx, t_base + i, j] = T.Cast(ts, dkk)
                    F_s[i, j] = dkk * Mat2_f[i, j]
                else:
                    dKK_out[bx, hx, t_base + i, j] = T.Cast(ts, T.if_then_else(valid_pair, Mat1_f[i, j], 0.0))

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
    state_dtype=None,
    threads: int = 128,
):
    """Backward Stage B2b: Parallel ``dQ``, ``dK``, ``dBeta``, ``dDecay`` via Tensor-Core ``T.gemm``.

    Grid: ``T.Kernel(NC, H_v, B)``. Supports exact L2-norm backward across the
    full ``Dq`` dimension and Hillis-Steele reverse cumsum for ``dDecay``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    st_ts = _dtype_str(state_dtype) if state_dtype is not None else accum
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
        PrevH: T.Tensor((B, Hv, H_pad, Dv), st_ts),
        dH_all: T.Tensor((B, Hv, H_pad, Dv), st_ts),
        V_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
        dO: T.Tensor((B, S, Hv, Dv), ts),
        dBeta_v: T.Tensor((B, Hv, S_pad), accum),
        dQK_raw: T.Tensor((B, Hv, S_pad, BT), ts),
        dKK: T.Tensor((B, Hv, S_pad, BT), ts),
        dK_beta_g: T.Tensor((B, Hv, S_pad, Dq), st_ts),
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
                dQK_sh[i, j] = dQK_raw[bx, hx, t_base + i, j]
                dKK_sh[i, j] = dKK[bx, hx, t_base + i, j]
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
                        qn = T.Cast(accum, Q_hat[bx, qh, t_base + i, d]) * inv_scale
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
                        kv = T.Cast(accum, K_hat[bx, qh, t_base + i, k_base + d])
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
                    kv = T.Cast(accum, K_hat[bx, qh, t_base + i, k_base + d])
                    dk_beta_val = T.Cast(accum, dK_beta_g[bx, hx, t_base + i, k_base + d]) * eg_s[i] + dKb_f[i, d]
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
                        kn = T.Cast(accum, K_hat[bx, qh, t_base + i, d])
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

    High-throughput Wave-10 architecture targeting ``~0.6-0.8 ms`` at ``S=32K, Hv=32, D=128``:
    - **100% hardware 4D/2D TMA** for ``Q``, ``K``, ``V``, ``Q_hat``, ``K_hat``, ``T_mat``,
      ``W``, and ``U`` across both ``ratio == 1`` and grouped ``ratio > 1`` (via CTA-uniform
      ``T.serial(owner_flag)``, eliminating un-TMA strided HBM reads and redundant ``Q``/``K``
      reloads).
    - **Resident ``K0_sh``/``K1_sh`` (``K_hat``)**: single TMA load of ``K`` stays resident
      from Step 2 through Step 6 (zero second ``K`` HBM read, zero 32 KiB FP32 ``A_s``/``T_s``
      staging of ``K`` or ``V``), with back-to-back ``A = KB @ K_hat^T`` overlapped with
      ``K_hat`` TMA stores and ``W0``/``W1`` dual-TMEM GEMMs overlapped with 4D TMA ``V`` loads.
    - **2-sync segmented prefix sum** (saves 5 CTA barriers vs Hillis-Steele) and **exact
      24-bit IEEE FP32 ``(I + A)^{-1}``** (4->8->16->32->64 in registers with fused ``T_sh``
      and ``K_hat * beta_eg`` staging, cutting Step-5 barriers from 19 -> 8 and eliminating
      both Ozaki ``tcgen05`` GEMMs while preserving resident ``K0_sh``/``K1_sh``).
    - Uniform 64-row TMEM (``A_tmem``, ``B_tmem`` <= 128 cols -> 4 CTAs/SM), 1024B-aligned
      2D SMEM tiles first + packed 1D ``aux_s`` last (~58 KiB merged -> 3 CTAs/SM), zero SMEM
      RMWs, zero syncs inside divergent ``if``s.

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
        T_mat: T.Tensor((B, Hv, S_pad, BT), ts),
        K_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
        Q_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
        Q_inv: T.Tensor((B, Hq, S_pad), accum),
        K_inv: T.Tensor((B, Hq, S_pad), accum),
    ):
        with T.Kernel(NC, Hv, B, threads=threads) as (cx, hx, bx):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            qh = hx // ratio
            is_qh_owner = (hx % ratio) == 0
            owner_flag = 1 if ratio == 1 else T.if_then_else(is_qh_owner, 1, 0)
            t_base = cx * BT

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples; <= 66 KiB merged -> 3 CTAs/SM on B300).
            A_s = T.alloc_shared((BT, BT), accum)
            T_s = T.alloc_shared((BT, BT), accum)
            T_sh = T.alloc_shared((BT, BT), ts)
            K0_sh = T.alloc_shared((BT, BK), ts)
            W0_sh = T.alloc_shared((BT, BK), ts)
            if is_128x128:
                K1_sh = T.alloc_shared((BT, BK), ts)
                W1_sh = T.alloc_shared((BT, BK), ts)

            # Auxiliary 1D SMEM packed into 1024B-aligned 2D buffer LAST:
            # aux_s: [0]=beta, [1]=decay/e_pos, [2]=seg_scan/e_neg, [3]=q_inv, [4]=k_inv,
            #        [5]=beta_eg, [6]=g_log2, [7]=seg_sums (2 KiB)
            aux_s = T.alloc_shared((8, BT), accum)

            # Uniform 64-row Blackwell TMEM accumulators (<= 128 cols -> 4 CTAs/SM) + dedicated mbarriers
            A_tmem = T.alloc_tmem((BT, BT), accum)
            if use_dual_tmem:
                B_tmem = T.alloc_tmem((BT, BT), accum)
            mbar_a0 = T.alloc_barrier(1)
            mbar_w0 = T.alloc_barrier(1)
            mbar_u0 = T.alloc_barrier(1)
            p_a0 = T.alloc_var("int32")
            p_a0 = 0
            p_w0 = T.alloc_var("int32")
            p_w0 = 0
            p_u0 = T.alloc_var("int32")
            p_u0 = 0
            if is_128x128:
                mbar_a1 = T.alloc_barrier(1)
                mbar_w1 = T.alloc_barrier(1)
                mbar_u1 = T.alloc_barrier(1)
                p_a1 = T.alloc_var("int32")
                p_a1 = 0
                p_w1 = T.alloc_var("int32")
                p_w1 = 0
                p_u1 = T.alloc_var("int32")
                p_u1 = 0

            scan_acc = T.alloc_var(accum)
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
            g_min_v = T.alloc_var(accum)
            g_max_v = T.alloc_var(accum)
            g_mid_v = T.alloc_var(accum)
            span_v = T.alloc_var(accum)

            # Register fragments (zero M1_f/M2_f fragments, zero T.alloc_local / T.unroll!).
            A_frag = T.alloc_fragment((BT, BT), accum)
            if use_qk_l2norm:
                sq_f = T.alloc_fragment((BT, BK), accum)
                if (not is_128x128) and (not is_64x64):
                    norm_f = T.alloc_fragment((BT,), accum)
                q_sum_f = T.alloc_fragment((BT,), accum)
                k_sum_f = T.alloc_fragment((BT,), accum)

            # 1. Load beta & decay; compute exact chunk prefix sum G_cs via 2-sync 4x16 segmented scan.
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
                if tid < 4:
                    g_seg = T.min(tid, 3)
                    scan_acc = 0.0
                    for si in T.serial(16):
                        scan_acc = scan_acc + aux_s[1, g_seg * 16 + si]
                        aux_s[2, g_seg * 16 + si] = scan_acc
                    aux_s[7, g_seg] = scan_acc
                T.sync_threads()
                for i in T.Parallel(BT):
                    g_seg = i >> 4
                    off_v = (
                        T.if_then_else(g_seg >= 1, aux_s[7, 0], 0.0)
                        + T.if_then_else(g_seg >= 2, aux_s[7, 1], 0.0)
                        + T.if_then_else(g_seg >= 3, aux_s[7, 2], 0.0)
                    )
                    g_val = aux_s[2, i] + off_v
                    G_cs[bx, hx, t_base + i] = g_val
                    g_l2 = g_val * log2e
                    aux_s[6, i] = g_l2
                    aux_s[5, i] = aux_s[0, i] * T.exp2(T.min(g_l2, exp_cap_log2))
                T.sync_threads()
            else:
                for i in T.Parallel(BT):
                    G_cs[bx, hx, t_base + i] = 0.0
                    aux_s[6, i] = 0.0
                    aux_s[5, i] = aux_s[0, i]
                T.sync_threads()

            # 2 & 3. Combined parallel vectorized Q+K load (zero serial blocking TMA load stalls!) +
            #        L2-norm + fused K_hat / K_hat*beta + back-to-back A = W0@K0^T + W1@K1^T overlapped
            #        with 2D TMA K_hat stores.
            if is_128x128:
                # 2A. Issue K load (all CTAs -> W0_sh/W1_sh) first, then single CTA-uniform owner block
                #     loads Q (-> K0_sh/K1_sh, overlapping Q+K in HBM!), computes Q_inv + coalesced Q_hat
                #     (ZERO SMEM RMW, single for _qo matching B300-proven v5 structure!).
                if s_aligned:
                    for i, d in T.Parallel(BT, BK):
                        W0_sh[i, d] = K[bx, t_base + i, qh, d]
                        W1_sh[i, d] = K[bx, t_base + i, qh, BK + d]
                else:
                    for i, d in T.Parallel(BT, BK):
                        t = t_base + i
                        in_b = t < S
                        W0_sh[i, d] = T.if_then_else(in_b, K[bx, T.min(t, S - 1), qh, d], T.Cast(ts, 0.0))
                        W1_sh[i, d] = T.if_then_else(in_b, K[bx, T.min(t, S - 1), qh, BK + d], T.Cast(ts, 0.0))
                for _qo in T.serial(owner_flag):
                    if s_aligned:
                        for i, d in T.Parallel(BT, BK):
                            K0_sh[i, d] = Q[bx, t_base + i, qh, d]
                            K1_sh[i, d] = Q[bx, t_base + i, qh, BK + d]
                    else:
                        for i, d in T.Parallel(BT, BK):
                            t = t_base + i
                            in_b = t < S
                            K0_sh[i, d] = T.if_then_else(in_b, Q[bx, T.min(t, S - 1), qh, d], T.Cast(ts, 0.0))
                            K1_sh[i, d] = T.if_then_else(in_b, Q[bx, T.min(t, S - 1), qh, BK + d], T.Cast(ts, 0.0))
                    T.sync_threads()
                    if use_qk_l2norm:
                        for i, d in T.Parallel(BT, BK):
                            q0f = T.Cast(accum, K0_sh[i, d])
                            q1f = T.Cast(accum, K1_sh[i, d])
                            sq_f[i, d] = q0f * q0f + q1f * q1f
                        T.reduce_sum(sq_f, q_sum_f, dim=1, clear=True)
                        for i in T.Parallel(BT):
                            t = t_base + i
                            qi = T.if_then_else(t < S, 1.0 / T.sqrt(q_sum_f[i] + 1e-6), 1.0)
                            aux_s[3, i] = qi
                            Q_inv[bx, qh, t_base + i] = qi
                        T.sync_threads()
                        for i, d in T.Parallel(BT, BK):
                            qs = aux_s[3, i] * scale
                            Q_hat[bx, qh, t_base + i, d] = T.Cast(ts, T.Cast(accum, K0_sh[i, d]) * qs)
                            Q_hat[bx, qh, t_base + i, BK + d] = T.Cast(ts, T.Cast(accum, K1_sh[i, d]) * qs)
                    else:
                        for i in T.Parallel(BT):
                            Q_inv[bx, qh, t_base + i] = 1.0
                        for i, d in T.Parallel(BT, BK):
                            Q_hat[bx, qh, t_base + i, d] = T.Cast(ts, T.Cast(accum, K0_sh[i, d]) * scale)
                            Q_hat[bx, qh, t_base + i, BK + d] = T.Cast(ts, T.Cast(accum, K1_sh[i, d]) * scale)
                    T.sync_threads()
                T.sync_threads()

                if use_qk_l2norm:
                    for i, d in T.Parallel(BT, BK):
                        k0f = T.Cast(accum, W0_sh[i, d])
                        k1f = T.Cast(accum, W1_sh[i, d])
                        sq_f[i, d] = k0f * k0f + k1f * k1f
                    T.reduce_sum(sq_f, k_sum_f, dim=1, clear=True)
                    for i in T.Parallel(BT):
                        t = t_base + i
                        aux_s[4, i] = T.if_then_else(t < S, 1.0 / T.sqrt(k_sum_f[i] + 1e-6), 1.0)
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        ki = aux_s[4, i]
                        K0_sh[i, d] = T.Cast(ts, T.Cast(accum, W0_sh[i, d]) * ki)
                        K1_sh[i, d] = T.Cast(ts, T.Cast(accum, W1_sh[i, d]) * ki)
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        bi = aux_s[0, i]
                        W0_sh[i, d] = T.Cast(ts, T.Cast(accum, K0_sh[i, d]) * bi)
                        W1_sh[i, d] = T.Cast(ts, T.Cast(accum, K1_sh[i, d]) * bi)
                    for _ko in T.serial(owner_flag):
                        for i in T.Parallel(BT):
                            K_inv[bx, qh, t_base + i] = aux_s[4, i]
                    T.sync_threads()
                else:
                    for i, d in T.Parallel(BT, BK):
                        K0_sh[i, d] = W0_sh[i, d]
                        K1_sh[i, d] = W1_sh[i, d]
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        bi = aux_s[0, i]
                        W0_sh[i, d] = T.Cast(ts, T.Cast(accum, K0_sh[i, d]) * bi)
                        W1_sh[i, d] = T.Cast(ts, T.Cast(accum, K1_sh[i, d]) * bi)
                    for _ko in T.serial(owner_flag):
                        for i in T.Parallel(BT):
                            K_inv[bx, qh, t_base + i] = 1.0
                    T.sync_threads()

                # 3. Back-to-back A = W0 @ K0^T + W1 @ K1^T overlapped with 2D TMA K_hat stores!
                T.tcgen05_gemm(W0_sh, K0_sh, A_tmem, transpose_B=True, clear_accum=True, mbar=mbar_a0[0])
                T.tcgen05_gemm(W1_sh, K1_sh, A_tmem, transpose_B=True, clear_accum=False, mbar=mbar_a1[0])
                for _ko in T.serial(owner_flag):
                    T.copy(K0_sh, K_hat[bx, qh, t_base : t_base + BT, 0:BK])
                    T.copy(K1_sh, K_hat[bx, qh, t_base : t_base + BT, BK : 2 * BK])
                T.mbarrier_wait_parity(mbar_a0[0], p_a0)
                p_a0 = p_a0 ^ 1
                T.mbarrier_wait_parity(mbar_a1[0], p_a1)
                p_a1 = p_a1 ^ 1
            elif is_64x64:
                # 2A. Q -> Q_hat, Q_inv (owner CTA only; single 4D TMA load + 2D TMA store!)
                for _qo in T.serial(owner_flag):
                    if s_aligned:
                        T.copy(Q[bx, t_base : t_base + BT, qh, 0:BK], K0_sh)
                    else:
                        for i, d in T.Parallel(BT, BK):
                            t = t_base + i
                            K0_sh[i, d] = T.if_then_else(t < S, Q[bx, T.min(t, S - 1), qh, d], T.Cast(ts, 0.0))
                    T.sync_threads()
                    if use_qk_l2norm:
                        for i, d in T.Parallel(BT, BK):
                            q0f = T.Cast(accum, K0_sh[i, d])
                            sq_f[i, d] = q0f * q0f
                        T.reduce_sum(sq_f, q_sum_f, dim=1, clear=True)
                        for i in T.Parallel(BT):
                            t = t_base + i
                            qi = T.if_then_else(t < S, 1.0 / T.sqrt(q_sum_f[i] + 1e-6), 1.0)
                            aux_s[3, i] = qi
                            Q_inv[bx, qh, t_base + i] = qi
                        T.sync_threads()
                        for i, d in T.Parallel(BT, BK):
                            W0_sh[i, d] = T.Cast(ts, T.Cast(accum, K0_sh[i, d]) * (aux_s[3, i] * scale))
                    else:
                        for i in T.Parallel(BT):
                            Q_inv[bx, qh, t_base + i] = 1.0
                        for i, d in T.Parallel(BT, BK):
                            W0_sh[i, d] = T.Cast(ts, T.Cast(accum, K0_sh[i, d]) * scale)
                    T.sync_threads()
                    T.copy(W0_sh, Q_hat[bx, qh, t_base : t_base + BT, 0:BK])
                    T.sync_threads()

                # 2B & 3. Single 4D TMA K load -> resident K0_sh (K_hat) + A = (K_hat * beta) @ K_hat^T
                if use_qk_l2norm:
                    if s_aligned:
                        T.copy(K[bx, t_base : t_base + BT, qh, 0:BK], W0_sh)
                    else:
                        for i, d in T.Parallel(BT, BK):
                            t = t_base + i
                            W0_sh[i, d] = T.if_then_else(t < S, K[bx, T.min(t, S - 1), qh, d], T.Cast(ts, 0.0))
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        k0f = T.Cast(accum, W0_sh[i, d])
                        sq_f[i, d] = k0f * k0f
                    T.reduce_sum(sq_f, k_sum_f, dim=1, clear=True)
                    for i in T.Parallel(BT):
                        t = t_base + i
                        aux_s[4, i] = T.if_then_else(t < S, 1.0 / T.sqrt(k_sum_f[i] + 1e-6), 1.0)
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        K0_sh[i, d] = T.Cast(ts, T.Cast(accum, W0_sh[i, d]) * aux_s[4, i])
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        W0_sh[i, d] = T.Cast(ts, T.Cast(accum, K0_sh[i, d]) * aux_s[0, i])
                    for _ko in T.serial(owner_flag):
                        for i in T.Parallel(BT):
                            K_inv[bx, qh, t_base + i] = aux_s[4, i]
                    T.sync_threads()
                else:
                    if s_aligned:
                        T.copy(K[bx, t_base : t_base + BT, qh, 0:BK], K0_sh)
                    else:
                        for i, d in T.Parallel(BT, BK):
                            t = t_base + i
                            K0_sh[i, d] = T.if_then_else(t < S, K[bx, T.min(t, S - 1), qh, d], T.Cast(ts, 0.0))
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        W0_sh[i, d] = T.Cast(ts, T.Cast(accum, K0_sh[i, d]) * aux_s[0, i])
                    for _ko in T.serial(owner_flag):
                        for i in T.Parallel(BT):
                            K_inv[bx, qh, t_base + i] = 1.0
                    T.sync_threads()

                T.tcgen05_gemm(W0_sh, K0_sh, A_tmem, transpose_B=True, clear_accum=True, mbar=mbar_a0[0])
                for _ko in T.serial(owner_flag):
                    T.copy(K0_sh, K_hat[bx, qh, t_base : t_base + BT, 0:BK])
                T.mbarrier_wait_parity(mbar_a0[0], p_a0)
                p_a0 = p_a0 ^ 1
            else:
                if use_qk_l2norm:
                    T.clear(q_sum_f)
                    T.clear(k_sum_f)
                    for kb in T.serial(Dq // BK):
                        k_base = kb * BK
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
                        aux_s[3, i] = T.if_then_else(in_b, 1.0 / T.sqrt(q_sum_f[i] + 1e-6), 1.0)
                        aux_s[4, i] = T.if_then_else(in_b, 1.0 / T.sqrt(k_sum_f[i] + 1e-6), 1.0)
                else:
                    for i in T.Parallel(BT):
                        aux_s[3, i] = 1.0
                        aux_s[4, i] = 1.0
                T.sync_threads()
                for _ko in T.serial(owner_flag):
                    for i in T.Parallel(BT):
                        Q_inv[bx, qh, t_base + i] = aux_s[3, i]
                        K_inv[bx, qh, t_base + i] = aux_s[4, i]
                for kb in T.serial(Dq // BK):
                    k_base = kb * BK
                    if s_aligned:
                        for i, d in T.Parallel(BT, BK):
                            kv = T.Cast(accum, K[bx, t_base + i, qh, k_base + d]) * aux_s[4, i]
                            K0_sh[i, d] = T.Cast(ts, kv)
                            W0_sh[i, d] = T.Cast(ts, kv * aux_s[0, i])
                        for _qo in T.serial(owner_flag):
                            for i, d in T.Parallel(BT, BK):
                                qv = T.Cast(accum, Q[bx, t_base + i, qh, k_base + d]) * aux_s[3, i] * scale
                                Q_hat[bx, qh, t_base + i, k_base + d] = T.Cast(ts, qv)
                    else:
                        for i, d in T.Parallel(BT, BK):
                            t = t_base + i
                            in_b = t < S
                            kv = T.if_then_else(
                                in_b,
                                T.Cast(accum, K[bx, T.min(t, S - 1), qh, k_base + d]) * aux_s[4, i],
                                0.0,
                            )
                            K0_sh[i, d] = T.Cast(ts, kv)
                            W0_sh[i, d] = T.Cast(ts, kv * aux_s[0, i])
                        for _qo in T.serial(owner_flag):
                            for i, d in T.Parallel(BT, BK):
                                t = t_base + i
                                in_b = t < S
                                qv = T.if_then_else(
                                    in_b,
                                    T.Cast(accum, Q[bx, T.min(t, S - 1), qh, k_base + d]) * aux_s[3, i] * scale,
                                    0.0,
                                )
                                Q_hat[bx, qh, t_base + i, k_base + d] = T.Cast(ts, qv)
                    T.sync_threads()
                    T.tcgen05_gemm(W0_sh, K0_sh, A_tmem, transpose_B=True, clear_accum=(kb == 0), mbar=mbar_a0[0])
                    for _ko in T.serial(owner_flag):
                        for i, d in T.Parallel(BT, BK):
                            K_hat[bx, qh, t_base + i, k_base + d] = K0_sh[i, d]
                    T.mbarrier_wait_parity(mbar_a0[0], p_a0)
                    p_a0 = p_a0 ^ 1
                    T.sync_threads()

            # 4. Drain A_tmem and mask strictly lower-triangular with 0-SFU rank-1 causal decay -> A_s (FP32).
            T.copy(A_tmem, A_frag)
            if use_decay:
                g_min_v = aux_s[6, 0]
                g_max_v = aux_s[6, 0]
                for gi in T.serial(BT):
                    gv = aux_s[6, gi]
                    g_min_v = T.min(g_min_v, gv)
                    g_max_v = T.max(g_max_v, gv)
                span_v = g_max_v - g_min_v
                g_mid_v = 0.5 * (g_min_v + g_max_v)
                for i in T.Parallel(BT):
                    aux_s[1, i] = T.exp2(T.max(T.min(aux_s[6, i] - g_mid_v, 115.0), -115.0))
                    aux_s[2, i] = T.exp2(T.max(T.min(g_mid_v - aux_s[6, i], 115.0), -115.0))
                T.sync_threads()
                if span_v <= 100.0:
                    for i, j in T.Parallel(BT, BT):
                        valid_pair = i > j
                        A_s[i, j] = T.if_then_else(valid_pair, A_frag[i, j] * (aux_s[1, i] * aux_s[2, j]), 0.0)
                        T_s[i, j] = T.if_then_else(i == j, 1.0, 0.0)
                else:
                    for i, j in T.Parallel(BT, BT):
                        valid_pair = i > j
                        diff_l2 = T.if_then_else(valid_pair, T.min(aux_s[6, i] - aux_s[6, j], exp_cap_log2), -115.0)
                        A_s[i, j] = T.if_then_else(valid_pair, A_frag[i, j] * T.exp2(diff_l2), 0.0)
                        T_s[i, j] = T.if_then_else(i == j, 1.0, 0.0)
            else:
                for i, j in T.Parallel(BT, BT):
                    valid_pair = i > j
                    A_s[i, j] = T.if_then_else(valid_pair, A_frag[i, j], 0.0)
                    T_s[i, j] = T.if_then_else(i == j, 1.0, 0.0)
            T.sync_threads()

            # 5a-i. Exact closed-form 4x4 unit lower-triangular inversion (16 blocks, 6 FMAs each).
            if tid < 16:
                r0 = tid * 4
                l10 = A_s[r0 + 1, r0]
                l20 = A_s[r0 + 2, r0]
                l21 = A_s[r0 + 2, r0 + 1]
                l30 = A_s[r0 + 3, r0]
                l31 = A_s[r0 + 3, r0 + 1]
                l32 = A_s[r0 + 3, r0 + 2]
                t10 = -l10
                t21 = -l21
                t32 = -l32
                t20 = -l20 - l21 * t10
                t31 = -l31 - l32 * t21
                t30 = -l30 - l31 * t10 - l32 * t20
                T_s[r0 + 1, r0] = t10
                T_s[r0 + 2, r0] = t20
                T_s[r0 + 2, r0 + 1] = t21
                T_s[r0 + 3, r0] = t30
                T_s[r0 + 3, r0 + 1] = t31
                T_s[r0 + 3, r0 + 2] = t32
            T.sync_threads()

            # 5a-ii. 4->8 block merge (8 blocks x 4x4 = 128 threads; strictly disjoint scratch -> only 2 syncs!).
            b8 = tid // 16
            r4 = (tid // 4) % 4
            c4 = tid % 4
            base8 = b8 * 8
            inv_acc = (
                A_s[base8 + 4 + r4, base8] * T_s[base8, base8 + c4]
                + A_s[base8 + 4 + r4, base8 + 1] * T_s[base8 + 1, base8 + c4]
                + A_s[base8 + 4 + r4, base8 + 2] * T_s[base8 + 2, base8 + c4]
                + A_s[base8 + 4 + r4, base8 + 3] * T_s[base8 + 3, base8 + c4]
            )
            A_s[b8 * 4 + r4, 32 + c4] = inv_acc
            T.sync_threads()
            inv_acc = -(
                T_s[base8 + 4 + r4, base8 + 4] * A_s[b8 * 4, 32 + c4]
                + T_s[base8 + 4 + r4, base8 + 5] * A_s[b8 * 4 + 1, 32 + c4]
                + T_s[base8 + 4 + r4, base8 + 6] * A_s[b8 * 4 + 2, 32 + c4]
                + T_s[base8 + 4 + r4, base8 + 7] * A_s[b8 * 4 + 3, 32 + c4]
            )
            T_s[base8 + 4 + r4, base8 + c4] = inv_acc
            T.sync_threads()

            # 5a-iii. 8->16 block merge (4 blocks x 8x8 = 2/thread; strictly disjoint scratch -> only 2 syncs!).
            b16_0 = tid // 64
            r8_0 = (tid // 8) % 8
            c8_0 = tid % 8
            base16_0 = b16_0 * 16
            inv_acc = 0.0
            for m8 in T.serial(8):
                inv_acc = inv_acc + A_s[base16_0 + 8 + r8_0, base16_0 + m8] * T_s[base16_0 + m8, base16_0 + c8_0]
            b16_1 = 2 + b16_0
            base16_1 = b16_1 * 16
            inv_acc2 = 0.0
            for m8 in T.serial(8):
                inv_acc2 = inv_acc2 + A_s[base16_1 + 8 + r8_0, base16_1 + m8] * T_s[base16_1 + m8, base16_1 + c8_0]
            A_s[b16_0 * 8 + r8_0, 32 + c8_0] = inv_acc
            A_s[b16_1 * 8 + r8_0, 32 + c8_0] = inv_acc2
            T.sync_threads()
            inv_acc = 0.0
            for m8 in T.serial(8):
                inv_acc = inv_acc - T_s[base16_0 + 8 + r8_0, base16_0 + 8 + m8] * A_s[b16_0 * 8 + m8, 32 + c8_0]
            inv_acc2 = 0.0
            for m8 in T.serial(8):
                inv_acc2 = inv_acc2 - T_s[base16_1 + 8 + r8_0, base16_1 + 8 + m8] * A_s[b16_1 * 8 + m8, 32 + c8_0]
            T_s[base16_0 + 8 + r8_0, base16_0 + c8_0] = inv_acc
            T_s[base16_1 + 8 + r8_0, base16_1 + c8_0] = inv_acc2
            T.sync_threads()

            # 5b. 16->32 register-blocked merge (4 contiguous cols/thr, straight-line scalar vars, zero T.unroll!).
            b16 = tid // 64
            r16 = (tid // 4) % 16
            c16 = (tid % 4) * 4
            v0 = 0.0
            v1 = 0.0
            v2 = 0.0
            v3 = 0.0
            for m16 in T.serial(16):
                a16_v = A_s[b16 * 32 + 16 + r16, b16 * 32 + m16]
                v0 = v0 + a16_v * T_s[b16 * 32 + m16, b16 * 32 + c16]
                v1 = v1 + a16_v * T_s[b16 * 32 + m16, b16 * 32 + c16 + 1]
                v2 = v2 + a16_v * T_s[b16 * 32 + m16, b16 * 32 + c16 + 2]
                v3 = v3 + a16_v * T_s[b16 * 32 + m16, b16 * 32 + c16 + 3]
            A_s[b16 * 16 + r16, 32 + c16] = v0
            A_s[b16 * 16 + r16, 32 + c16 + 1] = v1
            A_s[b16 * 16 + r16, 32 + c16 + 2] = v2
            A_s[b16 * 16 + r16, 32 + c16 + 3] = v3
            T.sync_threads()
            v0 = 0.0
            v1 = 0.0
            v2 = 0.0
            v3 = 0.0
            for m16 in T.serial(16):
                t16_v = T_s[b16 * 32 + 16 + r16, b16 * 32 + 16 + m16]
                v0 = v0 - t16_v * A_s[b16 * 16 + m16, 32 + c16]
                v1 = v1 - t16_v * A_s[b16 * 16 + m16, 32 + c16 + 1]
                v2 = v2 - t16_v * A_s[b16 * 16 + m16, 32 + c16 + 2]
                v3 = v3 - t16_v * A_s[b16 * 16 + m16, 32 + c16 + 3]
            T_s[b16 * 32 + 16 + r16, b16 * 32 + c16] = v0
            T_s[b16 * 32 + 16 + r16, b16 * 32 + c16 + 1] = v1
            T_s[b16 * 32 + 16 + r16, b16 * 32 + c16 + 2] = v2
            T_s[b16 * 32 + 16 + r16, b16 * 32 + c16 + 3] = v3
            T.sync_threads()

            # 5c. Exact 24-bit FP32 32->64 register-blocked merge (8 contiguous cols/thr, 8x fewer A_s reads,
            #     straight-line scalar vars, zero T.unroll, preserving resident K0_sh/K1_sh!).
            r32 = tid // 4
            c32 = (tid % 4) * 8
            v0 = 0.0
            v1 = 0.0
            v2 = 0.0
            v3 = 0.0
            v4 = 0.0
            v5 = 0.0
            v6 = 0.0
            v7 = 0.0
            for m32 in T.serial(32):
                a32_v = A_s[32 + r32, m32]
                v0 = v0 + a32_v * T_s[m32, c32]
                v1 = v1 + a32_v * T_s[m32, c32 + 1]
                v2 = v2 + a32_v * T_s[m32, c32 + 2]
                v3 = v3 + a32_v * T_s[m32, c32 + 3]
                v4 = v4 + a32_v * T_s[m32, c32 + 4]
                v5 = v5 + a32_v * T_s[m32, c32 + 5]
                v6 = v6 + a32_v * T_s[m32, c32 + 6]
                v7 = v7 + a32_v * T_s[m32, c32 + 7]
            A_s[r32, 32 + c32] = v0
            A_s[r32, 32 + c32 + 1] = v1
            A_s[r32, 32 + c32 + 2] = v2
            A_s[r32, 32 + c32 + 3] = v3
            A_s[r32, 32 + c32 + 4] = v4
            A_s[r32, 32 + c32 + 5] = v5
            A_s[r32, 32 + c32 + 6] = v6
            A_s[r32, 32 + c32 + 7] = v7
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
                t32_v = T_s[32 + r32, 32 + m32]
                v0 = v0 - t32_v * A_s[m32, 32 + c32]
                v1 = v1 - t32_v * A_s[m32, 32 + c32 + 1]
                v2 = v2 - t32_v * A_s[m32, 32 + c32 + 2]
                v3 = v3 - t32_v * A_s[m32, 32 + c32 + 3]
                v4 = v4 - t32_v * A_s[m32, 32 + c32 + 4]
                v5 = v5 - t32_v * A_s[m32, 32 + c32 + 5]
                v6 = v6 - t32_v * A_s[m32, 32 + c32 + 6]
                v7 = v7 - t32_v * A_s[m32, 32 + c32 + 7]
            # Barrier guarantees all warps finish reading A_s before T_sh writes (safe if StorageRewrite merges).
            T.sync_threads()
            T_sh[r32, c32] = T.Cast(ts, T_s[r32, c32])
            T_sh[r32, c32 + 1] = T.Cast(ts, T_s[r32, c32 + 1])
            T_sh[r32, c32 + 2] = T.Cast(ts, T_s[r32, c32 + 2])
            T_sh[r32, c32 + 3] = T.Cast(ts, T_s[r32, c32 + 3])
            T_sh[r32, c32 + 4] = T.Cast(ts, T_s[r32, c32 + 4])
            T_sh[r32, c32 + 5] = T.Cast(ts, T_s[r32, c32 + 5])
            T_sh[r32, c32 + 6] = T.Cast(ts, T_s[r32, c32 + 6])
            T_sh[r32, c32 + 7] = T.Cast(ts, T_s[r32, c32 + 7])
            T_sh[r32, 32 + c32] = T.Cast(ts, 0.0)
            T_sh[r32, 32 + c32 + 1] = T.Cast(ts, 0.0)
            T_sh[r32, 32 + c32 + 2] = T.Cast(ts, 0.0)
            T_sh[r32, 32 + c32 + 3] = T.Cast(ts, 0.0)
            T_sh[r32, 32 + c32 + 4] = T.Cast(ts, 0.0)
            T_sh[r32, 32 + c32 + 5] = T.Cast(ts, 0.0)
            T_sh[r32, 32 + c32 + 6] = T.Cast(ts, 0.0)
            T_sh[r32, 32 + c32 + 7] = T.Cast(ts, 0.0)
            T_sh[32 + r32, c32] = T.Cast(ts, v0)
            T_sh[32 + r32, c32 + 1] = T.Cast(ts, v1)
            T_sh[32 + r32, c32 + 2] = T.Cast(ts, v2)
            T_sh[32 + r32, c32 + 3] = T.Cast(ts, v3)
            T_sh[32 + r32, c32 + 4] = T.Cast(ts, v4)
            T_sh[32 + r32, c32 + 5] = T.Cast(ts, v5)
            T_sh[32 + r32, c32 + 6] = T.Cast(ts, v6)
            T_sh[32 + r32, c32 + 7] = T.Cast(ts, v7)
            T_sh[32 + r32, 32 + c32] = T.Cast(ts, T_s[32 + r32, 32 + c32])
            T_sh[32 + r32, 32 + c32 + 1] = T.Cast(ts, T_s[32 + r32, 32 + c32 + 1])
            T_sh[32 + r32, 32 + c32 + 2] = T.Cast(ts, T_s[32 + r32, 32 + c32 + 2])
            T_sh[32 + r32, 32 + c32 + 3] = T.Cast(ts, T_s[32 + r32, 32 + c32 + 3])
            T_sh[32 + r32, 32 + c32 + 4] = T.Cast(ts, T_s[32 + r32, 32 + c32 + 4])
            T_sh[32 + r32, 32 + c32 + 5] = T.Cast(ts, T_s[32 + r32, 32 + c32 + 5])
            T_sh[32 + r32, 32 + c32 + 6] = T.Cast(ts, T_s[32 + r32, 32 + c32 + 6])
            T_sh[32 + r32, 32 + c32 + 7] = T.Cast(ts, T_s[32 + r32, 32 + c32 + 7])

            # 6 & 7. Overlapped dual-TMEM WY factors W = T @ (beta * exp(g) * K_hat) and U = T @ (beta * V).
            # Uses resident K0_sh/K1_sh (ZERO second HBM read of K!), overlaps parallel V loads behind W,
            # scales V in-place, and overlaps W TMA stores 100% with U tcgen05_gemms!
            if is_128x128:
                for i, d in T.Parallel(BT, BK):
                    W0_sh[i, d] = T.Cast(ts, T.Cast(accum, K0_sh[i, d]) * aux_s[5, i])
                    W1_sh[i, d] = T.Cast(ts, T.Cast(accum, K1_sh[i, d]) * aux_s[5, i])
                T.sync_threads()

                # Fire W0/W1 MMAs + TMA store T_mat + overlap parallel V loads into now-free K0_sh/K1_sh!
                T.tcgen05_gemm(T_sh, W0_sh, A_tmem, clear_accum=True, mbar=mbar_w0[0])
                T.tcgen05_gemm(T_sh, W1_sh, B_tmem, clear_accum=True, mbar=mbar_w1[0])
                T.copy(T_sh, T_mat[bx, hx, t_base : t_base + BT, 0:BT])
                if s_aligned:
                    for i, d in T.Parallel(BT, BV):
                        bi = aux_s[0, i]
                        K0_sh[i, d] = T.Cast(ts, T.Cast(accum, V[bx, t_base + i, hx, d]) * bi)
                        K1_sh[i, d] = T.Cast(ts, T.Cast(accum, V[bx, t_base + i, hx, BV + d]) * bi)
                else:
                    for i, d in T.Parallel(BT, BV):
                        t = t_base + i
                        in_b = t < S
                        bi = aux_s[0, i]
                        v0 = T.if_then_else(in_b, T.Cast(accum, V[bx, T.min(t, S - 1), hx, d]) * bi, 0.0)
                        v1 = T.if_then_else(in_b, T.Cast(accum, V[bx, T.min(t, S - 1), hx, BV + d]) * bi, 0.0)
                        K0_sh[i, d] = T.Cast(ts, v0)
                        K1_sh[i, d] = T.Cast(ts, v1)

                # Wait BOTH W0 & W1 cleanly, drain W -> W0_sh/W1_sh; K0_sh/K1_sh ALREADY holds V * beta!
                T.mbarrier_wait_parity(mbar_w0[0], p_w0)
                p_w0 = p_w0 ^ 1
                T.mbarrier_wait_parity(mbar_w1[0], p_w1)
                p_w1 = p_w1 ^ 1
                T.sync_threads()
                T.copy(A_tmem, A_frag)
                for i, d in T.Parallel(BT, BK):
                    W0_sh[i, d] = T.Cast(ts, A_frag[i, d])
                T.copy(B_tmem, A_frag)
                for i, d in T.Parallel(BT, BK):
                    W1_sh[i, d] = T.Cast(ts, A_frag[i, d])
                T.sync_threads()

                # Fire U0/U1 from K0_sh/K1_sh OVERLAPPED with W TMA stores from W0_sh/W1_sh (saves 2 syncs!)!
                T.tcgen05_gemm(T_sh, K0_sh, A_tmem, clear_accum=True, mbar=mbar_u0[0])
                T.tcgen05_gemm(T_sh, K1_sh, B_tmem, clear_accum=True, mbar=mbar_u1[0])
                T.copy(W0_sh, W[bx, hx, t_base : t_base + BT, 0:BK])
                T.copy(W1_sh, W[bx, hx, t_base : t_base + BT, BK : 2 * BK])

                # Wait U0 & U1 cleanly, drain into K0_sh/K1_sh (never touches W0_sh/W1_sh!), TMA-store U!
                T.mbarrier_wait_parity(mbar_u0[0], p_u0)
                p_u0 = p_u0 ^ 1
                T.mbarrier_wait_parity(mbar_u1[0], p_u1)
                p_u1 = p_u1 ^ 1
                T.sync_threads()
                T.copy(A_tmem, A_frag)
                for i, d in T.Parallel(BT, BV):
                    K0_sh[i, d] = T.Cast(ts, A_frag[i, d])
                T.copy(B_tmem, A_frag)
                for i, d in T.Parallel(BT, BV):
                    K1_sh[i, d] = T.Cast(ts, A_frag[i, d])
                T.sync_threads()
                T.copy(K0_sh, U[bx, hx, t_base : t_base + BT, 0:BV])
                T.copy(K1_sh, U[bx, hx, t_base : t_base + BT, BV : 2 * BV])
            elif is_64x64:
                for i, d in T.Parallel(BT, BK):
                    W0_sh[i, d] = T.Cast(ts, T.Cast(accum, K0_sh[i, d]) * aux_s[5, i])
                T.sync_threads()
                T.copy(T_sh, T_mat[bx, hx, t_base : t_base + BT, 0:BT])
                T.tcgen05_gemm(T_sh, W0_sh, A_tmem, clear_accum=True, mbar=mbar_w0[0])
                if s_aligned:
                    T.copy(V[bx, t_base : t_base + BT, hx, 0:BV], K0_sh)
                else:
                    for i, d in T.Parallel(BT, BV):
                        t = t_base + i
                        K0_sh[i, d] = T.if_then_else(t < S, V[bx, T.min(t, S - 1), hx, d], T.Cast(ts, 0.0))
                T.mbarrier_wait_parity(mbar_w0[0], p_w0)
                p_w0 = p_w0 ^ 1
                T.sync_threads()
                T.copy(A_tmem, A_frag)
                for i, d in T.Parallel(BT, BK):
                    W0_sh[i, d] = T.Cast(ts, A_frag[i, d])
                T.sync_threads()
                T.copy(W0_sh, W[bx, hx, t_base : t_base + BT, 0:BK])
                T.sync_threads()

                for i, d in T.Parallel(BT, BV):
                    W0_sh[i, d] = T.Cast(ts, T.Cast(accum, K0_sh[i, d]) * aux_s[0, i])
                T.sync_threads()
                T.tcgen05_gemm(T_sh, W0_sh, B_tmem, clear_accum=True, mbar=mbar_u0[0])
                T.mbarrier_wait_parity(mbar_u0[0], p_u0)
                p_u0 = p_u0 ^ 1
                T.sync_threads()
                T.copy(B_tmem, A_frag)
                for i, d in T.Parallel(BT, BV):
                    W0_sh[i, d] = T.Cast(ts, A_frag[i, d])
                T.sync_threads()
                T.copy(W0_sh, U[bx, hx, t_base : t_base + BT, 0:BV])
            else:
                T.sync_threads()
                for i, j in T.Parallel(BT, BT):
                    T_mat[bx, hx, t_base + i, j] = T_sh[i, j]
                for kb in T.serial(Dq // BK):
                    k_base = kb * BK
                    if s_aligned:
                        for i, d in T.Parallel(BT, BK):
                            kv = T.Cast(ts, T.Cast(accum, K[bx, t_base + i, qh, k_base + d]) * aux_s[4, i])
                            W0_sh[i, d] = T.Cast(ts, T.Cast(accum, kv) * aux_s[5, i])
                    else:
                        for i, d in T.Parallel(BT, BK):
                            t = t_base + i
                            in_b = t < S
                            kvr = T.if_then_else(
                                in_b, T.Cast(accum, K[bx, T.min(t, S - 1), qh, k_base + d]) * aux_s[4, i], 0.0
                            )
                            W0_sh[i, d] = T.Cast(ts, T.Cast(accum, T.Cast(ts, kvr)) * aux_s[5, i])
                    T.sync_threads()
                    T.tcgen05_gemm(T_sh, W0_sh, A_tmem, clear_accum=True, mbar=mbar_w0[0])
                    T.mbarrier_wait_parity(mbar_w0[0], p_w0)
                    p_w0 = p_w0 ^ 1
                    T.copy(A_tmem, A_frag)
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        K0_sh[i, d] = T.Cast(ts, A_frag[i, d])
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        W[bx, hx, t_base + i, k_base + d] = K0_sh[i, d]
                    T.sync_threads()

                for vb in T.serial(Dv // BV):
                    v_base = vb * BV
                    if s_aligned:
                        for i, d in T.Parallel(BT, BV):
                            vv = T.Cast(accum, V[bx, t_base + i, hx, v_base + d])
                            W0_sh[i, d] = T.Cast(ts, vv * aux_s[0, i])
                    else:
                        for i, d in T.Parallel(BT, BV):
                            t = t_base + i
                            in_b = t < S
                            vv = T.if_then_else(in_b, T.Cast(accum, V[bx, T.min(t, S - 1), hx, v_base + d]), 0.0)
                            W0_sh[i, d] = T.Cast(ts, vv * aux_s[0, i])
                    T.sync_threads()
                    T.tcgen05_gemm(T_sh, W0_sh, A_tmem, clear_accum=True, mbar=mbar_u0[0])
                    T.mbarrier_wait_parity(mbar_u0[0], p_u0)
                    p_u0 = p_u0 ^ 1
                    T.copy(A_tmem, A_frag)
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BV):
                        K0_sh[i, d] = T.Cast(ts, A_frag[i, d])
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BV):
                        U[bx, hx, t_base + i, v_base + d] = K0_sh[i, d]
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
    state_dtype=None,
    super_chunks: int = 1,
    super_pass: int = 0,
    num_qk_heads: int | None = None,
    use_bv32: bool = False,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Stage 2: inter-chunk state recurrence.

    Supports both single-pass (``super_chunks=1, super_pass=0``) and 2-pass
    parallel super-chunk prefix scan (``super_chunks=P >= 2, super_pass in {1, 2}``)
    to saturate all 148 B300 SMs when ``B * Hv * (Dv // 64) < 296``:

    * ``super_pass=0``: single-pass ``m128`` (when ``B * Hv >= 128``) or ``m64``.
    * ``super_pass=1``: grid ``(Dv // 64, Hv, B * (P - 1))`` running super-chunks
      ``sx in 0..P-2`` in parallel. ``sx == 0`` starts from ``H0`` and writes
      final ``PrevH``/``V_new_all``; ``sx > 0`` starts from ``0`` to compute
      super-chunk offset ``B^{(sx)}``. Outputs ``(B_out, PrevH, V_new_all)``.
    * ``super_pass=2``: grid ``(Dv // 64, Hv, B * (P - 1))`` running super-chunks
      ``sx in 1..P-1`` in parallel from bridged ``H_starts[:, :, sx - 1]`` and
      filling ``PrevH``/``V_new_all`` in-place via ``input_output_aliases={5: 1, 6: 2}``.
      ``sx == P - 1`` writes ``Hf``. Outputs ``(Hf, PrevH, V_new_all)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    st_ts = _dtype_str(state_dtype) if state_dtype is not None else accum
    state_matches_ts = st_ts == ts
    B, S, Hv, Dq, Dv = int(batch), int(seq_len), int(num_value_heads), int(qk_head_dim), int(v_head_dim)
    Hq = int(num_qk_heads) if num_qk_heads is not None else Hv
    ratio = Hv // Hq
    BT = int(block_t)
    P = int(super_chunks)
    sp = int(super_pass)
    if sp not in (0, 1, 2):
        raise ValueError(f"super_pass must be 0, 1, or 2; got {sp}")
    if sp != 0 and P < 2:
        raise ValueError(f"super_pass={sp} requires super_chunks >= 2; got {P}")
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
    L_sc = (NC + P - 1) // P
    if sp != 0 and (P - 1) * L_sc >= NC:
        raise ValueError(f"super_chunks={P} has empty trailing super-chunk for NC={NC} (L_sc={L_sc})")
    log2e = _LOG2E
    exp_cap_log2 = _EXP_CAP * _LOG2E

    use_m128 = (sp == 0) and (not use_bv32) and (Dq == 128) and ((Dv % 128) == 0) and (B * Hv >= 128)

    if (sp == 0) and use_bv32 and ((Dv % 32) == 0):
        BV32 = 32
        threads32 = 128

        @T.prim_func
        def gdr_chunk_state_recurrence_sm100_bv32(
            W: T.Tensor((B, Hv, S_pad, Dq), ts),
            U: T.Tensor((B, Hv, S_pad, Dv), ts),
            K_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
            G_cs: T.Tensor((B, Hv, S_pad), accum),
            H0: T.Tensor((B, Hv, Dq, Dv), accum),
            Hf: T.Tensor((B, Hv, Dq, Dv), accum),
            PrevH: T.Tensor((B, Hv, H_pad, Dv), st_ts),
            V_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
        ):
            with T.Kernel(Dv // BV32, Hv, B, threads=threads32) as (vbx, hx, bx):
                v_base = vbx * BV32
                qh = hx // ratio

                # 49 KiB SMEM (bf16), 48 fragment regs/thr, 128 CTAs at B=1, Hv=32, Dv=128 (86.5% B300 SMs!)
                W_sh = T.alloc_shared((BT, Dq), ts)
                K_sh = T.alloc_shared((BT, Dq), ts)
                H_sh = T.alloc_shared((Dq, BV32), ts)
                V_new_sh = T.alloc_shared((BT, BV32), ts)
                U_sh = T.alloc_shared((BT, BV32), ts)
                if not state_matches_ts:
                    State_f32_sh = T.alloc_shared((Dq, BV32), accum)
                aux_s = T.alloc_shared((4, BT), accum)

                H_frag = T.alloc_fragment((Dq, BV32), accum)
                VP_frag = T.alloc_fragment((BT, BV32), accum)
                g_end_exp = T.alloc_var(accum)

                # Prologue: load H0 + prefetch chunk 0 W & G_cs.
                for i, j in T.Parallel(Dq, BV32):
                    H_frag[i, j] = H0[bx, hx, i, v_base + j]
                for i, d in T.Parallel(BT, Dq):
                    W_sh[i, d] = W[bx, hx, i, d]
                if use_decay:
                    for i in T.Parallel(BT):
                        aux_s[0, i] = G_cs[bx, hx, i] * log2e
                T.sync_threads()

                for cx in T.serial(NC):
                    t_base = cx * BT
                    h_base = cx * Dq
                    next_t = T.min(cx + 1, NC - 1) * BT

                    # 1. Stage H -> H_sh + prefetch U + precompute 1D exp2.
                    for i, j in T.Parallel(Dq, BV32):
                        hv = H_frag[i, j]
                        if not state_matches_ts:
                            State_f32_sh[i, j] = hv
                        H_sh[i, j] = T.Cast(ts, hv)
                    for i, j in T.Parallel(BT, BV32):
                        U_sh[i, j] = U[bx, hx, t_base + i, v_base + j]
                    if use_decay:
                        g_end_exp = T.exp2(T.min(aux_s[0, BT - 1], exp_cap_log2))
                        for i in T.Parallel(BT):
                            aux_s[1, i] = T.exp2(T.min(aux_s[0, BT - 1] - aux_s[0, i], exp_cap_log2))
                    else:
                        g_end_exp = 1.0
                    T.sync_threads()

                    # 2. VP = W_sh @ H_sh (direct register accum!), store PrevH, compute V_new & load K_dec (0 RMW!).
                    T.clear(VP_frag)
                    T.gemm(W_sh, H_sh, VP_frag)
                    if state_matches_ts:
                        for i, j in T.Parallel(Dq, BV32):
                            PrevH[bx, hx, h_base + i, v_base + j] = H_sh[i, j]
                    else:
                        for i, j in T.Parallel(Dq, BV32):
                            PrevH[bx, hx, h_base + i, v_base + j] = T.Cast(st_ts, State_f32_sh[i, j])
                    for i, j in T.Parallel(BT, BV32):
                        V_new_sh[i, j] = T.Cast(ts, T.Cast(accum, U_sh[i, j]) - VP_frag[i, j])
                    if use_decay:
                        for i, d in T.Parallel(BT, Dq):
                            K_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, qh, t_base + i, d]) * aux_s[1, i])
                    else:
                        for i, d in T.Parallel(BT, Dq):
                            K_sh[i, d] = K_hat[bx, qh, t_base + i, d]
                    T.sync_threads()

                    # 3. H = exp(g_end) * H + K_dec^T @ V_new (direct register accum!), store V_new, prefetch next W!
                    if use_decay:
                        for i, j in T.Parallel(Dq, BV32):
                            H_frag[i, j] = H_frag[i, j] * g_end_exp
                    T.gemm(K_sh, V_new_sh, H_frag, transpose_A=True)
                    for i, j in T.Parallel(BT, BV32):
                        V_new_all[bx, hx, t_base + i, v_base + j] = V_new_sh[i, j]
                    for i, d in T.Parallel(BT, Dq):
                        W_sh[i, d] = W[bx, hx, next_t + i, d]
                    if use_decay:
                        for i in T.Parallel(BT):
                            aux_s[0, i] = G_cs[bx, hx, next_t + i] * log2e
                    T.sync_threads()

                # Epilogue: final state store.
                for i, j in T.Parallel(Dq, BV32):
                    Hf[bx, hx, i, v_base + j] = H_frag[i, j]

        return gdr_chunk_state_recurrence_sm100_bv32

    if use_m128:
        BV = 128
        threads = 256

        @T.prim_func
        def gdr_chunk_state_recurrence_sm100_m128(
            W: T.Tensor((B, Hv, S_pad, Dq), ts),
            U: T.Tensor((B, Hv, S_pad, Dv), ts),
            K_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
            G_cs: T.Tensor((B, Hv, S_pad), accum),
            H0: T.Tensor((B, Hv, Dq, Dv), accum),
            Hf: T.Tensor((B, Hv, Dq, Dv), accum),
            PrevH: T.Tensor((B, Hv, H_pad, Dv), st_ts),
            V_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
        ):
            with T.Kernel(Dv // BV, Hv, B, threads=threads) as (vbx, hx, bx):
                T.use_swizzle(panel_size=16)
                v_base = vbx * BV
                qh = hx // ratio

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
                        PrevH[bx, hx, h_base + i, v_base + j] = T.Cast(st_ts, State_f32_sh[i, j])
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
                            W_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, qh, t_base + i, d]) * aux_s[1, i])
                    else:
                        for i, d in T.Parallel(BT, Dq):
                            W_sh[i, d] = K_hat[bx, qh, t_base + i, d]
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

    if sp == 1:

        @T.prim_func
        def gdr_chunk_state_recurrence_sm100_m64_p1(
            W: T.Tensor((B, Hv, S_pad, Dq), ts),
            U: T.Tensor((B, Hv, S_pad, Dv), ts),
            K_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
            G_cs: T.Tensor((B, Hv, S_pad), accum),
            H0: T.Tensor((B, Hv, Dq, Dv), accum),
            B_out: T.Tensor((B, Hv, P - 1, Dq, Dv), accum),
            PrevH: T.Tensor((B, Hv, H_pad, Dv), st_ts),
            V_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
        ):
            with T.Kernel(Dv // BV, Hv, B * (P - 1), threads=threads) as (vbx, hx, b_sx):
                T.use_swizzle(panel_size=16)
                v_base = vbx * BV
                qh = hx // ratio
                bx = b_sx // (P - 1)
                sx = b_sx % (P - 1)
                c_start = sx * L_sc
                t0 = c_start * BT

                W_sh = T.alloc_shared((BT, Dq), ts)
                K0_sh = T.alloc_shared((BT, BK), ts)
                if is_dq128:
                    K1_sh = T.alloc_shared((BT, BK), ts)
                H_sh = T.alloc_shared((Dq, BV), ts)
                V_new_sh = T.alloc_shared((BT, BV), ts)
                U_sh = T.alloc_shared((BT, BV), ts)
                if not state_matches_ts:
                    State_f32_sh = T.alloc_shared((Dq, BV), accum)
                aux_s = T.alloc_shared((4, BT), accum)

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

                # Prologue: sx==0 loads H0, sx>0 starts from 0; prefetch first chunk of super-chunk sx.
                if state_matches_ts:
                    for i, j in T.Parallel(BK, BV):
                        H0_frag[i, j] = T.if_then_else(sx == 0, H0[bx, hx, i, v_base + j], 0.0)
                    if is_dq128:
                        for i, j in T.Parallel(BK, BV):
                            H1_frag[i, j] = T.if_then_else(sx == 0, H0[bx, hx, BK + i, v_base + j], 0.0)
                    for i, d in T.Parallel(BT, Dq):
                        W_sh[i, d] = W[bx, hx, t0 + i, d]
                    if use_decay:
                        for i in T.Parallel(BT):
                            aux_s[0, i] = G_cs[bx, hx, t0 + i] * log2e
                    T.sync_threads()
                else:
                    for i, j in T.Parallel(Dq, BV):
                        State_f32_sh[i, j] = T.if_then_else(sx == 0, H0[bx, hx, i, v_base + j], 0.0)
                    for i, d in T.Parallel(BT, Dq):
                        W_sh[i, d] = W[bx, hx, t0 + i, d]
                    if use_decay:
                        for i in T.Parallel(BT):
                            aux_s[0, i] = G_cs[bx, hx, t0 + i] * log2e
                    T.sync_threads()
                    for i, j in T.Parallel(BK, BV):
                        H0_frag[i, j] = State_f32_sh[i, j]
                    if is_dq128:
                        for i, j in T.Parallel(BK, BV):
                            H1_frag[i, j] = State_f32_sh[BK + i, j]
                    T.sync_threads()

                for lc in T.serial(L_sc):
                    cx = c_start + lc
                    t_base = cx * BT
                    h_base = cx * Dq
                    next_t = T.min(cx + 1, NC - 1) * BT

                    for i, j in T.Parallel(BK, BV):
                        hv0 = H0_frag[i, j]
                        if not state_matches_ts:
                            State_f32_sh[i, j] = hv0
                        H_sh[i, j] = T.Cast(ts, hv0)
                    if is_dq128:
                        for i, j in T.Parallel(BK, BV):
                            hv1 = H1_frag[i, j]
                            if not state_matches_ts:
                                State_f32_sh[BK + i, j] = hv1
                            H_sh[BK + i, j] = T.Cast(ts, hv1)
                    if use_decay:
                        g_end_exp = T.exp2(T.min(aux_s[0, BT - 1], exp_cap_log2))
                        for i in T.Parallel(BT):
                            aux_s[1, i] = T.exp2(T.min(aux_s[0, BT - 1] - aux_s[0, i], exp_cap_log2))
                    else:
                        g_end_exp = 1.0
                    T.sync_threads()

                    T.tcgen05_gemm(W_sh, H_sh, VP_tmem, clear_accum=True, mbar=mbar_vp[0])
                    if sx == 0:
                        if state_matches_ts:
                            for i, j in T.Parallel(Dq, BV):
                                PrevH[bx, hx, h_base + i, v_base + j] = H_sh[i, j]
                        else:
                            for i, j in T.Parallel(Dq, BV):
                                PrevH[bx, hx, h_base + i, v_base + j] = T.Cast(st_ts, State_f32_sh[i, j])
                    for i, j in T.Parallel(BT, BV):
                        U_sh[i, j] = U[bx, hx, t_base + i, v_base + j]
                    if use_decay:
                        for i, d in T.Parallel(BT, BK):
                            K0_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, qh, t_base + i, d]) * aux_s[1, i])
                        if is_dq128:
                            for i, d in T.Parallel(BT, BK):
                                K1_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, qh, t_base + i, BK + d]) * aux_s[1, i])
                    else:
                        for i, d in T.Parallel(BT, BK):
                            K0_sh[i, d] = K_hat[bx, qh, t_base + i, d]
                        if is_dq128:
                            for i, d in T.Parallel(BT, BK):
                                K1_sh[i, d] = K_hat[bx, qh, t_base + i, BK + d]

                    T.mbarrier_wait_parity(mbar_vp[0], p_vp)
                    p_vp = p_vp ^ 1
                    T.sync_threads()

                    T.copy(VP_tmem, Tmp_f)
                    for i, j in T.Parallel(BT, BV):
                        V_new_sh[i, j] = T.Cast(ts, T.Cast(accum, U_sh[i, j]) - Tmp_f[i, j])
                    T.sync_threads()

                    T.tcgen05_gemm(K0_sh, V_new_sh, H_upd_tmem, transpose_A=True, clear_accum=True, mbar=mbar_h0[0])
                    if is_dq128:
                        T.tcgen05_gemm(K1_sh, V_new_sh, VP_tmem, transpose_A=True, clear_accum=True, mbar=mbar_h1[0])
                    if sx == 0:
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

                # Epilogue: store super-chunk end offset B_out[bx, hx, sx].
                if state_matches_ts:
                    for i, j in T.Parallel(BK, BV):
                        B_out[bx, hx, sx, i, v_base + j] = H0_frag[i, j]
                    if is_dq128:
                        for i, j in T.Parallel(BK, BV):
                            B_out[bx, hx, sx, BK + i, v_base + j] = H1_frag[i, j]
                else:
                    for i, j in T.Parallel(BK, BV):
                        State_f32_sh[i, j] = H0_frag[i, j]
                    if is_dq128:
                        for i, j in T.Parallel(BK, BV):
                            State_f32_sh[BK + i, j] = H1_frag[i, j]
                    T.sync_threads()
                    for i, j in T.Parallel(Dq, BV):
                        B_out[bx, hx, sx, i, v_base + j] = State_f32_sh[i, j]

        return gdr_chunk_state_recurrence_sm100_m64_p1

    if sp == 2:

        @T.prim_func
        def gdr_chunk_state_recurrence_sm100_m64_p2(
            W: T.Tensor((B, Hv, S_pad, Dq), ts),
            U: T.Tensor((B, Hv, S_pad, Dv), ts),
            K_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
            G_cs: T.Tensor((B, Hv, S_pad), accum),
            H_starts: T.Tensor((B, Hv, P - 1, Dq, Dv), accum),
            PrevH_in: T.Tensor((B, Hv, H_pad, Dv), st_ts),
            V_new_in: T.Tensor((B, Hv, S_pad, Dv), ts),
            Hf: T.Tensor((B, Hv, Dq, Dv), accum),
            PrevH: T.Tensor((B, Hv, H_pad, Dv), st_ts),
            V_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
        ):
            with T.Kernel(Dv // BV, Hv, B * (P - 1), threads=threads) as (vbx, hx, b_sx):
                T.use_swizzle(panel_size=16)
                v_base = vbx * BV
                qh = hx // ratio
                bx = b_sx // (P - 1)
                sx = (b_sx % (P - 1)) + 1
                c_start = sx * L_sc
                t0 = c_start * BT
                n_chunks = T.min(L_sc, NC - c_start)

                W_sh = T.alloc_shared((BT, Dq), ts)
                K0_sh = T.alloc_shared((BT, BK), ts)
                if is_dq128:
                    K1_sh = T.alloc_shared((BT, BK), ts)
                H_sh = T.alloc_shared((Dq, BV), ts)
                V_new_sh = T.alloc_shared((BT, BV), ts)
                U_sh = T.alloc_shared((BT, BV), ts)
                if not state_matches_ts:
                    State_f32_sh = T.alloc_shared((Dq, BV), accum)
                aux_s = T.alloc_shared((4, BT), accum)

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

                # Prologue: load bridged start state H_starts[sx - 1]; prefetch first chunk of sx.
                if state_matches_ts:
                    for i, j in T.Parallel(BK, BV):
                        H0_frag[i, j] = H_starts[bx, hx, sx - 1, i, v_base + j]
                    if is_dq128:
                        for i, j in T.Parallel(BK, BV):
                            H1_frag[i, j] = H_starts[bx, hx, sx - 1, BK + i, v_base + j]
                    for i, d in T.Parallel(BT, Dq):
                        W_sh[i, d] = W[bx, hx, t0 + i, d]
                    if use_decay:
                        for i in T.Parallel(BT):
                            aux_s[0, i] = G_cs[bx, hx, t0 + i] * log2e
                    T.sync_threads()
                else:
                    for i, j in T.Parallel(Dq, BV):
                        State_f32_sh[i, j] = H_starts[bx, hx, sx - 1, i, v_base + j]
                    for i, d in T.Parallel(BT, Dq):
                        W_sh[i, d] = W[bx, hx, t0 + i, d]
                    if use_decay:
                        for i in T.Parallel(BT):
                            aux_s[0, i] = G_cs[bx, hx, t0 + i] * log2e
                    T.sync_threads()
                    for i, j in T.Parallel(BK, BV):
                        H0_frag[i, j] = State_f32_sh[i, j]
                    if is_dq128:
                        for i, j in T.Parallel(BK, BV):
                            H1_frag[i, j] = State_f32_sh[BK + i, j]
                    T.sync_threads()

                for lc in T.serial(n_chunks):
                    cx = c_start + lc
                    t_base = cx * BT
                    h_base = cx * Dq
                    next_t = T.min(cx + 1, NC - 1) * BT

                    for i, j in T.Parallel(BK, BV):
                        hv0 = H0_frag[i, j]
                        if not state_matches_ts:
                            State_f32_sh[i, j] = hv0
                        H_sh[i, j] = T.Cast(ts, hv0)
                    if is_dq128:
                        for i, j in T.Parallel(BK, BV):
                            hv1 = H1_frag[i, j]
                            if not state_matches_ts:
                                State_f32_sh[BK + i, j] = hv1
                            H_sh[BK + i, j] = T.Cast(ts, hv1)
                    if use_decay:
                        g_end_exp = T.exp2(T.min(aux_s[0, BT - 1], exp_cap_log2))
                        for i in T.Parallel(BT):
                            aux_s[1, i] = T.exp2(T.min(aux_s[0, BT - 1] - aux_s[0, i], exp_cap_log2))
                    else:
                        g_end_exp = 1.0
                    T.sync_threads()

                    T.tcgen05_gemm(W_sh, H_sh, VP_tmem, clear_accum=True, mbar=mbar_vp[0])
                    if state_matches_ts:
                        for i, j in T.Parallel(Dq, BV):
                            PrevH[bx, hx, h_base + i, v_base + j] = H_sh[i, j]
                    else:
                        for i, j in T.Parallel(Dq, BV):
                            PrevH[bx, hx, h_base + i, v_base + j] = T.Cast(st_ts, State_f32_sh[i, j])
                    for i, j in T.Parallel(BT, BV):
                        U_sh[i, j] = U[bx, hx, t_base + i, v_base + j]
                    if use_decay:
                        for i, d in T.Parallel(BT, BK):
                            K0_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, qh, t_base + i, d]) * aux_s[1, i])
                        if is_dq128:
                            for i, d in T.Parallel(BT, BK):
                                K1_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, qh, t_base + i, BK + d]) * aux_s[1, i])
                    else:
                        for i, d in T.Parallel(BT, BK):
                            K0_sh[i, d] = K_hat[bx, qh, t_base + i, d]
                        if is_dq128:
                            for i, d in T.Parallel(BT, BK):
                                K1_sh[i, d] = K_hat[bx, qh, t_base + i, BK + d]

                    T.mbarrier_wait_parity(mbar_vp[0], p_vp)
                    p_vp = p_vp ^ 1
                    T.sync_threads()

                    T.copy(VP_tmem, Tmp_f)
                    for i, j in T.Parallel(BT, BV):
                        V_new_sh[i, j] = T.Cast(ts, T.Cast(accum, U_sh[i, j]) - Tmp_f[i, j])
                    T.sync_threads()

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

                # Epilogue: only the trailing super-chunk (sx == P - 1) writes final state Hf.
                if state_matches_ts:
                    if sx == P - 1:
                        for i, j in T.Parallel(BK, BV):
                            Hf[bx, hx, i, v_base + j] = H0_frag[i, j]
                        if is_dq128:
                            for i, j in T.Parallel(BK, BV):
                                Hf[bx, hx, BK + i, v_base + j] = H1_frag[i, j]
                else:
                    for i, j in T.Parallel(BK, BV):
                        State_f32_sh[i, j] = H0_frag[i, j]
                    if is_dq128:
                        for i, j in T.Parallel(BK, BV):
                            State_f32_sh[BK + i, j] = H1_frag[i, j]
                    T.sync_threads()
                    if sx == P - 1:
                        for i, j in T.Parallel(Dq, BV):
                            Hf[bx, hx, i, v_base + j] = State_f32_sh[i, j]

        return gdr_chunk_state_recurrence_sm100_m64_p2

    @T.prim_func
    def gdr_chunk_state_recurrence_sm100_m64(
        W: T.Tensor((B, Hv, S_pad, Dq), ts),
        U: T.Tensor((B, Hv, S_pad, Dv), ts),
        K_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
        G_cs: T.Tensor((B, Hv, S_pad), accum),
        H0: T.Tensor((B, Hv, Dq, Dv), accum),
        Hf: T.Tensor((B, Hv, Dq, Dv), accum),
        PrevH: T.Tensor((B, Hv, H_pad, Dv), st_ts),
        V_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
    ):
        with T.Kernel(Dv // BV, Hv, B, threads=threads) as (vbx, hx, bx):
            T.use_swizzle(panel_size=16)
            v_base = vbx * BV
            qh = hx // ratio

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples):
            # Dq=128, BV=64, st_ts==ts (bf16): 16+8+8+16+8+8+1 = 65 KiB (**3 CTAs/SM** on B300!);
            # Dq=128, BV=64, fp32 state:       +32 KiB State_f32_sh = 97 KiB (2 CTAs/SM);
            # Dq=64,  BV=64, st_ts==ts (bf16): 8+8+8+8+8+1 = 41 KiB (4 CTAs/SM).
            W_sh = T.alloc_shared((BT, Dq), ts)
            K0_sh = T.alloc_shared((BT, BK), ts)
            if is_dq128:
                K1_sh = T.alloc_shared((BT, BK), ts)
            H_sh = T.alloc_shared((Dq, BV), ts)
            V_new_sh = T.alloc_shared((BT, BV), ts)
            U_sh = T.alloc_shared((BT, BV), ts)
            if not state_matches_ts:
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

            # Prologue: initial state load + TMA prefetch chunk 0 W & G_cs.
            if state_matches_ts:
                for i, j in T.Parallel(BK, BV):
                    H0_frag[i, j] = H0[bx, hx, i, v_base + j]
                if is_dq128:
                    for i, j in T.Parallel(BK, BV):
                        H1_frag[i, j] = H0[bx, hx, BK + i, v_base + j]
                T.copy(W[bx, hx, 0:BT, 0:Dq], W_sh)
                if use_decay:
                    for i in T.Parallel(BT):
                        aux_s[0, i] = G_cs[bx, hx, i] * log2e
                T.sync_threads()
            else:
                for i, j in T.Parallel(Dq, BV):
                    State_f32_sh[i, j] = H0[bx, hx, i, v_base + j]
                T.copy(W[bx, hx, 0:BT, 0:Dq], W_sh)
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

                # 1. Stage H -> H_sh; precompute 1D exp2(g_end - g) & g_end_exp.
                for i, j in T.Parallel(BK, BV):
                    hv0 = H0_frag[i, j]
                    if not state_matches_ts:
                        State_f32_sh[i, j] = hv0
                    H_sh[i, j] = T.Cast(ts, hv0)
                if is_dq128:
                    for i, j in T.Parallel(BK, BV):
                        hv1 = H1_frag[i, j]
                        if not state_matches_ts:
                            State_f32_sh[BK + i, j] = hv1
                        H_sh[BK + i, j] = T.Cast(ts, hv1)
                if use_decay:
                    g_end_exp = T.exp2(T.min(aux_s[0, BT - 1], exp_cap_log2))
                    for i in T.Parallel(BT):
                        aux_s[1, i] = T.exp2(T.min(aux_s[0, BT - 1] - aux_s[0, i], exp_cap_log2))
                else:
                    g_end_exp = 1.0
                T.sync_threads()

                # 2. Single full-K=Dq VP = W_sh @ H_sh on tcgen05, overlapped with U/K_dec loads BEFORE PrevH store!
                T.tcgen05_gemm(W_sh, H_sh, VP_tmem, clear_accum=True, mbar=mbar_vp[0])
                for i, j in T.Parallel(BT, BV):
                    U_sh[i, j] = U[bx, hx, t_base + i, v_base + j]
                if use_decay:
                    for i, d in T.Parallel(BT, BK):
                        K0_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, qh, t_base + i, d]) * aux_s[1, i])
                    if is_dq128:
                        for i, d in T.Parallel(BT, BK):
                            K1_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, qh, t_base + i, BK + d]) * aux_s[1, i])
                else:
                    for i, d in T.Parallel(BT, BK):
                        K0_sh[i, d] = K_hat[bx, qh, t_base + i, d]
                    if is_dq128:
                        for i, d in T.Parallel(BT, BK):
                            K1_sh[i, d] = K_hat[bx, qh, t_base + i, BK + d]
                if state_matches_ts:
                    for i, j in T.Parallel(Dq, BV):
                        PrevH[bx, hx, h_base + i, v_base + j] = H_sh[i, j]
                else:
                    for i, j in T.Parallel(Dq, BV):
                        PrevH[bx, hx, h_base + i, v_base + j] = T.Cast(st_ts, State_f32_sh[i, j])

                T.mbarrier_wait_parity(mbar_vp[0], p_vp)
                p_vp = p_vp ^ 1
                T.sync_threads()

                # 3. Drain VP_tmem -> compute V_new_sh = U - VP!
                T.copy(VP_tmem, Tmp_f)
                for i, j in T.Parallel(BT, BV):
                    V_new_sh[i, j] = T.Cast(ts, T.Cast(accum, U_sh[i, j]) - Tmp_f[i, j])
                T.sync_threads()

                # 4. Fire H_upd0 & H_upd1 back-to-back, overlapped with V_new_all store + H decay + next W & G_cs!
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

            # Epilogue: final state store.
            if state_matches_ts:
                for i, j in T.Parallel(BK, BV):
                    Hf[bx, hx, i, v_base + j] = H0_frag[i, j]
                if is_dq128:
                    for i, j in T.Parallel(BK, BV):
                        Hf[bx, hx, BK + i, v_base + j] = H1_frag[i, j]
            else:
                for i, j in T.Parallel(BK, BV):
                    State_f32_sh[i, j] = H0_frag[i, j]
                if is_dq128:
                    for i, j in T.Parallel(BK, BV):
                        State_f32_sh[BK + i, j] = H1_frag[i, j]
                T.sync_threads()
                for i, j in T.Parallel(Dq, BV):
                    Hf[bx, hx, i, v_base + j] = State_f32_sh[i, j]

    return gdr_chunk_state_recurrence_sm100_m64


def make_chunk_state_mat_pass1_sm100_tmem_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_value_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    block_t: int,
    use_decay: bool,
    dtype,
    super_chunks: int,
    threads: int = 128,
    num_qk_heads: int | None = None,
):
    """Blackwell SM100 TMEM + ``tcgen05`` super-chunk transition matrix kernel ``M^{(s)}``.

    Computes ``M^{(s)} = prod_{c in super-chunk s} (D_c - K_{dec,c}^T W_c)`` in FP32
    registers for ``s in 1 .. P - 2`` (``P >= 3``) with ZERO ``U``/``PrevH``/``V_new``
    HBM traffic and 57 KiB SMEM (4 CTAs/SM on B300). Saved in VJP residual so backward
    ``bwd_dh`` reuses the exact transpose ``(M^{(s)})^T`` with zero recomputation.

    Grid: ``T.Kernel(Dq // 64, Hv, B * (P - 2), threads=128)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, Hv, Dq, Dv = int(batch), int(seq_len), int(num_value_heads), int(qk_head_dim), int(v_head_dim)
    Hq = int(num_qk_heads) if num_qk_heads is not None else Hv
    ratio = Hv // Hq
    BT = int(block_t)
    P = int(super_chunks)
    if P < 3:
        raise ValueError(f"make_chunk_state_mat_pass1_sm100_tmem_prim_func requires super_chunks >= 3; got {P}")
    _validate_sm100_tmem_gdr_args(
        ts=ts,
        block_t=BT,
        qk_head_dim=Dq,
        v_head_dim=Dv,
        kernel_name="gdr_chunk_state_mat_pass1_sm100_tmem",
    )
    NC = (S + BT - 1) // BT
    S_pad = NC * BT
    L_sc = (NC + P - 1) // P
    BK = 64
    is_dq128 = Dq == 128
    log2e = _LOG2E
    exp_cap_log2 = _EXP_CAP * _LOG2E

    @T.prim_func
    def gdr_chunk_state_mat_pass1_sm100_tmem(
        W: T.Tensor((B, Hv, S_pad, Dq), ts),
        K_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
        G_cs: T.Tensor((B, Hv, S_pad), accum),
        M_out: T.Tensor((B, Hv, P - 2, Dq, Dq), accum),
    ):
        with T.Kernel(Dq // BK, Hv, B * (P - 2), threads=threads) as (cbx, hx, b_sx):
            T.use_swizzle(panel_size=16)
            col_base = cbx * BK
            qh = hx // ratio
            bx = b_sx // (P - 2)
            sx = (b_sx % (P - 2)) + 1
            c_start = sx * L_sc
            t0 = c_start * BT

            # 2D SMEM tiles allocated FIRST (57 KiB for Dq=128 -> 4 CTAs/SM; 33 KiB for Dq=64).
            W_sh = T.alloc_shared((BT, Dq), ts)
            K0_sh = T.alloc_shared((BT, BK), ts)
            if is_dq128:
                K1_sh = T.alloc_shared((BT, BK), ts)
            M_sh = T.alloc_shared((Dq, BK), ts)
            P_sh = T.alloc_shared((BT, BK), ts)
            aux_s = T.alloc_shared((4, BT), accum)

            VP_tmem = T.alloc_tmem((BT, BK), accum)
            M_upd_tmem = T.alloc_tmem((BK, BK), accum)
            mbar_vp = T.alloc_barrier(1)
            mbar_m0 = T.alloc_barrier(1)
            p_vp = T.alloc_var("int32")
            p_vp = 0
            p_m0 = T.alloc_var("int32")
            p_m0 = 0
            if is_dq128:
                mbar_m1 = T.alloc_barrier(1)
                p_m1 = T.alloc_var("int32")
                p_m1 = 0

            M0_frag = T.alloc_fragment((BK, BK), accum)
            if is_dq128:
                M1_frag = T.alloc_fragment((BK, BK), accum)
            Tmp_f = T.alloc_fragment((BT, BK), accum)
            g_end_exp = T.alloc_var(accum)

            # Prologue: M = I[:, col_base : col_base + 64]; prefetch chunk c_start W & G_cs.
            for i, j in T.Parallel(BK, BK):
                M0_frag[i, j] = T.if_then_else(i == col_base + j, 1.0, 0.0)
            if is_dq128:
                for i, j in T.Parallel(BK, BK):
                    M1_frag[i, j] = T.if_then_else(BK + i == col_base + j, 1.0, 0.0)
            for i, d in T.Parallel(BT, Dq):
                W_sh[i, d] = W[bx, hx, t0 + i, d]
            if use_decay:
                for i in T.Parallel(BT):
                    aux_s[0, i] = G_cs[bx, hx, t0 + i] * log2e
            T.sync_threads()

            for lc in T.serial(L_sc):
                cx = c_start + lc
                t_base = cx * BT
                next_t = T.min(cx + 1, NC - 1) * BT

                for i, j in T.Parallel(BK, BK):
                    M_sh[i, j] = T.Cast(ts, M0_frag[i, j])
                if is_dq128:
                    for i, j in T.Parallel(BK, BK):
                        M_sh[BK + i, j] = T.Cast(ts, M1_frag[i, j])
                if use_decay:
                    g_end_exp = T.exp2(T.min(aux_s[0, BT - 1], exp_cap_log2))
                    for i in T.Parallel(BT):
                        aux_s[1, i] = T.exp2(T.min(aux_s[0, BT - 1] - aux_s[0, i], exp_cap_log2))
                else:
                    g_end_exp = 1.0
                T.sync_threads()

                T.tcgen05_gemm(W_sh, M_sh, VP_tmem, clear_accum=True, mbar=mbar_vp[0])
                if use_decay:
                    for i, d in T.Parallel(BT, BK):
                        K0_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, qh, t_base + i, d]) * aux_s[1, i])
                    if is_dq128:
                        for i, d in T.Parallel(BT, BK):
                            K1_sh[i, d] = T.Cast(ts, T.Cast(accum, K_hat[bx, qh, t_base + i, BK + d]) * aux_s[1, i])
                else:
                    for i, d in T.Parallel(BT, BK):
                        K0_sh[i, d] = K_hat[bx, qh, t_base + i, d]
                    if is_dq128:
                        for i, d in T.Parallel(BT, BK):
                            K1_sh[i, d] = K_hat[bx, qh, t_base + i, BK + d]

                T.mbarrier_wait_parity(mbar_vp[0], p_vp)
                p_vp = p_vp ^ 1
                T.sync_threads()

                T.copy(VP_tmem, Tmp_f)
                for i, j in T.Parallel(BT, BK):
                    P_sh[i, j] = T.Cast(ts, -Tmp_f[i, j])
                T.sync_threads()

                T.tcgen05_gemm(K0_sh, P_sh, M_upd_tmem, transpose_A=True, clear_accum=True, mbar=mbar_m0[0])
                if is_dq128:
                    T.tcgen05_gemm(K1_sh, P_sh, VP_tmem, transpose_A=True, clear_accum=True, mbar=mbar_m1[0])
                if use_decay:
                    for i, j in T.Parallel(BK, BK):
                        M0_frag[i, j] = M0_frag[i, j] * g_end_exp
                    if is_dq128:
                        for i, j in T.Parallel(BK, BK):
                            M1_frag[i, j] = M1_frag[i, j] * g_end_exp
                for i, d in T.Parallel(BT, Dq):
                    W_sh[i, d] = W[bx, hx, next_t + i, d]
                if use_decay:
                    for i in T.Parallel(BT):
                        aux_s[0, i] = G_cs[bx, hx, next_t + i] * log2e

                T.mbarrier_wait_parity(mbar_m0[0], p_m0)
                p_m0 = p_m0 ^ 1
                T.copy(M_upd_tmem, Tmp_f)
                for i, j in T.Parallel(BK, BK):
                    M0_frag[i, j] = M0_frag[i, j] + Tmp_f[i, j]
                if is_dq128:
                    T.mbarrier_wait_parity(mbar_m1[0], p_m1)
                    p_m1 = p_m1 ^ 1
                    T.copy(VP_tmem, Tmp_f)
                    for i, j in T.Parallel(BK, BK):
                        M1_frag[i, j] = M1_frag[i, j] + Tmp_f[i, j]
                T.sync_threads()

            # Epilogue: store M_out[bx, hx, sx - 1, :, col_base : col_base + 64].
            for i, j in T.Parallel(BK, BK):
                M_out[bx, hx, sx - 1, i, col_base + j] = M0_frag[i, j]
            if is_dq128:
                for i, j in T.Parallel(BK, BK):
                    M_out[bx, hx, sx - 1, BK + i, col_base + j] = M1_frag[i, j]

    return gdr_chunk_state_mat_pass1_sm100_tmem


def make_chunk_state_bridge_sm100_tmem_prim_func(
    *,
    batch: int,
    num_value_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    super_chunks: int,
    reverse: bool = False,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` super-chunk prefix/suffix bridge kernel.

    Applies ``P - 2`` sequential ``bf16x3`` (``hi + lo``, full FP32 exponent range)
    ``tcgen05`` matrix updates:

    * ``reverse=False``: ``H_{s+1} = M^{(s)} @ H_s + B^{(s)}`` for ``s = 1 .. P - 2``.
    * ``reverse=True``: ``dH_{s-1} = (M^{(s)})^T @ dH_s + R^{(s)}`` for ``s = P - 2 .. 1``.

    Uses 1 TMEM tile (64 cols), 1 mbarrier (<= 1 in-flight MMA), and 32 KiB SMEM.
    Grid: ``T.Kernel(Dv // 64, Hv, B, threads=128)``.
    """
    accum = "float32"
    bf16 = "bfloat16"
    B, Hv, Dq, Dv = int(batch), int(num_value_heads), int(qk_head_dim), int(v_head_dim)
    P = int(super_chunks)
    if P < 3:
        raise ValueError(f"make_chunk_state_bridge_sm100_tmem_prim_func requires super_chunks >= 3; got {P}")
    if Dq not in (64, 128) or Dv < 64 or (Dv % 64) != 0:
        raise ValueError(f"bridge requires Dq in {{64, 128}} and Dv % 64 == 0; got Dq={Dq}, Dv={Dv}")
    BK = 64
    BV = 64
    is_dq128 = Dq == 128
    init_idx = (P - 2) if reverse else 0
    rev_i = 1 if reverse else 0
    fwd_i = 1 - rev_i

    @T.prim_func
    def gdr_chunk_state_bridge_sm100_tmem(
        M_all: T.Tensor((B, Hv, P - 2, Dq, Dq), accum),
        B_in: T.Tensor((B, Hv, P - 1, Dq, Dv), accum),
        H_starts: T.Tensor((B, Hv, P - 1, Dq, Dv), accum),
    ):
        with T.Kernel(Dv // BV, Hv, B, threads=threads) as (vbx, hx, bx):
            T.use_swizzle(panel_size=16)
            v_base = vbx * BV

            M_hi_sh = T.alloc_shared((BK, BK), bf16)
            M_lo_sh = T.alloc_shared((BK, BK), bf16)
            H_hi_sh = T.alloc_shared((BK, BV), bf16)
            H_lo_sh = T.alloc_shared((BK, BV), bf16)

            Acc_tmem = T.alloc_tmem((BK, BV), accum)
            mbar = T.alloc_barrier(1)
            p_m = T.alloc_var("int32")
            p_m = 0

            H0_f = T.alloc_fragment((BK, BV), accum)
            New0_f = T.alloc_fragment((BK, BV), accum)
            if is_dq128:
                H1_f = T.alloc_fragment((BK, BV), accum)
                Tmp_f = T.alloc_fragment((BK, BV), accum)

            # Initialize boundary state from B_in[init_idx] and write H_starts[init_idx].
            for i, j in T.Parallel(BK, BV):
                v0 = B_in[bx, hx, init_idx, i, v_base + j]
                H0_f[i, j] = v0
                H_starts[bx, hx, init_idx, i, v_base + j] = v0
            if is_dq128:
                for i, j in T.Parallel(BK, BV):
                    v1 = B_in[bx, hx, init_idx, BK + i, v_base + j]
                    H1_f[i, j] = v1
                    H_starts[bx, hx, init_idx, BK + i, v_base + j] = v1

            for step in T.serial(P - 2):
                m_idx = rev_i * ((P - 3) - step) + fwd_i * step
                out_idx = rev_i * ((P - 3) - step) + fwd_i * (step + 1)

                # Row block 0, col block 0: M[0, 0] @ H0 (or M[0, 0]^T @ H0).
                for i, j in T.Parallel(BK, BK):
                    mv = M_all[bx, hx, m_idx, i, j]
                    mhi = T.Cast(bf16, mv)
                    M_hi_sh[i, j] = mhi
                    M_lo_sh[i, j] = T.Cast(bf16, mv - T.Cast(accum, mhi))
                for i, j in T.Parallel(BK, BV):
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

                if is_dq128:
                    # Row block 0, col block 1: M[0, 1] @ H1 (fwd) or M[1, 0]^T @ H1 (rev).
                    for i, j in T.Parallel(BK, BK):
                        if reverse:
                            mv = M_all[bx, hx, m_idx, BK + i, j]
                        else:
                            mv = M_all[bx, hx, m_idx, i, BK + j]
                        mhi = T.Cast(bf16, mv)
                        M_hi_sh[i, j] = mhi
                        M_lo_sh[i, j] = T.Cast(bf16, mv - T.Cast(accum, mhi))
                    for i, j in T.Parallel(BK, BV):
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
                for i, j in T.Parallel(BK, BV):
                    New0_f[i, j] = New0_f[i, j] + B_in[bx, hx, out_idx, i, v_base + j]

                if is_dq128:
                    # Row block 1, col block 0: M[1, 0] @ H0 (fwd) or M[0, 1]^T @ H0 (rev).
                    for i, j in T.Parallel(BK, BK):
                        if reverse:
                            mv = M_all[bx, hx, m_idx, i, BK + j]
                        else:
                            mv = M_all[bx, hx, m_idx, BK + i, j]
                        mhi = T.Cast(bf16, mv)
                        M_hi_sh[i, j] = mhi
                        M_lo_sh[i, j] = T.Cast(bf16, mv - T.Cast(accum, mhi))
                    for i, j in T.Parallel(BK, BV):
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

                    # Row block 1, col block 1: M[1, 1] @ H1 (or M[1, 1]^T @ H1).
                    for i, j in T.Parallel(BK, BK):
                        mv = M_all[bx, hx, m_idx, BK + i, BK + j]
                        mhi = T.Cast(bf16, mv)
                        M_hi_sh[i, j] = mhi
                        M_lo_sh[i, j] = T.Cast(bf16, mv - T.Cast(accum, mhi))
                    for i, j in T.Parallel(BK, BV):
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
                    for i, j in T.Parallel(BK, BV):
                        v1 = Tmp_f[i, j] + B_in[bx, hx, out_idx, BK + i, v_base + j]
                        H1_f[i, j] = v1
                        H_starts[bx, hx, out_idx, BK + i, v_base + j] = v1

                for i, j in T.Parallel(BK, BV):
                    v0 = New0_f[i, j]
                    H0_f[i, j] = v0
                    H_starts[bx, hx, out_idx, i, v_base + j] = v0

    return gdr_chunk_state_bridge_sm100_tmem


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
    state_dtype=None,
    threads: int = 128,
    num_qk_heads: int | None = None,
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
    st_ts = _dtype_str(state_dtype) if state_dtype is not None else accum
    B, S, Hv, Dq, Dv = int(batch), int(seq_len), int(num_value_heads), int(qk_head_dim), int(v_head_dim)
    Hq = int(num_qk_heads) if num_qk_heads is not None else Hv
    ratio = Hv // Hq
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
        Q_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
        K_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
        G_cs: T.Tensor((B, Hv, S_pad), accum),
        PrevH: T.Tensor((B, Hv, H_pad, Dv), st_ts),
        V_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
        O: T.Tensor((B, S, Hv, Dv), ts),
    ):
        with T.Kernel(NC, Hv, B, threads=threads) as (cx, hx, bx):
            T.use_swizzle(panel_size=16)
            qh = hx // ratio
            t_base = cx * BT
            h_base = cx * Dq

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples; 65 KiB raw / 49 KiB merged)
            Q_sh = T.alloc_shared((BT, Dq), ts)
            K_sh = T.alloc_shared((BT, Dq), ts)
            QK_sh = T.alloc_shared((BT, BT), ts)
            H_sh = T.alloc_shared((Dq, BV), ts)
            V_sh = T.alloc_shared((BT, BV), ts)
            # Packed 1D aux LAST (1024B): [0]=g_log2, [1]=exp2(g), [2]=e_pos, [3]=e_neg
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
            g_min_v = T.alloc_var(accum)
            g_max_v = T.alloc_var(accum)
            g_mid_v = T.alloc_var(accum)
            span_v = T.alloc_var(accum)

            QK_frag = T.alloc_fragment((BT, BT), accum)
            O_frag = T.alloc_fragment((BT, BV), accum)

            # 1. Load G_cs (pre-scaled to log2), Q_hat, K_hat ONCE via TMA -> single full-K=Dq QK = Q_hat @ K_hat^T!
            if use_decay:
                for i in T.Parallel(BT):
                    g_l2 = G_cs[bx, hx, t_base + i] * log2e
                    aux_s[0, i] = g_l2
                    aux_s[1, i] = T.exp2(T.min(g_l2, exp_cap_log2))
            T.copy(Q_hat[bx, qh, t_base : t_base + BT, 0:Dq], Q_sh)
            T.copy(K_hat[bx, qh, t_base : t_base + BT, 0:Dq], K_sh)
            T.sync_threads()

            T.tcgen05_gemm(Q_sh, K_sh, QK_tmem, transpose_B=True, clear_accum=True, mbar=mbar_qk[0])
            T.mbarrier_wait_parity(mbar_qk[0], p_qk)
            p_qk = p_qk ^ 1
            T.copy(QK_tmem, QK_frag)
            T.sync_threads()

            # Mask QK -> QK_sh (0-SFU rank-1 decay!) AND scale resident Q_sh -> Q_g in-place ONCE!
            if use_decay:
                g_min_v = aux_s[0, 0]
                g_max_v = aux_s[0, 0]
                for gi in T.serial(BT):
                    gv = aux_s[0, gi]
                    g_min_v = T.min(g_min_v, gv)
                    g_max_v = T.max(g_max_v, gv)
                span_v = g_max_v - g_min_v
                g_mid_v = 0.5 * (g_min_v + g_max_v)
                for i in T.Parallel(BT):
                    aux_s[2, i] = T.exp2(T.max(T.min(aux_s[0, i] - g_mid_v, 115.0), -115.0))
                    aux_s[3, i] = T.exp2(T.max(T.min(g_mid_v - aux_s[0, i], 115.0), -115.0))
                T.sync_threads()
                if span_v <= 100.0:
                    for i, j in T.Parallel(BT, BT):
                        valid_pair = i >= j
                        qkv = T.if_then_else(valid_pair, QK_frag[i, j] * (aux_s[2, i] * aux_s[3, j]), 0.0)
                        QK_sh[i, j] = T.Cast(ts, qkv)
                else:
                    for i, j in T.Parallel(BT, BT):
                        valid_pair = i >= j
                        diff_l2 = T.if_then_else(valid_pair, T.min(aux_s[0, i] - aux_s[0, j], exp_cap_log2), -115.0)
                        qkv = T.if_then_else(valid_pair, QK_frag[i, j] * T.exp2(diff_l2), 0.0)
                        QK_sh[i, j] = T.Cast(ts, qkv)
                for i, d in T.Parallel(BT, Dq):
                    Q_sh[i, d] = T.Cast(ts, T.Cast(accum, Q_sh[i, d]) * aux_s[1, i])
            else:
                for i, j in T.Parallel(BT, BT):
                    valid_pair = i >= j
                    QK_sh[i, j] = T.Cast(ts, T.if_then_else(valid_pair, QK_frag[i, j], 0.0))

            # 2. O = Q_g @ PrevH + QK_m @ V_new via TMA loads + back-to-back full-K=Dq tcgen05 MMAs!
            for vb in T.serial(Dv // BV):
                v_base = vb * BV
                if st_ts == ts:
                    T.copy(PrevH[bx, hx, h_base : h_base + Dq, v_base : v_base + BV], H_sh)
                else:
                    for d, j in T.Parallel(Dq, BV):
                        H_sh[d, j] = T.Cast(ts, PrevH[bx, hx, h_base + d, v_base + j])
                T.copy(V_new_all[bx, hx, t_base : t_base + BT, v_base : v_base + BV], V_sh)
                T.sync_threads()

                T.tcgen05_gemm(Q_sh, H_sh, O_tmem, clear_accum=True, mbar=mbar_o0[0])
                T.tcgen05_gemm(QK_sh, V_sh, O_tmem, clear_accum=False, mbar=mbar_o1[0])
                T.mbarrier_wait_parity(mbar_o0[0], p_o0)
                p_o0 = p_o0 ^ 1
                T.mbarrier_wait_parity(mbar_o1[0], p_o1)
                p_o1 = p_o1 ^ 1
                T.copy(O_tmem, O_frag)
                T.sync_threads()

                # Reuse dead V_sh as coalesced output staging buffer -> TMA store when aligned!
                for i, j in T.Parallel(BT, BV):
                    V_sh[i, j] = T.Cast(ts, O_frag[i, j])
                T.sync_threads()

                if s_aligned:
                    T.copy(V_sh, O[bx, t_base : t_base + BT, hx, v_base : v_base + BV])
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
    state_dtype=None,
    super_chunks: int = 1,
    super_pass: int = 0,
    threads: int = 128,
    num_qk_heads: int | None = None,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Backward Stage B1: reverse ``dH`` / ``dV_new``.

    Supports both single-pass (``super_chunks=1, super_pass=0``) and 2-pass
    parallel super-chunk reverse scan (``super_chunks=P >= 2, super_pass in {1, 2}``)
    reusing forward super-chunk transition matrices ``M^{(s)}`` via ``(M^{(s)})^T``:

    * ``super_pass=1``: grid ``(Dv // 64, Hv, B * (P - 1))`` running super-chunks
      ``sx in 1..P-1`` in parallel. ``sx == P - 1`` starts from ``dHf`` and writes
      final ``dH_all``/``dV_new_all``; ``sx < P - 1`` starts from ``0`` to compute
      ``R^{(sx)}``. Outputs ``(dH_all, dV_new_all, R_out)``.
    * ``super_pass=2``: grid ``(Dv // 64, Hv, B * (P - 1))`` running super-chunks
      ``sx in 0..P-2`` in parallel from bridged ``dH_starts[:, :, sx]``, filling
      ``dH_all``/``dV_new_all`` in-place via ``input_output_aliases={6: 0, 7: 1}``.
      ``sx == 0`` writes ``dH0``. Outputs ``(dH_all, dV_new_all, dH0)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    st_ts = _dtype_str(state_dtype) if state_dtype is not None else accum
    state_matches_ts = st_ts == ts
    B, S, Hv, Dq, Dv = int(batch), int(seq_len), int(num_value_heads), int(qk_head_dim), int(v_head_dim)
    Hq = int(num_qk_heads) if num_qk_heads is not None else Hv
    ratio = Hv // Hq
    BT = int(block_t)
    P = int(super_chunks)
    sp = int(super_pass)
    if sp not in (0, 1, 2):
        raise ValueError(f"super_pass must be 0, 1, or 2; got {sp}")
    if sp != 0 and P < 2:
        raise ValueError(f"super_pass={sp} requires super_chunks >= 2; got {P}")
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
    L_sc = (NC + P - 1) // P
    if sp != 0 and (P - 1) * L_sc >= NC:
        raise ValueError(f"super_chunks={P} has empty trailing super-chunk for NC={NC} (L_sc={L_sc})")
    BK = 64
    BV = 64
    is_dq128 = Dq == 128
    s_aligned = (S % BT) == 0
    log2e = _LOG2E
    exp_cap_log2 = _EXP_CAP * _LOG2E

    if sp == 1:

        @T.prim_func
        def gdr_chunk_bwd_dh_sm100_tmem_p1(
            Q_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
            K_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
            W: T.Tensor((B, Hv, S_pad, Dq), ts),
            G_cs: T.Tensor((B, Hv, S_pad), accum),
            dO: T.Tensor((B, S, Hv, Dv), ts),
            dHf: T.Tensor((B, Hv, Dq, Dv), accum),
            dH_all: T.Tensor((B, Hv, H_pad, Dv), st_ts),
            dV_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
            R_out: T.Tensor((B, Hv, P - 1, Dq, Dv), accum),
        ):
            with T.Kernel(Dv // BV, Hv, B * (P - 1), threads=threads) as (vbx, hx, b_sx):
                T.use_swizzle(panel_size=16)
                v_base = vbx * BV
                qh = hx // ratio
                bx = b_sx // (P - 1)
                sx = (b_sx % (P - 1)) + 1
                c_start = sx * L_sc
                n_chunks = T.min(L_sc, NC - c_start)
                c_end = c_start + n_chunks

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
                if not state_matches_ts:
                    Out_f32_sh = T.alloc_shared((BK, BV), accum)
                aux_s = T.alloc_shared((8, BT), accum)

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

                dH0_frag = T.alloc_fragment((BK, BV), accum)
                if is_dq128:
                    dH1_frag = T.alloc_fragment((BK, BV), accum)
                Tmp_f = T.alloc_fragment((BT, BV), accum)
                g_end_exp = T.alloc_var(accum)
                g_min_v = T.alloc_var(accum)
                g_max_v = T.alloc_var(accum)
                g_mid_v = T.alloc_var(accum)
                span_v = T.alloc_var(accum)

                # Prologue: sx == P - 1 loads dHf; sx < P - 1 starts from 0.
                if state_matches_ts:
                    for i, j in T.Parallel(BK, BV):
                        dH0_frag[i, j] = T.if_then_else(sx == P - 1, dHf[bx, hx, i, v_base + j], 0.0)
                    if is_dq128:
                        for i, j in T.Parallel(BK, BV):
                            dH1_frag[i, j] = T.if_then_else(sx == P - 1, dHf[bx, hx, BK + i, v_base + j], 0.0)
                else:
                    for i, j in T.Parallel(BK, BV):
                        Out_f32_sh[i, j] = T.if_then_else(sx == P - 1, dHf[bx, hx, i, v_base + j], 0.0)
                    T.sync_threads()
                    for i, j in T.Parallel(BK, BV):
                        dH0_frag[i, j] = Out_f32_sh[i, j]
                    if is_dq128:
                        T.sync_threads()
                        for i, j in T.Parallel(BK, BV):
                            Out_f32_sh[i, j] = T.if_then_else(sx == P - 1, dHf[bx, hx, BK + i, v_base + j], 0.0)
                        T.sync_threads()
                        for i, j in T.Parallel(BK, BV):
                            dH1_frag[i, j] = Out_f32_sh[i, j]
                    T.sync_threads()

                for c_rev in T.serial(n_chunks):
                    cx = c_end - 1 - c_rev
                    t_base = cx * BT
                    h_base = cx * Dq

                    if use_decay:
                        for i in T.Parallel(BT):
                            aux_s[0, i] = G_cs[bx, hx, t_base + i] * log2e
                    for i, d in T.Parallel(BT, BK):
                        Q0_sh[i, d] = Q_hat[bx, qh, t_base + i, d]
                        K0_sh[i, d] = K_hat[bx, qh, t_base + i, d]
                    if is_dq128:
                        for i, d in T.Parallel(BT, BK):
                            Q1_sh[i, d] = Q_hat[bx, qh, t_base + i, BK + d]
                            K1_sh[i, d] = K_hat[bx, qh, t_base + i, BK + d]
                    for i, j in T.Parallel(BK, BV):
                        dh0v = dH0_frag[i, j]
                        if not state_matches_ts:
                            Out_f32_sh[i, j] = dh0v
                        dH0_sh[i, j] = T.Cast(ts, dh0v)
                    if is_dq128:
                        for i, j in T.Parallel(BK, BV):
                            dH1_sh[i, j] = T.Cast(ts, dH1_frag[i, j])
                    T.sync_threads()

                    T.tcgen05_gemm(Q0_sh, K0_sh, QK_tmem, transpose_B=True, clear_accum=True, mbar=mbar_qk0[0])
                    if is_dq128:
                        T.tcgen05_gemm(Q1_sh, K1_sh, QK_tmem, transpose_B=True, clear_accum=False, mbar=mbar_qk1[0])
                    if sx == P - 1:
                        if state_matches_ts:
                            for i, j in T.Parallel(BK, BV):
                                dH_all[bx, hx, h_base + i, v_base + j] = dH0_sh[i, j]
                        else:
                            for i, j in T.Parallel(BK, BV):
                                dH_all[bx, hx, h_base + i, v_base + j] = T.Cast(st_ts, Out_f32_sh[i, j])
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
                        g_min_v = aux_s[0, 0]
                        g_max_v = aux_s[0, 0]
                        for gi in T.serial(BT):
                            gv = aux_s[0, gi]
                            g_min_v = T.min(g_min_v, gv)
                            g_max_v = T.max(g_max_v, gv)
                        span_v = g_max_v - g_min_v
                        g_mid_v = 0.5 * (g_min_v + g_max_v)
                        for i in T.Parallel(BT):
                            aux_s[1, i] = T.exp2(T.min(aux_s[0, i], exp_cap_log2))
                            aux_s[2, i] = T.exp2(T.min(aux_s[0, BT - 1] - aux_s[0, i], exp_cap_log2))
                            aux_s[4, i] = T.exp2(T.max(T.min(aux_s[0, i] - g_mid_v, 115.0), -115.0))
                            aux_s[5, i] = T.exp2(T.max(T.min(g_mid_v - aux_s[0, i], 115.0), -115.0))
                    else:
                        g_end_exp = 1.0

                    T.mbarrier_wait_parity(mbar_qk0[0], p_qk0)
                    p_qk0 = p_qk0 ^ 1
                    if is_dq128:
                        T.mbarrier_wait_parity(mbar_qk1[0], p_qk1)
                        p_qk1 = p_qk1 ^ 1
                    T.copy(QK_tmem, Tmp_f)
                    T.sync_threads()

                    if use_decay:
                        if span_v <= 100.0:
                            for i, j in T.Parallel(BT, BT):
                                valid_pair = i >= j
                                qkv = T.if_then_else(valid_pair, Tmp_f[i, j] * (aux_s[4, i] * aux_s[5, j]), 0.0)
                                QK_sh[i, j] = T.Cast(ts, qkv)
                        else:
                            for i, j in T.Parallel(BT, BT):
                                valid_pair = i >= j
                                diff_l2 = T.if_then_else(
                                    valid_pair, T.min(aux_s[0, i] - aux_s[0, j], exp_cap_log2), -115.0
                                )
                                qkv = T.if_then_else(valid_pair, Tmp_f[i, j] * T.exp2(diff_l2), 0.0)
                                QK_sh[i, j] = T.Cast(ts, qkv)
                    else:
                        for i, j in T.Parallel(BT, BT):
                            QK_sh[i, j] = T.Cast(ts, T.if_then_else(i >= j, Tmp_f[i, j], 0.0))
                    if is_dq128 and (not state_matches_ts):
                        for i, j in T.Parallel(BK, BV):
                            Out_f32_sh[i, j] = dH1_frag[i, j]
                    T.sync_threads()

                    T.tcgen05_gemm(QK_sh, V_sh, dVn_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dv0[0])
                    if is_dq128 and (sx == P - 1):
                        if state_matches_ts:
                            for i, j in T.Parallel(BK, BV):
                                dH_all[bx, hx, h_base + BK + i, v_base + j] = dH1_sh[i, j]
                        else:
                            for i, j in T.Parallel(BK, BV):
                                dH_all[bx, hx, h_base + BK + i, v_base + j] = T.Cast(st_ts, Out_f32_sh[i, j])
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

                    for i, j in T.Parallel(BT, BV):
                        if state_matches_ts:
                            dH0_sh[i, j] = T.Cast(ts, Tmp_f[i, j])
                        else:
                            Out_f32_sh[i, j] = Tmp_f[i, j]
                        QK_sh[i, j] = T.Cast(ts, -Tmp_f[i, j])
                    for i, d in T.Parallel(BT, BK):
                        K0_sh[i, d] = W[bx, hx, t_base + i, d]
                    if is_dq128:
                        for i, d in T.Parallel(BT, BK):
                            K1_sh[i, d] = W[bx, hx, t_base + i, BK + d]
                    T.sync_threads()

                    T.tcgen05_gemm(Q0_sh, V_sh, QK_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh0a[0])
                    T.tcgen05_gemm(K0_sh, QK_sh, QK_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dh0b[0])
                    if is_dq128:
                        T.tcgen05_gemm(Q1_sh, V_sh, dVn_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh1a[0])
                        T.tcgen05_gemm(K1_sh, QK_sh, dVn_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dh1b[0])

                    if sx == P - 1:
                        if state_matches_ts:
                            for i, j in T.Parallel(BT, BV):
                                dV_new_all[bx, hx, t_base + i, v_base + j] = dH0_sh[i, j]
                        else:
                            for i, j in T.Parallel(BT, BV):
                                dV_new_all[bx, hx, t_base + i, v_base + j] = T.Cast(ts, Out_f32_sh[i, j])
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

                # Epilogue: store super-chunk reverse offset R_out[bx, hx, sx - 1].
                if state_matches_ts:
                    for i, j in T.Parallel(BK, BV):
                        R_out[bx, hx, sx - 1, i, v_base + j] = dH0_frag[i, j]
                    if is_dq128:
                        for i, j in T.Parallel(BK, BV):
                            R_out[bx, hx, sx - 1, BK + i, v_base + j] = dH1_frag[i, j]
                else:
                    for i, j in T.Parallel(BK, BV):
                        Out_f32_sh[i, j] = dH0_frag[i, j]
                    T.sync_threads()
                    for i, j in T.Parallel(BK, BV):
                        R_out[bx, hx, sx - 1, i, v_base + j] = Out_f32_sh[i, j]
                    if is_dq128:
                        T.sync_threads()
                        for i, j in T.Parallel(BK, BV):
                            Out_f32_sh[i, j] = dH1_frag[i, j]
                        T.sync_threads()
                        for i, j in T.Parallel(BK, BV):
                            R_out[bx, hx, sx - 1, BK + i, v_base + j] = Out_f32_sh[i, j]

        return gdr_chunk_bwd_dh_sm100_tmem_p1

    if sp == 2:

        @T.prim_func
        def gdr_chunk_bwd_dh_sm100_tmem_p2(
            Q_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
            K_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
            W: T.Tensor((B, Hv, S_pad, Dq), ts),
            G_cs: T.Tensor((B, Hv, S_pad), accum),
            dO: T.Tensor((B, S, Hv, Dv), ts),
            dH_starts: T.Tensor((B, Hv, P - 1, Dq, Dv), accum),
            dH_all_in: T.Tensor((B, Hv, H_pad, Dv), st_ts),
            dV_new_in: T.Tensor((B, Hv, S_pad, Dv), ts),
            dH_all: T.Tensor((B, Hv, H_pad, Dv), st_ts),
            dV_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
            dH0: T.Tensor((B, Hv, Dq, Dv), accum),
        ):
            with T.Kernel(Dv // BV, Hv, B * (P - 1), threads=threads) as (vbx, hx, b_sx):
                T.use_swizzle(panel_size=16)
                v_base = vbx * BV
                qh = hx // ratio
                bx = b_sx // (P - 1)
                sx = b_sx % (P - 1)
                c_start = sx * L_sc
                c_end = c_start + L_sc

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
                if not state_matches_ts:
                    Out_f32_sh = T.alloc_shared((BK, BV), accum)
                aux_s = T.alloc_shared((8, BT), accum)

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

                dH0_frag = T.alloc_fragment((BK, BV), accum)
                if is_dq128:
                    dH1_frag = T.alloc_fragment((BK, BV), accum)
                Tmp_f = T.alloc_fragment((BT, BV), accum)
                g_end_exp = T.alloc_var(accum)
                g_min_v = T.alloc_var(accum)
                g_max_v = T.alloc_var(accum)
                g_mid_v = T.alloc_var(accum)
                span_v = T.alloc_var(accum)

                # Prologue: load bridged boundary dH_starts[bx, hx, sx].
                if state_matches_ts:
                    for i, j in T.Parallel(BK, BV):
                        dH0_frag[i, j] = dH_starts[bx, hx, sx, i, v_base + j]
                    if is_dq128:
                        for i, j in T.Parallel(BK, BV):
                            dH1_frag[i, j] = dH_starts[bx, hx, sx, BK + i, v_base + j]
                else:
                    for i, j in T.Parallel(BK, BV):
                        Out_f32_sh[i, j] = dH_starts[bx, hx, sx, i, v_base + j]
                    T.sync_threads()
                    for i, j in T.Parallel(BK, BV):
                        dH0_frag[i, j] = Out_f32_sh[i, j]
                    if is_dq128:
                        T.sync_threads()
                        for i, j in T.Parallel(BK, BV):
                            Out_f32_sh[i, j] = dH_starts[bx, hx, sx, BK + i, v_base + j]
                        T.sync_threads()
                        for i, j in T.Parallel(BK, BV):
                            dH1_frag[i, j] = Out_f32_sh[i, j]
                    T.sync_threads()

                for c_rev in T.serial(L_sc):
                    cx = c_end - 1 - c_rev
                    t_base = cx * BT
                    h_base = cx * Dq

                    if use_decay:
                        for i in T.Parallel(BT):
                            aux_s[0, i] = G_cs[bx, hx, t_base + i] * log2e
                    for i, d in T.Parallel(BT, BK):
                        Q0_sh[i, d] = Q_hat[bx, qh, t_base + i, d]
                        K0_sh[i, d] = K_hat[bx, qh, t_base + i, d]
                    if is_dq128:
                        for i, d in T.Parallel(BT, BK):
                            Q1_sh[i, d] = Q_hat[bx, qh, t_base + i, BK + d]
                            K1_sh[i, d] = K_hat[bx, qh, t_base + i, BK + d]
                    for i, j in T.Parallel(BK, BV):
                        dh0v = dH0_frag[i, j]
                        if not state_matches_ts:
                            Out_f32_sh[i, j] = dh0v
                        dH0_sh[i, j] = T.Cast(ts, dh0v)
                    if is_dq128:
                        for i, j in T.Parallel(BK, BV):
                            dH1_sh[i, j] = T.Cast(ts, dH1_frag[i, j])
                    T.sync_threads()

                    T.tcgen05_gemm(Q0_sh, K0_sh, QK_tmem, transpose_B=True, clear_accum=True, mbar=mbar_qk0[0])
                    if is_dq128:
                        T.tcgen05_gemm(Q1_sh, K1_sh, QK_tmem, transpose_B=True, clear_accum=False, mbar=mbar_qk1[0])
                    if state_matches_ts:
                        for i, j in T.Parallel(BK, BV):
                            dH_all[bx, hx, h_base + i, v_base + j] = dH0_sh[i, j]
                    else:
                        for i, j in T.Parallel(BK, BV):
                            dH_all[bx, hx, h_base + i, v_base + j] = T.Cast(st_ts, Out_f32_sh[i, j])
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
                        g_min_v = aux_s[0, 0]
                        g_max_v = aux_s[0, 0]
                        for gi in T.serial(BT):
                            gv = aux_s[0, gi]
                            g_min_v = T.min(g_min_v, gv)
                            g_max_v = T.max(g_max_v, gv)
                        span_v = g_max_v - g_min_v
                        g_mid_v = 0.5 * (g_min_v + g_max_v)
                        for i in T.Parallel(BT):
                            aux_s[1, i] = T.exp2(T.min(aux_s[0, i], exp_cap_log2))
                            aux_s[2, i] = T.exp2(T.min(aux_s[0, BT - 1] - aux_s[0, i], exp_cap_log2))
                            aux_s[4, i] = T.exp2(T.max(T.min(aux_s[0, i] - g_mid_v, 115.0), -115.0))
                            aux_s[5, i] = T.exp2(T.max(T.min(g_mid_v - aux_s[0, i], 115.0), -115.0))
                    else:
                        g_end_exp = 1.0

                    T.mbarrier_wait_parity(mbar_qk0[0], p_qk0)
                    p_qk0 = p_qk0 ^ 1
                    if is_dq128:
                        T.mbarrier_wait_parity(mbar_qk1[0], p_qk1)
                        p_qk1 = p_qk1 ^ 1
                    T.copy(QK_tmem, Tmp_f)
                    T.sync_threads()

                    if use_decay:
                        if span_v <= 100.0:
                            for i, j in T.Parallel(BT, BT):
                                valid_pair = i >= j
                                qkv = T.if_then_else(valid_pair, Tmp_f[i, j] * (aux_s[4, i] * aux_s[5, j]), 0.0)
                                QK_sh[i, j] = T.Cast(ts, qkv)
                        else:
                            for i, j in T.Parallel(BT, BT):
                                valid_pair = i >= j
                                diff_l2 = T.if_then_else(
                                    valid_pair, T.min(aux_s[0, i] - aux_s[0, j], exp_cap_log2), -115.0
                                )
                                qkv = T.if_then_else(valid_pair, Tmp_f[i, j] * T.exp2(diff_l2), 0.0)
                                QK_sh[i, j] = T.Cast(ts, qkv)
                    else:
                        for i, j in T.Parallel(BT, BT):
                            QK_sh[i, j] = T.Cast(ts, T.if_then_else(i >= j, Tmp_f[i, j], 0.0))
                    if is_dq128 and (not state_matches_ts):
                        for i, j in T.Parallel(BK, BV):
                            Out_f32_sh[i, j] = dH1_frag[i, j]
                    T.sync_threads()

                    T.tcgen05_gemm(QK_sh, V_sh, dVn_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dv0[0])
                    if is_dq128:
                        if state_matches_ts:
                            for i, j in T.Parallel(BK, BV):
                                dH_all[bx, hx, h_base + BK + i, v_base + j] = dH1_sh[i, j]
                        else:
                            for i, j in T.Parallel(BK, BV):
                                dH_all[bx, hx, h_base + BK + i, v_base + j] = T.Cast(st_ts, Out_f32_sh[i, j])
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

                    for i, j in T.Parallel(BT, BV):
                        if state_matches_ts:
                            dH0_sh[i, j] = T.Cast(ts, Tmp_f[i, j])
                        else:
                            Out_f32_sh[i, j] = Tmp_f[i, j]
                        QK_sh[i, j] = T.Cast(ts, -Tmp_f[i, j])
                    for i, d in T.Parallel(BT, BK):
                        K0_sh[i, d] = W[bx, hx, t_base + i, d]
                    if is_dq128:
                        for i, d in T.Parallel(BT, BK):
                            K1_sh[i, d] = W[bx, hx, t_base + i, BK + d]
                    T.sync_threads()

                    T.tcgen05_gemm(Q0_sh, V_sh, QK_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh0a[0])
                    T.tcgen05_gemm(K0_sh, QK_sh, QK_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dh0b[0])
                    if is_dq128:
                        T.tcgen05_gemm(Q1_sh, V_sh, dVn_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh1a[0])
                        T.tcgen05_gemm(K1_sh, QK_sh, dVn_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dh1b[0])

                    if state_matches_ts:
                        for i, j in T.Parallel(BT, BV):
                            dV_new_all[bx, hx, t_base + i, v_base + j] = dH0_sh[i, j]
                    else:
                        for i, j in T.Parallel(BT, BV):
                            dV_new_all[bx, hx, t_base + i, v_base + j] = T.Cast(ts, Out_f32_sh[i, j])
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

                # Epilogue: only sx == 0 writes initial-state gradient dH0.
                if state_matches_ts:
                    if sx == 0:
                        for i, j in T.Parallel(BK, BV):
                            dH0[bx, hx, i, v_base + j] = dH0_frag[i, j]
                        if is_dq128:
                            for i, j in T.Parallel(BK, BV):
                                dH0[bx, hx, BK + i, v_base + j] = dH1_frag[i, j]
                else:
                    for i, j in T.Parallel(BK, BV):
                        Out_f32_sh[i, j] = dH0_frag[i, j]
                    T.sync_threads()
                    if sx == 0:
                        for i, j in T.Parallel(BK, BV):
                            dH0[bx, hx, i, v_base + j] = Out_f32_sh[i, j]
                    if is_dq128:
                        T.sync_threads()
                        for i, j in T.Parallel(BK, BV):
                            Out_f32_sh[i, j] = dH1_frag[i, j]
                        T.sync_threads()
                        if sx == 0:
                            for i, j in T.Parallel(BK, BV):
                                dH0[bx, hx, BK + i, v_base + j] = Out_f32_sh[i, j]

        return gdr_chunk_bwd_dh_sm100_tmem_p2

    @T.prim_func
    def gdr_chunk_bwd_dh_sm100_tmem(
        Q_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
        K_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
        W: T.Tensor((B, Hv, S_pad, Dq), ts),
        G_cs: T.Tensor((B, Hv, S_pad), accum),
        dO: T.Tensor((B, S, Hv, Dv), ts),
        dHf: T.Tensor((B, Hv, Dq, Dv), accum),
        dH_all: T.Tensor((B, Hv, H_pad, Dv), st_ts),
        dV_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
        dH0: T.Tensor((B, Hv, Dq, Dv), accum),
    ):
        with T.Kernel(Dv // BV, Hv, B, threads=threads) as (vbx, hx, bx):
            T.use_swizzle(panel_size=16)
            v_base = vbx * BV
            qh = hx // ratio

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples):
            # Dq=128, BV=64, st_ts==ts (bf16): 8*8 + 1 = 65 KiB (**3 CTAs/SM** on B300!)
            # Dq=128, BV=64, fp32 state:       +16 KiB Out_f32_sh = 81 KiB (2 CTAs/SM)
            # Dq=64,  BV=64, st_ts==ts (bf16): 5*8 + 1 = 41 KiB (4 CTAs/SM)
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
            if not state_matches_ts:
                Out_f32_sh = T.alloc_shared((BK, BV), accum)

            # Packed 1D aux LAST (2048B): [0]=g_log2, [1]=exp2(g), [2]=exp2(g_end - g), [4]=e_pos, [5]=e_neg
            aux_s = T.alloc_shared((8, BT), accum)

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
            g_min_v = T.alloc_var(accum)
            g_max_v = T.alloc_var(accum)
            g_mid_v = T.alloc_var(accum)
            span_v = T.alloc_var(accum)

            # Prologue: load dHf into dH0_frag / dH1_frag.
            if state_matches_ts:
                for i, j in T.Parallel(BK, BV):
                    dH0_frag[i, j] = dHf[bx, hx, i, v_base + j]
                if is_dq128:
                    for i, j in T.Parallel(BK, BV):
                        dH1_frag[i, j] = dHf[bx, hx, BK + i, v_base + j]
            else:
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

                # Phase 1: TMA load Q_hat, K_hat, dO ONCE; stage dH0_sh / dH1_sh; TMA store dH_all!
                if use_decay:
                    for i in T.Parallel(BT):
                        aux_s[0, i] = G_cs[bx, hx, t_base + i] * log2e
                T.copy(Q_hat[bx, qh, t_base : t_base + BT, 0:BK], Q0_sh)
                T.copy(K_hat[bx, qh, t_base : t_base + BT, 0:BK], K0_sh)
                if is_dq128:
                    T.copy(Q_hat[bx, qh, t_base : t_base + BT, BK : 2 * BK], Q1_sh)
                    T.copy(K_hat[bx, qh, t_base : t_base + BT, BK : 2 * BK], K1_sh)
                if s_aligned:
                    T.copy(dO[bx, t_base : t_base + BT, hx, v_base : v_base + BV], V_sh)
                else:
                    for i, j in T.Parallel(BT, BV):
                        t = t_base + i
                        if t < S:
                            V_sh[i, j] = dO[bx, t, hx, v_base + j]
                        else:
                            V_sh[i, j] = T.Cast(ts, 0.0)
                for i, j in T.Parallel(BK, BV):
                    dh0v = dH0_frag[i, j]
                    if not state_matches_ts:
                        Out_f32_sh[i, j] = dh0v
                    dH0_sh[i, j] = T.Cast(ts, dh0v)
                if is_dq128:
                    for i, j in T.Parallel(BK, BV):
                        dH1_sh[i, j] = T.Cast(ts, dH1_frag[i, j])
                T.sync_threads()

                # Phase 2: Back-to-back QK = Q0 @ K0^T + Q1 @ K1^T overlapped with dH_all store + 1D exp2!
                T.tcgen05_gemm(Q0_sh, K0_sh, QK_tmem, transpose_B=True, clear_accum=True, mbar=mbar_qk0[0])
                if is_dq128:
                    T.tcgen05_gemm(Q1_sh, K1_sh, QK_tmem, transpose_B=True, clear_accum=False, mbar=mbar_qk1[0])
                if state_matches_ts:
                    for i, j in T.Parallel(BK, BV):
                        dH_all[bx, hx, h_base + i, v_base + j] = dH0_sh[i, j]
                    if is_dq128:
                        for i, j in T.Parallel(BK, BV):
                            dH_all[bx, hx, h_base + BK + i, v_base + j] = dH1_sh[i, j]
                else:
                    for i, j in T.Parallel(BK, BV):
                        dH_all[bx, hx, h_base + i, v_base + j] = T.Cast(st_ts, Out_f32_sh[i, j])
                if use_decay:
                    g_end_exp = T.exp2(T.min(aux_s[0, BT - 1], exp_cap_log2))
                    g_min_v = aux_s[0, 0]
                    g_max_v = aux_s[0, 0]
                    for gi in T.serial(BT):
                        gv = aux_s[0, gi]
                        g_min_v = T.min(g_min_v, gv)
                        g_max_v = T.max(g_max_v, gv)
                    span_v = g_max_v - g_min_v
                    g_mid_v = 0.5 * (g_min_v + g_max_v)
                    for i in T.Parallel(BT):
                        aux_s[1, i] = T.exp2(T.min(aux_s[0, i], exp_cap_log2))
                        aux_s[2, i] = T.exp2(T.min(aux_s[0, BT - 1] - aux_s[0, i], exp_cap_log2))
                        aux_s[4, i] = T.exp2(T.max(T.min(aux_s[0, i] - g_mid_v, 115.0), -115.0))
                        aux_s[5, i] = T.exp2(T.max(T.min(g_mid_v - aux_s[0, i], 115.0), -115.0))
                else:
                    g_end_exp = 1.0

                T.mbarrier_wait_parity(mbar_qk0[0], p_qk0)
                p_qk0 = p_qk0 ^ 1
                if is_dq128:
                    T.mbarrier_wait_parity(mbar_qk1[0], p_qk1)
                    p_qk1 = p_qk1 ^ 1
                T.copy(QK_tmem, Tmp_f)
                T.sync_threads()

                # Phase 3: Mask QK -> QK_sh (0-SFU rank-1 decay!); stage dH1_frag -> Out_f32_sh only for fp32 state.
                if use_decay:
                    if span_v <= 100.0:
                        for i, j in T.Parallel(BT, BT):
                            valid_pair = i >= j
                            qkv = T.if_then_else(valid_pair, Tmp_f[i, j] * (aux_s[4, i] * aux_s[5, j]), 0.0)
                            QK_sh[i, j] = T.Cast(ts, qkv)
                    else:
                        for i, j in T.Parallel(BT, BT):
                            valid_pair = i >= j
                            diff_l2 = T.if_then_else(valid_pair, T.min(aux_s[0, i] - aux_s[0, j], exp_cap_log2), -115.0)
                            qkv = T.if_then_else(valid_pair, Tmp_f[i, j] * T.exp2(diff_l2), 0.0)
                            QK_sh[i, j] = T.Cast(ts, qkv)
                else:
                    for i, j in T.Parallel(BT, BT):
                        QK_sh[i, j] = T.Cast(ts, T.if_then_else(i >= j, Tmp_f[i, j], 0.0))
                if is_dq128 and (not state_matches_ts):
                    for i, j in T.Parallel(BK, BV):
                        Out_f32_sh[i, j] = dH1_frag[i, j]
                T.sync_threads()

                # Phase 4: dVn = QK_m^T @ dO overlapped with in-place K/Q decay scaling!
                T.tcgen05_gemm(QK_sh, V_sh, dVn_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dv0[0])
                if is_dq128 and (not state_matches_ts):
                    for i, j in T.Parallel(BK, BV):
                        dH_all[bx, hx, h_base + BK + i, v_base + j] = T.Cast(st_ts, Out_f32_sh[i, j])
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

                # Phase 6: Stage dVn -> dead dH0_sh (or Out_f32_sh) & -dVn -> dead QK_sh; TMA load W!
                for i, j in T.Parallel(BT, BV):
                    if state_matches_ts:
                        dH0_sh[i, j] = T.Cast(ts, Tmp_f[i, j])
                    else:
                        Out_f32_sh[i, j] = Tmp_f[i, j]
                    QK_sh[i, j] = T.Cast(ts, -Tmp_f[i, j])
                T.copy(W[bx, hx, t_base : t_base + BT, 0:BK], K0_sh)
                if is_dq128:
                    T.copy(W[bx, hx, t_base : t_base + BT, BK : 2 * BK], K1_sh)
                T.sync_threads()

                # Phase 7: Fire ALL 4 dH MMAs back-to-back, overlapped with dV_new_all store + dH decay!
                T.tcgen05_gemm(Q0_sh, V_sh, QK_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh0a[0])
                T.tcgen05_gemm(K0_sh, QK_sh, QK_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dh0b[0])
                if is_dq128:
                    T.tcgen05_gemm(Q1_sh, V_sh, dVn_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh1a[0])
                    T.tcgen05_gemm(K1_sh, QK_sh, dVn_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dh1b[0])

                if state_matches_ts:
                    for i, j in T.Parallel(BT, BV):
                        dV_new_all[bx, hx, t_base + i, v_base + j] = dH0_sh[i, j]
                else:
                    for i, j in T.Parallel(BT, BV):
                        dV_new_all[bx, hx, t_base + i, v_base + j] = T.Cast(ts, Out_f32_sh[i, j])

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

            # Epilogue: store dH0.
            if state_matches_ts:
                for i, j in T.Parallel(BK, BV):
                    dH0[bx, hx, i, v_base + j] = dH0_frag[i, j]
                if is_dq128:
                    for i, j in T.Parallel(BK, BV):
                        dH0[bx, hx, BK + i, v_base + j] = dH1_frag[i, j]
            else:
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
    state_dtype=None,
    threads: int = 128,
    num_qk_heads: int | None = None,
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
      ``dg_end_v`` sum out of ``(kb, vb)``, precomputes 1D ``exp2(g)`` once, and
      stages compact ``ts`` ``dQK_raw_out``/``dKK_out`` through dead ``A_sh`` simultaneously
      with ``F_s`` (2x less HBM traffic, -4 CTA barriers).

    Grid: ``T.Kernel(NC, H_v, B, threads=128)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    st_ts = _dtype_str(state_dtype) if state_dtype is not None else accum
    B, S, Hv, Dq, Dv = int(batch), int(seq_len), int(num_value_heads), int(qk_head_dim), int(v_head_dim)
    Hq = int(num_qk_heads) if num_qk_heads is not None else Hv
    ratio = Hv // Hq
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
    is_dv128 = Dv == 128
    s_aligned = (S % BT) == 0
    log2e = _LOG2E
    exp_cap_log2 = _EXP_CAP * _LOG2E

    @T.prim_func
    def gdr_chunk_bwd_intra_sm100_tmem(
        V: T.Tensor((B, S, Hv, Dv), ts),
        Beta: T.Tensor((B, S, Hv), ts),
        Q_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
        K_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
        G_cs: T.Tensor((B, Hv, S_pad), accum),
        T_mat: T.Tensor((B, Hv, S_pad, BT), ts),
        PrevH: T.Tensor((B, Hv, H_pad, Dv), st_ts),
        dH_all: T.Tensor((B, Hv, H_pad, Dv), st_ts),
        V_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
        dV_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
        dO: T.Tensor((B, S, Hv, Dv), ts),
        dV: T.Tensor((B, S, Hv, Dv), ts),
        dBeta_v: T.Tensor((B, Hv, S_pad), accum),
        dQK_raw_out: T.Tensor((B, Hv, S_pad, BT), ts),
        dKK_out: T.Tensor((B, Hv, S_pad, BT), ts),
        dK_beta_g_out: T.Tensor((B, Hv, S_pad, Dq), st_ts),
        dg_part1: T.Tensor((B, Hv, S_pad), accum),
    ):
        with T.Kernel(NC, Hv, B, threads=threads) as (cx, hx, bx):
            T.use_swizzle(panel_size=16)
            qh = hx // ratio
            t_base = cx * BT
            h_base = cx * Dq

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples):
            # 57 KiB (Dv=128 with resident Vn0_sh/Vn1_sh -> 3-4 CTAs/SM) / 41 KiB (Dv!=128 -> 4 CTAs/SM)
            F_s = T.alloc_shared((BT, BT), accum)
            T_sh = T.alloc_shared((BT, BT), ts)
            A_sh = T.alloc_shared((BT, BK), ts)
            B_sh = T.alloc_shared((BT, BK), ts)
            if is_dv128:
                Vn0_sh = T.alloc_shared((BT, BV), ts)
                Vn1_sh = T.alloc_shared((BT, BV), ts)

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

            # Only 2 (64, 64) fragments (64 regs/thr -> zero spilling!)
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
                T_sh[i, j] = T_mat[bx, hx, t_base + i, j]
            T.sync_threads()

            # 1. dQK_m = lower_incl(dO @ V_new^T), qk_raw = Q_hat @ K_hat^T -> dQK_raw & F_qk decay grad.
            if is_dv128:
                if s_aligned:
                    for i, j in T.Parallel(BT, BV):
                        A_sh[i, j] = dO[bx, t_base + i, hx, j]
                        Vn0_sh[i, j] = dO[bx, t_base + i, hx, BV + j]
                else:
                    for i, j in T.Parallel(BT, BV):
                        t = t_base + i
                        if t < S:
                            A_sh[i, j] = dO[bx, t, hx, j]
                            Vn0_sh[i, j] = dO[bx, t, hx, BV + j]
                        else:
                            A_sh[i, j] = T.Cast(ts, 0.0)
                            Vn0_sh[i, j] = T.Cast(ts, 0.0)
                for i, j in T.Parallel(BT, BV):
                    B_sh[i, j] = V_new_all[bx, hx, t_base + i, j]
                    Vn1_sh[i, j] = V_new_all[bx, hx, t_base + i, BV + j]
                T.sync_threads()
                T.tcgen05_gemm(A_sh, B_sh, Mat1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_m1[0])
                T.mbarrier_wait_parity(mbar_m1[0], p_m1)
                p_m1 = p_m1 ^ 1
                T.sync_threads()
                T.tcgen05_gemm(Vn0_sh, Vn1_sh, Mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_m1[0])
                T.mbarrier_wait_parity(mbar_m1[0], p_m1)
                p_m1 = p_m1 ^ 1
                T.sync_threads()
            else:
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
                        A_sh[i, d] = Q_hat[bx, qh, t_base + i, k_base + d]
                        B_sh[i, d] = K_hat[bx, qh, t_base + i, k_base + d]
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
                    A_sh[i, j] = T.Cast(ts, dqk_v)
                    F_s[i, j] = dqk_v * Aux_f[i, j]
                else:
                    A_sh[i, j] = T.Cast(ts, T.if_then_else(valid_pair, Mat1_f[i, j], 0.0))
            T.sync_threads()
            for i, j in T.Parallel(BT, BT):
                dQK_raw_out[bx, hx, t_base + i, j] = A_sh[i, j]
            if use_decay:
                for i, j in T.Parallel(BT, BT):
                    Mat1_f[i, j] = F_s[i, j] - F_s[j, i]
                T.reduce_sum(Mat1_f, row_f, dim=1, clear=True)
                for i in T.Parallel(BT):
                    dg_acc_f[i] = dg_acc_f[i] + row_f[i]
            T.sync_threads()

            # 2. Back-to-back dT = dVn @ V_beta^T (Mat1_tmem) + dV_beta = T^T @ dVn (Aux_tmem) -> dV, dBeta_v.
            # Stages V once into dead F_s (kills 2nd global V read!) and keeps dV_new resident in Vn0_sh/Vn1_sh
            # for Step 3 when Dv == 128 (kills all 4 redundant dV_new_all global reads!).
            if is_dv128:
                # vb = 0 -> load dV_new[:, 0:64] into resident Vn0_sh, V[:, 0:64] into F_s
                if s_aligned:
                    for i, j in T.Parallel(BT, BV):
                        vv = T.Cast(accum, V[bx, t_base + i, hx, j])
                        F_s[i, j] = vv
                        Vn0_sh[i, j] = T.Cast(ts, dV_new_all[bx, hx, t_base + i, j])
                        B_sh[i, j] = T.Cast(ts, vv * aux_s[1, i])
                else:
                    for i, j in T.Parallel(BT, BV):
                        t = t_base + i
                        vv = T.if_then_else(t < S, T.Cast(accum, V[bx, T.min(t, S - 1), hx, j]), 0.0)
                        F_s[i, j] = vv
                        Vn0_sh[i, j] = T.Cast(ts, dV_new_all[bx, hx, t_base + i, j])
                        B_sh[i, j] = T.Cast(ts, vv * aux_s[1, i])
                T.sync_threads()
                T.tcgen05_gemm(Vn0_sh, B_sh, Mat1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_m1[0])
                T.tcgen05_gemm(T_sh, Vn0_sh, Aux_tmem, transpose_A=True, clear_accum=True, mbar=mbar_aux[0])

                T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                p_aux = p_aux ^ 1
                T.mbarrier_wait_parity(mbar_m1[0], p_m1)
                p_m1 = p_m1 ^ 1
                T.sync_threads()
                T.copy(Aux_tmem, Aux_f)
                for i, j in T.Parallel(BT, BV):
                    Mat1_f[i, j] = Aux_f[i, j] * F_s[i, j]
                T.reduce_sum(Mat1_f, row_f, dim=1, clear=True)
                for i in T.Parallel(BT):
                    dbeta_acc_f[i] = dbeta_acc_f[i] + row_f[i]
                for i, j in T.Parallel(BT, BV):
                    B_sh[i, j] = T.Cast(ts, Aux_f[i, j] * aux_s[1, i])
                T.sync_threads()
                if s_aligned:
                    for i, j in T.Parallel(BT, BV):
                        dV[bx, t_base + i, hx, j] = B_sh[i, j]
                else:
                    for i, j in T.Parallel(BT, BV):
                        t = t_base + i
                        if t < S:
                            dV[bx, t, hx, j] = B_sh[i, j]
                T.sync_threads()

                # vb = 1 -> load dV_new[:, 64:128] into resident Vn1_sh, V[:, 64:128] into F_s
                if s_aligned:
                    for i, j in T.Parallel(BT, BV):
                        vv = T.Cast(accum, V[bx, t_base + i, hx, BV + j])
                        F_s[i, j] = vv
                        Vn1_sh[i, j] = T.Cast(ts, dV_new_all[bx, hx, t_base + i, BV + j])
                        B_sh[i, j] = T.Cast(ts, vv * aux_s[1, i])
                else:
                    for i, j in T.Parallel(BT, BV):
                        t = t_base + i
                        vv = T.if_then_else(t < S, T.Cast(accum, V[bx, T.min(t, S - 1), hx, BV + j]), 0.0)
                        F_s[i, j] = vv
                        Vn1_sh[i, j] = T.Cast(ts, dV_new_all[bx, hx, t_base + i, BV + j])
                        B_sh[i, j] = T.Cast(ts, vv * aux_s[1, i])
                T.sync_threads()
                T.tcgen05_gemm(Vn1_sh, B_sh, Mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_m1[0])
                T.tcgen05_gemm(T_sh, Vn1_sh, Aux_tmem, transpose_A=True, clear_accum=True, mbar=mbar_aux[0])

                T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                p_aux = p_aux ^ 1
                T.mbarrier_wait_parity(mbar_m1[0], p_m1)
                p_m1 = p_m1 ^ 1
                T.sync_threads()
                T.copy(Aux_tmem, Aux_f)
                for i, j in T.Parallel(BT, BV):
                    Mat1_f[i, j] = Aux_f[i, j] * F_s[i, j]
                T.reduce_sum(Mat1_f, row_f, dim=1, clear=True)
                for i in T.Parallel(BT):
                    dbeta_acc_f[i] = dbeta_acc_f[i] + row_f[i]
                for i, j in T.Parallel(BT, BV):
                    B_sh[i, j] = T.Cast(ts, Aux_f[i, j] * aux_s[1, i])
                T.sync_threads()
                if s_aligned:
                    for i, j in T.Parallel(BT, BV):
                        dV[bx, t_base + i, hx, BV + j] = B_sh[i, j]
                else:
                    for i, j in T.Parallel(BT, BV):
                        t = t_base + i
                        if t < S:
                            dV[bx, t, hx, BV + j] = B_sh[i, j]
                T.sync_threads()
            else:
                for vb in T.serial(Dv // BV):
                    v_base = vb * BV
                    if s_aligned:
                        for i, j in T.Parallel(BT, BV):
                            vv = T.Cast(accum, V[bx, t_base + i, hx, v_base + j])
                            F_s[i, j] = vv
                            A_sh[i, j] = T.Cast(ts, dV_new_all[bx, hx, t_base + i, v_base + j])
                            B_sh[i, j] = T.Cast(ts, vv * aux_s[1, i])
                    else:
                        for i, j in T.Parallel(BT, BV):
                            t = t_base + i
                            vv = T.if_then_else(t < S, T.Cast(accum, V[bx, T.min(t, S - 1), hx, v_base + j]), 0.0)
                            F_s[i, j] = vv
                            A_sh[i, j] = T.Cast(ts, dV_new_all[bx, hx, t_base + i, v_base + j])
                            B_sh[i, j] = T.Cast(ts, vv * aux_s[1, i])
                    T.sync_threads()
                    T.tcgen05_gemm(A_sh, B_sh, Mat1_tmem, transpose_B=True, clear_accum=(vb == 0), mbar=mbar_m1[0])
                    T.tcgen05_gemm(T_sh, A_sh, Aux_tmem, transpose_A=True, clear_accum=True, mbar=mbar_aux[0])

                    T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                    p_aux = p_aux ^ 1
                    T.mbarrier_wait_parity(mbar_m1[0], p_m1)
                    p_m1 = p_m1 ^ 1
                    T.sync_threads()
                    T.copy(Aux_tmem, Aux_f)
                    for i, j in T.Parallel(BT, BV):
                        Mat1_f[i, j] = Aux_f[i, j] * F_s[i, j]
                    T.reduce_sum(Mat1_f, row_f, dim=1, clear=True)
                    for i in T.Parallel(BT):
                        dbeta_acc_f[i] = dbeta_acc_f[i] + row_f[i]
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

            # 3. For each kb: dW = (-dVn) @ H^T, then back-to-back dT += dW @ K_beta_g^T + dK_beta_g = T^T @ dW.
            for kb in T.serial(Dq // BK):
                k_base = kb * BK
                if is_dv128:
                    # Load BOTH PrevH halves ONCE (negated for dW = dVn @ (-H)^T -> zero in-place Vn RMW!).
                    for d, j in T.Parallel(BK, BV):
                        hv0 = T.Cast(accum, PrevH[bx, hx, h_base + k_base + d, j])
                        hv1 = T.Cast(accum, PrevH[bx, hx, h_base + k_base + d, BV + j])
                        B_sh[d, j] = T.Cast(ts, -hv0)
                        A_sh[d, j] = T.Cast(ts, -hv1)
                        if use_decay:
                            Mat1_f[d, j] = hv0 * T.Cast(accum, dH_all[bx, hx, h_base + k_base + d, j]) + hv1 * T.Cast(
                                accum, dH_all[bx, hx, h_base + k_base + d, BV + j]
                            )
                    T.sync_threads()
                    T.tcgen05_gemm(Vn0_sh, B_sh, Aux_tmem, transpose_B=True, clear_accum=True, mbar=mbar_aux[0])
                    T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                    p_aux = p_aux ^ 1
                    T.sync_threads()
                    if use_decay:
                        T.reduce_sum(Mat1_f, row_f, dim=1, clear=True)
                        for d in T.Parallel(BK):
                            h_acc_f[d] = h_acc_f[d] + row_f[d]
                    T.tcgen05_gemm(Vn1_sh, A_sh, Aux_tmem, transpose_B=True, clear_accum=False, mbar=mbar_aux[0])
                    T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                    p_aux = p_aux ^ 1
                    T.sync_threads()
                else:
                    for vb in T.serial(Dv // BV):
                        v_base = vb * BV
                        for i, j in T.Parallel(BT, BV):
                            A_sh[i, j] = T.Cast(ts, -T.Cast(accum, dV_new_all[bx, hx, t_base + i, v_base + j]))
                        for d, j in T.Parallel(BK, BV):
                            hv = T.Cast(accum, PrevH[bx, hx, h_base + k_base + d, v_base + j])
                            B_sh[d, j] = T.Cast(ts, hv)
                            if use_decay:
                                Mat1_f[d, j] = hv * T.Cast(accum, dH_all[bx, hx, h_base + k_base + d, v_base + j])
                        T.sync_threads()
                        T.tcgen05_gemm(A_sh, B_sh, Aux_tmem, transpose_B=True, clear_accum=(vb == 0), mbar=mbar_aux[0])
                        T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                        p_aux = p_aux ^ 1
                        T.sync_threads()
                        if use_decay:
                            T.reduce_sum(Mat1_f, row_f, dim=1, clear=True)
                            for d in T.Parallel(BK):
                                h_acc_f[d] = h_acc_f[d] + row_f[d]

                T.copy(Aux_tmem, Aux_f)
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    A_sh[i, d] = T.Cast(ts, Aux_f[i, d])
                    kv = T.Cast(accum, K_hat[bx, qh, t_base + i, k_base + d])
                    B_sh[i, d] = T.Cast(ts, kv * aux_s[1, i] * aux_s[2, i])
                T.sync_threads()

                T.tcgen05_gemm(A_sh, B_sh, Mat1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_m1[0])
                T.tcgen05_gemm(T_sh, A_sh, Aux_tmem, transpose_A=True, clear_accum=True, mbar=mbar_aux[0])

                T.mbarrier_wait_parity(mbar_aux[0], p_aux)
                p_aux = p_aux ^ 1
                T.mbarrier_wait_parity(mbar_m1[0], p_m1)
                p_m1 = p_m1 ^ 1
                T.sync_threads()
                T.copy(Aux_tmem, Aux_f)
                for i, d in T.Parallel(BT, BK):
                    F_s[i, d] = Aux_f[i, d]
                T.sync_threads()
                for i, d in T.Parallel(BT, BK):
                    dK_beta_g_out[bx, hx, t_base + i, k_base + d] = T.Cast(st_ts, F_s[i, d])
                if use_decay:
                    # Reuse resident B_sh (= K_hat * beta * exp(g)) instead of re-reading K_hat from HBM!
                    for i, d in T.Parallel(BT, BK):
                        Mat1_f[i, d] = Aux_f[i, d] * T.Cast(accum, B_sh[i, d])
                    T.reduce_sum(Mat1_f, row_f, dim=1, clear=True)
                    for i in T.Parallel(BT):
                        dg_acc_f[i] = dg_acc_f[i] + row_f[i]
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
                        kv = K_hat[bx, qh, t_base + i, k_base + d]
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
                    A_sh[i, j] = T.Cast(ts, dkk_v)
                    F_s[i, j] = dkk_v * Aux_f[i, j]
                else:
                    A_sh[i, j] = T.Cast(ts, T.if_then_else(valid_pair, Mat1_f[i, j], 0.0))
            T.sync_threads()
            for i, j in T.Parallel(BT, BT):
                dKK_out[bx, hx, t_base + i, j] = A_sh[i, j]

            if use_decay:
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
    state_dtype=None,
    threads: int = 128,
    num_qk_heads: int | None = None,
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
    st_ts = _dtype_str(state_dtype) if state_dtype is not None else accum
    B, S, Hv, Dq, Dv = int(batch), int(seq_len), int(num_value_heads), int(qk_head_dim), int(v_head_dim)
    Hq = int(num_qk_heads) if num_qk_heads is not None else Hv
    ratio = Hv // Hq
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
        Q_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
        K_hat: T.Tensor((B, Hq, S_pad, Dq), ts),
        Q_inv: T.Tensor((B, Hq, S_pad), accum),
        K_inv: T.Tensor((B, Hq, S_pad), accum),
        G_cs: T.Tensor((B, Hv, S_pad), accum),
        PrevH: T.Tensor((B, Hv, H_pad, Dv), st_ts),
        dH_all: T.Tensor((B, Hv, H_pad, Dv), st_ts),
        V_new_all: T.Tensor((B, Hv, S_pad, Dv), ts),
        dO: T.Tensor((B, S, Hv, Dv), ts),
        dBeta_v: T.Tensor((B, Hv, S_pad), accum),
        dQK_raw: T.Tensor((B, Hv, S_pad, BT), ts),
        dKK: T.Tensor((B, Hv, S_pad, BT), ts),
        dK_beta_g: T.Tensor((B, Hv, S_pad, Dq), st_ts),
        dg_part1: T.Tensor((B, Hv, S_pad), accum),
        dQ_out: T.Tensor((B, S, Hv, Dq), ts),
        dK_out: T.Tensor((B, S, Hv, Dq), ts),
        dBeta_out: T.Tensor((B, S, Hv), ts),
        dDecay_out: T.Tensor((B, S, Hv), ts),
    ):
        with T.Kernel(NC, Hv, B, threads=threads) as (cx, hx, bx):
            T.use_swizzle(panel_size=16)
            qh = hx // ratio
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
                aux_s[4, i] = Q_inv[bx, qh, t_base + i]
                aux_s[5, i] = K_inv[bx, qh, t_base + i]
            for i, j in T.Parallel(BT, BT):
                dQK_sh[i, j] = dQK_raw[bx, hx, t_base + i, j]
                dKK_sh[i, j] = dKK[bx, hx, t_base + i, j]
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
                    K_sh[i, d] = K_hat[bx, qh, t_base + i, k_base + d]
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
                    A_sh[i, d] = Q_hat[bx, qh, t_base + i, k_base + d]
                T.mbarrier_wait_parity(mbar_1[0], p_1)
                p_1 = p_1 ^ 1
                T.mbarrier_wait_parity(mbar_2[0], p_2)
                p_2 = p_2 ^ 1
                T.sync_threads()

                if num_vb > 1:
                    for vb_rest in T.serial(num_vb - 1):
                        v_base = (vb_rest + 1) * BV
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
                        T.sync_threads()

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
                        qn = T.Cast(accum, Q_hat[bx, qh, t_base + i, d]) * inv_scale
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
                    K_sh[i, d] = K_hat[bx, qh, t_base + i, k_base + d]
                for i, j in T.Parallel(BT, BV):
                    V_sh[i, j] = V_new_all[bx, hx, t_base + i, j]
                for d, j in T.Parallel(BK, BV):
                    H_sh[d, j] = T.Cast(ts, dH_all[bx, hx, h_base + k_base + d, j])
                T.sync_threads()

                T.tcgen05_gemm(V_sh, H_sh, Acc1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_1[0])
                T.tcgen05_gemm(dKK_sh, K_sh, Acc2_tmem, clear_accum=True, mbar=mbar_2[0])
                for i, d in T.Parallel(BT, BK):
                    A_sh[i, d] = Q_hat[bx, qh, t_base + i, k_base + d]
                T.mbarrier_wait_parity(mbar_2[0], p_2)
                p_2 = p_2 ^ 1
                T.copy(Acc2_tmem, dKb_f)
                T.mbarrier_wait_parity(mbar_1[0], p_1)
                p_1 = p_1 ^ 1
                T.sync_threads()

                if num_vb > 1:
                    # Pair Acc1 (vb=1) + Acc2 (dQK^T @ Q_hat), wait both cleanly, then dKK^T @ (beta * K_sh)!
                    for i, j in T.Parallel(BT, BV):
                        V_sh[i, j] = V_new_all[bx, hx, t_base + i, BV + j]
                    for d, j in T.Parallel(BK, BV):
                        H_sh[d, j] = T.Cast(ts, dH_all[bx, hx, h_base + k_base + d, BV + j])
                    T.sync_threads()
                    T.tcgen05_gemm(V_sh, H_sh, Acc1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_1[0])
                    T.tcgen05_gemm(dQK_sh, A_sh, Acc2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_2[0])
                    T.mbarrier_wait_parity(mbar_1[0], p_1)
                    p_1 = p_1 ^ 1
                    T.mbarrier_wait_parity(mbar_2[0], p_2)
                    p_2 = p_2 ^ 1
                    T.sync_threads()

                    # Scale resident K_sh by beta -> A_sh (zero global K_hat reload!).
                    for i, d in T.Parallel(BT, BK):
                        A_sh[i, d] = T.Cast(ts, T.Cast(accum, K_sh[i, d]) * aux_s[3, i])
                    T.sync_threads()
                    T.tcgen05_gemm(dKK_sh, A_sh, Acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_2[0])
                    T.mbarrier_wait_parity(mbar_2[0], p_2)
                    p_2 = p_2 ^ 1
                    T.sync_threads()

                    if num_vb > 2:
                        for vb_rest in T.serial(num_vb - 2):
                            v_base = (vb_rest + 2) * BV
                            for i, j in T.Parallel(BT, BV):
                                V_sh[i, j] = V_new_all[bx, hx, t_base + i, v_base + j]
                            for d, j in T.Parallel(BK, BV):
                                H_sh[d, j] = T.Cast(ts, dH_all[bx, hx, h_base + k_base + d, v_base + j])
                            T.sync_threads()
                            T.tcgen05_gemm(V_sh, H_sh, Acc1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_1[0])
                            T.mbarrier_wait_parity(mbar_1[0], p_1)
                            p_1 = p_1 ^ 1
                            T.sync_threads()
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
                    dk_beta_val = T.Cast(accum, dK_beta_g[bx, hx, t_base + i, k_base + d]) * aux_s[1, i] + dKb_f[i, d]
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
                        kn = T.Cast(accum, K_hat[bx, qh, t_base + i, d])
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
                # Ping-pong Hillis-Steele suffix sum in aux_s[4, 5] (zero RMW, B300-proven).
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


def make_chunk_bwd_fused_128_sm100_tmem_prim_func(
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
    state_dtype=None,
    threads: int = 128,
    num_qk_heads: int | None = None,
):
    """Blackwell SM100 64-row TMEM + ``tcgen05`` Fused Backward (B2a + B2b) for ``Dq=Dv=128``.

    Wave-10 v6 non-transposed ``threads=128`` architecture (guaranteed **2 CTAs/SM** on B300):
    * Uniform 64-row TMEM (4 x ``(64, 64)`` = 256 cols -> 2 CTAs/SM), 99 KiB 1024B-aligned
      SMEM (15 KiB headroom below 114 KiB -> 2 CTAs/SM), and 4 FP32 fragments (128 regs/thr
      << 255 regs/thr ceiling -> zero ``.local`` spills!).
    * Eliminates ALL 10 skewed ``((d % 64) + i) % 64`` SMEM transposes (and 16 KiB ``Scr_sh``),
      ALL 7 half-empty 64-row zero-padded ``128x64`` MMAs, and ALL 15 serial blocking TMA load
      stalls (replaced with parallel 128-bit ``T.Parallel`` load waves).
    * Dedicated per-TMEM mbarriers, pure ``tcgen05_gemm .. mbarrier_wait_parity`` windows,
      clean coalesced GMEM->SMEM loads (zero mixed GMEM+fragment loops), and 2-sync 4x16
      disjoint segmented reverse suffix sum for ``dDecay``.

    Grid: ``T.Kernel(NC, H_v, B, threads=128)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    st_ts = _dtype_str(state_dtype) if state_dtype is not None else accum
    B, S, Hv, Dq, Dv = int(batch), int(seq_len), int(num_value_heads), int(qk_head_dim), int(v_head_dim)
    Hq = int(num_qk_heads) if num_qk_heads is not None else Hv
    ratio = Hv // Hq
    BT = int(block_t)
    if Dq != 128 or Dv != 128 or BT != 64:
        raise ValueError(
            f"gdr_chunk_bwd_fused_128_sm100_tmem requires Dq=128, Dv=128, BT=64; got Dq={Dq}, Dv={Dv}, BT={BT}"
        )
    _validate_sm100_tmem_gdr_args(
        ts=ts,
        block_t=BT,
        qk_head_dim=Dq,
        v_head_dim=Dv,
        kernel_name="gdr_chunk_bwd_fused_128_sm100_tmem",
    )
    NC = (S + BT - 1) // BT
    S_pad = NC * BT
    H_pad = NC * Dq
    scale = float(softmax_scale)
    inv_scale = 1.0 / scale
    s_aligned = (S % BT) == 0
    need_dot_q = use_decay or use_qk_l2norm
    need_dot_k = use_decay or use_qk_l2norm
    log2e = _LOG2E
    exp_cap_log2 = _EXP_CAP * _LOG2E

    @T.prim_func
    def gdr_chunk_bwd_fused_128_sm100_tmem(
        V: T.Tensor((B, S, Hv, 128), ts),
        Beta: T.Tensor((B, S, Hv), ts),
        Q_hat: T.Tensor((B, Hq, S_pad, 128), ts),
        K_hat: T.Tensor((B, Hq, S_pad, 128), ts),
        Q_inv: T.Tensor((B, Hq, S_pad), accum),
        K_inv: T.Tensor((B, Hq, S_pad), accum),
        G_cs: T.Tensor((B, Hv, S_pad), accum),
        T_mat: T.Tensor((B, Hv, S_pad, 64), ts),
        PrevH: T.Tensor((B, Hv, H_pad, 128), st_ts),
        dH_all: T.Tensor((B, Hv, H_pad, 128), st_ts),
        V_new_all: T.Tensor((B, Hv, S_pad, 128), ts),
        dV_new_all: T.Tensor((B, Hv, S_pad, 128), ts),
        dO: T.Tensor((B, S, Hv, 128), ts),
        dQ_out: T.Tensor((B, S, Hv, 128), ts),
        dK_out: T.Tensor((B, S, Hv, 128), ts),
        dV_out: T.Tensor((B, S, Hv, 128), ts),
        dBeta_out: T.Tensor((B, S, Hv), ts),
        dDecay_out: T.Tensor((B, S, Hv), ts),
    ):
        with T.Kernel(NC, Hv, B, threads=threads) as (cx, hx, bx):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            qh = hx // ratio
            t_base = cx * 64
            h_base = cx * 128

            # 2D SMEM tiles allocated FIRST (all exact 1024B multiples; 99 KiB <= 114 KiB -> 2 CTAs/SM!).
            Q0_sh = T.alloc_shared((64, 64), ts)
            Q1_sh = T.alloc_shared((64, 64), ts)
            K0_sh = T.alloc_shared((64, 64), ts)
            K1_sh = T.alloc_shared((64, 64), ts)
            T_sh = T.alloc_shared((64, 64), ts)
            C_sh = T.alloc_shared((64, 64), ts)
            X0_sh = T.alloc_shared((64, 64), ts)
            X1_sh = T.alloc_shared((64, 64), ts)
            Y0_sh = T.alloc_shared((64, 64), ts)
            Y1_sh = T.alloc_shared((64, 64), ts)
            Z0_sh = T.alloc_shared((64, 64), ts)
            Z1_sh = T.alloc_shared((64, 64), ts)

            # Packed 1D aux LAST (3 KiB):
            # [0]=g_log2 (later dg_in), [1]=eg, [2]=ed (later dg_seg_scan), [3]=beta,
            # [4]=q_inv, [5]=k_inv, [6]=e_pos (later pk0), [7]=e_neg (later pk1 / dg_seg_sums),
            # [8]=dot_q, [9]=dot_k, [10]=dbeta_v, [11]=scratch / pk
            aux_s = T.alloc_shared((12, 64), accum)

            # Uniform 64-row Blackwell TMEM accumulators (4 x 64 = 256 cols -> 2 CTAs/SM)
            # Dedicated per-TMEM mbarriers (8 x 8B = 64B SMEM, zero cross-TMEM mbarrier sharing!).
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

            # 3 TMEM-drain fragments + 1 pure reduction fragment (128 regs/thr << 255 ceiling -> zero spills!).
            F0 = T.alloc_fragment((64, 64), accum)
            F1 = T.alloc_fragment((64, 64), accum)
            F2 = T.alloc_fragment((64, 64), accum)
            Red_f = T.alloc_fragment((64, 64), accum)
            row_f = T.alloc_fragment((64,), accum)
            if use_decay:
                g_min_v = T.alloc_var(accum)
                g_max_v = T.alloc_var(accum)
                g_mid_v = T.alloc_var(accum)
                span_v = T.alloc_var(accum)
                dg_state_v = T.alloc_var(accum)
                dg_end_pkd_v = T.alloc_var(accum)
                rev_acc = T.alloc_var(accum)
                dg_state_v = 0.0
                dg_end_pkd_v = 0.0

            # 0. Prologue: ALL initial HBM loads issued in parallel (128-bit vectorized LDGs, 1 sync!).
            #    Prefetch C_sh here (dH_all[0:64, 0:64] when use_decay, dO[:, 0:64] otherwise) so ALL 12
            #    2D SMEM tiles become live BEFORE Wave 1's T.reduce_sum (which allocates a 512B shared
            #    reduction workspace on threads=128). Otherwise MergeSharedMemoryAllocations places C_sh
            #    at offset = 512 (mod 1024), causing Blackwell tcgen05 SWIZZLE_128B to XOR bit 6 (64B =
            #    32 bf16 cols) on every row of C_sh!
            if tid < 64:
                t = t_base + tid
                aux_s[3, tid] = T.if_then_else(t < S, T.Cast(accum, Beta[bx, T.min(t, S - 1), hx]), 0.0)
                if use_decay:
                    aux_s[0, tid] = G_cs[bx, hx, t_base + tid] * log2e
                else:
                    aux_s[0, tid] = 0.0
                aux_s[4, tid] = Q_inv[bx, qh, t_base + tid]
                aux_s[5, tid] = K_inv[bx, qh, t_base + tid]
            for i, d in T.Parallel(64, 64):
                T_sh[i, d] = T_mat[bx, hx, t_base + i, d]
                X0_sh[i, d] = dV_new_all[bx, hx, t_base + i, d]
                X1_sh[i, d] = dV_new_all[bx, hx, t_base + i, 64 + d]
                Q0_sh[i, d] = Q_hat[bx, qh, t_base + i, d]
                Q1_sh[i, d] = Q_hat[bx, qh, t_base + i, 64 + d]
                K0_sh[i, d] = K_hat[bx, qh, t_base + i, d]
                K1_sh[i, d] = K_hat[bx, qh, t_base + i, 64 + d]
            if use_decay:
                for i, d in T.Parallel(64, 64):
                    C_sh[i, d] = T.Cast(ts, dH_all[bx, hx, h_base + i, d])
            else:
                if s_aligned:
                    for i, d in T.Parallel(64, 64):
                        C_sh[i, d] = dO[bx, t_base + i, hx, d]
                else:
                    for i, d in T.Parallel(64, 64):
                        t = t_base + i
                        C_sh[i, d] = T.if_then_else(t < S, dO[bx, T.min(t, S - 1), hx, d], T.Cast(ts, 0.0))
            if s_aligned:
                for i, d in T.Parallel(64, 64):
                    Y0_sh[i, d] = V[bx, t_base + i, hx, d]
                    Y1_sh[i, d] = V[bx, t_base + i, hx, 64 + d]
            else:
                for i, d in T.Parallel(64, 64):
                    t = t_base + i
                    in_b = t < S
                    Y0_sh[i, d] = T.if_then_else(in_b, V[bx, T.min(t, S - 1), hx, d], T.Cast(ts, 0.0))
                    Y1_sh[i, d] = T.if_then_else(in_b, V[bx, T.min(t, S - 1), hx, 64 + d], T.Cast(ts, 0.0))
            T.sync_threads()

            # 1A. Precompute 1D decay factors into aux_s + Wave 1: dV_beta = T_sh^T @ dV_new -> T0, T1!
            if use_decay:
                g_min_v = aux_s[0, 0]
                g_max_v = aux_s[0, 0]
                for gi in T.serial(64):
                    gv = aux_s[0, gi]
                    g_min_v = T.min(g_min_v, gv)
                    g_max_v = T.max(g_max_v, gv)
                span_v = g_max_v - g_min_v
                g_mid_v = 0.5 * (g_min_v + g_max_v)
                if tid < 64:
                    aux_s[1, tid] = T.exp2(T.min(aux_s[0, tid], exp_cap_log2))
                    aux_s[2, tid] = T.exp2(T.min(aux_s[0, 63] - aux_s[0, tid], exp_cap_log2))
                    aux_s[6, tid] = T.exp2(T.max(T.min(aux_s[0, tid] - g_mid_v, 115.0), -115.0))
                    aux_s[7, tid] = T.exp2(T.max(T.min(g_mid_v - aux_s[0, tid], 115.0), -115.0))
            else:
                if tid < 64:
                    aux_s[1, tid] = 1.0
                    aux_s[2, tid] = 1.0
                    aux_s[6, tid] = 1.0
                    aux_s[7, tid] = 1.0
            T.tcgen05_gemm(T_sh, X0_sh, T0_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t0a[0])
            T.tcgen05_gemm(T_sh, X1_sh, T1_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t1a[0])
            T.mbarrier_wait_parity(mbar_t0a[0], p_t0a)
            p_t0a = p_t0a ^ 1
            T.mbarrier_wait_parity(mbar_t1a[0], p_t1a)
            p_t1a = p_t1a ^ 1
            T.sync_threads()
            T.copy(T0_tmem, F0)
            T.copy(T1_tmem, F1)

            # Direct in-register dBeta_v + dV_out + stage V_beta via F0/F1 (ZERO SMEM RMW on Y0_sh/Y1_sh!).
            for i, d in T.Parallel(64, 64):
                v0 = T.Cast(accum, Y0_sh[i, d])
                v1 = T.Cast(accum, Y1_sh[i, d])
                bi = aux_s[3, i]
                Red_f[i, d] = F0[i, d] * v0 + F1[i, d] * v1
                Z0_sh[i, d] = T.Cast(ts, F0[i, d] * bi)
                Z1_sh[i, d] = T.Cast(ts, F1[i, d] * bi)
                F0[i, d] = v0 * bi
                F1[i, d] = v1 * bi
            T.reduce_sum(Red_f, row_f, dim=1, clear=True)
            for i in T.Parallel(64):
                aux_s[10, i] = row_f[i]
            T.sync_threads()
            for i, d in T.Parallel(64, 64):
                Y0_sh[i, d] = T.Cast(ts, F0[i, d])
                Y1_sh[i, d] = T.Cast(ts, F1[i, d])
            T.sync_threads()

            # Store dV_out cleanly OUTSIDE tcgen05..mbar_wait, then Wave 2: dT_v = dV_new @ V_beta^T -> T3_tmem!
            if s_aligned:
                T.copy(Z0_sh, dV_out[bx, t_base : t_base + 64, hx, 0:64])
                T.copy(Z1_sh, dV_out[bx, t_base : t_base + 64, hx, 64:128])
            else:
                for i, d in T.Parallel(64, 64):
                    t = t_base + i
                    if t < S:
                        dV_out[bx, t, hx, d] = Z0_sh[i, d]
                        dV_out[bx, t, hx, 64 + d] = Z1_sh[i, d]
            T.tcgen05_gemm(X0_sh, Y0_sh, T3_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t3a[0])
            T.tcgen05_gemm(X1_sh, Y1_sh, T3_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t3b[0])
            T.mbarrier_wait_parity(mbar_t3a[0], p_t3a)
            p_t3a = p_t3a ^ 1
            T.mbarrier_wait_parity(mbar_t3b[0], p_t3b)
            p_t3b = p_t3b ^ 1
            T.sync_threads()
            T.copy(T3_tmem, F2)

            # 1B. Load PrevH[0:64] -> Z0/Z1 and dO -> Y0/Y1 (C_sh already holds prefetched dH_all[0:64, 0:64]
            #     when use_decay, or dO[:, 0:64] when not use_decay).
            for i, d in T.Parallel(64, 64):
                Z0_sh[i, d] = T.Cast(ts, PrevH[bx, hx, h_base + i, d])
                Z1_sh[i, d] = T.Cast(ts, PrevH[bx, hx, h_base + i, 64 + d])
            if use_decay:
                if s_aligned:
                    for i, d in T.Parallel(64, 64):
                        Y0_sh[i, d] = dO[bx, t_base + i, hx, d]
                        Y1_sh[i, d] = dO[bx, t_base + i, hx, 64 + d]
                else:
                    for i, d in T.Parallel(64, 64):
                        t = t_base + i
                        in_b = t < S
                        Y0_sh[i, d] = T.if_then_else(in_b, dO[bx, T.min(t, S - 1), hx, d], T.Cast(ts, 0.0))
                        Y1_sh[i, d] = T.if_then_else(in_b, dO[bx, T.min(t, S - 1), hx, 64 + d], T.Cast(ts, 0.0))
            else:
                for i, d in T.Parallel(64, 64):
                    Y0_sh[i, d] = C_sh[i, d]
                if s_aligned:
                    for i, d in T.Parallel(64, 64):
                        Y1_sh[i, d] = dO[bx, t_base + i, hx, 64 + d]
                else:
                    for i, d in T.Parallel(64, 64):
                        t = t_base + i
                        Y1_sh[i, d] = T.if_then_else(t < S, dO[bx, T.min(t, S - 1), hx, 64 + d], T.Cast(ts, 0.0))
            T.sync_threads()

            # Wave 3 (PrevH[0:64]): 4 back-to-back MMAs -> T0=dQ_inter0, T2=-dW0 (pure MMA..wait window!).
            T.tcgen05_gemm(Y0_sh, Z0_sh, T0_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t0a[0])
            T.tcgen05_gemm(Y1_sh, Z1_sh, T0_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t0b[0])
            T.tcgen05_gemm(X0_sh, Z0_sh, T2_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t2a[0])
            T.tcgen05_gemm(X1_sh, Z1_sh, T2_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t2b[0])
            T.mbarrier_wait_parity(mbar_t0a[0], p_t0a)
            p_t0a = p_t0a ^ 1
            T.mbarrier_wait_parity(mbar_t0b[0], p_t0b)
            p_t0b = p_t0b ^ 1
            T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
            p_t2a = p_t2a ^ 1
            T.mbarrier_wait_parity(mbar_t2b[0], p_t2b)
            p_t2b = p_t2b ^ 1
            T.sync_threads()

            if use_decay:
                for d, j in T.Parallel(64, 64):
                    Red_f[d, j] = T.Cast(accum, Z0_sh[d, j]) * T.Cast(accum, C_sh[d, j])
                T.sync_threads()
                for d, j in T.Parallel(64, 64):
                    C_sh[d, j] = T.Cast(ts, dH_all[bx, hx, h_base + d, 64 + j])
                T.sync_threads()
                for d, j in T.Parallel(64, 64):
                    Red_f[d, j] = Red_f[d, j] + T.Cast(accum, Z1_sh[d, j]) * T.Cast(accum, C_sh[d, j])
                T.sync_threads()

            for i, d in T.Parallel(64, 64):
                Z0_sh[i, d] = T.Cast(ts, PrevH[bx, hx, h_base + 64 + i, d])
                Z1_sh[i, d] = T.Cast(ts, PrevH[bx, hx, h_base + 64 + i, 64 + d])
            if use_decay:
                for i, d in T.Parallel(64, 64):
                    C_sh[i, d] = T.Cast(ts, dH_all[bx, hx, h_base + 64 + i, d])
            T.sync_threads()

            # Wave 4 (PrevH[64:128]): 4 back-to-back MMAs -> T1=dQ_inter1, T3=-dW1 (pure MMA..wait window!).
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

            if use_decay:
                for d, j in T.Parallel(64, 64):
                    Red_f[d, j] = Red_f[d, j] + T.Cast(accum, Z0_sh[d, j]) * T.Cast(accum, C_sh[d, j])
                T.sync_threads()
                for d, j in T.Parallel(64, 64):
                    C_sh[d, j] = T.Cast(ts, dH_all[bx, hx, h_base + 64 + d, 64 + j])
                T.sync_threads()
                for d, j in T.Parallel(64, 64):
                    Red_f[d, j] = Red_f[d, j] + T.Cast(accum, Z1_sh[d, j]) * T.Cast(accum, C_sh[d, j])
                T.reduce_sum(Red_f, row_f, dim=1, clear=True)
                for d in T.Parallel(64):
                    aux_s[11, d] = row_f[d]
                T.sync_threads()
                for gi in T.serial(64):
                    dg_state_v = dg_state_v + aux_s[11, gi]

            # Drain dW = -(T2, T3) -> X0/X1; separate coalesced V_new -> Z0/Z1 (zero mixed GMEM+FRAG!).
            T.copy(T2_tmem, F0)
            T.copy(T3_tmem, F1)
            for i, d in T.Parallel(64, 64):
                X0_sh[i, d] = T.Cast(ts, -F0[i, d])
                X1_sh[i, d] = T.Cast(ts, -F1[i, d])
            for i, d in T.Parallel(64, 64):
                Z0_sh[i, d] = V_new_all[bx, hx, t_base + i, d]
                Z1_sh[i, d] = V_new_all[bx, hx, t_base + i, 64 + d]
            T.sync_threads()

            # Wave 5: dQK_raw = dO @ V_new^T -> T2_tmem; mask -> C_sh (dQK_m); stage K_beta_eg -> dead Y0_sh/Y1_sh!
            T.tcgen05_gemm(Y0_sh, Z0_sh, T2_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t2a[0])
            T.tcgen05_gemm(Y1_sh, Z1_sh, T2_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t2b[0])
            T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
            p_t2a = p_t2a ^ 1
            T.mbarrier_wait_parity(mbar_t2b[0], p_t2b)
            p_t2b = p_t2b ^ 1
            T.sync_threads()
            T.copy(T2_tmem, F0)

            if use_decay:
                if span_v <= 100.0:
                    for i, j in T.Parallel(64, 64):
                        C_sh[i, j] = T.Cast(ts, T.if_then_else(i >= j, F0[i, j] * (aux_s[6, i] * aux_s[7, j]), 0.0))
                else:
                    for i, j in T.Parallel(64, 64):
                        valid_pair = i >= j
                        diff_l2 = T.if_then_else(valid_pair, T.min(aux_s[0, i] - aux_s[0, j], exp_cap_log2), -115.0)
                        C_sh[i, j] = T.Cast(ts, T.if_then_else(valid_pair, F0[i, j] * T.exp2(diff_l2), 0.0))
            else:
                for i, j in T.Parallel(64, 64):
                    C_sh[i, j] = T.Cast(ts, T.if_then_else(i >= j, F0[i, j], 0.0))
            for i, d in T.Parallel(64, 64):
                be = aux_s[3, i] * aux_s[1, i]
                Y0_sh[i, d] = T.Cast(ts, T.Cast(accum, K0_sh[i, d]) * be)
                Y1_sh[i, d] = T.Cast(ts, T.Cast(accum, K1_sh[i, d]) * be)
            T.sync_threads()

            # 2 & 3A. Wave 6: dT_w = dW @ K_beta_eg^T -> T2_tmem; fuse dT = dT_w + dT_v -> Y0_sh (frees F2!).
            T.tcgen05_gemm(X0_sh, Y0_sh, T2_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t2a[0])
            T.tcgen05_gemm(X1_sh, Y1_sh, T2_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t2b[0])
            T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
            p_t2a = p_t2a ^ 1
            T.mbarrier_wait_parity(mbar_t2b[0], p_t2b)
            p_t2b = p_t2b ^ 1
            T.sync_threads()
            T.copy(T2_tmem, F0)
            for i, j in T.Parallel(64, 64):
                Y0_sh[i, j] = T.Cast(ts, F0[i, j] + F2[i, j])
            T.sync_threads()

            # Wave 7: T^T @ dT -> T2_tmem BACK-TO-BACK with dQ_intra0 = dQK_m @ K0 -> T3_tmem!
            T.tcgen05_gemm(T_sh, Y0_sh, T2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t2a[0])
            T.tcgen05_gemm(C_sh, K0_sh, T3_tmem, clear_accum=True, mbar=mbar_t3a[0])
            T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
            p_t2a = p_t2a ^ 1
            T.mbarrier_wait_parity(mbar_t3a[0], p_t3a)
            p_t3a = p_t3a ^ 1
            T.sync_threads()
            T.copy(T2_tmem, F2)
            T.copy(T0_tmem, F0)
            T.copy(T3_tmem, F1)
            for i, d in T.Parallel(64, 64):
                F0[i, d] = F0[i, d] * aux_s[1, i] + F1[i, d]
                Y0_sh[i, d] = T.Cast(ts, -F2[i, d])
            T.sync_threads()

            # Wave 8: dA = (-T^T @ dT) @ T^T -> T2_tmem BACK-TO-BACK with dQ_intra1 = dQK_m @ K1 -> T3_tmem!
            T.tcgen05_gemm(Y0_sh, T_sh, T2_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t2a[0])
            T.tcgen05_gemm(C_sh, K1_sh, T3_tmem, clear_accum=True, mbar=mbar_t3a[0])
            T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
            p_t2a = p_t2a ^ 1
            T.mbarrier_wait_parity(mbar_t3a[0], p_t3a)
            p_t3a = p_t3a ^ 1
            T.sync_threads()
            T.copy(T2_tmem, F2)
            if use_decay:
                if span_v <= 100.0:
                    for i, j in T.Parallel(64, 64):
                        Y0_sh[i, j] = T.Cast(ts, T.if_then_else(i > j, F2[i, j] * (aux_s[6, i] * aux_s[7, j]), 0.0))
                else:
                    for i, j in T.Parallel(64, 64):
                        valid_pair = i > j
                        diff_l2 = T.if_then_else(valid_pair, T.min(aux_s[0, i] - aux_s[0, j], exp_cap_log2), -115.0)
                        Y0_sh[i, j] = T.Cast(ts, T.if_then_else(valid_pair, F2[i, j] * T.exp2(diff_l2), 0.0))
            else:
                for i, j in T.Parallel(64, 64):
                    Y0_sh[i, j] = T.Cast(ts, T.if_then_else(i > j, F2[i, j], 0.0))
            T.copy(T1_tmem, F1)
            T.copy(T3_tmem, F2)
            for i, d in T.Parallel(64, 64):
                F1[i, d] = F1[i, d] * aux_s[1, i] + F2[i, d]
            if need_dot_q:
                for i, d in T.Parallel(64, 64):
                    Red_f[i, d] = F0[i, d] * T.Cast(accum, Q0_sh[i, d]) + F1[i, d] * T.Cast(accum, Q1_sh[i, d])
                T.reduce_sum(Red_f, row_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    aux_s[8, i] = row_f[i]
            T.sync_threads()

            # Wave 9: dK_beta_g = T_sh^T @ dW -> T2, T3 (pure MMA..wait window!).
            T.tcgen05_gemm(T_sh, X0_sh, T2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t2a[0])
            T.tcgen05_gemm(T_sh, X1_sh, T3_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t3a[0])
            T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
            p_t2a = p_t2a ^ 1
            T.mbarrier_wait_parity(mbar_t3a[0], p_t3a)
            p_t3a = p_t3a ^ 1
            T.sync_threads()

            # T_sh (T_mat) and X0_sh/X1_sh (dW) are NOW DEAD!
            # Stage dQ_out -> X0/X1 (ZERO transpose!), move dKK -> dead T_sh, load dH_all[0:64] -> Y0/Y1!
            if use_qk_l2norm:
                for i, d in T.Parallel(64, 64):
                    qi = aux_s[4, i]
                    dq = aux_s[8, i]
                    qn0 = T.Cast(accum, Q0_sh[i, d]) * inv_scale
                    qn1 = T.Cast(accum, Q1_sh[i, d]) * inv_scale
                    X0_sh[i, d] = T.Cast(ts, qi * (F0[i, d] * scale - qn0 * dq))
                    X1_sh[i, d] = T.Cast(ts, qi * (F1[i, d] * scale - qn1 * dq))
            else:
                for i, d in T.Parallel(64, 64):
                    X0_sh[i, d] = T.Cast(ts, F0[i, d] * scale)
                    X1_sh[i, d] = T.Cast(ts, F1[i, d] * scale)
            for i, d in T.Parallel(64, 64):
                T_sh[i, d] = Y0_sh[i, d]
            T.sync_threads()
            for i, d in T.Parallel(64, 64):
                Y0_sh[i, d] = T.Cast(ts, dH_all[bx, hx, h_base + i, d])
                Y1_sh[i, d] = T.Cast(ts, dH_all[bx, hx, h_base + i, 64 + d])
            T.sync_threads()

            # 3B. Store dQ_out cleanly OUTSIDE tcgen05..mbar_wait, then Wave 10: dK_inter0 = V_new @ dH[0:64]^T!
            if s_aligned:
                T.copy(X0_sh, dQ_out[bx, t_base : t_base + 64, hx, 0:64])
                T.copy(X1_sh, dQ_out[bx, t_base : t_base + 64, hx, 64:128])
            else:
                for i, d in T.Parallel(64, 64):
                    t = t_base + i
                    if t < S:
                        dQ_out[bx, t, hx, d] = X0_sh[i, d]
                        dQ_out[bx, t, hx, 64 + d] = X1_sh[i, d]
            T.tcgen05_gemm(Z0_sh, Y0_sh, T0_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t0a[0])
            T.tcgen05_gemm(Z1_sh, Y1_sh, T0_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t0b[0])
            T.mbarrier_wait_parity(mbar_t0a[0], p_t0a)
            p_t0a = p_t0a ^ 1
            T.mbarrier_wait_parity(mbar_t0b[0], p_t0b)
            p_t0b = p_t0b ^ 1
            T.sync_threads()

            for i, d in T.Parallel(64, 64):
                Y0_sh[i, d] = T.Cast(ts, dH_all[bx, hx, h_base + 64 + i, d])
                Y1_sh[i, d] = T.Cast(ts, dH_all[bx, hx, h_base + 64 + i, 64 + d])
            T.sync_threads()

            # Wave 11: dK_inter1 = V_new @ dH[64:128]^T -> T1_tmem!
            T.tcgen05_gemm(Z0_sh, Y0_sh, T1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t1a[0])
            T.tcgen05_gemm(Z1_sh, Y1_sh, T1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t1b[0])
            T.mbarrier_wait_parity(mbar_t1a[0], p_t1a)
            p_t1a = p_t1a ^ 1
            T.mbarrier_wait_parity(mbar_t1b[0], p_t1b)
            p_t1b = p_t1b ^ 1
            T.sync_threads()
            T.copy(T0_tmem, F0)
            T.copy(T1_tmem, F1)
            for i, d in T.Parallel(64, 64):
                ed_i = aux_s[2, i]
                F0[i, d] = F0[i, d] * ed_i
                F1[i, d] = F1[i, d] * ed_i
                if use_decay:
                    Red_f[i, d] = F0[i, d] * T.Cast(accum, K0_sh[i, d]) + F1[i, d] * T.Cast(accum, K1_sh[i, d])
                bi = aux_s[3, i]
                X0_sh[i, d] = T.Cast(ts, T.Cast(accum, K0_sh[i, d]) * bi)
                X1_sh[i, d] = T.Cast(ts, T.Cast(accum, K1_sh[i, d]) * bi)
            if use_decay:
                T.reduce_sum(Red_f, row_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    aux_s[11, i] = row_f[i]
            T.sync_threads()

            if use_decay:
                for gi in T.serial(64):
                    dg_end_pkd_v = dg_end_pkd_v + aux_s[11, gi]

            # 4. Wave 12: dQK^T @ Q_hat -> T0, T1 (pure MMA..wait window!).
            T.tcgen05_gemm(C_sh, Q0_sh, T0_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t0a[0])
            T.tcgen05_gemm(C_sh, Q1_sh, T1_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t1a[0])
            T.mbarrier_wait_parity(mbar_t0a[0], p_t0a)
            p_t0a = p_t0a ^ 1
            T.mbarrier_wait_parity(mbar_t1a[0], p_t1a)
            p_t1a = p_t1a ^ 1
            T.sync_threads()
            T.copy(T0_tmem, F2)
            for i, d in T.Parallel(64, 64):
                F0[i, d] = F0[i, d] + F2[i, d]
            T.copy(T1_tmem, F2)
            for i, d in T.Parallel(64, 64):
                F1[i, d] = F1[i, d] + F2[i, d]
            T.sync_threads()

            # Wave 13: dKK @ K_hat -> T0, T1 (T_sh holds dKK); combine with dK_beta_g (T2, T3) + reduce pk!
            T.tcgen05_gemm(T_sh, K0_sh, T0_tmem, clear_accum=True, mbar=mbar_t0a[0])
            T.tcgen05_gemm(T_sh, K1_sh, T1_tmem, clear_accum=True, mbar=mbar_t1a[0])
            T.mbarrier_wait_parity(mbar_t0a[0], p_t0a)
            p_t0a = p_t0a ^ 1
            T.mbarrier_wait_parity(mbar_t1a[0], p_t1a)
            p_t1a = p_t1a ^ 1
            T.sync_threads()
            T.copy(T2_tmem, F2)
            for i, d in T.Parallel(64, 64):
                Red_f[i, d] = F2[i, d] * aux_s[1, i]
            T.copy(T0_tmem, F2)
            for i, d in T.Parallel(64, 64):
                dkb0 = Red_f[i, d] + F2[i, d]
                F0[i, d] = F0[i, d] + dkb0 * aux_s[3, i]
                Red_f[i, d] = dkb0 * T.Cast(accum, K0_sh[i, d])
            T.reduce_sum(Red_f, row_f, dim=1, clear=True)
            for i in T.Parallel(64):
                aux_s[6, i] = row_f[i]

            T.copy(T3_tmem, F2)
            for i, d in T.Parallel(64, 64):
                Red_f[i, d] = F2[i, d] * aux_s[1, i]
            T.copy(T1_tmem, F2)
            for i, d in T.Parallel(64, 64):
                dkb1 = Red_f[i, d] + F2[i, d]
                F1[i, d] = F1[i, d] + dkb1 * aux_s[3, i]
                Red_f[i, d] = dkb1 * T.Cast(accum, K1_sh[i, d])
            T.reduce_sum(Red_f, row_f, dim=1, clear=True)
            for i in T.Parallel(64):
                aux_s[7, i] = row_f[i]
            T.sync_threads()

            # Compute pk = pk0 + pk1 before Wave 14 sync (safe even when need_dot_k is False!), then Wave 14!
            if tid < 64:
                aux_s[11, tid] = aux_s[6, tid] + aux_s[7, tid]
            T.tcgen05_gemm(T_sh, X0_sh, T2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t2a[0])
            T.tcgen05_gemm(T_sh, X1_sh, T3_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t3a[0])
            T.mbarrier_wait_parity(mbar_t2a[0], p_t2a)
            p_t2a = p_t2a ^ 1
            T.mbarrier_wait_parity(mbar_t3a[0], p_t3a)
            p_t3a = p_t3a ^ 1
            T.sync_threads()
            T.copy(T2_tmem, F2)
            for i, d in T.Parallel(64, 64):
                F0[i, d] = F0[i, d] + F2[i, d]
            T.copy(T3_tmem, F2)
            for i, d in T.Parallel(64, 64):
                F1[i, d] = F1[i, d] + F2[i, d]

            # Direct in-register dot_k + L2-norm bwd -> Y0_sh, Y1_sh -> TMA store dK_out (ZERO transpose!).
            if need_dot_k:
                for i, d in T.Parallel(64, 64):
                    Red_f[i, d] = F0[i, d] * T.Cast(accum, K0_sh[i, d]) + F1[i, d] * T.Cast(accum, K1_sh[i, d])
                T.reduce_sum(Red_f, row_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    aux_s[9, i] = row_f[i]
                T.sync_threads()
            if use_qk_l2norm:
                for i, d in T.Parallel(64, 64):
                    ki = aux_s[5, i]
                    dk = aux_s[9, i]
                    Y0_sh[i, d] = T.Cast(ts, ki * (F0[i, d] - T.Cast(accum, K0_sh[i, d]) * dk))
                    Y1_sh[i, d] = T.Cast(ts, ki * (F1[i, d] - T.Cast(accum, K1_sh[i, d]) * dk))
            else:
                for i, d in T.Parallel(64, 64):
                    Y0_sh[i, d] = T.Cast(ts, F0[i, d])
                    Y1_sh[i, d] = T.Cast(ts, F1[i, d])
            T.sync_threads()

            if s_aligned:
                T.copy(Y0_sh, dK_out[bx, t_base : t_base + 64, hx, 0:64])
                T.copy(Y1_sh, dK_out[bx, t_base : t_base + 64, hx, 64:128])
            else:
                for i, d in T.Parallel(64, 64):
                    t = t_base + i
                    if t < S:
                        dK_out[bx, t, hx, d] = Y0_sh[i, d]
                        dK_out[bx, t, hx, 64 + d] = Y1_sh[i, d]

            # Write dBeta_out + 2-sync 4x16 disjoint segmented reverse suffix sum for dDecay_out!
            if tid < 64:
                t = t_base + tid
                if t < S:
                    dBeta_out[bx, t, hx] = T.Cast(ts, aux_s[10, tid] + aux_s[11, tid])

            if use_decay:
                if tid < 64:
                    dg_i = aux_s[8, tid] + 2.0 * aux_s[3, tid] * aux_s[11, tid] - aux_s[9, tid]
                    extra = T.if_then_else(tid == 63, dg_state_v * aux_s[1, 63] + dg_end_pkd_v, 0.0)
                    aux_s[0, tid] = dg_i + extra
                T.sync_threads()
                if tid < 4:
                    g_seg = T.min(tid, 3)
                    rev_acc = 0.0
                    for si in T.serial(16):
                        idx = g_seg * 16 + (15 - si)
                        rev_acc = rev_acc + aux_s[0, idx]
                        aux_s[2, idx] = rev_acc
                    aux_s[7, g_seg] = rev_acc
                T.sync_threads()
                if tid < 64:
                    g_seg = tid >> 4
                    off_v = (
                        T.if_then_else(g_seg <= 2, aux_s[7, 3], 0.0)
                        + T.if_then_else(g_seg <= 1, aux_s[7, 2], 0.0)
                        + T.if_then_else(g_seg <= 0, aux_s[7, 1], 0.0)
                    )
                    t = t_base + tid
                    if t < S:
                        dDecay_out[bx, t, hx] = T.Cast(ts, aux_s[2, tid] + off_v)
            else:
                if tid < 64:
                    t = t_base + tid
                    if t < S:
                        dDecay_out[bx, t, hx] = T.Cast(ts, 0.0)

    return gdr_chunk_bwd_fused_128_sm100_tmem
