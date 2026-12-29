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

"""tile-lang prim_func factories for fused sparse cross-entropy.

Two execution flows are exported:

* **Single-shard fused forward** (``make_fused_ce_prim_func``): the row-wise
  log-softmax, target gather, and analytic gradient
  ``softmax - onehot`` are fused into a single sweep of the vocabulary.
  Used when the entire vocab lives on one device.
* **Vocab-parallel two-stage flow** for Megatron-style TP:
  ``make_ce_partial_stats_prim_func`` emits per-shard
  ``(local_max, local_sum_exp, local_target_logit)``; the wrapper merges
  them with ``pmax``/``psum`` over the TP mesh axis; then
  ``make_ce_dlogits_prim_func`` writes the local ``dlogits`` slab given
  the global softmax denominator.

Rows whose target equals ``ignore_index`` or whose weight is zero are
skipped: loss is set to zero, the entire dlogits row is zeroed, and the
target lookup is clamped to a safe index.
"""

import jax.numpy as jnp
import tilelang.language as T


def _dtype_str(dtype) -> str:
    """Map a NumPy/JAX dtype to the TileLang dtype string."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang fused_cross_entropy: {dtype}")
    return mapping[canonical]


def make_fused_ce_prim_func(
    *,
    num_rows: int,
    vocab_size: int,
    block_v: int,
    dtype,
    ignore_index: int = -100,
    threads: int = 128,
):
    """Build the fused sparse-CE forward (loss + dlogits) ``@T.prim_func``.

    Grid: one CTA per row of ``logits``. Each CTA performs three sequential
    sweeps of the vocabulary in ``BLOCK_V`` chunks (max, sum-exp, write).

    Args:
        num_rows: Number of rows ``N`` (= ``batch * seq_len`` for an LM).
        vocab_size: Vocabulary dimension ``V``.
        block_v: Chunk size along the vocab axis.
        dtype: Logits dtype (float16, bfloat16, float32).
        ignore_index: Target value that disables loss/grad for a row.
        threads: CUDA threads per CTA (default 128).

    Returns:
        ``@T.prim_func`` with signature
        ``(Logits[N,V] dtype, Targets[N] int32, Weights[N] float32,
            Loss[N] float32, DLogits[N,V] dtype)``.
        ``DLogits`` already absorbs the per-row ``Weights`` factor.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    N, V = num_rows, vocab_size
    BV = block_v
    neg_inf = -3.4028234663852886e38

    @T.prim_func
    def fused_ce_fwd(
        Logits: T.Tensor((N, V), ts),
        Targets: T.Tensor((N,), "int32"),
        Weights: T.Tensor((N,), accum),
        Loss: T.Tensor((N,), accum),
        DLogits: T.Tensor((N, V), ts),
    ):
        with T.Kernel(N, threads=threads) as bx:
            chunk = T.alloc_fragment((BV,), accum)
            chunk_red = T.alloc_fragment((1,), accum)
            max_buf = T.alloc_fragment((1,), accum)
            sum_buf = T.alloc_fragment((1,), accum)

            target = T.Cast("int32", Targets[bx])
            weight = Weights[bx]
            valid = T.if_then_else((target != ignore_index) & (weight != 0.0), 1.0, 0.0)
            safe_target = T.if_then_else((target >= 0) & (target < V), target, 0)
            target_logit = T.Cast(accum, Logits[bx, safe_target])

            max_buf[0] = neg_inf
            for vi in T.Pipelined(T.ceildiv(V, BV), num_stages=2):
                for j in T.Parallel(BV):
                    v_idx = vi * BV + j
                    chunk[j] = T.if_then_else(
                        v_idx < V,
                        T.Cast(accum, Logits[bx, v_idx]),
                        neg_inf,
                    )
                T.reduce_max(chunk, chunk_red, dim=0, clear=True)
                max_buf[0] = T.max(max_buf[0], chunk_red[0])

            sum_buf[0] = 0.0
            for vi in T.Pipelined(T.ceildiv(V, BV), num_stages=2):
                for j in T.Parallel(BV):
                    v_idx = vi * BV + j
                    chunk[j] = T.if_then_else(
                        v_idx < V,
                        T.exp(T.Cast(accum, Logits[bx, v_idx]) - max_buf[0]),
                        0.0,
                    )
                T.reduce_sum(chunk, chunk_red, dim=0, clear=True)
                sum_buf[0] = sum_buf[0] + chunk_red[0]

            lse = T.log(sum_buf[0]) + max_buf[0]
            inv_sum = 1.0 / sum_buf[0]
            Loss[bx] = valid * weight * (lse - target_logit)

            for vi in T.serial(T.ceildiv(V, BV)):
                for j in T.Parallel(BV):
                    v_idx = vi * BV + j
                    if v_idx < V:
                        prob = T.exp(T.Cast(accum, Logits[bx, v_idx]) - max_buf[0]) * inv_sum
                        onehot = T.if_then_else(v_idx == safe_target, 1.0, 0.0)
                        DLogits[bx, v_idx] = T.Cast(ts, valid * weight * (prob - onehot))

    return fused_ce_fwd


def make_ce_fwd_only_prim_func(
    *,
    num_rows: int,
    vocab_size: int,
    block_v: int,
    dtype,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss: float = 0.0,
    block_m: int = 1,
    threads: int = 256,
    num_stages: int = 1,
    use_vec_3d: bool = False,
):
    """Build the lean cross-entropy forward (loss + lse residual) ``@T.prim_func``.

    Supports:
      * **Label smoothing** (``label_smoothing``) - uses the EasyDeL
        smoothed-target encoding: ``p[target] = 1 - α``,
        ``p[v ≠ target] = α / (V - 1)``.
      * **z-loss regularisation** (``z_loss``) - adds ``z_loss · lse²``
        to the loss (matches ``cross_entropy_with_logits`` z-loss).

    Optimised for Blackwell B300 / Hopper HBM bandwidth:
      * **Zero SMEM & zero barriers inside the vocab loop**: each of the
        ``threads`` threads (default 256) streams ``VEC`` contiguous elements
        per step (8 bf16/fp16 or 4 fp32 = 16 B = one coalesced 128-bit
        ``LDG.E.128`` per thread -> 4 KB/step across 256 threads) directly
        into per-thread registers and maintains private associative online
        softmax ``(m_cur, s_cur, a_cur[, sl_cur])`` across all vocab chunks.
      * **Zero-copy 3D vectorized view** (``(N, V // VEC, VEC)`` when
        ``use_vec_3d=True`` and ``V % VEC == 0``) guarantees 128-bit
        ``LDG.E.128`` loads across both the paired mainloop and non-2048-aligned
        vocab remainders (e.g. ``V=151936`` Qwen3.5, ``V=248320`` Qwen4).
      * **Single final CTA reduction**: merges the 256 thread states once per
        row after the vocab loop finishes (cutting cross-thread reductions
        from ``3 * ceildiv(V, BV)`` = 192 down to 3).
      * Low register footprint (~22 regs/thread) + 3 KB epilogue SMEM -> full
        SM occupancy and near-roofline HBM read bandwidth.

    Output contract: ``(Loss[N] fp32, Lse[N] fp32, Correct[N] fp32)``.
    """
    import math

    del block_v, num_stages
    ts = _dtype_str(dtype)
    accum = "float32"
    N, V = int(num_rows), int(vocab_size)
    BM = max(1, int(block_m))
    THREADS = max(32, int(threads))
    VEC = 8 if ts in ("bfloat16", "float16") else 4
    CHUNK_V = THREADS * VEC
    NUM_FULL_CHUNKS = V // CHUNK_V
    NUM_CHUNK_PAIRS = NUM_FULL_CHUNKS // 2
    HAS_ODD_FULL_CHUNK = (NUM_FULL_CHUNKS % 2) != 0
    ODD_CHUNK_START = NUM_CHUNK_PAIRS * 2 * CHUNK_V
    ODD_HV_START = NUM_CHUNK_PAIRS * 2 * THREADS
    REM_START = NUM_FULL_CHUNKS * CHUNK_V
    REM_HV_START = NUM_FULL_CHUNKS * THREADS
    HAS_REM = (V % CHUNK_V) != 0
    V_VEC_ALIGNED = (V % VEC) == 0
    USE_3D = bool(use_vec_3d) and V_VEC_ALIGNED
    USE_3D_PIPE = USE_3D and (NUM_CHUNK_PAIRS > 0)
    HAS_REM_3D = HAS_REM and USE_3D
    HAS_REM_2D = HAS_REM and (not USE_3D)
    HV = V // VEC if USE_3D else 1
    LOGITS_SHAPE = (N, HV, VEC) if USE_3D else (N, V)

    scale = 1.4426950408889634
    inv_scale = 1.0 / scale
    use_fp32_argmax = V <= 16_777_216

    label_smoothing = float(label_smoothing)
    z_loss = float(z_loss)
    confidence = 1.0 - label_smoothing
    low_conf = (label_smoothing / (V - 1)) if V > 1 and label_smoothing > 0.0 else 0.0
    eff_target_w = confidence - low_conf
    if label_smoothing > 0.0:
        normalizing_constant = -(
            confidence * math.log(max(confidence, 1e-20)) + (V - 1) * low_conf * math.log(max(low_conf, 1e-20))
        )
    else:
        normalizing_constant = 0.0
    needs_sum_logits = label_smoothing > 0.0

    if USE_3D_PIPE:
        NUM_WARPS = THREADS // 32

        @T.prim_func
        def ce_fwd_3d_pipe(
            Logits: T.Tensor((N, HV, VEC), ts),
            Targets: T.Tensor((N,), "int32"),
            Weights: T.Tensor((N,), accum),
            Loss: T.Tensor((N,), accum),
            Lse: T.Tensor((N,), accum),
            Correct: T.Tensor((N,), accum),
        ):
            with T.Kernel(T.ceildiv(N, BM), threads=THREADS) as bx:
                tid = T.get_thread_binding(0)
                t_max_s = T.alloc_shared((THREADS,), accum)
                t_sum_s = T.alloc_shared((THREADS,), accum)
                t_hv_s = T.alloc_shared((THREADS,), "int32")
                w_max_s = T.alloc_shared((32,), accum)
                w_sum_s = T.alloc_shared((32,), accum)
                w_hv_s = T.alloc_shared((32,), "int32")
                g_max_s = T.alloc_shared((1,), accum)
                g_hv_s = T.alloc_shared((1,), "int32")
                if needs_sum_logits:
                    t_sum_l_s = T.alloc_shared((THREADS,), accum)
                    w_sum_l_s = T.alloc_shared((32,), accum)

                # Software-pipelined 2-way pair register layout (24 regs total):
                # x_cur0..1 (8 regs) prefetch kp+1 from HBM while f0..1 (16 regs, cast ONCE)
                # execute balanced-tree max + branch-free rescale + 16x tree-summed MUFU.EX2.
                x_cur0 = T.alloc_local((VEC,), ts)
                x_cur1 = T.alloc_local((VEC,), ts)
                f0 = T.alloc_local((VEC,), accum)
                f1 = T.alloc_local((VEC,), accum)

                m_cur = T.alloc_var(accum)
                m_scaled = T.alloc_var(accum)
                s_cur = T.alloc_var(accum)
                a_hv = T.alloc_var("int32")
                rm = T.alloc_var(accum)
                rs = T.alloc_var(accum)
                rhv = T.alloc_var("int32")
                gm = T.alloc_var(accum)
                gs = T.alloc_var(accum)
                ghv = T.alloc_var("int32")
                pred_id = T.alloc_var("int32")
                if needs_sum_logits:
                    sl_cur = T.alloc_var(accum)
                    rsl = T.alloc_var(accum)
                    gsl = T.alloc_var(accum)

                for m_i in T.serial(BM):
                    row = bx * BM + m_i
                    if row < N:
                        w_row = Weights[row]
                        if T.abs(w_row) > 0.0:
                            m_cur = -T.infinity(accum)
                            m_scaled = 0.0
                            s_cur = 0.0
                            a_hv = HV
                            if needs_sum_logits:
                                sl_cur = 0.0

                            # Prologue: issue first 2x LDG.E.128 pair.
                            for u in T.vectorized(VEC):
                                x_cur0[u] = Logits[row, tid, u]
                            for u in T.vectorized(VEC):
                                x_cur1[u] = Logits[row, THREADS + tid, u]

                            # Branch-free software-pipelined pair mainloop (overlaps LDG.E.128 with MUFU.EX2).
                            if NUM_CHUNK_PAIRS > 1:
                                for kp in T.serial(NUM_CHUNK_PAIRS - 1):
                                    hv0 = (kp * 2) * THREADS + tid
                                    hv1 = hv0 + THREADS
                                    for u in T.unroll(VEC):
                                        f0[u] = T.Cast(accum, x_cur0[u])
                                        f1[u] = T.Cast(accum, x_cur1[u])

                                    hv_n0 = hv0 + 2 * THREADS
                                    hv_n1 = hv_n0 + THREADS
                                    for u in T.vectorized(VEC):
                                        x_cur0[u] = Logits[row, hv_n0, u]
                                    for u in T.vectorized(VEC):
                                        x_cur1[u] = Logits[row, hv_n1, u]

                                    if needs_sum_logits:
                                        for u in T.unroll(VEC):
                                            sl_cur = sl_cur + f0[u] + f1[u]

                                    if VEC == 8:
                                        m0 = T.max(
                                            T.max(T.max(f0[0], f0[1]), T.max(f0[2], f0[3])),
                                            T.max(T.max(f0[4], f0[5]), T.max(f0[6], f0[7])),
                                        )
                                        m1 = T.max(
                                            T.max(T.max(f1[0], f1[1]), T.max(f1[2], f1[3])),
                                            T.max(T.max(f1[4], f1[5]), T.max(f1[6], f1[7])),
                                        )
                                    else:
                                        m0 = T.max(T.max(f0[0], f0[1]), T.max(f0[2], f0[3]))
                                        m1 = T.max(T.max(f1[0], f1[1]), T.max(f1[2], f1[3]))
                                    c_max = T.max(m0, m1)

                                    upd = (c_max > m_cur) & (c_max > -1.0e30)
                                    m_diff = T.if_then_else(upd & (m_cur > -1.0e30), (m_cur - c_max) * scale, 0.0)
                                    alpha = T.if_then_else(m_cur > -1.0e30, T.exp2(m_diff), 0.0)
                                    s_cur = T.if_then_else(upd, s_cur * alpha, s_cur)
                                    m_cur = T.if_then_else(upd, c_max, m_cur)
                                    m_scaled = T.if_then_else(upd, c_max * scale, m_scaled)
                                    cand_hv = T.if_then_else(m0 >= c_max, hv0, hv1)
                                    a_hv = T.if_then_else(upd, cand_hv, a_hv)

                                    if VEC == 8:
                                        e00 = T.exp2(f0[0] * scale - m_scaled) + T.exp2(f0[1] * scale - m_scaled)
                                        e01 = T.exp2(f0[2] * scale - m_scaled) + T.exp2(f0[3] * scale - m_scaled)
                                        e02 = T.exp2(f0[4] * scale - m_scaled) + T.exp2(f0[5] * scale - m_scaled)
                                        e03 = T.exp2(f0[6] * scale - m_scaled) + T.exp2(f0[7] * scale - m_scaled)
                                        e10 = T.exp2(f1[0] * scale - m_scaled) + T.exp2(f1[1] * scale - m_scaled)
                                        e11 = T.exp2(f1[2] * scale - m_scaled) + T.exp2(f1[3] * scale - m_scaled)
                                        e12 = T.exp2(f1[4] * scale - m_scaled) + T.exp2(f1[5] * scale - m_scaled)
                                        e13 = T.exp2(f1[6] * scale - m_scaled) + T.exp2(f1[7] * scale - m_scaled)
                                        s_cur = s_cur + (((e00 + e01) + (e02 + e03)) + ((e10 + e11) + (e12 + e13)))
                                    else:
                                        e00 = T.exp2(f0[0] * scale - m_scaled) + T.exp2(f0[1] * scale - m_scaled)
                                        e01 = T.exp2(f0[2] * scale - m_scaled) + T.exp2(f0[3] * scale - m_scaled)
                                        e10 = T.exp2(f1[0] * scale - m_scaled) + T.exp2(f1[1] * scale - m_scaled)
                                        e11 = T.exp2(f1[2] * scale - m_scaled) + T.exp2(f1[3] * scale - m_scaled)
                                        s_cur = s_cur + ((e00 + e01) + (e10 + e11))

                            # Epilogue pair: consume final prefetched x_cur0, x_cur1.
                            hv_l0 = ((NUM_CHUNK_PAIRS - 1) * 2) * THREADS + tid
                            hv_l1 = hv_l0 + THREADS
                            for u in T.unroll(VEC):
                                f0[u] = T.Cast(accum, x_cur0[u])
                                f1[u] = T.Cast(accum, x_cur1[u])
                            if needs_sum_logits:
                                for u in T.unroll(VEC):
                                    sl_cur = sl_cur + f0[u] + f1[u]
                            if VEC == 8:
                                m0 = T.max(
                                    T.max(T.max(f0[0], f0[1]), T.max(f0[2], f0[3])),
                                    T.max(T.max(f0[4], f0[5]), T.max(f0[6], f0[7])),
                                )
                                m1 = T.max(
                                    T.max(T.max(f1[0], f1[1]), T.max(f1[2], f1[3])),
                                    T.max(T.max(f1[4], f1[5]), T.max(f1[6], f1[7])),
                                )
                            else:
                                m0 = T.max(T.max(f0[0], f0[1]), T.max(f0[2], f0[3]))
                                m1 = T.max(T.max(f1[0], f1[1]), T.max(f1[2], f1[3]))
                            c_max = T.max(m0, m1)
                            upd = (c_max > m_cur) & (c_max > -1.0e30)
                            m_diff = T.if_then_else(upd & (m_cur > -1.0e30), (m_cur - c_max) * scale, 0.0)
                            alpha = T.if_then_else(m_cur > -1.0e30, T.exp2(m_diff), 0.0)
                            s_cur = T.if_then_else(upd, s_cur * alpha, s_cur)
                            m_cur = T.if_then_else(upd, c_max, m_cur)
                            m_scaled = T.if_then_else(upd, c_max * scale, m_scaled)
                            cand_hv = T.if_then_else(m0 >= c_max, hv_l0, hv_l1)
                            a_hv = T.if_then_else(upd, cand_hv, a_hv)
                            if VEC == 8:
                                e00 = T.exp2(f0[0] * scale - m_scaled) + T.exp2(f0[1] * scale - m_scaled)
                                e01 = T.exp2(f0[2] * scale - m_scaled) + T.exp2(f0[3] * scale - m_scaled)
                                e02 = T.exp2(f0[4] * scale - m_scaled) + T.exp2(f0[5] * scale - m_scaled)
                                e03 = T.exp2(f0[6] * scale - m_scaled) + T.exp2(f0[7] * scale - m_scaled)
                                e10 = T.exp2(f1[0] * scale - m_scaled) + T.exp2(f1[1] * scale - m_scaled)
                                e11 = T.exp2(f1[2] * scale - m_scaled) + T.exp2(f1[3] * scale - m_scaled)
                                e12 = T.exp2(f1[4] * scale - m_scaled) + T.exp2(f1[5] * scale - m_scaled)
                                e13 = T.exp2(f1[6] * scale - m_scaled) + T.exp2(f1[7] * scale - m_scaled)
                                s_cur = s_cur + (((e00 + e01) + (e02 + e03)) + ((e10 + e11) + (e12 + e13)))
                            else:
                                e00 = T.exp2(f0[0] * scale - m_scaled) + T.exp2(f0[1] * scale - m_scaled)
                                e01 = T.exp2(f0[2] * scale - m_scaled) + T.exp2(f0[3] * scale - m_scaled)
                                e10 = T.exp2(f1[0] * scale - m_scaled) + T.exp2(f1[1] * scale - m_scaled)
                                e11 = T.exp2(f1[2] * scale - m_scaled) + T.exp2(f1[3] * scale - m_scaled)
                                s_cur = s_cur + ((e00 + e01) + (e10 + e11))

                            if HAS_ODD_FULL_CHUNK:
                                hv_r = ODD_HV_START + tid
                                for u in T.vectorized(VEC):
                                    x_cur0[u] = Logits[row, hv_r, u]
                                for u in T.unroll(VEC):
                                    f0[u] = T.Cast(accum, x_cur0[u])
                                if needs_sum_logits:
                                    for u in T.unroll(VEC):
                                        sl_cur = sl_cur + f0[u]
                                if VEC == 8:
                                    c_max = T.max(
                                        T.max(T.max(f0[0], f0[1]), T.max(f0[2], f0[3])),
                                        T.max(T.max(f0[4], f0[5]), T.max(f0[6], f0[7])),
                                    )
                                else:
                                    c_max = T.max(T.max(f0[0], f0[1]), T.max(f0[2], f0[3]))
                                upd = (c_max > m_cur) & (c_max > -1.0e30)
                                m_diff = T.if_then_else(upd & (m_cur > -1.0e30), (m_cur - c_max) * scale, 0.0)
                                alpha = T.if_then_else(m_cur > -1.0e30, T.exp2(m_diff), 0.0)
                                s_cur = T.if_then_else(upd, s_cur * alpha, s_cur)
                                m_cur = T.if_then_else(upd, c_max, m_cur)
                                m_scaled = T.if_then_else(upd, c_max * scale, m_scaled)
                                a_hv = T.if_then_else(upd, hv_r, a_hv)
                                for u in T.unroll(VEC):
                                    s_cur = s_cur + T.exp2(f0[u] * scale - m_scaled)

                            if HAS_REM_3D:
                                rem_hv = REM_HV_START + tid
                                if rem_hv < HV:
                                    for u in T.vectorized(VEC):
                                        x_cur0[u] = Logits[row, rem_hv, u]
                                    for u in T.unroll(VEC):
                                        f0[u] = T.Cast(accum, x_cur0[u])
                                    if needs_sum_logits:
                                        for u in T.unroll(VEC):
                                            sl_cur = sl_cur + f0[u]
                                    if VEC == 8:
                                        c_max = T.max(
                                            T.max(T.max(f0[0], f0[1]), T.max(f0[2], f0[3])),
                                            T.max(T.max(f0[4], f0[5]), T.max(f0[6], f0[7])),
                                        )
                                    else:
                                        c_max = T.max(T.max(f0[0], f0[1]), T.max(f0[2], f0[3]))
                                    upd = (c_max > m_cur) & (c_max > -1.0e30)
                                    m_diff = T.if_then_else(upd & (m_cur > -1.0e30), (m_cur - c_max) * scale, 0.0)
                                    alpha = T.if_then_else(m_cur > -1.0e30, T.exp2(m_diff), 0.0)
                                    s_cur = T.if_then_else(upd, s_cur * alpha, s_cur)
                                    m_cur = T.if_then_else(upd, c_max, m_cur)
                                    m_scaled = T.if_then_else(upd, c_max * scale, m_scaled)
                                    a_hv = T.if_then_else(upd, rem_hv, a_hv)
                                    for u in T.unroll(VEC):
                                        s_cur = s_cur + T.exp2(f0[u] * scale - m_scaled)

                            # Pure-SMEM parallel-warp epilogue (T.serial -> zero register bloat;
                            # all 32 lanes run exp2 in parallel, zero exp2 inside tid==0!).
                            t_max_s[tid] = m_cur
                            t_sum_s[tid] = s_cur
                            t_hv_s[tid] = a_hv
                            if needs_sum_logits:
                                t_sum_l_s[tid] = sl_cur
                            T.sync_threads()

                            if tid < 32:
                                rm = t_max_s[tid]
                                rhv = t_hv_s[tid]
                                if NUM_WARPS > 1:
                                    for wk in T.serial(NUM_WARPS - 1):
                                        idx_w = (wk + 1) * 32 + tid
                                        vm = t_max_s[idx_w]
                                        vhv = t_hv_s[idx_w]
                                        take_w = (vm > rm) | ((vm == rm) & (vhv < rhv))
                                        rhv = T.if_then_else(take_w, vhv, rhv)
                                        rm = T.max(rm, vm)
                                w_max_s[tid] = rm
                                w_hv_s[tid] = rhv

                                rs = 0.0
                                if needs_sum_logits:
                                    rsl = 0.0
                                for w_i in T.serial(NUM_WARPS):
                                    idx_w = w_i * 32 + tid
                                    vm = t_max_s[idx_w]
                                    vs = t_sum_s[idx_w]
                                    dw = T.if_then_else(vm > -1.0e30, (vm - rm) * scale, 0.0)
                                    rs = rs + T.if_then_else(vm > -1.0e30, vs * T.exp2(dw), 0.0)
                                    if needs_sum_logits:
                                        rsl = rsl + t_sum_l_s[idx_w]
                                w_sum_s[tid] = rs
                                if needs_sum_logits:
                                    w_sum_l_s[tid] = rsl
                            T.sync_threads()

                            if tid == 0:
                                gm = w_max_s[0]
                                ghv = w_hv_s[0]
                                for lk in T.serial(31):
                                    lane = lk + 1
                                    vm = w_max_s[lane]
                                    vhv = w_hv_s[lane]
                                    take_l = (vm > gm) | ((vm == gm) & (vhv < ghv))
                                    ghv = T.if_then_else(take_l, vhv, ghv)
                                    gm = T.max(gm, vm)
                                g_max_s[0] = gm
                                g_hv_s[0] = ghv
                            T.sync_threads()

                            if tid < 32:
                                gm_b = g_max_s[0]
                                vm_b = w_max_s[tid]
                                dl = T.if_then_else(vm_b > -1.0e30, (vm_b - gm_b) * scale, 0.0)
                                w_sum_s[tid] = T.if_then_else(vm_b > -1.0e30, w_sum_s[tid] * T.exp2(dl), 0.0)
                            T.sync_threads()

                            if tid == 0:
                                gm = g_max_s[0]
                                ghv = g_hv_s[0]
                                gs = 0.0
                                if needs_sum_logits:
                                    gsl = 0.0
                                for lane in T.serial(32):
                                    gs = gs + w_sum_s[lane]
                                    if needs_sum_logits:
                                        gsl = gsl + w_sum_l_s[lane]

                                pred_id = V
                                if ghv < HV:
                                    for ur in T.unroll(VEC):
                                        u = (VEC - 1) - ur
                                        xv_w = T.Cast(accum, Logits[row, ghv, u])
                                        pred_id = T.if_then_else(xv_w >= gm, ghv * VEC + u, pred_id)

                                target = T.Cast("int32", Targets[row])
                                valid = T.if_then_else((target != ignore_index) & (w_row != 0.0), 1.0, 0.0)
                                safe_t = T.if_then_else((target >= 0) & (target < V), target, 0)
                                target_logit = T.Cast(accum, Logits[row, safe_t // VEC, safe_t % VEC])
                                lse_nat = gm + T.log2(gs) * inv_scale
                                if needs_sum_logits:
                                    base_loss = (
                                        lse_nat - eff_target_w * target_logit - low_conf * gsl - normalizing_constant
                                    )
                                else:
                                    base_loss = lse_nat - target_logit
                                z_term = z_loss * lse_nat * lse_nat
                                Loss[row] = valid * w_row * (base_loss + z_term)
                                Lse[row] = lse_nat
                                Correct[row] = valid * T.if_then_else(pred_id == target, 1.0, 0.0)

                            if BM > 1:
                                T.sync_threads()
                        else:
                            if tid == 0:
                                Loss[row] = 0.0
                                Lse[row] = 0.0
                                Correct[row] = 0.0

        return ce_fwd_3d_pipe

    @T.prim_func
    def ce_fwd(
        Logits: T.Tensor(LOGITS_SHAPE, ts),
        Targets: T.Tensor((N,), "int32"),
        Weights: T.Tensor((N,), accum),
        Loss: T.Tensor((N,), accum),
        Lse: T.Tensor((N,), accum),
        Correct: T.Tensor((N,), accum),
    ):
        with T.Kernel(T.ceildiv(N, BM), threads=THREADS) as bx:
            tid = T.get_thread_binding(0)
            t_max_s = T.alloc_shared((THREADS,), accum)
            t_sum_s = T.alloc_shared((THREADS,), accum)
            if use_fp32_argmax:
                t_arg_s = T.alloc_shared((THREADS,), accum)
                t_arg_f = T.alloc_fragment((THREADS,), accum)
                g_arg = T.alloc_fragment((1,), accum)
            else:
                t_arg_s = T.alloc_shared((THREADS,), "int32")
                t_arg_f = T.alloc_fragment((THREADS,), "int32")
                g_arg = T.alloc_fragment((1,), "int32")
            if needs_sum_logits:
                t_sum_l_s = T.alloc_shared((THREADS,), accum)
                t_sum_l_f = T.alloc_fragment((THREADS,), accum)
                g_sum_l = T.alloc_fragment((1,), accum)

            t_max_f = T.alloc_fragment((THREADS,), accum)
            t_sum_f = T.alloc_fragment((THREADS,), accum)
            g_max = T.alloc_fragment((1,), accum)
            g_sum = T.alloc_fragment((1,), accum)

            x_loc = T.alloc_local((VEC,), ts)
            x_f32 = T.alloc_local((VEC,), accum)
            if NUM_CHUNK_PAIRS > 0:
                x_loc1 = T.alloc_local((VEC,), ts)
                x_f32_1 = T.alloc_local((VEC,), accum)

            m_cur = T.alloc_var(accum)
            m_scaled = T.alloc_var(accum)
            s_cur = T.alloc_var(accum)
            a_cur = T.alloc_var("int32")
            c_max = T.alloc_var(accum)
            c_arg = T.alloc_var("int32")
            if needs_sum_logits:
                sl_cur = T.alloc_var(accum)

            for m_i in T.serial(BM):
                row = bx * BM + m_i
                with T.If(row < N):
                    with T.Then():
                        w_row = Weights[row]
                        with T.If(T.abs(w_row) > 0.0):
                            with T.Then():
                                m_cur = -T.infinity(accum)
                                m_scaled = 0.0
                                s_cur = 0.0
                                a_cur = V
                                if needs_sum_logits:
                                    sl_cur = 0.0

                                if NUM_CHUNK_PAIRS > 0:
                                    for kp in T.serial(NUM_CHUNK_PAIRS):
                                        base0 = (kp * 2) * CHUNK_V + tid * VEC
                                        base1 = base0 + CHUNK_V
                                        # Pair two 128-bit LDG.E.128 loads back-to-back to boost
                                        # HBM3e MLP and halve online-softmax max-check overhead.
                                        if USE_3D:
                                            hv0 = (kp * 2) * THREADS + tid
                                            hv1 = hv0 + THREADS
                                            for u in T.vectorized(VEC):
                                                x_loc[u] = Logits[row, hv0, u]
                                            for u in T.vectorized(VEC):
                                                x_loc1[u] = Logits[row, hv1, u]
                                        elif V_VEC_ALIGNED:
                                            for u in T.vectorized(VEC):
                                                x_loc[u] = Logits[row, base0 + u]
                                            for u in T.vectorized(VEC):
                                                x_loc1[u] = Logits[row, base1 + u]
                                        else:
                                            for u in T.unroll(VEC):
                                                x_loc[u] = Logits[row, base0 + u]
                                            for u in T.unroll(VEC):
                                                x_loc1[u] = Logits[row, base1 + u]

                                        c_max = -T.infinity(accum)
                                        c_arg = V
                                        for u in T.unroll(VEC):
                                            xv = T.Cast(accum, x_loc[u])
                                            x_f32[u] = xv
                                            if needs_sum_logits:
                                                sl_cur = sl_cur + xv
                                            better = xv > c_max
                                            c_arg = T.if_then_else(better, base0 + u, c_arg)
                                            c_max = T.max(c_max, xv)
                                        for u in T.unroll(VEC):
                                            xv = T.Cast(accum, x_loc1[u])
                                            x_f32_1[u] = xv
                                            if needs_sum_logits:
                                                sl_cur = sl_cur + xv
                                            better = xv > c_max
                                            c_arg = T.if_then_else(better, base1 + u, c_arg)
                                            c_max = T.max(c_max, xv)

                                        with T.If(c_max > -3.0e38):
                                            with T.Then():
                                                # Skip SFU exp2 rescaling when chunk max <= running max.
                                                with T.If(c_max > m_cur):
                                                    with T.Then():
                                                        alpha = T.if_then_else(
                                                            m_cur > -3.0e38, T.exp2((m_cur - c_max) * scale), 0.0
                                                        )
                                                        s_cur = s_cur * alpha
                                                        m_cur = c_max
                                                        m_scaled = c_max * scale
                                                        a_cur = c_arg
                                                for u in T.unroll(VEC):
                                                    s_cur = s_cur + T.exp2(x_f32[u] * scale - m_scaled)
                                                for u in T.unroll(VEC):
                                                    s_cur = s_cur + T.exp2(x_f32_1[u] * scale - m_scaled)

                                if HAS_ODD_FULL_CHUNK:
                                    base = ODD_CHUNK_START + tid * VEC
                                    if USE_3D:
                                        odd_hv = ODD_HV_START + tid
                                        for u in T.vectorized(VEC):
                                            x_loc[u] = Logits[row, odd_hv, u]
                                    elif V_VEC_ALIGNED:
                                        for u in T.vectorized(VEC):
                                            x_loc[u] = Logits[row, base + u]
                                    else:
                                        for u in T.unroll(VEC):
                                            x_loc[u] = Logits[row, base + u]

                                    c_max = -T.infinity(accum)
                                    c_arg = V
                                    for u in T.unroll(VEC):
                                        xv = T.Cast(accum, x_loc[u])
                                        x_f32[u] = xv
                                        if needs_sum_logits:
                                            sl_cur = sl_cur + xv
                                        better = xv > c_max
                                        c_arg = T.if_then_else(better, base + u, c_arg)
                                        c_max = T.max(c_max, xv)

                                    with T.If(c_max > -3.0e38):
                                        with T.Then():
                                            with T.If(c_max > m_cur):
                                                with T.Then():
                                                    alpha = T.if_then_else(
                                                        m_cur > -3.0e38, T.exp2((m_cur - c_max) * scale), 0.0
                                                    )
                                                    s_cur = s_cur * alpha
                                                    m_cur = c_max
                                                    m_scaled = c_max * scale
                                                    a_cur = c_arg
                                            for u in T.unroll(VEC):
                                                s_cur = s_cur + T.exp2(x_f32[u] * scale - m_scaled)

                                if HAS_REM_3D:
                                    rem_hv = REM_HV_START + tid
                                    with T.If(rem_hv < HV):
                                        with T.Then():
                                            rem_base = rem_hv * VEC
                                            for u in T.vectorized(VEC):
                                                x_loc[u] = Logits[row, rem_hv, u]
                                            c_max = -T.infinity(accum)
                                            c_arg = V
                                            for u in T.unroll(VEC):
                                                xv = T.Cast(accum, x_loc[u])
                                                x_f32[u] = xv
                                                if needs_sum_logits:
                                                    sl_cur = sl_cur + xv
                                                better = xv > c_max
                                                c_arg = T.if_then_else(better, rem_base + u, c_arg)
                                                c_max = T.max(c_max, xv)
                                            with T.If(c_max > -3.0e38):
                                                with T.Then():
                                                    with T.If(c_max > m_cur):
                                                        with T.Then():
                                                            alpha = T.if_then_else(
                                                                m_cur > -3.0e38,
                                                                T.exp2((m_cur - c_max) * scale),
                                                                0.0,
                                                            )
                                                            s_cur = s_cur * alpha
                                                            m_cur = c_max
                                                            m_scaled = c_max * scale
                                                            a_cur = c_arg
                                                    for u in T.unroll(VEC):
                                                        s_cur = s_cur + T.exp2(x_f32[u] * scale - m_scaled)

                                if HAS_REM_2D:
                                    rem_base = REM_START + tid * VEC
                                    for u in T.unroll(VEC):
                                        v_idx = rem_base + u
                                        if v_idx < V:
                                            xv = T.Cast(accum, Logits[row, v_idx])
                                            if needs_sum_logits:
                                                sl_cur = sl_cur + xv
                                            if xv > -3.0e38:
                                                m_new = T.max(m_cur, xv)
                                                a_cur = T.if_then_else(xv > m_cur, v_idx, a_cur)
                                                alpha = T.if_then_else(
                                                    m_cur > -3.0e38, T.exp2((m_cur - m_new) * scale), 0.0
                                                )
                                                s_cur = s_cur * alpha + T.exp2((xv - m_new) * scale)
                                                m_cur = m_new

                                t_max_s[tid] = m_cur
                                t_sum_s[tid] = s_cur
                                if use_fp32_argmax:
                                    t_arg_s[tid] = T.Cast(accum, a_cur)
                                else:
                                    t_arg_s[tid] = a_cur
                                if needs_sum_logits:
                                    t_sum_l_s[tid] = sl_cur
                                T.sync_threads()

                                for i in T.Parallel(THREADS):
                                    t_max_f[i] = t_max_s[i]
                                T.reduce_max(t_max_f, g_max, dim=0, clear=True)

                                for i in T.Parallel(THREADS):
                                    mi = t_max_s[i]
                                    si = t_sum_s[i]
                                    t_sum_f[i] = T.if_then_else(mi > -3.0e38, si * T.exp2((mi - g_max[0]) * scale), 0.0)
                                T.reduce_sum(t_sum_f, g_sum, dim=0, clear=True)

                                for i in T.Parallel(THREADS):
                                    mi = t_max_s[i]
                                    if use_fp32_argmax:
                                        t_arg_f[i] = T.if_then_else(mi >= g_max[0], t_arg_s[i], T.Cast(accum, V))
                                    else:
                                        t_arg_f[i] = T.if_then_else(mi >= g_max[0], t_arg_s[i], V)
                                T.reduce_min(t_arg_f, g_arg, dim=0, clear=True)

                                if needs_sum_logits:
                                    for i in T.Parallel(THREADS):
                                        t_sum_l_f[i] = t_sum_l_s[i]
                                    T.reduce_sum(t_sum_l_f, g_sum_l, dim=0, clear=True)

                                if tid == 0:
                                    target = T.Cast("int32", Targets[row])
                                    valid = T.if_then_else((target != ignore_index) & (w_row != 0.0), 1.0, 0.0)
                                    safe_t = T.if_then_else((target >= 0) & (target < V), target, 0)
                                    if USE_3D:
                                        target_logit = T.Cast(accum, Logits[row, safe_t // VEC, safe_t % VEC])
                                    else:
                                        target_logit = T.Cast(accum, Logits[row, safe_t])
                                    lse_nat = g_max[0] + T.log2(g_sum[0]) * inv_scale
                                    if needs_sum_logits:
                                        base_loss = (
                                            lse_nat
                                            - eff_target_w * target_logit
                                            - low_conf * g_sum_l[0]
                                            - normalizing_constant
                                        )
                                    else:
                                        base_loss = lse_nat - target_logit
                                    z_term = z_loss * lse_nat * lse_nat
                                    Loss[row] = valid * w_row * (base_loss + z_term)
                                    Lse[row] = lse_nat
                                    if use_fp32_argmax:
                                        pred_id = T.Cast("int32", g_arg[0])
                                    else:
                                        pred_id = g_arg[0]
                                    Correct[row] = valid * T.if_then_else(pred_id == target, 1.0, 0.0)

                                if BM > 1:
                                    T.sync_threads()
                            with T.Else():
                                if tid == 0:
                                    Loss[row] = 0.0
                                    Lse[row] = 0.0
                                    Correct[row] = 0.0

    return ce_fwd


def make_ce_fwd_splitv_part_prim_func(
    *,
    num_rows: int,
    vocab_size: int,
    split_v: int,
    dtype,
    label_smoothing: float = 0.0,
    threads: int = 256,
):
    """Build Stage-1 Split-V partial-stats ``@T.prim_func`` for small-``N``, wide-``V`` CE forward.

    Launches ``(N, SPLIT_V)`` CTAs so small sharded chunks (e.g. ``N=512, V=131072`` ->
    ``4,096`` CTAs across 148 B300 SMs) saturate HBM3e bandwidth identically to ``ce_bwd``.
    Uses the same pure-SIMT, branch-free 4-way quad ``LDG.E.128`` online softmax + deferred-hv
    argmax (ZERO ``float32[8]`` staging arrays, ZERO ``T.alloc_fragment`` / ``T.reduce_*``)
    and emits tiny L2-resident ``(N, SPLIT_V)`` partials merged by
    :func:`make_ce_fwd_splitv_reduce_prim_func`.

    Buffer contract (``out_idx=None``):
        Inputs (0..1): ``Logits [N, HV, VEC]``, ``Weights [N]``.
        Outputs (2..5): ``PartMax [N, SPLIT_V]``, ``PartSum [N, SPLIT_V]``,
            ``PartHv [N, SPLIT_V]`` (``int32``), ``PartSumL [SUM_L_N, SUM_L_S]`` (``(1, 1)`` dummy if no LS).
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    N, V = int(num_rows), int(vocab_size)
    SPLIT_V = max(2, int(split_v))
    THREADS = max(32, int(threads))
    NUM_WARPS = THREADS // 32
    VEC = 8 if ts in ("bfloat16", "float16") else 4
    HV = V // VEC
    CHUNKS_TOTAL = (HV + THREADS - 1) // THREADS
    CHUNKS_PER_SPLIT = (CHUNKS_TOTAL + SPLIT_V - 1) // SPLIT_V
    NUM_SPLIT_PAIRS = CHUNKS_PER_SPLIT // 2
    HAS_SPLIT_ODD = (CHUNKS_PER_SPLIT % 2) != 0
    ODD_SPLIT_OFF = NUM_SPLIT_PAIRS * 2
    scale = 1.4426950408889634
    needs_sum_logits = float(label_smoothing) > 0.0
    SUM_L_N = N if needs_sum_logits else 1
    SUM_L_S = SPLIT_V if needs_sum_logits else 1

    @T.prim_func
    def ce_fwd_splitv_part(
        Logits: T.Tensor((N, HV, VEC), ts),
        Weights: T.Tensor((N,), accum),
        PartMax: T.Tensor((N, SPLIT_V), accum),
        PartSum: T.Tensor((N, SPLIT_V), accum),
        PartHv: T.Tensor((N, SPLIT_V), "int32"),
        PartSumL: T.Tensor((SUM_L_N, SUM_L_S), accum),
    ):
        with T.Kernel(N, SPLIT_V, threads=THREADS) as (row, sp):
            tid = T.get_thread_binding(0)
            t_max_s = T.alloc_shared((THREADS,), accum)
            t_sum_s = T.alloc_shared((THREADS,), accum)
            t_hv_s = T.alloc_shared((THREADS,), "int32")
            w_max_s = T.alloc_shared((32,), accum)
            w_sum_s = T.alloc_shared((32,), accum)
            w_hv_s = T.alloc_shared((32,), "int32")
            g_max_s = T.alloc_shared((1,), accum)
            g_hv_s = T.alloc_shared((1,), "int32")
            if needs_sum_logits:
                t_sum_l_s = T.alloc_shared((THREADS,), accum)
                w_sum_l_s = T.alloc_shared((32,), accum)

            x_cur0 = T.alloc_local((VEC,), ts)
            x_cur1 = T.alloc_local((VEC,), ts)
            f0 = T.alloc_local((VEC,), accum)
            f1 = T.alloc_local((VEC,), accum)

            m_cur = T.alloc_var(accum)
            m_scaled = T.alloc_var(accum)
            s_cur = T.alloc_var(accum)
            a_hv = T.alloc_var("int32")
            rm = T.alloc_var(accum)
            rs = T.alloc_var(accum)
            rhv = T.alloc_var("int32")
            gm = T.alloc_var(accum)
            gs = T.alloc_var(accum)
            ghv = T.alloc_var("int32")
            if needs_sum_logits:
                sl_cur = T.alloc_var(accum)
                rsl = T.alloc_var(accum)
                gsl = T.alloc_var(accum)

            if not needs_sum_logits:
                if (row == 0) & (sp == 0) & (tid == 0):
                    PartSumL[0, 0] = 0.0

            w_row = Weights[row]
            if T.abs(w_row) > 0.0:
                m_cur = -T.infinity(accum)
                m_scaled = 0.0
                s_cur = 0.0
                a_hv = HV
                if needs_sum_logits:
                    sl_cur = 0.0

                chunk_start = sp * CHUNKS_PER_SPLIT
                hv_start = chunk_start * THREADS
                hv_split_end = (chunk_start + CHUNKS_PER_SPLIT) * THREADS
                is_interior = hv_split_end <= HV

                if is_interior:
                    # Software-pipelined pair mainloop for interior splits (24 regs, zero double-cast).
                    if NUM_SPLIT_PAIRS > 0:
                        hv_p0 = hv_start + tid
                        for u in T.vectorized(VEC):
                            x_cur0[u] = Logits[row, hv_p0, u]
                        for u in T.vectorized(VEC):
                            x_cur1[u] = Logits[row, hv_p0 + THREADS, u]

                        if NUM_SPLIT_PAIRS > 1:
                            for kp in T.serial(NUM_SPLIT_PAIRS - 1):
                                hv0 = (chunk_start + kp * 2) * THREADS + tid
                                hv1 = hv0 + THREADS
                                for u in T.unroll(VEC):
                                    f0[u] = T.Cast(accum, x_cur0[u])
                                    f1[u] = T.Cast(accum, x_cur1[u])

                                hv_n0 = hv0 + 2 * THREADS
                                hv_n1 = hv_n0 + THREADS
                                for u in T.vectorized(VEC):
                                    x_cur0[u] = Logits[row, hv_n0, u]
                                for u in T.vectorized(VEC):
                                    x_cur1[u] = Logits[row, hv_n1, u]

                                if needs_sum_logits:
                                    for u in T.unroll(VEC):
                                        sl_cur = sl_cur + f0[u] + f1[u]
                                if VEC == 8:
                                    m0 = T.max(
                                        T.max(T.max(f0[0], f0[1]), T.max(f0[2], f0[3])),
                                        T.max(T.max(f0[4], f0[5]), T.max(f0[6], f0[7])),
                                    )
                                    m1 = T.max(
                                        T.max(T.max(f1[0], f1[1]), T.max(f1[2], f1[3])),
                                        T.max(T.max(f1[4], f1[5]), T.max(f1[6], f1[7])),
                                    )
                                else:
                                    m0 = T.max(T.max(f0[0], f0[1]), T.max(f0[2], f0[3]))
                                    m1 = T.max(T.max(f1[0], f1[1]), T.max(f1[2], f1[3]))
                                c_max = T.max(m0, m1)
                                upd = (c_max > m_cur) & (c_max > -1.0e30)
                                m_diff = T.if_then_else(upd & (m_cur > -1.0e30), (m_cur - c_max) * scale, 0.0)
                                alpha = T.if_then_else(m_cur > -1.0e30, T.exp2(m_diff), 0.0)
                                s_cur = T.if_then_else(upd, s_cur * alpha, s_cur)
                                m_cur = T.if_then_else(upd, c_max, m_cur)
                                m_scaled = T.if_then_else(upd, c_max * scale, m_scaled)
                                cand_hv = T.if_then_else(m0 >= c_max, hv0, hv1)
                                a_hv = T.if_then_else(upd, cand_hv, a_hv)
                                if VEC == 8:
                                    e00 = T.exp2(f0[0] * scale - m_scaled) + T.exp2(f0[1] * scale - m_scaled)
                                    e01 = T.exp2(f0[2] * scale - m_scaled) + T.exp2(f0[3] * scale - m_scaled)
                                    e02 = T.exp2(f0[4] * scale - m_scaled) + T.exp2(f0[5] * scale - m_scaled)
                                    e03 = T.exp2(f0[6] * scale - m_scaled) + T.exp2(f0[7] * scale - m_scaled)
                                    e10 = T.exp2(f1[0] * scale - m_scaled) + T.exp2(f1[1] * scale - m_scaled)
                                    e11 = T.exp2(f1[2] * scale - m_scaled) + T.exp2(f1[3] * scale - m_scaled)
                                    e12 = T.exp2(f1[4] * scale - m_scaled) + T.exp2(f1[5] * scale - m_scaled)
                                    e13 = T.exp2(f1[6] * scale - m_scaled) + T.exp2(f1[7] * scale - m_scaled)
                                    s_cur = s_cur + (((e00 + e01) + (e02 + e03)) + ((e10 + e11) + (e12 + e13)))
                                else:
                                    e00 = T.exp2(f0[0] * scale - m_scaled) + T.exp2(f0[1] * scale - m_scaled)
                                    e01 = T.exp2(f0[2] * scale - m_scaled) + T.exp2(f0[3] * scale - m_scaled)
                                    e10 = T.exp2(f1[0] * scale - m_scaled) + T.exp2(f1[1] * scale - m_scaled)
                                    e11 = T.exp2(f1[2] * scale - m_scaled) + T.exp2(f1[3] * scale - m_scaled)
                                    s_cur = s_cur + ((e00 + e01) + (e10 + e11))

                        hv_l0 = (chunk_start + (NUM_SPLIT_PAIRS - 1) * 2) * THREADS + tid
                        hv_l1 = hv_l0 + THREADS
                        for u in T.unroll(VEC):
                            f0[u] = T.Cast(accum, x_cur0[u])
                            f1[u] = T.Cast(accum, x_cur1[u])
                        if needs_sum_logits:
                            for u in T.unroll(VEC):
                                sl_cur = sl_cur + f0[u] + f1[u]
                        if VEC == 8:
                            m0 = T.max(
                                T.max(T.max(f0[0], f0[1]), T.max(f0[2], f0[3])),
                                T.max(T.max(f0[4], f0[5]), T.max(f0[6], f0[7])),
                            )
                            m1 = T.max(
                                T.max(T.max(f1[0], f1[1]), T.max(f1[2], f1[3])),
                                T.max(T.max(f1[4], f1[5]), T.max(f1[6], f1[7])),
                            )
                        else:
                            m0 = T.max(T.max(f0[0], f0[1]), T.max(f0[2], f0[3]))
                            m1 = T.max(T.max(f1[0], f1[1]), T.max(f1[2], f1[3]))
                        c_max = T.max(m0, m1)
                        upd = (c_max > m_cur) & (c_max > -1.0e30)
                        m_diff = T.if_then_else(upd & (m_cur > -1.0e30), (m_cur - c_max) * scale, 0.0)
                        alpha = T.if_then_else(m_cur > -1.0e30, T.exp2(m_diff), 0.0)
                        s_cur = T.if_then_else(upd, s_cur * alpha, s_cur)
                        m_cur = T.if_then_else(upd, c_max, m_cur)
                        m_scaled = T.if_then_else(upd, c_max * scale, m_scaled)
                        cand_hv = T.if_then_else(m0 >= c_max, hv_l0, hv_l1)
                        a_hv = T.if_then_else(upd, cand_hv, a_hv)
                        if VEC == 8:
                            e00 = T.exp2(f0[0] * scale - m_scaled) + T.exp2(f0[1] * scale - m_scaled)
                            e01 = T.exp2(f0[2] * scale - m_scaled) + T.exp2(f0[3] * scale - m_scaled)
                            e02 = T.exp2(f0[4] * scale - m_scaled) + T.exp2(f0[5] * scale - m_scaled)
                            e03 = T.exp2(f0[6] * scale - m_scaled) + T.exp2(f0[7] * scale - m_scaled)
                            e10 = T.exp2(f1[0] * scale - m_scaled) + T.exp2(f1[1] * scale - m_scaled)
                            e11 = T.exp2(f1[2] * scale - m_scaled) + T.exp2(f1[3] * scale - m_scaled)
                            e12 = T.exp2(f1[4] * scale - m_scaled) + T.exp2(f1[5] * scale - m_scaled)
                            e13 = T.exp2(f1[6] * scale - m_scaled) + T.exp2(f1[7] * scale - m_scaled)
                            s_cur = s_cur + (((e00 + e01) + (e02 + e03)) + ((e10 + e11) + (e12 + e13)))
                        else:
                            e00 = T.exp2(f0[0] * scale - m_scaled) + T.exp2(f0[1] * scale - m_scaled)
                            e01 = T.exp2(f0[2] * scale - m_scaled) + T.exp2(f0[3] * scale - m_scaled)
                            e10 = T.exp2(f1[0] * scale - m_scaled) + T.exp2(f1[1] * scale - m_scaled)
                            e11 = T.exp2(f1[2] * scale - m_scaled) + T.exp2(f1[3] * scale - m_scaled)
                            s_cur = s_cur + ((e00 + e01) + (e10 + e11))

                    if HAS_SPLIT_ODD:
                        hv_r = (chunk_start + ODD_SPLIT_OFF) * THREADS + tid
                        for u in T.vectorized(VEC):
                            x_cur0[u] = Logits[row, hv_r, u]
                        for u in T.unroll(VEC):
                            f0[u] = T.Cast(accum, x_cur0[u])
                        if needs_sum_logits:
                            for u in T.unroll(VEC):
                                sl_cur = sl_cur + f0[u]
                        if VEC == 8:
                            c_max = T.max(
                                T.max(T.max(f0[0], f0[1]), T.max(f0[2], f0[3])),
                                T.max(T.max(f0[4], f0[5]), T.max(f0[6], f0[7])),
                            )
                        else:
                            c_max = T.max(T.max(f0[0], f0[1]), T.max(f0[2], f0[3]))
                        upd = (c_max > m_cur) & (c_max > -1.0e30)
                        m_diff = T.if_then_else(upd & (m_cur > -1.0e30), (m_cur - c_max) * scale, 0.0)
                        alpha = T.if_then_else(m_cur > -1.0e30, T.exp2(m_diff), 0.0)
                        s_cur = T.if_then_else(upd, s_cur * alpha, s_cur)
                        m_cur = T.if_then_else(upd, c_max, m_cur)
                        m_scaled = T.if_then_else(upd, c_max * scale, m_scaled)
                        a_hv = T.if_then_else(upd, hv_r, a_hv)
                        for u in T.unroll(VEC):
                            s_cur = s_cur + T.exp2(f0[u] * scale - m_scaled)
                else:
                    hv_end = T.min(hv_split_end, HV)
                    n_full = T.max(0, (hv_end - hv_start) // THREADS)
                    for ci in T.serial(n_full):
                        hv_c = hv_start + ci * THREADS + tid
                        for u in T.vectorized(VEC):
                            x_cur0[u] = Logits[row, hv_c, u]
                        for u in T.unroll(VEC):
                            f0[u] = T.Cast(accum, x_cur0[u])
                        if needs_sum_logits:
                            for u in T.unroll(VEC):
                                sl_cur = sl_cur + f0[u]
                        if VEC == 8:
                            c_max = T.max(
                                T.max(T.max(f0[0], f0[1]), T.max(f0[2], f0[3])),
                                T.max(T.max(f0[4], f0[5]), T.max(f0[6], f0[7])),
                            )
                        else:
                            c_max = T.max(T.max(f0[0], f0[1]), T.max(f0[2], f0[3]))
                        upd = (c_max > m_cur) & (c_max > -1.0e30)
                        m_diff = T.if_then_else(upd & (m_cur > -1.0e30), (m_cur - c_max) * scale, 0.0)
                        alpha = T.if_then_else(m_cur > -1.0e30, T.exp2(m_diff), 0.0)
                        s_cur = T.if_then_else(upd, s_cur * alpha, s_cur)
                        m_cur = T.if_then_else(upd, c_max, m_cur)
                        m_scaled = T.if_then_else(upd, c_max * scale, m_scaled)
                        a_hv = T.if_then_else(upd, hv_c, a_hv)
                        for u in T.unroll(VEC):
                            s_cur = s_cur + T.exp2(f0[u] * scale - m_scaled)

                    rem_hv = hv_start + n_full * THREADS + tid
                    if rem_hv < hv_end:
                        for u in T.vectorized(VEC):
                            x_cur0[u] = Logits[row, rem_hv, u]
                        for u in T.unroll(VEC):
                            f0[u] = T.Cast(accum, x_cur0[u])
                        if needs_sum_logits:
                            for u in T.unroll(VEC):
                                sl_cur = sl_cur + f0[u]
                        if VEC == 8:
                            c_max = T.max(
                                T.max(T.max(f0[0], f0[1]), T.max(f0[2], f0[3])),
                                T.max(T.max(f0[4], f0[5]), T.max(f0[6], f0[7])),
                            )
                        else:
                            c_max = T.max(T.max(f0[0], f0[1]), T.max(f0[2], f0[3]))
                        upd = (c_max > m_cur) & (c_max > -1.0e30)
                        m_diff = T.if_then_else(upd & (m_cur > -1.0e30), (m_cur - c_max) * scale, 0.0)
                        alpha = T.if_then_else(m_cur > -1.0e30, T.exp2(m_diff), 0.0)
                        s_cur = T.if_then_else(upd, s_cur * alpha, s_cur)
                        m_cur = T.if_then_else(upd, c_max, m_cur)
                        m_scaled = T.if_then_else(upd, c_max * scale, m_scaled)
                        a_hv = T.if_then_else(upd, rem_hv, a_hv)
                        for u in T.unroll(VEC):
                            s_cur = s_cur + T.exp2(f0[u] * scale - m_scaled)

                t_max_s[tid] = m_cur
                t_sum_s[tid] = s_cur
                t_hv_s[tid] = a_hv
                if needs_sum_logits:
                    t_sum_l_s[tid] = sl_cur
                T.sync_threads()

                if tid < 32:
                    rm = t_max_s[tid]
                    rhv = t_hv_s[tid]
                    if NUM_WARPS > 1:
                        for wk in T.serial(NUM_WARPS - 1):
                            idx_w = (wk + 1) * 32 + tid
                            vm = t_max_s[idx_w]
                            vhv = t_hv_s[idx_w]
                            take_w = (vm > rm) | ((vm == rm) & (vhv < rhv))
                            rhv = T.if_then_else(take_w, vhv, rhv)
                            rm = T.max(rm, vm)
                    w_max_s[tid] = rm
                    w_hv_s[tid] = rhv

                    rs = 0.0
                    if needs_sum_logits:
                        rsl = 0.0
                    for w_i in T.serial(NUM_WARPS):
                        idx_w = w_i * 32 + tid
                        vm = t_max_s[idx_w]
                        vs = t_sum_s[idx_w]
                        dw = T.if_then_else(vm > -1.0e30, (vm - rm) * scale, 0.0)
                        rs = rs + T.if_then_else(vm > -1.0e30, vs * T.exp2(dw), 0.0)
                        if needs_sum_logits:
                            rsl = rsl + t_sum_l_s[idx_w]
                    w_sum_s[tid] = rs
                    if needs_sum_logits:
                        w_sum_l_s[tid] = rsl
                T.sync_threads()

                if tid == 0:
                    gm = w_max_s[0]
                    ghv = w_hv_s[0]
                    for lk in T.serial(31):
                        lane = lk + 1
                        vm = w_max_s[lane]
                        vhv = w_hv_s[lane]
                        take_l = (vm > gm) | ((vm == gm) & (vhv < ghv))
                        ghv = T.if_then_else(take_l, vhv, ghv)
                        gm = T.max(gm, vm)
                    g_max_s[0] = gm
                    g_hv_s[0] = ghv
                T.sync_threads()

                if tid < 32:
                    gm_b = g_max_s[0]
                    vm_b = w_max_s[tid]
                    dl = T.if_then_else(vm_b > -1.0e30, (vm_b - gm_b) * scale, 0.0)
                    w_sum_s[tid] = T.if_then_else(vm_b > -1.0e30, w_sum_s[tid] * T.exp2(dl), 0.0)
                T.sync_threads()

                if tid == 0:
                    gm = g_max_s[0]
                    ghv = g_hv_s[0]
                    gs = 0.0
                    if needs_sum_logits:
                        gsl = 0.0
                    for lane in T.serial(32):
                        gs = gs + w_sum_s[lane]
                        if needs_sum_logits:
                            gsl = gsl + w_sum_l_s[lane]

                    PartMax[row, sp] = gm
                    PartSum[row, sp] = gs
                    PartHv[row, sp] = ghv
                    if needs_sum_logits:
                        PartSumL[row, sp] = gsl
            else:
                if tid == 0:
                    PartMax[row, sp] = -T.infinity(accum)
                    PartSum[row, sp] = 0.0
                    PartHv[row, sp] = HV
                    if needs_sum_logits:
                        PartSumL[row, sp] = 0.0

    return ce_fwd_splitv_part


def make_ce_fwd_splitv_reduce_prim_func(
    *,
    num_rows: int,
    vocab_size: int,
    split_v: int,
    dtype,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss: float = 0.0,
):
    """Build Stage-2 Split-V reducer ``@T.prim_func`` merging ``(N, SPLIT_V)`` partials into ``(Loss, Lse, Correct)``.

    One thread per row merges ``SPLIT_V`` L2-resident partials in registers, resolves the
    single winning 8-element vector ``Logits[row, g_hv, 0..VEC-1]`` for exact smallest-index
    argmax tie-breaking, and writes ``(Loss, Lse, Correct)`` in < 5 us.

    Buffer contract (``out_idx=None``):
        Inputs (0..6): ``Logits [N, HV, VEC]``, ``Targets [N]``, ``Weights [N]``,
            ``PartMax [N, SPLIT_V]``, ``PartSum [N, SPLIT_V]``, ``PartHv [N, SPLIT_V]``,
            ``PartSumL [SUM_L_N, SUM_L_S]``.
        Outputs (7..9): ``Loss [N]``, ``Lse [N]``, ``Correct [N]``.
    """
    import math

    ts = _dtype_str(dtype)
    accum = "float32"
    N, V = int(num_rows), int(vocab_size)
    SPLIT_V = max(2, int(split_v))
    VEC = 8 if ts in ("bfloat16", "float16") else 4
    HV = V // VEC
    THREADS = 128
    scale = 1.4426950408889634
    inv_scale = 1.0 / scale

    label_smoothing = float(label_smoothing)
    z_loss = float(z_loss)
    confidence = 1.0 - label_smoothing
    low_conf = (label_smoothing / (V - 1)) if V > 1 and label_smoothing > 0.0 else 0.0
    eff_target_w = confidence - low_conf
    if label_smoothing > 0.0:
        normalizing_constant = -(
            confidence * math.log(max(confidence, 1e-20)) + (V - 1) * low_conf * math.log(max(low_conf, 1e-20))
        )
    else:
        normalizing_constant = 0.0
    needs_sum_logits = label_smoothing > 0.0
    SUM_L_N = N if needs_sum_logits else 1
    SUM_L_S = SPLIT_V if needs_sum_logits else 1

    @T.prim_func
    def ce_fwd_splitv_reduce(
        Logits: T.Tensor((N, HV, VEC), ts),
        Targets: T.Tensor((N,), "int32"),
        Weights: T.Tensor((N,), accum),
        PartMax: T.Tensor((N, SPLIT_V), accum),
        PartSum: T.Tensor((N, SPLIT_V), accum),
        PartHv: T.Tensor((N, SPLIT_V), "int32"),
        PartSumL: T.Tensor((SUM_L_N, SUM_L_S), accum),
        Loss: T.Tensor((N,), accum),
        Lse: T.Tensor((N,), accum),
        Correct: T.Tensor((N,), accum),
    ):
        with T.Kernel(T.ceildiv(N, THREADS), threads=THREADS) as bx:
            tid = T.get_thread_binding(0)
            row = bx * THREADS + tid

            if not needs_sum_logits:
                _sl_ref = T.alloc_local((1,), accum)
                _sl_ref[0] = PartSumL[0, 0]

            g_max = T.alloc_var(accum)
            g_sum = T.alloc_var(accum)
            g_hv = T.alloc_var("int32")
            pred_id = T.alloc_var("int32")
            g_sum_l = T.alloc_var(accum)
            pm = T.alloc_var(accum)
            phv = T.alloc_var("int32")

            if row < N:
                w_row = Weights[row]
                if T.abs(w_row) > 0.0:
                    g_max = -T.infinity(accum)
                    g_hv = HV
                    # Splits are ordered monotonically by hv -> strict `pm > g_max`
                    # preserves exact smallest-hv tie-breaking across splits.
                    for sp in T.unroll(SPLIT_V):
                        pm = PartMax[row, sp]
                        phv = PartHv[row, sp]
                        if pm > g_max:
                            g_max = pm
                            g_hv = phv

                    g_sum = 0.0
                    g_sum_l = 0.0
                    for sp in T.unroll(SPLIT_V):
                        pm = PartMax[row, sp]
                        dp = T.if_then_else(pm > -1.0e30, (pm - g_max) * scale, 0.0)
                        g_sum = g_sum + T.if_then_else(pm > -1.0e30, PartSum[row, sp] * T.exp2(dp), 0.0)
                        if needs_sum_logits:
                            g_sum_l = g_sum_l + PartSumL[row, sp]

                    pred_id = V
                    if g_hv < HV:
                        for ur in T.unroll(VEC):
                            u = (VEC - 1) - ur
                            xv_w = T.Cast(accum, Logits[row, g_hv, u])
                            pred_id = T.if_then_else(xv_w >= g_max, g_hv * VEC + u, pred_id)

                    target = T.Cast("int32", Targets[row])
                    valid = T.if_then_else((target != ignore_index) & (w_row != 0.0), 1.0, 0.0)
                    safe_t = T.if_then_else((target >= 0) & (target < V), target, 0)
                    target_logit = T.Cast(accum, Logits[row, safe_t // VEC, safe_t % VEC])
                    lse_nat = g_max + T.log2(g_sum) * inv_scale
                    if needs_sum_logits:
                        base_loss = lse_nat - eff_target_w * target_logit - low_conf * g_sum_l - normalizing_constant
                    else:
                        base_loss = lse_nat - target_logit
                    z_term = z_loss * lse_nat * lse_nat
                    Loss[row] = valid * w_row * (base_loss + z_term)
                    Lse[row] = lse_nat
                    Correct[row] = valid * T.if_then_else(pred_id == target, 1.0, 0.0)
                else:
                    Loss[row] = 0.0
                    Lse[row] = 0.0
                    Correct[row] = 0.0

    return ce_fwd_splitv_reduce


def make_ce_bwd_prim_func(
    *,
    num_rows: int,
    vocab_size: int,
    block_v: int,
    dtype,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss: float = 0.0,
    block_m: int = 1,
    threads: int = 256,
    use_vec_3d: bool = False,
):
    """Build the cross-entropy backward (``dlogits``) ``@T.prim_func``.

    Reads ``Logits`` + per-row ``Lse`` and writes
    ``DLogits = weight * dy * (z_mult · softmax - low_conf - eff_target_w · onehot)``
    where ``z_mult = 1 + 2·z_loss·lse`` and ``softmax[v] = exp(logits[v] - lse)``.

    Dispatches at Python factory level to flat, shallow-nested ``@T.prim_func``
    builders (keeping TileLang eager AST block depth well below CPython's
    20-block static nesting limit):
      * ``ce_bwd_3d_quad``: zero-copy 3D ``(N, HV, VEC)`` 4-way quad
        ``LDG.E.128``/``STG.E.128`` interior CTAs (15/16 on Qwen4 ``V=248,320``,
        9/10 on Qwen3.5 ``V=151,936``, 100% on Nem35 ``V=131,072`` and Kimi-K3
        ``V=163,840``) with CTA-uniform target-range skipping + vectorized tail.
      * ``ce_bwd_3d_general``: zero-copy 3D ``(N, HV, VEC)`` 128-bit vectorized
        builder for smaller ``V`` (``chunks_per_cta in {1, 2}``).
      * ``ce_bwd_2d_scalar``: 2D ``(N, V)`` builder for odd/unaligned ``V`` or
        direct 2D callers.

    Places ``ceildiv(N, BM)`` on ``gridDim.x`` so ``N > 65535`` never hits
    CUDA's ``gridDim.y <= 65535`` limit.
    """
    del block_v
    ts = _dtype_str(dtype)
    accum = "float32"
    N, V = int(num_rows), int(vocab_size)
    BM = max(1, int(block_m))
    THREADS = max(32, int(threads))
    VEC = 8 if ts in ("bfloat16", "float16") else 4
    CHUNK_V = THREADS * VEC
    V_VEC_ALIGNED = (V % VEC) == 0
    USE_3D = bool(use_vec_3d) and V_VEC_ALIGNED
    HV = V // VEC if USE_3D else 1
    NUM_V_TILES = (V + CHUNK_V - 1) // CHUNK_V
    scale = 1.4426950408889634

    if NUM_V_TILES >= 32:
        chunks_per_cta = 8
    elif NUM_V_TILES >= 8:
        chunks_per_cta = 4
    elif NUM_V_TILES >= 2:
        chunks_per_cta = 2
    else:
        chunks_per_cta = 1
    grid_v = (NUM_V_TILES + chunks_per_cta - 1) // chunks_per_cta
    cta_v_span = chunks_per_cta * CHUNK_V
    QUAD_INTERIOR = USE_3D and (chunks_per_cta >= 4) and ((chunks_per_cta % 4) == 0)
    num_chunk_quads = chunks_per_cta // 4

    label_smoothing = float(label_smoothing)
    z_loss = float(z_loss)
    has_extra_terms = (label_smoothing > 0.0) or (z_loss > 0.0)
    confidence = 1.0 - label_smoothing
    low_conf = (label_smoothing / (V - 1)) if V > 1 and label_smoothing > 0.0 else 0.0
    eff_target_w = confidence - low_conf

    if QUAD_INTERIOR:

        @T.prim_func
        def ce_bwd_3d_quad(
            Logits: T.Tensor((N, HV, VEC), ts),
            Lse: T.Tensor((N,), accum),
            Targets: T.Tensor((N,), "int32"),
            Weights: T.Tensor((N,), accum),
            DY: T.Tensor((N,), accum),
            DLogits: T.Tensor((N, HV, VEC), ts),
        ):
            with T.Kernel(T.ceildiv(N, BM), grid_v, threads=THREADS) as (bx, vg):
                tid = T.get_thread_binding(0)
                x_loc0 = T.alloc_local((VEC,), ts)
                x_loc1 = T.alloc_local((VEC,), ts)
                x_loc2 = T.alloc_local((VEC,), ts)
                x_loc3 = T.alloc_local((VEC,), ts)
                y_loc0 = T.alloc_local((VEC,), ts)
                y_loc1 = T.alloc_local((VEC,), ts)
                y_loc2 = T.alloc_local((VEC,), ts)
                y_loc3 = T.alloc_local((VEC,), ts)

                cta_v_start = vg * cta_v_span
                cta_v_end = cta_v_start + cta_v_span
                vg_chunk_base = vg * chunks_per_cta
                is_interior = cta_v_end <= V
                is_tail = cta_v_end > V

                for m_i in T.serial(BM):
                    row = bx * BM + m_i
                    with T.If(row < N):
                        with T.Then():
                            target = T.Cast("int32", Targets[row])
                            weight = Weights[row]
                            dy = DY[row]
                            valid = T.if_then_else((target != ignore_index) & (weight != 0.0), 1.0, 0.0)
                            factor = valid * weight * dy
                            safe_t = T.if_then_else((target >= 0) & (target < V), target, -1)
                            lse_val = Lse[row]
                            lse_scaled = lse_val * scale
                            z_mult = 1.0 + 2.0 * z_loss * lse_val

                            is_nz = T.abs(factor) > 0.0
                            is_zero = T.abs(factor) <= 0.0
                            in_rng = (safe_t >= cta_v_start) & (safe_t < cta_v_end)
                            out_rng = (safe_t < cta_v_start) | (safe_t >= cta_v_end)

                            # Hot path: interior CTA without target (e.g. 14/16 CTAs on Qwen4,
                            # 8/10 on Qwen3.5, 7/8 on Nem35) -> 4-way quad LDG.E.128 / STG.E.128.
                            with T.If(is_interior & is_nz & out_rng):
                                with T.Then():
                                    for cq in T.serial(num_chunk_quads):
                                        vx0 = vg_chunk_base + cq * 4
                                        hv0 = vx0 * THREADS + tid
                                        hv1 = hv0 + THREADS
                                        hv2 = hv1 + THREADS
                                        hv3 = hv2 + THREADS
                                        for u in T.vectorized(VEC):
                                            x_loc0[u] = Logits[row, hv0, u]
                                        for u in T.vectorized(VEC):
                                            x_loc1[u] = Logits[row, hv1, u]
                                        for u in T.vectorized(VEC):
                                            x_loc2[u] = Logits[row, hv2, u]
                                        for u in T.vectorized(VEC):
                                            x_loc3[u] = Logits[row, hv3, u]
                                        for u in T.unroll(VEC):
                                            p0 = T.exp2(T.Cast(accum, x_loc0[u]) * scale - lse_scaled)
                                            p1 = T.exp2(T.Cast(accum, x_loc1[u]) * scale - lse_scaled)
                                            p2 = T.exp2(T.Cast(accum, x_loc2[u]) * scale - lse_scaled)
                                            p3 = T.exp2(T.Cast(accum, x_loc3[u]) * scale - lse_scaled)
                                            if has_extra_terms:
                                                y_loc0[u] = T.Cast(ts, factor * (z_mult * p0 - low_conf))
                                                y_loc1[u] = T.Cast(ts, factor * (z_mult * p1 - low_conf))
                                                y_loc2[u] = T.Cast(ts, factor * (z_mult * p2 - low_conf))
                                                y_loc3[u] = T.Cast(ts, factor * (z_mult * p3 - low_conf))
                                            else:
                                                y_loc0[u] = T.Cast(ts, factor * p0)
                                                y_loc1[u] = T.Cast(ts, factor * p1)
                                                y_loc2[u] = T.Cast(ts, factor * p2)
                                                y_loc3[u] = T.Cast(ts, factor * p3)
                                        for u in T.vectorized(VEC):
                                            DLogits[row, hv0, u] = y_loc0[u]
                                        for u in T.vectorized(VEC):
                                            DLogits[row, hv1, u] = y_loc1[u]
                                        for u in T.vectorized(VEC):
                                            DLogits[row, hv2, u] = y_loc2[u]
                                        for u in T.vectorized(VEC):
                                            DLogits[row, hv3, u] = y_loc3[u]

                            # Interior CTA containing target: 4-way quad with onehot subtraction.
                            with T.If(is_interior & is_nz & in_rng):
                                with T.Then():
                                    for cq in T.serial(num_chunk_quads):
                                        vx0 = vg_chunk_base + cq * 4
                                        hv0 = vx0 * THREADS + tid
                                        hv1 = hv0 + THREADS
                                        hv2 = hv1 + THREADS
                                        hv3 = hv2 + THREADS
                                        base0 = hv0 * VEC
                                        base1 = hv1 * VEC
                                        base2 = hv2 * VEC
                                        base3 = hv3 * VEC
                                        for u in T.vectorized(VEC):
                                            x_loc0[u] = Logits[row, hv0, u]
                                        for u in T.vectorized(VEC):
                                            x_loc1[u] = Logits[row, hv1, u]
                                        for u in T.vectorized(VEC):
                                            x_loc2[u] = Logits[row, hv2, u]
                                        for u in T.vectorized(VEC):
                                            x_loc3[u] = Logits[row, hv3, u]
                                        for u in T.unroll(VEC):
                                            p0 = T.exp2(T.Cast(accum, x_loc0[u]) * scale - lse_scaled)
                                            oh0 = T.if_then_else((base0 + u) == safe_t, 1.0, 0.0)
                                            p1 = T.exp2(T.Cast(accum, x_loc1[u]) * scale - lse_scaled)
                                            oh1 = T.if_then_else((base1 + u) == safe_t, 1.0, 0.0)
                                            p2 = T.exp2(T.Cast(accum, x_loc2[u]) * scale - lse_scaled)
                                            oh2 = T.if_then_else((base2 + u) == safe_t, 1.0, 0.0)
                                            p3 = T.exp2(T.Cast(accum, x_loc3[u]) * scale - lse_scaled)
                                            oh3 = T.if_then_else((base3 + u) == safe_t, 1.0, 0.0)
                                            if has_extra_terms:
                                                y_loc0[u] = T.Cast(
                                                    ts, factor * (z_mult * p0 - low_conf - eff_target_w * oh0)
                                                )
                                                y_loc1[u] = T.Cast(
                                                    ts, factor * (z_mult * p1 - low_conf - eff_target_w * oh1)
                                                )
                                                y_loc2[u] = T.Cast(
                                                    ts, factor * (z_mult * p2 - low_conf - eff_target_w * oh2)
                                                )
                                                y_loc3[u] = T.Cast(
                                                    ts, factor * (z_mult * p3 - low_conf - eff_target_w * oh3)
                                                )
                                            else:
                                                y_loc0[u] = T.Cast(ts, factor * (p0 - oh0))
                                                y_loc1[u] = T.Cast(ts, factor * (p1 - oh1))
                                                y_loc2[u] = T.Cast(ts, factor * (p2 - oh2))
                                                y_loc3[u] = T.Cast(ts, factor * (p3 - oh3))
                                        for u in T.vectorized(VEC):
                                            DLogits[row, hv0, u] = y_loc0[u]
                                        for u in T.vectorized(VEC):
                                            DLogits[row, hv1, u] = y_loc1[u]
                                        for u in T.vectorized(VEC):
                                            DLogits[row, hv2, u] = y_loc2[u]
                                        for u in T.vectorized(VEC):
                                            DLogits[row, hv3, u] = y_loc3[u]

                            # Masked / zero-weight interior CTA: skip Logits reads, write zeros.
                            with T.If(is_interior & is_zero):
                                with T.Then():
                                    for u in T.unroll(VEC):
                                        y_loc0[u] = T.Cast(ts, 0.0)
                                    for cq in T.serial(num_chunk_quads):
                                        vx0 = vg_chunk_base + cq * 4
                                        hv0 = vx0 * THREADS + tid
                                        for u in T.vectorized(VEC):
                                            DLogits[row, hv0, u] = y_loc0[u]
                                        for u in T.vectorized(VEC):
                                            DLogits[row, hv0 + THREADS, u] = y_loc0[u]
                                        for u in T.vectorized(VEC):
                                            DLogits[row, hv0 + 2 * THREADS, u] = y_loc0[u]
                                        for u in T.vectorized(VEC):
                                            DLogits[row, hv0 + 3 * THREADS, u] = y_loc0[u]

                            # Single tail CTA when V is not a multiple of cta_v_span (e.g. Qwen3.5, Qwen4).
                            with T.If(is_tail & is_nz):
                                with T.Then():
                                    for ci in T.serial(chunks_per_cta):
                                        hv = (vg_chunk_base + ci) * THREADS + tid
                                        with T.If(hv < HV):
                                            with T.Then():
                                                base = hv * VEC
                                                for u in T.vectorized(VEC):
                                                    x_loc0[u] = Logits[row, hv, u]
                                                for u in T.unroll(VEC):
                                                    prob = T.exp2(T.Cast(accum, x_loc0[u]) * scale - lse_scaled)
                                                    onehot = T.if_then_else((base + u) == safe_t, 1.0, 0.0)
                                                    grad_v = factor * (z_mult * prob - low_conf - eff_target_w * onehot)
                                                    y_loc0[u] = T.Cast(ts, grad_v)
                                                for u in T.vectorized(VEC):
                                                    DLogits[row, hv, u] = y_loc0[u]

                            with T.If(is_tail & is_zero):
                                with T.Then():
                                    for u in T.unroll(VEC):
                                        y_loc0[u] = T.Cast(ts, 0.0)
                                    for ci in T.serial(chunks_per_cta):
                                        hv = (vg_chunk_base + ci) * THREADS + tid
                                        with T.If(hv < HV):
                                            with T.Then():
                                                for u in T.vectorized(VEC):
                                                    DLogits[row, hv, u] = y_loc0[u]

        return ce_bwd_3d_quad

    if USE_3D:

        @T.prim_func
        def ce_bwd_3d_general(
            Logits: T.Tensor((N, HV, VEC), ts),
            Lse: T.Tensor((N,), accum),
            Targets: T.Tensor((N,), "int32"),
            Weights: T.Tensor((N,), accum),
            DY: T.Tensor((N,), accum),
            DLogits: T.Tensor((N, HV, VEC), ts),
        ):
            with T.Kernel(T.ceildiv(N, BM), grid_v, threads=THREADS) as (bx, vg):
                tid = T.get_thread_binding(0)
                x_loc0 = T.alloc_local((VEC,), ts)
                y_loc0 = T.alloc_local((VEC,), ts)
                vg_chunk_base = vg * chunks_per_cta

                for m_i in T.serial(BM):
                    row = bx * BM + m_i
                    with T.If(row < N):
                        with T.Then():
                            target = T.Cast("int32", Targets[row])
                            weight = Weights[row]
                            dy = DY[row]
                            valid = T.if_then_else((target != ignore_index) & (weight != 0.0), 1.0, 0.0)
                            factor = valid * weight * dy
                            safe_t = T.if_then_else((target >= 0) & (target < V), target, -1)
                            lse_val = Lse[row]
                            lse_scaled = lse_val * scale
                            z_mult = 1.0 + 2.0 * z_loss * lse_val

                            with T.If(T.abs(factor) > 0.0):
                                with T.Then():
                                    for ci in T.serial(chunks_per_cta):
                                        hv = (vg_chunk_base + ci) * THREADS + tid
                                        with T.If(hv < HV):
                                            with T.Then():
                                                base = hv * VEC
                                                for u in T.vectorized(VEC):
                                                    x_loc0[u] = Logits[row, hv, u]
                                                for u in T.unroll(VEC):
                                                    prob = T.exp2(T.Cast(accum, x_loc0[u]) * scale - lse_scaled)
                                                    onehot = T.if_then_else((base + u) == safe_t, 1.0, 0.0)
                                                    grad_v = factor * (z_mult * prob - low_conf - eff_target_w * onehot)
                                                    y_loc0[u] = T.Cast(ts, grad_v)
                                                for u in T.vectorized(VEC):
                                                    DLogits[row, hv, u] = y_loc0[u]

                            with T.If(T.abs(factor) <= 0.0):
                                with T.Then():
                                    for u in T.unroll(VEC):
                                        y_loc0[u] = T.Cast(ts, 0.0)
                                    for ci in T.serial(chunks_per_cta):
                                        hv = (vg_chunk_base + ci) * THREADS + tid
                                        with T.If(hv < HV):
                                            with T.Then():
                                                for u in T.vectorized(VEC):
                                                    DLogits[row, hv, u] = y_loc0[u]

        return ce_bwd_3d_general

    @T.prim_func
    def ce_bwd_2d_scalar(
        Logits: T.Tensor((N, V), ts),
        Lse: T.Tensor((N,), accum),
        Targets: T.Tensor((N,), "int32"),
        Weights: T.Tensor((N,), accum),
        DY: T.Tensor((N,), accum),
        DLogits: T.Tensor((N, V), ts),
    ):
        with T.Kernel(T.ceildiv(N, BM), grid_v, threads=THREADS) as (bx, vg):
            tid = T.get_thread_binding(0)
            vg_chunk_base = vg * chunks_per_cta

            for m_i in T.serial(BM):
                row = bx * BM + m_i
                with T.If(row < N):
                    with T.Then():
                        target = T.Cast("int32", Targets[row])
                        weight = Weights[row]
                        dy = DY[row]
                        valid = T.if_then_else((target != ignore_index) & (weight != 0.0), 1.0, 0.0)
                        factor = valid * weight * dy
                        safe_t = T.if_then_else((target >= 0) & (target < V), target, -1)
                        lse_val = Lse[row]
                        lse_scaled = lse_val * scale
                        z_mult = 1.0 + 2.0 * z_loss * lse_val

                        with T.If(T.abs(factor) > 0.0):
                            with T.Then():
                                for ci in T.serial(chunks_per_cta):
                                    base = (vg_chunk_base + ci) * CHUNK_V + tid * VEC
                                    for u in T.unroll(VEC):
                                        v_idx = base + u
                                        if v_idx < V:
                                            prob = T.exp2(T.Cast(accum, Logits[row, v_idx]) * scale - lse_scaled)
                                            onehot = T.if_then_else(v_idx == safe_t, 1.0, 0.0)
                                            grad_v = factor * (z_mult * prob - low_conf - eff_target_w * onehot)
                                            DLogits[row, v_idx] = T.Cast(ts, grad_v)

                        with T.If(T.abs(factor) <= 0.0):
                            with T.Then():
                                for ci in T.serial(chunks_per_cta):
                                    base = (vg_chunk_base + ci) * CHUNK_V + tid * VEC
                                    for u in T.unroll(VEC):
                                        v_idx = base + u
                                        if v_idx < V:
                                            DLogits[row, v_idx] = T.Cast(ts, 0.0)

    return ce_bwd_2d_scalar


def make_ce_fwd_dense_prim_func(
    *,
    num_rows: int,
    vocab_size: int,
    block_v: int,
    dtype,
    z_loss: float = 0.0,
    block_m: int = 1,
    threads: int = 128,
    num_stages: int = 2,
):
    """Dense-target cross-entropy forward.

    For soft targets where each ``SoftTargets[n, :]`` is a full
    probability distribution over the vocab (e.g. distillation teacher
    softmax, manual one-hot with label smoothing, mixup/cutmix). Reads
    ``Logits`` + ``SoftTargets`` together and writes
    ``Loss[n] = weight[n] · (lse - Σ_v target[n,v] · logits[n,v] + z_loss · lse²)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    N, V = int(num_rows), int(vocab_size)
    BV = int(block_v)
    BM = int(block_m)
    scale = 1.4426950408889634
    inv_scale = 1.0 / scale
    z_loss = float(z_loss)
    num_chunks = (V + BV - 1) // BV
    v_aligned = (V % BV) == 0
    eff_stages = int(num_stages) if (num_chunks >= 2 and int(num_stages) >= 2) else 1
    use_pipeline = eff_stages >= 2

    @T.prim_func
    def ce_fwd_dense(
        Logits: T.Tensor((N, V), ts),
        SoftTargets: T.Tensor((N, V), ts),
        Weights: T.Tensor((N,), accum),
        Loss: T.Tensor((N,), accum),
        Lse: T.Tensor((N,), accum),
    ):
        with T.Kernel(T.ceildiv(N, BM), threads=threads) as bx:
            x_smem = T.alloc_shared((BM, BV), ts)
            t_smem = T.alloc_shared((BM, BV), ts)
            x_local = T.alloc_fragment((BM, BV), accum)
            max_x = T.alloc_fragment((BM,), accum)
            max_scaled = T.alloc_fragment((BM,), accum)
            sum_exp = T.alloc_fragment((BM,), accum)
            sum_pt_x = T.alloc_fragment((BM,), accum)
            running_max = T.alloc_fragment((BM,), accum)
            running_sum = T.alloc_fragment((BM,), accum)
            inner = T.alloc_fragment((BM,), accum)

            T.fill(running_max, -T.infinity(accum))
            T.fill(running_sum, 0.0)
            T.fill(inner, 0.0)

            if use_pipeline:
                for k in T.Pipelined(num_chunks, num_stages=eff_stages):
                    T.copy(Logits[bx * BM, k * BV], x_smem)
                    T.copy(SoftTargets[bx * BM, k * BV], t_smem)
                    if v_aligned:
                        for i, j in T.Parallel(BM, BV):
                            x_local[i, j] = T.Cast(accum, x_smem[i, j])
                    else:
                        for i, j in T.Parallel(BM, BV):
                            v_idx = k * BV + j
                            x_local[i, j] = T.if_then_else(
                                v_idx < V,
                                T.Cast(accum, x_smem[i, j]),
                                -T.infinity(accum),
                            )
                    T.reduce_max(x_local, max_x, dim=1, clear=True)
                    for i in T.Parallel(BM):
                        m_prev_i = running_max[i]
                        m_new_i = T.max(m_prev_i, max_x[i])
                        alpha_i = T.if_then_else(m_prev_i > -3.0e38, T.exp2((m_prev_i - m_new_i) * scale), 0.0)
                        running_sum[i] = running_sum[i] * alpha_i
                        running_max[i] = m_new_i
                        max_scaled[i] = m_new_i * scale
                    if v_aligned:
                        for i, j in T.Parallel(BM, BV):
                            x_local[i, j] = T.exp2(x_local[i, j] * scale - max_scaled[i])
                    else:
                        for i, j in T.Parallel(BM, BV):
                            v_idx = k * BV + j
                            x_local[i, j] = T.if_then_else(
                                v_idx < V,
                                T.exp2(x_local[i, j] * scale - max_scaled[i]),
                                0.0,
                            )
                    T.reduce_sum(x_local, sum_exp, dim=1, clear=True)
                    for i in T.Parallel(BM):
                        running_sum[i] = running_sum[i] + sum_exp[i]
                    for i, j in T.Parallel(BM, BV):
                        v_idx = k * BV + j
                        if v_aligned:
                            x_local[i, j] = T.Cast(accum, t_smem[i, j]) * T.Cast(accum, x_smem[i, j])
                        else:
                            x_local[i, j] = T.if_then_else(
                                v_idx < V,
                                T.Cast(accum, t_smem[i, j]) * T.Cast(accum, x_smem[i, j]),
                                0.0,
                            )
                    T.reduce_sum(x_local, sum_pt_x, dim=1, clear=True)
                    for i in T.Parallel(BM):
                        inner[i] = inner[i] + sum_pt_x[i]
            else:
                for k in T.serial(num_chunks):
                    T.copy(Logits[bx * BM, k * BV], x_smem)
                    T.copy(SoftTargets[bx * BM, k * BV], t_smem)
                    if v_aligned:
                        for i, j in T.Parallel(BM, BV):
                            x_local[i, j] = T.Cast(accum, x_smem[i, j])
                    else:
                        for i, j in T.Parallel(BM, BV):
                            v_idx = k * BV + j
                            x_local[i, j] = T.if_then_else(
                                v_idx < V,
                                T.Cast(accum, x_smem[i, j]),
                                -T.infinity(accum),
                            )
                    T.reduce_max(x_local, max_x, dim=1, clear=True)
                    for i in T.Parallel(BM):
                        m_prev_i = running_max[i]
                        m_new_i = T.max(m_prev_i, max_x[i])
                        alpha_i = T.if_then_else(m_prev_i > -3.0e38, T.exp2((m_prev_i - m_new_i) * scale), 0.0)
                        running_sum[i] = running_sum[i] * alpha_i
                        running_max[i] = m_new_i
                        max_scaled[i] = m_new_i * scale
                    if v_aligned:
                        for i, j in T.Parallel(BM, BV):
                            x_local[i, j] = T.exp2(x_local[i, j] * scale - max_scaled[i])
                    else:
                        for i, j in T.Parallel(BM, BV):
                            v_idx = k * BV + j
                            x_local[i, j] = T.if_then_else(
                                v_idx < V,
                                T.exp2(x_local[i, j] * scale - max_scaled[i]),
                                0.0,
                            )
                    T.reduce_sum(x_local, sum_exp, dim=1, clear=True)
                    for i in T.Parallel(BM):
                        running_sum[i] = running_sum[i] + sum_exp[i]
                    for i, j in T.Parallel(BM, BV):
                        v_idx = k * BV + j
                        if v_aligned:
                            x_local[i, j] = T.Cast(accum, t_smem[i, j]) * T.Cast(accum, x_smem[i, j])
                        else:
                            x_local[i, j] = T.if_then_else(
                                v_idx < V,
                                T.Cast(accum, t_smem[i, j]) * T.Cast(accum, x_smem[i, j]),
                                0.0,
                            )
                    T.reduce_sum(x_local, sum_pt_x, dim=1, clear=True)
                    for i in T.Parallel(BM):
                        inner[i] = inner[i] + sum_pt_x[i]

            for i in T.Parallel(BM):
                row = bx * BM + i
                if row < N:
                    weight = Weights[row]
                    valid = T.if_then_else(weight != 0.0, 1.0, 0.0)
                    lse_nat = running_max[i] + T.log2(running_sum[i]) * inv_scale
                    base = lse_nat - inner[i]
                    z_term = z_loss * lse_nat * lse_nat
                    Loss[row] = valid * weight * (base + z_term)
                    Lse[row] = lse_nat

    return ce_fwd_dense


def make_ce_bwd_dense_prim_func(
    *,
    num_rows: int,
    vocab_size: int,
    block_v: int,
    dtype,
    z_loss: float = 0.0,
    block_m: int = 1,
    threads: int = 128,
):
    """Dense-target cross-entropy backward.

    Writes ``DLogits = factor · (z_mult · softmax - soft_target)`` where
    ``factor = weight · dy``, ``z_mult = 1 + 2·z_loss·lse``,
    ``softmax[v] = exp(logits[v] - lse)``. Reads ``Logits`` and
    ``SoftTargets`` (2 N·V reads + 1 N·V write).
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    N, V = int(num_rows), int(vocab_size)
    BV = int(block_v)
    BM = int(block_m)
    scale = 1.4426950408889634
    z_loss = float(z_loss)
    has_z_loss = z_loss > 0.0
    v_aligned = (V % BV) == 0

    @T.prim_func
    def ce_bwd_dense(
        Logits: T.Tensor((N, V), ts),
        SoftTargets: T.Tensor((N, V), ts),
        Lse: T.Tensor((N,), accum),
        Weights: T.Tensor((N,), accum),
        DY: T.Tensor((N,), accum),
        DLogits: T.Tensor((N, V), ts),
    ):
        with T.Kernel(T.ceildiv(N, BM), threads=threads) as bx:
            x_smem = T.alloc_shared((BM, BV), ts)
            t_smem = T.alloc_shared((BM, BV), ts)
            y_smem = T.alloc_shared((BM, BV), ts)
            factor = T.alloc_fragment((BM,), accum)
            lse_scaled = T.alloc_fragment((BM,), accum)
            if has_z_loss:
                z_mult = T.alloc_fragment((BM,), accum)

            for i in T.Parallel(BM):
                row = bx * BM + i
                row_ok = T.if_then_else(row < N, 1.0, 0.0)
                safe_row = T.if_then_else(row < N, row, 0)
                weight = Weights[safe_row]
                dy = DY[safe_row]
                valid = T.if_then_else(
                    row_ok * T.if_then_else(weight != 0.0, 1.0, 0.0) > 0.5,
                    1.0,
                    0.0,
                )
                factor[i] = valid * weight * dy
                lse_val = Lse[safe_row]
                lse_scaled[i] = lse_val * scale
                if has_z_loss:
                    z_mult[i] = 1.0 + 2.0 * z_loss * lse_val

            for k in T.serial(T.ceildiv(V, BV)):
                T.copy(Logits[bx * BM, k * BV], x_smem)
                T.copy(SoftTargets[bx * BM, k * BV], t_smem)
                for i, j in T.Parallel(BM, BV):
                    v_idx = k * BV + j
                    prob = T.exp2(T.Cast(accum, x_smem[i, j]) * scale - lse_scaled[i])
                    t_val = T.Cast(accum, t_smem[i, j])
                    if has_z_loss:
                        grad_v = factor[i] * (z_mult[i] * prob - t_val)
                    else:
                        grad_v = factor[i] * (prob - t_val)
                    if not v_aligned:
                        grad_v = T.if_then_else(v_idx < V, grad_v, 0.0)
                    y_smem[i, j] = T.Cast(ts, grad_v)
                T.copy(y_smem, DLogits[bx * BM, k * BV])

    return ce_bwd_dense


def make_ce_partial_stats_prim_func(
    *,
    num_rows: int,
    vocab_local: int,
    block_v: int,
    dtype,
    threads: int = 128,
):
    """Build the per-shard stats kernel used by vocab-parallel CE.

    For each row of the local ``(N, V_local)`` shard, emit:
        local_max[n]          = max_v  logits_local[n, v]
        local_sum_exp[n]      = sum_v  exp(logits_local[n, v] - local_max[n])
        local_target_logit[n] = logits_local[n, target[n] - vocab_start]
                                if vocab_start <= target[n] < vocab_start + V_local
                                else 0

    The wrapper consumes these with ``pmax`` / ``psum`` over the TP mesh
    axis to produce the global ``(max, sum_exp, target_logit)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    N, V = num_rows, vocab_local
    BV = block_v
    neg_inf = -3.4028234663852886e38

    @T.prim_func
    def ce_partial_stats(
        Logits: T.Tensor((N, V), ts),
        Targets: T.Tensor((N,), "int32"),
        VocabStart: T.Tensor((1,), "int32"),
        LocalMax: T.Tensor((N,), accum),
        LocalSumExp: T.Tensor((N,), accum),
        LocalTargetLogit: T.Tensor((N,), accum),
    ):
        with T.Kernel(N, threads=threads) as bx:
            chunk = T.alloc_fragment((BV,), accum)
            chunk_red = T.alloc_fragment((1,), accum)
            max_buf = T.alloc_fragment((1,), accum)
            sum_buf = T.alloc_fragment((1,), accum)
            _ts_ref = T.alloc_fragment((1,), ts)

            v_start = T.Cast("int32", VocabStart[0])
            target = T.Cast("int32", Targets[bx])
            local_idx_raw = target - v_start
            is_local = (local_idx_raw >= 0) & (local_idx_raw < V)
            safe_local_idx = T.if_then_else(is_local, local_idx_raw, 0)

            max_buf[0] = neg_inf
            for vi in T.Pipelined(T.ceildiv(V, BV), num_stages=2):
                for j in T.Parallel(BV):
                    v_idx = vi * BV + j
                    chunk[j] = T.if_then_else(
                        v_idx < V,
                        T.Cast(accum, Logits[bx, v_idx]),
                        neg_inf,
                    )
                T.reduce_max(chunk, chunk_red, dim=0, clear=True)
                max_buf[0] = T.max(max_buf[0], chunk_red[0])

            sum_buf[0] = 0.0
            for vi in T.Pipelined(T.ceildiv(V, BV), num_stages=2):
                for j in T.Parallel(BV):
                    v_idx = vi * BV + j
                    chunk[j] = T.if_then_else(
                        v_idx < V,
                        T.exp(T.Cast(accum, Logits[bx, v_idx]) - max_buf[0]),
                        0.0,
                    )
                T.reduce_sum(chunk, chunk_red, dim=0, clear=True)
                sum_buf[0] = sum_buf[0] + chunk_red[0]

            LocalMax[bx] = max_buf[0]
            LocalSumExp[bx] = sum_buf[0]
            LocalTargetLogit[bx] = T.if_then_else(
                is_local,
                T.Cast(accum, Logits[bx, safe_local_idx]),
                0.0,
            )

    return ce_partial_stats


def make_ce_dlogits_prim_func(
    *,
    num_rows: int,
    vocab_local: int,
    block_v: int,
    dtype,
    threads: int = 128,
):
    """Build the per-shard dlogits writer used by vocab-parallel CE.

    Given the **global** ``max`` and ``sum_exp`` per row (produced by the
    pmax/psum reductions over the TP axis), write the local gradient slab:

        dlogits_local[n, v] = weight[n] * (
            exp(logits_local[n, v] - global_max[n]) / global_sum_exp[n]
            - 1{target[n] - vocab_start == v}
        )

    Rows whose ``weight`` is zero produce a zero gradient row.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    N, V = num_rows, vocab_local
    BV = block_v

    @T.prim_func
    def ce_dlogits(
        Logits: T.Tensor((N, V), ts),
        GlobalMax: T.Tensor((N,), accum),
        GlobalSumExp: T.Tensor((N,), accum),
        Targets: T.Tensor((N,), "int32"),
        VocabStart: T.Tensor((1,), "int32"),
        Weights: T.Tensor((N,), accum),
        DLogits: T.Tensor((N, V), ts),
    ):
        with T.Kernel(N, threads=threads) as bx:
            weight = Weights[bx]
            valid = T.if_then_else(weight != 0.0, 1.0, 0.0)

            v_start = T.Cast("int32", VocabStart[0])
            target = T.Cast("int32", Targets[bx])
            local_idx_raw = target - v_start
            is_local = (local_idx_raw >= 0) & (local_idx_raw < V)
            safe_local_idx = T.if_then_else(is_local, local_idx_raw, -1)

            g_max = GlobalMax[bx]
            g_se = GlobalSumExp[bx]
            inv_g_se = 1.0 / g_se

            for vi in T.serial(T.ceildiv(V, BV)):
                for j in T.Parallel(BV):
                    v_idx = vi * BV + j
                    if v_idx < V:
                        prob = T.exp(T.Cast(accum, Logits[bx, v_idx]) - g_max) * inv_g_se
                        onehot = T.if_then_else(
                            is_local & (v_idx == safe_local_idx),
                            1.0,
                            0.0,
                        )
                        DLogits[bx, v_idx] = T.Cast(ts, valid * weight * (prob - onehot))

    return ce_dlogits
