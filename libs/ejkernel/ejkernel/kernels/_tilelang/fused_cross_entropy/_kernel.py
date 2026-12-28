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
    REM_START = NUM_FULL_CHUNKS * CHUNK_V
    HAS_REM = (V % CHUNK_V) != 0
    V_VEC_ALIGNED = (V % VEC) == 0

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

    @T.prim_func
    def ce_fwd(
        Logits: T.Tensor((N, V), ts),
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
                                        if V_VEC_ALIGNED:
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
                                    if V_VEC_ALIGNED:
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

                                if HAS_REM:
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
):
    """Build the cross-entropy backward (``dlogits``) ``@T.prim_func``.

    Reads ``Logits`` + per-row ``Lse`` and writes
    ``DLogits = weight * dy * (z_mult · softmax - low_conf - eff_target_w · onehot)``
    where ``z_mult = 1 + 2·z_loss·lse`` and ``softmax[v] = exp(logits[v] - lse)``.

    Optimised for Blackwell B300 / Hopper HBM bandwidth:
      * **Zero SMEM & zero CTA barriers**: streams ``VEC`` contiguous elements
        per thread (8 bf16/fp16 or 4 fp32 = 16 B) directly from HBM via 128-bit
        ``LDG.E.128`` -> registers -> ``T.exp2`` -> 128-bit ``STG.E.128``.
      * Groups ``chunks_per_cta`` vocab tiles per CTA (8 tiles of 2048 = 16K
        vocab elements for ``V=131072``) so per-row metadata is loaded once per
        16K elements while keeping ~32K active CTAs for full SM saturation.
      * Skips ``Logits`` reads altogether for masked/zero-weight rows, writing
        zeros via 128-bit ``STG.E.128``.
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
    V_CHUNK_ALIGNED = (V % CHUNK_V) == 0
    NUM_V_TILES = (V + CHUNK_V - 1) // CHUNK_V
    scale = 1.4426950408889634

    chunks_per_cta = 1
    if NUM_V_TILES >= 32:
        for cand in (8, 4, 2):
            if NUM_V_TILES % cand == 0:
                chunks_per_cta = cand
                break
        else:
            chunks_per_cta = 4
    elif NUM_V_TILES >= 8:
        for cand in (4, 2):
            if NUM_V_TILES % cand == 0:
                chunks_per_cta = cand
                break
    grid_v = (NUM_V_TILES + chunks_per_cta - 1) // chunks_per_cta
    exact_v_groups = (NUM_V_TILES % chunks_per_cta) == 0
    aligned_fast_path = exact_v_groups and V_CHUNK_ALIGNED and V_VEC_ALIGNED
    pair_fast_path = aligned_fast_path and ((chunks_per_cta % 2) == 0)
    num_chunk_pairs = chunks_per_cta // 2
    cta_v_span = chunks_per_cta * CHUNK_V

    label_smoothing = float(label_smoothing)
    z_loss = float(z_loss)
    has_extra_terms = (label_smoothing > 0.0) or (z_loss > 0.0)
    confidence = 1.0 - label_smoothing
    low_conf = (label_smoothing / (V - 1)) if V > 1 and label_smoothing > 0.0 else 0.0
    eff_target_w = confidence - low_conf

    @T.prim_func
    def ce_bwd(
        Logits: T.Tensor((N, V), ts),
        Lse: T.Tensor((N,), accum),
        Targets: T.Tensor((N,), "int32"),
        Weights: T.Tensor((N,), accum),
        DY: T.Tensor((N,), accum),
        DLogits: T.Tensor((N, V), ts),
    ):
        with T.Kernel(grid_v, T.ceildiv(N, BM), threads=THREADS) as (vg, bx):
            tid = T.get_thread_binding(0)
            x_loc = T.alloc_local((VEC,), ts)
            y_loc = T.alloc_local((VEC,), ts)
            if pair_fast_path:
                x_loc1 = T.alloc_local((VEC,), ts)
                y_loc1 = T.alloc_local((VEC,), ts)
            cta_v_start = vg * cta_v_span
            cta_v_end = cta_v_start + cta_v_span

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
                        if has_extra_terms:
                            z_mult = 1.0 + 2.0 * z_loss * lse_val

                        with T.If(T.abs(factor) > 0.0):
                            with T.Then():
                                if pair_fast_path:
                                    # CTA-uniform check: 7 of 8 CTAs at V=131072 do not contain safe_t,
                                    # skipping all per-element v_idx==safe_t compares and subtractions.
                                    with T.If((safe_t >= cta_v_start) & (safe_t < cta_v_end)):
                                        with T.Then():
                                            for cp in T.serial(num_chunk_pairs):
                                                vx0 = vg * chunks_per_cta + cp * 2
                                                base0 = vx0 * CHUNK_V + tid * VEC
                                                base1 = base0 + CHUNK_V
                                                for u in T.vectorized(VEC):
                                                    x_loc[u] = Logits[row, base0 + u]
                                                for u in T.vectorized(VEC):
                                                    x_loc1[u] = Logits[row, base1 + u]
                                                for u in T.unroll(VEC):
                                                    v_idx = base0 + u
                                                    prob = T.exp2(T.Cast(accum, x_loc[u]) * scale - lse_scaled)
                                                    onehot = T.if_then_else(v_idx == safe_t, 1.0, 0.0)
                                                    if has_extra_terms:
                                                        grad_v = factor * (
                                                            z_mult * prob - low_conf - eff_target_w * onehot
                                                        )
                                                    else:
                                                        grad_v = factor * (prob - onehot)
                                                    y_loc[u] = T.Cast(ts, grad_v)
                                                for u in T.unroll(VEC):
                                                    v_idx = base1 + u
                                                    prob = T.exp2(T.Cast(accum, x_loc1[u]) * scale - lse_scaled)
                                                    onehot = T.if_then_else(v_idx == safe_t, 1.0, 0.0)
                                                    if has_extra_terms:
                                                        grad_v = factor * (
                                                            z_mult * prob - low_conf - eff_target_w * onehot
                                                        )
                                                    else:
                                                        grad_v = factor * (prob - onehot)
                                                    y_loc1[u] = T.Cast(ts, grad_v)
                                                for u in T.vectorized(VEC):
                                                    DLogits[row, base0 + u] = y_loc[u]
                                                for u in T.vectorized(VEC):
                                                    DLogits[row, base1 + u] = y_loc1[u]
                                        with T.Else():
                                            for cp in T.serial(num_chunk_pairs):
                                                vx0 = vg * chunks_per_cta + cp * 2
                                                base0 = vx0 * CHUNK_V + tid * VEC
                                                base1 = base0 + CHUNK_V
                                                for u in T.vectorized(VEC):
                                                    x_loc[u] = Logits[row, base0 + u]
                                                for u in T.vectorized(VEC):
                                                    x_loc1[u] = Logits[row, base1 + u]
                                                for u in T.unroll(VEC):
                                                    prob = T.exp2(T.Cast(accum, x_loc[u]) * scale - lse_scaled)
                                                    if has_extra_terms:
                                                        grad_v = factor * (z_mult * prob - low_conf)
                                                    else:
                                                        grad_v = factor * prob
                                                    y_loc[u] = T.Cast(ts, grad_v)
                                                for u in T.unroll(VEC):
                                                    prob = T.exp2(T.Cast(accum, x_loc1[u]) * scale - lse_scaled)
                                                    if has_extra_terms:
                                                        grad_v = factor * (z_mult * prob - low_conf)
                                                    else:
                                                        grad_v = factor * prob
                                                    y_loc1[u] = T.Cast(ts, grad_v)
                                                for u in T.vectorized(VEC):
                                                    DLogits[row, base0 + u] = y_loc[u]
                                                for u in T.vectorized(VEC):
                                                    DLogits[row, base1 + u] = y_loc1[u]
                                else:
                                    for ci in T.serial(chunks_per_cta):
                                        vx = vg * chunks_per_cta + ci
                                        base = vx * CHUNK_V + tid * VEC
                                        if aligned_fast_path:
                                            for u in T.vectorized(VEC):
                                                x_loc[u] = Logits[row, base + u]
                                            for u in T.unroll(VEC):
                                                v_idx = base + u
                                                prob = T.exp2(T.Cast(accum, x_loc[u]) * scale - lse_scaled)
                                                onehot = T.if_then_else(v_idx == safe_t, 1.0, 0.0)
                                                if has_extra_terms:
                                                    grad_v = factor * (z_mult * prob - low_conf - eff_target_w * onehot)
                                                else:
                                                    grad_v = factor * (prob - onehot)
                                                y_loc[u] = T.Cast(ts, grad_v)
                                            for u in T.vectorized(VEC):
                                                DLogits[row, base + u] = y_loc[u]
                                        else:
                                            if V_VEC_ALIGNED:
                                                with T.If(base + VEC <= V):
                                                    with T.Then():
                                                        for u in T.vectorized(VEC):
                                                            x_loc[u] = Logits[row, base + u]
                                                        for u in T.unroll(VEC):
                                                            v_idx = base + u
                                                            prob = T.exp2(T.Cast(accum, x_loc[u]) * scale - lse_scaled)
                                                            onehot = T.if_then_else(v_idx == safe_t, 1.0, 0.0)
                                                            if has_extra_terms:
                                                                grad_v = factor * (
                                                                    z_mult * prob - low_conf - eff_target_w * onehot
                                                                )
                                                            else:
                                                                grad_v = factor * (prob - onehot)
                                                            y_loc[u] = T.Cast(ts, grad_v)
                                                        for u in T.vectorized(VEC):
                                                            DLogits[row, base + u] = y_loc[u]
                                                    with T.Else():
                                                        for u in T.unroll(VEC):
                                                            v_idx = base + u
                                                            if v_idx < V:
                                                                prob = T.exp2(
                                                                    T.Cast(accum, Logits[row, v_idx]) * scale
                                                                    - lse_scaled
                                                                )
                                                                onehot = T.if_then_else(v_idx == safe_t, 1.0, 0.0)
                                                                if has_extra_terms:
                                                                    grad_v = factor * (
                                                                        z_mult * prob - low_conf - eff_target_w * onehot
                                                                    )
                                                                else:
                                                                    grad_v = factor * (prob - onehot)
                                                                DLogits[row, v_idx] = T.Cast(ts, grad_v)
                                            else:
                                                for u in T.unroll(VEC):
                                                    v_idx = base + u
                                                    if v_idx < V:
                                                        prob = T.exp2(
                                                            T.Cast(accum, Logits[row, v_idx]) * scale - lse_scaled
                                                        )
                                                        onehot = T.if_then_else(v_idx == safe_t, 1.0, 0.0)
                                                        if has_extra_terms:
                                                            grad_v = factor * (
                                                                z_mult * prob - low_conf - eff_target_w * onehot
                                                            )
                                                        else:
                                                            grad_v = factor * (prob - onehot)
                                                        DLogits[row, v_idx] = T.Cast(ts, grad_v)
                            with T.Else():
                                for u in T.unroll(VEC):
                                    y_loc[u] = T.Cast(ts, 0.0)
                                if pair_fast_path:
                                    for cp in T.serial(num_chunk_pairs):
                                        vx0 = vg * chunks_per_cta + cp * 2
                                        base0 = vx0 * CHUNK_V + tid * VEC
                                        base1 = base0 + CHUNK_V
                                        for u in T.vectorized(VEC):
                                            DLogits[row, base0 + u] = y_loc[u]
                                        for u in T.vectorized(VEC):
                                            DLogits[row, base1 + u] = y_loc[u]
                                else:
                                    for ci in T.serial(chunks_per_cta):
                                        vx = vg * chunks_per_cta + ci
                                        base = vx * CHUNK_V + tid * VEC
                                        if aligned_fast_path:
                                            for u in T.vectorized(VEC):
                                                DLogits[row, base + u] = y_loc[u]
                                        else:
                                            if V_VEC_ALIGNED:
                                                with T.If(base + VEC <= V):
                                                    with T.Then():
                                                        for u in T.vectorized(VEC):
                                                            DLogits[row, base + u] = y_loc[u]
                                                    with T.Else():
                                                        for u in T.unroll(VEC):
                                                            v_idx = base + u
                                                            if v_idx < V:
                                                                DLogits[row, v_idx] = T.Cast(ts, 0.0)
                                            else:
                                                for u in T.unroll(VEC):
                                                    v_idx = base + u
                                                    if v_idx < V:
                                                        DLogits[row, v_idx] = T.Cast(ts, 0.0)

    return ce_bwd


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
