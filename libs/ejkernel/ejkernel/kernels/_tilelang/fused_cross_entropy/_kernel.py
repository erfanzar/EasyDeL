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

import math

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


def _ls_params(vocab_size: int, label_smoothing: float) -> tuple[float, float, float, bool]:
    ls = float(label_smoothing)
    conf = 1.0 - ls
    low_c = (ls / (vocab_size - 1)) if vocab_size > 1 and ls > 0.0 else 0.0
    eff_tw = conf - low_c
    norm_c = (
        -(conf * math.log(max(conf, 1e-20)) + (vocab_size - 1) * low_c * math.log(max(low_c, 1e-20)))
        if ls > 0.0
        else 0.0
    )
    return low_c, eff_tw, norm_c, ls > 0.0


def make_ce_fwd_splitv_part_prim_func(
    *,
    num_rows: int,
    vocab_size: int,
    split_v: int,
    dtype,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss: float = 0.0,
    threads: int = 256,
):
    """Build unified 3D vectorized CE forward ``@T.prim_func`` (single-launch for ``split_v=1``, Stage-1 for ``>1``)."""
    ts, accum = _dtype_str(dtype), "float32"
    N, V, SPLIT_V, THREADS = int(num_rows), int(vocab_size), max(1, int(split_v)), max(32, int(threads))
    NUM_WARPS, VEC = THREADS // 32, 8 if ts in ("bfloat16", "float16") else 4
    HV = V // VEC
    CPS = ((HV + THREADS - 1) // THREADS + SPLIT_V - 1) // SPLIT_V
    NUM_PAIRS = (HV // THREADS) // 2 if SPLIT_V == 1 else CPS // 2
    scale, inv_scale, z_loss = 1.4426950408889634, 1.0 / 1.4426950408889634, float(z_loss)
    low_conf, eff_target_w, normalizing_constant, needs_sum_logits = _ls_params(V, label_smoothing)
    SINGLE = SPLIT_V == 1
    TN = N if SINGLE else 1
    O_SH = (N,) if SINGLE else (N, SPLIT_V)
    O2_DT = accum if SINGLE else "int32"
    SL_N, SL_S = (N, SPLIT_V) if ((not SINGLE) and needs_sum_logits) else (1, 1)

    @T.prim_func
    def ce_fwd_3d(
        Logits: T.Tensor((N, HV, VEC), ts),
        Targets: T.Tensor((TN,), "int32"),
        Weights: T.Tensor((N,), accum),
        Out0: T.Tensor(O_SH, accum),
        Out1: T.Tensor(O_SH, accum),
        Out2: T.Tensor(O_SH, O2_DT),
        Out3: T.Tensor((SL_N, SL_S), accum),
    ):
        with T.Kernel(N, SPLIT_V, threads=THREADS) as (row, sp):
            tid = T.get_thread_binding(0)
            t_max_s = T.alloc_shared((THREADS,), accum)
            t_sum_s = T.alloc_shared((THREADS,), accum)
            t_hv_s = T.alloc_shared((THREADS,), "int32")
            w_max_s = T.alloc_shared((32,), accum)
            w_sum_s = T.alloc_shared((32,), accum)
            w_hv_s = T.alloc_shared((32,), "int32")
            if needs_sum_logits:
                t_sl_s = T.alloc_shared((THREADS,), accum)
                w_sl_s = T.alloc_shared((32,), accum)
            x0 = T.alloc_local((VEC,), ts)
            x1 = T.alloc_local((VEC,), ts)
            f0 = T.alloc_local((VEC,), accum)
            f1 = T.alloc_local((VEC,), accum)
            sf = T.alloc_local((8,), accum)
            si = T.alloc_local((3,), "int32")
            if SINGLE or (not needs_sum_logits):
                if (row == 0) & (sp == 0) & (tid == 0):
                    Out3[0, 0] = 0.0
            if not SINGLE:
                if (row == 0) & (sp == 0) & (tid == 0):
                    _tref = T.alloc_local((1,), "int32")
                    _tref[0] = Targets[0]
            w_row = Weights[row]
            if T.abs(w_row) > 0.0:
                sf[0] = -T.infinity(accum)
                sf[1] = 0.0
                sf[2] = 0.0
                si[0] = HV
                if needs_sum_logits:
                    sf[7] = 0.0
                c_start = sp * CPS
                hv_start = c_start * THREADS
                hv_sp_end = (c_start + CPS) * THREADS
                si[1] = hv_start
                if NUM_PAIRS > 0:
                    if (hv_start + NUM_PAIRS * 2 * THREADS) <= HV:
                        si[1] = (c_start + NUM_PAIRS * 2) * THREADS
                        for u in T.vectorized(VEC):
                            x0[u] = Logits[row, hv_start + tid, u]
                        for u in T.vectorized(VEC):
                            x1[u] = Logits[row, hv_start + THREADS + tid, u]
                        for kp in T.serial(NUM_PAIRS):
                            hv0 = (c_start + kp * 2) * THREADS + tid
                            hv1 = hv0 + THREADS
                            for u in T.unroll(VEC):
                                f0[u] = T.Cast(accum, x0[u])
                                f1[u] = T.Cast(accum, x1[u])
                            if kp + 1 < NUM_PAIRS:
                                hvn = hv0 + 2 * THREADS
                                for u in T.vectorized(VEC):
                                    x0[u] = Logits[row, hvn, u]
                                for u in T.vectorized(VEC):
                                    x1[u] = Logits[row, hvn + THREADS, u]
                            if needs_sum_logits:
                                for u in T.unroll(VEC):
                                    sf[7] = sf[7] + f0[u] + f1[u]
                            sf[3] = f0[0]
                            sf[4] = f1[0]
                            for u in T.unroll(VEC - 1):
                                sf[3] = T.max(sf[3], f0[u + 1])
                                sf[4] = T.max(sf[4], f1[u + 1])
                            c_max = T.max(sf[3], sf[4])
                            upd = (c_max > sf[0]) & (c_max > -1.0e30)
                            md = T.if_then_else(upd & (sf[0] > -1.0e30), (sf[0] - c_max) * scale, 0.0)
                            al = T.if_then_else(sf[0] > -1.0e30, T.exp2(md), 0.0)
                            sf[2] = T.if_then_else(upd, sf[2] * al, sf[2])
                            sf[0] = T.if_then_else(upd, c_max, sf[0])
                            sf[1] = T.if_then_else(upd, c_max * scale, sf[1])
                            si[0] = T.if_then_else(upd, T.if_then_else(sf[3] >= c_max, hv0, hv1), si[0])
                            sf[5] = 0.0
                            sf[6] = 0.0
                            for u in T.unroll(VEC):
                                sf[5] = sf[5] + T.exp2(f0[u] * scale - sf[1])
                                sf[6] = sf[6] + T.exp2(f1[u] * scale - sf[1])
                            sf[2] = sf[2] + (sf[5] + sf[6])
                tail_e = T.min(hv_sp_end, HV)
                n_tail = T.max(0, T.ceildiv(tail_e - si[1], THREADS))
                for ci in T.serial(n_tail):
                    hvc = si[1] + ci * THREADS + tid
                    if hvc < tail_e:
                        for u in T.vectorized(VEC):
                            x0[u] = Logits[row, hvc, u]
                        for u in T.unroll(VEC):
                            f0[u] = T.Cast(accum, x0[u])
                        if needs_sum_logits:
                            for u in T.unroll(VEC):
                                sf[7] = sf[7] + f0[u]
                        sf[3] = f0[0]
                        for u in T.unroll(VEC - 1):
                            sf[3] = T.max(sf[3], f0[u + 1])
                        upd = (sf[3] > sf[0]) & (sf[3] > -1.0e30)
                        md = T.if_then_else(upd & (sf[0] > -1.0e30), (sf[0] - sf[3]) * scale, 0.0)
                        al = T.if_then_else(sf[0] > -1.0e30, T.exp2(md), 0.0)
                        sf[2] = T.if_then_else(upd, sf[2] * al, sf[2])
                        sf[0] = T.if_then_else(upd, sf[3], sf[0])
                        sf[1] = T.if_then_else(upd, sf[3] * scale, sf[1])
                        si[0] = T.if_then_else(upd, hvc, si[0])
                        for u in T.unroll(VEC):
                            sf[2] = sf[2] + T.exp2(f0[u] * scale - sf[1])
                t_max_s[tid] = sf[0]
                t_sum_s[tid] = sf[2]
                t_hv_s[tid] = si[0]
                if needs_sum_logits:
                    t_sl_s[tid] = sf[7]
                T.sync_threads()
                if tid < 32:
                    sf[0] = t_max_s[tid]
                    si[0] = t_hv_s[tid]
                    if NUM_WARPS > 1:
                        for wk in T.serial(NUM_WARPS - 1):
                            iw = (wk + 1) * 32 + tid
                            vm = t_max_s[iw]
                            vhv = t_hv_s[iw]
                            si[0] = T.if_then_else((vm > sf[0]) | ((vm == sf[0]) & (vhv < si[0])), vhv, si[0])
                            sf[0] = T.max(sf[0], vm)
                    w_max_s[tid] = sf[0]
                    w_hv_s[tid] = si[0]
                    sf[2] = 0.0
                    if needs_sum_logits:
                        sf[7] = 0.0
                    for wi in T.serial(NUM_WARPS):
                        iw = wi * 32 + tid
                        vm = t_max_s[iw]
                        dw = T.if_then_else(vm > -1.0e30, (vm - sf[0]) * scale, 0.0)
                        sf[2] = sf[2] + T.if_then_else(vm > -1.0e30, t_sum_s[iw] * T.exp2(dw), 0.0)
                        if needs_sum_logits:
                            sf[7] = sf[7] + t_sl_s[iw]
                    w_sum_s[tid] = sf[2]
                    if needs_sum_logits:
                        w_sl_s[tid] = sf[7]
                T.sync_threads()
                if tid == 0:
                    sf[0] = w_max_s[0]
                    si[0] = w_hv_s[0]
                    for lk in T.serial(31):
                        vm = w_max_s[lk + 1]
                        vhv = w_hv_s[lk + 1]
                        si[0] = T.if_then_else((vm > sf[0]) | ((vm == sf[0]) & (vhv < si[0])), vhv, si[0])
                        sf[0] = T.max(sf[0], vm)
                    gm = sf[0]
                    ghv = si[0]
                    sf[2] = 0.0
                    if needs_sum_logits:
                        sf[7] = 0.0
                    for ln in T.serial(32):
                        vmb = w_max_s[ln]
                        dl = T.if_then_else(vmb > -1.0e30, (vmb - gm) * scale, 0.0)
                        sf[2] = sf[2] + T.if_then_else(vmb > -1.0e30, w_sum_s[ln] * T.exp2(dl), 0.0)
                        if needs_sum_logits:
                            sf[7] = sf[7] + w_sl_s[ln]
                    if SINGLE:
                        si[2] = V
                        if ghv < HV:
                            for ur in T.unroll(VEC):
                                u = (VEC - 1) - ur
                                si[2] = T.if_then_else(T.Cast(accum, Logits[row, ghv, u]) >= gm, ghv * VEC + u, si[2])
                        target = T.Cast("int32", Targets[row])
                        valid = T.if_then_else((target != ignore_index) & (w_row != 0.0), 1.0, 0.0)
                        safe_t = T.if_then_else((target >= 0) & (target < V), target, 0)
                        t_log = T.Cast(accum, Logits[row, safe_t // VEC, safe_t % VEC])
                        lse_n = gm + T.log2(sf[2]) * inv_scale
                        if needs_sum_logits:
                            base_l = lse_n - eff_target_w * t_log - low_conf * sf[7] - normalizing_constant
                        else:
                            base_l = lse_n - t_log
                        Out0[row] = valid * w_row * (base_l + z_loss * lse_n * lse_n)
                        Out1[row] = lse_n
                        Out2[row] = valid * T.if_then_else(si[2] == target, 1.0, 0.0)
                    else:
                        Out0[row, sp] = gm
                        Out1[row, sp] = sf[2]
                        Out2[row, sp] = ghv
                        if needs_sum_logits:
                            Out3[row, sp] = sf[7]
            else:
                if tid == 0:
                    if SINGLE:
                        Out0[row] = 0.0
                        Out1[row] = 0.0
                        Out2[row] = 0.0
                    else:
                        Out0[row, sp] = -T.infinity(accum)
                        Out1[row, sp] = 0.0
                        Out2[row, sp] = HV
                        if needs_sum_logits:
                            Out3[row, sp] = 0.0

    return ce_fwd_3d


def make_ce_fwd_only_prim_func(
    *,
    num_rows,
    vocab_size,
    block_v,
    dtype,
    ignore_index=-100,
    label_smoothing=0.0,
    z_loss=0.0,
    block_m=1,
    threads=256,
    num_stages=1,
    use_vec_3d=False,
):
    """Build lean cross-entropy forward ``@T.prim_func`` (2D unaligned fallback or 3D vectorized)."""
    _ = (block_v, block_m, num_stages)
    ts, accum = _dtype_str(dtype), "float32"
    N, V, THREADS = int(num_rows), int(vocab_size), max(32, int(threads))
    VEC = 8 if ts in ("bfloat16", "float16") else 4
    if bool(use_vec_3d) and ((V % VEC) == 0):
        return make_ce_fwd_splitv_part_prim_func(
            num_rows=N,
            vocab_size=V,
            split_v=1,
            dtype=dtype,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
            z_loss=z_loss,
            threads=THREADS,
        )
    scale, inv_scale, z_loss = 1.4426950408889634, 1.0 / 1.4426950408889634, float(z_loss)
    low_conf, eff_target_w, normalizing_constant, needs_sum_logits = _ls_params(V, label_smoothing)

    @T.prim_func
    def ce_fwd_2d(
        Logits: T.Tensor((N, V), ts),
        Targets: T.Tensor((N,), "int32"),
        Weights: T.Tensor((N,), accum),
        Loss: T.Tensor((N,), accum),
        Lse: T.Tensor((N,), accum),
        Correct: T.Tensor((N,), accum),
    ):
        with T.Kernel(T.ceildiv(N, 128), threads=128) as bx:
            row = bx * 128 + T.get_thread_binding(0)
            sf = T.alloc_local((3,), accum)
            a_c = T.alloc_var("int32")
            if row < N:
                w_row = Weights[row]
                if T.abs(w_row) > 0.0:
                    sf[0] = -T.infinity(accum)
                    sf[1] = 0.0
                    sf[2] = 0.0
                    a_c = V
                    for vi in T.serial(V):
                        xv = T.Cast(accum, Logits[row, vi])
                        if needs_sum_logits:
                            sf[2] = sf[2] + xv
                        if xv > -1.0e30:
                            mn = T.max(sf[0], xv)
                            a_c = T.if_then_else(xv > sf[0], vi, a_c)
                            al = T.if_then_else(sf[0] > -1.0e30, T.exp2((sf[0] - mn) * scale), 0.0)
                            sf[1] = sf[1] * al + T.exp2((xv - mn) * scale)
                            sf[0] = mn
                    target = T.Cast("int32", Targets[row])
                    valid = T.if_then_else((target != ignore_index) & (w_row != 0.0), 1.0, 0.0)
                    safe_t = T.if_then_else((target >= 0) & (target < V), target, 0)
                    t_log = T.Cast(accum, Logits[row, safe_t])
                    lse_n = sf[0] + T.log2(sf[1]) * inv_scale
                    if needs_sum_logits:
                        base_l = lse_n - eff_target_w * t_log - low_conf * sf[2] - normalizing_constant
                    else:
                        base_l = lse_n - t_log
                    Loss[row] = valid * w_row * (base_l + z_loss * lse_n * lse_n)
                    Lse[row] = lse_n
                    Correct[row] = valid * T.if_then_else(a_c == target, 1.0, 0.0)
                else:
                    Loss[row] = 0.0
                    Lse[row] = 0.0
                    Correct[row] = 0.0

    return ce_fwd_2d


def make_ce_fwd_splitv_reduce_prim_func(
    *, num_rows, vocab_size, split_v, dtype, ignore_index=-100, label_smoothing=0.0, z_loss=0.0
):
    """Build Stage-2 Split-V reducer ``@T.prim_func`` merging ``(N, SPLIT_V)`` partials."""
    ts, accum = _dtype_str(dtype), "float32"
    N, V, SPLIT_V, THREADS = int(num_rows), int(vocab_size), max(2, int(split_v)), 128
    VEC = 8 if ts in ("bfloat16", "float16") else 4
    HV = V // VEC
    scale, inv_scale, z_loss = 1.4426950408889634, 1.0 / 1.4426950408889634, float(z_loss)
    low_conf, eff_target_w, normalizing_constant, needs_sum_logits = _ls_params(V, label_smoothing)
    SL_N, SL_S = (N, SPLIT_V) if needs_sum_logits else (1, 1)

    @T.prim_func
    def ce_fwd_splitv_reduce(
        Logits: T.Tensor((N, HV, VEC), ts),
        Targets: T.Tensor((N,), "int32"),
        Weights: T.Tensor((N,), accum),
        PartMax: T.Tensor((N, SPLIT_V), accum),
        PartSum: T.Tensor((N, SPLIT_V), accum),
        PartHv: T.Tensor((N, SPLIT_V), "int32"),
        PartSumL: T.Tensor((SL_N, SL_S), accum),
        Loss: T.Tensor((N,), accum),
        Lse: T.Tensor((N,), accum),
        Correct: T.Tensor((N,), accum),
    ):
        with T.Kernel(T.ceildiv(N, THREADS), threads=THREADS) as bx:
            row = bx * THREADS + T.get_thread_binding(0)
            if not needs_sum_logits:
                _sl_ref = T.alloc_local((1,), accum)
                _sl_ref[0] = PartSumL[0, 0]
            sf = T.alloc_local((3,), accum)
            si = T.alloc_local((2,), "int32")
            if row < N:
                w_row = Weights[row]
                if T.abs(w_row) > 0.0:
                    sf[0] = -T.infinity(accum)
                    si[0] = HV
                    for sp in T.unroll(SPLIT_V):
                        pm = PartMax[row, sp]
                        phv = PartHv[row, sp]
                        if pm > sf[0]:
                            sf[0] = pm
                            si[0] = phv
                    sf[1] = 0.0
                    sf[2] = 0.0
                    for sp in T.unroll(SPLIT_V):
                        pm = PartMax[row, sp]
                        dp = T.if_then_else(pm > -1.0e30, (pm - sf[0]) * scale, 0.0)
                        sf[1] = sf[1] + T.if_then_else(pm > -1.0e30, PartSum[row, sp] * T.exp2(dp), 0.0)
                        if needs_sum_logits:
                            sf[2] = sf[2] + PartSumL[row, sp]
                    si[1] = V
                    if si[0] < HV:
                        for ur in T.unroll(VEC):
                            u = (VEC - 1) - ur
                            si[1] = T.if_then_else(T.Cast(accum, Logits[row, si[0], u]) >= sf[0], si[0] * VEC + u, si[1])
                    target = T.Cast("int32", Targets[row])
                    valid = T.if_then_else((target != ignore_index) & (w_row != 0.0), 1.0, 0.0)
                    safe_t = T.if_then_else((target >= 0) & (target < V), target, 0)
                    t_log = T.Cast(accum, Logits[row, safe_t // VEC, safe_t % VEC])
                    lse_n = sf[0] + T.log2(sf[1]) * inv_scale
                    if needs_sum_logits:
                        base_l = lse_n - eff_target_w * t_log - low_conf * sf[2] - normalizing_constant
                    else:
                        base_l = lse_n - t_log
                    Loss[row] = valid * w_row * (base_l + z_loss * lse_n * lse_n)
                    Lse[row] = lse_n
                    Correct[row] = valid * T.if_then_else(si[1] == target, 1.0, 0.0)
                else:
                    Loss[row] = 0.0
                    Lse[row] = 0.0
                    Correct[row] = 0.0

    return ce_fwd_splitv_reduce


def make_ce_bwd_prim_func(
    *,
    num_rows,
    vocab_size,
    block_v,
    dtype,
    ignore_index=-100,
    label_smoothing=0.0,
    z_loss=0.0,
    block_m=1,
    threads=256,
    use_vec_3d=False,
):
    """Build cross-entropy backward ``@T.prim_func`` with 4-way quad 128-bit vectorization."""
    _ = block_v
    ts, accum = _dtype_str(dtype), "float32"
    N, V, BM, THREADS = int(num_rows), int(vocab_size), max(1, int(block_m)), max(32, int(threads))
    VEC = 8 if ts in ("bfloat16", "float16") else 4
    CHUNK_V, USE_3D = THREADS * VEC, bool(use_vec_3d) and ((V % VEC) == 0)
    HV, NUM_V_TILES, scale = (V // VEC if USE_3D else 1), (V + CHUNK_V - 1) // CHUNK_V, 1.4426950408889634
    cpc = 8 if NUM_V_TILES >= 32 else (4 if NUM_V_TILES >= 8 else (2 if NUM_V_TILES >= 2 else 1))
    grid_v, cta_v_span = (NUM_V_TILES + cpc - 1) // cpc, cpc * CHUNK_V
    QUAD_INTERIOR, num_quads, z_loss = USE_3D and (cpc >= 4) and ((cpc % 4) == 0), cpc // 4, float(z_loss)
    low_conf, eff_target_w, _, _ = _ls_params(V, label_smoothing)

    if USE_3D:

        @T.prim_func
        def ce_bwd_3d(
            Logits: T.Tensor((N, HV, VEC), ts),
            Lse: T.Tensor((N,), accum),
            Targets: T.Tensor((N,), "int32"),
            Weights: T.Tensor((N,), accum),
            DY: T.Tensor((N,), accum),
            DLogits: T.Tensor((N, HV, VEC), ts),
        ):
            with T.Kernel(T.ceildiv(N, BM), grid_v, threads=THREADS) as (bx, vg):
                tid = T.get_thread_binding(0)
                x_loc = T.alloc_local((4, VEC), ts)
                y_loc = T.alloc_local((4, VEC), ts)
                run_tail = T.alloc_var("int32")
                cta_vs = vg * cta_v_span
                cta_ve = cta_vs + cta_v_span
                vg_cb = vg * cpc
                is_int = cta_ve <= V
                for m_i in T.serial(BM):
                    row = bx * BM + m_i
                    if row < N:
                        target = T.Cast("int32", Targets[row])
                        weight = Weights[row]
                        valid = T.if_then_else((target != ignore_index) & (weight != 0.0), 1.0, 0.0)
                        factor = valid * weight * DY[row]
                        safe_t = T.if_then_else((target >= 0) & (target < V), target, -1)
                        lse_v = Lse[row]
                        lse_sc = lse_v * scale
                        z_mult = 1.0 + 2.0 * z_loss * lse_v
                        is_nz = T.abs(factor) > 0.0
                        out_rng = (safe_t < cta_vs) | (safe_t >= cta_ve)
                        in_rng = (safe_t >= cta_vs) & (safe_t < cta_ve)
                        run_tail = 1
                        if QUAD_INTERIOR:
                            if is_int:
                                run_tail = 0
                                if is_nz & out_rng:
                                    for cq in T.serial(num_quads):
                                        hv0 = (vg_cb + cq * 4) * THREADS + tid
                                        for q in T.unroll(4):
                                            for u in T.vectorized(VEC):
                                                x_loc[q, u] = Logits[row, hv0 + q * THREADS, u]
                                        for q in T.unroll(4):
                                            for u in T.unroll(VEC):
                                                p = T.exp2(T.Cast(accum, x_loc[q, u]) * scale - lse_sc)
                                                y_loc[q, u] = T.Cast(ts, factor * (z_mult * p - low_conf))
                                        for q in T.unroll(4):
                                            for u in T.vectorized(VEC):
                                                DLogits[row, hv0 + q * THREADS, u] = y_loc[q, u]
                                elif is_nz & in_rng:
                                    for cq in T.serial(num_quads):
                                        hv0 = (vg_cb + cq * 4) * THREADS + tid
                                        for q in T.unroll(4):
                                            for u in T.vectorized(VEC):
                                                x_loc[q, u] = Logits[row, hv0 + q * THREADS, u]
                                        for q in T.unroll(4):
                                            bq = (hv0 + q * THREADS) * VEC
                                            for u in T.unroll(VEC):
                                                p = T.exp2(T.Cast(accum, x_loc[q, u]) * scale - lse_sc)
                                                oh = T.if_then_else((bq + u) == safe_t, 1.0, 0.0)
                                                v_g = z_mult * p - low_conf - eff_target_w * oh
                                                y_loc[q, u] = T.Cast(ts, factor * v_g)
                                        for q in T.unroll(4):
                                            for u in T.vectorized(VEC):
                                                DLogits[row, hv0 + q * THREADS, u] = y_loc[q, u]
                                else:
                                    for u in T.unroll(VEC):
                                        y_loc[0, u] = T.Cast(ts, 0.0)
                                    for cq in T.serial(num_quads):
                                        hv0 = (vg_cb + cq * 4) * THREADS + tid
                                        for q in T.unroll(4):
                                            for u in T.vectorized(VEC):
                                                DLogits[row, hv0 + q * THREADS, u] = y_loc[0, u]
                        if run_tail != 0:
                            for ci in T.serial(cpc):
                                hv = (vg_cb + ci) * THREADS + tid
                                if hv < HV:
                                    if is_nz:
                                        base = hv * VEC
                                        for u in T.vectorized(VEC):
                                            x_loc[0, u] = Logits[row, hv, u]
                                        for u in T.unroll(VEC):
                                            p = T.exp2(T.Cast(accum, x_loc[0, u]) * scale - lse_sc)
                                            oh = T.if_then_else((base + u) == safe_t, 1.0, 0.0)
                                            y_loc[0, u] = T.Cast(
                                                ts, factor * (z_mult * p - low_conf - eff_target_w * oh)
                                            )
                                        for u in T.vectorized(VEC):
                                            DLogits[row, hv, u] = y_loc[0, u]
                                    else:
                                        for u in T.unroll(VEC):
                                            y_loc[0, u] = T.Cast(ts, 0.0)
                                        for u in T.vectorized(VEC):
                                            DLogits[row, hv, u] = y_loc[0, u]

        return ce_bwd_3d

    @T.prim_func
    def ce_bwd_2d(
        Logits: T.Tensor((N, V), ts),
        Lse: T.Tensor((N,), accum),
        Targets: T.Tensor((N,), "int32"),
        Weights: T.Tensor((N,), accum),
        DY: T.Tensor((N,), accum),
        DLogits: T.Tensor((N, V), ts),
    ):
        with T.Kernel(T.ceildiv(N, BM), grid_v, threads=THREADS) as (bx, vg):
            tid = T.get_thread_binding(0)
            vg_cb = vg * cpc
            for m_i in T.serial(BM):
                row = bx * BM + m_i
                if row < N:
                    target = T.Cast("int32", Targets[row])
                    weight = Weights[row]
                    valid = T.if_then_else((target != ignore_index) & (weight != 0.0), 1.0, 0.0)
                    factor = valid * weight * DY[row]
                    safe_t = T.if_then_else((target >= 0) & (target < V), target, -1)
                    lse_v = Lse[row]
                    lse_sc = lse_v * scale
                    z_mult = 1.0 + 2.0 * z_loss * lse_v
                    is_nz = T.abs(factor) > 0.0
                    for ci in T.serial(cpc):
                        base = (vg_cb + ci) * CHUNK_V + tid * VEC
                        for u in T.unroll(VEC):
                            vi = base + u
                            if vi < V:
                                if is_nz:
                                    p = T.exp2(T.Cast(accum, Logits[row, vi]) * scale - lse_sc)
                                    oh = T.if_then_else(vi == safe_t, 1.0, 0.0)
                                    DLogits[row, vi] = T.Cast(ts, factor * (z_mult * p - low_conf - eff_target_w * oh))
                                else:
                                    DLogits[row, vi] = T.Cast(ts, 0.0)

    return ce_bwd_2d


def make_ce_fwd_dense_prim_func(
    *,
    num_rows: int,
    vocab_size: int,
    block_v: int,
    dtype,
    z_loss: float = 0.0,
    block_m: int = 1,
    threads: int = 128,
):
    """Dense-target cross-entropy forward.

    For soft targets where each ``SoftTargets[n, :]`` is a full
    probability distribution over the vocab (e.g. distillation teacher
    softmax, manual one-hot with label smoothing, mixup/cutmix). Reads
    ``Logits`` + ``SoftTargets`` together and writes
    ``Loss[n] = weight[n] · (lse - Σ_v target[n,v] · logits[n,v] + z_loss · lse²)``.

    Same chunked online-softmax structure as the sparse forward but
    one extra chunk reduction per pass (``Σ p · x``), which adds one
    full ``N·V`` read to HBM versus the sparse path. Use the sparse
    fwd + ``label_smoothing`` for cases reducible to label smoothing -
    this kernel is for genuinely soft distributions.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    N, V = num_rows, vocab_size
    BV = block_v
    BM = block_m
    scale = 1.4426950408889634
    inv_scale = 1.0 / scale
    z_loss = float(z_loss)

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
            exp_x = T.alloc_fragment((BM, BV), accum)
            pt_x = T.alloc_fragment((BM, BV), accum)
            max_x = T.alloc_fragment((BM,), accum)
            sum_exp = T.alloc_fragment((BM,), accum)
            sum_pt_x = T.alloc_fragment((BM,), accum)
            lse_log2 = T.alloc_fragment((BM,), accum)
            inner = T.alloc_fragment((BM,), accum)

            T.fill(lse_log2, -T.infinity(accum))
            T.fill(inner, 0.0)

            for k in T.serial(T.ceildiv(V, BV)):
                T.copy(Logits[bx * BM, k * BV], x_smem)
                T.copy(SoftTargets[bx * BM, k * BV], t_smem)
                for i, j in T.Parallel(BM, BV):
                    v_idx = k * BV + j
                    x_local[i, j] = T.if_then_else(
                        v_idx < V,
                        T.Cast(accum, x_smem[i, j]),
                        -T.infinity(accum),
                    )
                T.reduce_max(x_local, max_x, dim=1, clear=True)
                for i, j in T.Parallel(BM, BV):
                    exp_x[i, j] = T.exp2(x_local[i, j] * scale - max_x[i] * scale)
                T.reduce_sum(exp_x, sum_exp, dim=1, clear=True)
                for i in T.Parallel(BM):
                    lse_log2[i] = max_x[i] * scale + T.log2(T.exp2(lse_log2[i] - max_x[i] * scale) + sum_exp[i])
                for i, j in T.Parallel(BM, BV):
                    v_idx = k * BV + j
                    pt_x[i, j] = T.if_then_else(
                        v_idx < V,
                        T.Cast(accum, t_smem[i, j]) * x_local[i, j],
                        0.0,
                    )
                T.reduce_sum(pt_x, sum_pt_x, dim=1, clear=True)
                for i in T.Parallel(BM):
                    inner[i] = inner[i] + sum_pt_x[i]

            for i in T.Parallel(BM):
                row = bx * BM + i
                if row < N:
                    weight = Weights[row]
                    valid = T.if_then_else(weight != 0.0, 1.0, 0.0)
                    lse_nat = lse_log2[i] * inv_scale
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

    Row-per-CTA design (1D grid, inner ``T.serial`` over V chunks) -
    the CE-style 2D grid trips TileLang's ThreadSync planner when the
    compute pass mixes ``ts`` and ``accum`` dtype SMEM tiles. Same fix
    we applied for the KL dstudent kernel.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    N, V = num_rows, vocab_size
    BV = block_v
    BM = block_m
    scale = 1.4426950408889634
    z_loss = float(z_loss)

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
            x_local = T.alloc_fragment((BM, BV), accum)
            t_local = T.alloc_fragment((BM, BV), accum)
            factor = T.alloc_fragment((BM,), accum)
            z_mult = T.alloc_fragment((BM,), accum)
            lse_local = T.alloc_fragment((BM,), accum)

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
                lse_local[i] = Lse[safe_row]
                z_mult[i] = 1.0 + 2.0 * z_loss * lse_local[i]

            for k in T.serial(T.ceildiv(V, BV)):
                T.copy(Logits[bx * BM, k * BV], x_smem)
                T.copy(SoftTargets[bx * BM, k * BV], t_smem)
                for i, j in T.Parallel(BM, BV):
                    x_local[i, j] = T.Cast(accum, x_smem[i, j])
                    t_local[i, j] = T.Cast(accum, t_smem[i, j])
                for i, j in T.Parallel(BM, BV):
                    v_idx = k * BV + j
                    prob = T.exp2((x_local[i, j] - lse_local[i]) * scale)
                    in_v = T.if_then_else(v_idx < V, 1.0, 0.0)
                    y_smem[i, j] = T.Cast(
                        ts,
                        factor[i] * in_v * (z_mult[i] * prob - t_local[i, j]),
                    )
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
