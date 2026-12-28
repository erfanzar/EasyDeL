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

"""Native TileLang ``@T.prim_func`` kernels for ragged causal depthwise conv1d.

Designed for peak bandwidth on Blackwell B300 (SM100) / Hopper (SM90) GPUs:

1. :func:`make_ragged_conv1d_decode_prim_func`:
   Single fused decode kernel (1 token per active slot) combining 4-tap
   depthwise conv1d, optional per-channel bias, optional SiLU activation,
   padding zeroing, and race-free in-place ``ConvState -> ConvStateOut``
   aliasing.
2. :func:`make_ragged_conv1d_fwd_prim_func`:
   Varlen prefill / mixed-batch forward kernel with SMEM input+halo tiling,
   per-token O(1)/O(log NR) CSR request lookup bounded by ``Distribution[2]``,
   fast interior path (99%+ of prefill warps avoid state reads completely),
   optional bias, and optional SiLU.
3. :func:`make_ragged_conv1d_state_update_prim_func`:
   Coalesced race-free in-place rolling ``conv_state`` refresh kernel with
   ``input_output_aliases`` leaving inactive/invalid slots untouched.

All kernels strictly follow TileLang 0.1.9 + Blackwell SM100 lowering rules:
no ``from __future__ import annotations``, every ``shared.dyn`` scalar copied
into ``T.alloc_var("int32")`` before ``T.serial``/``if``, explicit
``tid``-strided ``T.serial`` loops for indirect accesses and global stores,
and zero ``T.Parallel`` constant zero-fills on ``float16`` global buffers.
"""

import jax.numpy as jnp

try:
    import tilelang.language as T
except ModuleNotFoundError:  # pragma: no cover - tilelang is optional on CPU/TPU hosts
    T = None

from ejkernel.callib._tilelang_ffi import tilelang_dynamic


def _dtype_str(dtype) -> str:
    """Return the TileLang dtype string for a supported floating-point dtype."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang ragged_causal_conv1d: {dtype}")
    return mapping[canonical]


def make_ragged_conv1d_decode_prim_func(
    *,
    num_tokens: int,
    conv_dim: int,
    num_slots: int,
    num_qsl_seqs: int,
    num_state_indices: int,
    d_conv: int,
    has_bias: bool,
    apply_silu: bool,
    x_dtype,
    st_dtype,
    w_dtype,
    b_dtype,
    block_c: int = 128,
):
    """Build single-kernel fused decode ragged causal conv1d ``@T.prim_func``.

    Assumes every active valid request (``r < Distribution[2]``) has length
    ``0`` or ``1``. Computes output + updates rolling ``ConvState`` in-place in
    one launch, and zeroes padding tokens outside ``[QSL[0], QSL[num_valid])``.

    Grid: ``(max(num_qsl_seqs, num_tokens), ceildiv(conv_dim, block_c))``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={1: 1}``):
        ``(X, ConvState, Kernel, Bias, QueryStartLoc, StateIndices, Distribution, Out, ConvStateOut)``
    """
    _ = num_tokens, num_slots, num_qsl_seqs, num_state_indices
    x_ts = _dtype_str(x_dtype)
    st_ts = _dtype_str(st_dtype)
    w_ts = _dtype_str(w_dtype)
    b_ts = _dtype_str(b_dtype)
    accum = "float32"

    NT = tilelang_dynamic("NT", "int32")
    C = int(conv_dim)
    NS = tilelang_dynamic("NS", "int32")
    NR_Q_P1 = tilelang_dynamic("NR_Q_P1", "int32")
    NR_S = tilelang_dynamic("NR_S", "int32")
    W = int(d_conv)
    B_LEN = C if has_bias else 1
    BC = int(block_c)
    threads = BC

    @T.prim_func
    def ragged_conv1d_decode(
        X: T.Tensor((NT, C), x_ts),
        ConvState: T.Tensor((NS, C, W), st_ts),
        Kernel: T.Tensor((C, W), w_ts),
        Bias: T.Tensor((B_LEN,), b_ts),
        QueryStartLoc: T.Tensor((NR_Q_P1,), "int32"),
        StateIndices: T.Tensor((NR_S,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        Out: T.Tensor((NT, C), x_ts),
        ConvStateOut: T.Tensor((NS, C, W), st_ts),
    ):
        with T.Kernel(T.max(NR_Q_P1 - 1, NT), T.ceildiv(C, BC), threads=threads) as (bx, cx):
            tid = T.get_thread_binding(0)
            # [num_valid, qsl0, total_valid, start_r, len_r, slot_r]
            meta_sh = T.alloc_shared((6,), "int32")
            if W > 1:
                old_sh = T.alloc_shared((BC, W - 1), st_ts)
            acc_v = T.alloc_var("float32")
            silu_exp_v = T.alloc_var("float32")

            nr_q_tmp = T.alloc_var("int32")
            nv_tmp = T.alloc_var("int32")
            q0_tmp = T.alloc_var("int32")
            tv_tmp = T.alloc_var("int32")
            sr_tmp = T.alloc_var("int32")
            er_tmp = T.alloc_var("int32")

            if tid == 0:
                nr_q_tmp = NR_Q_P1 - 1
                nv_tmp = T.min(T.max(T.Cast("int32", Distribution[2]), 0), nr_q_tmp)
                q0_tmp = T.min(T.max(T.Cast("int32", QueryStartLoc[0]), 0), NT)
                tv_tmp = T.min(T.max(T.Cast("int32", QueryStartLoc[nv_tmp]), 0), NT)
                meta_sh[0] = nv_tmp
                meta_sh[1] = q0_tmp
                meta_sh[2] = tv_tmp
                if (bx < nv_tmp) & (bx < nr_q_tmp):
                    sr_tmp = T.Cast("int32", QueryStartLoc[bx])
                    er_tmp = T.Cast("int32", QueryStartLoc[bx + 1])
                    meta_sh[3] = sr_tmp
                    meta_sh[4] = er_tmp - sr_tmp
                    if bx < NR_S:
                        meta_sh[5] = T.Cast("int32", StateIndices[bx])
                    else:
                        meta_sh[5] = -1
                else:
                    meta_sh[3] = 0
                    meta_sh[4] = 0
                    meta_sh[5] = -1
            T.sync_threads()

            num_valid_v = T.alloc_var("int32")
            qsl0_v = T.alloc_var("int32")
            total_valid_v = T.alloc_var("int32")
            start_v = T.alloc_var("int32")
            len_v = T.alloc_var("int32")
            slot_v = T.alloc_var("int32")
            slot_ok_v = T.alloc_var("int32")
            req_active_v = T.alloc_var("int32")
            pad_zero_v = T.alloc_var("int32")

            num_valid_v = meta_sh[0]
            qsl0_v = meta_sh[1]
            total_valid_v = meta_sh[2]
            start_v = meta_sh[3]
            len_v = meta_sh[4]
            slot_v = meta_sh[5]
            slot_ok_v = T.if_then_else((slot_v >= 0) & (slot_v < NS), 1, 0)
            req_active_v = T.if_then_else(
                (bx < num_valid_v) & (len_v == 1) & (start_v >= qsl0_v) & (start_v < total_valid_v),
                1,
                0,
            )
            pad_zero_v = T.if_then_else((bx < NT) & ((bx < qsl0_v) | (bx >= total_valid_v)), 1, 0)

            g_c = cx * BC + tid
            if g_c < C:
                if req_active_v != 0:
                    x_cur = T.Cast(accum, X[start_v, g_c])
                    if has_bias:
                        acc_v = T.Cast(accum, Bias[g_c])
                    else:
                        acc_v = 0.0

                    if W > 1:
                        if slot_ok_v != 0:
                            for k in T.serial(W - 1):
                                old_v = ConvState[slot_v, g_c, k + 1]
                                old_sh[tid, k] = old_v
                                acc_v = acc_v + T.Cast(accum, old_v) * T.Cast(accum, Kernel[g_c, k])

                    acc_v = acc_v + x_cur * T.Cast(accum, Kernel[g_c, W - 1])
                    if apply_silu:
                        if acc_v >= 0.0:
                            acc_v = acc_v / (1.0 + T.exp(-acc_v))
                        else:
                            silu_exp_v = T.exp(acc_v)
                            acc_v = (acc_v * silu_exp_v) / (1.0 + silu_exp_v)
                    Out[start_v, g_c] = T.Cast(x_ts, acc_v)

                    if slot_ok_v != 0:
                        if W > 1:
                            for k in T.serial(W - 1):
                                ConvStateOut[slot_v, g_c, k] = old_sh[tid, k]
                        ConvStateOut[slot_v, g_c, W - 1] = T.Cast(st_ts, x_cur)

                if pad_zero_v != 0:
                    Out[bx, g_c] = T.Cast(x_ts, 0.0)

    return ragged_conv1d_decode


def make_ragged_conv1d_fwd_prim_func(
    *,
    num_tokens: int,
    conv_dim: int,
    num_slots: int,
    num_qsl_seqs: int,
    num_state_indices: int,
    d_conv: int,
    has_bias: bool,
    apply_silu: bool,
    x_dtype,
    st_dtype,
    w_dtype,
    b_dtype,
    block_t: int = 64,
    block_c: int = 64,
    threads: int = 256,
    skip_if_decode_only: bool = False,
):
    """Build varlen prefill / mixed ragged causal conv1d forward ``@T.prim_func``.

    When ``skip_if_decode_only=True`` and ``Distribution[0] == Distribution[2]``,
    every CTA early-exits in 0 iterations with zero memory writes.

    Grid: ``(ceildiv(conv_dim, block_c), ceildiv(num_tokens, block_t))``.

    Buffer contract (``out_idx=None``):
        ``(X, ConvState, Kernel, Bias, QueryStartLoc, StateIndices, Distribution, Out)``
    """
    _ = num_tokens, num_slots, num_state_indices
    x_ts = _dtype_str(x_dtype)
    st_ts = _dtype_str(st_dtype)
    w_ts = _dtype_str(w_dtype)
    b_ts = _dtype_str(b_dtype)
    accum = "float32"

    NT = tilelang_dynamic("NT", "int32")
    C = int(conv_dim)
    NS = tilelang_dynamic("NS", "int32")
    NR_Q_P1 = tilelang_dynamic("NR_Q_P1", "int32")
    NR_S = tilelang_dynamic("NR_S", "int32")
    W = int(d_conv)
    B_LEN = C if has_bias else 1
    BT = int(block_t)
    BC = int(block_c)
    THREADS = int(threads)
    ROWS_PER_STEP = THREADS // BC
    BT_STEPS = (BT + ROWS_PER_STEP - 1) // ROWS_PER_STEP
    bsearch_steps = 16 if int(num_qsl_seqs) <= 32768 else max(1, (int(num_qsl_seqs) + 1).bit_length())
    use_smem_halo = (W <= 16) and (BT > 1)
    HALO_S = BT + W - 1

    @T.prim_func
    def ragged_conv1d_fwd(
        X: T.Tensor((NT, C), x_ts),
        ConvState: T.Tensor((NS, C, W), st_ts),
        Kernel: T.Tensor((C, W), w_ts),
        Bias: T.Tensor((B_LEN,), b_ts),
        QueryStartLoc: T.Tensor((NR_Q_P1,), "int32"),
        StateIndices: T.Tensor((NR_S,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        Out: T.Tensor((NT, C), x_ts),
    ):
        with T.Kernel(T.ceildiv(C, BC), T.ceildiv(NT, BT), threads=THREADS) as (cx, tx):
            tid = T.get_thread_binding(0)
            hdr_sh = T.alloc_shared((4,), "int32")
            tok_local_sh = T.alloc_shared((BT,), "int32")
            tok_slot_sh = T.alloc_shared((BT,), "int32")
            W_sh = T.alloc_shared((BC, W), accum)
            if has_bias:
                B_sh = T.alloc_shared((BC,), accum)
            if use_smem_halo:
                X_sh = T.alloc_shared((HALO_S, BC), x_ts)
            acc_v = T.alloc_var("float32")
            silu_exp_v = T.alloc_var("float32")

            nr_q_v = T.alloc_var("int32")
            run_tmp_v = T.alloc_var("int32")
            run_v = T.alloc_var("int32")
            nv_tmp = T.alloc_var("int32")
            q0_tmp = T.alloc_var("int32")
            tv_tmp = T.alloc_var("int32")
            num_valid_v = T.alloc_var("int32")
            qsl0_v = T.alloc_var("int32")
            total_valid_v = T.alloc_var("int32")
            lo_v = T.alloc_var("int32")
            hi_v = T.alloc_var("int32")
            mid_v = T.alloc_var("int32")
            r_v = T.alloc_var("int32")
            sr_v = T.alloc_var("int32")
            er_v = T.alloc_var("int32")
            slot_tmp_v = T.alloc_var("int32")
            local_v = T.alloc_var("int32")
            slot_v = T.alloc_var("int32")

            c0 = cx * BC
            t0 = tx * BT
            nr_q_v = NR_Q_P1 - 1

            if tid == 0:
                if skip_if_decode_only:
                    run_tmp_v = T.if_then_else(
                        T.Cast("int32", Distribution[0]) == T.Cast("int32", Distribution[2]),
                        0,
                        1,
                    )
                else:
                    run_tmp_v = 1
                hdr_sh[3] = run_tmp_v
                if run_tmp_v != 0:
                    nv_tmp = T.min(T.max(T.Cast("int32", Distribution[2]), 0), nr_q_v)
                    q0_tmp = T.min(T.max(T.Cast("int32", QueryStartLoc[0]), 0), NT)
                    tv_tmp = T.min(T.max(T.Cast("int32", QueryStartLoc[nv_tmp]), 0), NT)
                    hdr_sh[0] = nv_tmp
                    hdr_sh[1] = q0_tmp
                    hdr_sh[2] = tv_tmp
                else:
                    hdr_sh[0] = 0
                    hdr_sh[1] = 0
                    hdr_sh[2] = 0
            T.sync_threads()

            num_valid_v = hdr_sh[0]
            qsl0_v = hdr_sh[1]
            total_valid_v = hdr_sh[2]
            run_v = hdr_sh[3]

            for _run in T.serial(run_v):
                # Resolve (local_offset, pool_slot) for every token in the BT tile in parallel
                if tid < BT:
                    g_t = t0 + tid
                    tok_local_sh[tid] = -1
                    tok_slot_sh[tid] = -1
                    if (num_valid_v > 0) & (g_t >= qsl0_v) & (g_t < total_valid_v) & (g_t < NT):
                        gt_safe = T.min(g_t, T.max(nr_q_v - 1, 0))
                        fast_s0 = T.Cast("int32", QueryStartLoc[gt_safe])
                        fast_s1 = T.Cast("int32", QueryStartLoc[gt_safe + 1])
                        if (g_t < num_valid_v) & (fast_s0 == g_t) & (fast_s1 == g_t + 1):
                            r_v = g_t
                        else:
                            lo_v = 0
                            hi_v = num_valid_v
                            for _step in T.serial(bsearch_steps):
                                mid_v = (lo_v + hi_v) // 2
                                q_mid = T.Cast("int32", QueryStartLoc[T.min(mid_v, nr_q_v)])
                                go_right = (lo_v < hi_v) & (q_mid <= g_t)
                                go_left = (lo_v < hi_v) & (q_mid > g_t)
                                lo_v = T.if_then_else(go_right, mid_v + 1, lo_v)
                                hi_v = T.if_then_else(go_left, mid_v, hi_v)
                            r_v = T.min(T.max(lo_v - 1, 0), T.max(nr_q_v - 1, 0))
                        sr_v = T.Cast("int32", QueryStartLoc[r_v])
                        er_v = T.Cast("int32", QueryStartLoc[r_v + 1])
                        if (r_v < num_valid_v) & (g_t >= sr_v) & (g_t < er_v):
                            tok_local_sh[tid] = g_t - sr_v
                            if r_v < NR_S:
                                slot_tmp_v = T.Cast("int32", StateIndices[r_v])
                                tok_slot_sh[tid] = T.if_then_else((slot_tmp_v >= 0) & (slot_tmp_v < NS), slot_tmp_v, -1)

                # Load depthwise kernel [BC, W] and optional bias [BC] into SMEM
                for idx in T.serial(T.ceildiv(BC * W, THREADS)):
                    flat = idx * THREADS + tid
                    if flat < BC * W:
                        cl = flat // W
                        k = flat - cl * W
                        gc = c0 + cl
                        W_sh[cl, k] = T.if_then_else(gc < C, T.Cast(accum, Kernel[T.min(gc, C - 1), k]), 0.0)

                if has_bias:
                    for idx in T.serial(T.ceildiv(BC, THREADS)):
                        cl = idx * THREADS + tid
                        if cl < BC:
                            gc = c0 + cl
                            B_sh[cl] = T.if_then_else(gc < C, T.Cast(accum, Bias[T.min(gc, C - 1)]), 0.0)

                # Load input + left halo [BT + W - 1, BC] coalesced along channels
                if use_smem_halo:
                    for idx in T.serial(T.ceildiv(HALO_S * BC, THREADS)):
                        flat = idx * THREADS + tid
                        if flat < HALO_S * BC:
                            h = flat // BC
                            cl = flat - h * BC
                            gt = t0 - (W - 1) + h
                            gc = c0 + cl
                            if (gt >= 0) & (gt < NT) & (gc < C):
                                X_sh[h, cl] = X[gt, gc]
                            else:
                                X_sh[h, cl] = T.Cast(x_ts, 0.0)

                T.sync_threads()

                c_loc = tid % BC
                row_lane = tid // BC
                g_c = c0 + c_loc

                for rstep in T.serial(BT_STEPS):
                    i = rstep * ROWS_PER_STEP + row_lane
                    if (i < BT) & (g_c < C):
                        g_t = t0 + i
                        if g_t < NT:
                            local_v = tok_local_sh[i]
                            slot_v = tok_slot_sh[i]
                            if local_v >= 0:
                                if has_bias:
                                    acc_v = B_sh[c_loc]
                                else:
                                    acc_v = 0.0

                                if local_v >= (W - 1):
                                    for k in T.serial(W):
                                        if use_smem_halo:
                                            acc_v = acc_v + T.Cast(accum, X_sh[i + k, c_loc]) * W_sh[c_loc, k]
                                        else:
                                            acc_v = acc_v + T.Cast(accum, X[g_t - (W - 1 - k), g_c]) * W_sh[c_loc, k]
                                else:
                                    for k in T.serial(W):
                                        lag = (W - 1) - k
                                        if local_v >= lag:
                                            if use_smem_halo:
                                                acc_v = acc_v + T.Cast(accum, X_sh[i + k, c_loc]) * W_sh[c_loc, k]
                                            else:
                                                acc_v = acc_v + T.Cast(accum, X[g_t - lag, g_c]) * W_sh[c_loc, k]
                                        else:
                                            if slot_v >= 0:
                                                hist_j = k + 1 + local_v
                                                acc_v = (
                                                    acc_v
                                                    + T.Cast(accum, ConvState[slot_v, g_c, hist_j]) * W_sh[c_loc, k]
                                                )

                                if apply_silu:
                                    if acc_v >= 0.0:
                                        acc_v = acc_v / (1.0 + T.exp(-acc_v))
                                    else:
                                        silu_exp_v = T.exp(acc_v)
                                        acc_v = (acc_v * silu_exp_v) / (1.0 + silu_exp_v)
                                Out[g_t, g_c] = T.Cast(x_ts, acc_v)
                            else:
                                Out[g_t, g_c] = T.Cast(x_ts, 0.0)

    return ragged_conv1d_fwd


def make_ragged_conv1d_state_update_prim_func(
    *,
    num_tokens: int,
    conv_dim: int,
    num_slots: int,
    num_qsl_seqs: int,
    num_state_indices: int,
    d_conv: int,
    x_dtype,
    st_dtype,
    block_c: int = 128,
    skip_if_decode_only: bool = False,
):
    """Build in-place rolling ``conv_state`` update ``@T.prim_func``.

    Updates only active slots (``r < Distribution[2]``, ``len_r > 0``,
    ``0 <= state_indices[r] < num_slots``) race-free by staging all ``d_conv``
    values in SMEM before writing back to aliased ``ConvStateOut``. When
    ``skip_if_decode_only=True`` and ``Distribution[0] == Distribution[2]``,
    leaves ``ConvStateOut`` completely untouched.

    Grid: ``(max(1, min(num_qsl_seqs, num_state_indices)), ceildiv(conv_dim, block_c))``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={1: 0}``):
        ``(X, ConvState, QueryStartLoc, StateIndices, Distribution, ConvStateOut)``
    """
    _ = num_tokens, num_slots, num_qsl_seqs, num_state_indices
    x_ts = _dtype_str(x_dtype)
    st_ts = _dtype_str(st_dtype)

    NT = tilelang_dynamic("NT", "int32")
    C = int(conv_dim)
    NS = tilelang_dynamic("NS", "int32")
    NR_Q_P1 = tilelang_dynamic("NR_Q_P1", "int32")
    NR_S = tilelang_dynamic("NR_S", "int32")
    W = int(d_conv)
    BC = int(block_c)
    threads = BC

    @T.prim_func
    def ragged_conv1d_state_update(
        X: T.Tensor((NT, C), x_ts),
        ConvState: T.Tensor((NS, C, W), st_ts),
        QueryStartLoc: T.Tensor((NR_Q_P1,), "int32"),
        StateIndices: T.Tensor((NR_S,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        ConvStateOut: T.Tensor((NS, C, W), st_ts),
    ):
        with T.Kernel(T.max(1, T.min(NR_Q_P1 - 1, NR_S)), T.ceildiv(C, BC), threads=threads) as (rx, cx):
            tid = T.get_thread_binding(0)
            # [active, slot, len_r, end_r]
            meta_sh = T.alloc_shared((4,), "int32")
            old_sh = T.alloc_shared((BC, W), st_ts)

            nr_q_tmp = T.alloc_var("int32")
            run_tmp_v = T.alloc_var("int32")
            nv_tmp = T.alloc_var("int32")
            sr_tmp = T.alloc_var("int32")
            er_tmp = T.alloc_var("int32")
            len_tmp = T.alloc_var("int32")
            slot_tmp = T.alloc_var("int32")

            if tid == 0:
                nr_q_tmp = NR_Q_P1 - 1
                if skip_if_decode_only:
                    run_tmp_v = T.if_then_else(
                        T.Cast("int32", Distribution[0]) == T.Cast("int32", Distribution[2]),
                        0,
                        1,
                    )
                else:
                    run_tmp_v = 1
                nv_tmp = T.min(T.max(T.Cast("int32", Distribution[2]), 0), nr_q_tmp)
                meta_sh[0] = 0
                meta_sh[1] = 0
                meta_sh[2] = 0
                meta_sh[3] = 0
                if (run_tmp_v != 0) & (rx < nv_tmp) & (rx < nr_q_tmp) & (rx < NR_S):
                    sr_tmp = T.Cast("int32", QueryStartLoc[rx])
                    er_tmp = T.Cast("int32", QueryStartLoc[rx + 1])
                    len_tmp = er_tmp - sr_tmp
                    slot_tmp = T.Cast("int32", StateIndices[rx])
                    if (len_tmp > 0) & (slot_tmp >= 0) & (slot_tmp < NS):
                        meta_sh[0] = 1
                        meta_sh[1] = slot_tmp
                        meta_sh[2] = len_tmp
                        meta_sh[3] = er_tmp
            T.sync_threads()

            active_v = T.alloc_var("int32")
            slot_v = T.alloc_var("int32")
            len_v = T.alloc_var("int32")
            end_v = T.alloc_var("int32")
            active_v = meta_sh[0]
            slot_v = meta_sh[1]
            len_v = meta_sh[2]
            end_v = meta_sh[3]

            g_c = cx * BC + tid
            if (active_v != 0) & (g_c < C):
                for j in T.serial(W):
                    old_j = len_v + j
                    if old_j < W:
                        old_sh[tid, j] = ConvState[slot_v, g_c, old_j]
                    else:
                        x_idx = T.min(T.max(end_v - W + j, 0), NT - 1)
                        old_sh[tid, j] = T.Cast(st_ts, X[x_idx, g_c])
                for j in T.serial(W):
                    ConvStateOut[slot_v, g_c, j] = old_sh[tid, j]

    return ragged_conv1d_state_update
