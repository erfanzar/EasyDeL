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

"""Native TileLang ``@T.prim_func`` forward and backward kernels for ``causal_conv1d``.

Designed for Blackwell B300 (``sm_103a``) / Hopper (``sm_90``) GPUs:

* **Vectorized Streaming Forward** (:func:`make_causal_conv1d_fwd_vec_stream_prim_func`):
  zero-SMEM, zero-barrier direct-register shift-register kernel for
  ``dilation == 1, 1 <= width <= 8, dim % vec == 0`` (``VEC = 8`` 128-bit
  ``LDG.E.128``/``STG.E.128`` for bf16/fp16 with ``width <= 4``; ``VEC = 4``
  for fp32 or ``5 <= width <= 8``). Batches 4 consecutive timesteps of
  vectorized global loads per loop iteration for high HBM3e MLP, keeps
  weights/bias/history strictly in per-thread registers, and fuses hardware
  SFU SiLU (``x / (1 + exp2(-x * log2e))``).
* **Fallback Streaming / General Forward**
  (:func:`make_causal_conv1d_fwd_stream_prim_func`,
  :func:`make_causal_conv1d_fwd_prim_func`): unaligned-``dim`` streaming path,
  dilated SMEM-halo path, and coalesced single-token decode path.
* **State Update** (:func:`make_causal_conv1d_state_prim_func`): coalesced
  rolling ``conv_state`` output kernel when ``return_conv_state=True``.
* **Backward** (via ``jax.custom_vjp``):
  - Zero-SMEM, zero-barrier, single-pass forward-walking vectorized training
    fast path (:func:`make_causal_conv1d_bwd_dx_dwb_vec_fused_prim_func`):
    for ``has_state=False``, ``has_dnew_state=False``, ``dilation == 1``,
    ``1 <= width <= 8``, ``dim % vec == 0``. Walks forward with lag-indexed
    ``X`` and ``dZ`` shift registers, batches 4 timesteps (8 vectorized loads
    of ``X`` and ``dY``) per iteration, recomputes ``z``/``dZ`` once in
    registers, accumulates all ``width`` weight taps + optional bias in FP32
    registers, and emits vectorized ``dX`` directly with zero global ``dZ``,
    zero SMEM, zero barriers, and zero per-tile halo reloads.
  - Parallel split-``S`` partials reduction
    (:func:`make_causal_conv1d_bwd_dwb_reduce_prim_func`): 2D ``(D, W_OUT)``
    grid with intra-CTA split-``S`` tree reduction in bank-conflict-free SMEM.
  - Unaligned / dilated zero-``dZ`` fused training paths
    (:func:`make_causal_conv1d_bwd_dx_dwb_fused_prim_func`,
    :func:`make_causal_conv1d_bwd_dx_fused_prim_func`,
    :func:`make_causal_conv1d_bwd_dwb_fused_partials_prim_func`).
  - General fallback path (state carry, ``dNewState``, ``width > 8``,
    ``max_lag > 32``, or single-token ``block_s == 1``):
    :func:`make_causal_conv1d_bwd_dz_prim_func`,
    :func:`make_causal_conv1d_bwd_dx_prim_func`,
    :func:`make_causal_conv1d_bwd_dwb_prim_func`,
    :func:`make_causal_conv1d_bwd_dstate_prim_func`.
"""

import jax.numpy as jnp
import tilelang.language as T

_LOG2E: float = 1.4426950408889634


def _dtype_str(dtype) -> str:
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang causal_conv1d: {dtype}")
    return mapping[canonical]


def make_causal_conv1d_fwd_prim_func(
    *,
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    dilation: int,
    has_bias: bool,
    has_state: bool,
    state_len: int,
    has_seg: bool,
    use_silu: bool,
    x_dtype,
    w_dtype,
    b_dtype,
    st_dtype,
    block_s: int = 128,
    block_c: int = 64,
    threads: int = 256,
):
    """Build the forward ``@T.prim_func`` for dense causal depthwise 1D conv.

    Grid: ``(ceildiv(dim, block_c), ceildiv(seq_len, block_s), batch)``.

    Buffer contract (``out_idx=None``):
        ``(X, Weight, Bias, ConvState, SegIds, Out)``
    """
    x_ts = _dtype_str(x_dtype)
    w_ts = _dtype_str(w_dtype)
    b_ts = _dtype_str(b_dtype)
    st_ts = _dtype_str(st_dtype)
    accum = "float32"

    B = int(batch)
    S = int(seq_len)
    D = int(dim)
    W = int(width)
    DIL = int(dilation)
    MAX_LAG = (W - 1) * DIL
    BS = int(block_s)
    BC = int(block_c)
    THREADS = int(threads)
    if THREADS % BC != 0:
        raise ValueError(f"threads ({THREADS}) must be a multiple of block_c ({BC}).")
    ROWS_PER_STEP = THREADS // BC

    B_LEN = D if has_bias else 1
    ST_B = B if has_state else 1
    ST_D = D if has_state else 1
    ST_L = max(1, int(state_len)) if has_state else 1
    REAL_ST_L = int(state_len) if has_state else 0
    SEG_B = B if has_seg else 1
    SEG_S = S if has_seg else 1

    use_smem_halo = (MAX_LAG <= 32) and (BS > 1)
    HALO_S = BS + MAX_LAG
    HALO_PAD = ((HALO_S + 3) // 4) * 4

    if use_smem_halo:

        @T.prim_func
        def causal_conv1d_fwd_smem(
            X: T.Tensor((B, S, D), x_ts),
            Weight: T.Tensor((D, W), w_ts),
            Bias: T.Tensor((B_LEN,), b_ts),
            ConvState: T.Tensor((ST_B, ST_D, ST_L), st_ts),
            SegIds: T.Tensor((SEG_B, SEG_S), "int32"),
            Out: T.Tensor((B, S, D), x_ts),
        ):
            with T.Kernel(T.ceildiv(D, BC), T.ceildiv(S, BS), B, threads=THREADS) as (cx, sx, b):
                tid = T.get_thread_binding(0)
                X_sh = T.alloc_shared((HALO_PAD, BC), x_ts)
                W_sh = T.alloc_shared((W, BC), accum)
                if has_bias:
                    B_sh = T.alloc_shared((BC,), accum)
                if has_seg:
                    Seg_sh = T.alloc_shared((HALO_PAD,), "int32")
                    cur_seg_v = T.alloc_var("int32")
                acc_v = T.alloc_var(accum)

                s0 = sx * BS
                c0 = cx * BC
                c_loc = tid % BC
                row_lane = tid // BC
                g_c = c0 + c_loc

                for rstep in T.serial(T.ceildiv(HALO_S, ROWS_PER_STEP)):
                    t_loc = rstep * ROWS_PER_STEP + row_lane
                    if t_loc < HALO_S:
                        g_t = s0 - MAX_LAG + t_loc
                        if g_c < D:
                            if (g_t >= 0) & (g_t < S):
                                X_sh[t_loc, c_loc] = X[b, g_t, g_c]
                            elif g_t < 0:
                                if has_state:
                                    st_idx = REAL_ST_L + g_t
                                    if (st_idx >= 0) & (st_idx < REAL_ST_L):
                                        X_sh[t_loc, c_loc] = T.Cast(x_ts, ConvState[b, g_c, st_idx])
                                    else:
                                        X_sh[t_loc, c_loc] = T.Cast(x_ts, 0.0)
                                else:
                                    X_sh[t_loc, c_loc] = T.Cast(x_ts, 0.0)
                            else:
                                X_sh[t_loc, c_loc] = T.Cast(x_ts, 0.0)
                        else:
                            X_sh[t_loc, c_loc] = T.Cast(x_ts, 0.0)

                for idx in T.serial(T.ceildiv(BC * W, THREADS)):
                    flat = idx * THREADS + tid
                    if flat < BC * W:
                        w_c = flat // W
                        w_k = flat - w_c * W
                        w_gc = c0 + w_c
                        W_sh[w_k, w_c] = T.if_then_else(w_gc < D, T.Cast(accum, Weight[T.min(w_gc, D - 1), w_k]), 0.0)

                if has_bias:
                    if row_lane == 0:
                        B_sh[c_loc] = T.if_then_else(g_c < D, T.Cast(accum, Bias[T.min(g_c, D - 1)]), 0.0)

                if has_seg:
                    for idx in T.serial(T.ceildiv(HALO_S, THREADS)):
                        t_loc = idx * THREADS + tid
                        if t_loc < HALO_S:
                            g_t = s0 - MAX_LAG + t_loc
                            if (g_t >= 0) & (g_t < S):
                                Seg_sh[t_loc] = SegIds[b, g_t]
                            elif g_t < 0:
                                first_s = SegIds[b, 0]
                                Seg_sh[t_loc] = T.if_then_else(first_s >= 0, first_s, -2)
                            else:
                                Seg_sh[t_loc] = -2

                T.sync_threads()

                for rstep in T.serial(T.ceildiv(BS, ROWS_PER_STEP)):
                    t_loc = rstep * ROWS_PER_STEP + row_lane
                    if t_loc < BS:
                        g_t = s0 + t_loc
                        if (g_t < S) & (g_c < D):
                            if has_bias:
                                acc_v = B_sh[c_loc]
                            else:
                                acc_v = 0.0
                            if has_seg:
                                cur_seg_v = Seg_sh[MAX_LAG + t_loc]
                            for k in T.serial(W):
                                src_loc = t_loc + k * DIL
                                val = T.Cast(accum, X_sh[src_loc, c_loc]) * W_sh[k, c_loc]
                                if has_seg:
                                    ok = (cur_seg_v >= 0) & (Seg_sh[src_loc] == cur_seg_v)
                                    acc_v = acc_v + T.if_then_else(ok, val, 0.0)
                                else:
                                    acc_v = acc_v + val
                            if use_silu:
                                v_act = acc_v / (1.0 + T.exp2(-acc_v * _LOG2E))
                            else:
                                v_act = acc_v
                            if has_seg:
                                v_final = T.if_then_else(cur_seg_v >= 0, v_act, 0.0)
                            else:
                                v_final = v_act
                            Out[b, g_t, g_c] = T.Cast(x_ts, v_final)

        return causal_conv1d_fwd_smem

    @T.prim_func
    def causal_conv1d_fwd_direct(
        X: T.Tensor((B, S, D), x_ts),
        Weight: T.Tensor((D, W), w_ts),
        Bias: T.Tensor((B_LEN,), b_ts),
        ConvState: T.Tensor((ST_B, ST_D, ST_L), st_ts),
        SegIds: T.Tensor((SEG_B, SEG_S), "int32"),
        Out: T.Tensor((B, S, D), x_ts),
    ):
        with T.Kernel(T.ceildiv(D, BC), T.ceildiv(S, BS), B, threads=THREADS) as (cx, sx, b):
            tid = T.get_thread_binding(0)
            W_sh = T.alloc_shared((W, BC), accum)
            if has_bias:
                B_sh = T.alloc_shared((BC,), accum)
            if has_seg:
                cur_seg_v = T.alloc_var("int32")
            acc_v = T.alloc_var(accum)

            s0 = sx * BS
            c0 = cx * BC
            c_loc = tid % BC
            row_lane = tid // BC
            g_c = c0 + c_loc

            for idx in T.serial(T.ceildiv(BC * W, THREADS)):
                flat = idx * THREADS + tid
                if flat < BC * W:
                    w_c = flat // W
                    w_k = flat - w_c * W
                    w_gc = c0 + w_c
                    W_sh[w_k, w_c] = T.if_then_else(w_gc < D, T.Cast(accum, Weight[T.min(w_gc, D - 1), w_k]), 0.0)

            if has_bias:
                if row_lane == 0:
                    B_sh[c_loc] = T.if_then_else(g_c < D, T.Cast(accum, Bias[T.min(g_c, D - 1)]), 0.0)

            T.sync_threads()

            for rstep in T.serial(T.ceildiv(BS, ROWS_PER_STEP)):
                t_loc = rstep * ROWS_PER_STEP + row_lane
                if t_loc < BS:
                    g_t = s0 + t_loc
                    if (g_t < S) & (g_c < D):
                        if has_bias:
                            acc_v = B_sh[c_loc]
                        else:
                            acc_v = 0.0
                        if has_seg:
                            cur_seg_v = SegIds[b, g_t]
                        for k in T.serial(W):
                            lag = (W - 1 - k) * DIL
                            src_t = g_t - lag
                            if src_t >= 0:
                                if has_seg:
                                    ok = (cur_seg_v >= 0) & (SegIds[b, src_t] == cur_seg_v)
                                    term = T.if_then_else(ok, T.Cast(accum, X[b, src_t, g_c]), 0.0)
                                else:
                                    term = T.Cast(accum, X[b, src_t, g_c])
                                acc_v = acc_v + term * W_sh[k, c_loc]
                            elif has_state:
                                st_idx = REAL_ST_L + src_t
                                if (st_idx >= 0) & (st_idx < REAL_ST_L):
                                    if has_seg:
                                        first_s = SegIds[b, 0]
                                        ok = (cur_seg_v >= 0) & (first_s >= 0) & (first_s == cur_seg_v)
                                        term = T.if_then_else(ok, T.Cast(accum, ConvState[b, g_c, st_idx]), 0.0)
                                    else:
                                        term = T.Cast(accum, ConvState[b, g_c, st_idx])
                                    acc_v = acc_v + term * W_sh[k, c_loc]
                        if use_silu:
                            v_act = acc_v / (1.0 + T.exp2(-acc_v * _LOG2E))
                        else:
                            v_act = acc_v
                        if has_seg:
                            v_final = T.if_then_else(cur_seg_v >= 0, v_act, 0.0)
                        else:
                            v_final = v_act
                        Out[b, g_t, g_c] = T.Cast(x_ts, v_final)

    return causal_conv1d_fwd_direct


def make_causal_conv1d_fwd_stream_prim_func(
    *,
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    has_bias: bool,
    has_state: bool,
    state_len: int,
    has_seg: bool,
    use_silu: bool,
    x_dtype,
    w_dtype,
    b_dtype,
    st_dtype,
    split_s: int = 1,
    block_t: int = 32,
    block_c: int = 256,
):
    """Build vectorized streaming shift-register forward ``@T.prim_func`` (``dilation == 1, 1 <= width <= 8``).

    Each CTA owns one ``(block_c, split_s, batch)`` slice with ``threads = block_c``
    (1 thread per channel). Weights, optional bias, and the ``width - 1`` causal
    history taps live strictly in per-thread FP32 scalar registers across all
    sequence tiles in the split, eliminating repeated weight/halo HBM loads and
    reducing SMEM traffic to a single coalesced read per timestep. Full tiles
    transfer via 128-bit vectorized ``T.copy`` (``X -> X_sh`` and ``Out_sh -> Out``),
    and SiLU uses hardware SFU ``T.exp2(-z * log2e)``.

    Grid: ``(ceildiv(dim, block_c), split_s, batch)``.

    Buffer contract (``out_idx=None``):
        ``(X, Weight, Bias, ConvState, SegIds, Out)``
    """
    x_ts = _dtype_str(x_dtype)
    w_ts = _dtype_str(w_dtype)
    b_ts = _dtype_str(b_dtype)
    st_ts = _dtype_str(st_dtype)
    accum = "float32"

    B = int(batch)
    S = int(seq_len)
    D = int(dim)
    W = int(width)
    if W < 1 or W > 8:
        raise ValueError(f"make_causal_conv1d_fwd_stream_prim_func requires 1 <= width <= 8, got {W}.")
    MAX_LAG = W - 1
    BT = int(block_t)
    BC = int(block_c)
    THREADS = BC
    SPLIT_S = max(1, int(split_s))
    NUM_TILES = (S + BT - 1) // BT
    TILES_PER_SPLIT = (NUM_TILES + SPLIT_S - 1) // SPLIT_S

    elem_bytes = int(jnp.dtype(x_dtype).itemsize)
    d_aligned = (D % BC == 0) and ((BC * elem_bytes) % 16 == 0)
    s_aligned = (S % BT == 0) and (NUM_TILES == SPLIT_S * TILES_PER_SPLIT)
    fast_tcopy = s_aligned and d_aligned

    B_LEN = D if has_bias else 1
    ST_B = B if has_state else 1
    ST_D = D if has_state else 1
    ST_L = max(1, int(state_len)) if has_state else 1
    REAL_ST_L = int(state_len) if has_state else 0
    SEG_B = B if has_seg else 1
    SEG_S = S if has_seg else 1

    has_h0 = W > 1
    has_h1 = W > 2
    has_h2 = W > 3
    has_h3 = W > 4
    has_h4 = W > 5
    has_h5 = W > 6
    has_h6 = W > 7

    @T.prim_func
    def causal_conv1d_fwd_stream(
        X: T.Tensor((B, S, D), x_ts),
        Weight: T.Tensor((D, W), w_ts),
        Bias: T.Tensor((B_LEN,), b_ts),
        ConvState: T.Tensor((ST_B, ST_D, ST_L), st_ts),
        SegIds: T.Tensor((SEG_B, SEG_S), "int32"),
        Out: T.Tensor((B, S, D), x_ts),
    ):
        with T.Kernel(T.ceildiv(D, BC), SPLIT_S, B, threads=THREADS) as (cx, sp, b):
            tid = T.get_thread_binding(0)
            X_sh = T.alloc_shared((BT, BC), x_ts)
            Out_sh = T.alloc_shared((BT, BC), x_ts)
            if has_seg:
                # Pad to a 1024-byte multiple (256 int32s) so SM100 TMA SWIZZLE_128B
                # buffers stay strictly 1024-byte aligned in shared.dyn.
                Seg_sh = T.alloc_shared((((BT + 255) // 256) * 256,), "int32")

            w_last = T.alloc_var(accum)
            if has_h0:
                w0 = T.alloc_var(accum)
                xh_0 = T.alloc_var(accum)
            if has_h1:
                w1 = T.alloc_var(accum)
                xh_1 = T.alloc_var(accum)
            if has_h2:
                w2 = T.alloc_var(accum)
                xh_2 = T.alloc_var(accum)
            if has_h3:
                w3 = T.alloc_var(accum)
                xh_3 = T.alloc_var(accum)
            if has_h4:
                w4 = T.alloc_var(accum)
                xh_4 = T.alloc_var(accum)
            if has_h5:
                w5 = T.alloc_var(accum)
                xh_5 = T.alloc_var(accum)
            if has_h6:
                w6 = T.alloc_var(accum)
                xh_6 = T.alloc_var(accum)
            if has_bias:
                b_reg = T.alloc_var(accum)
            if has_seg:
                if has_h0:
                    sh_0 = T.alloc_var("int32")
                if has_h1:
                    sh_1 = T.alloc_var("int32")
                if has_h2:
                    sh_2 = T.alloc_var("int32")
                if has_h3:
                    sh_3 = T.alloc_var("int32")
                if has_h4:
                    sh_4 = T.alloc_var("int32")
                if has_h5:
                    sh_5 = T.alloc_var("int32")
                if has_h6:
                    sh_6 = T.alloc_var("int32")
                cur_seg = T.alloc_var("int32")
                first_seg = T.alloc_var("int32")
            x_cur = T.alloc_var(accum)
            z_v = T.alloc_var(accum)
            v_act = T.alloc_var(accum)

            c0 = cx * BC
            g_c = c0 + tid
            split_s0 = sp * TILES_PER_SPLIT * BT

            if g_c < D:
                w_last = T.Cast(accum, Weight[g_c, W - 1])
                if has_h0:
                    w0 = T.Cast(accum, Weight[g_c, 0])
                if has_h1:
                    w1 = T.Cast(accum, Weight[g_c, 1])
                if has_h2:
                    w2 = T.Cast(accum, Weight[g_c, 2])
                if has_h3:
                    w3 = T.Cast(accum, Weight[g_c, 3])
                if has_h4:
                    w4 = T.Cast(accum, Weight[g_c, 4])
                if has_h5:
                    w5 = T.Cast(accum, Weight[g_c, 5])
                if has_h6:
                    w6 = T.Cast(accum, Weight[g_c, 6])
                if has_bias:
                    b_reg = T.Cast(accum, Bias[g_c])
            else:
                w_last = 0.0
                if has_h0:
                    w0 = 0.0
                if has_h1:
                    w1 = 0.0
                if has_h2:
                    w2 = 0.0
                if has_h3:
                    w3 = 0.0
                if has_h4:
                    w4 = 0.0
                if has_h5:
                    w5 = 0.0
                if has_h6:
                    w6 = 0.0
                if has_bias:
                    b_reg = 0.0

            if has_h0:
                xh_0 = 0.0
            if has_h1:
                xh_1 = 0.0
            if has_h2:
                xh_2 = 0.0
            if has_h3:
                xh_3 = 0.0
            if has_h4:
                xh_4 = 0.0
            if has_h5:
                xh_5 = 0.0
            if has_h6:
                xh_6 = 0.0
            if has_seg:
                first_seg = SegIds[b, 0]
                if has_h0:
                    sh_0 = -2
                if has_h1:
                    sh_1 = -2
                if has_h2:
                    sh_2 = -2
                if has_h3:
                    sh_3 = -2
                if has_h4:
                    sh_4 = -2
                if has_h5:
                    sh_5 = -2
                if has_h6:
                    sh_6 = -2

            # Seed the W - 1 causal history registers from X[split_s0 - MAX_LAG : split_s0] (or ConvState).
            if MAX_LAG > 0:
                if split_s0 < S:
                    for h_i in T.unroll(MAX_LAG):
                        g_h = split_s0 - MAX_LAG + h_i
                        if g_c < D:
                            if (g_h >= 0) & (g_h < S):
                                x_cur = T.Cast(accum, X[b, g_h, g_c])
                            elif g_h < 0:
                                if has_state:
                                    st_idx = REAL_ST_L + g_h
                                    if (st_idx >= 0) & (st_idx < REAL_ST_L):
                                        x_cur = T.Cast(accum, ConvState[b, g_c, st_idx])
                                    else:
                                        x_cur = 0.0
                                else:
                                    x_cur = 0.0
                            else:
                                x_cur = 0.0
                        else:
                            x_cur = 0.0

                        if has_seg:
                            if (g_h >= 0) & (g_h < S):
                                cur_seg = SegIds[b, g_h]
                            elif g_h < 0:
                                cur_seg = T.if_then_else(first_seg >= 0, first_seg, -2)
                            else:
                                cur_seg = -2

                        if has_h0:
                            if has_h1:
                                xh_0 = xh_1
                            else:
                                xh_0 = x_cur
                        if has_h1:
                            if has_h2:
                                xh_1 = xh_2
                            else:
                                xh_1 = x_cur
                        if has_h2:
                            if has_h3:
                                xh_2 = xh_3
                            else:
                                xh_2 = x_cur
                        if has_h3:
                            if has_h4:
                                xh_3 = xh_4
                            else:
                                xh_3 = x_cur
                        if has_h4:
                            if has_h5:
                                xh_4 = xh_5
                            else:
                                xh_4 = x_cur
                        if has_h5:
                            if has_h6:
                                xh_5 = xh_6
                            else:
                                xh_5 = x_cur
                        if has_h6:
                            xh_6 = x_cur

                        if has_seg:
                            if has_h0:
                                if has_h1:
                                    sh_0 = sh_1
                                else:
                                    sh_0 = cur_seg
                            if has_h1:
                                if has_h2:
                                    sh_1 = sh_2
                                else:
                                    sh_1 = cur_seg
                            if has_h2:
                                if has_h3:
                                    sh_2 = sh_3
                                else:
                                    sh_2 = cur_seg
                            if has_h3:
                                if has_h4:
                                    sh_3 = sh_4
                                else:
                                    sh_3 = cur_seg
                            if has_h4:
                                if has_h5:
                                    sh_4 = sh_5
                                else:
                                    sh_4 = cur_seg
                            if has_h5:
                                if has_h6:
                                    sh_5 = sh_6
                                else:
                                    sh_5 = cur_seg
                            if has_h6:
                                sh_6 = cur_seg

            for local_tile in T.serial(TILES_PER_SPLIT):
                tile_s0 = (sp * TILES_PER_SPLIT + local_tile) * BT
                if fast_tcopy:
                    T.copy(X[b, tile_s0 : tile_s0 + BT, c0 : c0 + BC], X_sh)
                    if has_seg:
                        for s_i in T.serial(T.ceildiv(BT, THREADS)):
                            seg_loc = s_i * THREADS + tid
                            if seg_loc < BT:
                                Seg_sh[seg_loc] = SegIds[b, tile_s0 + seg_loc]
                    T.sync_threads()

                    for t_loc in T.serial(BT):
                        x_cur = T.Cast(accum, X_sh[t_loc, tid])
                        if has_bias:
                            z_v = b_reg
                        else:
                            z_v = 0.0
                        if has_seg:
                            cur_seg = Seg_sh[t_loc]
                            if has_h0:
                                z_v = z_v + T.if_then_else((cur_seg >= 0) & (sh_0 == cur_seg), xh_0 * w0, 0.0)
                            if has_h1:
                                z_v = z_v + T.if_then_else((cur_seg >= 0) & (sh_1 == cur_seg), xh_1 * w1, 0.0)
                            if has_h2:
                                z_v = z_v + T.if_then_else((cur_seg >= 0) & (sh_2 == cur_seg), xh_2 * w2, 0.0)
                            if has_h3:
                                z_v = z_v + T.if_then_else((cur_seg >= 0) & (sh_3 == cur_seg), xh_3 * w3, 0.0)
                            if has_h4:
                                z_v = z_v + T.if_then_else((cur_seg >= 0) & (sh_4 == cur_seg), xh_4 * w4, 0.0)
                            if has_h5:
                                z_v = z_v + T.if_then_else((cur_seg >= 0) & (sh_5 == cur_seg), xh_5 * w5, 0.0)
                            if has_h6:
                                z_v = z_v + T.if_then_else((cur_seg >= 0) & (sh_6 == cur_seg), xh_6 * w6, 0.0)
                            z_v = z_v + T.if_then_else(cur_seg >= 0, x_cur * w_last, 0.0)
                        else:
                            if has_h0:
                                z_v = z_v + xh_0 * w0
                            if has_h1:
                                z_v = z_v + xh_1 * w1
                            if has_h2:
                                z_v = z_v + xh_2 * w2
                            if has_h3:
                                z_v = z_v + xh_3 * w3
                            if has_h4:
                                z_v = z_v + xh_4 * w4
                            if has_h5:
                                z_v = z_v + xh_5 * w5
                            if has_h6:
                                z_v = z_v + xh_6 * w6
                            z_v = z_v + x_cur * w_last

                        if use_silu:
                            v_act = z_v / (1.0 + T.exp2(-z_v * _LOG2E))
                        else:
                            v_act = z_v
                        if has_seg:
                            v_act = T.if_then_else(cur_seg >= 0, v_act, 0.0)
                        Out_sh[t_loc, tid] = T.Cast(x_ts, v_act)

                        if has_h0:
                            if has_h1:
                                xh_0 = xh_1
                            else:
                                xh_0 = x_cur
                        if has_h1:
                            if has_h2:
                                xh_1 = xh_2
                            else:
                                xh_1 = x_cur
                        if has_h2:
                            if has_h3:
                                xh_2 = xh_3
                            else:
                                xh_2 = x_cur
                        if has_h3:
                            if has_h4:
                                xh_3 = xh_4
                            else:
                                xh_3 = x_cur
                        if has_h4:
                            if has_h5:
                                xh_4 = xh_5
                            else:
                                xh_4 = x_cur
                        if has_h5:
                            if has_h6:
                                xh_5 = xh_6
                            else:
                                xh_5 = x_cur
                        if has_h6:
                            xh_6 = x_cur

                        if has_seg:
                            if has_h0:
                                if has_h1:
                                    sh_0 = sh_1
                                else:
                                    sh_0 = cur_seg
                            if has_h1:
                                if has_h2:
                                    sh_1 = sh_2
                                else:
                                    sh_1 = cur_seg
                            if has_h2:
                                if has_h3:
                                    sh_2 = sh_3
                                else:
                                    sh_2 = cur_seg
                            if has_h3:
                                if has_h4:
                                    sh_3 = sh_4
                                else:
                                    sh_3 = cur_seg
                            if has_h4:
                                if has_h5:
                                    sh_4 = sh_5
                                else:
                                    sh_4 = cur_seg
                            if has_h5:
                                if has_h6:
                                    sh_5 = sh_6
                                else:
                                    sh_5 = cur_seg
                            if has_h6:
                                sh_6 = cur_seg

                    T.sync_threads()
                    T.copy(Out_sh, Out[b, tile_s0 : tile_s0 + BT, c0 : c0 + BC])
                    T.sync_threads()
                else:
                    with T.If(tile_s0 < S):
                        with T.Then():
                            if d_aligned:
                                with T.If(tile_s0 + BT <= S):
                                    with T.Then():
                                        T.copy(X[b, tile_s0 : tile_s0 + BT, c0 : c0 + BC], X_sh)
                                    with T.Else():
                                        for t_loc in T.serial(BT):
                                            g_t = tile_s0 + t_loc
                                            X_sh[t_loc, tid] = T.if_then_else(
                                                g_t < S,
                                                X[b, T.min(g_t, S - 1), g_c],
                                                T.Cast(x_ts, 0.0),
                                            )
                            else:
                                for t_loc in T.serial(BT):
                                    g_t = tile_s0 + t_loc
                                    X_sh[t_loc, tid] = T.if_then_else(
                                        (g_t < S) & (g_c < D),
                                        X[b, T.min(g_t, S - 1), T.min(g_c, D - 1)],
                                        T.Cast(x_ts, 0.0),
                                    )
                            if has_seg:
                                for s_i in T.serial(T.ceildiv(BT, THREADS)):
                                    seg_loc = s_i * THREADS + tid
                                    if seg_loc < BT:
                                        g_t = tile_s0 + seg_loc
                                        Seg_sh[seg_loc] = T.if_then_else(g_t < S, SegIds[b, T.min(g_t, S - 1)], -2)
                            T.sync_threads()

                            for t_loc in T.serial(BT):
                                g_t = tile_s0 + t_loc
                                if g_t < S:
                                    x_cur = T.Cast(accum, X_sh[t_loc, tid])
                                    if has_bias:
                                        z_v = b_reg
                                    else:
                                        z_v = 0.0
                                    if has_seg:
                                        cur_seg = Seg_sh[t_loc]
                                        if has_h0:
                                            z_v = z_v + T.if_then_else(
                                                (cur_seg >= 0) & (sh_0 == cur_seg), xh_0 * w0, 0.0
                                            )
                                        if has_h1:
                                            z_v = z_v + T.if_then_else(
                                                (cur_seg >= 0) & (sh_1 == cur_seg), xh_1 * w1, 0.0
                                            )
                                        if has_h2:
                                            z_v = z_v + T.if_then_else(
                                                (cur_seg >= 0) & (sh_2 == cur_seg), xh_2 * w2, 0.0
                                            )
                                        if has_h3:
                                            z_v = z_v + T.if_then_else(
                                                (cur_seg >= 0) & (sh_3 == cur_seg), xh_3 * w3, 0.0
                                            )
                                        if has_h4:
                                            z_v = z_v + T.if_then_else(
                                                (cur_seg >= 0) & (sh_4 == cur_seg), xh_4 * w4, 0.0
                                            )
                                        if has_h5:
                                            z_v = z_v + T.if_then_else(
                                                (cur_seg >= 0) & (sh_5 == cur_seg), xh_5 * w5, 0.0
                                            )
                                        if has_h6:
                                            z_v = z_v + T.if_then_else(
                                                (cur_seg >= 0) & (sh_6 == cur_seg), xh_6 * w6, 0.0
                                            )
                                        z_v = z_v + T.if_then_else(cur_seg >= 0, x_cur * w_last, 0.0)
                                    else:
                                        if has_h0:
                                            z_v = z_v + xh_0 * w0
                                        if has_h1:
                                            z_v = z_v + xh_1 * w1
                                        if has_h2:
                                            z_v = z_v + xh_2 * w2
                                        if has_h3:
                                            z_v = z_v + xh_3 * w3
                                        if has_h4:
                                            z_v = z_v + xh_4 * w4
                                        if has_h5:
                                            z_v = z_v + xh_5 * w5
                                        if has_h6:
                                            z_v = z_v + xh_6 * w6
                                        z_v = z_v + x_cur * w_last

                                    if use_silu:
                                        v_act = z_v / (1.0 + T.exp2(-z_v * _LOG2E))
                                    else:
                                        v_act = z_v
                                    if has_seg:
                                        v_act = T.if_then_else(cur_seg >= 0, v_act, 0.0)
                                    Out_sh[t_loc, tid] = T.Cast(x_ts, v_act)

                                    if has_h0:
                                        if has_h1:
                                            xh_0 = xh_1
                                        else:
                                            xh_0 = x_cur
                                    if has_h1:
                                        if has_h2:
                                            xh_1 = xh_2
                                        else:
                                            xh_1 = x_cur
                                    if has_h2:
                                        if has_h3:
                                            xh_2 = xh_3
                                        else:
                                            xh_2 = x_cur
                                    if has_h3:
                                        if has_h4:
                                            xh_3 = xh_4
                                        else:
                                            xh_3 = x_cur
                                    if has_h4:
                                        if has_h5:
                                            xh_4 = xh_5
                                        else:
                                            xh_4 = x_cur
                                    if has_h5:
                                        if has_h6:
                                            xh_5 = xh_6
                                        else:
                                            xh_5 = x_cur
                                    if has_h6:
                                        xh_6 = x_cur

                                    if has_seg:
                                        if has_h0:
                                            if has_h1:
                                                sh_0 = sh_1
                                            else:
                                                sh_0 = cur_seg
                                        if has_h1:
                                            if has_h2:
                                                sh_1 = sh_2
                                            else:
                                                sh_1 = cur_seg
                                        if has_h2:
                                            if has_h3:
                                                sh_2 = sh_3
                                            else:
                                                sh_2 = cur_seg
                                        if has_h3:
                                            if has_h4:
                                                sh_3 = sh_4
                                            else:
                                                sh_3 = cur_seg
                                        if has_h4:
                                            if has_h5:
                                                sh_4 = sh_5
                                            else:
                                                sh_4 = cur_seg
                                        if has_h5:
                                            if has_h6:
                                                sh_5 = sh_6
                                            else:
                                                sh_5 = cur_seg
                                        if has_h6:
                                            sh_6 = cur_seg

                            T.sync_threads()
                            if d_aligned:
                                with T.If(tile_s0 + BT <= S):
                                    with T.Then():
                                        T.copy(Out_sh, Out[b, tile_s0 : tile_s0 + BT, c0 : c0 + BC])
                                    with T.Else():
                                        for t_loc in T.serial(BT):
                                            g_t = tile_s0 + t_loc
                                            if g_t < S:
                                                Out[b, g_t, g_c] = Out_sh[t_loc, tid]
                            else:
                                for t_loc in T.serial(BT):
                                    g_t = tile_s0 + t_loc
                                    if (g_t < S) & (g_c < D):
                                        Out[b, g_t, g_c] = Out_sh[t_loc, tid]
                            T.sync_threads()

    return causal_conv1d_fwd_stream


def make_causal_conv1d_fwd_vec_stream_prim_func(
    *,
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    has_bias: bool,
    has_state: bool,
    state_len: int,
    has_seg: bool,
    use_silu: bool,
    x_dtype,
    w_dtype,
    b_dtype,
    st_dtype,
    split_s: int = 1,
    vec: int = 8,
    threads: int = 128,
):
    """Build zero-SMEM, zero-barrier vectorized streaming forward ``@T.prim_func``.

    Each thread owns ``vec`` contiguous channels (``VEC = 8`` for bf16/fp16 ->
    128-bit ``LDG.E.128``/``STG.E.128`` = 512 B/warp per instruction) and walks
    an exact overflow-free sequence partition ``[s_start, s_end)`` in 4-step
    batched loads to maximize Blackwell B300 HBM3e memory-level parallelism.

    Requires ``dilation == 1``, ``1 <= width <= 8``, and ``dim % vec == 0``.

    Grid: ``(ceildiv(dim, threads * vec), split_s, batch)``.

    Buffer contract (``out_idx=None``):
        ``(X, Weight, Bias, ConvState, SegIds, Out)``
    """
    x_ts = _dtype_str(x_dtype)
    w_ts = _dtype_str(w_dtype)
    b_ts = _dtype_str(b_dtype)
    st_ts = _dtype_str(st_dtype)
    accum = "float32"

    B = int(batch)
    S = int(seq_len)
    D = int(dim)
    W = int(width)
    if W < 1 or W > 8:
        raise ValueError(f"make_causal_conv1d_fwd_vec_stream_prim_func requires 1 <= width <= 8, got {W}.")
    VEC = int(vec)
    THREADS = int(threads)
    if VEC < 1 or (D % VEC) != 0:
        raise ValueError(f"dim ({D}) must be a positive multiple of vec ({VEC}).")
    BC = THREADS * VEC
    MAX_LAG = W - 1
    SPLIT_S = max(1, int(split_s))
    BASE_CHUNK = S // SPLIT_S
    REM_SPLITS = S % SPLIT_S

    # Keep history in native x_ts (half the registers, bit-exact) unless a higher-precision
    # conv_state is supplied with lower-precision x.
    xh_ts = x_ts if ((not has_state) or (st_ts == x_ts)) else accum
    xh_matches_x = xh_ts == x_ts
    # Pre-cast weights and bias to FP32 once in prologue for W <= 4 to eliminate per-step casts.
    w_reg_ts = accum if W <= 4 else w_ts
    b_reg_ts = accum if W <= 4 else b_ts
    use_w4_quad = (W == 4) and xh_matches_x

    B_LEN = D if has_bias else 1
    ST_B = B if has_state else 1
    ST_D = D if has_state else 1
    ST_L = max(1, int(state_len)) if has_state else 1
    REAL_ST_L = int(state_len) if has_state else 0
    SEG_B = B if has_seg else 1
    SEG_S = S if has_seg else 1

    has_l1 = W > 1
    has_l2 = W > 2
    has_l3 = W > 3
    has_l4 = W > 4
    has_l5 = W > 5
    has_l6 = W > 6
    has_l7 = W > 7

    @T.prim_func
    def causal_conv1d_fwd_vec_stream(
        X: T.Tensor((B, S, D), x_ts),
        Weight: T.Tensor((D, W), w_ts),
        Bias: T.Tensor((B_LEN,), b_ts),
        ConvState: T.Tensor((ST_B, ST_D, ST_L), st_ts),
        SegIds: T.Tensor((SEG_B, SEG_S), "int32"),
        Out: T.Tensor((B, S, D), x_ts),
    ):
        with T.Kernel(T.ceildiv(D, BC), SPLIT_S, B, threads=THREADS) as (cx, sp, b):
            tid = T.get_thread_binding(0)
            c_base = cx * BC + tid * VEC

            w_l0 = T.alloc_local((VEC,), w_reg_ts)
            if has_l1:
                w_l1 = T.alloc_local((VEC,), w_reg_ts)
                xh_l1 = T.alloc_local((VEC,), xh_ts)
            if has_l2:
                w_l2 = T.alloc_local((VEC,), w_reg_ts)
                xh_l2 = T.alloc_local((VEC,), xh_ts)
            if has_l3:
                w_l3 = T.alloc_local((VEC,), w_reg_ts)
                xh_l3 = T.alloc_local((VEC,), xh_ts)
            if has_l4:
                w_l4 = T.alloc_local((VEC,), w_reg_ts)
                xh_l4 = T.alloc_local((VEC,), xh_ts)
            if has_l5:
                w_l5 = T.alloc_local((VEC,), w_reg_ts)
                xh_l5 = T.alloc_local((VEC,), xh_ts)
            if has_l6:
                w_l6 = T.alloc_local((VEC,), w_reg_ts)
                xh_l6 = T.alloc_local((VEC,), xh_ts)
            if has_l7:
                w_l7 = T.alloc_local((VEC,), w_reg_ts)
                xh_l7 = T.alloc_local((VEC,), xh_ts)
            if has_bias:
                b_reg = T.alloc_local((VEC,), b_reg_ts)

            x0_loc = T.alloc_local((VEC,), x_ts)
            x1_loc = T.alloc_local((VEC,), x_ts)
            x2_loc = T.alloc_local((VEC,), x_ts)
            x3_loc = T.alloc_local((VEC,), x_ts)
            x_cur_loc = T.alloc_local((VEC,), x_ts)
            if MAX_LAG > 0:
                x_seed_loc = T.alloc_local((VEC,), xh_ts)
            y_loc = T.alloc_local((VEC,), x_ts)
            if use_w4_quad:
                y1_loc = T.alloc_local((VEC,), x_ts)
                y2_loc = T.alloc_local((VEC,), x_ts)
                y3_loc = T.alloc_local((VEC,), x_ts)

            if has_seg:
                if has_l1:
                    sh_l1 = T.alloc_var("int32")
                if has_l2:
                    sh_l2 = T.alloc_var("int32")
                if has_l3:
                    sh_l3 = T.alloc_var("int32")
                if has_l4:
                    sh_l4 = T.alloc_var("int32")
                if has_l5:
                    sh_l5 = T.alloc_var("int32")
                if has_l6:
                    sh_l6 = T.alloc_var("int32")
                if has_l7:
                    sh_l7 = T.alloc_var("int32")
                first_seg = T.alloc_var("int32")
                cur_seg = T.alloc_var("int32")
                seg0 = T.alloc_var("int32")
                seg1 = T.alloc_var("int32")
                seg2 = T.alloc_var("int32")
                seg3 = T.alloc_var("int32")

            z_v = T.alloc_var(accum)
            v_act = T.alloc_var(accum)

            s_start = sp * BASE_CHUNK + T.min(sp, REM_SPLITS)
            s_len = BASE_CHUNK + T.if_then_else(sp < REM_SPLITS, 1, 0)
            s_end = s_start + s_len

            with T.If((c_base < D) & (s_len > 0)):
                with T.Then():
                    for u in T.unroll(VEC):
                        w_l0[u] = T.Cast(w_reg_ts, Weight[c_base + u, W - 1])
                        if has_l1:
                            w_l1[u] = T.Cast(w_reg_ts, Weight[c_base + u, W - 2])
                            xh_l1[u] = T.Cast(xh_ts, 0.0)
                        if has_l2:
                            w_l2[u] = T.Cast(w_reg_ts, Weight[c_base + u, W - 3])
                            xh_l2[u] = T.Cast(xh_ts, 0.0)
                        if has_l3:
                            w_l3[u] = T.Cast(w_reg_ts, Weight[c_base + u, W - 4])
                            xh_l3[u] = T.Cast(xh_ts, 0.0)
                        if has_l4:
                            w_l4[u] = T.Cast(w_reg_ts, Weight[c_base + u, W - 5])
                            xh_l4[u] = T.Cast(xh_ts, 0.0)
                        if has_l5:
                            w_l5[u] = T.Cast(w_reg_ts, Weight[c_base + u, W - 6])
                            xh_l5[u] = T.Cast(xh_ts, 0.0)
                        if has_l6:
                            w_l6[u] = T.Cast(w_reg_ts, Weight[c_base + u, W - 7])
                            xh_l6[u] = T.Cast(xh_ts, 0.0)
                        if has_l7:
                            w_l7[u] = T.Cast(w_reg_ts, Weight[c_base + u, W - 8])
                            xh_l7[u] = T.Cast(xh_ts, 0.0)
                        if has_bias:
                            b_reg[u] = T.Cast(b_reg_ts, Bias[c_base + u])

                    if has_seg:
                        first_seg = SegIds[b, 0]
                        if has_l1:
                            sh_l1 = -2
                        if has_l2:
                            sh_l2 = -2
                        if has_l3:
                            sh_l3 = -2
                        if has_l4:
                            sh_l4 = -2
                        if has_l5:
                            sh_l5 = -2
                        if has_l6:
                            sh_l6 = -2
                        if has_l7:
                            sh_l7 = -2

                    if MAX_LAG > 0:
                        for h_i in T.unroll(MAX_LAG):
                            g_h = s_start - MAX_LAG + h_i
                            with T.If((g_h >= 0) & (g_h < S)):
                                with T.Then():
                                    if xh_matches_x:
                                        for u in T.vectorized(VEC):
                                            x_seed_loc[u] = X[b, g_h, c_base + u]
                                    else:
                                        for u in T.unroll(VEC):
                                            x_seed_loc[u] = T.Cast(xh_ts, X[b, g_h, c_base + u])
                                with T.Else():
                                    if has_state:
                                        st_idx = REAL_ST_L + g_h
                                        with T.If((g_h < 0) & (st_idx >= 0) & (st_idx < REAL_ST_L)):
                                            with T.Then():
                                                for u in T.unroll(VEC):
                                                    x_seed_loc[u] = T.Cast(xh_ts, ConvState[b, c_base + u, st_idx])
                                            with T.Else():
                                                for u in T.unroll(VEC):
                                                    x_seed_loc[u] = T.Cast(xh_ts, 0.0)
                                    else:
                                        for u in T.unroll(VEC):
                                            x_seed_loc[u] = T.Cast(xh_ts, 0.0)

                            if has_seg:
                                if (g_h >= 0) & (g_h < S):
                                    cur_seg = SegIds[b, g_h]
                                elif g_h < 0:
                                    cur_seg = T.if_then_else(first_seg >= 0, first_seg, -2)
                                else:
                                    cur_seg = -2

                            for u in T.unroll(VEC):
                                if has_l7:
                                    xh_l7[u] = xh_l6[u]
                                if has_l6:
                                    xh_l6[u] = xh_l5[u]
                                if has_l5:
                                    xh_l5[u] = xh_l4[u]
                                if has_l4:
                                    xh_l4[u] = xh_l3[u]
                                if has_l3:
                                    xh_l3[u] = xh_l2[u]
                                if has_l2:
                                    xh_l2[u] = xh_l1[u]
                                if has_l1:
                                    xh_l1[u] = x_seed_loc[u]

                            if has_seg:
                                if has_l7:
                                    sh_l7 = sh_l6
                                if has_l6:
                                    sh_l6 = sh_l5
                                if has_l5:
                                    sh_l5 = sh_l4
                                if has_l4:
                                    sh_l4 = sh_l3
                                if has_l3:
                                    sh_l3 = sh_l2
                                if has_l2:
                                    sh_l2 = sh_l1
                                if has_l1:
                                    sh_l1 = cur_seg

                    n_quads = s_len // 4
                    for q_i in T.serial(n_quads):
                        t_base = s_start + q_i * 4
                        for u in T.vectorized(VEC):
                            x0_loc[u] = X[b, t_base, c_base + u]
                        for u in T.vectorized(VEC):
                            x1_loc[u] = X[b, t_base + 1, c_base + u]
                        for u in T.vectorized(VEC):
                            x2_loc[u] = X[b, t_base + 2, c_base + u]
                        for u in T.vectorized(VEC):
                            x3_loc[u] = X[b, t_base + 3, c_base + u]
                        if has_seg:
                            seg0 = SegIds[b, t_base]
                            seg1 = SegIds[b, t_base + 1]
                            seg2 = SegIds[b, t_base + 2]
                            seg3 = SegIds[b, t_base + 3]

                        if use_w4_quad:
                            for u in T.unroll(VEC):
                                if has_bias:
                                    bv = b_reg[u]
                                else:
                                    bv = 0.0
                                w0 = w_l0[u]
                                w1 = w_l1[u]
                                w2 = w_l2[u]
                                w3 = w_l3[u]
                                xm3 = T.Cast(accum, xh_l3[u])
                                xm2 = T.Cast(accum, xh_l2[u])
                                xm1 = T.Cast(accum, xh_l1[u])
                                x0v = T.Cast(accum, x0_loc[u])
                                x1v = T.Cast(accum, x1_loc[u])
                                x2v = T.Cast(accum, x2_loc[u])
                                x3v = T.Cast(accum, x3_loc[u])

                                if has_seg:
                                    z0 = (
                                        bv
                                        + T.if_then_else(seg0 >= 0, x0v * w0, 0.0)
                                        + T.if_then_else((seg0 >= 0) & (sh_l1 == seg0), xm1 * w1, 0.0)
                                        + T.if_then_else((seg0 >= 0) & (sh_l2 == seg0), xm2 * w2, 0.0)
                                        + T.if_then_else((seg0 >= 0) & (sh_l3 == seg0), xm3 * w3, 0.0)
                                    )
                                    z1 = (
                                        bv
                                        + T.if_then_else(seg1 >= 0, x1v * w0, 0.0)
                                        + T.if_then_else((seg1 >= 0) & (seg0 == seg1), x0v * w1, 0.0)
                                        + T.if_then_else((seg1 >= 0) & (sh_l1 == seg1), xm1 * w2, 0.0)
                                        + T.if_then_else((seg1 >= 0) & (sh_l2 == seg1), xm2 * w3, 0.0)
                                    )
                                    z2 = (
                                        bv
                                        + T.if_then_else(seg2 >= 0, x2v * w0, 0.0)
                                        + T.if_then_else((seg2 >= 0) & (seg1 == seg2), x1v * w1, 0.0)
                                        + T.if_then_else((seg2 >= 0) & (seg0 == seg2), x0v * w2, 0.0)
                                        + T.if_then_else((seg2 >= 0) & (sh_l1 == seg2), xm1 * w3, 0.0)
                                    )
                                    z3 = (
                                        bv
                                        + T.if_then_else(seg3 >= 0, x3v * w0, 0.0)
                                        + T.if_then_else((seg3 >= 0) & (seg2 == seg3), x2v * w1, 0.0)
                                        + T.if_then_else((seg3 >= 0) & (seg1 == seg3), x1v * w2, 0.0)
                                        + T.if_then_else((seg3 >= 0) & (seg0 == seg3), x0v * w3, 0.0)
                                    )
                                else:
                                    z0 = bv + x0v * w0 + xm1 * w1 + xm2 * w2 + xm3 * w3
                                    z1 = bv + x1v * w0 + x0v * w1 + xm1 * w2 + xm2 * w3
                                    z2 = bv + x2v * w0 + x1v * w1 + x0v * w2 + xm1 * w3
                                    z3 = bv + x3v * w0 + x2v * w1 + x1v * w2 + x0v * w3

                                if use_silu:
                                    a0 = z0 / (1.0 + T.exp2(-z0 * _LOG2E))
                                    a1 = z1 / (1.0 + T.exp2(-z1 * _LOG2E))
                                    a2 = z2 / (1.0 + T.exp2(-z2 * _LOG2E))
                                    a3 = z3 / (1.0 + T.exp2(-z3 * _LOG2E))
                                else:
                                    a0 = z0
                                    a1 = z1
                                    a2 = z2
                                    a3 = z3

                                if has_seg:
                                    a0 = T.if_then_else(seg0 >= 0, a0, 0.0)
                                    a1 = T.if_then_else(seg1 >= 0, a1, 0.0)
                                    a2 = T.if_then_else(seg2 >= 0, a2, 0.0)
                                    a3 = T.if_then_else(seg3 >= 0, a3, 0.0)

                                y_loc[u] = T.Cast(x_ts, a0)
                                y1_loc[u] = T.Cast(x_ts, a1)
                                y2_loc[u] = T.Cast(x_ts, a2)
                                y3_loc[u] = T.Cast(x_ts, a3)

                                xh_l3[u] = x1_loc[u]
                                xh_l2[u] = x2_loc[u]
                                xh_l1[u] = x3_loc[u]

                            if has_seg:
                                sh_l3 = seg1
                                sh_l2 = seg2
                                sh_l1 = seg3

                            for u in T.vectorized(VEC):
                                Out[b, t_base, c_base + u] = y_loc[u]
                            for u in T.vectorized(VEC):
                                Out[b, t_base + 1, c_base + u] = y1_loc[u]
                            for u in T.vectorized(VEC):
                                Out[b, t_base + 2, c_base + u] = y2_loc[u]
                            for u in T.vectorized(VEC):
                                Out[b, t_base + 3, c_base + u] = y3_loc[u]
                        else:
                            for q_step in T.unroll(4):
                                if q_step == 0:
                                    for u in T.unroll(VEC):
                                        x_cur_loc[u] = x0_loc[u]
                                    if has_seg:
                                        cur_seg = seg0
                                if q_step == 1:
                                    for u in T.unroll(VEC):
                                        x_cur_loc[u] = x1_loc[u]
                                    if has_seg:
                                        cur_seg = seg1
                                if q_step == 2:
                                    for u in T.unroll(VEC):
                                        x_cur_loc[u] = x2_loc[u]
                                    if has_seg:
                                        cur_seg = seg2
                                if q_step == 3:
                                    for u in T.unroll(VEC):
                                        x_cur_loc[u] = x3_loc[u]
                                    if has_seg:
                                        cur_seg = seg3

                                for u in T.unroll(VEC):
                                    if has_bias:
                                        z_v = T.Cast(accum, b_reg[u])
                                    else:
                                        z_v = 0.0
                                    if has_seg:
                                        z_v = z_v + T.if_then_else(
                                            cur_seg >= 0,
                                            T.Cast(accum, x_cur_loc[u]) * T.Cast(accum, w_l0[u]),
                                            0.0,
                                        )
                                        if has_l1:
                                            z_v = z_v + T.if_then_else(
                                                (cur_seg >= 0) & (sh_l1 == cur_seg),
                                                T.Cast(accum, xh_l1[u]) * T.Cast(accum, w_l1[u]),
                                                0.0,
                                            )
                                        if has_l2:
                                            z_v = z_v + T.if_then_else(
                                                (cur_seg >= 0) & (sh_l2 == cur_seg),
                                                T.Cast(accum, xh_l2[u]) * T.Cast(accum, w_l2[u]),
                                                0.0,
                                            )
                                        if has_l3:
                                            z_v = z_v + T.if_then_else(
                                                (cur_seg >= 0) & (sh_l3 == cur_seg),
                                                T.Cast(accum, xh_l3[u]) * T.Cast(accum, w_l3[u]),
                                                0.0,
                                            )
                                        if has_l4:
                                            z_v = z_v + T.if_then_else(
                                                (cur_seg >= 0) & (sh_l4 == cur_seg),
                                                T.Cast(accum, xh_l4[u]) * T.Cast(accum, w_l4[u]),
                                                0.0,
                                            )
                                        if has_l5:
                                            z_v = z_v + T.if_then_else(
                                                (cur_seg >= 0) & (sh_l5 == cur_seg),
                                                T.Cast(accum, xh_l5[u]) * T.Cast(accum, w_l5[u]),
                                                0.0,
                                            )
                                        if has_l6:
                                            z_v = z_v + T.if_then_else(
                                                (cur_seg >= 0) & (sh_l6 == cur_seg),
                                                T.Cast(accum, xh_l6[u]) * T.Cast(accum, w_l6[u]),
                                                0.0,
                                            )
                                        if has_l7:
                                            z_v = z_v + T.if_then_else(
                                                (cur_seg >= 0) & (sh_l7 == cur_seg),
                                                T.Cast(accum, xh_l7[u]) * T.Cast(accum, w_l7[u]),
                                                0.0,
                                            )
                                    else:
                                        z_v = z_v + T.Cast(accum, x_cur_loc[u]) * T.Cast(accum, w_l0[u])
                                        if has_l1:
                                            z_v = z_v + T.Cast(accum, xh_l1[u]) * T.Cast(accum, w_l1[u])
                                        if has_l2:
                                            z_v = z_v + T.Cast(accum, xh_l2[u]) * T.Cast(accum, w_l2[u])
                                        if has_l3:
                                            z_v = z_v + T.Cast(accum, xh_l3[u]) * T.Cast(accum, w_l3[u])
                                        if has_l4:
                                            z_v = z_v + T.Cast(accum, xh_l4[u]) * T.Cast(accum, w_l4[u])
                                        if has_l5:
                                            z_v = z_v + T.Cast(accum, xh_l5[u]) * T.Cast(accum, w_l5[u])
                                        if has_l6:
                                            z_v = z_v + T.Cast(accum, xh_l6[u]) * T.Cast(accum, w_l6[u])
                                        if has_l7:
                                            z_v = z_v + T.Cast(accum, xh_l7[u]) * T.Cast(accum, w_l7[u])

                                    if use_silu:
                                        v_act = z_v / (1.0 + T.exp2(-z_v * _LOG2E))
                                    else:
                                        v_act = z_v
                                    if has_seg:
                                        v_act = T.if_then_else(cur_seg >= 0, v_act, 0.0)
                                    y_loc[u] = T.Cast(x_ts, v_act)

                                    if has_l7:
                                        xh_l7[u] = xh_l6[u]
                                    if has_l6:
                                        xh_l6[u] = xh_l5[u]
                                    if has_l5:
                                        xh_l5[u] = xh_l4[u]
                                    if has_l4:
                                        xh_l4[u] = xh_l3[u]
                                    if has_l3:
                                        xh_l3[u] = xh_l2[u]
                                    if has_l2:
                                        xh_l2[u] = xh_l1[u]
                                    if has_l1:
                                        if xh_matches_x:
                                            xh_l1[u] = x_cur_loc[u]
                                        else:
                                            xh_l1[u] = T.Cast(xh_ts, x_cur_loc[u])

                                if has_seg:
                                    if has_l7:
                                        sh_l7 = sh_l6
                                    if has_l6:
                                        sh_l6 = sh_l5
                                    if has_l5:
                                        sh_l5 = sh_l4
                                    if has_l4:
                                        sh_l4 = sh_l3
                                    if has_l3:
                                        sh_l3 = sh_l2
                                    if has_l2:
                                        sh_l2 = sh_l1
                                    if has_l1:
                                        sh_l1 = cur_seg

                                for u in T.vectorized(VEC):
                                    Out[b, t_base + q_step, c_base + u] = y_loc[u]

                    rem_start = s_start + n_quads * 4
                    rem_len = s_end - rem_start
                    for r_i in T.serial(rem_len):
                        t_cur = rem_start + r_i
                        for u in T.vectorized(VEC):
                            x_cur_loc[u] = X[b, t_cur, c_base + u]
                        if has_seg:
                            cur_seg = SegIds[b, t_cur]

                        for u in T.unroll(VEC):
                            if has_bias:
                                z_v = T.Cast(accum, b_reg[u])
                            else:
                                z_v = 0.0
                            if has_seg:
                                z_v = z_v + T.if_then_else(
                                    cur_seg >= 0,
                                    T.Cast(accum, x_cur_loc[u]) * T.Cast(accum, w_l0[u]),
                                    0.0,
                                )
                                if has_l1:
                                    z_v = z_v + T.if_then_else(
                                        (cur_seg >= 0) & (sh_l1 == cur_seg),
                                        T.Cast(accum, xh_l1[u]) * T.Cast(accum, w_l1[u]),
                                        0.0,
                                    )
                                if has_l2:
                                    z_v = z_v + T.if_then_else(
                                        (cur_seg >= 0) & (sh_l2 == cur_seg),
                                        T.Cast(accum, xh_l2[u]) * T.Cast(accum, w_l2[u]),
                                        0.0,
                                    )
                                if has_l3:
                                    z_v = z_v + T.if_then_else(
                                        (cur_seg >= 0) & (sh_l3 == cur_seg),
                                        T.Cast(accum, xh_l3[u]) * T.Cast(accum, w_l3[u]),
                                        0.0,
                                    )
                                if has_l4:
                                    z_v = z_v + T.if_then_else(
                                        (cur_seg >= 0) & (sh_l4 == cur_seg),
                                        T.Cast(accum, xh_l4[u]) * T.Cast(accum, w_l4[u]),
                                        0.0,
                                    )
                                if has_l5:
                                    z_v = z_v + T.if_then_else(
                                        (cur_seg >= 0) & (sh_l5 == cur_seg),
                                        T.Cast(accum, xh_l5[u]) * T.Cast(accum, w_l5[u]),
                                        0.0,
                                    )
                                if has_l6:
                                    z_v = z_v + T.if_then_else(
                                        (cur_seg >= 0) & (sh_l6 == cur_seg),
                                        T.Cast(accum, xh_l6[u]) * T.Cast(accum, w_l6[u]),
                                        0.0,
                                    )
                                if has_l7:
                                    z_v = z_v + T.if_then_else(
                                        (cur_seg >= 0) & (sh_l7 == cur_seg),
                                        T.Cast(accum, xh_l7[u]) * T.Cast(accum, w_l7[u]),
                                        0.0,
                                    )
                            else:
                                z_v = z_v + T.Cast(accum, x_cur_loc[u]) * T.Cast(accum, w_l0[u])
                                if has_l1:
                                    z_v = z_v + T.Cast(accum, xh_l1[u]) * T.Cast(accum, w_l1[u])
                                if has_l2:
                                    z_v = z_v + T.Cast(accum, xh_l2[u]) * T.Cast(accum, w_l2[u])
                                if has_l3:
                                    z_v = z_v + T.Cast(accum, xh_l3[u]) * T.Cast(accum, w_l3[u])
                                if has_l4:
                                    z_v = z_v + T.Cast(accum, xh_l4[u]) * T.Cast(accum, w_l4[u])
                                if has_l5:
                                    z_v = z_v + T.Cast(accum, xh_l5[u]) * T.Cast(accum, w_l5[u])
                                if has_l6:
                                    z_v = z_v + T.Cast(accum, xh_l6[u]) * T.Cast(accum, w_l6[u])
                                if has_l7:
                                    z_v = z_v + T.Cast(accum, xh_l7[u]) * T.Cast(accum, w_l7[u])

                            if use_silu:
                                v_act = z_v / (1.0 + T.exp2(-z_v * _LOG2E))
                            else:
                                v_act = z_v
                            if has_seg:
                                v_act = T.if_then_else(cur_seg >= 0, v_act, 0.0)
                            y_loc[u] = T.Cast(x_ts, v_act)

                            if has_l7:
                                xh_l7[u] = xh_l6[u]
                            if has_l6:
                                xh_l6[u] = xh_l5[u]
                            if has_l5:
                                xh_l5[u] = xh_l4[u]
                            if has_l4:
                                xh_l4[u] = xh_l3[u]
                            if has_l3:
                                xh_l3[u] = xh_l2[u]
                            if has_l2:
                                xh_l2[u] = xh_l1[u]
                            if has_l1:
                                if xh_matches_x:
                                    xh_l1[u] = x_cur_loc[u]
                                else:
                                    xh_l1[u] = T.Cast(xh_ts, x_cur_loc[u])

                        if has_seg:
                            if has_l7:
                                sh_l7 = sh_l6
                            if has_l6:
                                sh_l6 = sh_l5
                            if has_l5:
                                sh_l5 = sh_l4
                            if has_l4:
                                sh_l4 = sh_l3
                            if has_l3:
                                sh_l3 = sh_l2
                            if has_l2:
                                sh_l2 = sh_l1
                            if has_l1:
                                sh_l1 = cur_seg

                        for u in T.vectorized(VEC):
                            Out[b, t_cur, c_base + u] = y_loc[u]

    return causal_conv1d_fwd_vec_stream


def make_causal_conv1d_state_prim_func(
    *,
    batch: int,
    seq_len: int,
    dim: int,
    target_state_len: int,
    has_state: bool,
    has_seg: bool,
    x_dtype,
    st_dtype,
    block_c: int = 128,
    threads: int = 128,
):
    """Build the rolling ``conv_state`` update ``@T.prim_func``.

    Grid: ``(ceildiv(dim, block_c), batch)``.

    Buffer contract (``out_idx=None``):
        ``(X, ConvState, SegIds, NewState)``
    """
    x_ts = _dtype_str(x_dtype)
    st_ts = _dtype_str(st_dtype)
    B = int(batch)
    S = int(seq_len)
    S_BUF = max(1, S)
    D = int(dim)
    TL = int(target_state_len)
    BC = int(block_c)

    ST_B = B if has_state else 1
    ST_D = D if has_state else 1
    ST_L = TL if has_state else 1
    SEG_B = B if has_seg else 1
    SEG_S = S_BUF if has_seg else 1

    @T.prim_func
    def causal_conv1d_state(
        X: T.Tensor((B, S_BUF, D), x_ts),
        ConvState: T.Tensor((ST_B, ST_D, ST_L), st_ts),
        SegIds: T.Tensor((SEG_B, SEG_S), "int32"),
        NewState: T.Tensor((B, D, TL), st_ts),
    ):
        with T.Kernel(T.ceildiv(D, BC), B, threads=threads) as (cx, b):
            tid = T.get_thread_binding(0)
            c0 = cx * BC

            for idx in T.serial(T.ceildiv(BC, threads)):
                c_loc = idx * threads + tid
                if c_loc < BC:
                    g_c = c0 + c_loc
                    if g_c < D:
                        for j in T.serial(TL):
                            src_off = S - (TL - j)
                            if (S > 0) & (src_off >= 0):
                                if has_seg:
                                    NewState[b, g_c, j] = T.if_then_else(
                                        SegIds[b, src_off] >= 0,
                                        T.Cast(st_ts, X[b, src_off, g_c]),
                                        T.Cast(st_ts, 0.0),
                                    )
                                else:
                                    NewState[b, g_c, j] = T.Cast(st_ts, X[b, src_off, g_c])
                            elif has_state:
                                old_j = j + S
                                if (old_j >= 0) & (old_j < TL):
                                    NewState[b, g_c, j] = ConvState[b, g_c, old_j]
                                else:
                                    NewState[b, g_c, j] = T.Cast(st_ts, 0.0)
                            else:
                                NewState[b, g_c, j] = T.Cast(st_ts, 0.0)

    return causal_conv1d_state


def make_causal_conv1d_bwd_dz_prim_func(
    *,
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    dilation: int,
    has_bias: bool,
    has_state: bool,
    state_len: int,
    has_seg: bool,
    use_silu: bool,
    x_dtype,
    w_dtype,
    b_dtype,
    st_dtype,
    dy_dtype,
    block_s: int = 128,
    block_c: int = 64,
    threads: int = 256,
):
    """Recompute pre-activation ``z`` and emit float32 ``dZ`` for backward.

    Grid: ``(ceildiv(dim, block_c), ceildiv(seq_len, block_s), batch)``.

    Buffer contract (``out_idx=None``):
        ``(X, Weight, Bias, ConvState, SegIds, dY, dZ)``
    """
    x_ts = _dtype_str(x_dtype)
    w_ts = _dtype_str(w_dtype)
    b_ts = _dtype_str(b_dtype)
    st_ts = _dtype_str(st_dtype)
    dy_ts = _dtype_str(dy_dtype)
    accum = "float32"

    B = int(batch)
    S = int(seq_len)
    D = int(dim)
    W = int(width)
    DIL = int(dilation)
    MAX_LAG = (W - 1) * DIL
    BS = int(block_s)
    BC = int(block_c)
    THREADS = int(threads)
    if THREADS % BC != 0:
        raise ValueError(f"threads ({THREADS}) must be a multiple of block_c ({BC}).")
    ROWS_PER_STEP = THREADS // BC

    B_LEN = D if has_bias else 1
    ST_B = B if has_state else 1
    ST_D = D if has_state else 1
    ST_L = max(1, int(state_len)) if has_state else 1
    REAL_ST_L = int(state_len) if has_state else 0
    SEG_B = B if has_seg else 1
    SEG_S = S if has_seg else 1

    use_smem_halo = (MAX_LAG <= 32) and (BS > 1) and use_silu
    HALO_S = BS + MAX_LAG
    HALO_PAD = ((HALO_S + 3) // 4) * 4

    if use_smem_halo:

        @T.prim_func
        def causal_conv1d_bwd_dz_smem(
            X: T.Tensor((B, S, D), x_ts),
            Weight: T.Tensor((D, W), w_ts),
            Bias: T.Tensor((B_LEN,), b_ts),
            ConvState: T.Tensor((ST_B, ST_D, ST_L), st_ts),
            SegIds: T.Tensor((SEG_B, SEG_S), "int32"),
            dY: T.Tensor((B, S, D), dy_ts),
            dZ: T.Tensor((B, S, D), accum),
        ):
            with T.Kernel(T.ceildiv(D, BC), T.ceildiv(S, BS), B, threads=THREADS) as (cx, sx, b):
                tid = T.get_thread_binding(0)
                X_sh = T.alloc_shared((HALO_PAD, BC), x_ts)
                W_sh = T.alloc_shared((W, BC), accum)
                if has_bias:
                    B_sh = T.alloc_shared((BC,), accum)
                if has_seg:
                    Seg_sh = T.alloc_shared((HALO_PAD,), "int32")
                    cur_seg_v = T.alloc_var("int32")
                z_v = T.alloc_var(accum)

                s0 = sx * BS
                c0 = cx * BC
                c_loc = tid % BC
                row_lane = tid // BC
                g_c = c0 + c_loc

                for rstep in T.serial(T.ceildiv(HALO_S, ROWS_PER_STEP)):
                    t_loc = rstep * ROWS_PER_STEP + row_lane
                    if t_loc < HALO_S:
                        g_t = s0 - MAX_LAG + t_loc
                        if g_c < D:
                            if (g_t >= 0) & (g_t < S):
                                X_sh[t_loc, c_loc] = X[b, g_t, g_c]
                            elif g_t < 0:
                                if has_state:
                                    st_idx = REAL_ST_L + g_t
                                    if (st_idx >= 0) & (st_idx < REAL_ST_L):
                                        X_sh[t_loc, c_loc] = T.Cast(x_ts, ConvState[b, g_c, st_idx])
                                    else:
                                        X_sh[t_loc, c_loc] = T.Cast(x_ts, 0.0)
                                else:
                                    X_sh[t_loc, c_loc] = T.Cast(x_ts, 0.0)
                            else:
                                X_sh[t_loc, c_loc] = T.Cast(x_ts, 0.0)
                        else:
                            X_sh[t_loc, c_loc] = T.Cast(x_ts, 0.0)

                for idx in T.serial(T.ceildiv(BC * W, THREADS)):
                    flat = idx * THREADS + tid
                    if flat < BC * W:
                        w_c = flat // W
                        w_k = flat - w_c * W
                        w_gc = c0 + w_c
                        W_sh[w_k, w_c] = T.if_then_else(w_gc < D, T.Cast(accum, Weight[T.min(w_gc, D - 1), w_k]), 0.0)

                if has_bias:
                    if row_lane == 0:
                        B_sh[c_loc] = T.if_then_else(g_c < D, T.Cast(accum, Bias[T.min(g_c, D - 1)]), 0.0)

                if has_seg:
                    for idx in T.serial(T.ceildiv(HALO_S, THREADS)):
                        t_loc = idx * THREADS + tid
                        if t_loc < HALO_S:
                            g_t = s0 - MAX_LAG + t_loc
                            if (g_t >= 0) & (g_t < S):
                                Seg_sh[t_loc] = SegIds[b, g_t]
                            elif g_t < 0:
                                first_s = SegIds[b, 0]
                                Seg_sh[t_loc] = T.if_then_else(first_s >= 0, first_s, -2)
                            else:
                                Seg_sh[t_loc] = -2

                T.sync_threads()

                for rstep in T.serial(T.ceildiv(BS, ROWS_PER_STEP)):
                    t_loc = rstep * ROWS_PER_STEP + row_lane
                    if t_loc < BS:
                        g_t = s0 + t_loc
                        if (g_t < S) & (g_c < D):
                            if has_bias:
                                z_v = B_sh[c_loc]
                            else:
                                z_v = 0.0
                            if has_seg:
                                cur_seg_v = Seg_sh[MAX_LAG + t_loc]
                            for k in T.serial(W):
                                src_loc = t_loc + k * DIL
                                val = T.Cast(accum, X_sh[src_loc, c_loc]) * W_sh[k, c_loc]
                                if has_seg:
                                    ok = (cur_seg_v >= 0) & (Seg_sh[src_loc] == cur_seg_v)
                                    z_v = z_v + T.if_then_else(ok, val, 0.0)
                                else:
                                    z_v = z_v + val
                            dy_v = T.Cast(accum, dY[b, g_t, g_c])
                            sig = 1.0 / (1.0 + T.exp2(-z_v * _LOG2E))
                            dz_v = dy_v * sig * (1.0 + z_v * (1.0 - sig))
                            if has_seg:
                                dZ[b, g_t, g_c] = T.if_then_else(cur_seg_v >= 0, dz_v, 0.0)
                            else:
                                dZ[b, g_t, g_c] = dz_v

        return causal_conv1d_bwd_dz_smem

    @T.prim_func
    def causal_conv1d_bwd_dz_direct(
        X: T.Tensor((B, S, D), x_ts),
        Weight: T.Tensor((D, W), w_ts),
        Bias: T.Tensor((B_LEN,), b_ts),
        ConvState: T.Tensor((ST_B, ST_D, ST_L), st_ts),
        SegIds: T.Tensor((SEG_B, SEG_S), "int32"),
        dY: T.Tensor((B, S, D), dy_ts),
        dZ: T.Tensor((B, S, D), accum),
    ):
        with T.Kernel(T.ceildiv(D, BC), T.ceildiv(S, BS), B, threads=THREADS) as (cx, sx, b):
            tid = T.get_thread_binding(0)
            W_sh = T.alloc_shared((W, BC), accum)
            if has_bias:
                B_sh = T.alloc_shared((BC,), accum)
            if has_seg:
                cur_seg_v = T.alloc_var("int32")
            z_v = T.alloc_var(accum)

            s0 = sx * BS
            c0 = cx * BC
            c_loc = tid % BC
            row_lane = tid // BC
            g_c = c0 + c_loc

            if use_silu:
                for idx in T.serial(T.ceildiv(BC * W, THREADS)):
                    flat = idx * THREADS + tid
                    if flat < BC * W:
                        w_c = flat // W
                        w_k = flat - w_c * W
                        w_gc = c0 + w_c
                        W_sh[w_k, w_c] = T.if_then_else(w_gc < D, T.Cast(accum, Weight[T.min(w_gc, D - 1), w_k]), 0.0)
                if has_bias:
                    if row_lane == 0:
                        B_sh[c_loc] = T.if_then_else(g_c < D, T.Cast(accum, Bias[T.min(g_c, D - 1)]), 0.0)
                T.sync_threads()

            for rstep in T.serial(T.ceildiv(BS, ROWS_PER_STEP)):
                t_loc = rstep * ROWS_PER_STEP + row_lane
                if t_loc < BS:
                    g_t = s0 + t_loc
                    if (g_t < S) & (g_c < D):
                        if has_seg:
                            cur_seg_v = SegIds[b, g_t]
                        dy_v = T.Cast(accum, dY[b, g_t, g_c])
                        if use_silu:
                            if has_bias:
                                z_v = B_sh[c_loc]
                            else:
                                z_v = 0.0
                            for k in T.serial(W):
                                lag = (W - 1 - k) * DIL
                                src_t = g_t - lag
                                if src_t >= 0:
                                    if has_seg:
                                        ok = (cur_seg_v >= 0) & (SegIds[b, src_t] == cur_seg_v)
                                        term = T.if_then_else(ok, T.Cast(accum, X[b, src_t, g_c]), 0.0)
                                    else:
                                        term = T.Cast(accum, X[b, src_t, g_c])
                                    z_v = z_v + term * W_sh[k, c_loc]
                                elif has_state:
                                    st_idx = REAL_ST_L + src_t
                                    if (st_idx >= 0) & (st_idx < REAL_ST_L):
                                        if has_seg:
                                            first_s = SegIds[b, 0]
                                            ok = (cur_seg_v >= 0) & (first_s >= 0) & (first_s == cur_seg_v)
                                            term = T.if_then_else(ok, T.Cast(accum, ConvState[b, g_c, st_idx]), 0.0)
                                        else:
                                            term = T.Cast(accum, ConvState[b, g_c, st_idx])
                                        z_v = z_v + term * W_sh[k, c_loc]
                            sig = 1.0 / (1.0 + T.exp2(-z_v * _LOG2E))
                            dz_v = dy_v * sig * (1.0 + z_v * (1.0 - sig))
                        else:
                            dz_v = dy_v
                        if has_seg:
                            dZ[b, g_t, g_c] = T.if_then_else(cur_seg_v >= 0, dz_v, 0.0)
                        else:
                            dZ[b, g_t, g_c] = dz_v

    return causal_conv1d_bwd_dz_direct


def make_causal_conv1d_bwd_dx_prim_func(
    *,
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    dilation: int,
    has_seg: bool,
    has_dnew_state: bool,
    target_state_len: int,
    x_dtype,
    w_dtype,
    dst_dtype,
    block_s: int = 128,
    block_c: int = 64,
    threads: int = 256,
):
    """Compute ``dX`` via anti-causal depthwise conv over float32 ``dZ``.

    Grid: ``(ceildiv(dim, block_c), ceildiv(seq_len, block_s), batch)``.

    Buffer contract (``out_idx=None``):
        ``(dZ, Weight, SegIds, dNewState, dX)``
    """
    x_ts = _dtype_str(x_dtype)
    w_ts = _dtype_str(w_dtype)
    dst_ts = _dtype_str(dst_dtype)
    accum = "float32"

    B = int(batch)
    S = int(seq_len)
    D = int(dim)
    W = int(width)
    DIL = int(dilation)
    MAX_LAG = (W - 1) * DIL
    BS = int(block_s)
    BC = int(block_c)
    THREADS = int(threads)
    if THREADS % BC != 0:
        raise ValueError(f"threads ({THREADS}) must be a multiple of block_c ({BC}).")
    ROWS_PER_STEP = THREADS // BC

    SEG_B = B if has_seg else 1
    SEG_S = S if has_seg else 1
    DN_B = B if has_dnew_state else 1
    DN_D = D if has_dnew_state else 1
    DN_L = max(1, int(target_state_len)) if has_dnew_state else 1
    REAL_TL = int(target_state_len) if has_dnew_state else 0

    use_smem_halo = (MAX_LAG <= 32) and (BS > 1)
    HALO_S = BS + MAX_LAG
    HALO_PAD = ((HALO_S + 3) // 4) * 4

    if use_smem_halo:

        @T.prim_func
        def causal_conv1d_bwd_dx_smem(
            dZ: T.Tensor((B, S, D), accum),
            Weight: T.Tensor((D, W), w_ts),
            SegIds: T.Tensor((SEG_B, SEG_S), "int32"),
            dNewState: T.Tensor((DN_B, DN_D, DN_L), dst_ts),
            dX: T.Tensor((B, S, D), x_ts),
        ):
            with T.Kernel(T.ceildiv(D, BC), T.ceildiv(S, BS), B, threads=THREADS) as (cx, sx, b):
                tid = T.get_thread_binding(0)
                dZ_sh = T.alloc_shared((HALO_PAD, BC), accum)
                W_sh = T.alloc_shared((W, BC), accum)
                if has_seg:
                    Seg_sh = T.alloc_shared((HALO_PAD,), "int32")
                    cur_seg_v = T.alloc_var("int32")
                acc_v = T.alloc_var(accum)

                s0 = sx * BS
                c0 = cx * BC
                c_loc = tid % BC
                row_lane = tid // BC
                g_c = c0 + c_loc

                for rstep in T.serial(T.ceildiv(HALO_S, ROWS_PER_STEP)):
                    t_loc = rstep * ROWS_PER_STEP + row_lane
                    if t_loc < HALO_S:
                        g_t = s0 + t_loc
                        dZ_sh[t_loc, c_loc] = T.if_then_else(
                            (g_t < S) & (g_c < D),
                            dZ[b, T.min(g_t, S - 1), T.min(g_c, D - 1)],
                            0.0,
                        )

                for idx in T.serial(T.ceildiv(BC * W, THREADS)):
                    flat = idx * THREADS + tid
                    if flat < BC * W:
                        w_c = flat // W
                        w_k = flat - w_c * W
                        w_gc = c0 + w_c
                        W_sh[w_k, w_c] = T.if_then_else(w_gc < D, T.Cast(accum, Weight[T.min(w_gc, D - 1), w_k]), 0.0)

                if has_seg:
                    for idx in T.serial(T.ceildiv(HALO_S, THREADS)):
                        t_loc = idx * THREADS + tid
                        if t_loc < HALO_S:
                            g_t = s0 + t_loc
                            Seg_sh[t_loc] = T.if_then_else(g_t < S, SegIds[b, T.min(g_t, S - 1)], -2)

                T.sync_threads()

                for rstep in T.serial(T.ceildiv(BS, ROWS_PER_STEP)):
                    t_loc = rstep * ROWS_PER_STEP + row_lane
                    if t_loc < BS:
                        g_t = s0 + t_loc
                        if (g_t < S) & (g_c < D):
                            acc_v = 0.0
                            if has_seg:
                                cur_seg_v = Seg_sh[t_loc]
                            for k in T.serial(W):
                                lag = (W - 1 - k) * DIL
                                out_loc = t_loc + lag
                                val = dZ_sh[out_loc, c_loc] * W_sh[k, c_loc]
                                if has_seg:
                                    ok = (cur_seg_v >= 0) & (Seg_sh[out_loc] == cur_seg_v)
                                    acc_v = acc_v + T.if_then_else(ok, val, 0.0)
                                else:
                                    acc_v = acc_v + val
                            if has_dnew_state:
                                st_j = REAL_TL - (S - g_t)
                                in_st = (st_j >= 0) & (st_j < REAL_TL)
                                safe_j = T.min(T.max(st_j, 0), DN_L - 1)
                                if has_seg:
                                    st_term = T.if_then_else(
                                        in_st & (cur_seg_v >= 0),
                                        T.Cast(accum, dNewState[b, g_c, safe_j]),
                                        0.0,
                                    )
                                else:
                                    st_term = T.if_then_else(
                                        in_st,
                                        T.Cast(accum, dNewState[b, g_c, safe_j]),
                                        0.0,
                                    )
                                dX[b, g_t, g_c] = T.Cast(x_ts, acc_v + st_term)
                            else:
                                dX[b, g_t, g_c] = T.Cast(x_ts, acc_v)

        return causal_conv1d_bwd_dx_smem

    @T.prim_func
    def causal_conv1d_bwd_dx_direct(
        dZ: T.Tensor((B, S, D), accum),
        Weight: T.Tensor((D, W), w_ts),
        SegIds: T.Tensor((SEG_B, SEG_S), "int32"),
        dNewState: T.Tensor((DN_B, DN_D, DN_L), dst_ts),
        dX: T.Tensor((B, S, D), x_ts),
    ):
        with T.Kernel(T.ceildiv(D, BC), T.ceildiv(S, BS), B, threads=THREADS) as (cx, sx, b):
            tid = T.get_thread_binding(0)
            W_sh = T.alloc_shared((W, BC), accum)
            if has_seg:
                cur_seg_v = T.alloc_var("int32")
            acc_v = T.alloc_var(accum)

            s0 = sx * BS
            c0 = cx * BC
            c_loc = tid % BC
            row_lane = tid // BC
            g_c = c0 + c_loc

            for idx in T.serial(T.ceildiv(BC * W, THREADS)):
                flat = idx * THREADS + tid
                if flat < BC * W:
                    w_c = flat // W
                    w_k = flat - w_c * W
                    w_gc = c0 + w_c
                    W_sh[w_k, w_c] = T.if_then_else(w_gc < D, T.Cast(accum, Weight[T.min(w_gc, D - 1), w_k]), 0.0)
            T.sync_threads()

            for rstep in T.serial(T.ceildiv(BS, ROWS_PER_STEP)):
                t_loc = rstep * ROWS_PER_STEP + row_lane
                if t_loc < BS:
                    g_t = s0 + t_loc
                    if (g_t < S) & (g_c < D):
                        acc_v = 0.0
                        if has_seg:
                            cur_seg_v = SegIds[b, g_t]
                        for k in T.serial(W):
                            lag = (W - 1 - k) * DIL
                            out_t = g_t + lag
                            if out_t < S:
                                val = dZ[b, out_t, g_c] * W_sh[k, c_loc]
                                if has_seg:
                                    ok = (cur_seg_v >= 0) & (SegIds[b, out_t] == cur_seg_v)
                                    acc_v = acc_v + T.if_then_else(ok, val, 0.0)
                                else:
                                    acc_v = acc_v + val
                        if has_dnew_state:
                            st_j = REAL_TL - (S - g_t)
                            in_st = (st_j >= 0) & (st_j < REAL_TL)
                            safe_j = T.min(T.max(st_j, 0), DN_L - 1)
                            if has_seg:
                                st_term = T.if_then_else(
                                    in_st & (cur_seg_v >= 0),
                                    T.Cast(accum, dNewState[b, g_c, safe_j]),
                                    0.0,
                                )
                            else:
                                st_term = T.if_then_else(
                                    in_st,
                                    T.Cast(accum, dNewState[b, g_c, safe_j]),
                                    0.0,
                                )
                            dX[b, g_t, g_c] = T.Cast(x_ts, acc_v + st_term)
                        else:
                            dX[b, g_t, g_c] = T.Cast(x_ts, acc_v)

    return causal_conv1d_bwd_dx_direct


def make_causal_conv1d_bwd_dwb_prim_func(
    *,
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    dilation: int,
    has_bias: bool,
    has_state: bool,
    state_len: int,
    has_seg: bool,
    x_dtype,
    w_dtype,
    b_dtype,
    st_dtype,
    block_c: int = 32,
    block_t: int = 64,
    threads: int = 128,
):
    """Zero-atomic channel-tiled reduction for ``dWeight`` and optional ``dBias``.

    Grid: ``(ceildiv(dim, block_c),)``.

    Buffer contract (``out_idx=None``):
        ``(X, ConvState, SegIds, dZ, dWeight, dBias)``
    """
    x_ts = _dtype_str(x_dtype)
    w_ts = _dtype_str(w_dtype)
    b_ts = _dtype_str(b_dtype)
    st_ts = _dtype_str(st_dtype)
    accum = "float32"

    B = int(batch)
    S = int(seq_len)
    D = int(dim)
    W = int(width)
    DIL = int(dilation)
    BC = int(block_c)
    BT = int(block_t)

    ST_B = B if has_state else 1
    ST_D = D if has_state else 1
    ST_L = max(1, int(state_len)) if has_state else 1
    REAL_ST_L = int(state_len) if has_state else 0
    SEG_B = B if has_seg else 1
    SEG_S = S if has_seg else 1
    DB_LEN = D if has_bias else 1

    @T.prim_func
    def causal_conv1d_bwd_dwb(
        X: T.Tensor((B, S, D), x_ts),
        ConvState: T.Tensor((ST_B, ST_D, ST_L), st_ts),
        SegIds: T.Tensor((SEG_B, SEG_S), "int32"),
        dZ: T.Tensor((B, S, D), accum),
        dWeight: T.Tensor((D, W), w_ts),
        dBias: T.Tensor((DB_LEN,), b_ts),
    ):
        with T.Kernel(T.ceildiv(D, BC), threads=threads) as cx:
            acc_2d = T.alloc_fragment((BC, BT), accum)
            acc_sum = T.alloc_fragment((BC,), accum)
            c0 = cx * BC

            for k in T.serial(W):
                lag = (W - 1 - k) * DIL
                T.fill(acc_2d, 0.0)
                for b in T.serial(B):
                    for s_tile in T.serial(T.ceildiv(S, BT)):
                        for c_loc, t_loc in T.Parallel(BC, BT):
                            g_c = c0 + c_loc
                            g_t = s_tile * BT + t_loc
                            if (g_c < D) & (g_t < S):
                                src_t = g_t - lag
                                dz_v = dZ[b, g_t, g_c]
                                if src_t >= 0:
                                    if has_seg:
                                        cur_s = SegIds[b, g_t]
                                        ok = (cur_s >= 0) & (SegIds[b, src_t] == cur_s)
                                        xv = T.if_then_else(ok, T.Cast(accum, X[b, src_t, g_c]), 0.0)
                                    else:
                                        xv = T.Cast(accum, X[b, src_t, g_c])
                                    acc_2d[c_loc, t_loc] = acc_2d[c_loc, t_loc] + dz_v * xv
                                elif has_state:
                                    st_idx = REAL_ST_L + src_t
                                    if (st_idx >= 0) & (st_idx < REAL_ST_L):
                                        if has_seg:
                                            cur_s = SegIds[b, g_t]
                                            first_s = SegIds[b, 0]
                                            ok = (cur_s >= 0) & (first_s >= 0) & (first_s == cur_s)
                                            xv = T.if_then_else(ok, T.Cast(accum, ConvState[b, g_c, st_idx]), 0.0)
                                        else:
                                            xv = T.Cast(accum, ConvState[b, g_c, st_idx])
                                        acc_2d[c_loc, t_loc] = acc_2d[c_loc, t_loc] + dz_v * xv
                T.reduce_sum(acc_2d, acc_sum, dim=1, clear=True)
                for c_loc in T.Parallel(BC):
                    g_c = c0 + c_loc
                    if g_c < D:
                        dWeight[g_c, k] = T.Cast(w_ts, acc_sum[c_loc])

            if has_bias:
                T.fill(acc_2d, 0.0)
                for b in T.serial(B):
                    for s_tile in T.serial(T.ceildiv(S, BT)):
                        for c_loc, t_loc in T.Parallel(BC, BT):
                            g_c = c0 + c_loc
                            g_t = s_tile * BT + t_loc
                            if (g_c < D) & (g_t < S):
                                acc_2d[c_loc, t_loc] = acc_2d[c_loc, t_loc] + dZ[b, g_t, g_c]
                T.reduce_sum(acc_2d, acc_sum, dim=1, clear=True)
                for c_loc in T.Parallel(BC):
                    g_c = c0 + c_loc
                    if g_c < D:
                        dBias[g_c] = T.Cast(b_ts, acc_sum[c_loc])

    return causal_conv1d_bwd_dwb


def make_causal_conv1d_bwd_dstate_prim_func(
    *,
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    dilation: int,
    state_len: int,
    has_seg: bool,
    has_dnew_state: bool,
    w_dtype,
    st_dtype,
    block_c: int = 64,
    threads: int = 128,
):
    """Compute exact ``dConvState`` gradient when ``conv_state`` is provided.

    Grid: ``(ceildiv(dim, block_c), batch)``.

    Buffer contract (``out_idx=None``):
        ``(dZ, Weight, SegIds, dNewState, dConvState)``
    """
    w_ts = _dtype_str(w_dtype)
    st_ts = _dtype_str(st_dtype)
    accum = "float32"

    B = int(batch)
    S = int(seq_len)
    S_BUF = max(1, S)
    D = int(dim)
    W = int(width)
    DIL = int(dilation)
    L_ST = int(state_len)
    BC = int(block_c)

    SEG_B = B if has_seg else 1
    SEG_S = S_BUF if has_seg else 1
    DN_B = B if has_dnew_state else 1
    DN_D = D if has_dnew_state else 1
    DN_L = L_ST if has_dnew_state else 1

    @T.prim_func
    def causal_conv1d_bwd_dstate(
        dZ: T.Tensor((B, S_BUF, D), accum),
        Weight: T.Tensor((D, W), w_ts),
        SegIds: T.Tensor((SEG_B, SEG_S), "int32"),
        dNewState: T.Tensor((DN_B, DN_D, DN_L), st_ts),
        dConvState: T.Tensor((B, D, L_ST), st_ts),
    ):
        with T.Kernel(T.ceildiv(D, BC), B, threads=min(int(threads), BC)) as (cx, b):
            acc = T.alloc_fragment((BC,), accum)
            c0 = cx * BC

            for j in T.serial(L_ST):
                T.fill(acc, 0.0)
                if S > 0:
                    for k in T.serial(W):
                        lag = (W - 1 - k) * DIL
                        out_t = j + lag - L_ST
                        for c_loc in T.Parallel(BC):
                            g_c = c0 + c_loc
                            if (g_c < D) & (out_t >= 0) & (out_t < S):
                                val = dZ[b, out_t, g_c] * T.Cast(accum, Weight[g_c, k])
                                if has_seg:
                                    first_s = SegIds[b, 0]
                                    ok = (first_s >= 0) & (SegIds[b, out_t] == first_s)
                                    acc[c_loc] = acc[c_loc] + T.if_then_else(ok, val, 0.0)
                                else:
                                    acc[c_loc] = acc[c_loc] + val

                for c_loc in T.Parallel(BC):
                    g_c = c0 + c_loc
                    if g_c < D:
                        if has_dnew_state:
                            j_new = j - S
                            in_pass = (j_new >= 0) & (j_new < L_ST)
                            safe_j = T.min(T.max(j_new, 0), DN_L - 1)
                            pass_v = T.if_then_else(in_pass, T.Cast(accum, dNewState[b, g_c, safe_j]), 0.0)
                            dConvState[b, g_c, j] = T.Cast(st_ts, acc[c_loc] + pass_v)
                        else:
                            dConvState[b, g_c, j] = T.Cast(st_ts, acc[c_loc])

    return causal_conv1d_bwd_dstate


def make_causal_conv1d_bwd_dx_fused_prim_func(
    *,
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    dilation: int,
    has_bias: bool,
    has_seg: bool,
    use_silu: bool,
    x_dtype,
    w_dtype,
    b_dtype,
    dy_dtype,
    block_s: int = 64,
    block_c: int = 128,
    threads: int = 256,
):
    """Build zero-``dZ`` fused backward ``dX`` ``@T.prim_func`` for standard training.

    Recomputes pre-activation ``z`` and float32 ``dZ`` strictly inside SMEM over
    a ``(block_s + max_lag, block_c)`` tile (skipping ``X``/``z`` work entirely
    when ``use_silu=False``), synchronizes, and performs the anti-causal depthwise
    convolution directly into ``dX`` without ever materializing a global ``dZ``
    tensor.

    Grid: ``(ceildiv(dim, block_c), ceildiv(seq_len, block_s), batch)``.

    Buffer contract (``out_idx=None``):
        ``(X, Weight, Bias, SegIds, dY, dX)``
    """
    x_ts = _dtype_str(x_dtype)
    w_ts = _dtype_str(w_dtype)
    b_ts = _dtype_str(b_dtype)
    dy_ts = _dtype_str(dy_dtype)
    accum = "float32"

    B = int(batch)
    S = int(seq_len)
    D = int(dim)
    W = int(width)
    DIL = int(dilation)
    MAX_LAG = (W - 1) * DIL
    BS = int(block_s)
    BC = int(block_c)
    THREADS = int(threads)
    if THREADS % BC != 0:
        raise ValueError(f"threads ({THREADS}) must be a multiple of block_c ({BC}).")
    ROWS_PER_STEP = THREADS // BC

    B_LEN = D if has_bias else 1
    SEG_B = B if has_seg else 1
    SEG_S = S if has_seg else 1

    HALO_X = BS + 2 * MAX_LAG
    HALO_X_PAD = ((HALO_X + 3) // 4) * 4
    HALO_Z = BS + MAX_LAG
    HALO_Z_PAD = ((HALO_Z + 3) // 4) * 4
    SEG_OFF = MAX_LAG if use_silu else 0
    SEG_LEN = HALO_X if use_silu else HALO_Z
    SEG_PAD = HALO_X_PAD if use_silu else HALO_Z_PAD
    need_bias = bool(use_silu and has_bias)

    @T.prim_func
    def causal_conv1d_bwd_dx_fused(
        X: T.Tensor((B, S, D), x_ts),
        Weight: T.Tensor((D, W), w_ts),
        Bias: T.Tensor((B_LEN,), b_ts),
        SegIds: T.Tensor((SEG_B, SEG_S), "int32"),
        dY: T.Tensor((B, S, D), dy_ts),
        dX: T.Tensor((B, S, D), x_ts),
    ):
        with T.Kernel(T.ceildiv(D, BC), T.ceildiv(S, BS), B, threads=THREADS) as (cx, sx, b):
            tid = T.get_thread_binding(0)
            if use_silu:
                X_sh = T.alloc_shared((HALO_X_PAD, BC), x_ts)
            dZ_sh = T.alloc_shared((HALO_Z_PAD, BC), accum)
            W_sh = T.alloc_shared((W, BC), accum)
            if need_bias:
                B_sh = T.alloc_shared((BC,), accum)
            if has_seg:
                Seg_sh = T.alloc_shared((SEG_PAD,), "int32")
            if use_silu:
                z_v = T.alloc_var(accum)
            if has_seg:
                cur_seg_v = T.alloc_var("int32")
            acc_v = T.alloc_var(accum)

            s0 = sx * BS
            c0 = cx * BC
            c_loc = tid % BC
            row_lane = tid // BC
            g_c = c0 + c_loc

            if use_silu:
                for rstep in T.serial(T.ceildiv(HALO_X, ROWS_PER_STEP)):
                    t_loc = rstep * ROWS_PER_STEP + row_lane
                    if t_loc < HALO_X:
                        g_t = s0 - MAX_LAG + t_loc
                        if (g_t >= 0) & (g_t < S) & (g_c < D):
                            X_sh[t_loc, c_loc] = X[b, g_t, g_c]
                        else:
                            X_sh[t_loc, c_loc] = T.Cast(x_ts, 0.0)

            for idx in T.serial(T.ceildiv(BC * W, THREADS)):
                flat = idx * THREADS + tid
                if flat < BC * W:
                    w_c = flat // W
                    w_k = flat - w_c * W
                    w_gc = c0 + w_c
                    W_sh[w_k, w_c] = T.if_then_else(w_gc < D, T.Cast(accum, Weight[T.min(w_gc, D - 1), w_k]), 0.0)

            if need_bias:
                if row_lane == 0:
                    B_sh[c_loc] = T.if_then_else(g_c < D, T.Cast(accum, Bias[T.min(g_c, D - 1)]), 0.0)

            if has_seg:
                for idx in T.serial(T.ceildiv(SEG_LEN, THREADS)):
                    seg_loc = idx * THREADS + tid
                    if seg_loc < SEG_LEN:
                        seg_gt = s0 - SEG_OFF + seg_loc
                        if (seg_gt >= 0) & (seg_gt < S):
                            Seg_sh[seg_loc] = SegIds[b, seg_gt]
                        else:
                            Seg_sh[seg_loc] = -2

            T.sync_threads()

            for rstep in T.serial(T.ceildiv(HALO_Z, ROWS_PER_STEP)):
                t_loc = rstep * ROWS_PER_STEP + row_lane
                if t_loc < HALO_Z:
                    g_t = s0 + t_loc
                    if (g_t < S) & (g_c < D):
                        dy_v = T.Cast(accum, dY[b, g_t, g_c])
                        if has_seg:
                            cur_seg_v = Seg_sh[SEG_OFF + t_loc]
                        if use_silu:
                            if need_bias:
                                z_v = B_sh[c_loc]
                            else:
                                z_v = 0.0
                            for k in T.serial(W):
                                src_loc = t_loc + k * DIL
                                val = T.Cast(accum, X_sh[src_loc, c_loc]) * W_sh[k, c_loc]
                                if has_seg:
                                    ok = (cur_seg_v >= 0) & (Seg_sh[src_loc] == cur_seg_v)
                                    z_v = z_v + T.if_then_else(ok, val, 0.0)
                                else:
                                    z_v = z_v + val
                            sig = 1.0 / (1.0 + T.exp2(-z_v * _LOG2E))
                            dz_raw = dy_v * sig * (1.0 + z_v * (1.0 - sig))
                        else:
                            dz_raw = dy_v
                        if has_seg:
                            dZ_sh[t_loc, c_loc] = T.if_then_else(cur_seg_v >= 0, dz_raw, 0.0)
                        else:
                            dZ_sh[t_loc, c_loc] = dz_raw
                    else:
                        dZ_sh[t_loc, c_loc] = 0.0

            T.sync_threads()

            for rstep in T.serial(T.ceildiv(BS, ROWS_PER_STEP)):
                t_loc = rstep * ROWS_PER_STEP + row_lane
                if t_loc < BS:
                    g_t = s0 + t_loc
                    if (g_t < S) & (g_c < D):
                        acc_v = 0.0
                        if has_seg:
                            cur_seg_v = Seg_sh[SEG_OFF + t_loc]
                        for k in T.serial(W):
                            lag = (W - 1 - k) * DIL
                            out_loc = t_loc + lag
                            val = dZ_sh[out_loc, c_loc] * W_sh[k, c_loc]
                            if has_seg:
                                ok = (cur_seg_v >= 0) & (Seg_sh[SEG_OFF + out_loc] == cur_seg_v)
                                acc_v = acc_v + T.if_then_else(ok, val, 0.0)
                            else:
                                acc_v = acc_v + val
                        dX[b, g_t, g_c] = T.Cast(x_ts, acc_v)

    return causal_conv1d_bwd_dx_fused


def make_causal_conv1d_bwd_dwb_fused_partials_prim_func(
    *,
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    dilation: int,
    has_bias: bool,
    has_seg: bool,
    use_silu: bool,
    x_dtype,
    w_dtype,
    b_dtype,
    dy_dtype,
    split_s: int = 1,
    block_c: int = 64,
    block_t: int = 64,
    threads: int = 256,
):
    """Build single-pass, split-``S`` fused ``dWeight``/``dBias`` partials ``@T.prim_func``.

    Eliminates both global ``dZ`` and the multi-pass sequential ``k`` loop over
    ``S``. Each CTA owns a ``(block_c, split_s)`` slice, stages ``X`` + left halo
    in SMEM once per sequence tile, recomputes ``dz`` on the fly in registers,
    accumulates all ``width`` weight taps (``<= 8``) and optional bias in
    per-thread FP32 scalar registers, and performs a single SMEM reduction into
    ``Partials[split_idx, tap_idx, dim]`` with zero atomics.

    Grid: ``(ceildiv(dim, block_c), split_s)``.

    Buffer contract (``out_idx=None``):
        ``(X, Weight, Bias, SegIds, dY, Partials)``
    """
    x_ts = _dtype_str(x_dtype)
    w_ts = _dtype_str(w_dtype)
    b_ts = _dtype_str(b_dtype)
    dy_ts = _dtype_str(dy_dtype)
    accum = "float32"

    B = int(batch)
    S = int(seq_len)
    D = int(dim)
    W = int(width)
    if W < 1 or W > 8:
        raise ValueError(f"make_causal_conv1d_bwd_dwb_fused_partials_prim_func requires 1 <= width <= 8, got {W}.")
    DIL = int(dilation)
    MAX_LAG = (W - 1) * DIL
    BC = int(block_c)
    BT = int(block_t)
    THREADS = int(threads)
    if THREADS % BC != 0:
        raise ValueError(f"threads ({THREADS}) must be a multiple of block_c ({BC}).")
    WT = THREADS // BC
    if BT % WT != 0:
        raise ValueError(f"block_t ({BT}) must be a multiple of threads // block_c ({WT}).")
    ROWS_PER_WT = BT // WT
    SPLIT_S = max(1, int(split_s))

    B_LEN = D if has_bias else 1
    SEG_B = B if has_seg else 1
    SEG_S = S if has_seg else 1
    W_OUT = W + 1 if has_bias else W

    NUM_TILES = (S + BT - 1) // BT
    TILES_PER_SPLIT = (NUM_TILES + SPLIT_S - 1) // SPLIT_S
    HALO_X = BT + MAX_LAG
    HALO_X_PAD = ((HALO_X + 3) // 4) * 4

    need_bias_reg = bool(use_silu and has_bias)
    has_w1 = W > 1
    has_w2 = W > 2
    has_w3 = W > 3
    has_w4 = W > 4
    has_w5 = W > 5
    has_w6 = W > 6
    has_w7 = W > 7

    @T.prim_func
    def causal_conv1d_bwd_dwb_fused_partials(
        X: T.Tensor((B, S, D), x_ts),
        Weight: T.Tensor((D, W), w_ts),
        Bias: T.Tensor((B_LEN,), b_ts),
        SegIds: T.Tensor((SEG_B, SEG_S), "int32"),
        dY: T.Tensor((B, S, D), dy_ts),
        Partials: T.Tensor((SPLIT_S, W_OUT, D), accum),
    ):
        with T.Kernel(T.ceildiv(D, BC), SPLIT_S, threads=THREADS) as (cx, sp):
            tid = T.get_thread_binding(0)
            X_sh = T.alloc_shared((HALO_X_PAD, BC), x_ts)
            if has_seg:
                Seg_sh = T.alloc_shared((HALO_X_PAD,), "int32")
            red_sh = T.alloc_shared((W_OUT * WT, BC), accum)

            acc_w0 = T.alloc_var(accum)
            if has_w1:
                acc_w1 = T.alloc_var(accum)
            if has_w2:
                acc_w2 = T.alloc_var(accum)
            if has_w3:
                acc_w3 = T.alloc_var(accum)
            if has_w4:
                acc_w4 = T.alloc_var(accum)
            if has_w5:
                acc_w5 = T.alloc_var(accum)
            if has_w6:
                acc_w6 = T.alloc_var(accum)
            if has_w7:
                acc_w7 = T.alloc_var(accum)
            if has_bias:
                acc_b = T.alloc_var(accum)

            if use_silu:
                w0 = T.alloc_var(accum)
                if has_w1:
                    w1 = T.alloc_var(accum)
                if has_w2:
                    w2 = T.alloc_var(accum)
                if has_w3:
                    w3 = T.alloc_var(accum)
                if has_w4:
                    w4 = T.alloc_var(accum)
                if has_w5:
                    w5 = T.alloc_var(accum)
                if has_w6:
                    w6 = T.alloc_var(accum)
                if has_w7:
                    w7 = T.alloc_var(accum)
                if need_bias_reg:
                    b_reg = T.alloc_var(accum)
                z_v = T.alloc_var(accum)

            x0_v = T.alloc_var(accum)
            if has_w1:
                x1_v = T.alloc_var(accum)
            if has_w2:
                x2_v = T.alloc_var(accum)
            if has_w3:
                x3_v = T.alloc_var(accum)
            if has_w4:
                x4_v = T.alloc_var(accum)
            if has_w5:
                x5_v = T.alloc_var(accum)
            if has_w6:
                x6_v = T.alloc_var(accum)
            if has_w7:
                x7_v = T.alloc_var(accum)
            if has_seg:
                cur_seg_v = T.alloc_var("int32")
            dz_v = T.alloc_var(accum)
            sum_v = T.alloc_var(accum)

            c0 = cx * BC
            c_loc = tid % BC
            wt = tid // BC
            g_c = c0 + c_loc

            acc_w0 = 0.0
            if has_w1:
                acc_w1 = 0.0
            if has_w2:
                acc_w2 = 0.0
            if has_w3:
                acc_w3 = 0.0
            if has_w4:
                acc_w4 = 0.0
            if has_w5:
                acc_w5 = 0.0
            if has_w6:
                acc_w6 = 0.0
            if has_w7:
                acc_w7 = 0.0
            if has_bias:
                acc_b = 0.0

            if use_silu:
                if g_c < D:
                    w0 = T.Cast(accum, Weight[g_c, 0])
                    if has_w1:
                        w1 = T.Cast(accum, Weight[g_c, 1])
                    if has_w2:
                        w2 = T.Cast(accum, Weight[g_c, 2])
                    if has_w3:
                        w3 = T.Cast(accum, Weight[g_c, 3])
                    if has_w4:
                        w4 = T.Cast(accum, Weight[g_c, 4])
                    if has_w5:
                        w5 = T.Cast(accum, Weight[g_c, 5])
                    if has_w6:
                        w6 = T.Cast(accum, Weight[g_c, 6])
                    if has_w7:
                        w7 = T.Cast(accum, Weight[g_c, 7])
                    if need_bias_reg:
                        b_reg = T.Cast(accum, Bias[g_c])
                else:
                    w0 = 0.0
                    if has_w1:
                        w1 = 0.0
                    if has_w2:
                        w2 = 0.0
                    if has_w3:
                        w3 = 0.0
                    if has_w4:
                        w4 = 0.0
                    if has_w5:
                        w5 = 0.0
                    if has_w6:
                        w6 = 0.0
                    if has_w7:
                        w7 = 0.0
                    if need_bias_reg:
                        b_reg = 0.0

            for b in T.serial(B):
                for local_tile in T.serial(TILES_PER_SPLIT):
                    tile_s0 = (sp * TILES_PER_SPLIT + local_tile) * BT

                    for rstep in T.serial(T.ceildiv(HALO_X, WT)):
                        h = rstep * WT + wt
                        if h < HALO_X:
                            g_x = tile_s0 - MAX_LAG + h
                            if (g_x >= 0) & (g_x < S) & (g_c < D):
                                X_sh[h, c_loc] = X[b, g_x, g_c]
                            else:
                                X_sh[h, c_loc] = T.Cast(x_ts, 0.0)

                    if has_seg:
                        for idx in T.serial(T.ceildiv(HALO_X, THREADS)):
                            h = idx * THREADS + tid
                            if h < HALO_X:
                                g_x = tile_s0 - MAX_LAG + h
                                if (g_x >= 0) & (g_x < S):
                                    Seg_sh[h] = SegIds[b, g_x]
                                else:
                                    Seg_sh[h] = -2

                    T.sync_threads()

                    for r in T.serial(ROWS_PER_WT):
                        t_loc = r * WT + wt
                        g_t = tile_s0 + t_loc
                        if (g_t < S) & (g_c < D):
                            dy_v = T.Cast(accum, dY[b, g_t, g_c])
                            if has_seg:
                                cur_seg_v = Seg_sh[MAX_LAG + t_loc]
                                x0_v = T.if_then_else(
                                    (cur_seg_v >= 0) & (Seg_sh[t_loc] == cur_seg_v),
                                    T.Cast(accum, X_sh[t_loc, c_loc]),
                                    0.0,
                                )
                                if has_w1:
                                    x1_v = T.if_then_else(
                                        (cur_seg_v >= 0) & (Seg_sh[t_loc + 1 * DIL] == cur_seg_v),
                                        T.Cast(accum, X_sh[t_loc + 1 * DIL, c_loc]),
                                        0.0,
                                    )
                                if has_w2:
                                    x2_v = T.if_then_else(
                                        (cur_seg_v >= 0) & (Seg_sh[t_loc + 2 * DIL] == cur_seg_v),
                                        T.Cast(accum, X_sh[t_loc + 2 * DIL, c_loc]),
                                        0.0,
                                    )
                                if has_w3:
                                    x3_v = T.if_then_else(
                                        (cur_seg_v >= 0) & (Seg_sh[t_loc + 3 * DIL] == cur_seg_v),
                                        T.Cast(accum, X_sh[t_loc + 3 * DIL, c_loc]),
                                        0.0,
                                    )
                                if has_w4:
                                    x4_v = T.if_then_else(
                                        (cur_seg_v >= 0) & (Seg_sh[t_loc + 4 * DIL] == cur_seg_v),
                                        T.Cast(accum, X_sh[t_loc + 4 * DIL, c_loc]),
                                        0.0,
                                    )
                                if has_w5:
                                    x5_v = T.if_then_else(
                                        (cur_seg_v >= 0) & (Seg_sh[t_loc + 5 * DIL] == cur_seg_v),
                                        T.Cast(accum, X_sh[t_loc + 5 * DIL, c_loc]),
                                        0.0,
                                    )
                                if has_w6:
                                    x6_v = T.if_then_else(
                                        (cur_seg_v >= 0) & (Seg_sh[t_loc + 6 * DIL] == cur_seg_v),
                                        T.Cast(accum, X_sh[t_loc + 6 * DIL, c_loc]),
                                        0.0,
                                    )
                                if has_w7:
                                    x7_v = T.if_then_else(
                                        (cur_seg_v >= 0) & (Seg_sh[t_loc + 7 * DIL] == cur_seg_v),
                                        T.Cast(accum, X_sh[t_loc + 7 * DIL, c_loc]),
                                        0.0,
                                    )
                            else:
                                x0_v = T.Cast(accum, X_sh[t_loc, c_loc])
                                if has_w1:
                                    x1_v = T.Cast(accum, X_sh[t_loc + 1 * DIL, c_loc])
                                if has_w2:
                                    x2_v = T.Cast(accum, X_sh[t_loc + 2 * DIL, c_loc])
                                if has_w3:
                                    x3_v = T.Cast(accum, X_sh[t_loc + 3 * DIL, c_loc])
                                if has_w4:
                                    x4_v = T.Cast(accum, X_sh[t_loc + 4 * DIL, c_loc])
                                if has_w5:
                                    x5_v = T.Cast(accum, X_sh[t_loc + 5 * DIL, c_loc])
                                if has_w6:
                                    x6_v = T.Cast(accum, X_sh[t_loc + 6 * DIL, c_loc])
                                if has_w7:
                                    x7_v = T.Cast(accum, X_sh[t_loc + 7 * DIL, c_loc])

                            if use_silu:
                                if need_bias_reg:
                                    z_v = b_reg + x0_v * w0
                                else:
                                    z_v = x0_v * w0
                                if has_w1:
                                    z_v = z_v + x1_v * w1
                                if has_w2:
                                    z_v = z_v + x2_v * w2
                                if has_w3:
                                    z_v = z_v + x3_v * w3
                                if has_w4:
                                    z_v = z_v + x4_v * w4
                                if has_w5:
                                    z_v = z_v + x5_v * w5
                                if has_w6:
                                    z_v = z_v + x6_v * w6
                                if has_w7:
                                    z_v = z_v + x7_v * w7
                                sig = 1.0 / (1.0 + T.exp2(-z_v * _LOG2E))
                                dz_raw = dy_v * sig * (1.0 + z_v * (1.0 - sig))
                            else:
                                dz_raw = dy_v

                            if has_seg:
                                dz_v = T.if_then_else(cur_seg_v >= 0, dz_raw, 0.0)
                            else:
                                dz_v = dz_raw

                            acc_w0 = acc_w0 + dz_v * x0_v
                            if has_w1:
                                acc_w1 = acc_w1 + dz_v * x1_v
                            if has_w2:
                                acc_w2 = acc_w2 + dz_v * x2_v
                            if has_w3:
                                acc_w3 = acc_w3 + dz_v * x3_v
                            if has_w4:
                                acc_w4 = acc_w4 + dz_v * x4_v
                            if has_w5:
                                acc_w5 = acc_w5 + dz_v * x5_v
                            if has_w6:
                                acc_w6 = acc_w6 + dz_v * x6_v
                            if has_w7:
                                acc_w7 = acc_w7 + dz_v * x7_v
                            if has_bias:
                                acc_b = acc_b + dz_v

                    T.sync_threads()

            red_sh[wt, c_loc] = acc_w0
            if has_w1:
                red_sh[1 * WT + wt, c_loc] = acc_w1
            if has_w2:
                red_sh[2 * WT + wt, c_loc] = acc_w2
            if has_w3:
                red_sh[3 * WT + wt, c_loc] = acc_w3
            if has_w4:
                red_sh[4 * WT + wt, c_loc] = acc_w4
            if has_w5:
                red_sh[5 * WT + wt, c_loc] = acc_w5
            if has_w6:
                red_sh[6 * WT + wt, c_loc] = acc_w6
            if has_w7:
                red_sh[7 * WT + wt, c_loc] = acc_w7
            if has_bias:
                red_sh[W * WT + wt, c_loc] = acc_b

            T.sync_threads()

            if g_c < D:
                for k_step in T.serial(T.ceildiv(W_OUT, WT)):
                    k_i = k_step * WT + wt
                    if k_i < W_OUT:
                        sum_v = 0.0
                        for w_i in T.serial(WT):
                            sum_v = sum_v + red_sh[k_i * WT + w_i, c_loc]
                        Partials[sp, k_i, g_c] = sum_v

    return causal_conv1d_bwd_dwb_fused_partials


def make_causal_conv1d_bwd_dx_dwb_fused_prim_func(
    *,
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    has_bias: bool,
    has_seg: bool,
    use_silu: bool,
    x_dtype,
    w_dtype,
    b_dtype,
    dy_dtype,
    split_s: int = 1,
    block_t: int = 32,
    block_c: int = 256,
):
    """Build single-pass reverse-walking fused ``dX`` + ``dWeight``/``dBias`` partials ``@T.prim_func``.

    Eliminates both the global ``dZ`` tensor AND the separate second HBM pass
    over ``X`` and ``dY`` for standard training (``dilation == 1``,
    ``1 <= width <= 8``, ``has_state=False``, ``has_dnew_state=False``).

    Each CTA owns one ``(block_c, split_s, batch)`` slice with ``threads = block_c``
    (1 thread per channel) and walks its sequence tiles in reverse time:
      * Seeds the ``width - 1`` future ``dZ`` shift registers from the split's
        right boundary once per CTA.
      * Stages each ``(block_t, block_c)`` tile of ``X`` and ``dY`` via 128-bit
        vectorized ``T.copy``.
      * Recomputes ``z`` and ``dZ`` once per element using fast-math SFU
        ``T.exp2(-z * log2e)``, immediately accumulates all ``width`` weight tap
        partials and optional bias partial in FP32 registers, and computes ``dX``
        directly from the ``width`` scalar ``dZ`` shift registers (zero ``dZ_sh``
        SMEM, zero cross-thread reductions, zero atomics).
      * Writes ``dX`` back via 128-bit vectorized ``T.copy`` and emits
        ``Partials[b * split_s + sp, tap_idx, dim]`` for the tiny final reduce.

    Grid: ``(ceildiv(dim, block_c), split_s, batch)``.

    Buffer contract (``out_idx=None``):
        ``(X, Weight, Bias, SegIds, dY, dX, Partials)``
    """
    x_ts = _dtype_str(x_dtype)
    w_ts = _dtype_str(w_dtype)
    b_ts = _dtype_str(b_dtype)
    dy_ts = _dtype_str(dy_dtype)
    accum = "float32"

    B = int(batch)
    S = int(seq_len)
    D = int(dim)
    W = int(width)
    if W < 1 or W > 8:
        raise ValueError(f"make_causal_conv1d_bwd_dx_dwb_fused_prim_func requires 1 <= width <= 8, got {W}.")
    MAX_LAG = W - 1
    BT = int(block_t)
    BC = int(block_c)
    THREADS = BC
    SPLIT_S = max(1, int(split_s))
    TOTAL_SPLITS = B * SPLIT_S
    NUM_TILES = (S + BT - 1) // BT
    TILES_PER_SPLIT = (NUM_TILES + SPLIT_S - 1) // SPLIT_S

    x_bytes = int(jnp.dtype(x_dtype).itemsize)
    dy_bytes = int(jnp.dtype(dy_dtype).itemsize)
    d_aligned_x = (D % BC == 0) and ((BC * x_bytes) % 16 == 0)
    d_aligned_dy = (D % BC == 0) and ((BC * dy_bytes) % 16 == 0)
    d_aligned = d_aligned_x and d_aligned_dy
    s_aligned = (S % BT == 0) and (NUM_TILES == SPLIT_S * TILES_PER_SPLIT)
    fast_tcopy = s_aligned and d_aligned

    B_LEN = D if has_bias else 1
    SEG_B = B if has_seg else 1
    SEG_S = S if has_seg else 1
    W_OUT = W + 1 if has_bias else W
    need_bias_reg = bool(use_silu and has_bias)

    has_l1 = W > 1
    has_l2 = W > 2
    has_l3 = W > 3
    has_l4 = W > 4
    has_l5 = W > 5
    has_l6 = W > 6
    has_l7 = W > 7

    @T.prim_func
    def causal_conv1d_bwd_dx_dwb_fused(
        X: T.Tensor((B, S, D), x_ts),
        Weight: T.Tensor((D, W), w_ts),
        Bias: T.Tensor((B_LEN,), b_ts),
        SegIds: T.Tensor((SEG_B, SEG_S), "int32"),
        dY: T.Tensor((B, S, D), dy_ts),
        dX: T.Tensor((B, S, D), x_ts),
        Partials: T.Tensor((TOTAL_SPLITS, W_OUT, D), accum),
    ):
        with T.Kernel(T.ceildiv(D, BC), SPLIT_S, B, threads=THREADS) as (cx, sp, b):
            tid = T.get_thread_binding(0)
            X_sh = T.alloc_shared((BT, BC), x_ts)
            dY_sh = T.alloc_shared((BT, BC), dy_ts)
            dX_sh = T.alloc_shared((BT, BC), x_ts)
            if has_seg:
                # Pad to a 1024-byte multiple (256 int32s) so SM100 TMA SWIZZLE_128B
                # buffers stay strictly 1024-byte aligned in shared.dyn.
                Seg_sh = T.alloc_shared((((BT + 255) // 256) * 256,), "int32")

            # Lag-indexed weights: w_l0 = Weight[g_c, W - 1] (lag 0), w_l{L} = Weight[g_c, W - 1 - L] (lag L).
            w_l0 = T.alloc_var(accum)
            acc_l0 = T.alloc_var(accum)
            xl_0 = T.alloc_var(accum)
            if has_l1:
                w_l1 = T.alloc_var(accum)
                acc_l1 = T.alloc_var(accum)
                xl_1 = T.alloc_var(accum)
                dz_p1 = T.alloc_var(accum)
            if has_l2:
                w_l2 = T.alloc_var(accum)
                acc_l2 = T.alloc_var(accum)
                xl_2 = T.alloc_var(accum)
                dz_p2 = T.alloc_var(accum)
            if has_l3:
                w_l3 = T.alloc_var(accum)
                acc_l3 = T.alloc_var(accum)
                xl_3 = T.alloc_var(accum)
                dz_p3 = T.alloc_var(accum)
            if has_l4:
                w_l4 = T.alloc_var(accum)
                acc_l4 = T.alloc_var(accum)
                xl_4 = T.alloc_var(accum)
                dz_p4 = T.alloc_var(accum)
            if has_l5:
                w_l5 = T.alloc_var(accum)
                acc_l5 = T.alloc_var(accum)
                xl_5 = T.alloc_var(accum)
                dz_p5 = T.alloc_var(accum)
            if has_l6:
                w_l6 = T.alloc_var(accum)
                acc_l6 = T.alloc_var(accum)
                xl_6 = T.alloc_var(accum)
                dz_p6 = T.alloc_var(accum)
            if has_l7:
                w_l7 = T.alloc_var(accum)
                acc_l7 = T.alloc_var(accum)
                xl_7 = T.alloc_var(accum)
                dz_p7 = T.alloc_var(accum)
            if has_bias:
                acc_b = T.alloc_var(accum)
            if need_bias_reg:
                b_reg = T.alloc_var(accum)

            if has_seg:
                sxl_0 = T.alloc_var("int32")
                if has_l1:
                    sxl_1 = T.alloc_var("int32")
                    sp_1 = T.alloc_var("int32")
                if has_l2:
                    sxl_2 = T.alloc_var("int32")
                    sp_2 = T.alloc_var("int32")
                if has_l3:
                    sxl_3 = T.alloc_var("int32")
                    sp_3 = T.alloc_var("int32")
                if has_l4:
                    sxl_4 = T.alloc_var("int32")
                    sp_4 = T.alloc_var("int32")
                if has_l5:
                    sxl_5 = T.alloc_var("int32")
                    sp_5 = T.alloc_var("int32")
                if has_l6:
                    sxl_6 = T.alloc_var("int32")
                    sp_6 = T.alloc_var("int32")
                if has_l7:
                    sxl_7 = T.alloc_var("int32")
                    sp_7 = T.alloc_var("int32")
                cur_seg = T.alloc_var("int32")
                seg_new = T.alloc_var("int32")

            x_new = T.alloc_var(accum)
            z_v = T.alloc_var(accum)
            dz_v = T.alloc_var(accum)
            dx_v = T.alloc_var(accum)
            tile_len = T.alloc_var("int32")

            c0 = cx * BC
            g_c = c0 + tid

            acc_l0 = 0.0
            if has_l1:
                acc_l1 = 0.0
                dz_p1 = 0.0
            if has_l2:
                acc_l2 = 0.0
                dz_p2 = 0.0
            if has_l3:
                acc_l3 = 0.0
                dz_p3 = 0.0
            if has_l4:
                acc_l4 = 0.0
                dz_p4 = 0.0
            if has_l5:
                acc_l5 = 0.0
                dz_p5 = 0.0
            if has_l6:
                acc_l6 = 0.0
                dz_p6 = 0.0
            if has_l7:
                acc_l7 = 0.0
                dz_p7 = 0.0
            if has_bias:
                acc_b = 0.0
            if has_seg:
                if has_l1:
                    sp_1 = -2
                if has_l2:
                    sp_2 = -2
                if has_l3:
                    sp_3 = -2
                if has_l4:
                    sp_4 = -2
                if has_l5:
                    sp_5 = -2
                if has_l6:
                    sp_6 = -2
                if has_l7:
                    sp_7 = -2

            if g_c < D:
                w_l0 = T.Cast(accum, Weight[g_c, W - 1])
                if has_l1:
                    w_l1 = T.Cast(accum, Weight[g_c, W - 2])
                if has_l2:
                    w_l2 = T.Cast(accum, Weight[g_c, W - 3])
                if has_l3:
                    w_l3 = T.Cast(accum, Weight[g_c, W - 4])
                if has_l4:
                    w_l4 = T.Cast(accum, Weight[g_c, W - 5])
                if has_l5:
                    w_l5 = T.Cast(accum, Weight[g_c, W - 6])
                if has_l6:
                    w_l6 = T.Cast(accum, Weight[g_c, W - 7])
                if has_l7:
                    w_l7 = T.Cast(accum, Weight[g_c, W - 8])
                if need_bias_reg:
                    b_reg = T.Cast(accum, Bias[g_c])
            else:
                w_l0 = 0.0
                if has_l1:
                    w_l1 = 0.0
                if has_l2:
                    w_l2 = 0.0
                if has_l3:
                    w_l3 = 0.0
                if has_l4:
                    w_l4 = 0.0
                if has_l5:
                    w_l5 = 0.0
                if has_l6:
                    w_l6 = 0.0
                if has_l7:
                    w_l7 = 0.0
                if need_bias_reg:
                    b_reg = 0.0

            # Seed the W - 1 future dZ registers from [split_end, split_end + MAX_LAG)
            # by stepping backward from split_end + MAX_LAG - 1 down to split_end.
            split_end = T.min(S, (sp + 1) * TILES_PER_SPLIT * BT)
            if MAX_LAG > 0:
                for r in T.serial(MAX_LAG):
                    u = split_end + (MAX_LAG - 1 - r)
                    if (u < S) & (g_c < D):
                        if has_seg:
                            cur_seg = SegIds[b, u]
                        dy_u = T.Cast(accum, dY[b, u, g_c])
                        if use_silu:
                            if need_bias_reg:
                                z_v = b_reg
                            else:
                                z_v = 0.0
                            for k in T.unroll(W):
                                src_u = u - (W - 1 - k)
                                if src_u >= 0:
                                    x_u = T.Cast(accum, X[b, src_u, g_c])
                                    if has_seg:
                                        ok_u = (cur_seg >= 0) & (SegIds[b, src_u] == cur_seg)
                                        z_v = z_v + T.if_then_else(ok_u, x_u * T.Cast(accum, Weight[g_c, k]), 0.0)
                                    else:
                                        z_v = z_v + x_u * T.Cast(accum, Weight[g_c, k])
                            sig_u = 1.0 / (1.0 + T.exp2(-z_v * _LOG2E))
                            dz_u = dy_u * sig_u * (1.0 + z_v * (1.0 - sig_u))
                        else:
                            dz_u = dy_u
                        if has_seg:
                            dz_v = T.if_then_else(cur_seg >= 0, dz_u, 0.0)
                        else:
                            dz_v = dz_u
                    else:
                        dz_v = 0.0
                        if has_seg:
                            cur_seg = -2

                    if has_l7:
                        dz_p7 = dz_p6
                    if has_l6:
                        dz_p6 = dz_p5
                    if has_l5:
                        dz_p5 = dz_p4
                    if has_l4:
                        dz_p4 = dz_p3
                    if has_l3:
                        dz_p3 = dz_p2
                    if has_l2:
                        dz_p2 = dz_p1
                    if has_l1:
                        dz_p1 = dz_v

                    if has_seg:
                        if has_l7:
                            sp_7 = sp_6
                        if has_l6:
                            sp_6 = sp_5
                        if has_l5:
                            sp_5 = sp_4
                        if has_l4:
                            sp_4 = sp_3
                        if has_l3:
                            sp_3 = sp_2
                        if has_l2:
                            sp_2 = sp_1
                        if has_l1:
                            sp_1 = cur_seg

            # Walk the split's sequence tiles in reverse order.
            for rev_idx in T.serial(TILES_PER_SPLIT):
                tile_idx = (sp + 1) * TILES_PER_SPLIT - 1 - rev_idx
                t0 = tile_idx * BT

                with T.If(t0 < S):
                    with T.Then():
                        if fast_tcopy:
                            T.copy(X[b, t0 : t0 + BT, c0 : c0 + BC], X_sh)
                            T.copy(dY[b, t0 : t0 + BT, c0 : c0 + BC], dY_sh)
                        elif d_aligned:
                            with T.If(t0 + BT <= S):
                                with T.Then():
                                    T.copy(X[b, t0 : t0 + BT, c0 : c0 + BC], X_sh)
                                    T.copy(dY[b, t0 : t0 + BT, c0 : c0 + BC], dY_sh)
                                with T.Else():
                                    for t_loc in T.serial(BT):
                                        g_t = t0 + t_loc
                                        X_sh[t_loc, tid] = T.if_then_else(
                                            g_t < S, X[b, T.min(g_t, S - 1), g_c], T.Cast(x_ts, 0.0)
                                        )
                                        dY_sh[t_loc, tid] = T.if_then_else(
                                            g_t < S, dY[b, T.min(g_t, S - 1), g_c], T.Cast(dy_ts, 0.0)
                                        )
                        else:
                            for t_loc in T.serial(BT):
                                g_t = t0 + t_loc
                                X_sh[t_loc, tid] = T.if_then_else(
                                    (g_t < S) & (g_c < D),
                                    X[b, T.min(g_t, S - 1), T.min(g_c, D - 1)],
                                    T.Cast(x_ts, 0.0),
                                )
                                dY_sh[t_loc, tid] = T.if_then_else(
                                    (g_t < S) & (g_c < D),
                                    dY[b, T.min(g_t, S - 1), T.min(g_c, D - 1)],
                                    T.Cast(dy_ts, 0.0),
                                )

                        if has_seg:
                            for s_i in T.serial(T.ceildiv(BT, THREADS)):
                                seg_loc = s_i * THREADS + tid
                                if seg_loc < BT:
                                    g_t = t0 + seg_loc
                                    Seg_sh[seg_loc] = T.if_then_else(g_t < S, SegIds[b, T.min(g_t, S - 1)], -2)

                        T.sync_threads()

                        if s_aligned:
                            tile_len = BT
                        else:
                            tile_len = T.min(BT, S - t0)
                        t_init = tile_len - 1

                        # Pre-load the newest W - 1 taps for t_loc = t_init into xl_0 .. xl_{W-2}.
                        if MAX_LAG > 0:
                            xl_0 = 0.0
                            if has_l1:
                                xl_1 = 0.0
                            if has_l2:
                                xl_2 = 0.0
                            if has_l3:
                                xl_3 = 0.0
                            if has_l4:
                                xl_4 = 0.0
                            if has_l5:
                                xl_5 = 0.0
                            if has_l6:
                                xl_6 = 0.0
                            if has_seg:
                                sxl_0 = -2
                                if has_l1:
                                    sxl_1 = -2
                                if has_l2:
                                    sxl_2 = -2
                                if has_l3:
                                    sxl_3 = -2
                                if has_l4:
                                    sxl_4 = -2
                                if has_l5:
                                    sxl_5 = -2
                                if has_l6:
                                    sxl_6 = -2

                            for p_i in T.unroll(MAX_LAG):
                                loc_p = t_init - p_i
                                g_p = t0 + loc_p
                                if loc_p >= 0:
                                    x_new = T.Cast(accum, X_sh[loc_p, tid])
                                    if has_seg:
                                        seg_new = Seg_sh[loc_p]
                                elif (g_p >= 0) & (g_c < D):
                                    x_new = T.Cast(accum, X[b, g_p, g_c])
                                    if has_seg:
                                        seg_new = SegIds[b, g_p]
                                else:
                                    x_new = 0.0
                                    if has_seg:
                                        seg_new = -2

                                if p_i == 0:
                                    xl_0 = x_new
                                    if has_seg:
                                        sxl_0 = seg_new
                                if has_l2:
                                    if p_i == 1:
                                        xl_1 = x_new
                                        if has_seg:
                                            sxl_1 = seg_new
                                if has_l3:
                                    if p_i == 2:
                                        xl_2 = x_new
                                        if has_seg:
                                            sxl_2 = seg_new
                                if has_l4:
                                    if p_i == 3:
                                        xl_3 = x_new
                                        if has_seg:
                                            sxl_3 = seg_new
                                if has_l5:
                                    if p_i == 4:
                                        xl_4 = x_new
                                        if has_seg:
                                            sxl_4 = seg_new
                                if has_l6:
                                    if p_i == 5:
                                        xl_5 = x_new
                                        if has_seg:
                                            sxl_5 = seg_new
                                if has_l7:
                                    if p_i == 6:
                                        xl_6 = x_new
                                        if has_seg:
                                            sxl_6 = seg_new

                        for step in T.serial(tile_len):
                            t_loc = t_init - step
                            src_loc = t_loc - MAX_LAG
                            if src_loc >= 0:
                                x_new = T.Cast(accum, X_sh[src_loc, tid])
                                if has_seg:
                                    seg_new = Seg_sh[src_loc]
                            else:
                                g_src = t0 + src_loc
                                if (g_src >= 0) & (g_c < D):
                                    x_new = T.Cast(accum, X[b, g_src, g_c])
                                    if has_seg:
                                        seg_new = SegIds[b, g_src]
                                else:
                                    x_new = 0.0
                                    if has_seg:
                                        seg_new = -2

                            # Place oldest tap x[t - MAX_LAG] into xl_{MAX_LAG}.
                            # Use flat compile-time checks (no elif chain) to stay well under
                            # Python's CO_MAXBLOCKS limit after TileLang's AST lowering.
                            if W == 1:
                                xl_0 = x_new
                                if has_seg:
                                    sxl_0 = seg_new
                            if W == 2:
                                xl_1 = x_new
                                if has_seg:
                                    sxl_1 = seg_new
                            if W == 3:
                                xl_2 = x_new
                                if has_seg:
                                    sxl_2 = seg_new
                            if W == 4:
                                xl_3 = x_new
                                if has_seg:
                                    sxl_3 = seg_new
                            if W == 5:
                                xl_4 = x_new
                                if has_seg:
                                    sxl_4 = seg_new
                            if W == 6:
                                xl_5 = x_new
                                if has_seg:
                                    sxl_5 = seg_new
                            if W == 7:
                                xl_6 = x_new
                                if has_seg:
                                    sxl_6 = seg_new
                            if W == 8:
                                xl_7 = x_new
                                if has_seg:
                                    sxl_7 = seg_new

                            dy_v = T.Cast(accum, dY_sh[t_loc, tid])
                            if has_seg:
                                cur_seg = sxl_0

                            if use_silu:
                                if need_bias_reg:
                                    z_v = b_reg
                                else:
                                    z_v = 0.0
                                if has_seg:
                                    z_v = z_v + T.if_then_else(cur_seg >= 0, xl_0 * w_l0, 0.0)
                                    if has_l1:
                                        z_v = z_v + T.if_then_else((cur_seg >= 0) & (sxl_1 == cur_seg), xl_1 * w_l1, 0.0)
                                    if has_l2:
                                        z_v = z_v + T.if_then_else((cur_seg >= 0) & (sxl_2 == cur_seg), xl_2 * w_l2, 0.0)
                                    if has_l3:
                                        z_v = z_v + T.if_then_else((cur_seg >= 0) & (sxl_3 == cur_seg), xl_3 * w_l3, 0.0)
                                    if has_l4:
                                        z_v = z_v + T.if_then_else((cur_seg >= 0) & (sxl_4 == cur_seg), xl_4 * w_l4, 0.0)
                                    if has_l5:
                                        z_v = z_v + T.if_then_else((cur_seg >= 0) & (sxl_5 == cur_seg), xl_5 * w_l5, 0.0)
                                    if has_l6:
                                        z_v = z_v + T.if_then_else((cur_seg >= 0) & (sxl_6 == cur_seg), xl_6 * w_l6, 0.0)
                                    if has_l7:
                                        z_v = z_v + T.if_then_else((cur_seg >= 0) & (sxl_7 == cur_seg), xl_7 * w_l7, 0.0)
                                else:
                                    z_v = z_v + xl_0 * w_l0
                                    if has_l1:
                                        z_v = z_v + xl_1 * w_l1
                                    if has_l2:
                                        z_v = z_v + xl_2 * w_l2
                                    if has_l3:
                                        z_v = z_v + xl_3 * w_l3
                                    if has_l4:
                                        z_v = z_v + xl_4 * w_l4
                                    if has_l5:
                                        z_v = z_v + xl_5 * w_l5
                                    if has_l6:
                                        z_v = z_v + xl_6 * w_l6
                                    if has_l7:
                                        z_v = z_v + xl_7 * w_l7
                                sig_v = 1.0 / (1.0 + T.exp2(-z_v * _LOG2E))
                                dz_raw = dy_v * sig_v * (1.0 + z_v * (1.0 - sig_v))
                            else:
                                dz_raw = dy_v

                            if has_seg:
                                dz_v = T.if_then_else(cur_seg >= 0, dz_raw, 0.0)
                            else:
                                dz_v = dz_raw

                            # Accumulate dWeight and dBias partials directly in FP32 registers.
                            if has_seg:
                                acc_l0 = acc_l0 + dz_v * xl_0
                                if has_l1:
                                    acc_l1 = acc_l1 + T.if_then_else(
                                        (cur_seg >= 0) & (sxl_1 == cur_seg), dz_v * xl_1, 0.0
                                    )
                                if has_l2:
                                    acc_l2 = acc_l2 + T.if_then_else(
                                        (cur_seg >= 0) & (sxl_2 == cur_seg), dz_v * xl_2, 0.0
                                    )
                                if has_l3:
                                    acc_l3 = acc_l3 + T.if_then_else(
                                        (cur_seg >= 0) & (sxl_3 == cur_seg), dz_v * xl_3, 0.0
                                    )
                                if has_l4:
                                    acc_l4 = acc_l4 + T.if_then_else(
                                        (cur_seg >= 0) & (sxl_4 == cur_seg), dz_v * xl_4, 0.0
                                    )
                                if has_l5:
                                    acc_l5 = acc_l5 + T.if_then_else(
                                        (cur_seg >= 0) & (sxl_5 == cur_seg), dz_v * xl_5, 0.0
                                    )
                                if has_l6:
                                    acc_l6 = acc_l6 + T.if_then_else(
                                        (cur_seg >= 0) & (sxl_6 == cur_seg), dz_v * xl_6, 0.0
                                    )
                                if has_l7:
                                    acc_l7 = acc_l7 + T.if_then_else(
                                        (cur_seg >= 0) & (sxl_7 == cur_seg), dz_v * xl_7, 0.0
                                    )
                            else:
                                acc_l0 = acc_l0 + dz_v * xl_0
                                if has_l1:
                                    acc_l1 = acc_l1 + dz_v * xl_1
                                if has_l2:
                                    acc_l2 = acc_l2 + dz_v * xl_2
                                if has_l3:
                                    acc_l3 = acc_l3 + dz_v * xl_3
                                if has_l4:
                                    acc_l4 = acc_l4 + dz_v * xl_4
                                if has_l5:
                                    acc_l5 = acc_l5 + dz_v * xl_5
                                if has_l6:
                                    acc_l6 = acc_l6 + dz_v * xl_6
                                if has_l7:
                                    acc_l7 = acc_l7 + dz_v * xl_7
                            if has_bias:
                                acc_b = acc_b + dz_v

                            # Anti-causal dX directly from the W scalar dZ shift registers.
                            dx_v = dz_v * w_l0
                            if has_seg:
                                if has_l1:
                                    dx_v = dx_v + T.if_then_else((cur_seg >= 0) & (sp_1 == cur_seg), dz_p1 * w_l1, 0.0)
                                if has_l2:
                                    dx_v = dx_v + T.if_then_else((cur_seg >= 0) & (sp_2 == cur_seg), dz_p2 * w_l2, 0.0)
                                if has_l3:
                                    dx_v = dx_v + T.if_then_else((cur_seg >= 0) & (sp_3 == cur_seg), dz_p3 * w_l3, 0.0)
                                if has_l4:
                                    dx_v = dx_v + T.if_then_else((cur_seg >= 0) & (sp_4 == cur_seg), dz_p4 * w_l4, 0.0)
                                if has_l5:
                                    dx_v = dx_v + T.if_then_else((cur_seg >= 0) & (sp_5 == cur_seg), dz_p5 * w_l5, 0.0)
                                if has_l6:
                                    dx_v = dx_v + T.if_then_else((cur_seg >= 0) & (sp_6 == cur_seg), dz_p6 * w_l6, 0.0)
                                if has_l7:
                                    dx_v = dx_v + T.if_then_else((cur_seg >= 0) & (sp_7 == cur_seg), dz_p7 * w_l7, 0.0)
                            else:
                                if has_l1:
                                    dx_v = dx_v + dz_p1 * w_l1
                                if has_l2:
                                    dx_v = dx_v + dz_p2 * w_l2
                                if has_l3:
                                    dx_v = dx_v + dz_p3 * w_l3
                                if has_l4:
                                    dx_v = dx_v + dz_p4 * w_l4
                                if has_l5:
                                    dx_v = dx_v + dz_p5 * w_l5
                                if has_l6:
                                    dx_v = dx_v + dz_p6 * w_l6
                                if has_l7:
                                    dx_v = dx_v + dz_p7 * w_l7

                            dX_sh[t_loc, tid] = T.Cast(x_ts, dx_v)

                            # Shift future dZ registers backward one step (t -> t - 1).
                            if has_l7:
                                dz_p7 = dz_p6
                            if has_l6:
                                dz_p6 = dz_p5
                            if has_l5:
                                dz_p5 = dz_p4
                            if has_l4:
                                dz_p4 = dz_p3
                            if has_l3:
                                dz_p3 = dz_p2
                            if has_l2:
                                dz_p2 = dz_p1
                            if has_l1:
                                dz_p1 = dz_v

                            # Shift X sliding window backward one step (t -> t - 1).
                            if has_l1:
                                xl_0 = xl_1
                            if has_l2:
                                xl_1 = xl_2
                            if has_l3:
                                xl_2 = xl_3
                            if has_l4:
                                xl_3 = xl_4
                            if has_l5:
                                xl_4 = xl_5
                            if has_l6:
                                xl_5 = xl_6
                            if has_l7:
                                xl_6 = xl_7

                            if has_seg:
                                if has_l7:
                                    sp_7 = sp_6
                                if has_l6:
                                    sp_6 = sp_5
                                if has_l5:
                                    sp_5 = sp_4
                                if has_l4:
                                    sp_4 = sp_3
                                if has_l3:
                                    sp_3 = sp_2
                                if has_l2:
                                    sp_2 = sp_1
                                if has_l1:
                                    sp_1 = cur_seg

                                if has_l1:
                                    sxl_0 = sxl_1
                                if has_l2:
                                    sxl_1 = sxl_2
                                if has_l3:
                                    sxl_2 = sxl_3
                                if has_l4:
                                    sxl_3 = sxl_4
                                if has_l5:
                                    sxl_4 = sxl_5
                                if has_l6:
                                    sxl_5 = sxl_6
                                if has_l7:
                                    sxl_6 = sxl_7

                        T.sync_threads()
                        if fast_tcopy:
                            T.copy(dX_sh, dX[b, t0 : t0 + BT, c0 : c0 + BC])
                        elif d_aligned:
                            with T.If(t0 + BT <= S):
                                with T.Then():
                                    T.copy(dX_sh, dX[b, t0 : t0 + BT, c0 : c0 + BC])
                                with T.Else():
                                    for t_loc in T.serial(BT):
                                        g_t = t0 + t_loc
                                        if g_t < S:
                                            dX[b, g_t, g_c] = dX_sh[t_loc, tid]
                        else:
                            for t_loc in T.serial(BT):
                                g_t = t0 + t_loc
                                if (g_t < S) & (g_c < D):
                                    dX[b, g_t, g_c] = dX_sh[t_loc, tid]
                        T.sync_threads()

            if g_c < D:
                p_idx = b * SPLIT_S + sp
                Partials[p_idx, W - 1, g_c] = acc_l0
                if has_l1:
                    Partials[p_idx, W - 2, g_c] = acc_l1
                if has_l2:
                    Partials[p_idx, W - 3, g_c] = acc_l2
                if has_l3:
                    Partials[p_idx, W - 4, g_c] = acc_l3
                if has_l4:
                    Partials[p_idx, W - 5, g_c] = acc_l4
                if has_l5:
                    Partials[p_idx, W - 6, g_c] = acc_l5
                if has_l6:
                    Partials[p_idx, W - 7, g_c] = acc_l6
                if has_l7:
                    Partials[p_idx, W - 8, g_c] = acc_l7
                if has_bias:
                    Partials[p_idx, W, g_c] = acc_b

    return causal_conv1d_bwd_dx_dwb_fused


def make_causal_conv1d_bwd_dx_dwb_vec_fused_prim_func(
    *,
    batch: int,
    seq_len: int,
    dim: int,
    width: int,
    has_bias: bool,
    has_seg: bool,
    use_silu: bool,
    x_dtype,
    w_dtype,
    b_dtype,
    dy_dtype,
    split_s: int = 1,
    vec: int = 4,
    threads: int = 128,
):
    """Build zero-SMEM, zero-barrier, forward-walking fused ``dX + dWeight/dBias`` ``@T.prim_func``.

    Eliminates global ``dZ``, SMEM roundtrips, CTA barriers, and per-tile halo
    reloads for standard training (``dilation == 1``, ``1 <= width <= 8``,
    ``has_state=False``, ``has_dnew_state=False``, ``dim % vec == 0``).

    Each thread owns ``vec`` contiguous channels (``VEC = 4`` for bf16/fp16 ->
    64-bit ``LDG.E.64``/``STG.E.64`` = 256 B/warp per instruction, keeping
    registers <= ~80/thread for 24 warps/SM on B300) and walks forward across
    its exact sequence split ``[s_start, s_end)`` in three clean phases:
      * **Prologue**: seeds ``W - 1`` causal ``X`` history taps in registers.
      * **Phase A (warmup)**: processes the first ``min(W - 1, s_len)`` steps,
        accumulating ``dW``/``dB`` and priming the ``W - 1`` ``dZ`` shift
        registers.
      * **Phase B (main loop)**: batches 4 consecutive timesteps (8 vectorized
        loads of ``X`` and ``dY``) per iteration, computes ``z``/``dZ``,
        accumulates ``dW``/``dB``, and emits vectorized ``dX[t - (W - 1)]``
        immediately from the ``W`` ``dZ`` taps with zero per-tile halo reload.
      * **Phase C (epilogue)**: runs ``W - 1`` trailing lookahead steps
        (without accumulating ``dW``/``dB``) to flush the final ``dX`` values
        in ``[s_start, s_end)``.

    Grid: ``(ceildiv(dim, threads * vec), split_s, batch)``.

    Buffer contract (``out_idx=None``):
        ``(X, Weight, Bias, SegIds, dY, dX, Partials)``
    """
    x_ts = _dtype_str(x_dtype)
    w_ts = _dtype_str(w_dtype)
    b_ts = _dtype_str(b_dtype)
    dy_ts = _dtype_str(dy_dtype)
    accum = "float32"

    B = int(batch)
    S = int(seq_len)
    D = int(dim)
    W = int(width)
    if W < 1 or W > 8:
        raise ValueError(f"make_causal_conv1d_bwd_dx_dwb_vec_fused_prim_func requires 1 <= width <= 8, got {W}.")
    VEC = int(vec)
    THREADS = int(threads)
    if VEC < 1 or (D % VEC) != 0:
        raise ValueError(f"dim ({D}) must be a positive multiple of vec ({VEC}).")
    BC = THREADS * VEC
    MAX_LAG = W - 1
    SPLIT_S = max(1, int(split_s))
    TOTAL_SPLITS = B * SPLIT_S
    BASE_CHUNK = S // SPLIT_S
    REM_SPLITS = S % SPLIT_S

    B_LEN = D if has_bias else 1
    SEG_B = B if has_seg else 1
    SEG_S = S if has_seg else 1
    W_OUT = W + 1 if has_bias else W
    need_bias_reg = bool(use_silu and has_bias)
    w_reg_ts = accum if W <= 4 else w_ts
    b_reg_ts = accum if W <= 4 else b_ts
    use_w4_quad = W == 4

    has_l1 = W > 1
    has_l2 = W > 2
    has_l3 = W > 3
    has_l4 = W > 4
    has_l5 = W > 5
    has_l6 = W > 6
    has_l7 = W > 7

    @T.prim_func
    def causal_conv1d_bwd_dx_dwb_vec_fused(
        X: T.Tensor((B, S, D), x_ts),
        Weight: T.Tensor((D, W), w_ts),
        Bias: T.Tensor((B_LEN,), b_ts),
        SegIds: T.Tensor((SEG_B, SEG_S), "int32"),
        dY: T.Tensor((B, S, D), dy_ts),
        dX: T.Tensor((B, S, D), x_ts),
        Partials: T.Tensor((TOTAL_SPLITS, W_OUT, D), accum),
    ):
        with T.Kernel(T.ceildiv(D, BC), SPLIT_S, B, threads=THREADS) as (cx, sp, b):
            tid = T.get_thread_binding(0)
            c_base = cx * BC + tid * VEC

            # Lag-indexed weights: w_l0 = Weight[:, W - 1] (lag 0), w_l{L} = Weight[:, W - 1 - L] (lag L).
            w_l0 = T.alloc_local((VEC,), w_reg_ts)
            acc_l0 = T.alloc_local((VEC,), accum)
            if has_l1:
                w_l1 = T.alloc_local((VEC,), w_reg_ts)
                acc_l1 = T.alloc_local((VEC,), accum)
                xh_l1 = T.alloc_local((VEC,), x_ts)
                dz_0 = T.alloc_local((VEC,), accum)
            if has_l2:
                w_l2 = T.alloc_local((VEC,), w_reg_ts)
                acc_l2 = T.alloc_local((VEC,), accum)
                xh_l2 = T.alloc_local((VEC,), x_ts)
                dz_1 = T.alloc_local((VEC,), accum)
            if has_l3:
                w_l3 = T.alloc_local((VEC,), w_reg_ts)
                acc_l3 = T.alloc_local((VEC,), accum)
                xh_l3 = T.alloc_local((VEC,), x_ts)
                dz_2 = T.alloc_local((VEC,), accum)
            if has_l4:
                w_l4 = T.alloc_local((VEC,), w_reg_ts)
                acc_l4 = T.alloc_local((VEC,), accum)
                xh_l4 = T.alloc_local((VEC,), x_ts)
                dz_3 = T.alloc_local((VEC,), accum)
            if has_l5:
                w_l5 = T.alloc_local((VEC,), w_reg_ts)
                acc_l5 = T.alloc_local((VEC,), accum)
                xh_l5 = T.alloc_local((VEC,), x_ts)
                dz_4 = T.alloc_local((VEC,), accum)
            if has_l6:
                w_l6 = T.alloc_local((VEC,), w_reg_ts)
                acc_l6 = T.alloc_local((VEC,), accum)
                xh_l6 = T.alloc_local((VEC,), x_ts)
                dz_5 = T.alloc_local((VEC,), accum)
            if has_l7:
                w_l7 = T.alloc_local((VEC,), w_reg_ts)
                acc_l7 = T.alloc_local((VEC,), accum)
                xh_l7 = T.alloc_local((VEC,), x_ts)
                dz_6 = T.alloc_local((VEC,), accum)
            if has_bias:
                acc_b = T.alloc_local((VEC,), accum)
            if need_bias_reg:
                b_reg = T.alloc_local((VEC,), b_reg_ts)

            x0_loc = T.alloc_local((VEC,), x_ts)
            x1_loc = T.alloc_local((VEC,), x_ts)
            x2_loc = T.alloc_local((VEC,), x_ts)
            x3_loc = T.alloc_local((VEC,), x_ts)
            dy0_loc = T.alloc_local((VEC,), dy_ts)
            dy1_loc = T.alloc_local((VEC,), dy_ts)
            dy2_loc = T.alloc_local((VEC,), dy_ts)
            dy3_loc = T.alloc_local((VEC,), dy_ts)
            x_cur_loc = T.alloc_local((VEC,), x_ts)
            dy_cur_loc = T.alloc_local((VEC,), dy_ts)
            dx_loc = T.alloc_local((VEC,), x_ts)
            if use_w4_quad:
                dx1_loc = T.alloc_local((VEC,), x_ts)
                dx2_loc = T.alloc_local((VEC,), x_ts)
                dx3_loc = T.alloc_local((VEC,), x_ts)

            if has_seg:
                if has_l1:
                    sh_l1 = T.alloc_var("int32")
                    sdz_0 = T.alloc_var("int32")
                if has_l2:
                    sh_l2 = T.alloc_var("int32")
                    sdz_1 = T.alloc_var("int32")
                if has_l3:
                    sh_l3 = T.alloc_var("int32")
                    sdz_2 = T.alloc_var("int32")
                if has_l4:
                    sh_l4 = T.alloc_var("int32")
                    sdz_3 = T.alloc_var("int32")
                if has_l5:
                    sh_l5 = T.alloc_var("int32")
                    sdz_4 = T.alloc_var("int32")
                if has_l6:
                    sh_l6 = T.alloc_var("int32")
                    sdz_5 = T.alloc_var("int32")
                if has_l7:
                    sh_l7 = T.alloc_var("int32")
                    sdz_6 = T.alloc_var("int32")
                cur_seg = T.alloc_var("int32")
                seg0 = T.alloc_var("int32")
                seg1 = T.alloc_var("int32")
                seg2 = T.alloc_var("int32")
                seg3 = T.alloc_var("int32")

            x_c_v = T.alloc_var(accum)
            dy_c_v = T.alloc_var(accum)
            z_v = T.alloc_var(accum)
            sig_v = T.alloc_var(accum)
            dz_v = T.alloc_var(accum)
            dx_v = T.alloc_var(accum)

            s_start = sp * BASE_CHUNK + T.min(sp, REM_SPLITS)
            s_len = BASE_CHUNK + T.if_then_else(sp < REM_SPLITS, 1, 0)
            s_end = s_start + s_len

            with T.If(c_base < D):
                with T.Then():
                    for u in T.unroll(VEC):
                        w_l0[u] = T.Cast(w_reg_ts, Weight[c_base + u, W - 1])
                        acc_l0[u] = 0.0
                        if has_l1:
                            w_l1[u] = T.Cast(w_reg_ts, Weight[c_base + u, W - 2])
                            acc_l1[u] = 0.0
                            xh_l1[u] = T.Cast(x_ts, 0.0)
                            dz_0[u] = 0.0
                        if has_l2:
                            w_l2[u] = T.Cast(w_reg_ts, Weight[c_base + u, W - 3])
                            acc_l2[u] = 0.0
                            xh_l2[u] = T.Cast(x_ts, 0.0)
                            dz_1[u] = 0.0
                        if has_l3:
                            w_l3[u] = T.Cast(w_reg_ts, Weight[c_base + u, W - 4])
                            acc_l3[u] = 0.0
                            xh_l3[u] = T.Cast(x_ts, 0.0)
                            dz_2[u] = 0.0
                        if has_l4:
                            w_l4[u] = T.Cast(w_reg_ts, Weight[c_base + u, W - 5])
                            acc_l4[u] = 0.0
                            xh_l4[u] = T.Cast(x_ts, 0.0)
                            dz_3[u] = 0.0
                        if has_l5:
                            w_l5[u] = T.Cast(w_reg_ts, Weight[c_base + u, W - 6])
                            acc_l5[u] = 0.0
                            xh_l5[u] = T.Cast(x_ts, 0.0)
                            dz_4[u] = 0.0
                        if has_l6:
                            w_l6[u] = T.Cast(w_reg_ts, Weight[c_base + u, W - 7])
                            acc_l6[u] = 0.0
                            xh_l6[u] = T.Cast(x_ts, 0.0)
                            dz_5[u] = 0.0
                        if has_l7:
                            w_l7[u] = T.Cast(w_reg_ts, Weight[c_base + u, W - 8])
                            acc_l7[u] = 0.0
                            xh_l7[u] = T.Cast(x_ts, 0.0)
                            dz_6[u] = 0.0
                        if has_bias:
                            acc_b[u] = 0.0
                        if need_bias_reg:
                            b_reg[u] = T.Cast(b_reg_ts, Bias[c_base + u])

                    if has_seg:
                        if has_l1:
                            sh_l1 = -2
                            sdz_0 = -2
                        if has_l2:
                            sh_l2 = -2
                            sdz_1 = -2
                        if has_l3:
                            sh_l3 = -2
                            sdz_2 = -2
                        if has_l4:
                            sh_l4 = -2
                            sdz_3 = -2
                        if has_l5:
                            sh_l5 = -2
                            sdz_4 = -2
                        if has_l6:
                            sh_l6 = -2
                            sdz_5 = -2
                        if has_l7:
                            sh_l7 = -2
                            sdz_6 = -2

                    with T.If(s_len > 0):
                        with T.Then():
                            # Prologue: seed W - 1 causal X history taps preceding s_start.
                            if MAX_LAG > 0:
                                for h_i in T.unroll(MAX_LAG):
                                    g_h = s_start - MAX_LAG + h_i
                                    with T.If((g_h >= 0) & (g_h < S)):
                                        with T.Then():
                                            for u in T.vectorized(VEC):
                                                x_cur_loc[u] = X[b, g_h, c_base + u]
                                        with T.Else():
                                            for u in T.unroll(VEC):
                                                x_cur_loc[u] = T.Cast(x_ts, 0.0)
                                    if has_seg:
                                        if (g_h >= 0) & (g_h < S):
                                            cur_seg = SegIds[b, g_h]
                                        else:
                                            cur_seg = -2

                                    for u in T.unroll(VEC):
                                        if has_l7:
                                            xh_l7[u] = xh_l6[u]
                                        if has_l6:
                                            xh_l6[u] = xh_l5[u]
                                        if has_l5:
                                            xh_l5[u] = xh_l4[u]
                                        if has_l4:
                                            xh_l4[u] = xh_l3[u]
                                        if has_l3:
                                            xh_l3[u] = xh_l2[u]
                                        if has_l2:
                                            xh_l2[u] = xh_l1[u]
                                        if has_l1:
                                            xh_l1[u] = x_cur_loc[u]

                                    if has_seg:
                                        if has_l7:
                                            sh_l7 = sh_l6
                                        if has_l6:
                                            sh_l6 = sh_l5
                                        if has_l5:
                                            sh_l5 = sh_l4
                                        if has_l4:
                                            sh_l4 = sh_l3
                                        if has_l3:
                                            sh_l3 = sh_l2
                                        if has_l2:
                                            sh_l2 = sh_l1
                                        if has_l1:
                                            sh_l1 = cur_seg

                            # Phase A (warmup): first min(MAX_LAG, s_len) timesteps accumulate dW/dB
                            # and prime the W - 1 dZ shift registers (no dX emitted yet).
                            if MAX_LAG > 0:
                                warm_len = T.min(MAX_LAG, s_len)
                                for w_i in T.serial(warm_len):
                                    t_w = s_start + w_i
                                    for u in T.vectorized(VEC):
                                        x_cur_loc[u] = X[b, t_w, c_base + u]
                                    for u in T.vectorized(VEC):
                                        dy_cur_loc[u] = dY[b, t_w, c_base + u]
                                    if has_seg:
                                        cur_seg = SegIds[b, t_w]

                                    for u in T.unroll(VEC):
                                        x_c_v = T.Cast(accum, x_cur_loc[u])
                                        dy_c_v = T.Cast(accum, dy_cur_loc[u])
                                        if use_silu:
                                            if need_bias_reg:
                                                z_v = T.Cast(accum, b_reg[u])
                                            else:
                                                z_v = 0.0
                                            if has_seg:
                                                z_v = z_v + T.if_then_else(
                                                    cur_seg >= 0, x_c_v * T.Cast(accum, w_l0[u]), 0.0
                                                )
                                                if has_l1:
                                                    z_v = z_v + T.if_then_else(
                                                        (cur_seg >= 0) & (sh_l1 == cur_seg),
                                                        T.Cast(accum, xh_l1[u]) * T.Cast(accum, w_l1[u]),
                                                        0.0,
                                                    )
                                                if has_l2:
                                                    z_v = z_v + T.if_then_else(
                                                        (cur_seg >= 0) & (sh_l2 == cur_seg),
                                                        T.Cast(accum, xh_l2[u]) * T.Cast(accum, w_l2[u]),
                                                        0.0,
                                                    )
                                                if has_l3:
                                                    z_v = z_v + T.if_then_else(
                                                        (cur_seg >= 0) & (sh_l3 == cur_seg),
                                                        T.Cast(accum, xh_l3[u]) * T.Cast(accum, w_l3[u]),
                                                        0.0,
                                                    )
                                                if has_l4:
                                                    z_v = z_v + T.if_then_else(
                                                        (cur_seg >= 0) & (sh_l4 == cur_seg),
                                                        T.Cast(accum, xh_l4[u]) * T.Cast(accum, w_l4[u]),
                                                        0.0,
                                                    )
                                                if has_l5:
                                                    z_v = z_v + T.if_then_else(
                                                        (cur_seg >= 0) & (sh_l5 == cur_seg),
                                                        T.Cast(accum, xh_l5[u]) * T.Cast(accum, w_l5[u]),
                                                        0.0,
                                                    )
                                                if has_l6:
                                                    z_v = z_v + T.if_then_else(
                                                        (cur_seg >= 0) & (sh_l6 == cur_seg),
                                                        T.Cast(accum, xh_l6[u]) * T.Cast(accum, w_l6[u]),
                                                        0.0,
                                                    )
                                                if has_l7:
                                                    z_v = z_v + T.if_then_else(
                                                        (cur_seg >= 0) & (sh_l7 == cur_seg),
                                                        T.Cast(accum, xh_l7[u]) * T.Cast(accum, w_l7[u]),
                                                        0.0,
                                                    )
                                            else:
                                                z_v = z_v + x_c_v * T.Cast(accum, w_l0[u])
                                                if has_l1:
                                                    z_v = z_v + T.Cast(accum, xh_l1[u]) * T.Cast(accum, w_l1[u])
                                                if has_l2:
                                                    z_v = z_v + T.Cast(accum, xh_l2[u]) * T.Cast(accum, w_l2[u])
                                                if has_l3:
                                                    z_v = z_v + T.Cast(accum, xh_l3[u]) * T.Cast(accum, w_l3[u])
                                                if has_l4:
                                                    z_v = z_v + T.Cast(accum, xh_l4[u]) * T.Cast(accum, w_l4[u])
                                                if has_l5:
                                                    z_v = z_v + T.Cast(accum, xh_l5[u]) * T.Cast(accum, w_l5[u])
                                                if has_l6:
                                                    z_v = z_v + T.Cast(accum, xh_l6[u]) * T.Cast(accum, w_l6[u])
                                                if has_l7:
                                                    z_v = z_v + T.Cast(accum, xh_l7[u]) * T.Cast(accum, w_l7[u])
                                            sig_v = 1.0 / (1.0 + T.exp2(-z_v * _LOG2E))
                                            dz_raw = dy_c_v * sig_v * (1.0 + z_v * (1.0 - sig_v))
                                        else:
                                            dz_raw = dy_c_v
                                        if has_seg:
                                            dz_v = T.if_then_else(cur_seg >= 0, dz_raw, 0.0)
                                        else:
                                            dz_v = dz_raw

                                        acc_l0[u] = acc_l0[u] + dz_v * x_c_v
                                        if has_seg:
                                            if has_l1:
                                                acc_l1[u] = acc_l1[u] + T.if_then_else(
                                                    (cur_seg >= 0) & (sh_l1 == cur_seg),
                                                    dz_v * T.Cast(accum, xh_l1[u]),
                                                    0.0,
                                                )
                                            if has_l2:
                                                acc_l2[u] = acc_l2[u] + T.if_then_else(
                                                    (cur_seg >= 0) & (sh_l2 == cur_seg),
                                                    dz_v * T.Cast(accum, xh_l2[u]),
                                                    0.0,
                                                )
                                            if has_l3:
                                                acc_l3[u] = acc_l3[u] + T.if_then_else(
                                                    (cur_seg >= 0) & (sh_l3 == cur_seg),
                                                    dz_v * T.Cast(accum, xh_l3[u]),
                                                    0.0,
                                                )
                                            if has_l4:
                                                acc_l4[u] = acc_l4[u] + T.if_then_else(
                                                    (cur_seg >= 0) & (sh_l4 == cur_seg),
                                                    dz_v * T.Cast(accum, xh_l4[u]),
                                                    0.0,
                                                )
                                            if has_l5:
                                                acc_l5[u] = acc_l5[u] + T.if_then_else(
                                                    (cur_seg >= 0) & (sh_l5 == cur_seg),
                                                    dz_v * T.Cast(accum, xh_l5[u]),
                                                    0.0,
                                                )
                                            if has_l6:
                                                acc_l6[u] = acc_l6[u] + T.if_then_else(
                                                    (cur_seg >= 0) & (sh_l6 == cur_seg),
                                                    dz_v * T.Cast(accum, xh_l6[u]),
                                                    0.0,
                                                )
                                            if has_l7:
                                                acc_l7[u] = acc_l7[u] + T.if_then_else(
                                                    (cur_seg >= 0) & (sh_l7 == cur_seg),
                                                    dz_v * T.Cast(accum, xh_l7[u]),
                                                    0.0,
                                                )
                                        else:
                                            if has_l1:
                                                acc_l1[u] = acc_l1[u] + dz_v * T.Cast(accum, xh_l1[u])
                                            if has_l2:
                                                acc_l2[u] = acc_l2[u] + dz_v * T.Cast(accum, xh_l2[u])
                                            if has_l3:
                                                acc_l3[u] = acc_l3[u] + dz_v * T.Cast(accum, xh_l3[u])
                                            if has_l4:
                                                acc_l4[u] = acc_l4[u] + dz_v * T.Cast(accum, xh_l4[u])
                                            if has_l5:
                                                acc_l5[u] = acc_l5[u] + dz_v * T.Cast(accum, xh_l5[u])
                                            if has_l6:
                                                acc_l6[u] = acc_l6[u] + dz_v * T.Cast(accum, xh_l6[u])
                                            if has_l7:
                                                acc_l7[u] = acc_l7[u] + dz_v * T.Cast(accum, xh_l7[u])
                                        if has_bias:
                                            acc_b[u] = acc_b[u] + dz_v

                                        # Shift X and dZ history forward.
                                        if has_l7:
                                            xh_l7[u] = xh_l6[u]
                                        if has_l6:
                                            xh_l6[u] = xh_l5[u]
                                        if has_l5:
                                            xh_l5[u] = xh_l4[u]
                                        if has_l4:
                                            xh_l4[u] = xh_l3[u]
                                        if has_l3:
                                            xh_l3[u] = xh_l2[u]
                                        if has_l2:
                                            xh_l2[u] = xh_l1[u]
                                        if has_l1:
                                            xh_l1[u] = x_cur_loc[u]

                                        if has_l1:
                                            if has_l2:
                                                dz_0[u] = dz_1[u]
                                            else:
                                                dz_0[u] = dz_v
                                        if has_l2:
                                            if has_l3:
                                                dz_1[u] = dz_2[u]
                                            else:
                                                dz_1[u] = dz_v
                                        if has_l3:
                                            if has_l4:
                                                dz_2[u] = dz_3[u]
                                            else:
                                                dz_2[u] = dz_v
                                        if has_l4:
                                            if has_l5:
                                                dz_3[u] = dz_4[u]
                                            else:
                                                dz_3[u] = dz_v
                                        if has_l5:
                                            if has_l6:
                                                dz_4[u] = dz_5[u]
                                            else:
                                                dz_4[u] = dz_v
                                        if has_l6:
                                            if has_l7:
                                                dz_5[u] = dz_6[u]
                                            else:
                                                dz_5[u] = dz_v
                                        if has_l7:
                                            dz_6[u] = dz_v

                                    if has_seg:
                                        if has_l7:
                                            sh_l7 = sh_l6
                                        if has_l6:
                                            sh_l6 = sh_l5
                                        if has_l5:
                                            sh_l5 = sh_l4
                                        if has_l4:
                                            sh_l4 = sh_l3
                                        if has_l3:
                                            sh_l3 = sh_l2
                                        if has_l2:
                                            sh_l2 = sh_l1
                                        if has_l1:
                                            sh_l1 = cur_seg

                                        if has_l1:
                                            if has_l2:
                                                sdz_0 = sdz_1
                                            else:
                                                sdz_0 = cur_seg
                                        if has_l2:
                                            if has_l3:
                                                sdz_1 = sdz_2
                                            else:
                                                sdz_1 = cur_seg
                                        if has_l3:
                                            if has_l4:
                                                sdz_2 = sdz_3
                                            else:
                                                sdz_2 = cur_seg
                                        if has_l4:
                                            if has_l5:
                                                sdz_3 = sdz_4
                                            else:
                                                sdz_3 = cur_seg
                                        if has_l5:
                                            if has_l6:
                                                sdz_4 = sdz_5
                                            else:
                                                sdz_4 = cur_seg
                                        if has_l6:
                                            if has_l7:
                                                sdz_5 = sdz_6
                                            else:
                                                sdz_5 = cur_seg
                                        if has_l7:
                                            sdz_6 = cur_seg

                            # Phase B (main loop): t in [s_start + MAX_LAG, s_end) emits dX[t - MAX_LAG]
                            # and accumulates dW/dB in 4-step batched loads (8 vectorized loads / iter).
                            main_len = T.max(0, s_len - MAX_LAG)
                            main_start = s_start + MAX_LAG
                            n_quads = main_len // 4
                            for q_i in T.serial(n_quads):
                                t_base = main_start + q_i * 4
                                for u in T.vectorized(VEC):
                                    x0_loc[u] = X[b, t_base, c_base + u]
                                for u in T.vectorized(VEC):
                                    dy0_loc[u] = dY[b, t_base, c_base + u]
                                for u in T.vectorized(VEC):
                                    x1_loc[u] = X[b, t_base + 1, c_base + u]
                                for u in T.vectorized(VEC):
                                    dy1_loc[u] = dY[b, t_base + 1, c_base + u]
                                for u in T.vectorized(VEC):
                                    x2_loc[u] = X[b, t_base + 2, c_base + u]
                                for u in T.vectorized(VEC):
                                    dy2_loc[u] = dY[b, t_base + 2, c_base + u]
                                for u in T.vectorized(VEC):
                                    x3_loc[u] = X[b, t_base + 3, c_base + u]
                                for u in T.vectorized(VEC):
                                    dy3_loc[u] = dY[b, t_base + 3, c_base + u]
                                if has_seg:
                                    seg0 = SegIds[b, t_base]
                                    seg1 = SegIds[b, t_base + 1]
                                    seg2 = SegIds[b, t_base + 2]
                                    seg3 = SegIds[b, t_base + 3]

                                if use_w4_quad:
                                    for u in T.unroll(VEC):
                                        if need_bias_reg:
                                            bv = b_reg[u]
                                        else:
                                            bv = 0.0
                                        w0 = w_l0[u]
                                        w1 = w_l1[u]
                                        w2 = w_l2[u]
                                        w3 = w_l3[u]
                                        xm3 = T.Cast(accum, xh_l3[u])
                                        xm2 = T.Cast(accum, xh_l2[u])
                                        xm1 = T.Cast(accum, xh_l1[u])
                                        x0v = T.Cast(accum, x0_loc[u])
                                        x1v = T.Cast(accum, x1_loc[u])
                                        x2v = T.Cast(accum, x2_loc[u])
                                        x3v = T.Cast(accum, x3_loc[u])
                                        dy0v = T.Cast(accum, dy0_loc[u])
                                        dy1v = T.Cast(accum, dy1_loc[u])
                                        dy2v = T.Cast(accum, dy2_loc[u])
                                        dy3v = T.Cast(accum, dy3_loc[u])
                                        d0 = dz_0[u]
                                        d1 = dz_1[u]
                                        d2 = dz_2[u]

                                        if use_silu:
                                            if has_seg:
                                                z0 = (
                                                    bv
                                                    + T.if_then_else(seg0 >= 0, x0v * w0, 0.0)
                                                    + T.if_then_else((seg0 >= 0) & (sh_l1 == seg0), xm1 * w1, 0.0)
                                                    + T.if_then_else((seg0 >= 0) & (sh_l2 == seg0), xm2 * w2, 0.0)
                                                    + T.if_then_else((seg0 >= 0) & (sh_l3 == seg0), xm3 * w3, 0.0)
                                                )
                                                z1 = (
                                                    bv
                                                    + T.if_then_else(seg1 >= 0, x1v * w0, 0.0)
                                                    + T.if_then_else((seg1 >= 0) & (seg0 == seg1), x0v * w1, 0.0)
                                                    + T.if_then_else((seg1 >= 0) & (sh_l1 == seg1), xm1 * w2, 0.0)
                                                    + T.if_then_else((seg1 >= 0) & (sh_l2 == seg1), xm2 * w3, 0.0)
                                                )
                                                z2 = (
                                                    bv
                                                    + T.if_then_else(seg2 >= 0, x2v * w0, 0.0)
                                                    + T.if_then_else((seg2 >= 0) & (seg1 == seg2), x1v * w1, 0.0)
                                                    + T.if_then_else((seg2 >= 0) & (seg0 == seg2), x0v * w2, 0.0)
                                                    + T.if_then_else((seg2 >= 0) & (sh_l1 == seg2), xm1 * w3, 0.0)
                                                )
                                                z3 = (
                                                    bv
                                                    + T.if_then_else(seg3 >= 0, x3v * w0, 0.0)
                                                    + T.if_then_else((seg3 >= 0) & (seg2 == seg3), x2v * w1, 0.0)
                                                    + T.if_then_else((seg3 >= 0) & (seg1 == seg3), x1v * w2, 0.0)
                                                    + T.if_then_else((seg3 >= 0) & (seg0 == seg3), x0v * w3, 0.0)
                                                )
                                            else:
                                                z0 = bv + x0v * w0 + xm1 * w1 + xm2 * w2 + xm3 * w3
                                                z1 = bv + x1v * w0 + x0v * w1 + xm1 * w2 + xm2 * w3
                                                z2 = bv + x2v * w0 + x1v * w1 + x0v * w2 + xm1 * w3
                                                z3 = bv + x3v * w0 + x2v * w1 + x1v * w2 + x0v * w3
                                            s0 = 1.0 / (1.0 + T.exp2(-z0 * _LOG2E))
                                            s1 = 1.0 / (1.0 + T.exp2(-z1 * _LOG2E))
                                            s2 = 1.0 / (1.0 + T.exp2(-z2 * _LOG2E))
                                            s3 = 1.0 / (1.0 + T.exp2(-z3 * _LOG2E))
                                            dza_raw = dy0v * s0 * (1.0 + z0 * (1.0 - s0))
                                            dzb_raw = dy1v * s1 * (1.0 + z1 * (1.0 - s1))
                                            dzc_raw = dy2v * s2 * (1.0 + z2 * (1.0 - s2))
                                            dzd_raw = dy3v * s3 * (1.0 + z3 * (1.0 - s3))
                                        else:
                                            dza_raw = dy0v
                                            dzb_raw = dy1v
                                            dzc_raw = dy2v
                                            dzd_raw = dy3v

                                        if has_seg:
                                            dza = T.if_then_else(seg0 >= 0, dza_raw, 0.0)
                                            dzb = T.if_then_else(seg1 >= 0, dzb_raw, 0.0)
                                            dzc = T.if_then_else(seg2 >= 0, dzc_raw, 0.0)
                                            dzd = T.if_then_else(seg3 >= 0, dzd_raw, 0.0)
                                        else:
                                            dza = dza_raw
                                            dzb = dzb_raw
                                            dzc = dzc_raw
                                            dzd = dzd_raw

                                        acc_l0[u] = acc_l0[u] + dza * x0v + dzb * x1v + dzc * x2v + dzd * x3v
                                        if has_seg:
                                            acc_l1[u] = (
                                                acc_l1[u]
                                                + T.if_then_else((seg0 >= 0) & (sh_l1 == seg0), dza * xm1, 0.0)
                                                + T.if_then_else((seg1 >= 0) & (seg0 == seg1), dzb * x0v, 0.0)
                                                + T.if_then_else((seg2 >= 0) & (seg1 == seg2), dzc * x1v, 0.0)
                                                + T.if_then_else((seg3 >= 0) & (seg2 == seg3), dzd * x2v, 0.0)
                                            )
                                            acc_l2[u] = (
                                                acc_l2[u]
                                                + T.if_then_else((seg0 >= 0) & (sh_l2 == seg0), dza * xm2, 0.0)
                                                + T.if_then_else((seg1 >= 0) & (sh_l1 == seg1), dzb * xm1, 0.0)
                                                + T.if_then_else((seg2 >= 0) & (seg0 == seg2), dzc * x0v, 0.0)
                                                + T.if_then_else((seg3 >= 0) & (seg1 == seg3), dzd * x1v, 0.0)
                                            )
                                            acc_l3[u] = (
                                                acc_l3[u]
                                                + T.if_then_else((seg0 >= 0) & (sh_l3 == seg0), dza * xm3, 0.0)
                                                + T.if_then_else((seg1 >= 0) & (sh_l2 == seg1), dzb * xm2, 0.0)
                                                + T.if_then_else((seg2 >= 0) & (sh_l1 == seg2), dzc * xm1, 0.0)
                                                + T.if_then_else((seg3 >= 0) & (seg0 == seg3), dzd * x0v, 0.0)
                                            )
                                        else:
                                            acc_l1[u] = acc_l1[u] + dza * xm1 + dzb * x0v + dzc * x1v + dzd * x2v
                                            acc_l2[u] = acc_l2[u] + dza * xm2 + dzb * xm1 + dzc * x0v + dzd * x1v
                                            acc_l3[u] = acc_l3[u] + dza * xm3 + dzb * xm2 + dzc * xm1 + dzd * x0v
                                        if has_bias:
                                            acc_b[u] = acc_b[u] + dza + dzb + dzc + dzd

                                        if has_seg:
                                            dx0v = (
                                                d0 * w0
                                                + T.if_then_else((sdz_0 >= 0) & (sdz_1 == sdz_0), d1 * w1, 0.0)
                                                + T.if_then_else((sdz_0 >= 0) & (sdz_2 == sdz_0), d2 * w2, 0.0)
                                                + T.if_then_else((sdz_0 >= 0) & (seg0 == sdz_0), dza * w3, 0.0)
                                            )
                                            dx1v = (
                                                d1 * w0
                                                + T.if_then_else((sdz_1 >= 0) & (sdz_2 == sdz_1), d2 * w1, 0.0)
                                                + T.if_then_else((sdz_1 >= 0) & (seg0 == sdz_1), dza * w2, 0.0)
                                                + T.if_then_else((sdz_1 >= 0) & (seg1 == sdz_1), dzb * w3, 0.0)
                                            )
                                            dx2v = (
                                                d2 * w0
                                                + T.if_then_else((sdz_2 >= 0) & (seg0 == sdz_2), dza * w1, 0.0)
                                                + T.if_then_else((sdz_2 >= 0) & (seg1 == sdz_2), dzb * w2, 0.0)
                                                + T.if_then_else((sdz_2 >= 0) & (seg2 == sdz_2), dzc * w3, 0.0)
                                            )
                                            dx3v = (
                                                dza * w0
                                                + T.if_then_else((seg0 >= 0) & (seg1 == seg0), dzb * w1, 0.0)
                                                + T.if_then_else((seg0 >= 0) & (seg2 == seg0), dzc * w2, 0.0)
                                                + T.if_then_else((seg0 >= 0) & (seg3 == seg0), dzd * w3, 0.0)
                                            )
                                        else:
                                            dx0v = d0 * w0 + d1 * w1 + d2 * w2 + dza * w3
                                            dx1v = d1 * w0 + d2 * w1 + dza * w2 + dzb * w3
                                            dx2v = d2 * w0 + dza * w1 + dzb * w2 + dzc * w3
                                            dx3v = dza * w0 + dzb * w1 + dzc * w2 + dzd * w3

                                        dx_loc[u] = T.Cast(x_ts, dx0v)
                                        dx1_loc[u] = T.Cast(x_ts, dx1v)
                                        dx2_loc[u] = T.Cast(x_ts, dx2v)
                                        dx3_loc[u] = T.Cast(x_ts, dx3v)

                                        xh_l3[u] = x1_loc[u]
                                        xh_l2[u] = x2_loc[u]
                                        xh_l1[u] = x3_loc[u]
                                        dz_0[u] = dzb
                                        dz_1[u] = dzc
                                        dz_2[u] = dzd

                                    if has_seg:
                                        sh_l3 = seg1
                                        sh_l2 = seg2
                                        sh_l1 = seg3
                                        sdz_0 = seg1
                                        sdz_1 = seg2
                                        sdz_2 = seg3

                                    for u in T.vectorized(VEC):
                                        dX[b, t_base - 3, c_base + u] = dx_loc[u]
                                    for u in T.vectorized(VEC):
                                        dX[b, t_base - 2, c_base + u] = dx1_loc[u]
                                    for u in T.vectorized(VEC):
                                        dX[b, t_base - 1, c_base + u] = dx2_loc[u]
                                    for u in T.vectorized(VEC):
                                        dX[b, t_base, c_base + u] = dx3_loc[u]
                                else:
                                    for q_step in T.unroll(4):
                                        if q_step == 0:
                                            for u in T.unroll(VEC):
                                                x_cur_loc[u] = x0_loc[u]
                                                dy_cur_loc[u] = dy0_loc[u]
                                            if has_seg:
                                                cur_seg = seg0
                                        if q_step == 1:
                                            for u in T.unroll(VEC):
                                                x_cur_loc[u] = x1_loc[u]
                                                dy_cur_loc[u] = dy1_loc[u]
                                            if has_seg:
                                                cur_seg = seg1
                                        if q_step == 2:
                                            for u in T.unroll(VEC):
                                                x_cur_loc[u] = x2_loc[u]
                                                dy_cur_loc[u] = dy2_loc[u]
                                            if has_seg:
                                                cur_seg = seg2
                                        if q_step == 3:
                                            for u in T.unroll(VEC):
                                                x_cur_loc[u] = x3_loc[u]
                                                dy_cur_loc[u] = dy3_loc[u]
                                            if has_seg:
                                                cur_seg = seg3

                                        for u in T.unroll(VEC):
                                            x_c_v = T.Cast(accum, x_cur_loc[u])
                                            dy_c_v = T.Cast(accum, dy_cur_loc[u])
                                            if use_silu:
                                                if need_bias_reg:
                                                    z_v = T.Cast(accum, b_reg[u])
                                                else:
                                                    z_v = 0.0
                                                if has_seg:
                                                    z_v = z_v + T.if_then_else(
                                                        cur_seg >= 0, x_c_v * T.Cast(accum, w_l0[u]), 0.0
                                                    )
                                                    if has_l1:
                                                        z_v = z_v + T.if_then_else(
                                                            (cur_seg >= 0) & (sh_l1 == cur_seg),
                                                            T.Cast(accum, xh_l1[u]) * T.Cast(accum, w_l1[u]),
                                                            0.0,
                                                        )
                                                    if has_l2:
                                                        z_v = z_v + T.if_then_else(
                                                            (cur_seg >= 0) & (sh_l2 == cur_seg),
                                                            T.Cast(accum, xh_l2[u]) * T.Cast(accum, w_l2[u]),
                                                            0.0,
                                                        )
                                                    if has_l3:
                                                        z_v = z_v + T.if_then_else(
                                                            (cur_seg >= 0) & (sh_l3 == cur_seg),
                                                            T.Cast(accum, xh_l3[u]) * T.Cast(accum, w_l3[u]),
                                                            0.0,
                                                        )
                                                    if has_l4:
                                                        z_v = z_v + T.if_then_else(
                                                            (cur_seg >= 0) & (sh_l4 == cur_seg),
                                                            T.Cast(accum, xh_l4[u]) * T.Cast(accum, w_l4[u]),
                                                            0.0,
                                                        )
                                                    if has_l5:
                                                        z_v = z_v + T.if_then_else(
                                                            (cur_seg >= 0) & (sh_l5 == cur_seg),
                                                            T.Cast(accum, xh_l5[u]) * T.Cast(accum, w_l5[u]),
                                                            0.0,
                                                        )
                                                    if has_l6:
                                                        z_v = z_v + T.if_then_else(
                                                            (cur_seg >= 0) & (sh_l6 == cur_seg),
                                                            T.Cast(accum, xh_l6[u]) * T.Cast(accum, w_l6[u]),
                                                            0.0,
                                                        )
                                                    if has_l7:
                                                        z_v = z_v + T.if_then_else(
                                                            (cur_seg >= 0) & (sh_l7 == cur_seg),
                                                            T.Cast(accum, xh_l7[u]) * T.Cast(accum, w_l7[u]),
                                                            0.0,
                                                        )
                                                else:
                                                    z_v = z_v + x_c_v * T.Cast(accum, w_l0[u])
                                                    if has_l1:
                                                        z_v = z_v + T.Cast(accum, xh_l1[u]) * T.Cast(accum, w_l1[u])
                                                    if has_l2:
                                                        z_v = z_v + T.Cast(accum, xh_l2[u]) * T.Cast(accum, w_l2[u])
                                                    if has_l3:
                                                        z_v = z_v + T.Cast(accum, xh_l3[u]) * T.Cast(accum, w_l3[u])
                                                    if has_l4:
                                                        z_v = z_v + T.Cast(accum, xh_l4[u]) * T.Cast(accum, w_l4[u])
                                                    if has_l5:
                                                        z_v = z_v + T.Cast(accum, xh_l5[u]) * T.Cast(accum, w_l5[u])
                                                    if has_l6:
                                                        z_v = z_v + T.Cast(accum, xh_l6[u]) * T.Cast(accum, w_l6[u])
                                                    if has_l7:
                                                        z_v = z_v + T.Cast(accum, xh_l7[u]) * T.Cast(accum, w_l7[u])
                                                sig_v = 1.0 / (1.0 + T.exp2(-z_v * _LOG2E))
                                                dz_raw = dy_c_v * sig_v * (1.0 + z_v * (1.0 - sig_v))
                                            else:
                                                dz_raw = dy_c_v
                                            if has_seg:
                                                dz_v = T.if_then_else(cur_seg >= 0, dz_raw, 0.0)
                                            else:
                                                dz_v = dz_raw

                                            acc_l0[u] = acc_l0[u] + dz_v * x_c_v
                                            if has_seg:
                                                if has_l1:
                                                    acc_l1[u] = acc_l1[u] + T.if_then_else(
                                                        (cur_seg >= 0) & (sh_l1 == cur_seg),
                                                        dz_v * T.Cast(accum, xh_l1[u]),
                                                        0.0,
                                                    )
                                                if has_l2:
                                                    acc_l2[u] = acc_l2[u] + T.if_then_else(
                                                        (cur_seg >= 0) & (sh_l2 == cur_seg),
                                                        dz_v * T.Cast(accum, xh_l2[u]),
                                                        0.0,
                                                    )
                                                if has_l3:
                                                    acc_l3[u] = acc_l3[u] + T.if_then_else(
                                                        (cur_seg >= 0) & (sh_l3 == cur_seg),
                                                        dz_v * T.Cast(accum, xh_l3[u]),
                                                        0.0,
                                                    )
                                                if has_l4:
                                                    acc_l4[u] = acc_l4[u] + T.if_then_else(
                                                        (cur_seg >= 0) & (sh_l4 == cur_seg),
                                                        dz_v * T.Cast(accum, xh_l4[u]),
                                                        0.0,
                                                    )
                                                if has_l5:
                                                    acc_l5[u] = acc_l5[u] + T.if_then_else(
                                                        (cur_seg >= 0) & (sh_l5 == cur_seg),
                                                        dz_v * T.Cast(accum, xh_l5[u]),
                                                        0.0,
                                                    )
                                                if has_l6:
                                                    acc_l6[u] = acc_l6[u] + T.if_then_else(
                                                        (cur_seg >= 0) & (sh_l6 == cur_seg),
                                                        dz_v * T.Cast(accum, xh_l6[u]),
                                                        0.0,
                                                    )
                                                if has_l7:
                                                    acc_l7[u] = acc_l7[u] + T.if_then_else(
                                                        (cur_seg >= 0) & (sh_l7 == cur_seg),
                                                        dz_v * T.Cast(accum, xh_l7[u]),
                                                        0.0,
                                                    )
                                            else:
                                                if has_l1:
                                                    acc_l1[u] = acc_l1[u] + dz_v * T.Cast(accum, xh_l1[u])
                                                if has_l2:
                                                    acc_l2[u] = acc_l2[u] + dz_v * T.Cast(accum, xh_l2[u])
                                                if has_l3:
                                                    acc_l3[u] = acc_l3[u] + dz_v * T.Cast(accum, xh_l3[u])
                                                if has_l4:
                                                    acc_l4[u] = acc_l4[u] + dz_v * T.Cast(accum, xh_l4[u])
                                                if has_l5:
                                                    acc_l5[u] = acc_l5[u] + dz_v * T.Cast(accum, xh_l5[u])
                                                if has_l6:
                                                    acc_l6[u] = acc_l6[u] + dz_v * T.Cast(accum, xh_l6[u])
                                                if has_l7:
                                                    acc_l7[u] = acc_l7[u] + dz_v * T.Cast(accum, xh_l7[u])
                                            if has_bias:
                                                acc_b[u] = acc_b[u] + dz_v

                                            # Emit dX[t - MAX_LAG] from (dz_0 .. dz_{MAX_LAG-1}, dz_v).
                                            if not has_l1:
                                                dx_v = dz_v * T.Cast(accum, w_l0[u])
                                            else:
                                                dx_v = dz_0[u] * T.Cast(accum, w_l0[u])
                                                if has_seg:
                                                    if has_l2:
                                                        dx_v = dx_v + T.if_then_else(
                                                            (sdz_0 >= 0) & (sdz_1 == sdz_0),
                                                            dz_1[u] * T.Cast(accum, w_l1[u]),
                                                            0.0,
                                                        )
                                                    if has_l3:
                                                        dx_v = dx_v + T.if_then_else(
                                                            (sdz_0 >= 0) & (sdz_2 == sdz_0),
                                                            dz_2[u] * T.Cast(accum, w_l2[u]),
                                                            0.0,
                                                        )
                                                    if has_l4:
                                                        dx_v = dx_v + T.if_then_else(
                                                            (sdz_0 >= 0) & (sdz_3 == sdz_0),
                                                            dz_3[u] * T.Cast(accum, w_l3[u]),
                                                            0.0,
                                                        )
                                                    if has_l5:
                                                        dx_v = dx_v + T.if_then_else(
                                                            (sdz_0 >= 0) & (sdz_4 == sdz_0),
                                                            dz_4[u] * T.Cast(accum, w_l4[u]),
                                                            0.0,
                                                        )
                                                    if has_l6:
                                                        dx_v = dx_v + T.if_then_else(
                                                            (sdz_0 >= 0) & (sdz_5 == sdz_0),
                                                            dz_5[u] * T.Cast(accum, w_l5[u]),
                                                            0.0,
                                                        )
                                                    if has_l7:
                                                        dx_v = dx_v + T.if_then_else(
                                                            (sdz_0 >= 0) & (sdz_6 == sdz_0),
                                                            dz_6[u] * T.Cast(accum, w_l6[u]),
                                                            0.0,
                                                        )
                                                    if W == 2:
                                                        dx_v = dx_v + T.if_then_else(
                                                            (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                            dz_v * T.Cast(accum, w_l1[u]),
                                                            0.0,
                                                        )
                                                    if W == 3:
                                                        dx_v = dx_v + T.if_then_else(
                                                            (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                            dz_v * T.Cast(accum, w_l2[u]),
                                                            0.0,
                                                        )
                                                    if W == 4:
                                                        dx_v = dx_v + T.if_then_else(
                                                            (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                            dz_v * T.Cast(accum, w_l3[u]),
                                                            0.0,
                                                        )
                                                    if W == 5:
                                                        dx_v = dx_v + T.if_then_else(
                                                            (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                            dz_v * T.Cast(accum, w_l4[u]),
                                                            0.0,
                                                        )
                                                    if W == 6:
                                                        dx_v = dx_v + T.if_then_else(
                                                            (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                            dz_v * T.Cast(accum, w_l5[u]),
                                                            0.0,
                                                        )
                                                    if W == 7:
                                                        dx_v = dx_v + T.if_then_else(
                                                            (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                            dz_v * T.Cast(accum, w_l6[u]),
                                                            0.0,
                                                        )
                                                    if W == 8:
                                                        dx_v = dx_v + T.if_then_else(
                                                            (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                            dz_v * T.Cast(accum, w_l7[u]),
                                                            0.0,
                                                        )
                                                else:
                                                    if has_l2:
                                                        dx_v = dx_v + dz_1[u] * T.Cast(accum, w_l1[u])
                                                    if has_l3:
                                                        dx_v = dx_v + dz_2[u] * T.Cast(accum, w_l2[u])
                                                    if has_l4:
                                                        dx_v = dx_v + dz_3[u] * T.Cast(accum, w_l3[u])
                                                    if has_l5:
                                                        dx_v = dx_v + dz_4[u] * T.Cast(accum, w_l4[u])
                                                    if has_l6:
                                                        dx_v = dx_v + dz_5[u] * T.Cast(accum, w_l5[u])
                                                    if has_l7:
                                                        dx_v = dx_v + dz_6[u] * T.Cast(accum, w_l6[u])
                                                    if W == 2:
                                                        dx_v = dx_v + dz_v * T.Cast(accum, w_l1[u])
                                                    if W == 3:
                                                        dx_v = dx_v + dz_v * T.Cast(accum, w_l2[u])
                                                    if W == 4:
                                                        dx_v = dx_v + dz_v * T.Cast(accum, w_l3[u])
                                                    if W == 5:
                                                        dx_v = dx_v + dz_v * T.Cast(accum, w_l4[u])
                                                    if W == 6:
                                                        dx_v = dx_v + dz_v * T.Cast(accum, w_l5[u])
                                                    if W == 7:
                                                        dx_v = dx_v + dz_v * T.Cast(accum, w_l6[u])
                                                    if W == 8:
                                                        dx_v = dx_v + dz_v * T.Cast(accum, w_l7[u])

                                            dx_loc[u] = T.Cast(x_ts, dx_v)

                                            # Shift X and dZ history forward.
                                            if has_l7:
                                                xh_l7[u] = xh_l6[u]
                                            if has_l6:
                                                xh_l6[u] = xh_l5[u]
                                            if has_l5:
                                                xh_l5[u] = xh_l4[u]
                                            if has_l4:
                                                xh_l4[u] = xh_l3[u]
                                            if has_l3:
                                                xh_l3[u] = xh_l2[u]
                                            if has_l2:
                                                xh_l2[u] = xh_l1[u]
                                            if has_l1:
                                                xh_l1[u] = x_cur_loc[u]

                                            if has_l1:
                                                if has_l2:
                                                    dz_0[u] = dz_1[u]
                                                else:
                                                    dz_0[u] = dz_v
                                            if has_l2:
                                                if has_l3:
                                                    dz_1[u] = dz_2[u]
                                                else:
                                                    dz_1[u] = dz_v
                                            if has_l3:
                                                if has_l4:
                                                    dz_2[u] = dz_3[u]
                                                else:
                                                    dz_2[u] = dz_v
                                            if has_l4:
                                                if has_l5:
                                                    dz_3[u] = dz_4[u]
                                                else:
                                                    dz_3[u] = dz_v
                                            if has_l5:
                                                if has_l6:
                                                    dz_4[u] = dz_5[u]
                                                else:
                                                    dz_4[u] = dz_v
                                            if has_l6:
                                                if has_l7:
                                                    dz_5[u] = dz_6[u]
                                                else:
                                                    dz_5[u] = dz_v
                                            if has_l7:
                                                dz_6[u] = dz_v

                                        if has_seg:
                                            if has_l7:
                                                sh_l7 = sh_l6
                                            if has_l6:
                                                sh_l6 = sh_l5
                                            if has_l5:
                                                sh_l5 = sh_l4
                                            if has_l4:
                                                sh_l4 = sh_l3
                                            if has_l3:
                                                sh_l3 = sh_l2
                                            if has_l2:
                                                sh_l2 = sh_l1
                                            if has_l1:
                                                sh_l1 = cur_seg

                                            if has_l1:
                                                if has_l2:
                                                    sdz_0 = sdz_1
                                                else:
                                                    sdz_0 = cur_seg
                                            if has_l2:
                                                if has_l3:
                                                    sdz_1 = sdz_2
                                                else:
                                                    sdz_1 = cur_seg
                                            if has_l3:
                                                if has_l4:
                                                    sdz_2 = sdz_3
                                                else:
                                                    sdz_2 = cur_seg
                                            if has_l4:
                                                if has_l5:
                                                    sdz_3 = sdz_4
                                                else:
                                                    sdz_3 = cur_seg
                                            if has_l5:
                                                if has_l6:
                                                    sdz_4 = sdz_5
                                                else:
                                                    sdz_4 = cur_seg
                                            if has_l6:
                                                if has_l7:
                                                    sdz_5 = sdz_6
                                                else:
                                                    sdz_5 = cur_seg
                                            if has_l7:
                                                sdz_6 = cur_seg

                                        for u in T.vectorized(VEC):
                                            dX[b, t_base + q_step - MAX_LAG, c_base + u] = dx_loc[u]

                            rem_start = main_start + n_quads * 4
                            rem_len = main_len - n_quads * 4
                            for r_i in T.serial(rem_len):
                                t_r = rem_start + r_i
                                for u in T.vectorized(VEC):
                                    x_cur_loc[u] = X[b, t_r, c_base + u]
                                for u in T.vectorized(VEC):
                                    dy_cur_loc[u] = dY[b, t_r, c_base + u]
                                if has_seg:
                                    cur_seg = SegIds[b, t_r]

                                for u in T.unroll(VEC):
                                    x_c_v = T.Cast(accum, x_cur_loc[u])
                                    dy_c_v = T.Cast(accum, dy_cur_loc[u])
                                    if use_silu:
                                        if need_bias_reg:
                                            z_v = T.Cast(accum, b_reg[u])
                                        else:
                                            z_v = 0.0
                                        if has_seg:
                                            z_v = z_v + T.if_then_else(cur_seg >= 0, x_c_v * T.Cast(accum, w_l0[u]), 0.0)
                                            if has_l1:
                                                z_v = z_v + T.if_then_else(
                                                    (cur_seg >= 0) & (sh_l1 == cur_seg),
                                                    T.Cast(accum, xh_l1[u]) * T.Cast(accum, w_l1[u]),
                                                    0.0,
                                                )
                                            if has_l2:
                                                z_v = z_v + T.if_then_else(
                                                    (cur_seg >= 0) & (sh_l2 == cur_seg),
                                                    T.Cast(accum, xh_l2[u]) * T.Cast(accum, w_l2[u]),
                                                    0.0,
                                                )
                                            if has_l3:
                                                z_v = z_v + T.if_then_else(
                                                    (cur_seg >= 0) & (sh_l3 == cur_seg),
                                                    T.Cast(accum, xh_l3[u]) * T.Cast(accum, w_l3[u]),
                                                    0.0,
                                                )
                                            if has_l4:
                                                z_v = z_v + T.if_then_else(
                                                    (cur_seg >= 0) & (sh_l4 == cur_seg),
                                                    T.Cast(accum, xh_l4[u]) * T.Cast(accum, w_l4[u]),
                                                    0.0,
                                                )
                                            if has_l5:
                                                z_v = z_v + T.if_then_else(
                                                    (cur_seg >= 0) & (sh_l5 == cur_seg),
                                                    T.Cast(accum, xh_l5[u]) * T.Cast(accum, w_l5[u]),
                                                    0.0,
                                                )
                                            if has_l6:
                                                z_v = z_v + T.if_then_else(
                                                    (cur_seg >= 0) & (sh_l6 == cur_seg),
                                                    T.Cast(accum, xh_l6[u]) * T.Cast(accum, w_l6[u]),
                                                    0.0,
                                                )
                                            if has_l7:
                                                z_v = z_v + T.if_then_else(
                                                    (cur_seg >= 0) & (sh_l7 == cur_seg),
                                                    T.Cast(accum, xh_l7[u]) * T.Cast(accum, w_l7[u]),
                                                    0.0,
                                                )
                                        else:
                                            z_v = z_v + x_c_v * T.Cast(accum, w_l0[u])
                                            if has_l1:
                                                z_v = z_v + T.Cast(accum, xh_l1[u]) * T.Cast(accum, w_l1[u])
                                            if has_l2:
                                                z_v = z_v + T.Cast(accum, xh_l2[u]) * T.Cast(accum, w_l2[u])
                                            if has_l3:
                                                z_v = z_v + T.Cast(accum, xh_l3[u]) * T.Cast(accum, w_l3[u])
                                            if has_l4:
                                                z_v = z_v + T.Cast(accum, xh_l4[u]) * T.Cast(accum, w_l4[u])
                                            if has_l5:
                                                z_v = z_v + T.Cast(accum, xh_l5[u]) * T.Cast(accum, w_l5[u])
                                            if has_l6:
                                                z_v = z_v + T.Cast(accum, xh_l6[u]) * T.Cast(accum, w_l6[u])
                                            if has_l7:
                                                z_v = z_v + T.Cast(accum, xh_l7[u]) * T.Cast(accum, w_l7[u])
                                        sig_v = 1.0 / (1.0 + T.exp2(-z_v * _LOG2E))
                                        dz_raw = dy_c_v * sig_v * (1.0 + z_v * (1.0 - sig_v))
                                    else:
                                        dz_raw = dy_c_v
                                    if has_seg:
                                        dz_v = T.if_then_else(cur_seg >= 0, dz_raw, 0.0)
                                    else:
                                        dz_v = dz_raw

                                    acc_l0[u] = acc_l0[u] + dz_v * x_c_v
                                    if has_seg:
                                        if has_l1:
                                            acc_l1[u] = acc_l1[u] + T.if_then_else(
                                                (cur_seg >= 0) & (sh_l1 == cur_seg),
                                                dz_v * T.Cast(accum, xh_l1[u]),
                                                0.0,
                                            )
                                        if has_l2:
                                            acc_l2[u] = acc_l2[u] + T.if_then_else(
                                                (cur_seg >= 0) & (sh_l2 == cur_seg),
                                                dz_v * T.Cast(accum, xh_l2[u]),
                                                0.0,
                                            )
                                        if has_l3:
                                            acc_l3[u] = acc_l3[u] + T.if_then_else(
                                                (cur_seg >= 0) & (sh_l3 == cur_seg),
                                                dz_v * T.Cast(accum, xh_l3[u]),
                                                0.0,
                                            )
                                        if has_l4:
                                            acc_l4[u] = acc_l4[u] + T.if_then_else(
                                                (cur_seg >= 0) & (sh_l4 == cur_seg),
                                                dz_v * T.Cast(accum, xh_l4[u]),
                                                0.0,
                                            )
                                        if has_l5:
                                            acc_l5[u] = acc_l5[u] + T.if_then_else(
                                                (cur_seg >= 0) & (sh_l5 == cur_seg),
                                                dz_v * T.Cast(accum, xh_l5[u]),
                                                0.0,
                                            )
                                        if has_l6:
                                            acc_l6[u] = acc_l6[u] + T.if_then_else(
                                                (cur_seg >= 0) & (sh_l6 == cur_seg),
                                                dz_v * T.Cast(accum, xh_l6[u]),
                                                0.0,
                                            )
                                        if has_l7:
                                            acc_l7[u] = acc_l7[u] + T.if_then_else(
                                                (cur_seg >= 0) & (sh_l7 == cur_seg),
                                                dz_v * T.Cast(accum, xh_l7[u]),
                                                0.0,
                                            )
                                    else:
                                        if has_l1:
                                            acc_l1[u] = acc_l1[u] + dz_v * T.Cast(accum, xh_l1[u])
                                        if has_l2:
                                            acc_l2[u] = acc_l2[u] + dz_v * T.Cast(accum, xh_l2[u])
                                        if has_l3:
                                            acc_l3[u] = acc_l3[u] + dz_v * T.Cast(accum, xh_l3[u])
                                        if has_l4:
                                            acc_l4[u] = acc_l4[u] + dz_v * T.Cast(accum, xh_l4[u])
                                        if has_l5:
                                            acc_l5[u] = acc_l5[u] + dz_v * T.Cast(accum, xh_l5[u])
                                        if has_l6:
                                            acc_l6[u] = acc_l6[u] + dz_v * T.Cast(accum, xh_l6[u])
                                        if has_l7:
                                            acc_l7[u] = acc_l7[u] + dz_v * T.Cast(accum, xh_l7[u])
                                    if has_bias:
                                        acc_b[u] = acc_b[u] + dz_v

                                    if not has_l1:
                                        dx_v = dz_v * T.Cast(accum, w_l0[u])
                                    else:
                                        dx_v = dz_0[u] * T.Cast(accum, w_l0[u])
                                        if has_seg:
                                            if has_l2:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (sdz_1 == sdz_0),
                                                    dz_1[u] * T.Cast(accum, w_l1[u]),
                                                    0.0,
                                                )
                                            if has_l3:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (sdz_2 == sdz_0),
                                                    dz_2[u] * T.Cast(accum, w_l2[u]),
                                                    0.0,
                                                )
                                            if has_l4:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (sdz_3 == sdz_0),
                                                    dz_3[u] * T.Cast(accum, w_l3[u]),
                                                    0.0,
                                                )
                                            if has_l5:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (sdz_4 == sdz_0),
                                                    dz_4[u] * T.Cast(accum, w_l4[u]),
                                                    0.0,
                                                )
                                            if has_l6:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (sdz_5 == sdz_0),
                                                    dz_5[u] * T.Cast(accum, w_l5[u]),
                                                    0.0,
                                                )
                                            if has_l7:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (sdz_6 == sdz_0),
                                                    dz_6[u] * T.Cast(accum, w_l6[u]),
                                                    0.0,
                                                )
                                            if W == 2:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                    dz_v * T.Cast(accum, w_l1[u]),
                                                    0.0,
                                                )
                                            if W == 3:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                    dz_v * T.Cast(accum, w_l2[u]),
                                                    0.0,
                                                )
                                            if W == 4:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                    dz_v * T.Cast(accum, w_l3[u]),
                                                    0.0,
                                                )
                                            if W == 5:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                    dz_v * T.Cast(accum, w_l4[u]),
                                                    0.0,
                                                )
                                            if W == 6:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                    dz_v * T.Cast(accum, w_l5[u]),
                                                    0.0,
                                                )
                                            if W == 7:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                    dz_v * T.Cast(accum, w_l6[u]),
                                                    0.0,
                                                )
                                            if W == 8:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                    dz_v * T.Cast(accum, w_l7[u]),
                                                    0.0,
                                                )
                                        else:
                                            if has_l2:
                                                dx_v = dx_v + dz_1[u] * T.Cast(accum, w_l1[u])
                                            if has_l3:
                                                dx_v = dx_v + dz_2[u] * T.Cast(accum, w_l2[u])
                                            if has_l4:
                                                dx_v = dx_v + dz_3[u] * T.Cast(accum, w_l3[u])
                                            if has_l5:
                                                dx_v = dx_v + dz_4[u] * T.Cast(accum, w_l4[u])
                                            if has_l6:
                                                dx_v = dx_v + dz_5[u] * T.Cast(accum, w_l5[u])
                                            if has_l7:
                                                dx_v = dx_v + dz_6[u] * T.Cast(accum, w_l6[u])
                                            if W == 2:
                                                dx_v = dx_v + dz_v * T.Cast(accum, w_l1[u])
                                            if W == 3:
                                                dx_v = dx_v + dz_v * T.Cast(accum, w_l2[u])
                                            if W == 4:
                                                dx_v = dx_v + dz_v * T.Cast(accum, w_l3[u])
                                            if W == 5:
                                                dx_v = dx_v + dz_v * T.Cast(accum, w_l4[u])
                                            if W == 6:
                                                dx_v = dx_v + dz_v * T.Cast(accum, w_l5[u])
                                            if W == 7:
                                                dx_v = dx_v + dz_v * T.Cast(accum, w_l6[u])
                                            if W == 8:
                                                dx_v = dx_v + dz_v * T.Cast(accum, w_l7[u])

                                    dx_loc[u] = T.Cast(x_ts, dx_v)

                                    if has_l7:
                                        xh_l7[u] = xh_l6[u]
                                    if has_l6:
                                        xh_l6[u] = xh_l5[u]
                                    if has_l5:
                                        xh_l5[u] = xh_l4[u]
                                    if has_l4:
                                        xh_l4[u] = xh_l3[u]
                                    if has_l3:
                                        xh_l3[u] = xh_l2[u]
                                    if has_l2:
                                        xh_l2[u] = xh_l1[u]
                                    if has_l1:
                                        xh_l1[u] = x_cur_loc[u]

                                    if has_l1:
                                        if has_l2:
                                            dz_0[u] = dz_1[u]
                                        else:
                                            dz_0[u] = dz_v
                                    if has_l2:
                                        if has_l3:
                                            dz_1[u] = dz_2[u]
                                        else:
                                            dz_1[u] = dz_v
                                    if has_l3:
                                        if has_l4:
                                            dz_2[u] = dz_3[u]
                                        else:
                                            dz_2[u] = dz_v
                                    if has_l4:
                                        if has_l5:
                                            dz_3[u] = dz_4[u]
                                        else:
                                            dz_3[u] = dz_v
                                    if has_l5:
                                        if has_l6:
                                            dz_4[u] = dz_5[u]
                                        else:
                                            dz_4[u] = dz_v
                                    if has_l6:
                                        if has_l7:
                                            dz_5[u] = dz_6[u]
                                        else:
                                            dz_5[u] = dz_v
                                    if has_l7:
                                        dz_6[u] = dz_v

                                if has_seg:
                                    if has_l7:
                                        sh_l7 = sh_l6
                                    if has_l6:
                                        sh_l6 = sh_l5
                                    if has_l5:
                                        sh_l5 = sh_l4
                                    if has_l4:
                                        sh_l4 = sh_l3
                                    if has_l3:
                                        sh_l3 = sh_l2
                                    if has_l2:
                                        sh_l2 = sh_l1
                                    if has_l1:
                                        sh_l1 = cur_seg

                                    if has_l1:
                                        if has_l2:
                                            sdz_0 = sdz_1
                                        else:
                                            sdz_0 = cur_seg
                                    if has_l2:
                                        if has_l3:
                                            sdz_1 = sdz_2
                                        else:
                                            sdz_1 = cur_seg
                                    if has_l3:
                                        if has_l4:
                                            sdz_2 = sdz_3
                                        else:
                                            sdz_2 = cur_seg
                                    if has_l4:
                                        if has_l5:
                                            sdz_3 = sdz_4
                                        else:
                                            sdz_3 = cur_seg
                                    if has_l5:
                                        if has_l6:
                                            sdz_4 = sdz_5
                                        else:
                                            sdz_4 = cur_seg
                                    if has_l6:
                                        if has_l7:
                                            sdz_5 = sdz_6
                                        else:
                                            sdz_5 = cur_seg
                                    if has_l7:
                                        sdz_6 = cur_seg

                                for u in T.vectorized(VEC):
                                    dX[b, t_r - MAX_LAG, c_base + u] = dx_loc[u]

                            # Phase C (epilogue): MAX_LAG trailing steps flush remaining dX in [s_start, s_end)
                            # without accumulating dW/dB for t >= s_end.
                            if MAX_LAG > 0:
                                for e_i in T.serial(MAX_LAG):
                                    t_e = s_end + e_i
                                    u_out = t_e - MAX_LAG
                                    with T.If(t_e < S):
                                        with T.Then():
                                            for u in T.vectorized(VEC):
                                                x_cur_loc[u] = X[b, t_e, c_base + u]
                                            for u in T.vectorized(VEC):
                                                dy_cur_loc[u] = dY[b, t_e, c_base + u]
                                            if has_seg:
                                                cur_seg = SegIds[b, t_e]
                                        with T.Else():
                                            for u in T.unroll(VEC):
                                                x_cur_loc[u] = T.Cast(x_ts, 0.0)
                                                dy_cur_loc[u] = T.Cast(dy_ts, 0.0)
                                            if has_seg:
                                                cur_seg = -2

                                    for u in T.unroll(VEC):
                                        if t_e < S:
                                            x_c_v = T.Cast(accum, x_cur_loc[u])
                                            dy_c_v = T.Cast(accum, dy_cur_loc[u])
                                            if use_silu:
                                                if need_bias_reg:
                                                    z_v = T.Cast(accum, b_reg[u])
                                                else:
                                                    z_v = 0.0
                                                if has_seg:
                                                    z_v = z_v + T.if_then_else(
                                                        cur_seg >= 0, x_c_v * T.Cast(accum, w_l0[u]), 0.0
                                                    )
                                                    if has_l1:
                                                        z_v = z_v + T.if_then_else(
                                                            (cur_seg >= 0) & (sh_l1 == cur_seg),
                                                            T.Cast(accum, xh_l1[u]) * T.Cast(accum, w_l1[u]),
                                                            0.0,
                                                        )
                                                    if has_l2:
                                                        z_v = z_v + T.if_then_else(
                                                            (cur_seg >= 0) & (sh_l2 == cur_seg),
                                                            T.Cast(accum, xh_l2[u]) * T.Cast(accum, w_l2[u]),
                                                            0.0,
                                                        )
                                                    if has_l3:
                                                        z_v = z_v + T.if_then_else(
                                                            (cur_seg >= 0) & (sh_l3 == cur_seg),
                                                            T.Cast(accum, xh_l3[u]) * T.Cast(accum, w_l3[u]),
                                                            0.0,
                                                        )
                                                    if has_l4:
                                                        z_v = z_v + T.if_then_else(
                                                            (cur_seg >= 0) & (sh_l4 == cur_seg),
                                                            T.Cast(accum, xh_l4[u]) * T.Cast(accum, w_l4[u]),
                                                            0.0,
                                                        )
                                                    if has_l5:
                                                        z_v = z_v + T.if_then_else(
                                                            (cur_seg >= 0) & (sh_l5 == cur_seg),
                                                            T.Cast(accum, xh_l5[u]) * T.Cast(accum, w_l5[u]),
                                                            0.0,
                                                        )
                                                    if has_l6:
                                                        z_v = z_v + T.if_then_else(
                                                            (cur_seg >= 0) & (sh_l6 == cur_seg),
                                                            T.Cast(accum, xh_l6[u]) * T.Cast(accum, w_l6[u]),
                                                            0.0,
                                                        )
                                                    if has_l7:
                                                        z_v = z_v + T.if_then_else(
                                                            (cur_seg >= 0) & (sh_l7 == cur_seg),
                                                            T.Cast(accum, xh_l7[u]) * T.Cast(accum, w_l7[u]),
                                                            0.0,
                                                        )
                                                else:
                                                    z_v = z_v + x_c_v * T.Cast(accum, w_l0[u])
                                                    if has_l1:
                                                        z_v = z_v + T.Cast(accum, xh_l1[u]) * T.Cast(accum, w_l1[u])
                                                    if has_l2:
                                                        z_v = z_v + T.Cast(accum, xh_l2[u]) * T.Cast(accum, w_l2[u])
                                                    if has_l3:
                                                        z_v = z_v + T.Cast(accum, xh_l3[u]) * T.Cast(accum, w_l3[u])
                                                    if has_l4:
                                                        z_v = z_v + T.Cast(accum, xh_l4[u]) * T.Cast(accum, w_l4[u])
                                                    if has_l5:
                                                        z_v = z_v + T.Cast(accum, xh_l5[u]) * T.Cast(accum, w_l5[u])
                                                    if has_l6:
                                                        z_v = z_v + T.Cast(accum, xh_l6[u]) * T.Cast(accum, w_l6[u])
                                                    if has_l7:
                                                        z_v = z_v + T.Cast(accum, xh_l7[u]) * T.Cast(accum, w_l7[u])
                                                sig_v = 1.0 / (1.0 + T.exp2(-z_v * _LOG2E))
                                                dz_raw = dy_c_v * sig_v * (1.0 + z_v * (1.0 - sig_v))
                                            else:
                                                dz_raw = dy_c_v
                                            if has_seg:
                                                dz_v = T.if_then_else(cur_seg >= 0, dz_raw, 0.0)
                                            else:
                                                dz_v = dz_raw
                                        else:
                                            dz_v = 0.0

                                        dx_v = dz_0[u] * T.Cast(accum, w_l0[u])
                                        if has_seg:
                                            if has_l2:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (sdz_1 == sdz_0),
                                                    dz_1[u] * T.Cast(accum, w_l1[u]),
                                                    0.0,
                                                )
                                            if has_l3:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (sdz_2 == sdz_0),
                                                    dz_2[u] * T.Cast(accum, w_l2[u]),
                                                    0.0,
                                                )
                                            if has_l4:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (sdz_3 == sdz_0),
                                                    dz_3[u] * T.Cast(accum, w_l3[u]),
                                                    0.0,
                                                )
                                            if has_l5:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (sdz_4 == sdz_0),
                                                    dz_4[u] * T.Cast(accum, w_l4[u]),
                                                    0.0,
                                                )
                                            if has_l6:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (sdz_5 == sdz_0),
                                                    dz_5[u] * T.Cast(accum, w_l5[u]),
                                                    0.0,
                                                )
                                            if has_l7:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (sdz_6 == sdz_0),
                                                    dz_6[u] * T.Cast(accum, w_l6[u]),
                                                    0.0,
                                                )
                                            if W == 2:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                    dz_v * T.Cast(accum, w_l1[u]),
                                                    0.0,
                                                )
                                            if W == 3:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                    dz_v * T.Cast(accum, w_l2[u]),
                                                    0.0,
                                                )
                                            if W == 4:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                    dz_v * T.Cast(accum, w_l3[u]),
                                                    0.0,
                                                )
                                            if W == 5:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                    dz_v * T.Cast(accum, w_l4[u]),
                                                    0.0,
                                                )
                                            if W == 6:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                    dz_v * T.Cast(accum, w_l5[u]),
                                                    0.0,
                                                )
                                            if W == 7:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                    dz_v * T.Cast(accum, w_l6[u]),
                                                    0.0,
                                                )
                                            if W == 8:
                                                dx_v = dx_v + T.if_then_else(
                                                    (sdz_0 >= 0) & (cur_seg == sdz_0),
                                                    dz_v * T.Cast(accum, w_l7[u]),
                                                    0.0,
                                                )
                                        else:
                                            if has_l2:
                                                dx_v = dx_v + dz_1[u] * T.Cast(accum, w_l1[u])
                                            if has_l3:
                                                dx_v = dx_v + dz_2[u] * T.Cast(accum, w_l2[u])
                                            if has_l4:
                                                dx_v = dx_v + dz_3[u] * T.Cast(accum, w_l3[u])
                                            if has_l5:
                                                dx_v = dx_v + dz_4[u] * T.Cast(accum, w_l4[u])
                                            if has_l6:
                                                dx_v = dx_v + dz_5[u] * T.Cast(accum, w_l5[u])
                                            if has_l7:
                                                dx_v = dx_v + dz_6[u] * T.Cast(accum, w_l6[u])
                                            if W == 2:
                                                dx_v = dx_v + dz_v * T.Cast(accum, w_l1[u])
                                            if W == 3:
                                                dx_v = dx_v + dz_v * T.Cast(accum, w_l2[u])
                                            if W == 4:
                                                dx_v = dx_v + dz_v * T.Cast(accum, w_l3[u])
                                            if W == 5:
                                                dx_v = dx_v + dz_v * T.Cast(accum, w_l4[u])
                                            if W == 6:
                                                dx_v = dx_v + dz_v * T.Cast(accum, w_l5[u])
                                            if W == 7:
                                                dx_v = dx_v + dz_v * T.Cast(accum, w_l6[u])
                                            if W == 8:
                                                dx_v = dx_v + dz_v * T.Cast(accum, w_l7[u])

                                        dx_loc[u] = T.Cast(x_ts, dx_v)

                                        if has_l7:
                                            xh_l7[u] = xh_l6[u]
                                        if has_l6:
                                            xh_l6[u] = xh_l5[u]
                                        if has_l5:
                                            xh_l5[u] = xh_l4[u]
                                        if has_l4:
                                            xh_l4[u] = xh_l3[u]
                                        if has_l3:
                                            xh_l3[u] = xh_l2[u]
                                        if has_l2:
                                            xh_l2[u] = xh_l1[u]
                                        if has_l1:
                                            xh_l1[u] = x_cur_loc[u]

                                        if has_l1:
                                            if has_l2:
                                                dz_0[u] = dz_1[u]
                                            else:
                                                dz_0[u] = dz_v
                                        if has_l2:
                                            if has_l3:
                                                dz_1[u] = dz_2[u]
                                            else:
                                                dz_1[u] = dz_v
                                        if has_l3:
                                            if has_l4:
                                                dz_2[u] = dz_3[u]
                                            else:
                                                dz_2[u] = dz_v
                                        if has_l4:
                                            if has_l5:
                                                dz_3[u] = dz_4[u]
                                            else:
                                                dz_3[u] = dz_v
                                        if has_l5:
                                            if has_l6:
                                                dz_4[u] = dz_5[u]
                                            else:
                                                dz_4[u] = dz_v
                                        if has_l6:
                                            if has_l7:
                                                dz_5[u] = dz_6[u]
                                            else:
                                                dz_5[u] = dz_v
                                        if has_l7:
                                            dz_6[u] = dz_v

                                    if has_seg:
                                        if has_l7:
                                            sh_l7 = sh_l6
                                        if has_l6:
                                            sh_l6 = sh_l5
                                        if has_l5:
                                            sh_l5 = sh_l4
                                        if has_l4:
                                            sh_l4 = sh_l3
                                        if has_l3:
                                            sh_l3 = sh_l2
                                        if has_l2:
                                            sh_l2 = sh_l1
                                        if has_l1:
                                            sh_l1 = cur_seg

                                        if has_l1:
                                            if has_l2:
                                                sdz_0 = sdz_1
                                            else:
                                                sdz_0 = cur_seg
                                        if has_l2:
                                            if has_l3:
                                                sdz_1 = sdz_2
                                            else:
                                                sdz_1 = cur_seg
                                        if has_l3:
                                            if has_l4:
                                                sdz_2 = sdz_3
                                            else:
                                                sdz_2 = cur_seg
                                        if has_l4:
                                            if has_l5:
                                                sdz_3 = sdz_4
                                            else:
                                                sdz_3 = cur_seg
                                        if has_l5:
                                            if has_l6:
                                                sdz_4 = sdz_5
                                            else:
                                                sdz_4 = cur_seg
                                        if has_l6:
                                            if has_l7:
                                                sdz_5 = sdz_6
                                            else:
                                                sdz_5 = cur_seg
                                        if has_l7:
                                            sdz_6 = cur_seg

                                    with T.If(u_out >= s_start):
                                        with T.Then():
                                            for u in T.vectorized(VEC):
                                                dX[b, u_out, c_base + u] = dx_loc[u]

                    p_idx = b * SPLIT_S + sp
                    for u in T.unroll(VEC):
                        Partials[p_idx, W - 1, c_base + u] = acc_l0[u]
                        if has_l1:
                            Partials[p_idx, W - 2, c_base + u] = acc_l1[u]
                        if has_l2:
                            Partials[p_idx, W - 3, c_base + u] = acc_l2[u]
                        if has_l3:
                            Partials[p_idx, W - 4, c_base + u] = acc_l3[u]
                        if has_l4:
                            Partials[p_idx, W - 5, c_base + u] = acc_l4[u]
                        if has_l5:
                            Partials[p_idx, W - 6, c_base + u] = acc_l5[u]
                        if has_l6:
                            Partials[p_idx, W - 7, c_base + u] = acc_l6[u]
                        if has_l7:
                            Partials[p_idx, W - 8, c_base + u] = acc_l7[u]
                        if has_bias:
                            Partials[p_idx, W, c_base + u] = acc_b[u]

    return causal_conv1d_bwd_dx_dwb_vec_fused


def make_causal_conv1d_bwd_dwb_reduce_prim_func(
    *,
    dim: int,
    width: int,
    split_s: int,
    has_bias: bool,
    w_dtype,
    b_dtype,
    block_c: int = 64,
    reduce_threads: int = 1,
):
    """Reduce split-``S`` float32 partials into final ``dWeight`` and optional ``dBias``.

    Parallelizes across a 2D ``(ceildiv(dim, block_c), W_OUT)`` grid and
    ``reduce_threads`` split-``S`` cooperating lanes per channel with
    bank-conflict-free SMEM reduction, saturating B300 SMs even for large
    ``split_s`` on narrow channel dimensions (e.g. ``D=1024, split_s=962``).

    Grid: ``(ceildiv(dim, block_c), W_OUT)``.

    Buffer contract (``out_idx=None``):
        ``(Partials, dWeight, dBias)``
    """
    w_ts = _dtype_str(w_dtype)
    b_ts = _dtype_str(b_dtype)
    accum = "float32"

    D = int(dim)
    W = int(width)
    SPLIT_S = max(1, int(split_s))
    BC = int(block_c)
    RT = max(1, int(reduce_threads))
    THREADS = BC * RT
    W_OUT = W + 1 if has_bias else W
    DB_LEN = D if has_bias else 1

    if RT == 1:

        @T.prim_func
        def causal_conv1d_bwd_dwb_reduce_single(
            Partials: T.Tensor((SPLIT_S, W_OUT, D), accum),
            dWeight: T.Tensor((D, W), w_ts),
            dBias: T.Tensor((DB_LEN,), b_ts),
        ):
            with T.Kernel(T.ceildiv(D, BC), W_OUT, threads=BC) as (cx, kx):
                tid = T.get_thread_binding(0)
                acc_v = T.alloc_var(accum)
                g_c = cx * BC + tid
                if g_c < D:
                    acc_v = 0.0
                    for sp in T.serial(SPLIT_S):
                        acc_v = acc_v + Partials[sp, kx, g_c]
                    if has_bias:
                        if kx < W:
                            dWeight[g_c, kx] = T.Cast(w_ts, acc_v)
                        else:
                            dBias[g_c] = T.Cast(b_ts, acc_v)
                    else:
                        dWeight[g_c, kx] = T.Cast(w_ts, acc_v)
                if not has_bias:
                    if (cx == 0) & (kx == 0) & (tid == 0):
                        dBias[0] = T.Cast(b_ts, 0.0)

        return causal_conv1d_bwd_dwb_reduce_single

    @T.prim_func
    def causal_conv1d_bwd_dwb_reduce_tree(
        Partials: T.Tensor((SPLIT_S, W_OUT, D), accum),
        dWeight: T.Tensor((D, W), w_ts),
        dBias: T.Tensor((DB_LEN,), b_ts),
    ):
        with T.Kernel(T.ceildiv(D, BC), W_OUT, threads=THREADS) as (cx, kx):
            tid = T.get_thread_binding(0)
            red_sh = T.alloc_shared((RT, BC), accum)
            acc_v = T.alloc_var(accum)
            sum_v = T.alloc_var(accum)

            c_loc = tid % BC
            rt = tid // BC
            g_c = cx * BC + c_loc

            acc_v = 0.0
            if g_c < D:
                for sp_step in T.serial(T.ceildiv(SPLIT_S, RT)):
                    sp = sp_step * RT + rt
                    if sp < SPLIT_S:
                        acc_v = acc_v + Partials[sp, kx, g_c]
            red_sh[rt, c_loc] = acc_v
            T.sync_threads()

            if (rt == 0) & (g_c < D):
                sum_v = 0.0
                for r_i in T.unroll(RT):
                    sum_v = sum_v + red_sh[r_i, c_loc]
                if has_bias:
                    if kx < W:
                        dWeight[g_c, kx] = T.Cast(w_ts, sum_v)
                    else:
                        dBias[g_c] = T.Cast(b_ts, sum_v)
                else:
                    dWeight[g_c, kx] = T.Cast(w_ts, sum_v)

            if not has_bias:
                if (cx == 0) & (kx == 0) & (tid == 0):
                    dBias[0] = T.Cast(b_ts, 0.0)

    return causal_conv1d_bwd_dwb_reduce_tree
