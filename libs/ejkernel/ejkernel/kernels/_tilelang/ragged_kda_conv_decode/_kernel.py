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

"""Native Blackwell SM100 TileLang ``@T.prim_func`` kernels for ``ragged_kda_conv_decode``.

Fused per-token KDA decode step (GLM-5.3-Flash and Kimi Linear): depthwise causal
conv1d window update + SiLU + optional Q/K L2 normalization + per-channel decay
delta-rule recurrence over in-place aliased state pools. Uses ``tilelang_dynamic``
on ``(NT, NS)`` so one compiled cubin serves all eSurge decode token buckets.

Two race-free execution paths saturate all 148 B300 SMs across every batch size
with zero full-pool copies:

1. **Path A (``T * H >= 512``) — :func:`make_kda_conv_decode_fused_prim_func`**:
   Single-launch mega-fused kernel with Grid ``(H, NT)`` aliasing all four pools
   ``(QPool, KPool, VPool, RecState)`` in place with zero intermediate HBM buffers.
   Streams ``RecState[slot, h, :, v0:v0+BV]`` directly into FP32/bf16 register
   fragments via 128-bit vectorized ``T.copy`` (``BV = 32``, ``threads = 128``).
2. **Path B (``T * H < 512``, e.g. ``B = 1..8, H = 32``) —
   :func:`make_kda_conv_step_prim_func` + :func:`make_kda_decode_vtiled_prim_func`**:
   Two race-free aliased kernels. Stage 1 updates ``(QPool, KPool, VPool)`` in
   place across ``ceildiv(max_dim, 64) * 3 * NT`` CTAs emitting L2-resident
   post-conv vectors; Stage 2 tiles ``V`` with ``BV = 16`` across
   ``(ceildiv(V, BV), H, NT)`` CTAs (256 CTAs even at ``B = 1, H = 32, V = 128``),
   aliasing only ``RecState`` and streaming state via 128-bit ``T.copy``.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local annotations cleanly.
"""

import math

import jax.numpy as jnp
import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic


def _dtype_str(dtype) -> str:
    """Map a supported JAX/NumPy floating dtype to its TileLang string identifier."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang ragged_kda_conv_decode: {dtype}")
    return mapping[canonical]


def _next_pow2(x: int) -> int:
    """Return the smallest power of two >= ``max(1, x)``."""
    v = max(1, int(x))
    return 1 << (v - 1).bit_length()


def _l2_eps_for_dtype(ts: str) -> float:
    """Return the exact float32 value of ``1e-6`` rounded to ``ts`` (matching XLA ``l2norm``)."""
    if ts == "bfloat16":
        return 9.98377799987793e-07
    if ts == "float16":
        return 1.0132789611816406e-06
    return 1.0e-6


def _resolve_fused_tiling(k_dim: int, v_dim: int, state_ts: str, use_int64_rec_idx: bool) -> tuple[int, int, bool]:
    """Return ``(bv, threads, use_vec_state)`` for the single-launch fused kernel."""
    kd = int(k_dim)
    vd = int(v_dim)
    state_elem_bytes = 4 if state_ts == "float32" else 2
    vec_elems = 16 // state_elem_bytes

    if vd >= 32 and kd <= 128:
        bv = 32
    elif vd >= 16:
        bv = 16
    else:
        bv = max(8, _next_pow2(vd))

    area = kd * bv
    if area >= 1024:
        threads = 128
    elif area >= 512:
        threads = 64
    else:
        threads = 32

    use_vec = (
        (not use_int64_rec_idx)
        and (vd % bv == 0)
        and (bv % vec_elems == 0)
        and (kd >= 16)
        and ((kd * bv) % (threads * vec_elems) == 0)
    )
    if not use_vec and (not use_int64_rec_idx) and (vd % bv == 0) and (bv % vec_elems == 0) and (kd >= 16):
        for cand_threads in (128, 64, 32):
            if (kd * bv) % (cand_threads * vec_elems) == 0:
                threads = cand_threads
                use_vec = True
                break
    return bv, threads, use_vec


def _resolve_vtiled_tiling(k_dim: int, v_dim: int, state_ts: str, use_int64_rec_idx: bool) -> tuple[int, int, bool]:
    """Return ``(bv, threads, use_vec_state)`` for the low-batch V-tiled decode kernel."""
    kd = int(k_dim)
    vd = int(v_dim)
    state_elem_bytes = 4 if state_ts == "float32" else 2
    vec_elems = 16 // state_elem_bytes

    if vd >= 16:
        bv = 16
    else:
        bv = max(8, _next_pow2(vd))

    threads = 128 if (kd * bv >= 1024) else (64 if (kd * bv >= 512) else 32)
    use_vec = (
        (not use_int64_rec_idx)
        and (vd % bv == 0)
        and (bv % vec_elems == 0)
        and (kd >= 16)
        and ((kd * bv) % (threads * vec_elems) == 0)
    )
    if not use_vec and (not use_int64_rec_idx) and (vd % bv == 0) and (bv % vec_elems == 0) and (kd >= 16):
        for cand_threads in (128, 64, 32):
            if (kd * bv) % (cand_threads * vec_elems) == 0:
                threads = cand_threads
                use_vec = True
                break
    return bv, threads, use_vec


def make_kda_conv_decode_fused_prim_func(
    *,
    num_tokens: int,
    num_slots: int,
    num_heads: int,
    head_dim: int,
    v_dim: int,
    d_conv: int,
    q_dtype,
    k_dtype,
    v_dtype,
    beta_dtype,
    decay_dtype,
    qw_dtype,
    kw_dtype,
    vw_dtype,
    qp_dtype,
    kp_dtype,
    vp_dtype,
    state_dtype,
    q_compute_dtype,
    k_compute_dtype,
    v_compute_dtype,
    conv_dtype,
    use_qk_l2norm: bool,
):
    """Build Path A single-launch mega-fused KDA conv + decode ``@T.prim_func``.

    Grid: ``(H, NT)`` (swapped to ``(NT, H)`` when ``num_tokens > 65535``).
    Aliases all four state pools in place (``input_output_aliases={8: 1, 9: 2, 10: 3, 11: 4}``).

    Buffer contract (``out_idx=None``):
        Inputs (0..13): ``(Q, Key, Value, Beta, Decay, QW, KW, VW, QPool, KPool,
        VPool, RecState, Slots, Init)``
        Outputs (0..4): ``(Out [NT, H, V] fp32, NewQPool, NewKPool, NewVPool, NewRecState)``
    """
    q_ts = _dtype_str(q_dtype)
    k_ts = _dtype_str(k_dtype)
    v_ts = _dtype_str(v_dtype)
    beta_ts = _dtype_str(beta_dtype)
    decay_ts = _dtype_str(decay_dtype)
    qw_ts = _dtype_str(qw_dtype)
    kw_ts = _dtype_str(kw_dtype)
    vw_ts = _dtype_str(vw_dtype)
    qp_ts = _dtype_str(qp_dtype)
    kp_ts = _dtype_str(kp_dtype)
    vp_ts = _dtype_str(vp_dtype)
    state_ts = _dtype_str(state_dtype)
    q_comp_ts = _dtype_str(q_compute_dtype)
    k_comp_ts = _dtype_str(k_compute_dtype)
    v_comp_ts = _dtype_str(v_compute_dtype)
    conv_ts = _dtype_str(conv_dtype)
    accum = "float32"

    H = int(num_heads)
    Kd = int(head_dim)
    Vd = int(v_dim)
    W = int(d_conv)
    KEY_DIM = H * Kd
    VAL_DIM = H * Vd
    NT = tilelang_dynamic("NT", "int32")
    NS = tilelang_dynamic("NS", "int32")

    use_int64_rec_idx = (int(num_slots) * H * Kd * Vd) >= 2_000_000_000
    BV, threads, use_vec_state = _resolve_fused_tiling(Kd, Vd, state_ts, use_int64_rec_idx)
    NUM_V_TILES = (Vd + BV - 1) // BV
    K_PAD = Kd if use_vec_state else max(16, _next_pow2(Kd))
    K_SH_LEN = max(256, ((K_PAD + 255) // 256) * 256)
    RED_SH_LEN = max(256, 2 * threads)
    k_iters = (Kd + threads - 1) // threads
    v_zero_iters = (Vd + threads - 1) // threads
    bv_iters = (BV + threads - 1) // threads
    swap_grid = int(num_tokens) > 65535
    grid_x = NT if swap_grid else H
    grid_y = H if swap_grid else NT
    scale = 1.0 / math.sqrt(Kd)
    l2_eps = _l2_eps_for_dtype(conv_ts)
    round_l2 = conv_ts != "float32"
    state_is_f32 = state_ts == "float32"
    red_steps = int(threads).bit_length() - 1

    @T.prim_func
    def kda_conv_decode_fused(
        Q: T.Tensor((NT, KEY_DIM), q_ts),
        Key: T.Tensor((NT, KEY_DIM), k_ts),
        Value: T.Tensor((NT, VAL_DIM), v_ts),
        Beta: T.Tensor((NT, H), beta_ts),
        Decay: T.Tensor((NT, H, Kd), decay_ts),
        QW: T.Tensor((KEY_DIM, W), qw_ts),
        KW: T.Tensor((KEY_DIM, W), kw_ts),
        VW: T.Tensor((VAL_DIM, W), vw_ts),
        QPool: T.Tensor((NS, KEY_DIM, W), qp_ts),
        KPool: T.Tensor((NS, KEY_DIM, W), kp_ts),
        VPool: T.Tensor((NS, VAL_DIM, W), vp_ts),
        RecState: T.Tensor((NS, H, Kd, Vd), state_ts),
        Slots: T.Tensor((NT,), "int32"),
        Init: T.Tensor((NT,), "int32"),
        Out: T.Tensor((NT, H, Vd), accum),
        NewQPool: T.Tensor((NS, KEY_DIM, W), qp_ts),
        NewKPool: T.Tensor((NS, KEY_DIM, W), kp_ts),
        NewVPool: T.Tensor((NS, VAL_DIM, W), vp_ts),
        NewRecState: T.Tensor((NS, H, Kd, Vd), state_ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=threads) as (bx, by):
            if swap_grid:
                tx = bx
                hx = by
            else:
                hx = bx
                tx = by
            tid = T.get_thread_binding(0)

            # Every SMEM allocation is >= 1024B and an exact 1024B multiple for Blackwell SM100.
            # scratch_sh packs: [0..BV) v_sh, [64..64+BV) delta_sh, [128..128+BV) out_sh,
            # [192] inv_q, [193] inv_k.
            q_sh = T.alloc_shared((K_SH_LEN,), accum)
            k_sh = T.alloc_shared((K_SH_LEN,), accum)
            eg_sh = T.alloc_shared((K_SH_LEN,), accum)
            scratch_sh = T.alloc_shared((256,), accum)
            if use_qk_l2norm:
                red_sh = T.alloc_shared((RED_SH_LEN,), accum)

            q_taps_loc = T.alloc_local((W,), accum)
            k_taps_loc = T.alloc_local((W,), accum)
            v_taps_loc = T.alloc_local((W,), accum)

            if use_vec_state:
                state_io = T.alloc_fragment((Kd, BV), state_ts)
                if not state_is_f32:
                    state_f = T.alloc_fragment((Kd, BV), accum)
                prod_f = T.alloc_fragment((Kd, BV), accum)
                red_v_f = T.alloc_fragment((BV,), accum)
            else:
                state_f = T.alloc_fragment((K_PAD, BV), accum)
                prod_f = T.alloc_fragment((K_PAD, BV), accum)
                red_v_f = T.alloc_fragment((BV,), accum)

            slot_v = T.alloc_var("int32")
            live_v = T.alloc_var("int32")
            dead_v = T.alloc_var("int32")
            safe_slot_v = T.alloc_var("int32")
            has_init_v = T.alloc_var("int32")
            beta_v = T.alloc_var(accum)
            q_mix_v = T.alloc_var(accum)
            k_mix_v = T.alloc_var(accum)
            v_mix_v = T.alloc_var(accum)
            if use_qk_l2norm:
                sq_q_v = T.alloc_var(accum)
                sq_k_v = T.alloc_var(accum)

            slot_v = T.Cast("int32", Slots[tx])
            live_v = T.if_then_else((slot_v >= 0) & (slot_v < NS), 1, 0)
            dead_v = 1 - live_v
            safe_slot_v = T.if_then_else(live_v != 0, slot_v, 0)
            has_init_v = T.if_then_else((live_v != 0) & (T.Cast("int32", Init[tx]) != 0), 1, 0)
            slot64 = T.Cast("int64", safe_slot_v)

            # Out-of-range / padding token: output zeros, leave all pools untouched.
            for _d in T.serial(dead_v):
                for idx in T.serial(v_zero_iters):
                    vc = idx * threads + tid
                    if vc < Vd:
                        Out[tx, hx, vc] = 0.0

            # Active token: fused Q/K/V conv1d + optional L2 norm + KDA recurrence.
            for _run in T.serial(live_v):
                beta_v = T.Cast(accum, Beta[tx, hx])
                if not use_vec_state:
                    for idx in T.serial((K_PAD + threads - 1) // threads):
                        pi = idx * threads + tid
                        if pi < K_PAD:
                            q_sh[pi] = 0.0
                            k_sh[pi] = 0.0
                            eg_sh[pi] = 0.0

                if use_qk_l2norm:
                    sq_q_v = 0.0
                    sq_k_v = 0.0

                # Stage 1: Q and K causal depthwise conv1d + in-place pool shift.
                for idx in T.serial(k_iters):
                    ki = idx * threads + tid
                    if ki < Kd:
                        ch_k = hx * Kd + ki
                        if W > 1:
                            for w_idx in T.unroll(W - 1):
                                q_taps_loc[w_idx] = T.if_then_else(
                                    has_init_v != 0,
                                    T.Cast(accum, T.Cast(q_comp_ts, QPool[slot64, ch_k, w_idx + 1])),
                                    0.0,
                                )
                                k_taps_loc[w_idx] = T.if_then_else(
                                    has_init_v != 0,
                                    T.Cast(accum, T.Cast(k_comp_ts, KPool[slot64, ch_k, w_idx + 1])),
                                    0.0,
                                )
                        q_taps_loc[W - 1] = T.Cast(accum, T.Cast(q_comp_ts, Q[tx, ch_k]))
                        k_taps_loc[W - 1] = T.Cast(accum, T.Cast(k_comp_ts, Key[tx, ch_k]))
                    T.sync_threads()
                    if ki < Kd:
                        ch_k = hx * Kd + ki
                        for w_idx in T.unroll(W):
                            NewQPool[slot64, ch_k, w_idx] = T.Cast(qp_ts, q_taps_loc[w_idx])
                            NewKPool[slot64, ch_k, w_idx] = T.Cast(kp_ts, k_taps_loc[w_idx])

                        q_mix_v = q_taps_loc[0] * T.Cast(accum, QW[ch_k, 0])
                        k_mix_v = k_taps_loc[0] * T.Cast(accum, KW[ch_k, 0])
                        if W > 1:
                            for w_idx in T.unroll(W - 1):
                                q_mix_v = q_mix_v + q_taps_loc[w_idx + 1] * T.Cast(accum, QW[ch_k, w_idx + 1])
                                k_mix_v = k_mix_v + k_taps_loc[w_idx + 1] * T.Cast(accum, KW[ch_k, w_idx + 1])

                        q_silu = q_mix_v / (1.0 + T.exp(-q_mix_v))
                        k_silu = k_mix_v / (1.0 + T.exp(-k_mix_v))
                        q_c = T.Cast(accum, T.Cast(conv_ts, T.Cast(q_comp_ts, q_silu)))
                        k_c = T.Cast(accum, T.Cast(conv_ts, T.Cast(k_comp_ts, k_silu)))
                        q_sh[ki] = q_c
                        k_sh[ki] = k_c
                        eg_sh[ki] = T.exp(T.Cast(accum, Decay[tx, hx, ki]))
                        if use_qk_l2norm:
                            if round_l2:
                                sq_q_v = sq_q_v + T.Cast(accum, T.Cast(conv_ts, q_c * q_c))
                                sq_k_v = sq_k_v + T.Cast(accum, T.Cast(conv_ts, k_c * k_c))
                            else:
                                sq_q_v = sq_q_v + q_c * q_c
                                sq_k_v = sq_k_v + k_c * k_c
                T.sync_threads()

                # Stage 2: Optional L2 normalization + query scale K**-0.5.
                if use_qk_l2norm:
                    red_sh[tid] = sq_q_v
                    red_sh[threads + tid] = sq_k_v
                    T.sync_threads()
                    for shift in T.unroll(red_steps):
                        stride = (threads // 2) >> shift
                        if tid < stride:
                            red_sh[tid] = red_sh[tid] + red_sh[tid + stride]
                            red_sh[threads + tid] = red_sh[threads + tid] + red_sh[threads + tid + stride]
                        T.sync_threads()
                    if tid == 0:
                        if round_l2:
                            q_tot = T.Cast(accum, T.Cast(conv_ts, red_sh[0]))
                            k_tot = T.Cast(accum, T.Cast(conv_ts, red_sh[threads]))
                            q_den = T.Cast(accum, T.Cast(conv_ts, q_tot + l2_eps))
                            k_den = T.Cast(accum, T.Cast(conv_ts, k_tot + l2_eps))
                            scratch_sh[192] = T.Cast(accum, T.Cast(conv_ts, 1.0 / T.sqrt(q_den)))
                            scratch_sh[193] = T.Cast(accum, T.Cast(conv_ts, 1.0 / T.sqrt(k_den)))
                        else:
                            scratch_sh[192] = 1.0 / T.sqrt(red_sh[0] + l2_eps)
                            scratch_sh[193] = 1.0 / T.sqrt(red_sh[threads] + l2_eps)
                    T.sync_threads()

                    inv_q = scratch_sh[192]
                    inv_k = scratch_sh[193]
                    for idx in T.serial(k_iters):
                        ki = idx * threads + tid
                        if ki < Kd:
                            if round_l2:
                                q_n = T.Cast(accum, T.Cast(conv_ts, q_sh[ki] * inv_q))
                                k_n = T.Cast(accum, T.Cast(conv_ts, k_sh[ki] * inv_k))
                            else:
                                q_n = q_sh[ki] * inv_q
                                k_n = k_sh[ki] * inv_k
                            q_sh[ki] = q_n * scale
                            k_sh[ki] = k_n
                else:
                    for idx in T.serial(k_iters):
                        ki = idx * threads + tid
                        if ki < Kd:
                            q_sh[ki] = q_sh[ki] * scale
                T.sync_threads()

                # Stage 3: Stream V tiles [v0 : v0 + BV]: overlap 128-bit RecState HBM read with V conv1d + SiLU.
                for vt in T.serial(NUM_V_TILES):
                    v0 = vt * BV
                    if use_vec_state:
                        for i, j in T.Parallel(Kd, BV):
                            state_io[i, j] = T.Cast(state_ts, 0.0)
                        for _rd in T.serial(has_init_v):
                            T.copy(RecState[safe_slot_v, hx, 0:Kd, v0 : v0 + BV], state_io)

                    for idx in T.serial(bv_iters):
                        vj = idx * threads + tid
                        if vj < BV:
                            vc = v0 + vj
                            if vc < Vd:
                                ch_v = hx * Vd + vc
                                if W > 1:
                                    for w_idx in T.unroll(W - 1):
                                        v_taps_loc[w_idx] = T.if_then_else(
                                            has_init_v != 0,
                                            T.Cast(accum, T.Cast(v_comp_ts, VPool[slot64, ch_v, w_idx + 1])),
                                            0.0,
                                        )
                                v_taps_loc[W - 1] = T.Cast(accum, T.Cast(v_comp_ts, Value[tx, ch_v]))
                    T.sync_threads()
                    for idx in T.serial(bv_iters):
                        vj = idx * threads + tid
                        if vj < BV:
                            vc = v0 + vj
                            if vc < Vd:
                                ch_v = hx * Vd + vc
                                for w_idx in T.unroll(W):
                                    NewVPool[slot64, ch_v, w_idx] = T.Cast(vp_ts, v_taps_loc[w_idx])
                                v_mix_v = v_taps_loc[0] * T.Cast(accum, VW[ch_v, 0])
                                if W > 1:
                                    for w_idx in T.unroll(W - 1):
                                        v_mix_v = v_mix_v + v_taps_loc[w_idx + 1] * T.Cast(accum, VW[ch_v, w_idx + 1])
                                v_silu = v_mix_v / (1.0 + T.exp(-v_mix_v))
                                scratch_sh[vj] = T.Cast(accum, T.Cast(conv_ts, T.Cast(v_comp_ts, v_silu)))
                            else:
                                scratch_sh[vj] = 0.0
                    T.sync_threads()

                    if use_vec_state:
                        if state_is_f32:
                            for i, j in T.Parallel(Kd, BV):
                                s_val = state_io[i, j] * eg_sh[i]
                                state_io[i, j] = s_val
                                prod_f[i, j] = s_val * k_sh[i]
                            T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                            for j in T.Parallel(BV):
                                scratch_sh[64 + j] = (scratch_sh[j] - red_v_f[j]) * beta_v
                            T.sync_threads()
                            for i, j in T.Parallel(Kd, BV):
                                state_io[i, j] = state_io[i, j] + k_sh[i] * scratch_sh[64 + j]
                            T.copy(state_io, NewRecState[safe_slot_v, hx, 0:Kd, v0 : v0 + BV])
                            for i, j in T.Parallel(Kd, BV):
                                state_io[i, j] = state_io[i, j] * q_sh[i]
                            T.reduce_sum(state_io, red_v_f, dim=0, clear=True)
                        else:
                            for i, j in T.Parallel(Kd, BV):
                                s_val = T.Cast(accum, state_io[i, j]) * eg_sh[i]
                                state_f[i, j] = s_val
                                prod_f[i, j] = s_val * k_sh[i]
                            T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                            for j in T.Parallel(BV):
                                scratch_sh[64 + j] = (scratch_sh[j] - red_v_f[j]) * beta_v
                            T.sync_threads()
                            for i, j in T.Parallel(Kd, BV):
                                s_new = state_f[i, j] + k_sh[i] * scratch_sh[64 + j]
                                state_io[i, j] = T.Cast(state_ts, s_new)
                                state_f[i, j] = s_new * q_sh[i]
                            T.copy(state_io, NewRecState[safe_slot_v, hx, 0:Kd, v0 : v0 + BV])
                            T.reduce_sum(state_f, red_v_f, dim=0, clear=True)

                        for j in T.Parallel(BV):
                            scratch_sh[128 + j] = red_v_f[j]
                        T.sync_threads()
                        for idx in T.serial(bv_iters):
                            vj = idx * threads + tid
                            if vj < BV:
                                Out[tx, hx, v0 + vj] = scratch_sh[128 + vj]
                    else:
                        for i, j in T.Parallel(K_PAD, BV):
                            vc = v0 + j
                            in_b = (i < Kd) & (vc < Vd)
                            si = T.min(i, Kd - 1)
                            sv = T.min(vc, Vd - 1)
                            raw_s = T.if_then_else(
                                in_b & (has_init_v != 0),
                                T.Cast(accum, RecState[slot64, hx, si, sv]),
                                0.0,
                            )
                            s_val = raw_s * eg_sh[i]
                            state_f[i, j] = s_val
                            prod_f[i, j] = s_val * k_sh[i]
                        T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                        for j in T.Parallel(BV):
                            scratch_sh[64 + j] = (scratch_sh[j] - red_v_f[j]) * beta_v
                        T.sync_threads()
                        for i, j in T.Parallel(K_PAD, BV):
                            vc = v0 + j
                            s_new = state_f[i, j] + k_sh[i] * scratch_sh[64 + j]
                            prod_f[i, j] = s_new * q_sh[i]
                            if (i < Kd) & (vc < Vd):
                                NewRecState[slot64, hx, i, vc] = T.Cast(state_ts, s_new)
                        T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                        for j in T.Parallel(BV):
                            scratch_sh[128 + j] = red_v_f[j]
                        T.sync_threads()
                        for idx in T.serial(bv_iters):
                            vj = idx * threads + tid
                            if vj < BV:
                                vc = v0 + vj
                                if vc < Vd:
                                    Out[tx, hx, vc] = scratch_sh[128 + vj]

    return kda_conv_decode_fused


def make_kda_conv_step_prim_func(
    *,
    num_tokens: int,
    num_slots: int,
    key_dim: int,
    val_dim: int,
    d_conv: int,
    q_dtype,
    k_dtype,
    v_dtype,
    qw_dtype,
    kw_dtype,
    vw_dtype,
    qp_dtype,
    kp_dtype,
    vp_dtype,
    q_compute_dtype,
    k_compute_dtype,
    v_compute_dtype,
    conv_dtype,
    block_c: int = 64,
):
    """Build Path B Stage 1 race-free causal conv1d step ``@T.prim_func``.

    Grid: ``(ceildiv(max(key_dim, val_dim), block_c), 3, NT)`` (swapped if
    ``num_tokens > 65535``). Aliases ONLY ``(QPool, KPool, VPool)`` via
    ``input_output_aliases={6: 3, 7: 4, 8: 5}``.

    Buffer contract (``out_idx=None``):
        Inputs (0..10): ``(Q, Key, Value, QW, KW, VW, QPool, KPool, VPool, Slots, Init)``
        Outputs (0..5): ``(QOut, KOut, VOut, NewQPool, NewKPool, NewVPool)``
    """
    _ = num_slots
    q_ts = _dtype_str(q_dtype)
    k_ts = _dtype_str(k_dtype)
    v_ts = _dtype_str(v_dtype)
    qw_ts = _dtype_str(qw_dtype)
    kw_ts = _dtype_str(kw_dtype)
    vw_ts = _dtype_str(vw_dtype)
    qp_ts = _dtype_str(qp_dtype)
    kp_ts = _dtype_str(kp_dtype)
    vp_ts = _dtype_str(vp_dtype)
    q_comp_ts = _dtype_str(q_compute_dtype)
    k_comp_ts = _dtype_str(k_compute_dtype)
    v_comp_ts = _dtype_str(v_compute_dtype)
    conv_ts = _dtype_str(conv_dtype)
    accum = "float32"

    KEY_DIM = int(key_dim)
    VAL_DIM = int(val_dim)
    MAX_DIM = max(KEY_DIM, VAL_DIM)
    W = int(d_conv)
    BC = int(block_c)
    C_BLOCKS = (MAX_DIM + BC - 1) // BC
    NT = tilelang_dynamic("NT", "int32")
    NS = tilelang_dynamic("NS", "int32")
    swap_grid = int(num_tokens) > 65535
    grid_x = NT if swap_grid else C_BLOCKS
    grid_y = 3
    grid_z = C_BLOCKS if swap_grid else NT

    @T.prim_func
    def kda_conv_step(
        Q: T.Tensor((NT, KEY_DIM), q_ts),
        Key: T.Tensor((NT, KEY_DIM), k_ts),
        Value: T.Tensor((NT, VAL_DIM), v_ts),
        QW: T.Tensor((KEY_DIM, W), qw_ts),
        KW: T.Tensor((KEY_DIM, W), kw_ts),
        VW: T.Tensor((VAL_DIM, W), vw_ts),
        QPool: T.Tensor((NS, KEY_DIM, W), qp_ts),
        KPool: T.Tensor((NS, KEY_DIM, W), kp_ts),
        VPool: T.Tensor((NS, VAL_DIM, W), vp_ts),
        Slots: T.Tensor((NT,), "int32"),
        Init: T.Tensor((NT,), "int32"),
        QOut: T.Tensor((NT, KEY_DIM), conv_ts),
        KOut: T.Tensor((NT, KEY_DIM), conv_ts),
        VOut: T.Tensor((NT, VAL_DIM), conv_ts),
        NewQPool: T.Tensor((NS, KEY_DIM, W), qp_ts),
        NewKPool: T.Tensor((NS, KEY_DIM, W), kp_ts),
        NewVPool: T.Tensor((NS, VAL_DIM, W), vp_ts),
    ):
        with T.Kernel(grid_x, grid_y, grid_z, threads=BC) as (bx, by, bz):
            if swap_grid:
                tx = bx
                stream_id = by
                cx = bz
            else:
                cx = bx
                stream_id = by
                tx = bz
            tid = T.get_thread_binding(0)
            ch = cx * BC + tid
            taps_loc = T.alloc_local((W,), accum)
            mix_v = T.alloc_var(accum)

            slot_v = T.alloc_var("int32")
            live_v = T.alloc_var("int32")
            safe_slot_v = T.alloc_var("int32")
            has_init_v = T.alloc_var("int32")
            slot_v = T.Cast("int32", Slots[tx])
            live_v = T.if_then_else((slot_v >= 0) & (slot_v < NS), 1, 0)
            safe_slot_v = T.if_then_else(live_v != 0, slot_v, 0)
            has_init_v = T.if_then_else((live_v != 0) & (T.Cast("int32", Init[tx]) != 0), 1, 0)
            slot64 = T.Cast("int64", safe_slot_v)

            # Read carried taps BEFORE unconditional CTA barrier (eliminates __restrict__ alias hazard).
            if live_v != 0:
                if stream_id == 0:
                    if ch < KEY_DIM:
                        if W > 1:
                            for w_idx in T.unroll(W - 1):
                                taps_loc[w_idx] = T.if_then_else(
                                    has_init_v != 0,
                                    T.Cast(accum, T.Cast(q_comp_ts, QPool[slot64, ch, w_idx + 1])),
                                    0.0,
                                )
                        taps_loc[W - 1] = T.Cast(accum, T.Cast(q_comp_ts, Q[tx, ch]))
                elif stream_id == 1:
                    if ch < KEY_DIM:
                        if W > 1:
                            for w_idx in T.unroll(W - 1):
                                taps_loc[w_idx] = T.if_then_else(
                                    has_init_v != 0,
                                    T.Cast(accum, T.Cast(k_comp_ts, KPool[slot64, ch, w_idx + 1])),
                                    0.0,
                                )
                        taps_loc[W - 1] = T.Cast(accum, T.Cast(k_comp_ts, Key[tx, ch]))
                else:
                    if ch < VAL_DIM:
                        if W > 1:
                            for w_idx in T.unroll(W - 1):
                                taps_loc[w_idx] = T.if_then_else(
                                    has_init_v != 0,
                                    T.Cast(accum, T.Cast(v_comp_ts, VPool[slot64, ch, w_idx + 1])),
                                    0.0,
                                )
                        taps_loc[W - 1] = T.Cast(accum, T.Cast(v_comp_ts, Value[tx, ch]))

            T.sync_threads()

            if stream_id == 0:
                if ch < KEY_DIM:
                    if live_v != 0:
                        for w_idx in T.unroll(W):
                            NewQPool[slot64, ch, w_idx] = T.Cast(qp_ts, taps_loc[w_idx])
                        mix_v = taps_loc[0] * T.Cast(accum, QW[ch, 0])
                        if W > 1:
                            for w_idx in T.unroll(W - 1):
                                mix_v = mix_v + taps_loc[w_idx + 1] * T.Cast(accum, QW[ch, w_idx + 1])
                        silu_v = mix_v / (1.0 + T.exp(-mix_v))
                        QOut[tx, ch] = T.Cast(conv_ts, T.Cast(q_comp_ts, silu_v))
                    else:
                        QOut[tx, ch] = T.Cast(conv_ts, 0.0)
            elif stream_id == 1:
                if ch < KEY_DIM:
                    if live_v != 0:
                        for w_idx in T.unroll(W):
                            NewKPool[slot64, ch, w_idx] = T.Cast(kp_ts, taps_loc[w_idx])
                        mix_v = taps_loc[0] * T.Cast(accum, KW[ch, 0])
                        if W > 1:
                            for w_idx in T.unroll(W - 1):
                                mix_v = mix_v + taps_loc[w_idx + 1] * T.Cast(accum, KW[ch, w_idx + 1])
                        silu_v = mix_v / (1.0 + T.exp(-mix_v))
                        KOut[tx, ch] = T.Cast(conv_ts, T.Cast(k_comp_ts, silu_v))
                    else:
                        KOut[tx, ch] = T.Cast(conv_ts, 0.0)
            else:
                if ch < VAL_DIM:
                    if live_v != 0:
                        for w_idx in T.unroll(W):
                            NewVPool[slot64, ch, w_idx] = T.Cast(vp_ts, taps_loc[w_idx])
                        mix_v = taps_loc[0] * T.Cast(accum, VW[ch, 0])
                        if W > 1:
                            for w_idx in T.unroll(W - 1):
                                mix_v = mix_v + taps_loc[w_idx + 1] * T.Cast(accum, VW[ch, w_idx + 1])
                        silu_v = mix_v / (1.0 + T.exp(-mix_v))
                        VOut[tx, ch] = T.Cast(conv_ts, T.Cast(v_comp_ts, silu_v))
                    else:
                        VOut[tx, ch] = T.Cast(conv_ts, 0.0)

    return kda_conv_step


def make_kda_decode_vtiled_prim_func(
    *,
    num_tokens: int,
    num_slots: int,
    num_heads: int,
    head_dim: int,
    v_dim: int,
    conv_dtype,
    beta_dtype,
    decay_dtype,
    state_dtype,
    use_qk_l2norm: bool,
):
    """Build Path B Stage 2 V-tiled KDA recurrence ``@T.prim_func``.

    Grid: ``(ceildiv(V, BV), H, NT)`` with ``BV = 16`` (swapped if
    ``num_tokens > 65535``), saturating all 148 B300 SMs even at ``B = 1, H = 32``
    (256 CTAs). Aliases ONLY ``RecState`` via ``input_output_aliases={5: 1}``.

    Buffer contract (``out_idx=None``):
        Inputs (0..7): ``(QPost, KPost, VPost, Beta, Decay, RecState, Slots, Init)``
        Outputs (0..1): ``(Out [NT, H, V] fp32, NewRecState [NS, H, K, V] state_ts)``
    """
    conv_ts = _dtype_str(conv_dtype)
    beta_ts = _dtype_str(beta_dtype)
    decay_ts = _dtype_str(decay_dtype)
    state_ts = _dtype_str(state_dtype)
    accum = "float32"

    H = int(num_heads)
    Kd = int(head_dim)
    Vd = int(v_dim)
    NT = tilelang_dynamic("NT", "int32")
    NS = tilelang_dynamic("NS", "int32")

    use_int64_rec_idx = (int(num_slots) * H * Kd * Vd) >= 2_000_000_000
    BV, threads, use_vec_state = _resolve_vtiled_tiling(Kd, Vd, state_ts, use_int64_rec_idx)
    NUM_V_TILES = (Vd + BV - 1) // BV
    K_PAD = Kd if use_vec_state else max(16, _next_pow2(Kd))
    K_SH_LEN = max(256, ((K_PAD + 255) // 256) * 256)
    RED_SH_LEN = max(256, 2 * threads)
    k_iters = (Kd + threads - 1) // threads
    bv_iters = (BV + threads - 1) // threads
    swap_grid = int(num_tokens) > 65535
    grid_x = NT if swap_grid else NUM_V_TILES
    grid_y = H
    grid_z = NUM_V_TILES if swap_grid else NT
    scale = 1.0 / math.sqrt(Kd)
    l2_eps = _l2_eps_for_dtype(conv_ts)
    round_l2 = conv_ts != "float32"
    state_is_f32 = state_ts == "float32"
    red_steps = int(threads).bit_length() - 1

    @T.prim_func
    def kda_decode_vtiled(
        QPost: T.Tensor((NT, H, Kd), conv_ts),
        KPost: T.Tensor((NT, H, Kd), conv_ts),
        VPost: T.Tensor((NT, H, Vd), conv_ts),
        Beta: T.Tensor((NT, H), beta_ts),
        Decay: T.Tensor((NT, H, Kd), decay_ts),
        RecState: T.Tensor((NS, H, Kd, Vd), state_ts),
        Slots: T.Tensor((NT,), "int32"),
        Init: T.Tensor((NT,), "int32"),
        Out: T.Tensor((NT, H, Vd), accum),
        NewRecState: T.Tensor((NS, H, Kd, Vd), state_ts),
    ):
        with T.Kernel(grid_x, grid_y, grid_z, threads=threads) as (bx, by, bz):
            if swap_grid:
                tx = bx
                hx = by
                vbx = bz
            else:
                vbx = bx
                hx = by
                tx = bz
            tid = T.get_thread_binding(0)
            v0 = vbx * BV

            # Every SMEM allocation is >= 1024B and an exact 1024B multiple for Blackwell SM100.
            q_sh = T.alloc_shared((K_SH_LEN,), accum)
            k_sh = T.alloc_shared((K_SH_LEN,), accum)
            eg_sh = T.alloc_shared((K_SH_LEN,), accum)
            scratch_sh = T.alloc_shared((256,), accum)
            if use_qk_l2norm:
                red_sh = T.alloc_shared((RED_SH_LEN,), accum)

            if use_vec_state:
                state_io = T.alloc_fragment((Kd, BV), state_ts)
                if not state_is_f32:
                    state_f = T.alloc_fragment((Kd, BV), accum)
                prod_f = T.alloc_fragment((Kd, BV), accum)
                red_v_f = T.alloc_fragment((BV,), accum)
            else:
                state_f = T.alloc_fragment((K_PAD, BV), accum)
                prod_f = T.alloc_fragment((K_PAD, BV), accum)
                red_v_f = T.alloc_fragment((BV,), accum)

            slot_v = T.alloc_var("int32")
            live_v = T.alloc_var("int32")
            dead_v = T.alloc_var("int32")
            safe_slot_v = T.alloc_var("int32")
            has_init_v = T.alloc_var("int32")
            beta_v = T.alloc_var(accum)
            if use_qk_l2norm:
                sq_q_v = T.alloc_var(accum)
                sq_k_v = T.alloc_var(accum)

            slot_v = T.Cast("int32", Slots[tx])
            live_v = T.if_then_else((slot_v >= 0) & (slot_v < NS), 1, 0)
            dead_v = 1 - live_v
            safe_slot_v = T.if_then_else(live_v != 0, slot_v, 0)
            has_init_v = T.if_then_else((live_v != 0) & (T.Cast("int32", Init[tx]) != 0), 1, 0)
            slot64 = T.Cast("int64", safe_slot_v)

            for _d in T.serial(dead_v):
                for idx in T.serial(bv_iters):
                    vj = idx * threads + tid
                    if vj < BV:
                        vc = v0 + vj
                        if vc < Vd:
                            Out[tx, hx, vc] = 0.0

            for _run in T.serial(live_v):
                # Launch 128-bit RecState HBM loads FIRST so Q/K/V/Decay + exp + L2-norm hide HBM latency.
                if use_vec_state:
                    for i, j in T.Parallel(Kd, BV):
                        state_io[i, j] = T.Cast(state_ts, 0.0)
                    for _rd in T.serial(has_init_v):
                        T.copy(RecState[safe_slot_v, hx, 0:Kd, v0 : v0 + BV], state_io)
                else:
                    for idx in T.serial((K_PAD + threads - 1) // threads):
                        pi = idx * threads + tid
                        if pi < K_PAD:
                            q_sh[pi] = 0.0
                            k_sh[pi] = 0.0
                            eg_sh[pi] = 0.0

                beta_v = T.Cast(accum, Beta[tx, hx])
                if use_qk_l2norm:
                    sq_q_v = 0.0
                    sq_k_v = 0.0

                for idx in T.serial(k_iters):
                    ki = idx * threads + tid
                    if ki < Kd:
                        q_c = T.Cast(accum, QPost[tx, hx, ki])
                        k_c = T.Cast(accum, KPost[tx, hx, ki])
                        q_sh[ki] = q_c
                        k_sh[ki] = k_c
                        eg_sh[ki] = T.exp(T.Cast(accum, Decay[tx, hx, ki]))
                        if use_qk_l2norm:
                            if round_l2:
                                sq_q_v = sq_q_v + T.Cast(accum, T.Cast(conv_ts, q_c * q_c))
                                sq_k_v = sq_k_v + T.Cast(accum, T.Cast(conv_ts, k_c * k_c))
                            else:
                                sq_q_v = sq_q_v + q_c * q_c
                                sq_k_v = sq_k_v + k_c * k_c

                for idx in T.serial(bv_iters):
                    vj = idx * threads + tid
                    if vj < BV:
                        vc = v0 + vj
                        scratch_sh[vj] = T.if_then_else(vc < Vd, T.Cast(accum, VPost[tx, hx, T.min(vc, Vd - 1)]), 0.0)
                T.sync_threads()

                if use_qk_l2norm:
                    red_sh[tid] = sq_q_v
                    red_sh[threads + tid] = sq_k_v
                    T.sync_threads()
                    for shift in T.unroll(red_steps):
                        stride = (threads // 2) >> shift
                        if tid < stride:
                            red_sh[tid] = red_sh[tid] + red_sh[tid + stride]
                            red_sh[threads + tid] = red_sh[threads + tid] + red_sh[threads + tid + stride]
                        T.sync_threads()
                    if tid == 0:
                        if round_l2:
                            q_tot = T.Cast(accum, T.Cast(conv_ts, red_sh[0]))
                            k_tot = T.Cast(accum, T.Cast(conv_ts, red_sh[threads]))
                            q_den = T.Cast(accum, T.Cast(conv_ts, q_tot + l2_eps))
                            k_den = T.Cast(accum, T.Cast(conv_ts, k_tot + l2_eps))
                            scratch_sh[192] = T.Cast(accum, T.Cast(conv_ts, 1.0 / T.sqrt(q_den)))
                            scratch_sh[193] = T.Cast(accum, T.Cast(conv_ts, 1.0 / T.sqrt(k_den)))
                        else:
                            scratch_sh[192] = 1.0 / T.sqrt(red_sh[0] + l2_eps)
                            scratch_sh[193] = 1.0 / T.sqrt(red_sh[threads] + l2_eps)
                    T.sync_threads()

                    inv_q = scratch_sh[192]
                    inv_k = scratch_sh[193]
                    for idx in T.serial(k_iters):
                        ki = idx * threads + tid
                        if ki < Kd:
                            if round_l2:
                                q_n = T.Cast(accum, T.Cast(conv_ts, q_sh[ki] * inv_q))
                                k_n = T.Cast(accum, T.Cast(conv_ts, k_sh[ki] * inv_k))
                            else:
                                q_n = q_sh[ki] * inv_q
                                k_n = k_sh[ki] * inv_k
                            q_sh[ki] = q_n * scale
                            k_sh[ki] = k_n
                else:
                    for idx in T.serial(k_iters):
                        ki = idx * threads + tid
                        if ki < Kd:
                            q_sh[ki] = q_sh[ki] * scale
                T.sync_threads()

                if use_vec_state:
                    if state_is_f32:
                        for i, j in T.Parallel(Kd, BV):
                            s_val = state_io[i, j] * eg_sh[i]
                            state_io[i, j] = s_val
                            prod_f[i, j] = s_val * k_sh[i]
                        T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                        for j in T.Parallel(BV):
                            scratch_sh[64 + j] = (scratch_sh[j] - red_v_f[j]) * beta_v
                        T.sync_threads()
                        for i, j in T.Parallel(Kd, BV):
                            state_io[i, j] = state_io[i, j] + k_sh[i] * scratch_sh[64 + j]
                        T.copy(state_io, NewRecState[safe_slot_v, hx, 0:Kd, v0 : v0 + BV])
                        for i, j in T.Parallel(Kd, BV):
                            state_io[i, j] = state_io[i, j] * q_sh[i]
                        T.reduce_sum(state_io, red_v_f, dim=0, clear=True)
                    else:
                        for i, j in T.Parallel(Kd, BV):
                            s_val = T.Cast(accum, state_io[i, j]) * eg_sh[i]
                            state_f[i, j] = s_val
                            prod_f[i, j] = s_val * k_sh[i]
                        T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                        for j in T.Parallel(BV):
                            scratch_sh[64 + j] = (scratch_sh[j] - red_v_f[j]) * beta_v
                        T.sync_threads()
                        for i, j in T.Parallel(Kd, BV):
                            s_new = state_f[i, j] + k_sh[i] * scratch_sh[64 + j]
                            state_io[i, j] = T.Cast(state_ts, s_new)
                            state_f[i, j] = s_new * q_sh[i]
                        T.copy(state_io, NewRecState[safe_slot_v, hx, 0:Kd, v0 : v0 + BV])
                        T.reduce_sum(state_f, red_v_f, dim=0, clear=True)

                    for j in T.Parallel(BV):
                        scratch_sh[128 + j] = red_v_f[j]
                    T.sync_threads()
                    for idx in T.serial(bv_iters):
                        vj = idx * threads + tid
                        if vj < BV:
                            Out[tx, hx, v0 + vj] = scratch_sh[128 + vj]
                else:
                    for i, j in T.Parallel(K_PAD, BV):
                        vc = v0 + j
                        in_b = (i < Kd) & (vc < Vd)
                        si = T.min(i, Kd - 1)
                        sv = T.min(vc, Vd - 1)
                        raw_s = T.if_then_else(
                            in_b & (has_init_v != 0),
                            T.Cast(accum, RecState[slot64, hx, si, sv]),
                            0.0,
                        )
                        s_val = raw_s * eg_sh[i]
                        state_f[i, j] = s_val
                        prod_f[i, j] = s_val * k_sh[i]
                    T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                    for j in T.Parallel(BV):
                        scratch_sh[64 + j] = (scratch_sh[j] - red_v_f[j]) * beta_v
                    T.sync_threads()
                    for i, j in T.Parallel(K_PAD, BV):
                        vc = v0 + j
                        s_new = state_f[i, j] + k_sh[i] * scratch_sh[64 + j]
                        prod_f[i, j] = s_new * q_sh[i]
                        if (i < Kd) & (vc < Vd):
                            NewRecState[slot64, hx, i, vc] = T.Cast(state_ts, s_new)
                    T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                    for j in T.Parallel(BV):
                        scratch_sh[128 + j] = red_v_f[j]
                    T.sync_threads()
                    for idx in T.serial(bv_iters):
                        vj = idx * threads + tid
                        if vj < BV:
                            vc = v0 + vj
                            if vc < Vd:
                                Out[tx, hx, vc] = scratch_sh[128 + vj]

    return kda_decode_vtiled
