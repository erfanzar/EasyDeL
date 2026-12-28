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

"""Native Blackwell SM100 TileLang ``@T.prim_func`` kernels for grouped GDN decode.

Provides high-bandwidth HBM3e kernels (targeting 6-7 TB/s on Blackwell B300) for:

1. :func:`make_grouped_decode_prim_func` (``gated_delta_rule_grouped_decode``):
   V-tiled single-step grouped GDR decode with ``BV = 16`` for low-batch SM
   saturation (256 CTAs at ``B=1, H_v=32, V=128``) and ``BV = 32`` for larger
   batches, 128-bit vectorized ``T.copy`` state streaming, and in-place
   ``State -> NewState`` aliasing (``input_output_aliases={5: 1}``).
2. :func:`make_gdn_conv_decode_fused_prim_func` (``ragged_gdn_conv_decode`` Path A,
   ``B * n_kq >= 128``):
   Single-launch mega-fused causal depthwise Conv1D + optional SiLU + exact FP32
   L2-norm + FP32 gates + grouped GDN recurrence with Grid ``(n_kq, NT)``. Each
   CTA owns one ``(t, kh)`` group and all ``RATIO = n_v // n_kq`` value heads,
   aliasing both ``conv_pool`` and ``recurrent_pool`` in place with zero
   read-after-write races and zero intermediate HBM buffers.
3. :func:`make_gdn_conv_step_prim_func` + :func:`make_gdn_packed_decode_vtiled_prim_func`
   (``ragged_gdn_conv_decode`` Path B, ``B * n_kq < 128``, e.g. ``B = 1`` decode):
   Two race-free in-place aliased kernels. Stage 1 updates ``conv_pool`` in place
   across ``ceildiv(conv_dim, 128) * NT`` CTAs emitting an L2-resident
   ``PostConv`` buffer; Stage 2 tiles ``V`` with ``BV = 16`` across
   ``(ceildiv(V, 16), n_v, NT)`` CTAs (256 CTAs at ``B=1, n_v=32, d_v=128`` on
   148 B300 SMs), aliasing only ``recurrent_pool`` and streaming state via
   128-bit ``T.copy``.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local tensor shapes and dtypes cleanly. Contains zero
    ``ast.IfExp`` expressions inside ``@T.prim_func`` and avoids
    ``T.if_then_else`` float16 zero broadcasts inside ``T.Parallel``.
"""

import math

import jax.numpy as jnp

try:
    import tilelang.language as T
except ModuleNotFoundError:  # pragma: no cover - tilelang is optional on CPU/TPU hosts
    T = None

from ejkernel.callib._tilelang_ffi import tilelang_dynamic


def _dtype_str(dtype) -> str:
    """Map a supported JAX/NumPy floating dtype to its TileLang string name."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang GDN grouped decode: {dtype}")
    return mapping[canonical]


def _next_pow2(x: int) -> int:
    """Return the smallest power of two >= ``max(1, x)``."""
    v = max(1, int(x))
    return 1 << (v - 1).bit_length()


def _resolve_vec_tiling(
    k_dim: int,
    v_dim: int,
    state_ts: str,
    preferred_bv: int,
    use_int64_rec_idx: bool,
) -> tuple[int, int, bool]:
    """Return ``(bv, threads, use_vec_state)`` for 128-bit coalesced state streaming."""
    kd = int(k_dim)
    vd = int(v_dim)
    state_elem_bytes = 4 if state_ts == "float32" else 2
    vec_elems = 16 // state_elem_bytes

    if preferred_bv >= 32 and vd >= 32 and kd <= 128:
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


def make_grouped_decode_prim_func(
    *,
    num_k_heads: int,
    expand_ratio: int,
    head_dim: int,
    value_dim: int,
    q_dtype,
    k_dtype,
    v_dtype,
    beta_dtype,
    decay_dtype,
    state_dtype,
    has_decay: bool,
    preferred_bv: int = 16,
    swap_grid: bool = False,
    use_int64_state_idx: bool = False,
):
    """Build V-tiled single-step grouped GDR decode ``@T.prim_func``.

    Grid: ``(ceildiv(V, BV), H_v, B)`` (swapped to ``(B, H_v, ceildiv(V, BV))``
    when ``swap_grid=True``). Uses ``tilelang_dynamic("B", "int32")`` so one
    compiled cubin serves all batch sizes per static tiling tier.

    Buffer contract (``out_idx=None``, ``input_output_aliases={5: 1}``):
        Inputs (0..5): ``(Q [B, H_k, D], K [B, H_k, D], V [B, H_k, R, Vd],
        Beta [B, H_k, R], Decay [B, H_k, R], State [B, H_v, D, Vd])``
        Outputs (0..1): ``(Out [B, H_v, Vd] state_ts, NewState [B, H_v, D, Vd] state_ts)``
    """
    q_ts = _dtype_str(q_dtype)
    k_ts = _dtype_str(k_dtype)
    v_ts = _dtype_str(v_dtype)
    beta_ts = _dtype_str(beta_dtype)
    decay_ts = _dtype_str(decay_dtype)
    state_ts = _dtype_str(state_dtype)
    accum = "float32"

    Hk = int(num_k_heads)
    R = int(expand_ratio)
    Hv = Hk * R
    Kd = int(head_dim)
    Vd = int(value_dim)
    B = tilelang_dynamic("B", "int32")

    BV, threads, use_vec_state = _resolve_vec_tiling(Kd, Vd, state_ts, int(preferred_bv), bool(use_int64_state_idx))
    NUM_V_TILES = (Vd + BV - 1) // BV
    K_PAD = Kd if use_vec_state else max(16, _next_pow2(Kd))
    k_iters = (Kd + threads - 1) // threads
    k_pad_iters = (K_PAD + threads - 1) // threads
    bv_iters = (BV + threads - 1) // threads
    grid_x = B if swap_grid else NUM_V_TILES
    grid_y = Hv
    grid_z = NUM_V_TILES if swap_grid else B
    scale = 1.0 / math.sqrt(Kd)
    state_is_f32 = state_ts == "float32"

    @T.prim_func
    def gdr_grouped_decode(
        Q: T.Tensor((B, Hk, Kd), q_ts),
        K: T.Tensor((B, Hk, Kd), k_ts),
        V: T.Tensor((B, Hk, R, Vd), v_ts),
        Beta: T.Tensor((B, Hk, R), beta_ts),
        Decay: T.Tensor((B, Hk, R), decay_ts),
        State: T.Tensor((B, Hv, Kd, Vd), state_ts),
        Out: T.Tensor((B, Hv, Vd), state_ts),
        NewState: T.Tensor((B, Hv, Kd, Vd), state_ts),
    ):
        with T.Kernel(grid_x, grid_y, grid_z, threads=threads) as (gx, gy, gz):
            if swap_grid:
                bx = gx
                vh = gy
                vbx = gz
            else:
                vbx = gx
                vh = gy
                bx = gz
            tid = T.get_thread_binding(0)
            kh = vh // R
            r_idx = vh - kh * R
            v0 = vbx * BV
            bx64 = T.Cast("int64", bx)

            q_sh = T.alloc_shared((K_PAD,), accum)
            k_sh = T.alloc_shared((K_PAD,), accum)
            v_sh = T.alloc_shared((BV,), accum)
            delta_sh = T.alloc_shared((BV,), accum)
            out_sh = T.alloc_shared((BV,), accum)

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

            beta_v = T.alloc_var(accum)
            exp_g_v = T.alloc_var(accum)

            beta_v = T.Cast(accum, Beta[bx, kh, r_idx])
            if has_decay:
                exp_g_v = T.exp(T.Cast(accum, Decay[bx, kh, r_idx]))
            else:
                exp_g_v = 1.0

            if not use_vec_state:
                for idx in T.serial(k_pad_iters):
                    pi = idx * threads + tid
                    if pi < K_PAD:
                        q_sh[pi] = 0.0
                        k_sh[pi] = 0.0

            for idx in T.serial(k_iters):
                ki = idx * threads + tid
                if ki < Kd:
                    q_sh[ki] = T.Cast(accum, Q[bx, kh, ki]) * scale
                    k_sh[ki] = T.Cast(accum, K[bx, kh, ki])

            for idx in T.serial(bv_iters):
                vj = idx * threads + tid
                if vj < BV:
                    vc = v0 + vj
                    if vc < Vd:
                        v_sh[vj] = T.Cast(accum, V[bx, kh, r_idx, vc])
                    else:
                        v_sh[vj] = 0.0
            T.sync_threads()

            if use_vec_state:
                T.copy(State[bx, vh, 0:Kd, v0 : v0 + BV], state_io)
                if state_is_f32:
                    for i, j in T.Parallel(Kd, BV):
                        s_val = state_io[i, j] * exp_g_v
                        state_io[i, j] = s_val
                        prod_f[i, j] = s_val * k_sh[i]
                    T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                    for j in T.Parallel(BV):
                        delta_sh[j] = (v_sh[j] - red_v_f[j]) * beta_v
                    T.sync_threads()
                    for i, j in T.Parallel(Kd, BV):
                        s_new = state_io[i, j] + k_sh[i] * delta_sh[j]
                        state_io[i, j] = s_new
                        prod_f[i, j] = s_new * q_sh[i]
                    T.copy(state_io, NewState[bx, vh, 0:Kd, v0 : v0 + BV])
                else:
                    for i, j in T.Parallel(Kd, BV):
                        s_val = T.Cast(accum, state_io[i, j]) * exp_g_v
                        state_f[i, j] = s_val
                        prod_f[i, j] = s_val * k_sh[i]
                    T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                    for j in T.Parallel(BV):
                        delta_sh[j] = (v_sh[j] - red_v_f[j]) * beta_v
                    T.sync_threads()
                    for i, j in T.Parallel(Kd, BV):
                        s_new = state_f[i, j] + k_sh[i] * delta_sh[j]
                        state_io[i, j] = T.Cast(state_ts, s_new)
                        prod_f[i, j] = s_new * q_sh[i]
                    T.copy(state_io, NewState[bx, vh, 0:Kd, v0 : v0 + BV])

                T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                for j in T.Parallel(BV):
                    out_sh[j] = red_v_f[j]
                T.sync_threads()
                for idx in T.serial(bv_iters):
                    vj = idx * threads + tid
                    if vj < BV:
                        Out[bx, vh, v0 + vj] = T.Cast(state_ts, out_sh[vj])
            else:
                for i, j in T.Parallel(K_PAD, BV):
                    vc = v0 + j
                    in_b = (i < Kd) & (vc < Vd)
                    si = T.min(i, Kd - 1)
                    sv = T.min(vc, Vd - 1)
                    raw_s = T.if_then_else(in_b, T.Cast(accum, State[bx64, vh, si, sv]), 0.0)
                    s_val = raw_s * exp_g_v
                    state_f[i, j] = s_val
                    prod_f[i, j] = s_val * k_sh[i]
                T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                for j in T.Parallel(BV):
                    delta_sh[j] = (v_sh[j] - red_v_f[j]) * beta_v
                T.sync_threads()
                for i, j in T.Parallel(K_PAD, BV):
                    vc = v0 + j
                    s_new = state_f[i, j] + k_sh[i] * delta_sh[j]
                    prod_f[i, j] = s_new * q_sh[i]
                    if (i < Kd) & (vc < Vd):
                        NewState[bx64, vh, i, vc] = T.Cast(state_ts, s_new)
                T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                for j in T.Parallel(BV):
                    out_sh[j] = red_v_f[j]
                T.sync_threads()
                for idx in T.serial(bv_iters):
                    vj = idx * threads + tid
                    if vj < BV:
                        vc = v0 + vj
                        if vc < Vd:
                            Out[bx, vh, vc] = T.Cast(state_ts, out_sh[vj])

    return gdr_grouped_decode


def make_gdn_conv_decode_fused_prim_func(
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    d_conv: int,
    conv_in_dtype,
    b_dtype,
    a_dtype,
    weight_dtype,
    conv_pool_dtype,
    rec_pool_dtype,
    alog_dtype,
    dt_bias_dtype,
    conv_out_dtype,
    out_dtype,
    use_qk_l2norm: bool,
    apply_silu: bool,
    swap_grid: bool = False,
    use_int64_rec_idx: bool = False,
    predicate_skip: bool = False,
):
    """Build Path A single-launch mega-fused GDN conv + decode ``@T.prim_func``.

    Used when ``num_tokens * n_kq >= 2048`` (e.g. ``B >= 128`` at ``n_kq = 16``).
    Grid: ``(n_kq, NT)`` (swapped to ``(NT, n_kq)`` when ``swap_grid=True``).
    Each CTA owns one ``(t, kh)`` group and all ``RATIO = n_v // n_kq`` value
    heads, hoisting each value head's depthwise conv1d across all threads into
    ``v_all_sh`` once before iterating ``BV = 16`` register-tiled state passes
    (halving register pressure for 2x SM occupancy while keeping 128-bit
    ``T.copy`` coalescing). Aliases both ``conv_pool`` and ``recurrent_pool``
    in place with zero cross-CTA races and zero intermediate HBM buffers.

    When ``predicate_skip=True``, tokens with sentinel ``Slots[tx] == -2``
    early-exit without touching ``Out``, ``NewConvPool``, or ``NewRecPool``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={4: 1, 5: 2}``):
        Inputs (0..9): ``(ConvInput, BRaw, ARaw, ConvWeight, ConvPool, RecPool,
        ALog, DtBias, Slots, Init)``
        Outputs (0..2): ``(Out [NT, n_v, d_v] out_ts, NewConvPool, NewRecPool)``
    """
    cin_ts = _dtype_str(conv_in_dtype)
    b_ts = _dtype_str(b_dtype)
    a_ts = _dtype_str(a_dtype)
    w_ts = _dtype_str(weight_dtype)
    cp_ts = _dtype_str(conv_pool_dtype)
    rec_ts = _dtype_str(rec_pool_dtype)
    alog_ts = _dtype_str(alog_dtype)
    dt_ts = _dtype_str(dt_bias_dtype)
    cout_ts = _dtype_str(conv_out_dtype)
    out_ts = _dtype_str(out_dtype)
    accum = "float32"

    Hk = int(n_kq)
    Hv = int(n_v)
    RATIO = Hv // Hk
    Kd = int(d_k)
    Vd = int(d_v)
    W = int(d_conv)
    KEY_DIM = Hk * Kd
    CONV_DIM = 2 * KEY_DIM + Hv * Vd

    NT = tilelang_dynamic("NT", "int32")
    NS_C = tilelang_dynamic("NS_C", "int32")
    NS_R = tilelang_dynamic("NS_R", "int32")

    BV, threads, use_vec_state = _resolve_vec_tiling(Kd, Vd, rec_ts, 16, bool(use_int64_rec_idx))
    NUM_V_TILES = (Vd + BV - 1) // BV
    V_PAD = NUM_V_TILES * BV
    K_PAD = Kd if use_vec_state else max(16, _next_pow2(Kd))
    k_iters = (Kd + threads - 1) // threads
    k_pad_iters = (K_PAD + threads - 1) // threads
    v_zero_iters = (Vd + threads - 1) // threads
    v_pad_iters = (V_PAD + threads - 1) // threads
    bv_iters = (BV + threads - 1) // threads
    grid_x = NT if swap_grid else Hk
    grid_y = Hk if swap_grid else NT
    scale = 1.0 / math.sqrt(Kd)
    rec_is_f32 = rec_ts == "float32"
    round_conv_out = cout_ts != "float32"
    red_steps = int(threads).bit_length() - 1

    @T.prim_func
    def gdn_conv_decode_fused(
        ConvInput: T.Tensor((NT, CONV_DIM), cin_ts),
        BRaw: T.Tensor((NT, Hv), b_ts),
        ARaw: T.Tensor((NT, Hv), a_ts),
        ConvWeight: T.Tensor((CONV_DIM, W), w_ts),
        ConvPool: T.Tensor((NS_C, CONV_DIM, W), cp_ts),
        RecPool: T.Tensor((NS_R, Hv, Kd, Vd), rec_ts),
        ALog: T.Tensor((Hv,), alog_ts),
        DtBias: T.Tensor((Hv,), dt_ts),
        Slots: T.Tensor((NT,), "int32"),
        Init: T.Tensor((NT,), "int32"),
        Out: T.Tensor((NT, Hv, Vd), out_ts),
        NewConvPool: T.Tensor((NS_C, CONV_DIM, W), cp_ts),
        NewRecPool: T.Tensor((NS_R, Hv, Kd, Vd), rec_ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=threads) as (bx, by):
            if swap_grid:
                tx = bx
                kh = by
            else:
                kh = bx
                tx = by
            tid = T.get_thread_binding(0)

            q_sh = T.alloc_shared((K_PAD,), accum)
            k_sh = T.alloc_shared((K_PAD,), accum)
            v_all_sh = T.alloc_shared((V_PAD,), accum)
            delta_sh = T.alloc_shared((BV,), accum)
            out_sh = T.alloc_shared((BV,), accum)
            if use_qk_l2norm:
                red_q_sh = T.alloc_shared((threads,), accum)
                red_k_sh = T.alloc_shared((threads,), accum)
                inv_sh = T.alloc_shared((2,), accum)

            q_taps_loc = T.alloc_local((W,), accum)
            k_taps_loc = T.alloc_local((W,), accum)
            v_taps_loc = T.alloc_local((W,), accum)

            if use_vec_state:
                state_io = T.alloc_fragment((Kd, BV), rec_ts)
                if not rec_is_f32:
                    state_f = T.alloc_fragment((Kd, BV), accum)
                prod_f = T.alloc_fragment((Kd, BV), accum)
                red_v_f = T.alloc_fragment((BV,), accum)
            else:
                state_f = T.alloc_fragment((K_PAD, BV), accum)
                prod_f = T.alloc_fragment((K_PAD, BV), accum)
                red_v_f = T.alloc_fragment((BV,), accum)

            slot_v = T.alloc_var("int32")
            eff_slots_v = T.alloc_var("int32")
            live_v = T.alloc_var("int32")
            dead_v = T.alloc_var("int32")
            safe_slot_v = T.alloc_var("int32")
            has_init_v = T.alloc_var("int32")

            q_mix_v = T.alloc_var(accum)
            k_mix_v = T.alloc_var(accum)
            v_mix_v = T.alloc_var(accum)
            eb_v = T.alloc_var(accum)
            b_val = T.alloc_var(accum)
            beta_v = T.alloc_var(accum)
            a_val = T.alloc_var(accum)
            sp_val = T.alloc_var(accum)
            exp_g_v = T.alloc_var(accum)
            if use_qk_l2norm:
                sq_q_v = T.alloc_var(accum)
                sq_k_v = T.alloc_var(accum)

            eff_slots_v = T.min(NS_C, NS_R)
            slot_v = T.Cast("int32", Slots[tx])
            live_v = T.if_then_else((slot_v >= 0) & (slot_v < eff_slots_v), 1, 0)
            if predicate_skip:
                dead_v = T.if_then_else((live_v == 0) & (slot_v != -2), 1, 0)
            else:
                dead_v = 1 - live_v
            safe_slot_v = T.if_then_else(live_v != 0, slot_v, 0)
            has_init_v = T.if_then_else((live_v != 0) & (T.Cast("int32", Init[tx]) != 0), 1, 0)
            slot64 = T.Cast("int64", safe_slot_v)

            # Out-of-range / padding token: output zeros for all group heads, touch neither pool.
            for _d in T.serial(dead_v):
                for r in T.serial(RATIO):
                    vh_d = kh * RATIO + r
                    for idx in T.serial(v_zero_iters):
                        vc = idx * threads + tid
                        if vc < Vd:
                            Out[tx, vh_d, vc] = T.Cast(out_ts, 0.0)

            # Active token: Q/K conv1d + optional SiLU + exact FP32 L2-norm + grouped recurrence.
            for _run in T.serial(live_v):
                if not use_vec_state:
                    for idx in T.serial(k_pad_iters):
                        pi = idx * threads + tid
                        if pi < K_PAD:
                            q_sh[pi] = 0.0
                            k_sh[pi] = 0.0

                if use_qk_l2norm:
                    sq_q_v = 0.0
                    sq_k_v = 0.0

                # Stage 1: Q and K causal conv1d + in-place ConvPool shift (computed ONCE per group!).
                for idx in T.serial(k_iters):
                    ki = idx * threads + tid
                    if ki < Kd:
                        ch_q = kh * Kd + ki
                        ch_k = KEY_DIM + ch_q
                        if W > 1:
                            for w_idx in T.unroll(W - 1):
                                q_taps_loc[w_idx] = T.if_then_else(
                                    has_init_v != 0,
                                    T.Cast(accum, ConvPool[slot64, ch_q, w_idx + 1]),
                                    0.0,
                                )
                                k_taps_loc[w_idx] = T.if_then_else(
                                    has_init_v != 0,
                                    T.Cast(accum, ConvPool[slot64, ch_k, w_idx + 1]),
                                    0.0,
                                )
                        q_taps_loc[W - 1] = T.Cast(accum, ConvInput[tx, ch_q])
                        k_taps_loc[W - 1] = T.Cast(accum, ConvInput[tx, ch_k])
                    # Unconditional barrier before aliased write prevents __restrict__ load/store reordering.
                    T.sync_threads()
                    if ki < Kd:
                        ch_q = kh * Kd + ki
                        ch_k = KEY_DIM + ch_q
                        for w_idx in T.unroll(W):
                            NewConvPool[slot64, ch_q, w_idx] = T.Cast(cp_ts, q_taps_loc[w_idx])
                            NewConvPool[slot64, ch_k, w_idx] = T.Cast(cp_ts, k_taps_loc[w_idx])

                        q_mix_v = q_taps_loc[0] * T.Cast(accum, ConvWeight[ch_q, 0])
                        k_mix_v = k_taps_loc[0] * T.Cast(accum, ConvWeight[ch_k, 0])
                        if W > 1:
                            for w_idx in T.unroll(W - 1):
                                q_mix_v = q_mix_v + q_taps_loc[w_idx + 1] * T.Cast(accum, ConvWeight[ch_q, w_idx + 1])
                                k_mix_v = k_mix_v + k_taps_loc[w_idx + 1] * T.Cast(accum, ConvWeight[ch_k, w_idx + 1])

                        if apply_silu:
                            if q_mix_v >= 0.0:
                                q_mix_v = q_mix_v / (1.0 + T.exp(-q_mix_v))
                            else:
                                eb_v = T.exp(q_mix_v)
                                q_mix_v = (q_mix_v * eb_v) / (1.0 + eb_v)
                            if k_mix_v >= 0.0:
                                k_mix_v = k_mix_v / (1.0 + T.exp(-k_mix_v))
                            else:
                                eb_v = T.exp(k_mix_v)
                                k_mix_v = (k_mix_v * eb_v) / (1.0 + eb_v)

                        if round_conv_out:
                            q_mix_v = T.Cast(accum, T.Cast(cout_ts, q_mix_v))
                            k_mix_v = T.Cast(accum, T.Cast(cout_ts, k_mix_v))
                        q_sh[ki] = q_mix_v
                        k_sh[ki] = k_mix_v
                        if use_qk_l2norm:
                            sq_q_v = sq_q_v + q_mix_v * q_mix_v
                            sq_k_v = sq_k_v + k_mix_v * k_mix_v
                T.sync_threads()

                # Stage 2: Exact FP32 L2-norm + query scaling (d_k ** -0.5).
                if use_qk_l2norm:
                    red_q_sh[tid] = sq_q_v
                    red_k_sh[tid] = sq_k_v
                    T.sync_threads()
                    for shift in T.unroll(red_steps):
                        stride = (threads // 2) >> shift
                        if tid < stride:
                            red_q_sh[tid] = red_q_sh[tid] + red_q_sh[tid + stride]
                            red_k_sh[tid] = red_k_sh[tid] + red_k_sh[tid + stride]
                        T.sync_threads()
                    if tid == 0:
                        inv_sh[0] = (1.0 / T.sqrt(red_q_sh[0] + 1e-6)) * scale
                        inv_sh[1] = 1.0 / T.sqrt(red_k_sh[0] + 1e-6)
                    T.sync_threads()

                    inv_q = inv_sh[0]
                    inv_k = inv_sh[1]
                    for idx in T.serial(k_iters):
                        ki = idx * threads + tid
                        if ki < Kd:
                            q_sh[ki] = q_sh[ki] * inv_q
                            k_sh[ki] = k_sh[ki] * inv_k
                else:
                    for idx in T.serial(k_iters):
                        ki = idx * threads + tid
                        if ki < Kd:
                            q_sh[ki] = q_sh[ki] * scale
                T.sync_threads()

                # Stage 3: Loop over all RATIO value heads sharing (q_sh, k_sh).
                for r in T.serial(RATIO):
                    vh = kh * RATIO + r
                    b_val = T.Cast(accum, BRaw[tx, vh])
                    if b_val >= 0.0:
                        beta_v = 1.0 / (1.0 + T.exp(-b_val))
                    else:
                        eb_v = T.exp(b_val)
                        beta_v = eb_v / (1.0 + eb_v)

                    a_val = T.Cast(accum, ARaw[tx, vh]) + T.Cast(accum, DtBias[vh])
                    if a_val > 0.0:
                        sp_val = a_val + T.log(1.0 + T.exp(-a_val))
                    else:
                        sp_val = T.log(1.0 + T.exp(a_val))
                    exp_g_v = T.exp(-T.exp(T.Cast(accum, ALog[vh])) * sp_val)

                    # Hoisted full-width V depthwise conv1d + in-place ConvPool shift (1 pass over all threads).
                    for idx in T.serial(v_pad_iters):
                        vc = idx * threads + tid
                        if vc < Vd:
                            ch_v = 2 * KEY_DIM + vh * Vd + vc
                            if W > 1:
                                for w_idx in T.unroll(W - 1):
                                    v_taps_loc[w_idx] = T.if_then_else(
                                        has_init_v != 0,
                                        T.Cast(accum, ConvPool[slot64, ch_v, w_idx + 1]),
                                        0.0,
                                    )
                            v_taps_loc[W - 1] = T.Cast(accum, ConvInput[tx, ch_v])
                        T.sync_threads()
                        if vc < Vd:
                            ch_v = 2 * KEY_DIM + vh * Vd + vc
                            for w_idx in T.unroll(W):
                                NewConvPool[slot64, ch_v, w_idx] = T.Cast(cp_ts, v_taps_loc[w_idx])
                            v_mix_v = v_taps_loc[0] * T.Cast(accum, ConvWeight[ch_v, 0])
                            if W > 1:
                                for w_idx in T.unroll(W - 1):
                                    v_mix_v = v_mix_v + v_taps_loc[w_idx + 1] * T.Cast(
                                        accum, ConvWeight[ch_v, w_idx + 1]
                                    )
                            if apply_silu:
                                if v_mix_v >= 0.0:
                                    v_mix_v = v_mix_v / (1.0 + T.exp(-v_mix_v))
                                else:
                                    eb_v = T.exp(v_mix_v)
                                    v_mix_v = (v_mix_v * eb_v) / (1.0 + eb_v)
                            if round_conv_out:
                                v_mix_v = T.Cast(accum, T.Cast(cout_ts, v_mix_v))
                            v_all_sh[vc] = v_mix_v
                        elif vc < V_PAD:
                            v_all_sh[vc] = 0.0
                    T.sync_threads()

                    for vt in T.serial(NUM_V_TILES):
                        v0 = vt * BV

                        if use_vec_state:
                            for i, j in T.Parallel(Kd, BV):
                                state_io[i, j] = T.Cast(rec_ts, 0.0)
                            for _rd in T.serial(has_init_v):
                                T.copy(RecPool[safe_slot_v, vh, 0:Kd, v0 : v0 + BV], state_io)

                            if rec_is_f32:
                                for i, j in T.Parallel(Kd, BV):
                                    s_val = state_io[i, j] * exp_g_v
                                    state_io[i, j] = s_val
                                    prod_f[i, j] = s_val * k_sh[i]
                                T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                                for j in T.Parallel(BV):
                                    delta_sh[j] = (v_all_sh[v0 + j] - red_v_f[j]) * beta_v
                                T.sync_threads()
                                for i, j in T.Parallel(Kd, BV):
                                    s_new = state_io[i, j] + k_sh[i] * delta_sh[j]
                                    state_io[i, j] = s_new
                                    prod_f[i, j] = s_new * q_sh[i]
                                T.copy(state_io, NewRecPool[safe_slot_v, vh, 0:Kd, v0 : v0 + BV])
                            else:
                                for i, j in T.Parallel(Kd, BV):
                                    s_val = T.Cast(accum, state_io[i, j]) * exp_g_v
                                    state_f[i, j] = s_val
                                    prod_f[i, j] = s_val * k_sh[i]
                                T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                                for j in T.Parallel(BV):
                                    delta_sh[j] = (v_all_sh[v0 + j] - red_v_f[j]) * beta_v
                                T.sync_threads()
                                for i, j in T.Parallel(Kd, BV):
                                    s_new = state_f[i, j] + k_sh[i] * delta_sh[j]
                                    state_io[i, j] = T.Cast(rec_ts, s_new)
                                    prod_f[i, j] = s_new * q_sh[i]
                                T.copy(state_io, NewRecPool[safe_slot_v, vh, 0:Kd, v0 : v0 + BV])

                            T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                            for j in T.Parallel(BV):
                                out_sh[j] = red_v_f[j]
                            T.sync_threads()
                            for idx in T.serial(bv_iters):
                                vj = idx * threads + tid
                                if vj < BV:
                                    Out[tx, vh, v0 + vj] = T.Cast(out_ts, out_sh[vj])
                        else:
                            for i, j in T.Parallel(K_PAD, BV):
                                vc = v0 + j
                                in_b = (i < Kd) & (vc < Vd)
                                si = T.min(i, Kd - 1)
                                sv = T.min(vc, Vd - 1)
                                raw_s = T.if_then_else(
                                    in_b & (has_init_v != 0),
                                    T.Cast(accum, RecPool[slot64, vh, si, sv]),
                                    0.0,
                                )
                                s_val = raw_s * exp_g_v
                                state_f[i, j] = s_val
                                prod_f[i, j] = s_val * k_sh[i]
                            T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                            for j in T.Parallel(BV):
                                delta_sh[j] = (v_all_sh[v0 + j] - red_v_f[j]) * beta_v
                            T.sync_threads()
                            for i, j in T.Parallel(K_PAD, BV):
                                vc = v0 + j
                                s_new = state_f[i, j] + k_sh[i] * delta_sh[j]
                                prod_f[i, j] = s_new * q_sh[i]
                                if (i < Kd) & (vc < Vd):
                                    NewRecPool[slot64, vh, i, vc] = T.Cast(rec_ts, s_new)
                            T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                            for j in T.Parallel(BV):
                                out_sh[j] = red_v_f[j]
                            T.sync_threads()
                            for idx in T.serial(bv_iters):
                                vj = idx * threads + tid
                                if vj < BV:
                                    vc = v0 + vj
                                    if vc < Vd:
                                        Out[tx, vh, vc] = T.Cast(out_ts, out_sh[vj])

    return gdn_conv_decode_fused


def make_gdn_conv_step_prim_func(
    *,
    conv_dim: int,
    d_conv: int,
    conv_in_dtype,
    weight_dtype,
    conv_pool_dtype,
    conv_out_dtype,
    apply_silu: bool,
    block_c: int = 128,
    swap_grid: bool = False,
    predicate_skip: bool = False,
):
    """Build Path B Stage 1 race-free causal conv1d step ``@T.prim_func``.

    Grid: ``(ceildiv(conv_dim, block_c), NT)`` (swapped if ``swap_grid=True``).
    Aliases ONLY ``ConvPool`` via ``input_output_aliases={2: 1}`` and emits an
    L2-resident ``PostConv [NT, conv_dim]`` tensor in ``conv_out_dtype``.

    Buffer contract (``out_idx=None``):
        Inputs (0..5): ``(ConvInput, ConvWeight, ConvPool, Slots, Init, Bounds)``
        Outputs (0..1): ``(PostConv [NT, conv_dim] cout_ts, NewConvPool)``
    """
    cin_ts = _dtype_str(conv_in_dtype)
    w_ts = _dtype_str(weight_dtype)
    cp_ts = _dtype_str(conv_pool_dtype)
    cout_ts = _dtype_str(conv_out_dtype)
    accum = "float32"

    CDIM = int(conv_dim)
    W = int(d_conv)
    BC = int(block_c)
    C_BLOCKS = (CDIM + BC - 1) // BC
    NT = tilelang_dynamic("NT", "int32")
    NS_C = tilelang_dynamic("NS_C", "int32")
    grid_x = NT if swap_grid else C_BLOCKS
    grid_y = C_BLOCKS if swap_grid else NT

    @T.prim_func
    def gdn_conv_step(
        ConvInput: T.Tensor((NT, CDIM), cin_ts),
        ConvWeight: T.Tensor((CDIM, W), w_ts),
        ConvPool: T.Tensor((NS_C, CDIM, W), cp_ts),
        Slots: T.Tensor((NT,), "int32"),
        Init: T.Tensor((NT,), "int32"),
        Bounds: T.Tensor((1,), "int32"),
        PostConv: T.Tensor((NT, CDIM), cout_ts),
        NewConvPool: T.Tensor((NS_C, CDIM, W), cp_ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=BC) as (bx, by):
            if swap_grid:
                tx = bx
                cx = by
            else:
                cx = bx
                tx = by
            tid = T.get_thread_binding(0)
            ch = cx * BC + tid

            taps_loc = T.alloc_local((W,), accum)
            mix_v = T.alloc_var(accum)
            eb_v = T.alloc_var(accum)

            eff_slots_v = T.alloc_var("int32")
            slot_v = T.alloc_var("int32")
            live_v = T.alloc_var("int32")
            safe_slot_v = T.alloc_var("int32")
            has_init_v = T.alloc_var("int32")

            eff_slots_v = T.Cast("int32", Bounds[0])
            slot_v = T.Cast("int32", Slots[tx])
            live_v = T.if_then_else((slot_v >= 0) & (slot_v < eff_slots_v), 1, 0)
            safe_slot_v = T.if_then_else(live_v != 0, slot_v, 0)
            has_init_v = T.if_then_else((live_v != 0) & (T.Cast("int32", Init[tx]) != 0), 1, 0)
            slot64 = T.Cast("int64", safe_slot_v)

            # Read carried taps BEFORE unconditional CTA barrier to eliminate __restrict__ alias hazard.
            if (live_v != 0) & (ch < CDIM):
                if W > 1:
                    for w_idx in T.unroll(W - 1):
                        taps_loc[w_idx] = T.if_then_else(
                            has_init_v != 0,
                            T.Cast(accum, ConvPool[slot64, ch, w_idx + 1]),
                            0.0,
                        )
                taps_loc[W - 1] = T.Cast(accum, ConvInput[tx, ch])

            T.sync_threads()

            if ch < CDIM:
                if live_v != 0:
                    for w_idx in T.unroll(W):
                        NewConvPool[slot64, ch, w_idx] = T.Cast(cp_ts, taps_loc[w_idx])
                    mix_v = taps_loc[0] * T.Cast(accum, ConvWeight[ch, 0])
                    if W > 1:
                        for w_idx in T.unroll(W - 1):
                            mix_v = mix_v + taps_loc[w_idx + 1] * T.Cast(accum, ConvWeight[ch, w_idx + 1])
                    if apply_silu:
                        if mix_v >= 0.0:
                            mix_v = mix_v / (1.0 + T.exp(-mix_v))
                        else:
                            eb_v = T.exp(mix_v)
                            mix_v = (mix_v * eb_v) / (1.0 + eb_v)
                    PostConv[tx, ch] = T.Cast(cout_ts, mix_v)
                else:
                    if not predicate_skip:
                        PostConv[tx, ch] = T.Cast(cout_ts, 0.0)
                    elif slot_v != -2:
                        PostConv[tx, ch] = T.Cast(cout_ts, 0.0)

    return gdn_conv_step


def make_gdn_packed_decode_vtiled_prim_func(
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    conv_out_dtype,
    b_dtype,
    a_dtype,
    rec_pool_dtype,
    alog_dtype,
    dt_bias_dtype,
    out_dtype,
    use_qk_l2norm: bool,
    swap_grid: bool = False,
    use_int64_rec_idx: bool = False,
    predicate_skip: bool = False,
):
    """Build Path B Stage 2 V-tiled GDN recurrence ``@T.prim_func`` (``BV = 16``).

    Grid: ``(ceildiv(d_v, BV), n_v, NT)`` with ``BV = 16`` (256 CTAs at
    ``B = 1, n_v = 32, d_v = 128`` on 148 B300 SMs!). Aliases ONLY ``RecPool``
    via ``input_output_aliases={3: 1}`` with zero cross-CTA races and 128-bit
    ``T.copy`` state streaming.

    Buffer contract (``out_idx=None``):
        Inputs (0..8): ``(PostConv, BRaw, ARaw, RecPool, ALog, DtBias, Slots,
        Init, Bounds)``
        Outputs (0..1): ``(Out [NT, n_v, d_v] out_ts, NewRecPool)``
    """
    cout_ts = _dtype_str(conv_out_dtype)
    b_ts = _dtype_str(b_dtype)
    a_ts = _dtype_str(a_dtype)
    rec_ts = _dtype_str(rec_pool_dtype)
    alog_ts = _dtype_str(alog_dtype)
    dt_ts = _dtype_str(dt_bias_dtype)
    out_ts = _dtype_str(out_dtype)
    accum = "float32"

    Hk = int(n_kq)
    Hv = int(n_v)
    RATIO = Hv // Hk
    Kd = int(d_k)
    Vd = int(d_v)
    KEY_DIM = Hk * Kd
    CONV_DIM = 2 * KEY_DIM + Hv * Vd

    NT = tilelang_dynamic("NT", "int32")
    NS_R = tilelang_dynamic("NS_R", "int32")

    BV, threads, use_vec_state = _resolve_vec_tiling(Kd, Vd, rec_ts, 16, bool(use_int64_rec_idx))
    NUM_V_TILES = (Vd + BV - 1) // BV
    K_PAD = Kd if use_vec_state else max(16, _next_pow2(Kd))
    k_iters = (Kd + threads - 1) // threads
    k_pad_iters = (K_PAD + threads - 1) // threads
    bv_iters = (BV + threads - 1) // threads
    grid_x = NT if swap_grid else NUM_V_TILES
    grid_y = Hv
    grid_z = NUM_V_TILES if swap_grid else NT
    scale = 1.0 / math.sqrt(Kd)
    rec_is_f32 = rec_ts == "float32"
    red_steps = int(threads).bit_length() - 1

    @T.prim_func
    def gdn_packed_decode_vtiled(
        PostConv: T.Tensor((NT, CONV_DIM), cout_ts),
        BRaw: T.Tensor((NT, Hv), b_ts),
        ARaw: T.Tensor((NT, Hv), a_ts),
        RecPool: T.Tensor((NS_R, Hv, Kd, Vd), rec_ts),
        ALog: T.Tensor((Hv,), alog_ts),
        DtBias: T.Tensor((Hv,), dt_ts),
        Slots: T.Tensor((NT,), "int32"),
        Init: T.Tensor((NT,), "int32"),
        Bounds: T.Tensor((1,), "int32"),
        Out: T.Tensor((NT, Hv, Vd), out_ts),
        NewRecPool: T.Tensor((NS_R, Hv, Kd, Vd), rec_ts),
    ):
        with T.Kernel(grid_x, grid_y, grid_z, threads=threads) as (gx, gy, gz):
            if swap_grid:
                tx = gx
                vh = gy
                vbx = gz
            else:
                vbx = gx
                vh = gy
                tx = gz
            tid = T.get_thread_binding(0)
            kh = vh // RATIO
            v0 = vbx * BV

            q_sh = T.alloc_shared((K_PAD,), accum)
            k_sh = T.alloc_shared((K_PAD,), accum)
            v_sh = T.alloc_shared((BV,), accum)
            delta_sh = T.alloc_shared((BV,), accum)
            out_sh = T.alloc_shared((BV,), accum)
            if use_qk_l2norm:
                red_q_sh = T.alloc_shared((threads,), accum)
                red_k_sh = T.alloc_shared((threads,), accum)
                inv_sh = T.alloc_shared((2,), accum)

            if use_vec_state:
                state_io = T.alloc_fragment((Kd, BV), rec_ts)
                if not rec_is_f32:
                    state_f = T.alloc_fragment((Kd, BV), accum)
                prod_f = T.alloc_fragment((Kd, BV), accum)
                red_v_f = T.alloc_fragment((BV,), accum)
            else:
                state_f = T.alloc_fragment((K_PAD, BV), accum)
                prod_f = T.alloc_fragment((K_PAD, BV), accum)
                red_v_f = T.alloc_fragment((BV,), accum)

            eff_slots_v = T.alloc_var("int32")
            slot_v = T.alloc_var("int32")
            live_v = T.alloc_var("int32")
            dead_v = T.alloc_var("int32")
            safe_slot_v = T.alloc_var("int32")
            has_init_v = T.alloc_var("int32")

            b_val = T.alloc_var(accum)
            eb_v = T.alloc_var(accum)
            beta_v = T.alloc_var(accum)
            a_val = T.alloc_var(accum)
            sp_val = T.alloc_var(accum)
            exp_g_v = T.alloc_var(accum)
            if use_qk_l2norm:
                sq_q_v = T.alloc_var(accum)
                sq_k_v = T.alloc_var(accum)

            eff_slots_v = T.Cast("int32", Bounds[0])
            slot_v = T.Cast("int32", Slots[tx])
            live_v = T.if_then_else((slot_v >= 0) & (slot_v < eff_slots_v), 1, 0)
            if predicate_skip:
                dead_v = T.if_then_else((live_v == 0) & (slot_v != -2), 1, 0)
            else:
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
                            Out[tx, vh, vc] = T.Cast(out_ts, 0.0)

            for _run in T.serial(live_v):
                if not use_vec_state:
                    for idx in T.serial(k_pad_iters):
                        pi = idx * threads + tid
                        if pi < K_PAD:
                            q_sh[pi] = 0.0
                            k_sh[pi] = 0.0

                if use_qk_l2norm:
                    sq_q_v = 0.0
                    sq_k_v = 0.0

                for idx in T.serial(k_iters):
                    ki = idx * threads + tid
                    if ki < Kd:
                        q_c = T.Cast(accum, PostConv[tx, kh * Kd + ki])
                        k_c = T.Cast(accum, PostConv[tx, KEY_DIM + kh * Kd + ki])
                        q_sh[ki] = q_c
                        k_sh[ki] = k_c
                        if use_qk_l2norm:
                            sq_q_v = sq_q_v + q_c * q_c
                            sq_k_v = sq_k_v + k_c * k_c

                for idx in T.serial(bv_iters):
                    vj = idx * threads + tid
                    if vj < BV:
                        vc = v0 + vj
                        if vc < Vd:
                            v_sh[vj] = T.Cast(accum, PostConv[tx, 2 * KEY_DIM + vh * Vd + vc])
                        else:
                            v_sh[vj] = 0.0
                T.sync_threads()

                if use_qk_l2norm:
                    red_q_sh[tid] = sq_q_v
                    red_k_sh[tid] = sq_k_v
                    T.sync_threads()
                    for shift in T.unroll(red_steps):
                        stride = (threads // 2) >> shift
                        if tid < stride:
                            red_q_sh[tid] = red_q_sh[tid] + red_q_sh[tid + stride]
                            red_k_sh[tid] = red_k_sh[tid] + red_k_sh[tid + stride]
                        T.sync_threads()
                    if tid == 0:
                        inv_sh[0] = (1.0 / T.sqrt(red_q_sh[0] + 1e-6)) * scale
                        inv_sh[1] = 1.0 / T.sqrt(red_k_sh[0] + 1e-6)
                    T.sync_threads()

                    inv_q = inv_sh[0]
                    inv_k = inv_sh[1]
                    for idx in T.serial(k_iters):
                        ki = idx * threads + tid
                        if ki < Kd:
                            q_sh[ki] = q_sh[ki] * inv_q
                            k_sh[ki] = k_sh[ki] * inv_k
                else:
                    for idx in T.serial(k_iters):
                        ki = idx * threads + tid
                        if ki < Kd:
                            q_sh[ki] = q_sh[ki] * scale
                T.sync_threads()

                b_val = T.Cast(accum, BRaw[tx, vh])
                if b_val >= 0.0:
                    beta_v = 1.0 / (1.0 + T.exp(-b_val))
                else:
                    eb_v = T.exp(b_val)
                    beta_v = eb_v / (1.0 + eb_v)

                a_val = T.Cast(accum, ARaw[tx, vh]) + T.Cast(accum, DtBias[vh])
                if a_val > 0.0:
                    sp_val = a_val + T.log(1.0 + T.exp(-a_val))
                else:
                    sp_val = T.log(1.0 + T.exp(a_val))
                exp_g_v = T.exp(-T.exp(T.Cast(accum, ALog[vh])) * sp_val)

                if use_vec_state:
                    for i, j in T.Parallel(Kd, BV):
                        state_io[i, j] = T.Cast(rec_ts, 0.0)
                    for _rd in T.serial(has_init_v):
                        T.copy(RecPool[safe_slot_v, vh, 0:Kd, v0 : v0 + BV], state_io)

                    if rec_is_f32:
                        for i, j in T.Parallel(Kd, BV):
                            s_val = state_io[i, j] * exp_g_v
                            state_io[i, j] = s_val
                            prod_f[i, j] = s_val * k_sh[i]
                        T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                        for j in T.Parallel(BV):
                            delta_sh[j] = (v_sh[j] - red_v_f[j]) * beta_v
                        T.sync_threads()
                        for i, j in T.Parallel(Kd, BV):
                            s_new = state_io[i, j] + k_sh[i] * delta_sh[j]
                            state_io[i, j] = s_new
                            prod_f[i, j] = s_new * q_sh[i]
                        T.copy(state_io, NewRecPool[safe_slot_v, vh, 0:Kd, v0 : v0 + BV])
                    else:
                        for i, j in T.Parallel(Kd, BV):
                            s_val = T.Cast(accum, state_io[i, j]) * exp_g_v
                            state_f[i, j] = s_val
                            prod_f[i, j] = s_val * k_sh[i]
                        T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                        for j in T.Parallel(BV):
                            delta_sh[j] = (v_sh[j] - red_v_f[j]) * beta_v
                        T.sync_threads()
                        for i, j in T.Parallel(Kd, BV):
                            s_new = state_f[i, j] + k_sh[i] * delta_sh[j]
                            state_io[i, j] = T.Cast(rec_ts, s_new)
                            prod_f[i, j] = s_new * q_sh[i]
                        T.copy(state_io, NewRecPool[safe_slot_v, vh, 0:Kd, v0 : v0 + BV])

                    T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                    for j in T.Parallel(BV):
                        out_sh[j] = red_v_f[j]
                    T.sync_threads()
                    for idx in T.serial(bv_iters):
                        vj = idx * threads + tid
                        if vj < BV:
                            Out[tx, vh, v0 + vj] = T.Cast(out_ts, out_sh[vj])
                else:
                    for i, j in T.Parallel(K_PAD, BV):
                        vc = v0 + j
                        in_b = (i < Kd) & (vc < Vd)
                        si = T.min(i, Kd - 1)
                        sv = T.min(vc, Vd - 1)
                        raw_s = T.if_then_else(
                            in_b & (has_init_v != 0),
                            T.Cast(accum, RecPool[slot64, vh, si, sv]),
                            0.0,
                        )
                        s_val = raw_s * exp_g_v
                        state_f[i, j] = s_val
                        prod_f[i, j] = s_val * k_sh[i]
                    T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                    for j in T.Parallel(BV):
                        delta_sh[j] = (v_sh[j] - red_v_f[j]) * beta_v
                    T.sync_threads()
                    for i, j in T.Parallel(K_PAD, BV):
                        vc = v0 + j
                        s_new = state_f[i, j] + k_sh[i] * delta_sh[j]
                        prod_f[i, j] = s_new * q_sh[i]
                        if (i < Kd) & (vc < Vd):
                            NewRecPool[slot64, vh, i, vc] = T.Cast(rec_ts, s_new)
                    T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                    for j in T.Parallel(BV):
                        out_sh[j] = red_v_f[j]
                    T.sync_threads()
                    for idx in T.serial(bv_iters):
                        vj = idx * threads + tid
                        if vj < BV:
                            vc = v0 + vj
                            if vc < Vd:
                                Out[tx, vh, vc] = T.Cast(out_ts, out_sh[vj])

    return gdn_packed_decode_vtiled


def make_decode_token_map_prim_func(
    *,
    mask_initial_state: bool,
    bsearch_steps: int = 16,
    force_decode: bool = False,
):
    """Build GPU-side CSR-to-token slot/init mapper for zero-sync predicated decode.

    When ``Distribution[0] != Distribution[2]`` (mixed/prefill batch), writes
    sentinel ``TokenSlots[t] = -2`` and ``TokenInit[t] = 0`` so downstream
    ``predicate_skip=True`` conv+GDN decode kernels early-exit without touching
    ``Out``, ``ConvPool``, or ``RecPool``.

    When ``Distribution[0] == Distribution[2]`` (pure decode), resolves each
    token's owning active request ``r < Distribution[2]`` via O(1) decode fast
    path or O(log NR) upper-bound binary search and emits either its valid pool
    slot in ``[0, eff_slots)`` or ``-1`` for padding / out-of-range slots.

    Grid: ``(ceildiv(NT, 128),)``.

    Buffer contract (``out_idx=None``):
        Inputs (0..4): ``(QueryStartLoc [NR+1], StateIndices [NR], Distribution [3],
        HasInitialState [NR], Bounds [1])``
        Outputs (0..1): ``(TokenSlots [NT], TokenInit [NT])``
    """
    NT = tilelang_dynamic("NT", "int32")
    NR = tilelang_dynamic("NR", "int32")
    NR_P1 = tilelang_dynamic("NR_P1", "int32")
    BSEARCH_STEPS = int(bsearch_steps)
    THREADS = 128

    @T.prim_func
    def gdn_decode_token_map(
        QueryStartLoc: T.Tensor((NR_P1,), "int32"),
        StateIndices: T.Tensor((NR,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        HasInitialState: T.Tensor((NR,), "int32"),
        Bounds: T.Tensor((1,), "int32"),
        TokenSlots: T.Tensor((NT,), "int32"),
        TokenInit: T.Tensor((NT,), "int32"),
    ):
        with T.Kernel(T.ceildiv(NT, THREADS), threads=THREADS) as (bx,):
            tid = T.get_thread_binding(0)
            tx = bx * THREADS + tid

            is_dec_v = T.alloc_var("int32")
            eff_slots_v = T.alloc_var("int32")
            num_valid_v = T.alloc_var("int32")
            q0_v = T.alloc_var("int32")
            qend_v = T.alloc_var("int32")
            lo_v = T.alloc_var("int32")
            hi_v = T.alloc_var("int32")
            mid_v = T.alloc_var("int32")
            r_v = T.alloc_var("int32")
            sr_v = T.alloc_var("int32")
            er_v = T.alloc_var("int32")
            slot_tmp = T.alloc_var("int32")
            out_slot_v = T.alloc_var("int32")
            out_init_v = T.alloc_var("int32")

            if tx < NT:
                if force_decode:
                    is_dec_v = 1
                else:
                    is_dec_v = T.if_then_else(
                        T.Cast("int32", Distribution[0]) == T.Cast("int32", Distribution[2]),
                        1,
                        0,
                    )
                if is_dec_v == 0:
                    TokenSlots[tx] = -2
                    TokenInit[tx] = 0
                else:
                    eff_slots_v = T.Cast("int32", Bounds[0])
                    num_valid_v = T.min(T.max(T.Cast("int32", Distribution[2]), 0), NR)
                    q0_v = T.min(T.max(T.Cast("int32", QueryStartLoc[0]), 0), NT)
                    qend_v = T.min(T.max(T.Cast("int32", QueryStartLoc[num_valid_v]), q0_v), NT)
                    out_slot_v = -1
                    out_init_v = 0
                    if (tx >= q0_v) & (tx < qend_v) & (num_valid_v > 0):
                        t_safe = T.min(tx, num_valid_v - 1)
                        fast_s0 = T.Cast("int32", QueryStartLoc[t_safe])
                        fast_s1 = T.Cast("int32", QueryStartLoc[t_safe + 1])
                        if (tx < num_valid_v) & (fast_s0 == tx) & (fast_s1 == tx + 1):
                            r_v = tx
                        else:
                            lo_v = 0
                            hi_v = num_valid_v
                            for _step in T.serial(BSEARCH_STEPS):
                                mid_v = (lo_v + hi_v) // 2
                                q_mid = T.Cast("int32", QueryStartLoc[T.min(mid_v, num_valid_v)])
                                go_right = (lo_v < hi_v) & (q_mid <= tx)
                                go_left = (lo_v < hi_v) & (q_mid > tx)
                                lo_v = T.if_then_else(go_right, mid_v + 1, lo_v)
                                hi_v = T.if_then_else(go_left, mid_v, hi_v)
                            r_v = T.min(T.max(lo_v - 1, 0), num_valid_v - 1)
                        sr_v = T.Cast("int32", QueryStartLoc[r_v])
                        er_v = T.Cast("int32", QueryStartLoc[r_v + 1])
                        slot_tmp = T.Cast("int32", StateIndices[r_v])
                        if (tx >= sr_v) & (tx < er_v) & (slot_tmp >= 0) & (slot_tmp < eff_slots_v):
                            out_slot_v = slot_tmp
                            if mask_initial_state:
                                out_init_v = T.if_then_else(T.Cast("int32", HasInitialState[r_v]) != 0, 1, 0)
                            else:
                                out_init_v = 1
                    TokenSlots[tx] = out_slot_v
                    TokenInit[tx] = out_init_v

    return gdn_decode_token_map
