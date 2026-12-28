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

"""Native Blackwell SM100 TileLang ``@T.prim_func`` kernel for ``ragged_kda_decode``.

Designed for peak 6-7 TB/s B300 HBM3e bandwidth across ``B = 1..128`` and
``H = 16..64, D = 64..128, V = 64..128``:

* **Adaptive V-tiled grid** ``(ceildiv(V, BV), H, NR)`` with dynamic ``(NR, NS)``:
  - Small/medium batches (``NR * H <= 512``): ``BV = 16, threads = 128`` ->
    at ``B = 1, H = 32, V = 128``, launches ``256`` CTAs saturating all 148 B300
    SMs with ``<= 56`` regs/thread and zero spilling.
  - Large batches (``NR * H > 512``): ``BV = 32, threads = 128`` -> halves
    redundant Q/K/Decay loads and L2-norm work while still launching ``>= 2,048``
    CTAs (``14-110`` CTAs/SM).
* **Full HBM latency hiding**: issues 128-bit ``LDG.E.128`` ``T.copy`` on
  ``RecState`` at CTA entry BEFORE Q/K/V/Beta/Decay loads, ``exp(g)``, and
  L2-norm so all vector math runs completely hidden in the shadow of HBM3e
  state-read latency.
* **In-place buffer aliasing + store overlap**: aliases ``RecState -> NewRecState``
  via ``input_output_aliases={5: 1}`` (zero full-pool copy!), streams updated
  state back via 128-bit ``STG.E.128`` ``T.copy``, and overlaps the store with
  the in-place ``q @ s`` output reduction.
* **Exact XLA numerical parity**: per-dtype Q/K L2-norm matching XLA ``l2norm``
  rounding boundaries, exact FP32 ``exp(g)`` and delta-rule arithmetic, exact
  zero output for invalid/OOB rows, and bit-exact preservation of untouched slots.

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
        raise TypeError(f"Unsupported dtype for tile-lang ragged_kda_decode: {dtype}")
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


def _resolve_decode_tiling(
    k_dim: int,
    v_dim: int,
    state_ts: str,
    use_int64_rec_idx: bool,
    large_batch: bool,
) -> tuple[int, int, bool]:
    """Return ``(bv, threads, use_vec_state)`` for ``ragged_kda_decode``.

    Uses ``BV = 16, threads = 128`` for small batches (saturating all 148 B300
    SMs even at ``B = 1, H = 32, V = 128`` -> 256 CTAs) and ``BV = 32, threads = 128``
    for large batches (``R * H > 512``, halving Q/K/Decay/L2-norm overhead).
    """
    kd = int(k_dim)
    vd = int(v_dim)
    state_elem_bytes = 4 if state_ts == "float32" else 2
    vec_elems = 16 // state_elem_bytes

    if large_batch and vd >= 32 and (vd % 32 == 0) and kd <= 128:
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


def make_ragged_kda_decode_prim_func(
    *,
    num_slots: int,
    num_heads: int,
    head_dim: int,
    v_dim: int,
    q_dtype,
    k_dtype,
    v_dtype,
    beta_dtype,
    decay_dtype,
    state_dtype,
    has_state_indices: bool,
    has_init_mask: bool,
    use_qk_l2norm: bool,
    large_batch: bool = False,
    swap_grid: bool = False,
):
    """Build Blackwell SM100 7 TB/s V-tiled ``ragged_kda_decode`` ``@T.prim_func``.

    Grid: ``T.Kernel(NUM_VB, H, NR, threads=threads)`` (swapped to
    ``(NR, H, NUM_VB)`` when ``swap_grid=True``).

    Buffer contract (``out_idx=None``, ``input_output_aliases={5: 1}``):
        Inputs (0..8): ``(Q, Key, Value, Beta, Decay, RecState, StateIndicesOrValid,
        Valid, HasInitOrValid)``
        Outputs (0..1): ``(Out [NR, H, V] fp32, NewRecState [NS, H, K, V] state_ts)``
    """
    q_ts = _dtype_str(q_dtype)
    k_ts = _dtype_str(k_dtype)
    v_ts = _dtype_str(v_dtype)
    beta_ts = _dtype_str(beta_dtype)
    decay_ts = _dtype_str(decay_dtype)
    state_ts = _dtype_str(state_dtype)
    accum = "float32"

    H = int(num_heads)
    Kd = int(head_dim)
    Vd = int(v_dim)
    NR = tilelang_dynamic("NR", "int32")
    NS = tilelang_dynamic("NS", "int32")

    use_int64_rec_idx = (int(num_slots) * H * Kd * Vd) >= 2_000_000_000
    BV, threads, use_vec_state = _resolve_decode_tiling(Kd, Vd, state_ts, use_int64_rec_idx, bool(large_batch))
    NUM_VB = (Vd + BV - 1) // BV
    K_PAD = Kd if use_vec_state else max(16, _next_pow2(Kd))
    K_SH_LEN = max(256, ((K_PAD + 255) // 256) * 256)
    RED_SH_LEN = max(256, 2 * threads)
    k_iters = (Kd + threads - 1) // threads
    k_pad_iters = (K_PAD + threads - 1) // threads
    bv_iters = (BV + threads - 1) // threads
    red_steps = int(threads).bit_length() - 1

    grid_x = NR if swap_grid else NUM_VB
    grid_z = NUM_VB if swap_grid else NR
    scale = 1.0 / math.sqrt(Kd)
    q_l2_eps = _l2_eps_for_dtype(q_ts)
    k_l2_eps = _l2_eps_for_dtype(k_ts)
    round_q_l2 = q_ts != "float32"
    round_k_l2 = k_ts != "float32"
    state_is_f32 = state_ts == "float32"

    @T.prim_func
    def ragged_kda_decode_kernel(
        Q: T.Tensor((NR, H, Kd), q_ts),
        Key: T.Tensor((NR, H, Kd), k_ts),
        Value: T.Tensor((NR, H, Vd), v_ts),
        Beta: T.Tensor((NR, H), beta_ts),
        Decay: T.Tensor((NR, H, Kd), decay_ts),
        RecState: T.Tensor((NS, H, Kd, Vd), state_ts),
        StateIndices: T.Tensor((NR,), "int32"),
        Valid: T.Tensor((NR,), "int32"),
        HasInit: T.Tensor((NR,), "int32"),
        Out: T.Tensor((NR, H, Vd), accum),
        NewRecState: T.Tensor((NS, H, Kd, Vd), state_ts),
    ):
        with T.Kernel(grid_x, H, grid_z, threads=threads) as (bx, hx, bz):
            if swap_grid:
                rx = bx
                vbx = bz
            else:
                vbx = bx
                rx = bz
            tid = T.get_thread_binding(0)
            v0 = vbx * BV

            # Every SMEM allocation is >= 1024B and an exact 1024B multiple for Blackwell SM100.
            # scratch_sh packs: [0..BV) v_sh, [64..64+BV) delta_sh, [128..128+BV) out_sh,
            # [192] inv_q, [193] inv_k.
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

            if has_state_indices:
                slot_v = T.Cast("int32", StateIndices[rx])
            else:
                slot_v = rx
            live_v = T.if_then_else((T.Cast("int32", Valid[rx]) != 0) & (slot_v >= 0) & (slot_v < NS), 1, 0)
            dead_v = 1 - live_v
            safe_slot_v = T.if_then_else(live_v != 0, slot_v, 0)
            if has_init_mask:
                has_init_v = T.if_then_else((live_v != 0) & (T.Cast("int32", HasInit[rx]) != 0), 1, 0)
            else:
                has_init_v = live_v
            slot64 = T.Cast("int64", safe_slot_v)

            # Inactive or OOB row: emit exact zero output, never touch RecState.
            for _d in T.serial(dead_v):
                for idx in T.serial(bv_iters):
                    vj = idx * threads + tid
                    if vj < BV:
                        vc = v0 + vj
                        if vc < Vd:
                            Out[rx, hx, vc] = 0.0

            # Active row: issue 128-bit State load FIRST so Q/K/V/Decay + L2-norm hide HBM latency.
            for _run in T.serial(live_v):
                if use_vec_state:
                    for i, j in T.Parallel(Kd, BV):
                        state_io[i, j] = T.Cast(state_ts, 0.0)
                    for _rd in T.serial(has_init_v):
                        T.copy(RecState[safe_slot_v, hx, 0:Kd, v0 : v0 + BV], state_io)
                else:
                    for idx in T.serial(k_pad_iters):
                        pi = idx * threads + tid
                        if pi < K_PAD:
                            q_sh[pi] = 0.0
                            k_sh[pi] = 0.0
                            eg_sh[pi] = 0.0

                beta_v = T.Cast(accum, Beta[rx, hx])
                if use_qk_l2norm:
                    sq_q_v = 0.0
                    sq_k_v = 0.0

                for idx in T.serial(k_iters):
                    ki = idx * threads + tid
                    if ki < Kd:
                        q_c = T.Cast(accum, Q[rx, hx, ki])
                        k_c = T.Cast(accum, Key[rx, hx, ki])
                        q_sh[ki] = q_c
                        k_sh[ki] = k_c
                        eg_sh[ki] = T.exp(T.Cast(accum, Decay[rx, hx, ki]))
                        if use_qk_l2norm:
                            if round_q_l2:
                                sq_q_v = sq_q_v + T.Cast(accum, T.Cast(q_ts, q_c * q_c))
                            else:
                                sq_q_v = sq_q_v + q_c * q_c
                            if round_k_l2:
                                sq_k_v = sq_k_v + T.Cast(accum, T.Cast(k_ts, k_c * k_c))
                            else:
                                sq_k_v = sq_k_v + k_c * k_c

                for idx in T.serial(bv_iters):
                    vj = idx * threads + tid
                    if vj < BV:
                        vc = v0 + vj
                        scratch_sh[vj] = T.if_then_else(vc < Vd, T.Cast(accum, Value[rx, hx, T.min(vc, Vd - 1)]), 0.0)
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
                        if round_q_l2:
                            q_tot = T.Cast(accum, T.Cast(q_ts, red_sh[0]))
                            q_den = T.Cast(accum, T.Cast(q_ts, q_tot + q_l2_eps))
                            scratch_sh[192] = T.Cast(accum, T.Cast(q_ts, 1.0 / T.sqrt(q_den)))
                        else:
                            scratch_sh[192] = 1.0 / T.sqrt(red_sh[0] + q_l2_eps)
                        if round_k_l2:
                            k_tot = T.Cast(accum, T.Cast(k_ts, red_sh[threads]))
                            k_den = T.Cast(accum, T.Cast(k_ts, k_tot + k_l2_eps))
                            scratch_sh[193] = T.Cast(accum, T.Cast(k_ts, 1.0 / T.sqrt(k_den)))
                        else:
                            scratch_sh[193] = 1.0 / T.sqrt(red_sh[threads] + k_l2_eps)
                    T.sync_threads()

                    inv_q = scratch_sh[192]
                    inv_k = scratch_sh[193]
                    for idx in T.serial(k_iters):
                        ki = idx * threads + tid
                        if ki < Kd:
                            if round_q_l2:
                                q_n = T.Cast(accum, T.Cast(q_ts, q_sh[ki] * inv_q))
                            else:
                                q_n = q_sh[ki] * inv_q
                            if round_k_l2:
                                k_n = T.Cast(accum, T.Cast(k_ts, k_sh[ki] * inv_k))
                            else:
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
                            Out[rx, hx, v0 + vj] = scratch_sh[128 + vj]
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
                                Out[rx, hx, vc] = scratch_sh[128 + vj]

    return ragged_kda_decode_kernel


__all__ = (
    "_resolve_decode_tiling",
    "make_ragged_kda_decode_prim_func",
)
