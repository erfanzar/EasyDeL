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

"""Native TileLang ``@T.prim_func`` kernels for ragged GDN v2 preprocessing and fallback.

Provides four TVM-FFI ``@T.prim_func`` builders using ``tilelang_dynamic``
dimensions so a single compiled cubin is reused across eSurge
``(num_tokens, num_requests, num_slots)`` buckets:

1. :func:`make_v2_sanitize_meta_prim_func`:
   Clamps ``query_start_loc`` past ``distribution[2]`` to ``query_start_loc[total]``
   and sanitizes inactive or out-of-range ``state_indices`` to ``-1`` (matching
   ``_xla_impl_fwd.py`` verbatim, where slot 0 is a normal valid slot).
2. :func:`make_v2_prep_qkv_gates_prim_func`:
   Single fused pass over ``mixed_qkv``, ``b``, ``a``, ``A_log``, and
   ``dt_bias`` that applies optional SiLU, splits Q/K/V, expands GQA heads
   (``n_v // n_kq``), computes ``beta = sigmoid(b)`` and
   ``decay = -exp(A_log) * softplus(a + dt_bias)`` in float32, and zeroes
   padding or invalid-slot token rows so their outputs are exact zero.
3. :func:`make_v2_mask_init_state_prim_func`:
   In-place (``input_output_aliases={0: 0}``) zeroing of recurrent state slots
   for active, non-empty, valid-slot requests whose ``has_initial_state`` is
   ``False`` when ``mask_initial_state=True``, leaving cached, inactive, empty,
   and unused pool slots untouched.
4. :func:`make_v2_serial_gdr_prim_func`:
   General warp-cooperative TileLang GDR recurrence for tiny or non-aligned
   ``(d_k, d_v)`` geometries outside the WY Tensor-Core / ``Dv``-tiled fast
   path (e.g. small unit-test dimensions like ``d_k=4, d_v=3``).

All kernels follow TileLang 0.1.9 + Blackwell SM100 lowering rules: no
``from __future__ import annotations``, every shared scalar copied to
``T.alloc_var`` before ``T.serial``/``if``, explicit ``tid``-strided loops,
no ``T.sync_threads()`` inside runtime ``if`` branches, and zero ``T.Parallel``
constant zero-fills on ``float16`` global buffers.
"""

import math

import jax.numpy as jnp
import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic


def _dtype_str(dtype) -> str:
    """Convert a supported floating-point dtype to its TileLang string name."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang ragged_gated_delta_rule_v2: {dtype}")
    return mapping[canonical]


def _next_pow2(x: int) -> int:
    """Return the smallest power of two >= ``max(1, x)``."""
    v = max(1, int(x))
    return 1 << (v - 1).bit_length()


def _resolve_decode_tiling(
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


def make_v2_decode_fused_prim_func(
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    apply_silu: bool,
    use_qk_l2norm: bool,
    mask_initial_state: bool,
    rt_dtype,
    state_dtype,
    preferred_bv: int = 16,
    bsearch_steps: int = 16,
    swap_grid: bool = False,
    use_int64_rec_idx: bool = False,
):
    """Build single-launch mega-fused ``ragged_gated_delta_rule_v2`` pure-decode ``@T.prim_func``.

    Replaces the 4-kernel decode sequence (``sanitize_meta`` + ``prep_qkv_gates`` +
    ``mask_init_state`` + ``rgdr_short_direct``) AND eliminates full-pool state dtype
    casts by operating directly on ``RecurrentState`` in its native ``state_dtype``
    with in-place ``input_output_aliases={3: 0}`` and 128-bit ``T.copy`` state
    streaming.

    Grid: ``(ceildiv(d_v, BV), n_v, NT)`` with ``BV = 16`` at low batch
    (256 CTAs at ``B = 1, n_v = 32, d_v = 128`` on 148 B300 SMs!) and ``BV = 32``
    at larger batches.

    Buffer contract (``out_idx=None``, ``input_output_aliases={3: 0}``):
        Inputs (0..9): ``(MixedQKV, B_raw, A_raw, RecurrentState, A_log, DtBias,
        QueryStartLoc, StateIndices, Distribution, HasInitialState)``
        Outputs (0..1): ``(NewRecurrentState, Out [NT, n_v * d_v] rt_ts)``
    """
    rt_ts = _dtype_str(rt_dtype)
    st_ts = _dtype_str(state_dtype)
    accum = "float32"

    H_KQ = int(n_kq)
    H_V = int(n_v)
    REPEAT = H_V // H_KQ
    DQ = int(d_k)
    DV = int(d_v)
    KEY_DIM = H_KQ * DQ
    MIXED_DIM = 2 * KEY_DIM + H_V * DV
    OUT_DIM = H_V * DV
    BSEARCH_STEPS = int(bsearch_steps)

    NT = tilelang_dynamic("NT", "int32")
    NS = tilelang_dynamic("NS", "int32")
    NR = tilelang_dynamic("NR", "int32")
    NR_P1 = tilelang_dynamic("NR_P1", "int32")

    BV, threads, use_vec_state = _resolve_decode_tiling(DQ, DV, st_ts, int(preferred_bv), bool(use_int64_rec_idx))
    NUM_V_TILES = (DV + BV - 1) // BV
    K_PAD = DQ if use_vec_state else max(16, _next_pow2(DQ))
    k_iters = (DQ + threads - 1) // threads
    k_pad_iters = (K_PAD + threads - 1) // threads
    bv_iters = (BV + threads - 1) // threads
    grid_x = NT if swap_grid else NUM_V_TILES
    grid_y = H_V
    grid_z = NUM_V_TILES if swap_grid else NT
    scale = 1.0 / math.sqrt(DQ)
    st_is_f32 = st_ts == "float32"
    round_silu = bool(apply_silu) and (rt_ts != "float32")
    red_steps = int(threads).bit_length() - 1

    @T.prim_func
    def rgdr_v2_decode_fused(
        MixedQKV: T.Tensor((NT, MIXED_DIM), rt_ts),
        B_raw: T.Tensor((NT, H_V), rt_ts),
        A_raw: T.Tensor((NT, H_V), rt_ts),
        RecurrentState: T.Tensor((NS, H_V, DQ, DV), st_ts),
        A_log: T.Tensor((H_V,), accum),
        DtBias: T.Tensor((H_V,), accum),
        QueryStartLoc: T.Tensor((NR_P1,), "int32"),
        StateIndices: T.Tensor((NR,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        HasInitialState: T.Tensor((NR,), "int32"),
        NewRecurrentState: T.Tensor((NS, H_V, DQ, DV), st_ts),
        Out: T.Tensor((NT, OUT_DIM), rt_ts),
    ):
        with T.Kernel(grid_x, grid_y, grid_z, threads=threads) as (gx, gy, gz):
            if swap_grid:
                tx = gx
                hx = gy
                vbx = gz
            else:
                vbx = gx
                hx = gy
                tx = gz
            tid = T.get_thread_binding(0)
            kq_h = hx // REPEAT
            v0 = vbx * BV

            meta_sh = T.alloc_shared((3,), "int32")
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
                state_io = T.alloc_fragment((DQ, BV), st_ts)
                if not st_is_f32:
                    state_f = T.alloc_fragment((DQ, BV), accum)
                prod_f = T.alloc_fragment((DQ, BV), accum)
                red_v_f = T.alloc_fragment((BV,), accum)
            else:
                state_f = T.alloc_fragment((K_PAD, BV), accum)
                prod_f = T.alloc_fragment((K_PAD, BV), accum)
                red_v_f = T.alloc_fragment((BV,), accum)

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
            tok_ok = T.alloc_var("int32")
            keep_tmp = T.alloc_var("int32")

            live_v = T.alloc_var("int32")
            dead_v = T.alloc_var("int32")
            safe_slot_v = T.alloc_var("int32")
            has_init_v = T.alloc_var("int32")

            qv = T.alloc_var(accum)
            kv = T.alloc_var(accum)
            vv = T.alloc_var(accum)
            eb_v = T.alloc_var(accum)
            b_val = T.alloc_var(accum)
            beta_v = T.alloc_var(accum)
            a_val = T.alloc_var(accum)
            sp_val = T.alloc_var(accum)
            exp_g_v = T.alloc_var(accum)
            if use_qk_l2norm:
                sq_q_v = T.alloc_var(accum)
                sq_k_v = T.alloc_var(accum)

            if tid == 0:
                num_valid_v = T.min(T.max(T.Cast("int32", Distribution[2]), 0), NR)
                q0_v = T.min(T.max(T.Cast("int32", QueryStartLoc[0]), 0), NT)
                qend_v = T.min(T.max(T.Cast("int32", QueryStartLoc[num_valid_v]), q0_v), NT)
                tok_ok = 0
                slot_tmp = 0
                keep_tmp = 1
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
                    if (tx >= sr_v) & (tx < er_v) & (slot_tmp >= 0) & (slot_tmp < NS):
                        tok_ok = 1
                        if mask_initial_state:
                            keep_tmp = T.if_then_else(T.Cast("int32", HasInitialState[r_v]) != 0, 1, 0)
                        else:
                            keep_tmp = 1
                    else:
                        slot_tmp = 0
                meta_sh[0] = tok_ok
                meta_sh[1] = slot_tmp
                meta_sh[2] = keep_tmp
            T.sync_threads()

            live_v = meta_sh[0]
            dead_v = 1 - live_v
            safe_slot_v = meta_sh[1]
            has_init_v = meta_sh[2]
            slot64 = T.Cast("int64", safe_slot_v)

            for _d in T.serial(dead_v):
                for idx in T.serial(bv_iters):
                    vj = idx * threads + tid
                    if vj < BV:
                        vc = v0 + vj
                        if vc < DV:
                            Out[tx, hx * DV + vc] = T.Cast(rt_ts, 0.0)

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

                q_base = kq_h * DQ
                k_base = KEY_DIM + kq_h * DQ
                v_base = 2 * KEY_DIM + hx * DV

                for idx in T.serial(k_iters):
                    ki = idx * threads + tid
                    if ki < DQ:
                        qv = T.Cast(accum, MixedQKV[tx, q_base + ki])
                        kv = T.Cast(accum, MixedQKV[tx, k_base + ki])
                        if apply_silu:
                            if qv >= 0.0:
                                qv = qv / (1.0 + T.exp(-qv))
                            else:
                                eb_v = T.exp(qv)
                                qv = (qv * eb_v) / (1.0 + eb_v)
                            if kv >= 0.0:
                                kv = kv / (1.0 + T.exp(-kv))
                            else:
                                eb_v = T.exp(kv)
                                kv = (kv * eb_v) / (1.0 + eb_v)
                            if round_silu:
                                qv = T.Cast(accum, T.Cast(rt_ts, qv))
                                kv = T.Cast(accum, T.Cast(rt_ts, kv))
                        q_sh[ki] = qv
                        k_sh[ki] = kv
                        if use_qk_l2norm:
                            sq_q_v = sq_q_v + qv * qv
                            sq_k_v = sq_k_v + kv * kv

                for idx in T.serial(bv_iters):
                    vj = idx * threads + tid
                    if vj < BV:
                        vc = v0 + vj
                        if vc < DV:
                            vv = T.Cast(accum, MixedQKV[tx, v_base + vc])
                            if apply_silu:
                                if vv >= 0.0:
                                    vv = vv / (1.0 + T.exp(-vv))
                                else:
                                    eb_v = T.exp(vv)
                                    vv = (vv * eb_v) / (1.0 + eb_v)
                                if round_silu:
                                    vv = T.Cast(accum, T.Cast(rt_ts, vv))
                            v_sh[vj] = vv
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
                        if ki < DQ:
                            q_sh[ki] = q_sh[ki] * inv_q
                            k_sh[ki] = k_sh[ki] * inv_k
                else:
                    for idx in T.serial(k_iters):
                        ki = idx * threads + tid
                        if ki < DQ:
                            q_sh[ki] = q_sh[ki] * scale
                T.sync_threads()

                b_val = T.Cast(accum, B_raw[tx, hx])
                if b_val >= 0.0:
                    beta_v = 1.0 / (1.0 + T.exp(-b_val))
                else:
                    eb_v = T.exp(b_val)
                    beta_v = eb_v / (1.0 + eb_v)

                a_val = T.Cast(accum, A_raw[tx, hx]) + T.Cast(accum, DtBias[hx])
                if a_val > 0.0:
                    sp_val = a_val + T.log(1.0 + T.exp(-a_val))
                else:
                    sp_val = T.log(1.0 + T.exp(a_val))
                exp_g_v = T.exp(-T.exp(T.Cast(accum, A_log[hx])) * sp_val)

                if use_vec_state:
                    for i, j in T.Parallel(DQ, BV):
                        state_io[i, j] = T.Cast(st_ts, 0.0)
                    for _rd in T.serial(has_init_v):
                        T.copy(RecurrentState[safe_slot_v, hx, 0:DQ, v0 : v0 + BV], state_io)

                    if st_is_f32:
                        for i, j in T.Parallel(DQ, BV):
                            s_val = state_io[i, j] * exp_g_v
                            state_io[i, j] = s_val
                            prod_f[i, j] = s_val * k_sh[i]
                        T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                        for j in T.Parallel(BV):
                            delta_sh[j] = (v_sh[j] - red_v_f[j]) * beta_v
                        T.sync_threads()
                        for i, j in T.Parallel(DQ, BV):
                            s_new = state_io[i, j] + k_sh[i] * delta_sh[j]
                            state_io[i, j] = s_new
                            prod_f[i, j] = s_new * q_sh[i]
                        T.copy(state_io, NewRecurrentState[safe_slot_v, hx, 0:DQ, v0 : v0 + BV])
                    else:
                        for i, j in T.Parallel(DQ, BV):
                            s_val = T.Cast(accum, state_io[i, j]) * exp_g_v
                            state_f[i, j] = s_val
                            prod_f[i, j] = s_val * k_sh[i]
                        T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                        for j in T.Parallel(BV):
                            delta_sh[j] = (v_sh[j] - red_v_f[j]) * beta_v
                        T.sync_threads()
                        for i, j in T.Parallel(DQ, BV):
                            s_new = state_f[i, j] + k_sh[i] * delta_sh[j]
                            state_io[i, j] = T.Cast(st_ts, s_new)
                            prod_f[i, j] = s_new * q_sh[i]
                        T.copy(state_io, NewRecurrentState[safe_slot_v, hx, 0:DQ, v0 : v0 + BV])

                    T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                    for j in T.Parallel(BV):
                        out_sh[j] = red_v_f[j]
                    T.sync_threads()
                    for idx in T.serial(bv_iters):
                        vj = idx * threads + tid
                        if vj < BV:
                            Out[tx, hx * DV + v0 + vj] = T.Cast(rt_ts, out_sh[vj])
                else:
                    for i, j in T.Parallel(K_PAD, BV):
                        vc = v0 + j
                        in_b = (i < DQ) & (vc < DV)
                        si = T.min(i, DQ - 1)
                        sv = T.min(vc, DV - 1)
                        raw_s = T.if_then_else(
                            in_b & (has_init_v != 0),
                            T.Cast(accum, RecurrentState[slot64, hx, si, sv]),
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
                        if (i < DQ) & (vc < DV):
                            NewRecurrentState[slot64, hx, i, vc] = T.Cast(st_ts, s_new)
                    T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                    for j in T.Parallel(BV):
                        out_sh[j] = red_v_f[j]
                    T.sync_threads()
                    for idx in T.serial(bv_iters):
                        vj = idx * threads + tid
                        if vj < BV:
                            vc = v0 + vj
                            if vc < DV:
                                Out[tx, hx * DV + vc] = T.Cast(rt_ts, out_sh[vj])

    return rgdr_v2_decode_fused


def make_v2_sanitize_meta_prim_func(*, num_slots: int):
    """Build single-warp metadata sanitization kernel for ``distribution[2]`` clamping.

    Clamps ``QueryStartLoc`` indices beyond ``num_valid = clip(Distribution[2], 0, NR)``
    to ``QueryStartLoc[num_valid]`` so trailing inactive rows have ``q_len == 0``,
    and sets ``EffStateIndices[r]`` to ``StateIndices[r]`` when
    ``r < num_valid`` and ``0 <= StateIndices[r] < num_slots`` (slot 0 is valid,
    matching ``_xla_impl_fwd.py``), else ``-1``.

    Grid: ``T.Kernel(1, threads=32)``.

    Buffer contract (``out_idx=None``):
        Inputs (0..2): ``(QueryStartLoc [NR+1], StateIndices [NR], Distribution [3])``
        Outputs (0..1): ``(EffQSL [NR+1], EffStateIndices [NR])``
    """
    NS = int(num_slots)
    NR = tilelang_dynamic("NR", "int32")
    NR_P1 = tilelang_dynamic("NR_P1", "int32")

    @T.prim_func
    def rgdr_v2_sanitize_meta(
        QueryStartLoc: T.Tensor((NR_P1,), "int32"),
        StateIndices: T.Tensor((NR,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        EffQSL: T.Tensor((NR_P1,), "int32"),
        EffStateIndices: T.Tensor((NR,), "int32"),
    ):
        with T.Kernel(1, threads=32) as (_bx,):
            tid = T.get_thread_binding(0)
            num_valid_v = T.alloc_var("int32")
            last_loc_v = T.alloc_var("int32")
            slot_v = T.alloc_var("int32")

            if tid == 0:
                num_valid_v = T.min(T.max(T.Cast("int32", Distribution[2]), 0), NR)
                last_loc_v = T.Cast("int32", QueryStartLoc[num_valid_v])
                for i in T.serial(NR_P1):
                    if i <= num_valid_v:
                        EffQSL[i] = T.Cast("int32", QueryStartLoc[i])
                    else:
                        EffQSL[i] = last_loc_v
                for r in T.serial(NR):
                    if r < num_valid_v:
                        slot_v = T.Cast("int32", StateIndices[r])
                        EffStateIndices[r] = T.if_then_else((slot_v >= 0) & (slot_v < NS), slot_v, -1)
                    else:
                        EffStateIndices[r] = -1

    return rgdr_v2_sanitize_meta


def make_v2_prep_qkv_gates_prim_func(
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    apply_silu: bool,
    dtype,
    bsearch_steps: int = 16,
):
    """Build fused QKV unpack + optional SiLU + GQA repeat + beta/decay prep kernel.

    Grid: ``T.Kernel(NT, n_v, threads=threads)``.

    For each token ``t`` and value head ``hx``:
    1. Resolves owning request ``r`` via O(1) decode fast-path or O(log NR)
       upper-bound binary search over ``EffQSL`` and validates
       ``EffStateIndices[r] >= 0``. Invalid/padding tokens emit exact zeros for
       ``Q``, ``K``, ``V``, ``Beta``, and ``Decay``.
    2. Computes ``Beta[t, hx] = sigmoid(b[t, hx])`` and
       ``Decay[t, hx] = -exp(A_log[hx]) * softplus(a[t, hx] + dt_bias[hx])`` in
       float32 with overflow-free formulas.
    3. Slices ``Q``, ``K`` (with GQA head index ``hx // (n_v // n_kq)``) and
       ``V`` from ``MixedQKV``, optionally applying SiLU before casting to
       ``dtype``. Query scaling ``d_k ** -0.5`` is NOT applied here because the
       downstream GDR kernel applies it.

    Buffer contract (``out_idx=None``):
        Inputs (0..6): ``(MixedQKV, B_raw, A_raw, A_log, DtBias, EffQSL, EffStateIndices)``
        Outputs (0..4): ``(Q, K, V, Beta, Decay)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"

    H_KQ = int(n_kq)
    H_V = int(n_v)
    DQ = int(d_k)
    DV = int(d_v)
    REPEAT = H_V // H_KQ
    KEY_DIM = H_KQ * DQ
    MIXED_DIM = 2 * KEY_DIM + H_V * DV
    BSEARCH_STEPS = int(bsearch_steps)

    max_d = max(DQ, DV)
    threads = 128 if max_d >= 96 else (64 if max_d >= 48 else 32)
    DQ_STEPS = (DQ + threads - 1) // threads
    DV_STEPS = (DV + threads - 1) // threads

    NT = tilelang_dynamic("NT", "int32")
    NR = tilelang_dynamic("NR", "int32")
    NR_P1 = tilelang_dynamic("NR_P1", "int32")

    @T.prim_func
    def rgdr_v2_prep_qkv_gates(
        MixedQKV: T.Tensor((NT, MIXED_DIM), ts),
        B_raw: T.Tensor((NT, H_V), ts),
        A_raw: T.Tensor((NT, H_V), ts),
        A_log: T.Tensor((H_V,), accum),
        DtBias: T.Tensor((H_V,), accum),
        EffQSL: T.Tensor((NR_P1,), "int32"),
        EffStateIndices: T.Tensor((NR,), "int32"),
        Q: T.Tensor((NT, H_V, DQ), ts),
        K: T.Tensor((NT, H_V, DQ), ts),
        V: T.Tensor((NT, H_V, DV), ts),
        Beta: T.Tensor((NT, H_V), accum),
        Decay: T.Tensor((NT, H_V), accum),
    ):
        with T.Kernel(NT, H_V, threads=threads) as (t, hx):
            tid = T.get_thread_binding(0)
            valid_sh = T.alloc_shared((1,), "int32")

            q0_v = T.alloc_var("int32")
            qend_v = T.alloc_var("int32")
            tok_ok_v = T.alloc_var("int32")
            lo_v = T.alloc_var("int32")
            hi_v = T.alloc_var("int32")
            mid_v = T.alloc_var("int32")
            r_v = T.alloc_var("int32")
            sr_v = T.alloc_var("int32")
            er_v = T.alloc_var("int32")
            slot_v = T.alloc_var("int32")
            tok_valid_v = T.alloc_var("int32")

            b_val = T.alloc_var(accum)
            eb_val = T.alloc_var(accum)
            beta_val = T.alloc_var(accum)
            a_val = T.alloc_var(accum)
            sp_val = T.alloc_var(accum)
            g_val = T.alloc_var(accum)
            qv = T.alloc_var(accum)
            kv = T.alloc_var(accum)
            vv = T.alloc_var(accum)

            if tid == 0:
                q0_v = T.min(T.max(T.Cast("int32", EffQSL[0]), 0), NT)
                qend_v = T.min(T.max(T.Cast("int32", EffQSL[NR]), q0_v), NT)
                tok_ok_v = 0
                if (t >= q0_v) & (t < qend_v) & (NR > 0):
                    t_safe = T.min(t, NR - 1)
                    fast_s0 = T.Cast("int32", EffQSL[t_safe])
                    fast_s1 = T.Cast("int32", EffQSL[t_safe + 1])
                    if (t < NR) & (fast_s0 == t) & (fast_s1 == t + 1):
                        r_v = t
                    else:
                        lo_v = 0
                        hi_v = NR
                        for _step in T.serial(BSEARCH_STEPS):
                            mid_v = (lo_v + hi_v) // 2
                            q_mid = T.Cast("int32", EffQSL[T.min(mid_v, NR)])
                            go_right = (lo_v < hi_v) & (q_mid <= t)
                            go_left = (lo_v < hi_v) & (q_mid > t)
                            lo_v = T.if_then_else(go_right, mid_v + 1, lo_v)
                            hi_v = T.if_then_else(go_left, mid_v, hi_v)
                        r_v = T.min(T.max(lo_v - 1, 0), NR - 1)
                    sr_v = T.Cast("int32", EffQSL[r_v])
                    er_v = T.Cast("int32", EffQSL[r_v + 1])
                    slot_v = T.Cast("int32", EffStateIndices[r_v])
                    if (t >= sr_v) & (t < er_v) & (slot_v >= 0):
                        tok_ok_v = 1

                valid_sh[0] = tok_ok_v

                if tok_ok_v != 0:
                    b_val = T.Cast(accum, B_raw[t, hx])
                    if b_val >= 0.0:
                        beta_val = 1.0 / (1.0 + T.exp(-b_val))
                    else:
                        eb_val = T.exp(b_val)
                        beta_val = eb_val / (1.0 + eb_val)
                    a_val = T.Cast(accum, A_raw[t, hx]) + T.Cast(accum, DtBias[hx])
                    if a_val > 0.0:
                        sp_val = a_val + T.log(1.0 + T.exp(-a_val))
                    else:
                        sp_val = T.log(1.0 + T.exp(a_val))
                    g_val = -T.exp(T.Cast(accum, A_log[hx])) * sp_val
                    Beta[t, hx] = beta_val
                    Decay[t, hx] = g_val
                else:
                    Beta[t, hx] = 0.0
                    Decay[t, hx] = 0.0
            T.sync_threads()

            tok_valid_v = valid_sh[0]
            kq_h = hx // REPEAT
            q_base = kq_h * DQ
            k_base = KEY_DIM + kq_h * DQ
            v_base = 2 * KEY_DIM + hx * DV

            for step in T.serial(DQ_STEPS):
                d = step * threads + tid
                if d < DQ:
                    if tok_valid_v != 0:
                        if apply_silu:
                            qv = T.Cast(accum, MixedQKV[t, q_base + d])
                            kv = T.Cast(accum, MixedQKV[t, k_base + d])
                            if qv >= 0.0:
                                qv = qv / (1.0 + T.exp(-qv))
                            else:
                                eb_val = T.exp(qv)
                                qv = (qv * eb_val) / (1.0 + eb_val)
                            if kv >= 0.0:
                                kv = kv / (1.0 + T.exp(-kv))
                            else:
                                eb_val = T.exp(kv)
                                kv = (kv * eb_val) / (1.0 + eb_val)
                            Q[t, hx, d] = T.Cast(ts, qv)
                            K[t, hx, d] = T.Cast(ts, kv)
                        else:
                            Q[t, hx, d] = MixedQKV[t, q_base + d]
                            K[t, hx, d] = MixedQKV[t, k_base + d]
                    else:
                        Q[t, hx, d] = T.Cast(ts, 0.0)
                        K[t, hx, d] = T.Cast(ts, 0.0)

            for step in T.serial(DV_STEPS):
                d = step * threads + tid
                if d < DV:
                    if tok_valid_v != 0:
                        if apply_silu:
                            vv = T.Cast(accum, MixedQKV[t, v_base + d])
                            if vv >= 0.0:
                                vv = vv / (1.0 + T.exp(-vv))
                            else:
                                eb_val = T.exp(vv)
                                vv = (vv * eb_val) / (1.0 + eb_val)
                            V[t, hx, d] = T.Cast(ts, vv)
                        else:
                            V[t, hx, d] = MixedQKV[t, v_base + d]
                    else:
                        V[t, hx, d] = T.Cast(ts, 0.0)

    return rgdr_v2_prep_qkv_gates


def make_v2_mask_init_state_prim_func(*, n_v: int, d_k: int, d_v: int):
    """Build in-place initial-state zeroing kernel for fresh requests.

    Zeroes ``StateOut[slot, hx, :, :]`` ONLY when request ``rx`` is active and
    non-empty (``EffQSL[rx + 1] > EffQSL[rx]``), has a valid slot
    (``0 <= EffStateIndices[rx] < NS``), and ``HasInitialState[rx] == 0``.
    Cached decode requests, inactive requests past ``distribution[2]``, empty
    rows, and untouched pool slots are preserved intact via
    ``input_output_aliases={0: 0}``.

    Grid: ``T.Kernel(NR, n_v, threads=threads)``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={0: 0}``):
        Inputs (0..3): ``(StateIn, EffQSL, EffStateIndices, HasInitialState)``
        Output (0): ``StateOut``
    """
    H_V = int(n_v)
    DQ = int(d_k)
    DV = int(d_v)
    AREA = DQ * DV
    threads = 256 if AREA >= 4096 else (128 if AREA >= 1024 else 32)
    TOTAL_STEPS = (AREA + threads - 1) // threads

    NS = tilelang_dynamic("NS", "int32")
    NR = tilelang_dynamic("NR", "int32")
    NR_P1 = tilelang_dynamic("NR_P1", "int32")

    @T.prim_func
    def rgdr_v2_mask_init_state(
        StateIn: T.Tensor((NS, H_V, DQ, DV), "float32"),
        EffQSL: T.Tensor((NR_P1,), "int32"),
        EffStateIndices: T.Tensor((NR,), "int32"),
        HasInitialState: T.Tensor((NR,), "int32"),
        StateOut: T.Tensor((NS, H_V, DQ, DV), "float32"),
    ):
        with T.Kernel(NR, H_V, threads=threads) as (rx, hx):
            tid = T.get_thread_binding(0)
            meta_sh = T.alloc_shared((2,), "int32")
            sr_v = T.alloc_var("int32")
            er_v = T.alloc_var("int32")
            slot_v = T.alloc_var("int32")
            has_init_v = T.alloc_var("int32")
            do_zero_v = T.alloc_var("int32")
            safe_slot_v = T.alloc_var("int32")

            if tid == 0:
                sr_v = T.Cast("int32", EffQSL[rx])
                er_v = T.Cast("int32", EffQSL[rx + 1])
                slot_v = T.Cast("int32", EffStateIndices[rx])
                has_init_v = T.Cast("int32", HasInitialState[rx])
                should_zero = (er_v > sr_v) & (slot_v >= 0) & (slot_v < NS) & (has_init_v == 0)
                meta_sh[0] = T.if_then_else(should_zero, 1, 0)
                meta_sh[1] = T.if_then_else(should_zero, slot_v, 0)
            T.sync_threads()

            do_zero_v = meta_sh[0]
            safe_slot_v = meta_sh[1]

            for _run in T.serial(do_zero_v):
                for idx in T.serial(TOTAL_STEPS):
                    flat = idx * threads + tid
                    if flat < AREA:
                        i = flat // DV
                        j = flat - i * DV
                        StateOut[safe_slot_v, hx, i, j] = 0.0

    return rgdr_v2_mask_init_state


def make_v2_serial_gdr_prim_func(
    *,
    num_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    use_qk_l2norm: bool,
    dtype,
):
    """Build general warp-cooperative GDR kernel for arbitrary ``(d_k, d_v)`` shapes.

    Handles tiny or non-power-of-two head dimensions (e.g. ``d_k=4, d_v=3`` or
    ``d_k=96, d_v=96``) natively in TileLang without fragment layout
    restrictions. Each warp CTA owns one ``(request, head)`` pair, parallelizes
    across ``v_head_dim`` lanes, updates ``StateF`` in-place via
    ``input_output_aliases={5: 1}``, and cooperatively zeroes unowned padding
    tokens outside ``[EffQSL[0], EffQSL[NR])``.

    Grid: ``T.Kernel(NR, H, threads=32)``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={5: 1}``):
        Inputs (0..7): ``(Q, K, V, Beta, Decay, State0, EffQSL, EffStateIndices)``
        Outputs (0..1): ``(Out, StateF)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    H = int(num_heads)
    DQ = int(qk_head_dim)
    DV = int(v_head_dim)
    THREADS = 32
    DV_STEPS = (DV + THREADS - 1) // THREADS
    scale = 1.0 / math.sqrt(DQ)

    NT = tilelang_dynamic("NT", "int32")
    NS = tilelang_dynamic("NS", "int32")
    NR = tilelang_dynamic("NR", "int32")
    NR_P1 = tilelang_dynamic("NR_P1", "int32")

    @T.prim_func
    def rgdr_v2_serial(
        Q: T.Tensor((NT, H, DQ), ts),
        K: T.Tensor((NT, H, DQ), ts),
        V: T.Tensor((NT, H, DV), ts),
        Beta: T.Tensor((NT, H), accum),
        Decay: T.Tensor((NT, H), accum),
        State0: T.Tensor((NS, H, DQ, DV), accum),
        EffQSL: T.Tensor((NR_P1,), "int32"),
        EffStateIndices: T.Tensor((NR,), "int32"),
        Out: T.Tensor((NT, H, DV), ts),
        StateF: T.Tensor((NS, H, DQ, DV), accum),
    ):
        with T.Kernel(NR, H, threads=THREADS) as (rx, hx):
            tid = T.get_thread_binding(0)
            meta_sh = T.alloc_shared((6,), "int32")
            scalar_sh = T.alloc_shared((3,), accum)
            q_s = T.alloc_shared((DQ,), accum)
            k_s = T.alloc_shared((DQ,), accum)

            q0_tmp = T.alloc_var("int32")
            qend_tmp = T.alloc_var("int32")
            sr_tmp = T.alloc_var("int32")
            er_tmp = T.alloc_var("int32")
            slot_tmp = T.alloc_var("int32")

            q0_v = T.alloc_var("int32")
            qend_v = T.alloc_var("int32")
            sr_v = T.alloc_var("int32")
            qlen_v = T.alloc_var("int32")
            slot_ok_v = T.alloc_var("int32")
            safe_slot_v = T.alloc_var("int32")
            run_valid_v = T.alloc_var("int32")
            run_invalid_v = T.alloc_var("int32")
            head_iters_v = T.alloc_var("int32")
            tail_iters_v = T.alloc_var("int32")

            q_norm_v = T.alloc_var(accum)
            k_norm_v = T.alloc_var(accum)
            inv_q_v = T.alloc_var(accum)
            inv_k_v = T.alloc_var(accum)
            qk_tmp = T.alloc_var(accum)
            beta_v = T.alloc_var(accum)
            g_exp_v = T.alloc_var(accum)
            qk_v = T.alloc_var(accum)
            k_st_v = T.alloc_var(accum)
            q_st_v = T.alloc_var(accum)
            s_ij_v = T.alloc_var(accum)
            v_new_v = T.alloc_var(accum)

            if tid == 0:
                q0_tmp = T.min(T.max(T.Cast("int32", EffQSL[0]), 0), NT)
                qend_tmp = T.min(T.max(T.Cast("int32", EffQSL[NR]), q0_tmp), NT)
                sr_tmp = T.min(T.max(T.Cast("int32", EffQSL[rx]), q0_tmp), qend_tmp)
                er_tmp = T.min(T.max(T.Cast("int32", EffQSL[rx + 1]), sr_tmp), qend_tmp)
                slot_tmp = T.Cast("int32", EffStateIndices[rx])
                meta_sh[0] = q0_tmp
                meta_sh[1] = qend_tmp
                meta_sh[2] = sr_tmp
                meta_sh[3] = er_tmp - sr_tmp
                meta_sh[4] = T.if_then_else((slot_tmp >= 0) & (slot_tmp < NS), 1, 0)
                meta_sh[5] = T.if_then_else((slot_tmp >= 0) & (slot_tmp < NS), slot_tmp, 0)
            T.sync_threads()

            q0_v = meta_sh[0]
            qend_v = meta_sh[1]
            sr_v = meta_sh[2]
            qlen_v = meta_sh[3]
            slot_ok_v = meta_sh[4]
            safe_slot_v = meta_sh[5]

            run_valid_v = T.if_then_else((qlen_v > 0) & (slot_ok_v != 0), 1, 0)
            run_invalid_v = T.if_then_else((qlen_v > 0) & (slot_ok_v == 0), 1, 0)

            for _run in T.serial(run_valid_v):
                for step in T.serial(qlen_v):
                    t = sr_v + step
                    if tid == 0:
                        q_norm_v = 0.0
                        k_norm_v = 0.0
                        for i in T.serial(DQ):
                            qv_i = T.Cast(accum, Q[t, hx, i])
                            kv_i = T.Cast(accum, K[t, hx, i])
                            q_s[i] = qv_i
                            k_s[i] = kv_i
                            q_norm_v = q_norm_v + qv_i * qv_i
                            k_norm_v = k_norm_v + kv_i * kv_i
                        if use_qk_l2norm:
                            inv_q_v = 1.0 / T.sqrt(q_norm_v + 1e-6)
                            inv_k_v = 1.0 / T.sqrt(k_norm_v + 1e-6)
                        else:
                            inv_q_v = 1.0
                            inv_k_v = 1.0
                        qk_tmp = 0.0
                        for i in T.serial(DQ):
                            q_scaled = q_s[i] * inv_q_v * scale
                            k_normed = k_s[i] * inv_k_v
                            q_s[i] = q_scaled
                            k_s[i] = k_normed
                            qk_tmp = qk_tmp + q_scaled * k_normed
                        scalar_sh[0] = Beta[t, hx]
                        scalar_sh[1] = T.exp(T.min(Decay[t, hx], 20.0))
                        scalar_sh[2] = qk_tmp
                    T.sync_threads()

                    beta_v = scalar_sh[0]
                    g_exp_v = scalar_sh[1]
                    qk_v = scalar_sh[2]

                    for j_step in T.serial(DV_STEPS):
                        j = j_step * THREADS + tid
                        if j < DV:
                            k_st_v = 0.0
                            q_st_v = 0.0
                            if step == 0:
                                for i in T.serial(DQ):
                                    s_ij_v = State0[safe_slot_v, hx, i, j]
                                    k_st_v = k_st_v + k_s[i] * s_ij_v
                                    q_st_v = q_st_v + q_s[i] * s_ij_v
                                v_new_v = beta_v * (T.Cast(accum, V[t, hx, j]) - g_exp_v * k_st_v)
                                Out[t, hx, j] = T.Cast(ts, g_exp_v * q_st_v + qk_v * v_new_v)
                                for i in T.serial(DQ):
                                    StateF[safe_slot_v, hx, i, j] = (
                                        State0[safe_slot_v, hx, i, j] * g_exp_v + k_s[i] * v_new_v
                                    )
                            else:
                                for i in T.serial(DQ):
                                    s_ij_v = StateF[safe_slot_v, hx, i, j]
                                    k_st_v = k_st_v + k_s[i] * s_ij_v
                                    q_st_v = q_st_v + q_s[i] * s_ij_v
                                v_new_v = beta_v * (T.Cast(accum, V[t, hx, j]) - g_exp_v * k_st_v)
                                Out[t, hx, j] = T.Cast(ts, g_exp_v * q_st_v + qk_v * v_new_v)
                                for i in T.serial(DQ):
                                    StateF[safe_slot_v, hx, i, j] = (
                                        StateF[safe_slot_v, hx, i, j] * g_exp_v + k_s[i] * v_new_v
                                    )
                    T.sync_threads()

            for _run in T.serial(run_invalid_v):
                for step in T.serial(qlen_v):
                    t = sr_v + step
                    for j_step in T.serial(DV_STEPS):
                        j = j_step * THREADS + tid
                        if j < DV:
                            Out[t, hx, j] = T.Cast(ts, 0.0)

            head_iters_v = T.if_then_else(q0_v > 0, (q0_v + NR - 1) // NR, 0)
            for p in T.serial(head_iters_v):
                tok = rx + p * NR
                if tok < q0_v:
                    for j_step in T.serial(DV_STEPS):
                        j = j_step * THREADS + tid
                        if j < DV:
                            Out[tok, hx, j] = T.Cast(ts, 0.0)

            tail_iters_v = T.if_then_else(qend_v < NT, (NT - qend_v + NR - 1) // NR, 0)
            for p in T.serial(tail_iters_v):
                tok = qend_v + rx + p * NR
                if tok < NT:
                    for j_step in T.serial(DV_STEPS):
                        j = j_step * THREADS + tid
                        if j < DV:
                            Out[tok, hx, j] = T.Cast(ts, 0.0)

    return rgdr_v2_serial
