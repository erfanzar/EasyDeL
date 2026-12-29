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

"""TileLang ``@T.prim_func`` kernels for ragged per-channel-decay KDA (``ragged_kda``).

Serving form of KDA (GLM-5.3-Flash and Kimi Linear) over a flat packed token stream
and a recurrent-state pool. Uses ``tilelang_dynamic`` on ``(NT, NS, NR, NR_P1, MC)``
so one compiled cubin serves all eSurge ``(num_tokens, num_requests)`` buckets.

Pipeline architecture (zero ``HScan``, in-place aliased state pool):

0. :func:`make_rkda_classify_batch_prim_func` + :func:`make_rkda_decode_step_prim_func`:
   dedicated single-kernel Blackwell SM100 pure-decode fast path invoked whenever
   all active rows have length ``<= 1`` (eliminating ``rkda_build_chunks`` and
   all 4 WY prefill kernels / intermediate allocations!). Tiles ``V`` with
   ``BV = 16, threads = 128`` (``8`` CTAs per ``(req, head)``, ``<= 56``
   regs/thread), issues 128-bit ``LDG.E.128`` ``T.copy`` on ``State0`` at CTA
   entry so Q/K/V/Decay load + ``exp(g)`` + L2-norm execute in the shadow of
   HBM state latency, updates ``StateF`` in-place via 128-bit ``STG.E.128``
   ``T.copy`` + ``input_output_aliases``, and overlaps ``STG.E.128`` with
   in-place ``q @ h`` reduction.
1. :func:`make_rkda_build_chunks_prim_func`: single-warp metadata kernel computing
   the exact ``RowPlan`` (slot validation, ``has_initial_state``, ``read_offset``,
   ``commit_lens``) and partitioning long requests (``lens > short_thresh``) into
   pure-request virtual chunks of length ``BT in {32, 64}``.
2. :func:`make_rkda_short_direct_prim_func`: ``Dv``-tiled direct per-request KDA
   kernel executing short/decode/speculative-verify rows in ``O(lens)`` steps in
   FP32 registers, rounding/capturing per token when ``lens <= short_row_max``,
   and cooperatively zeroing non-live/padding output tokens.
3. :func:`make_rkda_chunk_wy_prep_prim_func`: parallel over ``(MC, H)``, executing
   the unconditionally overflow-free 2-level packed WGMMA Block-16 per-channel
   decay factoring, exact IEEE FP32 ``T = (I + A)^{-1}`` inside SMEM, and
   Tensor-Core ``W`` and ``U`` contractions.
4. :func:`make_rkda_chunk_state_rec_prim_func`: parallel over ``(NR, H, V // BV)``,
   running all requests concurrently over their own ``O(ceil(L / BT))`` chunks on
   Tensor Cores with in-place state-pool aliasing.
5. :func:`make_rkda_chunk_output_prim_func`: parallel over ``(MC, H)``, computing
   ``O = (Q_hat * exp(G_cs)) @ PrevH + Attn_qk @ V_new`` via Tensor-Core ``T.gemm``
   directly into the aliased ``Out`` buffer.
6. :func:`make_rkda_serial_prim_func`: warp-cooperative fallback for small or
   non-32-aligned ``(K, V)`` head dimensions.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local annotations cleanly.
"""

import math

import jax.numpy as jnp
import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

_SHORT_SEQ_THRESHOLD = 16


def _dtype_str(dtype) -> str:
    """Convert a supported NumPy/JAX floating dtype to its TileLang string identifier."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang ragged_kda: {dtype}")
    return mapping[canonical]


def _pick_chunk_block_t(num_tokens: int, chunk_size: int) -> int:
    """Select Tensor-Core chunk tile size ``BT`` in ``{32, 64}``."""
    if int(chunk_size) >= 64 and int(num_tokens) >= 64:
        return 64
    return 32


def _l2_eps_for_dtype(ts: str) -> float:
    """Return the exact float32 value of ``1e-6`` rounded to ``ts`` (matching XLA ``l2norm``)."""
    if ts == "bfloat16":
        return 9.98377799987793e-07
    if ts == "float16":
        return 1.0132789611816406e-06
    return 1.0e-6


def _next_pow2(x: int) -> int:
    """Return the smallest power of two >= ``max(1, x)``."""
    v = max(1, int(x))
    return 1 << (v - 1).bit_length()


def _resolve_decode_step_tiling(
    k_dim: int,
    v_dim: int,
    state_ts: str,
    use_int64_rec_idx: bool,
    large_batch: bool = False,
) -> tuple[int, int, bool]:
    """Return ``(bv, threads, use_vec_state)`` for ``rkda_decode_step``.

    Targets ``BV = 16, threads = 128`` for small batches (``256`` CTAs at
    ``B = 1, H = 32, V = 128`` -> saturating all 148 B300 SMs with ``<= 56``
    regs/thread) and ``BV = 32, threads = 128`` for large batches
    (``NR * H > 512``, halving Q/K/Decay loads and L2-norm work while still
    launching ``>= 2,048`` CTAs).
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


def make_rkda_classify_batch_prim_func(
    *,
    num_heads: int,
    k_dim: int,
    q_dtype,
):
    """Build single-warp batch classifier checking if every row has length ``<= 1``.

    Returns ``IsDecode[0] = 1`` iff ``QueryStartLoc`` is non-decreasing and every
    clamped row length ``er - sr <= 1``, enabling the single-kernel
    :func:`make_rkda_decode_step_prim_func` fast path to bypass ``rkda_build_chunks``
    and all 4 WY prefill kernels and allocations.

    Grid: ``T.Kernel(1, threads=32)``.

    Buffer contract (``out_idx=None``):
        Inputs (0..1): ``(QueryStartLoc [NR+1], QRef [NT, H, Kd])``
        Output (0): ``IsDecode [1]`` (``int32``)
    """
    H = int(num_heads)
    Kd = int(k_dim)
    q_ts = _dtype_str(q_dtype)

    NT = tilelang_dynamic("NT", "int32")
    NR_P1 = tilelang_dynamic("NR_P1", "int32")

    @T.prim_func
    def rkda_classify_batch(
        QueryStartLoc: T.Tensor((NR_P1,), "int32"),
        QRef: T.Tensor((NT, H, Kd), q_ts),
        IsDecode: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(1, threads=32) as _bx:
            tid = T.get_thread_binding(0)
            _qref = T.alloc_var("float32")
            is_dec = T.alloc_var("int32")
            sr_raw = T.alloc_var("int32")
            er_raw = T.alloc_var("int32")
            sr_v = T.alloc_var("int32")
            er_v = T.alloc_var("int32")

            if tid == 0:
                _qref = T.Cast("float32", QRef[0, 0, 0])
                is_dec = 1
                for r in T.serial(NR_P1 - 1):
                    sr_raw = T.Cast("int32", QueryStartLoc[r])
                    er_raw = T.Cast("int32", QueryStartLoc[r + 1])
                    if er_raw < sr_raw:
                        is_dec = 0
                    sr_v = T.min(T.max(sr_raw, 0), NT)
                    er_v = T.min(T.max(er_raw, sr_v), NT)
                    if (er_v - sr_v) > 1:
                        is_dec = 0
                IsDecode[0] = is_dec

    return rkda_classify_batch


def make_rkda_decode_step_prim_func(
    *,
    num_slots: int,
    num_heads: int,
    k_dim: int,
    v_dim: int,
    use_qk_l2norm: bool,
    has_state_indices: bool,
    has_init_mask: bool,
    has_read_offset: bool,
    q_dtype,
    state_dtype,
    large_batch: bool = False,
    swap_grid: bool = False,
):
    """Build single-kernel Blackwell SM100 pure-decode KDA ``@T.prim_func``.

    Grid: ``T.Kernel(V // BV, H, NR, threads=threads)`` (swapped to
    ``(NR, H, V // BV)`` when ``swap_grid=True``) with ``BV = 16, threads = 128``
    for ``K = 128, V = 128``.

    Eliminates ``rkda_build_chunks`` and all 4 WY prefill kernels on pure decode
    batches (every row has length ``<= 1``):
    - Issues 128-bit vectorized ``T.copy(State0[...], state_io)`` at CTA entry so
      Q/K/V/Decay loads, ``exp(g)``, and optional L2-norm execute completely hidden
      in the shadow of HBM3e state-read latency.
    - Performs exact FP32 per-channel decay delta-rule recurrence
      (``s = s * exp(g); delta = (v - k @ s) * beta; s += outer(k, delta); out = q @ s``)
      matching the XLA reference to ``< 2e-3``.
    - Updates ``StateF`` in-place via 128-bit ``STG.E.128`` ``T.copy`` +
      ``input_output_aliases={5: 1}`` and overlaps ``STG.E.128`` with the in-place
      ``q @ s`` reduction.
    - Leaves untouched/OOB slots intact and zeroes non-live rows and leading/trailing
      padding tokens in ``Out``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={5: 1}``):
        Inputs (0..9): ``(Q, K, V, Beta, Decay, State0, QueryStartLoc,
        StateIndicesOrQSL, HasInitOrQSL, ReadOffsetOrQSL)``
        Outputs (0..1): ``(Out [NT, H, V] fp32, StateF [NS, H, K, V] state_ts)``
    """
    q_ts = _dtype_str(q_dtype)
    state_ts = _dtype_str(state_dtype)
    accum = "float32"
    H = int(num_heads)
    Kd = int(k_dim)
    Vd = int(v_dim)

    NT = tilelang_dynamic("NT", "int32")
    NS = tilelang_dynamic("NS", "int32")
    NR = tilelang_dynamic("NR", "int32")
    NR_P1 = tilelang_dynamic("NR_P1", "int32")

    use_int64_rec_idx = (int(num_slots) * H * Kd * Vd) >= 2_000_000_000
    BV, threads, use_vec_state = _resolve_decode_step_tiling(Kd, Vd, state_ts, use_int64_rec_idx, bool(large_batch))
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
    l2_eps = _l2_eps_for_dtype(q_ts)
    round_l2 = q_ts != "float32"
    state_is_f32 = state_ts == "float32"

    @T.prim_func
    def rkda_decode_step(
        Q: T.Tensor((NT, H, Kd), q_ts),
        K: T.Tensor((NT, H, Kd), q_ts),
        V: T.Tensor((NT, H, Vd), q_ts),
        Beta: T.Tensor((NT, H), accum),
        Decay: T.Tensor((NT, H, Kd), accum),
        State0: T.Tensor((NS, H, Kd, Vd), state_ts),
        QueryStartLoc: T.Tensor((NR_P1,), "int32"),
        StateIndices: T.Tensor((NR,), "int32"),
        HasInit: T.Tensor((NR,), "int32"),
        ReadOffset: T.Tensor((NR,), "int32"),
        Out: T.Tensor((NT, H, Vd), accum),
        StateF: T.Tensor((NS, H, Kd, Vd), state_ts),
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

            # Every SMEM buffer is >= 1024B and 1024B-aligned for Blackwell SM100.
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

            q0_v = T.alloc_var("int32")
            q_end_v = T.alloc_var("int32")
            sr_v = T.alloc_var("int32")
            er_v = T.alloc_var("int32")
            lens_v = T.alloc_var("int32")
            base_v = T.alloc_var("int32")
            off_v = T.alloc_var("int32")
            read_v = T.alloc_var("int32")
            live_v = T.alloc_var("int32")
            zero_nonlive_v = T.alloc_var("int32")
            safe_read_v = T.alloc_var("int32")
            safe_base_v = T.alloc_var("int32")
            has_init_v = T.alloc_var("int32")
            head_iters_v = T.alloc_var("int32")
            tail_iters_v = T.alloc_var("int32")

            beta_v = T.alloc_var(accum)
            if use_qk_l2norm:
                sq_q_v = T.alloc_var(accum)
                sq_k_v = T.alloc_var(accum)

            q0_v = T.min(T.max(T.Cast("int32", QueryStartLoc[0]), 0), NT)
            q_end_v = T.min(T.max(T.Cast("int32", QueryStartLoc[NR]), q0_v), NT)
            sr_v = T.min(T.max(T.Cast("int32", QueryStartLoc[rx]), 0), NT)
            er_v = T.min(T.max(T.Cast("int32", QueryStartLoc[rx + 1]), sr_v), NT)
            lens_v = er_v - sr_v
            if has_state_indices:
                base_v = T.Cast("int32", StateIndices[rx])
            else:
                base_v = rx
            if has_read_offset:
                off_v = T.Cast("int32", ReadOffset[rx])
            else:
                off_v = 0
            read_v = base_v + off_v
            live_v = T.if_then_else(
                (lens_v == 1) & (base_v >= 0) & (off_v >= 0) & (read_v < NS) & (base_v < NS),
                1,
                0,
            )
            zero_nonlive_v = T.if_then_else((live_v == 0) & (lens_v > 0), 1, 0)
            safe_read_v = T.if_then_else(live_v != 0, read_v, 0)
            safe_base_v = T.if_then_else(live_v != 0, base_v, 0)
            if has_init_mask:
                has_init_v = T.if_then_else((live_v != 0) & (T.Cast("int32", HasInit[rx]) != 0), 1, 0)
            else:
                has_init_v = live_v
            read_slot64 = T.Cast("int64", safe_read_v)
            base_slot64 = T.Cast("int64", safe_base_v)

            for _run in T.serial(live_v):
                # Launch 128-bit State0 HBM loads FIRST so Q/K/V/Decay load, exp(g),
                # and L2-norm execute completely hidden under State0 HBM latency!
                if use_vec_state:
                    for i, j in T.Parallel(Kd, BV):
                        state_io[i, j] = T.Cast(state_ts, 0.0)
                    for _rd in T.serial(has_init_v):
                        T.copy(State0[safe_read_v, hx, 0:Kd, v0 : v0 + BV], state_io)
                else:
                    for idx in T.serial(k_pad_iters):
                        pi = idx * threads + tid
                        if pi < K_PAD:
                            q_sh[pi] = 0.0
                            k_sh[pi] = 0.0
                            eg_sh[pi] = 0.0

                beta_v = Beta[sr_v, hx]
                if use_qk_l2norm:
                    sq_q_v = 0.0
                    sq_k_v = 0.0

                for idx in T.serial(k_iters):
                    ki = idx * threads + tid
                    if ki < Kd:
                        q_c = T.Cast(accum, Q[sr_v, hx, ki])
                        k_c = T.Cast(accum, K[sr_v, hx, ki])
                        q_sh[ki] = q_c
                        k_sh[ki] = k_c
                        eg_sh[ki] = T.exp(T.min(Decay[sr_v, hx, ki], 20.0))
                        if use_qk_l2norm:
                            if round_l2:
                                sq_q_v = sq_q_v + T.Cast(accum, T.Cast(q_ts, q_c * q_c))
                                sq_k_v = sq_k_v + T.Cast(accum, T.Cast(q_ts, k_c * k_c))
                            else:
                                sq_q_v = sq_q_v + q_c * q_c
                                sq_k_v = sq_k_v + k_c * k_c

                for idx in T.serial(bv_iters):
                    vj = idx * threads + tid
                    if vj < BV:
                        vc = v0 + vj
                        scratch_sh[vj] = T.if_then_else(vc < Vd, T.Cast(accum, V[sr_v, hx, T.min(vc, Vd - 1)]), 0.0)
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
                            q_tot = T.Cast(accum, T.Cast(q_ts, red_sh[0]))
                            k_tot = T.Cast(accum, T.Cast(q_ts, red_sh[threads]))
                            q_den = T.Cast(accum, T.Cast(q_ts, q_tot + l2_eps))
                            k_den = T.Cast(accum, T.Cast(q_ts, k_tot + l2_eps))
                            scratch_sh[192] = T.Cast(accum, T.Cast(q_ts, 1.0 / T.sqrt(q_den)))
                            scratch_sh[193] = T.Cast(accum, T.Cast(q_ts, 1.0 / T.sqrt(k_den)))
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
                                q_n = T.Cast(accum, T.Cast(q_ts, q_sh[ki] * inv_q))
                                k_n = T.Cast(accum, T.Cast(q_ts, k_sh[ki] * inv_k))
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
                        T.copy(state_io, StateF[safe_base_v, hx, 0:Kd, v0 : v0 + BV])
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
                        T.copy(state_io, StateF[safe_base_v, hx, 0:Kd, v0 : v0 + BV])
                        T.reduce_sum(state_f, red_v_f, dim=0, clear=True)

                    for j in T.Parallel(BV):
                        scratch_sh[128 + j] = red_v_f[j]
                    T.sync_threads()
                    for idx in T.serial(bv_iters):
                        vj = idx * threads + tid
                        if vj < BV:
                            Out[sr_v, hx, v0 + vj] = scratch_sh[128 + vj]
                else:
                    for i, j in T.Parallel(K_PAD, BV):
                        vc = v0 + j
                        in_b = (i < Kd) & (vc < Vd)
                        si = T.min(i, Kd - 1)
                        sv = T.min(vc, Vd - 1)
                        raw_s = T.if_then_else(
                            in_b & (has_init_v != 0),
                            T.Cast(accum, State0[read_slot64, hx, si, sv]),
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
                            StateF[base_slot64, hx, i, vc] = T.Cast(state_ts, s_new)
                    T.reduce_sum(prod_f, red_v_f, dim=0, clear=True)
                    for j in T.Parallel(BV):
                        scratch_sh[128 + j] = red_v_f[j]
                    T.sync_threads()
                    for idx in T.serial(bv_iters):
                        vj = idx * threads + tid
                        if vj < BV:
                            vc = v0 + vj
                            if vc < Vd:
                                Out[sr_v, hx, vc] = scratch_sh[128 + vj]

            for _z in T.serial(zero_nonlive_v):
                for idx in T.serial(bv_iters):
                    vj = idx * threads + tid
                    if vj < BV:
                        vc = v0 + vj
                        if vc < Vd:
                            Out[sr_v, hx, vc] = 0.0

            head_iters_v = T.if_then_else(q0_v > 0, (q0_v + NR - 1) // NR, 0)
            for p in T.serial(head_iters_v):
                tok = rx + p * NR
                if tok < q0_v:
                    for idx in T.serial(bv_iters):
                        vj = idx * threads + tid
                        if vj < BV:
                            vc = v0 + vj
                            if vc < Vd:
                                Out[tok, hx, vc] = 0.0

            tail_iters_v = T.if_then_else(q_end_v < NT, (NT - q_end_v + NR - 1) // NR, 0)
            for p in T.serial(tail_iters_v):
                tok = q_end_v + rx + p * NR
                if tok < NT:
                    for idx in T.serial(bv_iters):
                        vj = idx * threads + tid
                        if vj < BV:
                            vc = v0 + vj
                            if vc < Vd:
                                Out[tok, hx, vc] = 0.0

    return rkda_decode_step


def make_rkda_build_chunks_prim_func(
    *,
    num_slots: int,
    num_heads: int,
    k_dim: int,
    block_t: int,
    short_row_max: int,
    short_thresh: int,
    has_state_indices: bool,
    has_init_mask: bool,
    has_read_offset: bool,
    has_commit_lens: bool,
    q_dtype,
):
    """Build single-warp metadata kernel computing ``ReqMeta`` and ``ChunkMeta``.

    Grid: ``T.Kernel(1, threads=32)``.

    ``ReqMeta[r, 0..7]`` stores:
        ``[sr, lens, vc_start, nc_r, safe_read_slot, safe_base_slot, commit, flags]``
    where ``flags`` packs:
        - bit 0: ``is_live``
        - bit 1: ``has_init``
        - bit 2: ``run_in_short_direct``
        - bit 3: ``is_spec_short`` (``lens <= short_row_max``: round & capture per token)

    Buffer contract (``out_idx=None``):
        Inputs (0..5): ``(QueryStartLoc, StateIndicesOrQSL, HasInitOrQSL, ReadOffsetOrQSL, CommitLensOrQSL, QRef)``
        Outputs (0..1): ``(ChunkMeta [MC, 4], ReqMeta [NR, 8])``
    """
    NS = int(num_slots)
    H = int(num_heads)
    Kd = int(k_dim)
    BT = int(block_t)
    SHORT_ROW_MAX = int(short_row_max)
    SHORT_THRESH = int(short_thresh)
    q_ts = _dtype_str(q_dtype)

    NT = tilelang_dynamic("NT", "int32")
    NR = tilelang_dynamic("NR", "int32")
    NR_P1 = tilelang_dynamic("NR_P1", "int32")
    MC = tilelang_dynamic("MC", "int32")

    @T.prim_func
    def rkda_build_chunks(
        QueryStartLoc: T.Tensor((NR_P1,), "int32"),
        StateIndices: T.Tensor((NR,), "int32"),
        HasInit: T.Tensor((NR,), "int32"),
        ReadOffset: T.Tensor((NR,), "int32"),
        CommitLens: T.Tensor((NR,), "int32"),
        QRef: T.Tensor((NT, H, Kd), q_ts),
        ChunkMeta: T.Tensor((MC, 4), "int32"),
        ReqMeta: T.Tensor((NR, 8), "int32"),
    ):
        with T.Kernel(1, threads=32) as (_bx,):
            tid = T.get_thread_binding(0)
            _qref = T.alloc_var("float32")
            vc_v = T.alloc_var("int32")
            sr_v = T.alloc_var("int32")
            er_v = T.alloc_var("int32")
            lens_v = T.alloc_var("int32")
            base_v = T.alloc_var("int32")
            off_v = T.alloc_var("int32")
            is_spec_short_v = T.alloc_var("int32")
            commit_raw_v = T.alloc_var("int32")
            commit_v = T.alloc_var("int32")
            last_cap_v = T.alloc_var("int32")
            read_v = T.alloc_var("int32")
            live_v = T.alloc_var("int32")
            init_v = T.alloc_var("int32")
            safe_read_v = T.alloc_var("int32")
            safe_base_v = T.alloc_var("int32")
            use_chunk_v = T.alloc_var("int32")
            run_short_v = T.alloc_var("int32")
            flags_v = T.alloc_var("int32")
            nc_r_v = T.alloc_var("int32")
            c_start_v = T.alloc_var("int32")
            c_len_v = T.alloc_var("int32")

            if tid == 0:
                _qref = T.Cast("float32", QRef[0, 0, 0])
                vc_v = 0
                for r in T.serial(NR):
                    sr_v = T.min(T.max(T.Cast("int32", QueryStartLoc[r]), 0), NT)
                    er_v = T.min(T.max(T.Cast("int32", QueryStartLoc[r + 1]), sr_v), NT)
                    lens_v = er_v - sr_v
                    if has_state_indices:
                        base_v = T.Cast("int32", StateIndices[r])
                    else:
                        base_v = r
                    if has_read_offset:
                        off_v = T.Cast("int32", ReadOffset[r])
                    else:
                        off_v = 0
                    is_spec_short_v = T.if_then_else(lens_v <= SHORT_ROW_MAX, 1, 0)
                    if has_commit_lens:
                        commit_raw_v = T.Cast("int32", CommitLens[r])
                    else:
                        commit_raw_v = lens_v
                    commit_v = T.if_then_else(
                        is_spec_short_v != 0,
                        T.min(T.max(commit_raw_v, 1), T.max(lens_v, 1)),
                        lens_v,
                    )
                    last_cap_v = base_v + T.if_then_else(is_spec_short_v != 0, lens_v - commit_v, 0)
                    read_v = base_v + off_v
                    live_v = T.if_then_else(
                        (lens_v > 0) & (base_v >= 0) & (off_v >= 0) & (read_v < NS) & (last_cap_v < NS),
                        1,
                        0,
                    )
                    if has_init_mask:
                        init_v = T.if_then_else(T.Cast("int32", HasInit[r]) != 0, 1, 0)
                    else:
                        init_v = 1
                    safe_read_v = T.if_then_else(live_v != 0, read_v, 0)
                    safe_base_v = T.if_then_else(live_v != 0, base_v, 0)
                    if SHORT_THRESH > 0:
                        use_chunk_v = T.if_then_else((live_v != 0) & (lens_v > SHORT_THRESH), 1, 0)
                    else:
                        use_chunk_v = 0
                    run_short_v = T.if_then_else((live_v != 0) & (use_chunk_v == 0), 1, 0)
                    flags_v = live_v | (init_v << 1) | (run_short_v << 2) | (is_spec_short_v << 3)

                    ReqMeta[r, 0] = sr_v
                    ReqMeta[r, 1] = lens_v
                    ReqMeta[r, 2] = vc_v
                    ReqMeta[r, 3] = 0
                    ReqMeta[r, 4] = safe_read_v
                    ReqMeta[r, 5] = safe_base_v
                    ReqMeta[r, 6] = commit_v
                    ReqMeta[r, 7] = flags_v

                    if use_chunk_v != 0:
                        nc_r_v = (lens_v + BT - 1) // BT
                        ReqMeta[r, 3] = nc_r_v
                        for k in T.serial(nc_r_v):
                            if vc_v < MC:
                                c_start_v = sr_v + k * BT
                                c_len_v = T.min(BT, er_v - c_start_v)
                                ChunkMeta[vc_v, 0] = c_start_v
                                ChunkMeta[vc_v, 1] = c_len_v
                                ChunkMeta[vc_v, 2] = r
                                ChunkMeta[vc_v, 3] = safe_base_v
                                vc_v = vc_v + 1

                for rem in T.serial(MC):
                    if rem >= vc_v:
                        ChunkMeta[rem, 0] = 0
                        ChunkMeta[rem, 1] = 0
                        ChunkMeta[rem, 2] = -1
                        ChunkMeta[rem, 3] = -1

    return rkda_build_chunks


def make_rkda_short_direct_prim_func(
    *,
    num_heads: int,
    k_dim: int,
    v_dim: int,
    use_qk_l2norm: bool,
    q_dtype,
    state_dtype,
):
    """Build ``Dv``-tiled direct per-request KDA kernel for short/decode/verify rows.

    Grid: ``T.Kernel(NR, H, V // BV, threads=threads)`` with ``BV = 32`` for
    ``V >= 64`` divisible by 32, else ``V``.

    Executes only rows flagged ``run_in_short_direct`` in ``ReqMeta``. Long chunk
    rows exit in 0 iterations. Non-live rows and unowned leading/trailing padding
    tokens are cooperatively zeroed in ``Out``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={5: 1}``):
        Inputs (0..7): ``(Q, K, V, Beta, Decay, State0, QueryStartLoc, ReqMeta)``
        Outputs (0..1): ``(Out [NT, H, V] fp32, StateF [NS, H, K, V] state_ts)``
    """
    q_ts = _dtype_str(q_dtype)
    state_ts = _dtype_str(state_dtype)
    accum = "float32"
    H, Kd, Vd = int(num_heads), int(k_dim), int(v_dim)
    BV = 32 if (Vd >= 64 and (Vd % 32 == 0)) else Vd
    NUM_VB = Vd // BV
    area = Kd * BV
    if area <= 64:
        threads = 32
    elif area >= 8192:
        threads = 512
    elif area > 4096:
        threads = 256
    else:
        threads = 128
    scale = 1.0 / math.sqrt(Kd)
    K_SH_LEN = max(256, ((Kd + 255) // 256) * 256)
    RED_SH_LEN = max(256, 2 * threads)
    k_iters = (Kd + threads - 1) // threads
    red_steps = int(threads).bit_length() - 1
    l2_eps = _l2_eps_for_dtype(q_ts)
    round_l2 = q_ts != "float32"

    NT = tilelang_dynamic("NT", "int32")
    NS = tilelang_dynamic("NS", "int32")
    NR = tilelang_dynamic("NR", "int32")
    NR_P1 = tilelang_dynamic("NR_P1", "int32")

    @T.prim_func
    def rkda_short_direct(
        Q: T.Tensor((NT, H, Kd), q_ts),
        K: T.Tensor((NT, H, Kd), q_ts),
        V: T.Tensor((NT, H, Vd), q_ts),
        Beta: T.Tensor((NT, H), accum),
        Decay: T.Tensor((NT, H, Kd), accum),
        State0: T.Tensor((NS, H, Kd, Vd), state_ts),
        QueryStartLoc: T.Tensor((NR_P1,), "int32"),
        ReqMeta: T.Tensor((NR, 8), "int32"),
        Out: T.Tensor((NT, H, Vd), accum),
        StateF: T.Tensor((NS, H, Kd, Vd), state_ts),
    ):
        with T.Kernel(NR, H, NUM_VB, threads=threads) as (rx, hx, vbx):
            tid = T.get_thread_binding(0)
            v_base = vbx * BV

            sr_v = T.alloc_var("int32")
            lens_v = T.alloc_var("int32")
            read_slot_v = T.alloc_var("int32")
            base_slot_v = T.alloc_var("int32")
            commit_v = T.alloc_var("int32")
            flags_v = T.alloc_var("int32")
            is_live_v = T.alloc_var("int32")
            has_init_v = T.alloc_var("int32")
            run_short_v = T.alloc_var("int32")
            is_spec_short_v = T.alloc_var("int32")
            zero_nonlive_v = T.alloc_var("int32")
            do_cap_v = T.alloc_var("int32")
            cap_slot_v = T.alloc_var("int32")
            q0_v = T.alloc_var("int32")
            q_end_v = T.alloc_var("int32")
            head_iters_v = T.alloc_var("int32")
            tail_iters_v = T.alloc_var("int32")

            beta_v = T.alloc_var(accum)
            if use_qk_l2norm:
                sq_q_v = T.alloc_var(accum)
                sq_k_v = T.alloc_var(accum)

            state = T.alloc_fragment((Kd, BV), accum)
            prod_2d = T.alloc_fragment((Kd, BV), accum)
            k_state_f = T.alloc_fragment((BV,), accum)
            q_state_f = T.alloc_fragment((BV,), accum)

            # Every SMEM allocation is >= 1024B and an exact 1024B multiple for Blackwell SM100.
            # scratch_sh packs: [0..BV) v_s, [64..64+BV) v_new_s, [128..128+BV) q_state_s,
            # [192] inv_q, [193] inv_k.
            q_s = T.alloc_shared((K_SH_LEN,), accum)
            k_s = T.alloc_shared((K_SH_LEN,), accum)
            g_s = T.alloc_shared((K_SH_LEN,), accum)
            scratch_sh = T.alloc_shared((256,), accum)
            if use_qk_l2norm:
                red_sh = T.alloc_shared((RED_SH_LEN,), accum)

            sr_v = ReqMeta[rx, 0]
            lens_v = ReqMeta[rx, 1]
            read_slot_v = ReqMeta[rx, 4]
            base_slot_v = ReqMeta[rx, 5]
            commit_v = ReqMeta[rx, 6]
            flags_v = ReqMeta[rx, 7]

            is_live_v = flags_v & 1
            has_init_v = (flags_v >> 1) & 1
            run_short_v = (flags_v >> 2) & 1
            is_spec_short_v = (flags_v >> 3) & 1
            zero_nonlive_v = T.if_then_else((is_live_v == 0) & (lens_v > 0), 1, 0)

            for _run in T.serial(run_short_v):
                for i, j in T.Parallel(Kd, BV):
                    state[i, j] = T.if_then_else(
                        has_init_v != 0,
                        T.Cast(accum, State0[read_slot_v, hx, i, v_base + j]),
                        0.0,
                    )

                for step in T.serial(lens_v):
                    t = sr_v + step
                    if use_qk_l2norm:
                        sq_q_v = 0.0
                        sq_k_v = 0.0
                    for idx in T.serial(k_iters):
                        ki = idx * threads + tid
                        if ki < Kd:
                            q_c = T.Cast(accum, Q[t, hx, ki])
                            k_c = T.Cast(accum, K[t, hx, ki])
                            q_s[ki] = q_c
                            k_s[ki] = k_c
                            g_s[ki] = T.exp(T.min(Decay[t, hx, ki], 20.0))
                            if use_qk_l2norm:
                                if round_l2:
                                    sq_q_v = sq_q_v + T.Cast(accum, T.Cast(q_ts, q_c * q_c))
                                    sq_k_v = sq_k_v + T.Cast(accum, T.Cast(q_ts, k_c * k_c))
                                else:
                                    sq_q_v = sq_q_v + q_c * q_c
                                    sq_k_v = sq_k_v + k_c * k_c
                    for j in T.Parallel(BV):
                        scratch_sh[j] = T.Cast(accum, V[t, hx, v_base + j])
                    T.sync_threads()

                    beta_v = Beta[t, hx]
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
                                q_tot = T.Cast(accum, T.Cast(q_ts, red_sh[0]))
                                k_tot = T.Cast(accum, T.Cast(q_ts, red_sh[threads]))
                                q_den = T.Cast(accum, T.Cast(q_ts, q_tot + l2_eps))
                                k_den = T.Cast(accum, T.Cast(q_ts, k_tot + l2_eps))
                                scratch_sh[192] = T.Cast(accum, T.Cast(q_ts, 1.0 / T.sqrt(q_den)))
                                scratch_sh[193] = T.Cast(accum, T.Cast(q_ts, 1.0 / T.sqrt(k_den)))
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
                                    q_n = T.Cast(accum, T.Cast(q_ts, q_s[ki] * inv_q))
                                    k_n = T.Cast(accum, T.Cast(q_ts, k_s[ki] * inv_k))
                                else:
                                    q_n = q_s[ki] * inv_q
                                    k_n = k_s[ki] * inv_k
                                q_s[ki] = q_n * scale
                                k_s[ki] = k_n
                    else:
                        for idx in T.serial(k_iters):
                            ki = idx * threads + tid
                            if ki < Kd:
                                q_s[ki] = q_s[ki] * scale
                    T.sync_threads()

                    for i, j in T.Parallel(Kd, BV):
                        state[i, j] = state[i, j] * g_s[i]
                        prod_2d[i, j] = k_s[i] * state[i, j]
                    T.reduce_sum(prod_2d, k_state_f, dim=0, clear=True)
                    for j in T.Parallel(BV):
                        scratch_sh[64 + j] = beta_v * (scratch_sh[j] - k_state_f[j])
                    T.sync_threads()

                    for i, j in T.Parallel(Kd, BV):
                        state[i, j] = state[i, j] + k_s[i] * scratch_sh[64 + j]
                        prod_2d[i, j] = q_s[i] * state[i, j]
                    T.reduce_sum(prod_2d, q_state_f, dim=0, clear=True)
                    for j in T.Parallel(BV):
                        scratch_sh[128 + j] = q_state_f[j]
                    T.sync_threads()

                    for j in T.Parallel(BV):
                        Out[t, hx, v_base + j] = scratch_sh[128 + j]

                    do_cap_v = T.if_then_else((is_spec_short_v != 0) & (step >= commit_v - 1), 1, 0)
                    cap_slot_v = T.if_then_else(do_cap_v != 0, base_slot_v + step - (commit_v - 1), 0)
                    for i, j in T.Parallel(Kd, BV):
                        s_cast = T.Cast(state_ts, state[i, j])
                        state[i, j] = T.if_then_else(is_spec_short_v != 0, T.Cast(accum, s_cast), state[i, j])
                        if do_cap_v != 0:
                            StateF[cap_slot_v, hx, i, v_base + j] = s_cast
                    T.sync_threads()

                for i, j in T.Parallel(Kd, BV):
                    if is_spec_short_v == 0:
                        StateF[base_slot_v, hx, i, v_base + j] = T.Cast(state_ts, state[i, j])

            for _z in T.serial(zero_nonlive_v):
                for step in T.serial(lens_v):
                    t = sr_v + step
                    for j in T.Parallel(BV):
                        Out[t, hx, v_base + j] = 0.0

            q0_v = T.min(T.max(T.Cast("int32", QueryStartLoc[0]), 0), NT)
            q_end_v = T.min(T.max(T.Cast("int32", QueryStartLoc[NR]), q0_v), NT)
            head_iters_v = T.if_then_else(q0_v > 0, (q0_v + NR - 1) // NR, 0)
            for p in T.serial(head_iters_v):
                tok = rx + p * NR
                for j in T.Parallel(BV):
                    if tok < q0_v:
                        Out[tok, hx, v_base + j] = 0.0

            tail_iters_v = T.if_then_else(q_end_v < NT, (NT - q_end_v + NR - 1) // NR, 0)
            for p in T.serial(tail_iters_v):
                tok = q_end_v + rx + p * NR
                for j in T.Parallel(BV):
                    if tok < NT:
                        Out[tok, hx, v_base + j] = 0.0

    return rkda_short_direct


def make_rkda_chunk_wy_prep_prim_func(
    *,
    num_heads: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    use_qk_l2norm: bool,
    high_prec: bool,
    q_dtype,
    threads: int = 128,
):
    """Stage 1: Per-channel prefix sums, 2-level packed WGMMA ``pair`` & ``attn_qk``, FP32 ``T``, ``W``, ``U``.

    Grid: ``T.Kernel(MC, H, threads=threads)``. Inactive virtual chunks (``clen == 0``)
    exit in 0 iterations. Every exponential argument is ``<= 0`` (zero overflow even
    without ``decay_lower_bound``).

    When ``high_prec=False`` (serving ``precision="default"``), ``W``, ``Attn_qk``,
    ``Q_hat``, and ``K_hat`` are stored in ``bfloat16`` (2x lower HBM traffic while
    producing the identical BF16 Tensor-Core operands for Stages 2 & 3).

    Buffer contract (``out_idx=None``):
        Inputs (0..5): ``(Q, K, V, Beta, Decay, ChunkMeta)``
        Outputs (0..5): ``(W, U, G_cs, Attn_qk, Q_hat, K_hat)``
    """
    q_ts = _dtype_str(q_dtype)
    bf = "bfloat16"
    accum = "float32"
    mid_ts = accum if high_prec else bf
    H, Kd, Vd = int(num_heads), int(k_dim), int(v_dim)
    BT = int(block_t)
    BK = 32
    BV = 32
    NB16 = BT // 16
    N32 = BT // 32
    scale = 1.0 / math.sqrt(Kd)
    l2_eps = _l2_eps_for_dtype(q_ts)
    round_l2 = q_ts != "float32"

    NT = tilelang_dynamic("NT", "int32")
    MC = tilelang_dynamic("MC", "int32")

    @T.prim_func
    def rkda_chunk_wy_prep(
        Q: T.Tensor((NT, H, Kd), q_ts),
        K: T.Tensor((NT, H, Kd), q_ts),
        V: T.Tensor((NT, H, Vd), q_ts),
        Beta: T.Tensor((NT, H), accum),
        Decay: T.Tensor((NT, H, Kd), accum),
        ChunkMeta: T.Tensor((MC, 4), "int32"),
        W: T.Tensor((MC, H, BT, Kd), mid_ts),
        U: T.Tensor((MC, H, BT, Vd), accum),
        G_cs: T.Tensor((MC, H, BT, Kd), accum),
        Attn_qk: T.Tensor((MC, H, BT, BT), mid_ts),
        Q_hat: T.Tensor((MC, H, BT, Kd), mid_ts),
        K_hat: T.Tensor((MC, H, BT, Kd), mid_ts),
    ):
        with T.Kernel(MC, H, threads=threads) as (vc, hx):
            t_start = T.alloc_var("int32")
            clen = T.alloc_var("int32")
            has_chunk = T.alloc_var("int32")

            beta_s = T.alloc_shared((BT,), accum)
            q_inv_s = T.alloc_shared((BT,), accum)
            k_inv_s = T.alloc_shared((BT,), accum)

            A_s = T.alloc_shared((BT, BT), accum)
            T_s = T.alloc_shared((BT, BT), accum)
            M_s = T.alloc_shared((32, 32), accum)
            gc_a_s = T.alloc_shared((BT, BK), accum)
            gc_b_s = T.alloc_shared((BT, BK), accum)
            Q_s = T.alloc_shared((BT, BK), accum)
            K_s = T.alloc_shared((BT, BK), accum)

            T_hi_sh = T.alloc_shared((BT, BT), bf)
            L_hi_sh = T.alloc_shared((BT, BK), bf)
            L_lo_sh = T.alloc_shared((BT, BK), bf)
            R_hi_sh = T.alloc_shared((32, BK), bf)
            R_lo_sh = T.alloc_shared((32, BK), bf)
            if high_prec:
                T_lo_sh = T.alloc_shared((BT, BT), bf)

            C1_f = T.alloc_fragment((BT, 32), accum)
            if BT == 64:
                C2_f = T.alloc_fragment((BT, 32), accum)
            diag_pair_f = T.alloc_fragment((BT, 16), accum)
            diag_aqk_f = T.alloc_fragment((BT, 16), accum)
            W_f = T.alloc_fragment((BT, BK), accum)
            U_f = T.alloc_fragment((BT, BV), accum)
            row_acc = T.alloc_fragment((NB16, 16), accum)
            M1_f = T.alloc_fragment((N32 * 16, 16), accum)
            if BT == 64:
                M2_f = T.alloc_fragment((32, 32), accum)
            if use_qk_l2norm:
                sq_q_f = T.alloc_fragment((BT, BK), accum)
                sq_k_f = T.alloc_fragment((BT, BK), accum)
                q_norm_f = T.alloc_fragment((BT,), accum)
                k_norm_f = T.alloc_fragment((BT,), accum)
                q_sum_f = T.alloc_fragment((BT,), accum)
                k_sum_f = T.alloc_fragment((BT,), accum)

            t_start = ChunkMeta[vc, 0]
            clen = ChunkMeta[vc, 1]
            has_chunk = T.if_then_else(clen > 0, 1, 0)

            for _run in T.serial(has_chunk):
                # 1. Load beta
                for i in T.Parallel(BT):
                    in_b = i < clen
                    t = T.min(t_start + i, NT - 1)
                    beta_s[i] = T.if_then_else(in_b, Beta[t, hx], 0.0)
                T.sync_threads()

                # 2. Compute L2 norms of Q and K (matching decode/XLA input-dtype l2norm rounding)
                if use_qk_l2norm:
                    T.clear(q_sum_f)
                    T.clear(k_sum_f)
                    for kb in T.serial(Kd // BK):
                        k_base = kb * BK
                        for i, d in T.Parallel(BT, BK):
                            in_b = i < clen
                            t = T.min(t_start + i, NT - 1)
                            qv = T.if_then_else(in_b, T.Cast(accum, Q[t, hx, k_base + d]), 0.0)
                            kv = T.if_then_else(in_b, T.Cast(accum, K[t, hx, k_base + d]), 0.0)
                            if round_l2:
                                sq_q_f[i, d] = T.Cast(accum, T.Cast(q_ts, qv * qv))
                                sq_k_f[i, d] = T.Cast(accum, T.Cast(q_ts, kv * kv))
                            else:
                                sq_q_f[i, d] = qv * qv
                                sq_k_f[i, d] = kv * kv
                        T.reduce_sum(sq_q_f, q_norm_f, dim=1, clear=True)
                        T.reduce_sum(sq_k_f, k_norm_f, dim=1, clear=True)
                        for i in T.Parallel(BT):
                            q_sum_f[i] = q_sum_f[i] + q_norm_f[i]
                            k_sum_f[i] = k_sum_f[i] + k_norm_f[i]
                    for i in T.Parallel(BT):
                        in_b = i < clen
                        if round_l2:
                            q_den = T.Cast(accum, T.Cast(q_ts, T.Cast(accum, T.Cast(q_ts, q_sum_f[i])) + l2_eps))
                            k_den = T.Cast(accum, T.Cast(q_ts, T.Cast(accum, T.Cast(q_ts, k_sum_f[i])) + l2_eps))
                            q_inv_s[i] = T.if_then_else(in_b, T.Cast(accum, T.Cast(q_ts, 1.0 / T.sqrt(q_den))), 1.0)
                            k_inv_s[i] = T.if_then_else(in_b, T.Cast(accum, T.Cast(q_ts, 1.0 / T.sqrt(k_den))), 1.0)
                        else:
                            q_inv_s[i] = T.if_then_else(in_b, 1.0 / T.sqrt(q_sum_f[i] + l2_eps), 1.0)
                            k_inv_s[i] = T.if_then_else(in_b, 1.0 / T.sqrt(k_sum_f[i] + l2_eps), 1.0)
                else:
                    for i in T.Parallel(BT):
                        q_inv_s[i] = 1.0
                        k_inv_s[i] = 1.0
                T.sync_threads()

                # 3. Accumulate 2-level packed WGMMA off-diagonal blocks + exact 16x16 diagonals
                T.clear(C1_f)
                if BT == 64:
                    T.clear(C2_f)
                T.clear(diag_pair_f)
                T.clear(diag_aqk_f)

                for kb in T.serial(Kd // BK):
                    k_base = kb * BK
                    for i, d in T.Parallel(BT, BK):
                        in_b = i < clen
                        t = T.min(t_start + i, NT - 1)
                        if round_l2 and use_qk_l2norm:
                            q_raw = T.if_then_else(in_b, T.Cast(accum, Q[t, hx, k_base + d]), 0.0)
                            k_raw = T.if_then_else(in_b, T.Cast(accum, K[t, hx, k_base + d]), 0.0)
                            qv = T.Cast(accum, T.Cast(q_ts, q_raw * q_inv_s[i])) * scale
                            kv = T.Cast(accum, T.Cast(q_ts, k_raw * k_inv_s[i]))
                        else:
                            qv = T.if_then_else(in_b, T.Cast(accum, Q[t, hx, k_base + d]) * q_inv_s[i] * scale, 0.0)
                            kv = T.if_then_else(in_b, T.Cast(accum, K[t, hx, k_base + d]) * k_inv_s[i], 0.0)
                        gv = T.if_then_else(in_b, Decay[t, hx, k_base + d], 0.0)
                        Q_hat[vc, hx, i, k_base + d] = T.Cast(mid_ts, qv)
                        K_hat[vc, hx, i, k_base + d] = T.Cast(mid_ts, kv)
                        Q_s[i, d] = qv
                        K_s[i, d] = kv
                        gc_a_s[i, d] = gv
                    T.sync_threads()

                    # 2D Ping-Pong Hillis-Steele per-channel prefix sum along axis 0
                    for i, d in T.Parallel(BT, BK):
                        gc_b_s[i, d] = T.if_then_else(i >= 1, gc_a_s[i, d] + gc_a_s[T.max(i - 1, 0), d], gc_a_s[i, d])
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        gc_a_s[i, d] = T.if_then_else(i >= 2, gc_b_s[i, d] + gc_b_s[T.max(i - 2, 0), d], gc_b_s[i, d])
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        gc_b_s[i, d] = T.if_then_else(i >= 4, gc_a_s[i, d] + gc_a_s[T.max(i - 4, 0), d], gc_a_s[i, d])
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        gc_a_s[i, d] = T.if_then_else(i >= 8, gc_b_s[i, d] + gc_b_s[T.max(i - 8, 0), d], gc_b_s[i, d])
                    T.sync_threads()
                    for i, d in T.Parallel(BT, BK):
                        gc_b_s[i, d] = T.if_then_else(i >= 16, gc_a_s[i, d] + gc_a_s[T.max(i - 16, 0), d], gc_a_s[i, d])
                    T.sync_threads()
                    if BT == 64:
                        for i, d in T.Parallel(BT, BK):
                            gc_a_s[i, d] = T.if_then_else(
                                i >= 32, gc_b_s[i, d] + gc_b_s[T.max(i - 32, 0), d], gc_b_s[i, d]
                            )
                        T.sync_threads()
                    else:
                        for i, d in T.Parallel(BT, BK):
                            gc_a_s[i, d] = gc_b_s[i, d]
                        T.sync_threads()

                    for i, d in T.Parallel(BT, BK):
                        G_cs[vc, hx, i, k_base + d] = gc_a_s[i, d]

                    if BT == 64:
                        # GEMM #1 (64, 32, BK): rows 32..63 vs cols 0..31 around r32 = gc[32]
                        for i, d in T.Parallel(64, BK):
                            src_r = 32 + (i % 32)
                            a32 = T.exp(T.min(gc_a_s[src_r, d] - gc_a_s[32, d], 0.0))
                            val = T.if_then_else(
                                i < 32,
                                K_s[src_r, d] * beta_s[src_r] * a32,
                                Q_s[src_r, d] * a32,
                            )
                            hi = T.Cast(bf, val)
                            L_hi_sh[i, d] = hi
                            L_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, hi))
                        for j, d in T.Parallel(32, BK):
                            b32 = T.exp(T.min(gc_a_s[32, d] - gc_a_s[j, d], 0.0))
                            val = K_s[j, d] * b32
                            hi = T.Cast(bf, val)
                            R_hi_sh[j, d] = hi
                            R_lo_sh[j, d] = T.Cast(bf, val - T.Cast(accum, hi))
                        T.sync_threads()
                        T.gemm(L_hi_sh, R_hi_sh, C1_f, transpose_B=True)
                        T.gemm(L_hi_sh, R_lo_sh, C1_f, transpose_B=True)
                        T.gemm(L_lo_sh, R_hi_sh, C1_f, transpose_B=True)
                        T.sync_threads()

                        # GEMM #2 (64, 32, BK): (16:32, 0:16) around r1=gc[16] & (48:64, 32:48) around r3=gc[48]
                        for i, d in T.Parallel(64, BK):
                            grp = i // 32
                            is_q = (i % 32) >= 16
                            off = i % 16
                            ref_r = T.if_then_else(grp == 0, 16, 48)
                            src_r = ref_r + off
                            af = T.exp(T.min(gc_a_s[src_r, d] - gc_a_s[ref_r, d], 0.0))
                            val = T.if_then_else(
                                is_q,
                                Q_s[src_r, d] * af,
                                K_s[src_r, d] * beta_s[src_r] * af,
                            )
                            hi = T.Cast(bf, val)
                            L_hi_sh[i, d] = hi
                            L_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, hi))
                        for j, d in T.Parallel(32, BK):
                            grp = j // 16
                            off = j % 16
                            ref_r = T.if_then_else(grp == 0, 16, 48)
                            src_c = T.if_then_else(grp == 0, off, 32 + off)
                            bfac = T.exp(T.min(gc_a_s[ref_r, d] - gc_a_s[src_c, d], 0.0))
                            val = K_s[src_c, d] * bfac
                            hi = T.Cast(bf, val)
                            R_hi_sh[j, d] = hi
                            R_lo_sh[j, d] = T.Cast(bf, val - T.Cast(accum, hi))
                        T.sync_threads()
                        T.gemm(L_hi_sh, R_hi_sh, C2_f, transpose_B=True)
                        T.gemm(L_hi_sh, R_lo_sh, C2_f, transpose_B=True)
                        T.gemm(L_lo_sh, R_hi_sh, C2_f, transpose_B=True)
                        T.sync_threads()
                    else:
                        # BT == 32: single (32, 32, BK) GEMM for (16:32, 0:16) around r1 = gc[16]
                        for i, d in T.Parallel(32, BK):
                            is_q = i >= 16
                            src_r = 16 + (i % 16)
                            af = T.exp(T.min(gc_a_s[src_r, d] - gc_a_s[16, d], 0.0))
                            val = T.if_then_else(
                                is_q,
                                Q_s[src_r, d] * af,
                                K_s[src_r, d] * beta_s[src_r] * af,
                            )
                            hi = T.Cast(bf, val)
                            L_hi_sh[i, d] = hi
                            L_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, hi))
                        for j, d in T.Parallel(32, BK):
                            in_c = j < 16
                            src_c = T.min(j, 15)
                            bfac = T.if_then_else(in_c, T.exp(T.min(gc_a_s[16, d] - gc_a_s[src_c, d], 0.0)), 0.0)
                            val = K_s[src_c, d] * bfac
                            hi = T.Cast(bf, val)
                            R_hi_sh[j, d] = hi
                            R_lo_sh[j, d] = T.Cast(bf, val - T.Cast(accum, hi))
                        T.sync_threads()
                        T.gemm(L_hi_sh, R_hi_sh, C1_f, transpose_B=True)
                        T.gemm(L_hi_sh, R_lo_sh, C1_f, transpose_B=True)
                        T.gemm(L_lo_sh, R_hi_sh, C1_f, transpose_B=True)
                        T.sync_threads()

                    # Exact IEEE FP32 diagonal 16x16 triangles (pure SMEM reads)
                    for m in T.serial(BK):
                        for i, c in T.Parallel(BT, 16):
                            j = (i // 16) * 16 + c
                            if c <= (i % 16):
                                e = T.exp(T.min(gc_a_s[i, m] - gc_a_s[j, m], 0.0))
                                ke = K_s[j, m] * e
                                diag_pair_f[i, c] = diag_pair_f[i, c] + K_s[i, m] * beta_s[i] * ke
                                diag_aqk_f[i, c] = diag_aqk_f[i, c] + Q_s[i, m] * ke
                    T.sync_threads()

                # 4. Assemble A_s (strict lower) and write Attn_qk (inclusive lower)
                for i, j in T.Parallel(BT, BT):
                    A_s[i, j] = 0.0
                    T_s[i, j] = T.if_then_else(i == j, 1.0, 0.0)
                    Attn_qk[vc, hx, i, j] = T.Cast(mid_ts, 0.0)
                T.sync_threads()

                if BT == 64:
                    for i, j in T.Parallel(64, 32):
                        if i < 32:
                            A_s[32 + i, j] = C1_f[i, j]
                        else:
                            Attn_qk[vc, hx, i, j] = T.Cast(mid_ts, C1_f[i, j])
                    for i, j in T.Parallel(64, 32):
                        if (i < 16) & (j < 16):
                            A_s[16 + i, j] = C2_f[i, j]
                        if (i >= 16) & (i < 32) & (j < 16):
                            Attn_qk[vc, hx, i, j] = T.Cast(mid_ts, C2_f[i, j])
                        if (i >= 32) & (i < 48) & (j >= 16):
                            A_s[48 + (i - 32), 32 + (j - 16)] = C2_f[i, j]
                        if (i >= 48) & (j >= 16):
                            Attn_qk[vc, hx, i, 32 + (j - 16)] = T.Cast(mid_ts, C2_f[i, j])
                else:
                    for i, j in T.Parallel(32, 32):
                        if (i < 16) & (j < 16):
                            A_s[16 + i, j] = C1_f[i, j]
                        if (i >= 16) & (j < 16):
                            Attn_qk[vc, hx, i, j] = T.Cast(mid_ts, C1_f[i, j])

                for i, c in T.Parallel(BT, 16):
                    col = (i // 16) * 16 + c
                    if c < (i % 16):
                        A_s[i, col] = diag_pair_f[i, c]
                    if c <= (i % 16):
                        Attn_qk[vc, hx, i, col] = T.Cast(mid_ts, diag_aqk_f[i, c])
                T.sync_threads()

                # 5. Exact IEEE FP32 unit lower-triangular inverse T_s = (I + A_s)^{-1} inside SMEM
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
                    tv = T_s[i, j]
                    thi = T.Cast(bf, tv)
                    T_hi_sh[i, j] = thi
                    if high_prec:
                        T_lo_sh[i, j] = T.Cast(bf, tv - T.Cast(accum, thi))
                T.sync_threads()

                # 6. WY factor W = T @ (beta * exp(gc) * K_hat) via Tensor-Core T.gemm
                for kb in T.serial(Kd // BK):
                    k_base = kb * BK
                    for i, d in T.Parallel(BT, BK):
                        val = (
                            T.Cast(accum, K_hat[vc, hx, i, k_base + d])
                            * beta_s[i]
                            * T.exp(T.min(G_cs[vc, hx, i, k_base + d], 0.0))
                        )
                        hi = T.Cast(bf, val)
                        L_hi_sh[i, d] = hi
                        if high_prec:
                            L_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, hi))
                    T.sync_threads()
                    T.clear(W_f)
                    T.gemm(T_hi_sh, L_hi_sh, W_f)
                    if high_prec:
                        T.gemm(T_hi_sh, L_lo_sh, W_f)
                        T.gemm(T_lo_sh, L_hi_sh, W_f)
                    for i, d in T.Parallel(BT, BK):
                        W[vc, hx, i, k_base + d] = T.Cast(mid_ts, W_f[i, d])
                    T.sync_threads()

                # 7. WY factor U = T @ (beta * V) via Tensor-Core T.gemm
                for vb in T.serial(Vd // BV):
                    v_base = vb * BV
                    for i, d in T.Parallel(BT, BV):
                        in_b = i < clen
                        t = T.min(t_start + i, NT - 1)
                        vv = T.if_then_else(in_b, T.Cast(accum, V[t, hx, v_base + d]), 0.0)
                        val = vv * beta_s[i]
                        hi = T.Cast(bf, val)
                        L_hi_sh[i, d] = hi
                        if high_prec:
                            L_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, hi))
                    T.sync_threads()
                    T.clear(U_f)
                    T.gemm(T_hi_sh, L_hi_sh, U_f)
                    if high_prec:
                        T.gemm(T_hi_sh, L_lo_sh, U_f)
                        T.gemm(T_lo_sh, L_hi_sh, U_f)
                    for i, d in T.Parallel(BT, BV):
                        U[vc, hx, i, v_base + d] = U_f[i, d]
                    T.sync_threads()

    return rkda_chunk_wy_prep


def make_rkda_chunk_state_rec_prim_func(
    *,
    num_heads: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    high_prec: bool,
    state_dtype,
):
    """Stage 2: Per-request parallel inter-chunk KDA state recurrence via Tensor-Core ``T.gemm``.

    Grid: ``T.Kernel(NR, H, V // BV, threads=threads)`` with ``BV = 32``.
    All long requests advance in parallel across their own ``O(ceil(L / BT))`` chunks.
    Short/empty rows exit in 0 iterations. Updates ``StatePool`` in-place via
    ``input_output_aliases={5: 0}``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={5: 0}``):
        Inputs (0..5): ``(W, U, K_hat, G_cs, ReqMeta, StateIn)``
        Outputs (0..2): ``(StateOut, PrevH [MC, H, K, V] mid_ts, V_new_all [MC, H, BT, V] mid_ts)``
    """
    bf = "bfloat16"
    accum = "float32"
    mid_ts = accum if high_prec else bf
    state_ts = _dtype_str(state_dtype)
    H, Kd, Vd = int(num_heads), int(k_dim), int(v_dim)
    BT = int(block_t)
    BV = 32
    NUM_VB = Vd // BV
    threads = 256 if (Kd * BV > 4096) else 128

    NS = tilelang_dynamic("NS", "int32")
    NR = tilelang_dynamic("NR", "int32")
    MC = tilelang_dynamic("MC", "int32")

    @T.prim_func
    def rkda_chunk_state_rec(
        W: T.Tensor((MC, H, BT, Kd), mid_ts),
        U: T.Tensor((MC, H, BT, Vd), accum),
        K_hat: T.Tensor((MC, H, BT, Kd), mid_ts),
        G_cs: T.Tensor((MC, H, BT, Kd), accum),
        ReqMeta: T.Tensor((NR, 8), "int32"),
        StateIn: T.Tensor((NS, H, Kd, Vd), state_ts),
        StateOut: T.Tensor((NS, H, Kd, Vd), state_ts),
        PrevH: T.Tensor((MC, H, Kd, Vd), mid_ts),
        V_new_all: T.Tensor((MC, H, BT, Vd), mid_ts),
    ):
        with T.Kernel(NR, H, NUM_VB, threads=threads) as (rx, hx, vbx):
            v_base = vbx * BV

            vc_start = T.alloc_var("int32")
            nc_r = T.alloc_var("int32")
            read_slot = T.alloc_var("int32")
            base_slot = T.alloc_var("int32")
            has_init = T.alloc_var("int32")
            has_chunks = T.alloc_var("int32")

            H_frag = T.alloc_fragment((Kd, BV), accum)
            VP_frag = T.alloc_fragment((BT, BV), accum)
            H_hi_sh = T.alloc_shared((Kd, BV), bf)
            W_hi_sh = T.alloc_shared((BT, Kd), bf)
            V_hi_sh = T.alloc_shared((BT, BV), bf)
            if high_prec:
                H_lo_sh = T.alloc_shared((Kd, BV), bf)
                W_lo_sh = T.alloc_shared((BT, Kd), bf)
                V_lo_sh = T.alloc_shared((BT, BV), bf)
            g_last_s = T.alloc_shared((Kd,), accum)

            vc_start = ReqMeta[rx, 2]
            nc_r = ReqMeta[rx, 3]
            read_slot = ReqMeta[rx, 4]
            base_slot = ReqMeta[rx, 5]
            has_init = (ReqMeta[rx, 7] >> 1) & 1
            has_chunks = T.if_then_else(nc_r > 0, 1, 0)

            for _run in T.serial(has_chunks):
                for i, j in T.Parallel(Kd, BV):
                    H_frag[i, j] = T.if_then_else(
                        has_init != 0,
                        T.Cast(accum, StateIn[read_slot, hx, i, v_base + j]),
                        0.0,
                    )

                for k_idx in T.serial(nc_r):
                    vc = vc_start + k_idx

                    for i, j in T.Parallel(Kd, BV):
                        hv = H_frag[i, j]
                        PrevH[vc, hx, i, v_base + j] = T.Cast(mid_ts, hv)
                        hhi = T.Cast(bf, hv)
                        H_hi_sh[i, j] = hhi
                        if high_prec:
                            H_lo_sh[i, j] = T.Cast(bf, hv - T.Cast(accum, hhi))
                    for i, d in T.Parallel(BT, Kd):
                        if high_prec:
                            wv = W[vc, hx, i, d]
                            whi = T.Cast(bf, wv)
                            W_hi_sh[i, d] = whi
                            W_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                        else:
                            W_hi_sh[i, d] = W[vc, hx, i, d]
                    for d in T.Parallel(Kd):
                        g_last_s[d] = G_cs[vc, hx, BT - 1, d]
                    T.sync_threads()

                    # V_new = U - W @ H
                    T.clear(VP_frag)
                    T.gemm(W_hi_sh, H_hi_sh, VP_frag)
                    if high_prec:
                        T.gemm(W_hi_sh, H_lo_sh, VP_frag)
                        T.gemm(W_lo_sh, H_hi_sh, VP_frag)
                    T.sync_threads()

                    for i, j in T.Parallel(BT, BV):
                        vn = U[vc, hx, i, v_base + j] - VP_frag[i, j]
                        V_new_all[vc, hx, i, v_base + j] = T.Cast(mid_ts, vn)
                        vhi = T.Cast(bf, vn)
                        V_hi_sh[i, j] = vhi
                        if high_prec:
                            V_lo_sh[i, j] = T.Cast(bf, vn - T.Cast(accum, vhi))

                    for i, d in T.Parallel(BT, Kd):
                        val = T.Cast(accum, K_hat[vc, hx, i, d]) * T.exp(T.min(g_last_s[d] - G_cs[vc, hx, i, d], 0.0))
                        khi = T.Cast(bf, val)
                        W_hi_sh[i, d] = khi
                        if high_prec:
                            W_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, khi))
                    T.sync_threads()

                    # H = H * exp(g_last)[:, None] + K_dec^T @ V_new
                    for i, j in T.Parallel(Kd, BV):
                        H_frag[i, j] = H_frag[i, j] * T.exp(T.min(g_last_s[i], 0.0))
                    T.gemm(W_hi_sh, V_hi_sh, H_frag, transpose_A=True)
                    if high_prec:
                        T.gemm(W_hi_sh, V_lo_sh, H_frag, transpose_A=True)
                        T.gemm(W_lo_sh, V_hi_sh, H_frag, transpose_A=True)
                    T.sync_threads()

                for i, j in T.Parallel(Kd, BV):
                    StateOut[base_slot, hx, i, v_base + j] = T.Cast(state_ts, H_frag[i, j])

    return rkda_chunk_state_rec


def make_rkda_chunk_output_prim_func(
    *,
    num_heads: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    high_prec: bool,
    threads: int = 128,
):
    """Stage 3: Parallel chunk output ``O = (Q_hat * exp(G_cs)) @ PrevH + Attn_qk @ V_new``.

    Grid: ``T.Kernel(MC, H, threads=threads)``. Inactive chunks exit in 0 iterations.
    Writes directly into aliased ``Out`` (preserving short-row outputs).

    Buffer contract (``out_idx=None``, ``input_output_aliases={6: 0}``):
        Inputs (0..6): ``(Q_hat, G_cs, Attn_qk, PrevH, V_new_all, ChunkMeta, OutIn)``
        Output (0): ``Out [NT, H, V] fp32``
    """
    bf = "bfloat16"
    accum = "float32"
    mid_ts = accum if high_prec else bf
    H, Kd, Vd = int(num_heads), int(k_dim), int(v_dim)
    BT = int(block_t)
    BK = 32
    BV = 32

    NT = tilelang_dynamic("NT", "int32")
    MC = tilelang_dynamic("MC", "int32")

    @T.prim_func
    def rkda_chunk_output(
        Q_hat: T.Tensor((MC, H, BT, Kd), mid_ts),
        G_cs: T.Tensor((MC, H, BT, Kd), accum),
        Attn_qk: T.Tensor((MC, H, BT, BT), mid_ts),
        PrevH: T.Tensor((MC, H, Kd, Vd), mid_ts),
        V_new_all: T.Tensor((MC, H, BT, Vd), mid_ts),
        ChunkMeta: T.Tensor((MC, 4), "int32"),
        OutIn: T.Tensor((NT, H, Vd), accum),
        Out: T.Tensor((NT, H, Vd), accum),
    ):
        with T.Kernel(MC, H, threads=threads) as (vc, hx):
            t_start = T.alloc_var("int32")
            clen = T.alloc_var("int32")
            has_chunk = T.alloc_var("int32")

            AQK_hi_sh = T.alloc_shared((BT, BT), bf)
            Q_hi_sh = T.alloc_shared((BT, BK), bf)
            H_hi_sh = T.alloc_shared((BK, BV), bf)
            V_hi_sh = T.alloc_shared((BT, BV), bf)
            if high_prec:
                AQK_lo_sh = T.alloc_shared((BT, BT), bf)
                Q_lo_sh = T.alloc_shared((BT, BK), bf)
                H_lo_sh = T.alloc_shared((BK, BV), bf)
                V_lo_sh = T.alloc_shared((BT, BV), bf)

            O_inter_f = T.alloc_fragment((BT, BV), accum)
            O_intra_f = T.alloc_fragment((BT, BV), accum)

            t_start = ChunkMeta[vc, 0]
            clen = ChunkMeta[vc, 1]
            has_chunk = T.if_then_else(clen > 0, 1, 0)

            for _run in T.serial(has_chunk):
                for i, j in T.Parallel(BT, BT):
                    if high_prec:
                        av = Attn_qk[vc, hx, i, j]
                        ahi = T.Cast(bf, av)
                        AQK_hi_sh[i, j] = ahi
                        AQK_lo_sh[i, j] = T.Cast(bf, av - T.Cast(accum, ahi))
                    else:
                        AQK_hi_sh[i, j] = Attn_qk[vc, hx, i, j]
                T.sync_threads()

                for vb in T.serial(Vd // BV):
                    v_base = vb * BV
                    T.clear(O_inter_f)
                    for kb in T.serial(Kd // BK):
                        k_base = kb * BK
                        for i, d in T.Parallel(BT, BK):
                            qv = T.Cast(accum, Q_hat[vc, hx, i, k_base + d]) * T.exp(
                                T.min(G_cs[vc, hx, i, k_base + d], 0.0)
                            )
                            qhi = T.Cast(bf, qv)
                            Q_hi_sh[i, d] = qhi
                            if high_prec:
                                Q_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                        for d, j in T.Parallel(BK, BV):
                            if high_prec:
                                hv = PrevH[vc, hx, k_base + d, v_base + j]
                                hhi = T.Cast(bf, hv)
                                H_hi_sh[d, j] = hhi
                                H_lo_sh[d, j] = T.Cast(bf, hv - T.Cast(accum, hhi))
                            else:
                                H_hi_sh[d, j] = PrevH[vc, hx, k_base + d, v_base + j]
                        T.sync_threads()
                        T.gemm(Q_hi_sh, H_hi_sh, O_inter_f)
                        if high_prec:
                            T.gemm(Q_hi_sh, H_lo_sh, O_inter_f)
                            T.gemm(Q_lo_sh, H_hi_sh, O_inter_f)
                        T.sync_threads()

                    for i, j in T.Parallel(BT, BV):
                        if high_prec:
                            vv = V_new_all[vc, hx, i, v_base + j]
                            vhi = T.Cast(bf, vv)
                            V_hi_sh[i, j] = vhi
                            V_lo_sh[i, j] = T.Cast(bf, vv - T.Cast(accum, vhi))
                        else:
                            V_hi_sh[i, j] = V_new_all[vc, hx, i, v_base + j]
                    T.sync_threads()
                    T.clear(O_intra_f)
                    T.gemm(AQK_hi_sh, V_hi_sh, O_intra_f)
                    if high_prec:
                        T.gemm(AQK_hi_sh, V_lo_sh, O_intra_f)
                        T.gemm(AQK_lo_sh, V_hi_sh, O_intra_f)
                    T.sync_threads()

                    for i, j in T.Parallel(BT, BV):
                        if i < clen:
                            Out[t_start + i, hx, v_base + j] = O_inter_f[i, j] + O_intra_f[i, j]

    return rkda_chunk_output


def make_rkda_serial_prim_func(
    *,
    num_heads: int,
    k_dim: int,
    v_dim: int,
    use_qk_l2norm: bool,
    q_dtype,
    state_dtype,
):
    """Build warp-cooperative KDA kernel for arbitrary/small ``(K, V)`` geometries.

    Grid: ``T.Kernel(NR, H, threads=32)``. Handles arbitrary ``K >= 1, V >= 1``
    natively in TileLang without 32-aligned fragment requirements.

    Buffer contract (``out_idx=None``, ``input_output_aliases={5: 1}``):
        Inputs (0..7): ``(Q, K, V, Beta, Decay, State0, QueryStartLoc, ReqMeta)``
        Outputs (0..1): ``(Out [NT, H, V] fp32, StateF [NS, H, K, V] state_ts)``
    """
    q_ts = _dtype_str(q_dtype)
    state_ts = _dtype_str(state_dtype)
    accum = "float32"
    H, Kd, Vd = int(num_heads), int(k_dim), int(v_dim)
    THREADS = 32
    DV_STEPS = (Vd + THREADS - 1) // THREADS
    scale = 1.0 / math.sqrt(Kd)

    NT = tilelang_dynamic("NT", "int32")
    NS = tilelang_dynamic("NS", "int32")
    NR = tilelang_dynamic("NR", "int32")
    NR_P1 = tilelang_dynamic("NR_P1", "int32")

    @T.prim_func
    def rkda_serial(
        Q: T.Tensor((NT, H, Kd), q_ts),
        K: T.Tensor((NT, H, Kd), q_ts),
        V: T.Tensor((NT, H, Vd), q_ts),
        Beta: T.Tensor((NT, H), accum),
        Decay: T.Tensor((NT, H, Kd), accum),
        State0: T.Tensor((NS, H, Kd, Vd), state_ts),
        QueryStartLoc: T.Tensor((NR_P1,), "int32"),
        ReqMeta: T.Tensor((NR, 8), "int32"),
        Out: T.Tensor((NT, H, Vd), accum),
        StateF: T.Tensor((NS, H, Kd, Vd), state_ts),
    ):
        with T.Kernel(NR, H, threads=THREADS) as (rx, hx):
            tid = T.get_thread_binding(0)
            q_s = T.alloc_shared((Kd,), accum)
            k_s = T.alloc_shared((Kd,), accum)
            g_s = T.alloc_shared((Kd,), accum)
            beta_sh = T.alloc_shared((1,), accum)

            sr_v = T.alloc_var("int32")
            lens_v = T.alloc_var("int32")
            read_slot_v = T.alloc_var("int32")
            base_slot_v = T.alloc_var("int32")
            commit_v = T.alloc_var("int32")
            flags_v = T.alloc_var("int32")
            is_live_v = T.alloc_var("int32")
            has_init_v = T.alloc_var("int32")
            is_spec_short_v = T.alloc_var("int32")
            zero_nonlive_v = T.alloc_var("int32")
            q0_v = T.alloc_var("int32")
            q_end_v = T.alloc_var("int32")
            head_iters_v = T.alloc_var("int32")
            tail_iters_v = T.alloc_var("int32")

            q_norm_v = T.alloc_var(accum)
            k_norm_v = T.alloc_var(accum)
            inv_q_v = T.alloc_var(accum)
            inv_k_v = T.alloc_var(accum)
            kv_acc_v = T.alloc_var(accum)
            v_new_v = T.alloc_var(accum)
            o_acc_v = T.alloc_var(accum)

            state_loc = T.alloc_local((Kd, DV_STEPS), accum)

            sr_v = ReqMeta[rx, 0]
            lens_v = ReqMeta[rx, 1]
            read_slot_v = ReqMeta[rx, 4]
            base_slot_v = ReqMeta[rx, 5]
            commit_v = ReqMeta[rx, 6]
            flags_v = ReqMeta[rx, 7]

            is_live_v = flags_v & 1
            has_init_v = (flags_v >> 1) & 1
            is_spec_short_v = (flags_v >> 3) & 1
            zero_nonlive_v = T.if_then_else((is_live_v == 0) & (lens_v > 0), 1, 0)

            for _run in T.serial(is_live_v):
                for vs in T.serial(DV_STEPS):
                    col = vs * THREADS + tid
                    if col < Vd:
                        for i in T.serial(Kd):
                            state_loc[i, vs] = T.if_then_else(
                                has_init_v != 0,
                                T.Cast(accum, State0[read_slot_v, hx, i, col]),
                                0.0,
                            )

                for step in T.serial(lens_v):
                    t = sr_v + step
                    if tid == 0:
                        beta_sh[0] = Beta[t, hx]
                        q_norm_v = 0.0
                        k_norm_v = 0.0
                        for i in T.serial(Kd):
                            qv = T.Cast(accum, Q[t, hx, i])
                            kv = T.Cast(accum, K[t, hx, i])
                            q_s[i] = qv
                            k_s[i] = kv
                            g_s[i] = T.exp(T.min(Decay[t, hx, i], 20.0))
                            q_norm_v = q_norm_v + qv * qv
                            k_norm_v = k_norm_v + kv * kv
                        if use_qk_l2norm:
                            inv_q_v = 1.0 / T.sqrt(q_norm_v + 1e-6)
                            inv_k_v = 1.0 / T.sqrt(k_norm_v + 1e-6)
                        else:
                            inv_q_v = 1.0
                            inv_k_v = 1.0
                        for i in T.serial(Kd):
                            q_s[i] = q_s[i] * inv_q_v * scale
                            k_s[i] = k_s[i] * inv_k_v
                    T.sync_threads()

                    for vs in T.serial(DV_STEPS):
                        col = vs * THREADS + tid
                        if col < Vd:
                            kv_acc_v = 0.0
                            for i in T.serial(Kd):
                                s_dec = state_loc[i, vs] * g_s[i]
                                state_loc[i, vs] = s_dec
                                kv_acc_v = kv_acc_v + s_dec * k_s[i]
                            v_new_v = beta_sh[0] * (T.Cast(accum, V[t, hx, col]) - kv_acc_v)
                            o_acc_v = 0.0
                            for i in T.serial(Kd):
                                s_upd = state_loc[i, vs] + k_s[i] * v_new_v
                                o_acc_v = o_acc_v + s_upd * q_s[i]
                                if is_spec_short_v != 0:
                                    s_cast = T.Cast(state_ts, s_upd)
                                    state_loc[i, vs] = T.Cast(accum, s_cast)
                                    if step >= commit_v - 1:
                                        StateF[base_slot_v + step - (commit_v - 1), hx, i, col] = s_cast
                                else:
                                    state_loc[i, vs] = s_upd
                            Out[t, hx, col] = o_acc_v
                    T.sync_threads()

                if is_spec_short_v == 0:
                    for vs in T.serial(DV_STEPS):
                        col = vs * THREADS + tid
                        if col < Vd:
                            for i in T.serial(Kd):
                                StateF[base_slot_v, hx, i, col] = T.Cast(state_ts, state_loc[i, vs])

            for _z in T.serial(zero_nonlive_v):
                for step in T.serial(lens_v):
                    t = sr_v + step
                    for vs in T.serial(DV_STEPS):
                        col = vs * THREADS + tid
                        if col < Vd:
                            Out[t, hx, col] = 0.0

            q0_v = T.min(T.max(T.Cast("int32", QueryStartLoc[0]), 0), NT)
            q_end_v = T.min(T.max(T.Cast("int32", QueryStartLoc[NR]), q0_v), NT)
            head_iters_v = T.if_then_else(q0_v > 0, (q0_v + NR - 1) // NR, 0)
            for p in T.serial(head_iters_v):
                tok = rx + p * NR
                if tok < q0_v:
                    for vs in T.serial(DV_STEPS):
                        col = vs * THREADS + tid
                        if col < Vd:
                            Out[tok, hx, col] = 0.0

            tail_iters_v = T.if_then_else(q_end_v < NT, (NT - q_end_v + NR - 1) // NR, 0)
            for p in T.serial(tail_iters_v):
                tok = q_end_v + rx + p * NR
                if tok < NT:
                    for vs in T.serial(DV_STEPS):
                        col = vs * THREADS + tid
                        if col < Vd:
                            Out[tok, hx, col] = 0.0

    return rkda_serial


# ==============================================================================
# BLACKWELL SM100 TMEM + tcgen05 CHUNKED PREFILL KERNELS FOR RAGGED KDA
# ==============================================================================


def _validate_sm100_tmem_rkda_args(
    *,
    block_t: int,
    k_dim: int,
    v_dim: int,
    threads: int,
    kernel_name: str,
) -> None:
    """Validate Blackwell SM100 TMEM + ``tcgen05`` geometry invariants for ``ragged_kda``."""
    if int(block_t) != 64:
        raise ValueError(f"{kernel_name} requires block_t == 64, got {block_t}.")
    if int(k_dim) not in (64, 128):
        raise ValueError(f"{kernel_name} requires k_dim in (64, 128), got {k_dim}.")
    if int(v_dim) < 64 or (int(v_dim) % 64) != 0:
        raise ValueError(f"{kernel_name} requires v_dim >= 64 and divisible by 64, got {v_dim}.")
    if int(threads) != 128:
        raise ValueError(f"{kernel_name} requires threads == 128, got {threads}.")


def make_rkda_chunk_wy_prep_sm100_tmem_prim_func(
    *,
    num_heads: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    use_qk_l2norm: bool,
    high_prec: bool,
    q_dtype,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Stage 1 for ``ragged_kda`` prefill WY prep.

    Uses a ``128x64`` TMEM accumulator (64 cols) with phase-tracked ``mbar_c``,
    fusing Level-1 + Level-2 pairwise contractions into one ``128x64x64``
    ``tcgen05.mma`` per ``BK=64`` tile and executing ``W``/``U`` via transposed
    ``128x64x64`` ``tcgen05.mma`` with coalesced SMEM-staged stores (97 KiB SMEM).
    """
    q_ts = _dtype_str(q_dtype)
    bf = "bfloat16"
    accum = "float32"
    mid_ts = accum if high_prec else bf
    H, Kd, Vd = int(num_heads), int(k_dim), int(v_dim)
    BT = int(block_t)
    eff_threads = int(threads)
    _validate_sm100_tmem_rkda_args(
        block_t=BT,
        k_dim=Kd,
        v_dim=Vd,
        threads=eff_threads,
        kernel_name="rkda_chunk_wy_prep_sm100_tmem",
    )

    num_kb = Kd // 64
    num_v128 = Vd // 128
    has_v64_tail = (Vd % 128) == 64
    fuse_k64_v64 = (Kd == 64) and has_v64_tail
    scale = 1.0 / math.sqrt(Kd)
    l2_eps = _l2_eps_for_dtype(q_ts)
    round_l2 = q_ts != "float32"

    NT = tilelang_dynamic("NT", "int32")
    MC = tilelang_dynamic("MC", "int32")

    @T.prim_func
    def rkda_chunk_wy_prep_sm100_tmem(
        Q: T.Tensor((NT, H, Kd), q_ts),
        K: T.Tensor((NT, H, Kd), q_ts),
        V: T.Tensor((NT, H, Vd), q_ts),
        Beta: T.Tensor((NT, H), accum),
        Decay: T.Tensor((NT, H, Kd), accum),
        ChunkMeta: T.Tensor((MC, 4), "int32"),
        W: T.Tensor((MC, H, BT, Kd), mid_ts),
        U: T.Tensor((MC, H, BT, Vd), accum),
        G_cs: T.Tensor((MC, H, BT, Kd), accum),
        Attn_qk: T.Tensor((MC, H, BT, BT), mid_ts),
        Q_hat: T.Tensor((MC, H, BT, Kd), mid_ts),
        K_hat: T.Tensor((MC, H, BT, Kd), mid_ts),
    ):
        with T.Kernel(MC, H, threads=eff_threads) as (vc, hx):
            t_start = T.alloc_var("int32")
            clen = T.alloc_var("int32")
            has_chunk = T.alloc_var("int32")

            # 2D SMEM tiles FIRST (all exact 1024B multiples; total 97 KiB -> 2 CTAs/SM)
            L_hi_sh = T.alloc_shared((128, 64), bf)
            L_lo_sh = T.alloc_shared((128, 64), bf)
            R_hi_sh = T.alloc_shared((64, 64), bf)
            R_lo_sh = T.alloc_shared((64, 64), bf)
            S0_sh = T.alloc_shared((64, 64), accum)
            S1_sh = T.alloc_shared((64, 64), accum)
            S2_sh = T.alloc_shared((64, 64), accum)

            # Packed 1D aux SMEM LAST (1024B): [0]=beta, [1]=q_inv, [2]=k_inv
            aux_f32_sh = T.alloc_shared((4, 64), accum)

            # Uniform 128-row Blackwell TMEM accumulator (64 cols) + phase-tracked mbarrier
            C_tmem = T.alloc_tmem((128, 64), accum)
            mbar_c = T.alloc_barrier(1)
            p_c = T.alloc_var("int32")
            p_c = 0

            C_local = T.alloc_fragment((128, 64), accum)
            diag_pair_f = T.alloc_fragment((64, 16), accum)
            diag_aqk_f = T.alloc_fragment((64, 16), accum)
            row_acc = T.alloc_fragment((4, 16), accum)
            M1_f = T.alloc_fragment((32, 16), accum)
            M2_f = T.alloc_fragment((32, 32), accum)
            if use_qk_l2norm:
                sq_f = T.alloc_fragment((64, 64), accum)
                norm_f = T.alloc_fragment((64,), accum)
                q_sum_f = T.alloc_fragment((64,), accum)
                k_sum_f = T.alloc_fragment((64,), accum)

            t_start = ChunkMeta[vc, 0]
            clen = ChunkMeta[vc, 1]
            has_chunk = T.if_then_else(clen > 0, 1, 0)

            for _run in T.serial(has_chunk):
                for i in T.Parallel(64):
                    in_b = i < clen
                    t = T.min(t_start + i, NT - 1)
                    aux_f32_sh[0, i] = T.if_then_else(in_b, Beta[t, hx], 0.0)
                T.sync_threads()

                if use_qk_l2norm:
                    T.clear(q_sum_f)
                    T.clear(k_sum_f)
                    for kb in T.serial(num_kb):
                        k_base = kb * 64
                        for i, d in T.Parallel(64, 64):
                            in_b = i < clen
                            t = T.min(t_start + i, NT - 1)
                            qv = T.if_then_else(in_b, T.Cast(accum, Q[t, hx, k_base + d]), 0.0)
                            if round_l2:
                                sq_f[i, d] = T.Cast(accum, T.Cast(q_ts, qv * qv))
                            else:
                                sq_f[i, d] = qv * qv
                        T.reduce_sum(sq_f, norm_f, dim=1, clear=True)
                        for i in T.Parallel(64):
                            q_sum_f[i] = q_sum_f[i] + norm_f[i]
                        for i, d in T.Parallel(64, 64):
                            in_b = i < clen
                            t = T.min(t_start + i, NT - 1)
                            kv = T.if_then_else(in_b, T.Cast(accum, K[t, hx, k_base + d]), 0.0)
                            if round_l2:
                                sq_f[i, d] = T.Cast(accum, T.Cast(q_ts, kv * kv))
                            else:
                                sq_f[i, d] = kv * kv
                        T.reduce_sum(sq_f, norm_f, dim=1, clear=True)
                        for i in T.Parallel(64):
                            k_sum_f[i] = k_sum_f[i] + norm_f[i]
                    for i in T.Parallel(64):
                        in_b = i < clen
                        if round_l2:
                            q_den = T.Cast(accum, T.Cast(q_ts, T.Cast(accum, T.Cast(q_ts, q_sum_f[i])) + l2_eps))
                            k_den = T.Cast(accum, T.Cast(q_ts, T.Cast(accum, T.Cast(q_ts, k_sum_f[i])) + l2_eps))
                            aux_f32_sh[1, i] = T.if_then_else(
                                in_b, T.Cast(accum, T.Cast(q_ts, 1.0 / T.sqrt(q_den))), 1.0
                            )
                            aux_f32_sh[2, i] = T.if_then_else(
                                in_b, T.Cast(accum, T.Cast(q_ts, 1.0 / T.sqrt(k_den))), 1.0
                            )
                        else:
                            aux_f32_sh[1, i] = T.if_then_else(in_b, 1.0 / T.sqrt(q_sum_f[i] + l2_eps), 1.0)
                            aux_f32_sh[2, i] = T.if_then_else(in_b, 1.0 / T.sqrt(k_sum_f[i] + l2_eps), 1.0)
                else:
                    for i in T.Parallel(64):
                        aux_f32_sh[1, i] = 1.0
                        aux_f32_sh[2, i] = 1.0
                T.sync_threads()

                T.clear(diag_pair_f)
                T.clear(diag_aqk_f)

                for kb in T.serial(num_kb):
                    k_base = kb * 64
                    for i, d in T.Parallel(64, 64):
                        in_b = i < clen
                        t = T.min(t_start + i, NT - 1)
                        S0_sh[i, d] = T.if_then_else(in_b, Decay[t, hx, k_base + d], 0.0)
                    T.sync_threads()

                    # 2D Ping-Pong Hillis-Steele prefix sum (S0_sh <-> S1_sh -> result in S0_sh)
                    for i, d in T.Parallel(64, 64):
                        S1_sh[i, d] = T.if_then_else(i >= 1, S0_sh[i, d] + S0_sh[T.max(i - 1, 0), d], S0_sh[i, d])
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        S0_sh[i, d] = T.if_then_else(i >= 2, S1_sh[i, d] + S1_sh[T.max(i - 2, 0), d], S1_sh[i, d])
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        S1_sh[i, d] = T.if_then_else(i >= 4, S0_sh[i, d] + S0_sh[T.max(i - 4, 0), d], S0_sh[i, d])
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        S0_sh[i, d] = T.if_then_else(i >= 8, S1_sh[i, d] + S1_sh[T.max(i - 8, 0), d], S1_sh[i, d])
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        S1_sh[i, d] = T.if_then_else(i >= 16, S0_sh[i, d] + S0_sh[T.max(i - 16, 0), d], S0_sh[i, d])
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        S0_sh[i, d] = T.if_then_else(i >= 32, S1_sh[i, d] + S1_sh[T.max(i - 32, 0), d], S1_sh[i, d])
                    T.sync_threads()

                    for i, d in T.Parallel(64, 64):
                        in_b = i < clen
                        t = T.min(t_start + i, NT - 1)
                        G_cs[vc, hx, i, k_base + d] = S0_sh[i, d]
                        if round_l2 and use_qk_l2norm:
                            q_raw = T.if_then_else(in_b, T.Cast(accum, Q[t, hx, k_base + d]), 0.0)
                            k_raw = T.if_then_else(in_b, T.Cast(accum, K[t, hx, k_base + d]), 0.0)
                            qv = T.Cast(accum, T.Cast(q_ts, q_raw * aux_f32_sh[1, i])) * scale
                            kv = T.Cast(accum, T.Cast(q_ts, k_raw * aux_f32_sh[2, i]))
                        else:
                            qv = T.if_then_else(
                                in_b,
                                T.Cast(accum, Q[t, hx, k_base + d]) * aux_f32_sh[1, i] * scale,
                                0.0,
                            )
                            kv = T.if_then_else(in_b, T.Cast(accum, K[t, hx, k_base + d]) * aux_f32_sh[2, i], 0.0)
                        Q_hat[vc, hx, i, k_base + d] = T.Cast(mid_ts, qv)
                        K_hat[vc, hx, i, k_base + d] = T.Cast(mid_ts, kv)
                        S1_sh[i, d] = qv
                        S2_sh[i, d] = kv
                    T.sync_threads()

                    for i, d in T.Parallel(128, 64):
                        src_r = T.if_then_else(
                            i < 64,
                            32 + (i % 32),
                            T.if_then_else(i < 96, 16 + (i % 16), 48 + (i % 16)),
                        )
                        ref_r = T.if_then_else(i < 64, 32, T.if_then_else(i < 96, 16, 48))
                        is_q = ((i >= 32) & (i < 64)) | ((i >= 80) & (i < 96)) | (i >= 112)
                        af = T.exp(T.min(S0_sh[src_r, d] - S0_sh[ref_r, d], 0.0))
                        val = T.if_then_else(
                            is_q,
                            S1_sh[src_r, d] * af,
                            S2_sh[src_r, d] * aux_f32_sh[0, src_r] * af,
                        )
                        hi = T.Cast(bf, val)
                        L_hi_sh[i, d] = hi
                        L_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, hi))
                    for j, d in T.Parallel(64, 64):
                        src_c = T.if_then_else(j < 32, j, T.if_then_else(j < 48, j - 32, 32 + (j - 48)))
                        ref_r = T.if_then_else(j < 32, 32, T.if_then_else(j < 48, 16, 48))
                        bfac = T.exp(T.min(S0_sh[ref_r, d] - S0_sh[src_c, d], 0.0))
                        val = S2_sh[src_c, d] * bfac
                        hi = T.Cast(bf, val)
                        R_hi_sh[j, d] = hi
                        R_lo_sh[j, d] = T.Cast(bf, val - T.Cast(accum, hi))
                    T.sync_threads()

                    T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=(kb == 0), mbar=mbar_c[0])
                    T.mbarrier_wait_parity(mbar_c[0], p_c)
                    p_c = p_c ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(L_hi_sh, R_lo_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                    T.mbarrier_wait_parity(mbar_c[0], p_c)
                    p_c = p_c ^ 1
                    T.sync_threads()
                    T.tcgen05_gemm(L_lo_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                    T.mbarrier_wait_parity(mbar_c[0], p_c)
                    p_c = p_c ^ 1
                    T.sync_threads()

                    for m in T.serial(64):
                        for i, c in T.Parallel(64, 16):
                            j = (i // 16) * 16 + c
                            if c <= (i % 16):
                                e = T.exp(T.min(S0_sh[i, m] - S0_sh[j, m], 0.0))
                                ke = S2_sh[j, m] * e
                                diag_pair_f[i, c] = diag_pair_f[i, c] + S2_sh[i, m] * aux_f32_sh[0, i] * ke
                                diag_aqk_f[i, c] = diag_aqk_f[i, c] + S1_sh[i, m] * ke
                    T.sync_threads()

                T.copy(C_tmem, C_local)
                for i, j in T.Parallel(64, 64):
                    S0_sh[i, j] = 0.0
                    S1_sh[i, j] = T.if_then_else(i == j, 1.0, 0.0)
                    S2_sh[i, j] = 0.0
                T.sync_threads()

                for i, j in T.Parallel(128, 64):
                    if (i < 32) & (j < 32):
                        S0_sh[32 + i, j] = C_local[i, j]
                    if (i >= 32) & (i < 64) & (j < 32):
                        S2_sh[i, j] = C_local[i, j]
                    if (i >= 64) & (i < 80) & (j >= 32) & (j < 48):
                        S0_sh[16 + (i - 64), j - 32] = C_local[i, j]
                    if (i >= 80) & (i < 96) & (j >= 32) & (j < 48):
                        S2_sh[16 + (i - 80), j - 32] = C_local[i, j]
                    if (i >= 96) & (i < 112) & (j >= 48):
                        S0_sh[48 + (i - 96), 32 + (j - 48)] = C_local[i, j]
                    if (i >= 112) & (j >= 48):
                        S2_sh[48 + (i - 112), 32 + (j - 48)] = C_local[i, j]

                for i, c in T.Parallel(64, 16):
                    col = (i // 16) * 16 + c
                    if c < (i % 16):
                        S0_sh[i, col] = diag_pair_f[i, c]
                    if c <= (i % 16):
                        S2_sh[i, col] = diag_aqk_f[i, c]
                T.sync_threads()

                for i, j in T.Parallel(64, 64):
                    Attn_qk[vc, hx, i, j] = T.Cast(mid_ts, S2_sh[i, j])
                T.sync_threads()

                # Exact IEEE FP32 inverse S1_sh = (I + S0_sh)^{-1}
                for r0 in T.serial(15):
                    r = r0 + 1
                    T.clear(row_acc)
                    for m in T.serial(16):
                        for b, c in T.Parallel(4, 16):
                            row_acc[b, c] = row_acc[b, c] - S0_sh[b * 16 + r, b * 16 + m] * S1_sh[b * 16 + m, b * 16 + c]
                    for b, c in T.Parallel(4, 16):
                        if c < r:
                            S1_sh[b * 16 + r, b * 16 + c] = row_acc[b, c]
                    T.sync_threads()

                T.clear(M1_f)
                for m in T.serial(16):
                    for rc, c in T.Parallel(32, 16):
                        b = rc // 16
                        r = rc % 16
                        M1_f[rc, c] = M1_f[rc, c] + S0_sh[b * 32 + 16 + r, b * 32 + m] * S1_sh[b * 32 + m, b * 32 + c]
                for rc, c in T.Parallel(32, 16):
                    S2_sh[rc, c] = M1_f[rc, c]
                T.sync_threads()
                T.clear(M1_f)
                for m in T.serial(16):
                    for rc, c in T.Parallel(32, 16):
                        b = rc // 16
                        r = rc % 16
                        M1_f[rc, c] = M1_f[rc, c] - S1_sh[b * 32 + 16 + r, b * 32 + 16 + m] * S2_sh[b * 16 + m, c]
                for rc, c in T.Parallel(32, 16):
                    b = rc // 16
                    r = rc % 16
                    S1_sh[b * 32 + 16 + r, b * 32 + c] = M1_f[rc, c]
                T.sync_threads()

                T.clear(M2_f)
                for m in T.serial(32):
                    for r, c in T.Parallel(32, 32):
                        M2_f[r, c] = M2_f[r, c] + S0_sh[32 + r, m] * S1_sh[m, c]
                for r, c in T.Parallel(32, 32):
                    S2_sh[r, c] = M2_f[r, c]
                T.sync_threads()
                T.clear(M2_f)
                for m in T.serial(32):
                    for r, c in T.Parallel(32, 32):
                        M2_f[r, c] = M2_f[r, c] - S1_sh[32 + r, 32 + m] * S2_sh[m, c]
                for r, c in T.Parallel(32, 32):
                    S1_sh[32 + r, c] = M2_f[r, c]
                T.sync_threads()

                for i, j in T.Parallel(64, 64):
                    tv = S1_sh[i, j]
                    thi = T.Cast(bf, tv)
                    R_hi_sh[i, j] = thi
                    if high_prec:
                        R_lo_sh[i, j] = T.Cast(bf, tv - T.Cast(accum, thi))
                T.sync_threads()

                if Kd == 128:
                    for j, d in T.Parallel(64, 64):
                        S0_sh[j, d] = (
                            T.Cast(accum, K_hat[vc, hx, j, d]) * aux_f32_sh[0, j] * T.exp(T.min(G_cs[vc, hx, j, d], 0.0))
                        )
                        S2_sh[j, d] = (
                            T.Cast(accum, K_hat[vc, hx, j, 64 + d])
                            * aux_f32_sh[0, j]
                            * T.exp(T.min(G_cs[vc, hx, j, 64 + d], 0.0))
                        )
                    T.sync_threads()
                    for d, j in T.Parallel(128, 64):
                        val = T.if_then_else(d < 64, S0_sh[j, d % 64], S2_sh[j, d % 64])
                        hi = T.Cast(bf, val)
                        L_hi_sh[d, j] = hi
                        if high_prec:
                            L_lo_sh[d, j] = T.Cast(bf, val - T.Cast(accum, hi))
                    T.sync_threads()
                    T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c[0])
                    T.mbarrier_wait_parity(mbar_c[0], p_c)
                    p_c = p_c ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(L_hi_sh, R_lo_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(L_lo_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                    T.copy(C_tmem, C_local)
                    for d, i in T.Parallel(128, 64):
                        if d < 64:
                            S0_sh[i, d] = C_local[d, i]
                        else:
                            S2_sh[i, d - 64] = C_local[d, i]
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        W[vc, hx, i, d] = T.Cast(mid_ts, S0_sh[i, d])
                        W[vc, hx, i, 64 + d] = T.Cast(mid_ts, S2_sh[i, d])
                    T.sync_threads()

                    for vp in T.serial(num_v128):
                        v_base = vp * 128
                        for j, d in T.Parallel(64, 64):
                            in_b = j < clen
                            t = T.min(t_start + j, NT - 1)
                            v0 = T.if_then_else(in_b, T.Cast(accum, V[t, hx, v_base + d]), 0.0)
                            v1 = T.if_then_else(in_b, T.Cast(accum, V[t, hx, v_base + 64 + d]), 0.0)
                            S0_sh[j, d] = v0 * aux_f32_sh[0, j]
                            S2_sh[j, d] = v1 * aux_f32_sh[0, j]
                        T.sync_threads()
                        for d, j in T.Parallel(128, 64):
                            val = T.if_then_else(d < 64, S0_sh[j, d % 64], S2_sh[j, d % 64])
                            hi = T.Cast(bf, val)
                            L_hi_sh[d, j] = hi
                            if high_prec:
                                L_lo_sh[d, j] = T.Cast(bf, val - T.Cast(accum, hi))
                        T.sync_threads()
                        T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                        if high_prec:
                            T.tcgen05_gemm(L_hi_sh, R_lo_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                            T.mbarrier_wait_parity(mbar_c[0], p_c)
                            p_c = p_c ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(L_lo_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                            T.mbarrier_wait_parity(mbar_c[0], p_c)
                            p_c = p_c ^ 1
                            T.sync_threads()
                        T.copy(C_tmem, C_local)
                        for d, i in T.Parallel(128, 64):
                            if d < 64:
                                S0_sh[i, d] = C_local[d, i]
                            else:
                                S2_sh[i, d - 64] = C_local[d, i]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            U[vc, hx, i, v_base + d] = S0_sh[i, d]
                            U[vc, hx, i, v_base + 64 + d] = S2_sh[i, d]
                        T.sync_threads()

                    if has_v64_tail:
                        v_tail = num_v128 * 128
                        for j, d in T.Parallel(64, 64):
                            in_b = j < clen
                            t = T.min(t_start + j, NT - 1)
                            v0 = T.if_then_else(in_b, T.Cast(accum, V[t, hx, v_tail + d]), 0.0)
                            S0_sh[j, d] = v0 * aux_f32_sh[0, j]
                        T.sync_threads()
                        for d, j in T.Parallel(128, 64):
                            val = T.if_then_else(d < 64, S0_sh[j, d % 64], 0.0)
                            hi = T.Cast(bf, val)
                            L_hi_sh[d, j] = hi
                            if high_prec:
                                L_lo_sh[d, j] = T.Cast(bf, val - T.Cast(accum, hi))
                        T.sync_threads()
                        T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                        if high_prec:
                            T.tcgen05_gemm(L_hi_sh, R_lo_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                            T.mbarrier_wait_parity(mbar_c[0], p_c)
                            p_c = p_c ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(L_lo_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                            T.mbarrier_wait_parity(mbar_c[0], p_c)
                            p_c = p_c ^ 1
                            T.sync_threads()
                        T.copy(C_tmem, C_local)
                        for d, i in T.Parallel(128, 64):
                            if d < 64:
                                S0_sh[i, d] = C_local[d, i]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            U[vc, hx, i, v_tail + d] = S0_sh[i, d]
                        T.sync_threads()
                else:
                    for vp in T.serial(num_v128):
                        v_base = vp * 128
                        for j, d in T.Parallel(64, 64):
                            in_b = j < clen
                            t = T.min(t_start + j, NT - 1)
                            v0 = T.if_then_else(in_b, T.Cast(accum, V[t, hx, v_base + d]), 0.0)
                            v1 = T.if_then_else(in_b, T.Cast(accum, V[t, hx, v_base + 64 + d]), 0.0)
                            S0_sh[j, d] = v0 * aux_f32_sh[0, j]
                            S2_sh[j, d] = v1 * aux_f32_sh[0, j]
                        T.sync_threads()
                        for d, j in T.Parallel(128, 64):
                            val = T.if_then_else(d < 64, S0_sh[j, d % 64], S2_sh[j, d % 64])
                            hi = T.Cast(bf, val)
                            L_hi_sh[d, j] = hi
                            if high_prec:
                                L_lo_sh[d, j] = T.Cast(bf, val - T.Cast(accum, hi))
                        T.sync_threads()
                        T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                        if high_prec:
                            T.tcgen05_gemm(L_hi_sh, R_lo_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                            T.mbarrier_wait_parity(mbar_c[0], p_c)
                            p_c = p_c ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(L_lo_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                            T.mbarrier_wait_parity(mbar_c[0], p_c)
                            p_c = p_c ^ 1
                            T.sync_threads()
                        T.copy(C_tmem, C_local)
                        for d, i in T.Parallel(128, 64):
                            if d < 64:
                                S0_sh[i, d] = C_local[d, i]
                            else:
                                S2_sh[i, d - 64] = C_local[d, i]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            U[vc, hx, i, v_base + d] = S0_sh[i, d]
                            U[vc, hx, i, v_base + 64 + d] = S2_sh[i, d]
                        T.sync_threads()

                    if fuse_k64_v64:
                        v_tail = num_v128 * 128
                        for j, d in T.Parallel(64, 64):
                            in_b = j < clen
                            t = T.min(t_start + j, NT - 1)
                            S0_sh[j, d] = (
                                T.Cast(accum, K_hat[vc, hx, j, d])
                                * aux_f32_sh[0, j]
                                * T.exp(T.min(G_cs[vc, hx, j, d], 0.0))
                            )
                            vv = T.if_then_else(in_b, T.Cast(accum, V[t, hx, v_tail + d]), 0.0)
                            S2_sh[j, d] = vv * aux_f32_sh[0, j]
                        T.sync_threads()
                        for d, j in T.Parallel(128, 64):
                            val = T.if_then_else(d < 64, S0_sh[j, d % 64], S2_sh[j, d % 64])
                            hi = T.Cast(bf, val)
                            L_hi_sh[d, j] = hi
                            if high_prec:
                                L_lo_sh[d, j] = T.Cast(bf, val - T.Cast(accum, hi))
                        T.sync_threads()
                        T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                        if high_prec:
                            T.tcgen05_gemm(L_hi_sh, R_lo_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                            T.mbarrier_wait_parity(mbar_c[0], p_c)
                            p_c = p_c ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(L_lo_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                            T.mbarrier_wait_parity(mbar_c[0], p_c)
                            p_c = p_c ^ 1
                            T.sync_threads()
                        T.copy(C_tmem, C_local)
                        for d, i in T.Parallel(128, 64):
                            if d < 64:
                                S0_sh[i, d] = C_local[d, i]
                            else:
                                S2_sh[i, d - 64] = C_local[d, i]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            W[vc, hx, i, d] = T.Cast(mid_ts, S0_sh[i, d])
                            U[vc, hx, i, v_tail + d] = S2_sh[i, d]
                        T.sync_threads()
                    else:
                        for j, d in T.Parallel(64, 64):
                            S0_sh[j, d] = (
                                T.Cast(accum, K_hat[vc, hx, j, d])
                                * aux_f32_sh[0, j]
                                * T.exp(T.min(G_cs[vc, hx, j, d], 0.0))
                            )
                        T.sync_threads()
                        for d, j in T.Parallel(128, 64):
                            val = T.if_then_else(d < 64, S0_sh[j, d % 64], 0.0)
                            hi = T.Cast(bf, val)
                            L_hi_sh[d, j] = hi
                            if high_prec:
                                L_lo_sh[d, j] = T.Cast(bf, val - T.Cast(accum, hi))
                        T.sync_threads()
                        T.tcgen05_gemm(L_hi_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=True, mbar=mbar_c[0])
                        T.mbarrier_wait_parity(mbar_c[0], p_c)
                        p_c = p_c ^ 1
                        T.sync_threads()
                        if high_prec:
                            T.tcgen05_gemm(L_hi_sh, R_lo_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                            T.mbarrier_wait_parity(mbar_c[0], p_c)
                            p_c = p_c ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(L_lo_sh, R_hi_sh, C_tmem, transpose_B=True, clear_accum=False, mbar=mbar_c[0])
                            T.mbarrier_wait_parity(mbar_c[0], p_c)
                            p_c = p_c ^ 1
                            T.sync_threads()
                        T.copy(C_tmem, C_local)
                        for d, i in T.Parallel(128, 64):
                            if d < 64:
                                S0_sh[i, d] = C_local[d, i]
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            W[vc, hx, i, d] = T.Cast(mid_ts, S0_sh[i, d])
                        T.sync_threads()

    return rkda_chunk_wy_prep_sm100_tmem


def make_rkda_chunk_state_rec_sm100_tmem_prim_func(
    *,
    num_heads: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    high_prec: bool,
    state_dtype,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Stage 2 for ``ragged_kda`` prefill state recurrence.

    Uses ``BV = 64`` (2x fewer global ``W``/``K_hat``/``G_cs`` reads vs ``BV = 32``),
    uniform ``64x64`` TMEM accumulator with phase-tracked ``mbar_acc``, 1:1
    layout-matched ``H_f0`` (and ``H_f1`` for ``K = 128``), and coalesced
    ``Out_sh`` stores (41 KiB SMEM ``default`` / 65 KiB ``highest`` -> 3 CTAs/SM).
    """
    bf = "bfloat16"
    accum = "float32"
    mid_ts = accum if high_prec else bf
    state_ts = _dtype_str(state_dtype)
    H, Kd, Vd = int(num_heads), int(k_dim), int(v_dim)
    BT = int(block_t)
    eff_threads = int(threads)
    _validate_sm100_tmem_rkda_args(
        block_t=BT,
        k_dim=Kd,
        v_dim=Vd,
        threads=eff_threads,
        kernel_name="rkda_chunk_state_rec_sm100_tmem",
    )

    BV = 64
    NUM_VB = Vd // BV
    has_k1 = Kd == 128

    NS = tilelang_dynamic("NS", "int32")
    NR = tilelang_dynamic("NR", "int32")
    MC = tilelang_dynamic("MC", "int32")

    @T.prim_func
    def rkda_chunk_state_rec_sm100_tmem(
        W: T.Tensor((MC, H, BT, Kd), mid_ts),
        U: T.Tensor((MC, H, BT, Vd), accum),
        K_hat: T.Tensor((MC, H, BT, Kd), mid_ts),
        G_cs: T.Tensor((MC, H, BT, Kd), accum),
        ReqMeta: T.Tensor((NR, 8), "int32"),
        StateIn: T.Tensor((NS, H, Kd, Vd), state_ts),
        StateOut: T.Tensor((NS, H, Kd, Vd), state_ts),
        PrevH: T.Tensor((MC, H, Kd, Vd), mid_ts),
        V_new_all: T.Tensor((MC, H, BT, Vd), mid_ts),
    ):
        with T.Kernel(NR, H, NUM_VB, threads=eff_threads) as (rx, hx, vbx):
            v_base = vbx * BV

            vc_start = T.alloc_var("int32")
            nc_r = T.alloc_var("int32")
            read_slot = T.alloc_var("int32")
            base_slot = T.alloc_var("int32")
            has_init = T.alloc_var("int32")
            has_chunks = T.alloc_var("int32")

            # 2D SMEM tiles FIRST (all exact 1024B multiples)
            H_hi_sh = T.alloc_shared((64, 64), bf)
            W_hi_sh = T.alloc_shared((64, 64), bf)
            V_hi_sh = T.alloc_shared((64, 64), bf)
            Out_sh = T.alloc_shared((64, 64), accum)
            if high_prec:
                H_lo_sh = T.alloc_shared((64, 64), bf)
                W_lo_sh = T.alloc_shared((64, 64), bf)
                V_lo_sh = T.alloc_shared((64, 64), bf)

            aux_f32_sh = T.alloc_shared((4, 64), accum)

            acc_tmem = T.alloc_tmem((64, 64), accum)
            mbar_acc = T.alloc_barrier(1)
            p_acc = T.alloc_var("int32")
            p_acc = 0

            H_f0 = T.alloc_fragment((64, 64), accum)
            if has_k1:
                H_f1 = T.alloc_fragment((64, 64), accum)
            tmp_f = T.alloc_fragment((64, 64), accum)

            vc_start = ReqMeta[rx, 2]
            nc_r = ReqMeta[rx, 3]
            read_slot = ReqMeta[rx, 4]
            base_slot = ReqMeta[rx, 5]
            has_init = (ReqMeta[rx, 7] >> 1) & 1
            has_chunks = T.if_then_else(nc_r > 0, 1, 0)

            for _run in T.serial(has_chunks):
                for i, j in T.Parallel(64, 64):
                    Out_sh[i, j] = T.if_then_else(
                        has_init != 0,
                        T.Cast(accum, StateIn[read_slot, hx, i, v_base + j]),
                        0.0,
                    )
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    H_f0[i, j] = Out_sh[i, j]
                if has_k1:
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        Out_sh[i, j] = T.if_then_else(
                            has_init != 0,
                            T.Cast(accum, StateIn[read_slot, hx, 64 + i, v_base + j]),
                            0.0,
                        )
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        H_f1[i, j] = Out_sh[i, j]
                T.sync_threads()

                for k_idx in T.serial(nc_r):
                    vc = vc_start + k_idx

                    for d in T.Parallel(64):
                        aux_f32_sh[0, d] = G_cs[vc, hx, 63, d]
                        if has_k1:
                            aux_f32_sh[1, d] = G_cs[vc, hx, 63, 64 + d]

                    # k0: store PrevH[0:64] coalesced + pack H_f0 & W[:, 0:64]
                    for i, j in T.Parallel(64, 64):
                        hv = H_f0[i, j]
                        Out_sh[i, j] = hv
                        hhi = T.Cast(bf, hv)
                        H_hi_sh[i, j] = hhi
                        if high_prec:
                            H_lo_sh[i, j] = T.Cast(bf, hv - T.Cast(accum, hhi))
                    for i, d in T.Parallel(64, 64):
                        if high_prec:
                            wv = W[vc, hx, i, d]
                            whi = T.Cast(bf, wv)
                            W_hi_sh[i, d] = whi
                            W_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                        else:
                            W_hi_sh[i, d] = W[vc, hx, i, d]
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        PrevH[vc, hx, i, v_base + j] = T.Cast(mid_ts, Out_sh[i, j])
                    T.tcgen05_gemm(W_hi_sh, H_hi_sh, acc_tmem, clear_accum=True, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(W_hi_sh, H_lo_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(W_lo_sh, H_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                    T.sync_threads()

                    if has_k1:
                        for i, j in T.Parallel(64, 64):
                            hv = H_f1[i, j]
                            Out_sh[i, j] = hv
                            hhi = T.Cast(bf, hv)
                            H_hi_sh[i, j] = hhi
                            if high_prec:
                                H_lo_sh[i, j] = T.Cast(bf, hv - T.Cast(accum, hhi))
                        for i, d in T.Parallel(64, 64):
                            if high_prec:
                                wv = W[vc, hx, i, 64 + d]
                                whi = T.Cast(bf, wv)
                                W_hi_sh[i, d] = whi
                                W_lo_sh[i, d] = T.Cast(bf, wv - T.Cast(accum, whi))
                            else:
                                W_hi_sh[i, d] = W[vc, hx, i, 64 + d]
                        T.sync_threads()
                        for i, j in T.Parallel(64, 64):
                            PrevH[vc, hx, 64 + i, v_base + j] = T.Cast(mid_ts, Out_sh[i, j])
                        T.tcgen05_gemm(W_hi_sh, H_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        if high_prec:
                            T.tcgen05_gemm(W_hi_sh, H_lo_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                            T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                            p_acc = p_acc ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(W_lo_sh, H_hi_sh, acc_tmem, clear_accum=False, mbar=mbar_acc[0])
                            T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                            p_acc = p_acc ^ 1
                        T.sync_threads()

                    T.copy(acc_tmem, tmp_f)
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        vn = U[vc, hx, i, v_base + j] - tmp_f[i, j]
                        Out_sh[i, j] = vn
                        vhi = T.Cast(bf, vn)
                        V_hi_sh[i, j] = vhi
                        if high_prec:
                            V_lo_sh[i, j] = T.Cast(bf, vn - T.Cast(accum, vhi))
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        V_new_all[vc, hx, i, v_base + j] = T.Cast(mid_ts, Out_sh[i, j])

                    # Update H_f0
                    for i, d in T.Parallel(64, 64):
                        val = T.Cast(accum, K_hat[vc, hx, i, d]) * T.exp(
                            T.min(aux_f32_sh[0, d] - G_cs[vc, hx, i, d], 0.0)
                        )
                        khi = T.Cast(bf, val)
                        W_hi_sh[i, d] = khi
                        if high_prec:
                            W_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, khi))
                    T.sync_threads()
                    T.tcgen05_gemm(W_hi_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=True, mbar=mbar_acc[0])
                    T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                    p_acc = p_acc ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(W_hi_sh, V_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(W_lo_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                    T.copy(acc_tmem, tmp_f)
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        H_f0[i, j] = H_f0[i, j] * T.exp(T.min(aux_f32_sh[0, i], 0.0)) + tmp_f[i, j]

                    if has_k1:
                        for i, d in T.Parallel(64, 64):
                            val = T.Cast(accum, K_hat[vc, hx, i, 64 + d]) * T.exp(
                                T.min(aux_f32_sh[1, d] - G_cs[vc, hx, i, 64 + d], 0.0)
                            )
                            khi = T.Cast(bf, val)
                            W_hi_sh[i, d] = khi
                            if high_prec:
                                W_lo_sh[i, d] = T.Cast(bf, val - T.Cast(accum, khi))
                        T.sync_threads()
                        T.tcgen05_gemm(W_hi_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=True, mbar=mbar_acc[0])
                        T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                        p_acc = p_acc ^ 1
                        T.sync_threads()
                        if high_prec:
                            T.tcgen05_gemm(
                                W_hi_sh, V_lo_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0]
                            )
                            T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                            p_acc = p_acc ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(
                                W_lo_sh, V_hi_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_acc[0]
                            )
                            T.mbarrier_wait_parity(mbar_acc[0], p_acc)
                            p_acc = p_acc ^ 1
                            T.sync_threads()
                        T.copy(acc_tmem, tmp_f)
                        T.sync_threads()
                        for i, j in T.Parallel(64, 64):
                            H_f1[i, j] = H_f1[i, j] * T.exp(T.min(aux_f32_sh[1, i], 0.0)) + tmp_f[i, j]
                    T.sync_threads()

                for i, j in T.Parallel(64, 64):
                    Out_sh[i, j] = H_f0[i, j]
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    StateOut[base_slot, hx, i, v_base + j] = T.Cast(state_ts, Out_sh[i, j])
                if has_k1:
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        Out_sh[i, j] = H_f1[i, j]
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        StateOut[base_slot, hx, 64 + i, v_base + j] = T.Cast(state_ts, Out_sh[i, j])

    return rkda_chunk_state_rec_sm100_tmem


def make_rkda_chunk_output_sm100_tmem_prim_func(
    *,
    num_heads: int,
    k_dim: int,
    v_dim: int,
    block_t: int,
    high_prec: bool,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Stage 3 for ``ragged_kda`` prefill chunk output.

    Uses ``BK = 64, BV = 64``, dual uniform ``64x64`` TMEM accumulators (128 cols),
    and coalesced ``O_out_sh`` stores (48 KiB SMEM ``default`` / 80 KiB ``highest``).
    """
    bf = "bfloat16"
    accum = "float32"
    mid_ts = accum if high_prec else bf
    H, Kd, Vd = int(num_heads), int(k_dim), int(v_dim)
    BT = int(block_t)
    eff_threads = int(threads)
    _validate_sm100_tmem_rkda_args(
        block_t=BT,
        k_dim=Kd,
        v_dim=Vd,
        threads=eff_threads,
        kernel_name="rkda_chunk_output_sm100_tmem",
    )

    num_kb = Kd // 64
    num_vb = Vd // 64

    NT = tilelang_dynamic("NT", "int32")
    MC = tilelang_dynamic("MC", "int32")

    @T.prim_func
    def rkda_chunk_output_sm100_tmem(
        Q_hat: T.Tensor((MC, H, BT, Kd), mid_ts),
        G_cs: T.Tensor((MC, H, BT, Kd), accum),
        Attn_qk: T.Tensor((MC, H, BT, BT), mid_ts),
        PrevH: T.Tensor((MC, H, Kd, Vd), mid_ts),
        V_new_all: T.Tensor((MC, H, BT, Vd), mid_ts),
        ChunkMeta: T.Tensor((MC, 4), "int32"),
        OutIn: T.Tensor((NT, H, Vd), accum),
        Out: T.Tensor((NT, H, Vd), accum),
    ):
        with T.Kernel(MC, H, threads=eff_threads) as (vc, hx):
            t_start = T.alloc_var("int32")
            clen = T.alloc_var("int32")
            has_chunk = T.alloc_var("int32")

            # 2D SMEM tiles FIRST (all exact 1024B multiples)
            AQK_hi_sh = T.alloc_shared((64, 64), bf)
            Q_hi_sh = T.alloc_shared((64, 64), bf)
            H_hi_sh = T.alloc_shared((64, 64), bf)
            V_hi_sh = T.alloc_shared((64, 64), bf)
            O_out_sh = T.alloc_shared((64, 64), accum)
            if high_prec:
                AQK_lo_sh = T.alloc_shared((64, 64), bf)
                Q_lo_sh = T.alloc_shared((64, 64), bf)
                H_lo_sh = T.alloc_shared((64, 64), bf)
                V_lo_sh = T.alloc_shared((64, 64), bf)

            o_inter_tmem = T.alloc_tmem((64, 64), accum)
            o_intra_tmem = T.alloc_tmem((64, 64), accum)
            mbar_inter = T.alloc_barrier(1)
            mbar_intra = T.alloc_barrier(1)
            p_inter = T.alloc_var("int32")
            p_inter = 0
            p_intra = T.alloc_var("int32")
            p_intra = 0

            O_inter_f = T.alloc_fragment((64, 64), accum)
            O_intra_f = T.alloc_fragment((64, 64), accum)

            t_start = ChunkMeta[vc, 0]
            clen = ChunkMeta[vc, 1]
            has_chunk = T.if_then_else(clen > 0, 1, 0)

            for _run in T.serial(has_chunk):
                for i, j in T.Parallel(64, 64):
                    if high_prec:
                        av = Attn_qk[vc, hx, i, j]
                        ahi = T.Cast(bf, av)
                        AQK_hi_sh[i, j] = ahi
                        AQK_lo_sh[i, j] = T.Cast(bf, av - T.Cast(accum, ahi))
                    else:
                        AQK_hi_sh[i, j] = Attn_qk[vc, hx, i, j]
                T.sync_threads()

                for vb in T.serial(num_vb):
                    v_base = vb * 64
                    for kb in T.serial(num_kb):
                        k_base = kb * 64
                        for i, d in T.Parallel(64, 64):
                            qv = T.Cast(accum, Q_hat[vc, hx, i, k_base + d]) * T.exp(
                                T.min(G_cs[vc, hx, i, k_base + d], 0.0)
                            )
                            qhi = T.Cast(bf, qv)
                            Q_hi_sh[i, d] = qhi
                            if high_prec:
                                Q_lo_sh[i, d] = T.Cast(bf, qv - T.Cast(accum, qhi))
                        for d, j in T.Parallel(64, 64):
                            if high_prec:
                                hv = PrevH[vc, hx, k_base + d, v_base + j]
                                hhi = T.Cast(bf, hv)
                                H_hi_sh[d, j] = hhi
                                H_lo_sh[d, j] = T.Cast(bf, hv - T.Cast(accum, hhi))
                            else:
                                H_hi_sh[d, j] = PrevH[vc, hx, k_base + d, v_base + j]
                        T.sync_threads()
                        T.tcgen05_gemm(Q_hi_sh, H_hi_sh, o_inter_tmem, clear_accum=(kb == 0), mbar=mbar_inter[0])
                        T.mbarrier_wait_parity(mbar_inter[0], p_inter)
                        p_inter = p_inter ^ 1
                        T.sync_threads()
                        if high_prec:
                            T.tcgen05_gemm(Q_hi_sh, H_lo_sh, o_inter_tmem, clear_accum=False, mbar=mbar_inter[0])
                            T.mbarrier_wait_parity(mbar_inter[0], p_inter)
                            p_inter = p_inter ^ 1
                            T.sync_threads()
                            T.tcgen05_gemm(Q_lo_sh, H_hi_sh, o_inter_tmem, clear_accum=False, mbar=mbar_inter[0])
                            T.mbarrier_wait_parity(mbar_inter[0], p_inter)
                            p_inter = p_inter ^ 1
                        T.sync_threads()

                    for i, j in T.Parallel(64, 64):
                        if high_prec:
                            vv = V_new_all[vc, hx, i, v_base + j]
                            vhi = T.Cast(bf, vv)
                            V_hi_sh[i, j] = vhi
                            V_lo_sh[i, j] = T.Cast(bf, vv - T.Cast(accum, vhi))
                        else:
                            V_hi_sh[i, j] = V_new_all[vc, hx, i, v_base + j]
                    T.sync_threads()
                    T.tcgen05_gemm(AQK_hi_sh, V_hi_sh, o_intra_tmem, clear_accum=True, mbar=mbar_intra[0])
                    T.mbarrier_wait_parity(mbar_intra[0], p_intra)
                    p_intra = p_intra ^ 1
                    T.sync_threads()
                    if high_prec:
                        T.tcgen05_gemm(AQK_hi_sh, V_lo_sh, o_intra_tmem, clear_accum=False, mbar=mbar_intra[0])
                        T.mbarrier_wait_parity(mbar_intra[0], p_intra)
                        p_intra = p_intra ^ 1
                        T.sync_threads()
                        T.tcgen05_gemm(AQK_lo_sh, V_hi_sh, o_intra_tmem, clear_accum=False, mbar=mbar_intra[0])
                        T.mbarrier_wait_parity(mbar_intra[0], p_intra)
                        p_intra = p_intra ^ 1
                        T.sync_threads()

                    T.copy(o_inter_tmem, O_inter_f)
                    T.copy(o_intra_tmem, O_intra_f)
                    for i, j in T.Parallel(64, 64):
                        O_out_sh[i, j] = O_inter_f[i, j] + O_intra_f[i, j]
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        if i < clen:
                            Out[t_start + i, hx, v_base + j] = O_out_sh[i, j]
                    T.sync_threads()

    return rkda_chunk_output_sm100_tmem


__all__ = (
    "_SHORT_SEQ_THRESHOLD",
    "_pick_chunk_block_t",
    "_resolve_decode_step_tiling",
    "make_rkda_build_chunks_prim_func",
    "make_rkda_chunk_output_prim_func",
    "make_rkda_chunk_output_sm100_tmem_prim_func",
    "make_rkda_chunk_state_rec_prim_func",
    "make_rkda_chunk_state_rec_sm100_tmem_prim_func",
    "make_rkda_chunk_wy_prep_prim_func",
    "make_rkda_chunk_wy_prep_sm100_tmem_prim_func",
    "make_rkda_classify_batch_prim_func",
    "make_rkda_decode_step_prim_func",
    "make_rkda_serial_prim_func",
    "make_rkda_short_direct_prim_func",
)
