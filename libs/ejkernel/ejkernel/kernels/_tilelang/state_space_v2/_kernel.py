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

"""Blackwell SM100 TMEM + ``tcgen05`` TileLang SSM-2 (Mamba-2 SSD) kernels.

Implements the exact Mamba-2 chunked SSD recurrence (with optional packed
``segment_ids`` isolation unified via compile-time ``has_seg: bool``):

    dA_t        = exp(dt_t * A_h)
    h_t[p, n]   = dA_t * h_{t-1}[p, n] + dt_t * x_t[p] * B_t[n]
    y_t[p]      = sum_n h_t[p, n] * C_t[n] + D_h * x_t[p]

Active SM100 TMEM pipeline:
    * Forward: ``cumsum_and_states`` -> ``state_passing`` -> ``chunk_output``
    * Backward: ``bwd_dh_out`` -> ``bwd_state_passing`` -> ``bwd_stage3_fused``
    * Helpers: ``init_state``, ``reduce_bhc``, ``reduce_bhc_pair``,
      ``reduce_bshn_to_bsgn``

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local tensor shapes and dtypes at function-definition time.
"""

import math

import jax.numpy as jnp
import tilelang.language as T

_LOG2E: float = 1.4426950408889634
_EXP_CLAMP_MAX: float = 80.0


def _dtype_str(dtype) -> str:
    """Return the TileLang dtype string for a supported floating-point dtype."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for SSM2: {dtype}")
    return mapping[canonical]


def _validate_sm100_tmem_ssm2_args(
    *, ts: str, chunk_size: int, head_dim: int, ssm_state_size: int, threads: int, kernel_name: str
) -> None:
    """Validate Blackwell SM100 TMEM + ``tcgen05`` invariants for chunked SSM-2."""
    if ts not in ("float16", "bfloat16"):
        raise ValueError(f"{kernel_name} supports float16/bfloat16 only, got {ts!r}.")
    if int(chunk_size) != 128:
        raise ValueError(f"{kernel_name} requires chunk_size == 128, got {chunk_size}.")
    if int(head_dim) < 64 or (int(head_dim) % 64) != 0:
        raise ValueError(f"{kernel_name} requires head_dim >= 64 and divisible by 64, got {head_dim}.")
    if int(ssm_state_size) < 64 or (int(ssm_state_size) % 64) != 0:
        raise ValueError(f"{kernel_name} requires ssm_state_size >= 64 and divisible by 64, got {ssm_state_size}.")
    if int(threads) not in (128, 256):
        raise ValueError(f"{kernel_name} requires threads in (128, 256), got {threads}.")


def _sm100_head_group_schedule(B: int, S: int, H: int, G: int, L: int) -> tuple[int, int, int, int]:
    """Compute ``(NC, hr, num_hg, sub_per_group)`` for SM100 head-group CTA scheduling."""
    NC = math.ceil(S / L)
    repeat = H // G
    hr = repeat
    while hr > 1 and (hr % 2 == 0) and (NC * (H // hr) * B < 512):
        hr //= 2
    return NC, hr, H // hr, repeat // hr


def _sm100_state_tmem_tiles(P: int, N_: int) -> tuple[bool, int, int, int, int]:
    """Return ``(transpose_out, BP, BN, TMEM_M, TMEM_N)`` for 64-col state GEMMs."""
    if (N_ % 128) == 0:
        return True, 64, 128, 128, 64
    if (P % 128) == 0:
        return False, 128, 64, 128, 64
    return False, 64, 64, 64, 64


def make_chunk_cumsum_and_states_sm100_tmem_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    dtype,
    state_dtype=None,
    has_seg: bool = False,
    threads: int = 256,
):
    """Build SM100 TMEM + ``tcgen05`` Chunked SSD Stage 1 (cumsum + local states)."""
    ts = _dtype_str(dtype)
    accum = "float32"
    st_ts = accum if state_dtype is None else _dtype_str(state_dtype)
    has_seg = bool(has_seg)
    B, S, H, G, P, N_ = int(batch), int(seq_len), int(num_heads), int(n_groups), int(head_dim), int(ssm_state_size)
    L, eff_threads = int(chunk_size), int(threads)
    _validate_sm100_tmem_ssm2_args(
        ts=ts,
        chunk_size=L,
        head_dim=P,
        ssm_state_size=N_,
        threads=eff_threads,
        kernel_name="ssm2_chunk_cumsum_and_states_sm100_tmem",
    )

    NC, hr, num_hg, sub_per_group = _sm100_head_group_schedule(B, S, H, G, L)
    transpose_out, BP, BN, TMEM_M, TMEM_N = _sm100_state_tmem_tiles(P, N_)
    num_pt, num_nt = P // BP, N_ // BN
    s_aligned = (S % L) == 0
    preload_b = (hr > 1) and (num_nt == 1)
    use_dt_preload = hr in (2, 4, 8)
    pipe_state_store = preload_b and transpose_out and (num_pt == 1)
    use_batch_prefix = (not has_seg) and pipe_state_store and use_dt_preload and s_aligned
    aux_f32_rows = 6 if has_seg else 4
    seg_shape = (B, S) if has_seg else (1,)
    flag_shape = (B, NC) if has_seg else (1,)
    log2e, exp_cap = _LOG2E, _EXP_CLAMP_MAX

    @T.prim_func
    def ssm2_chunk_cumsum_and_states_sm100_tmem(
        X: T.Tensor((B, S, H, P), ts),
        A: T.Tensor((H,), accum),
        Bp: T.Tensor((B, S, G, N_), ts),
        Dt: T.Tensor((B, S, H), accum),
        SegIds: T.Tensor(seg_shape, "int32"),
        dA_cumsum: T.Tensor((B, H, NC, L), accum),
        States: T.Tensor((B, H, NC, P, N_), st_ts),
        ChunkFlags: T.Tensor(flag_shape, "int32"),
    ):
        with T.Kernel(NC, num_hg, B, threads=eff_threads) as (cx, hgx, bx):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            gx = hgx // sub_per_group

            # 2D tcgen05 SMEM tiles FIRST (all exact 1024B multiples)
            B_sh = T.alloc_shared((L, BN), ts)
            X_sc_sh = T.alloc_shared((L, BP), ts)
            if transpose_out:
                State_out_sh = T.alloc_shared((BP, BN), st_ts)

            # Aux SMEM LAST (exact 1024B multiples; <= 74 KiB -> 3 CTAs/SM):
            # aux_f32_sh: [0]=dt, [1]=dA_cs, [2]=x_scale, [3]=valid_f/block_sums, [4]=last_run_f
            aux_f32_sh = T.alloc_shared((aux_f32_rows, L), accum)
            if has_seg:
                aux_i32_sh = T.alloc_shared((4, L), "int32")  # [0]=seg, [1]=run_id, [2,0]=last_run
            if use_dt_preload:
                dt_all_sh = T.alloc_shared((hr, L), accum)
            if use_batch_prefix:
                dA_all_sh = T.alloc_shared((hr, L), accum)

            state_tmem = T.alloc_tmem((TMEM_M, TMEM_N), accum)
            state_local = T.alloc_fragment((TMEM_M, TMEM_N), accum)
            if s_aligned:
                x_reg = T.alloc_fragment((L, BP), ts)
            if use_batch_prefix:
                sc_local = T.alloc_local((hr // 2,), accum)
            mbar_st = T.alloc_barrier(1)
            p_st = T.alloc_var("int32")
            p_st = 0

            _head_ref = T.alloc_fragment((1,), accum)
            _group_ref = T.alloc_fragment((1,), accum)
            _head_ref[0] = H
            _group_ref[0] = G

            a_val = T.alloc_var("float32")
            run_v = T.alloc_var("float32")
            if has_seg:
                dA_end = T.alloc_var("float32")
                cur_seg = T.alloc_var("int32")
                prev_seg = T.alloc_var("int32")
                cur_run = T.alloc_var("int32")
                chunk_seen = T.alloc_var("int32")
                first_seg = T.alloc_var("int32")
                first_t = T.alloc_var("int32")
                prev_tok_seg = T.alloc_var("int32")
                diff_prev = T.alloc_var("int32")
                has_break = T.alloc_var("int32")
                last_run_v = T.alloc_var("int32")
                prev_rid = T.alloc_var("int32")
                cur_rid = T.alloc_var("int32")
            else:
                pre_v = T.alloc_var("float32")
                tot_v = T.alloc_var("float32")

            if use_batch_prefix:
                T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, 0:BN], B_sh)
                for l, r_i in T.Parallel(L, hr):
                    dt_all_sh[r_i, l] = Dt[bx, cx * L + l, hgx * hr + r_i]
                for l, p in T.Parallel(L, BP):
                    x_reg[l, p] = X[bx, cx * L + l, hgx * hr, p]
                T.sync_threads()

                if tid < hr * 16:
                    r_p = tid // 16
                    b_p = tid % 16
                    a_val = A[hgx * hr + r_p]
                    run_v = 0.0
                    for k8 in T.unroll(8):
                        run_v = run_v + dt_all_sh[r_p, b_p * 8 + k8] * a_val
                        dA_all_sh[r_p, b_p * 8 + k8] = run_v
                    aux_f32_sh[3, tid] = run_v
                T.sync_threads()

                r_half = tid // 128
                l_p = tid % 128
                blk_id = l_p // 8
                for k_h in T.unroll(hr // 2):
                    r_q = k_h * 2 + r_half
                    pre_v = 0.0
                    tot_v = 0.0
                    for b16 in T.unroll(16):
                        bv = aux_f32_sh[3, r_q * 16 + b16]
                        pre_v = pre_v + T.if_then_else(b16 < blk_id, bv, 0.0)
                        tot_v = tot_v + bv
                    da_l = dA_all_sh[r_q, l_p] + pre_v
                    dA_cumsum[bx, hgx * hr + r_q, cx, l_p] = da_l
                    sc_local[k_h] = dt_all_sh[r_q, l_p] * T.exp2(T.min(tot_v - da_l, exp_cap) * log2e)
                T.sync_threads()

                for k_h in T.unroll(hr // 2):
                    dt_all_sh[k_h * 2 + r_half, l_p] = sc_local[k_h]
                T.sync_threads()

                for l, p in T.Parallel(L, BP):
                    X_sc_sh[l, p] = T.Cast(ts, T.Cast(accum, x_reg[l, p]) * dt_all_sh[0, l])
                T.sync_threads()

                for r in T.serial(hr):
                    hx = hgx * hr + r
                    T.tcgen05_gemm(B_sh, X_sc_sh, state_tmem, transpose_A=True, clear_accum=True, mbar=mbar_st[0])
                    for _wr in T.serial(T.if_then_else(r > 0, 1, 0)):
                        for p, n in T.Parallel(BP, BN):
                            States[bx, T.max(hx - 1, 0), cx, p, n] = State_out_sh[p, n]
                    for _nx in T.serial(T.if_then_else(r + 1 < hr, 1, 0)):
                        nx_h = T.min(hx + 1, H - 1)
                        for l, p in T.Parallel(L, BP):
                            x_reg[l, p] = X[bx, cx * L + l, nx_h, p]
                    T.mbarrier_wait_parity(mbar_st[0], p_st)
                    p_st = p_st ^ 1
                    T.sync_threads()

                    T.copy(state_tmem, state_local)
                    for n, p in T.Parallel(BN, BP):
                        State_out_sh[p, n] = T.Cast(st_ts, state_local[n, p])
                    for _nx2 in T.serial(T.if_then_else(r + 1 < hr, 1, 0)):
                        nx_r = T.min(r + 1, hr - 1)
                        for l, p in T.Parallel(L, BP):
                            X_sc_sh[l, p] = T.Cast(ts, T.Cast(accum, x_reg[l, p]) * dt_all_sh[nx_r, l])
                    T.sync_threads()

                for p, n in T.Parallel(BP, BN):
                    States[bx, hgx * hr + hr - 1, cx, p, n] = State_out_sh[p, n]
            else:
                if has_seg:
                    for l in T.Parallel(L):
                        t = cx * L + l
                        aux_i32_sh[0, l] = T.if_then_else(t < S, T.Cast("int32", SegIds[bx, T.min(t, S - 1)]), -1)
                if preload_b:
                    if s_aligned:
                        T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, 0:BN], B_sh)
                    else:
                        for l, n in T.Parallel(L, BN):
                            t = cx * L + l
                            B_sh[l, n] = T.if_then_else(t < S, Bp[bx, T.min(t, S - 1), gx, n], T.Cast(ts, 0.0))
                if has_seg:
                    T.sync_threads()
                    if tid == 0:
                        cur_run = 0
                        chunk_seen = 0
                        prev_seg = -1
                        first_seg = -1
                        first_t = -1
                        for l in T.serial(L):
                            cur_seg = aux_i32_sh[0, l]
                            if cur_seg >= 0:
                                if (chunk_seen != 0) & (cur_seg != prev_seg):
                                    cur_run = cur_run + 1
                                if chunk_seen == 0:
                                    first_seg = cur_seg
                                    first_t = cx * L + l
                                chunk_seen = 1
                                prev_seg = cur_seg
                                aux_f32_sh[3, l] = 1.0
                            else:
                                prev_seg = -1
                                aux_f32_sh[3, l] = 0.0
                            aux_i32_sh[1, l] = cur_run
                        aux_i32_sh[2, 0] = cur_run
                        if hgx == 0:
                            has_break = T.if_then_else(cur_run > 0, 1, 0)
                            diff_prev = 0
                            if (chunk_seen != 0) & (first_t > 0):
                                prev_tok_seg = T.Cast("int32", SegIds[bx, T.max(first_t - 1, 0)])
                                if first_seg != prev_tok_seg:
                                    diff_prev = 1
                            ChunkFlags[bx, cx] = chunk_seen | (has_break << 1) | (diff_prev << 2)
                    T.sync_threads()
                    last_run_v = aux_i32_sh[2, 0]
                    for l in T.Parallel(L):
                        aux_f32_sh[4, l] = T.if_then_else(aux_i32_sh[1, l] == last_run_v, aux_f32_sh[3, l], 0.0)
                if use_dt_preload:
                    for l, r_i in T.Parallel(L, hr):
                        t = cx * L + l
                        cond_dt = ((t < S) & (aux_i32_sh[0, l] >= 0)) if has_seg else (t < S)
                        dt_all_sh[r_i, l] = T.if_then_else(cond_dt, Dt[bx, T.min(t, S - 1), hgx * hr + r_i], 0.0)
                if has_seg or preload_b or use_dt_preload:
                    T.sync_threads()

                for r in T.serial(hr):
                    hx = hgx * hr + r
                    a_val = A[hx]
                    if not use_dt_preload:
                        for l in T.Parallel(L):
                            t = cx * L + l
                            cond_dt = ((t < S) & (aux_i32_sh[0, l] >= 0)) if has_seg else (t < S)
                            aux_f32_sh[0, l] = T.if_then_else(cond_dt, Dt[bx, T.min(t, S - 1), hx], 0.0)
                        T.sync_threads()

                    if has_seg:
                        if tid == 0:
                            run_v = 0.0
                            prev_rid = 0
                            for l in T.serial(L):
                                cur_rid = aux_i32_sh[1, l]
                                if cur_rid != prev_rid:
                                    run_v = 0.0
                                    prev_rid = cur_rid
                                dt_cur = dt_all_sh[r, l] if use_dt_preload else aux_f32_sh[0, l]
                                run_v = run_v + dt_cur * a_val
                                aux_f32_sh[1, l] = run_v
                        T.sync_threads()
                        dA_end = aux_f32_sh[1, L - 1]
                        for l in T.Parallel(L):
                            da_l = aux_f32_sh[1, l]
                            dA_cumsum[bx, hx, cx, l] = da_l
                            dt_v = dt_all_sh[r, l] if use_dt_preload else aux_f32_sh[0, l]
                            aux_f32_sh[2, l] = dt_v * T.exp2(T.min(dA_end - da_l, exp_cap) * log2e) * aux_f32_sh[4, l]
                    else:
                        if tid < 16:
                            run_v = 0.0
                            for k8 in T.unroll(8):
                                dt_k = dt_all_sh[r, tid * 8 + k8] if use_dt_preload else aux_f32_sh[0, tid * 8 + k8]
                                run_v = run_v + dt_k * a_val
                                aux_f32_sh[1, tid * 8 + k8] = run_v
                            aux_f32_sh[3, tid] = run_v
                        T.sync_threads()
                        if tid < 128:
                            pre_v = 0.0
                            tot_v = 0.0
                            for b16 in T.unroll(16):
                                bv = aux_f32_sh[3, b16]
                                pre_v = pre_v + T.if_then_else(b16 < (tid // 8), bv, 0.0)
                                tot_v = tot_v + bv
                            da_l = aux_f32_sh[1, tid] + pre_v
                            dA_cumsum[bx, hx, cx, tid] = da_l
                            dt_v = dt_all_sh[r, tid] if use_dt_preload else aux_f32_sh[0, tid]
                            aux_f32_sh[2, tid] = dt_v * T.exp2(T.min(tot_v - da_l, exp_cap) * log2e)
                    if s_aligned and (num_pt == 1):
                        for l, p in T.Parallel(L, BP):
                            x_reg[l, p] = X[bx, cx * L + l, hx, p]
                    T.sync_threads()

                    for pt in T.serial(num_pt):
                        if s_aligned:
                            if num_pt > 1:
                                for l, p in T.Parallel(L, BP):
                                    x_reg[l, p] = X[bx, cx * L + l, hx, pt * BP + p]
                            for l, p in T.Parallel(L, BP):
                                X_sc_sh[l, p] = T.Cast(ts, T.Cast(accum, x_reg[l, p]) * aux_f32_sh[2, l])
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                x_sc = T.Cast(
                                    ts, T.Cast(accum, X[bx, T.min(t, S - 1), hx, pt * BP + p]) * aux_f32_sh[2, l]
                                )
                                X_sc_sh[l, p] = T.if_then_else(t < S, x_sc, T.Cast(ts, 0.0))
                        T.sync_threads()

                        if pipe_state_store:
                            T.tcgen05_gemm(
                                B_sh, X_sc_sh, state_tmem, transpose_A=True, clear_accum=True, mbar=mbar_st[0]
                            )
                            for _wr in T.serial(T.if_then_else(r > 0, 1, 0)):
                                for p, n in T.Parallel(BP, BN):
                                    States[bx, T.max(hx - 1, 0), cx, p, n] = State_out_sh[p, n]
                            T.mbarrier_wait_parity(mbar_st[0], p_st)
                            p_st = p_st ^ 1
                            T.sync_threads()
                            T.copy(state_tmem, state_local)
                            for n, p in T.Parallel(BN, BP):
                                State_out_sh[p, n] = T.Cast(st_ts, state_local[n, p])
                            T.sync_threads()
                        else:
                            for nt in T.serial(num_nt):
                                if not preload_b:
                                    for l, n in T.Parallel(L, BN):
                                        t = cx * L + l
                                        b_v = Bp[bx, t if s_aligned else T.min(t, S - 1), gx, nt * BN + n]
                                        B_sh[l, n] = b_v if s_aligned else T.if_then_else(t < S, b_v, T.Cast(ts, 0.0))
                                    T.sync_threads()

                                if transpose_out:
                                    T.tcgen05_gemm(
                                        B_sh, X_sc_sh, state_tmem, transpose_A=True, clear_accum=True, mbar=mbar_st[0]
                                    )
                                else:
                                    T.tcgen05_gemm(
                                        X_sc_sh, B_sh, state_tmem, transpose_A=True, clear_accum=True, mbar=mbar_st[0]
                                    )
                                T.mbarrier_wait_parity(mbar_st[0], p_st)
                                p_st = p_st ^ 1
                                T.copy(state_tmem, state_local)
                                if transpose_out:
                                    for n, p in T.Parallel(BN, BP):
                                        State_out_sh[p, n] = T.Cast(st_ts, state_local[n, p])
                                    T.sync_threads()
                                    for p, n in T.Parallel(BP, BN):
                                        States[bx, hx, cx, pt * BP + p, nt * BN + n] = State_out_sh[p, n]
                                else:
                                    for p, n in T.Parallel(BP, BN):
                                        States[bx, hx, cx, pt * BP + p, nt * BN + n] = T.Cast(st_ts, state_local[p, n])
                                T.sync_threads()

                if pipe_state_store:
                    for p, n in T.Parallel(BP, BN):
                        States[bx, hgx * hr + hr - 1, cx, p, n] = State_out_sh[p, n]

    return ssm2_chunk_cumsum_and_states_sm100_tmem


def _make_state_passing_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    state_dtype=None,
    has_seg: bool = False,
    reverse: bool = False,
):
    """Build 128-bit coalesced forward or reverse ``O(NC)`` inter-chunk state passing."""
    accum = "float32"
    st_ts = accum if state_dtype is None else _dtype_str(state_dtype)
    has_seg, reverse = bool(has_seg), bool(reverse)
    B, S, H, P, N_ = int(batch), int(seq_len), int(num_heads), int(head_dim), int(ssm_state_size)
    L = int(chunk_size)
    if P < 4 or (P % 4) != 0 or N_ < 64 or (N_ % 64) != 0:
        raise ValueError(f"ssm2_state_passing requires P % 4 == 0 and N % 64 == 0, got P={P}, N={N_}.")

    NC = math.ceil(S / L)
    BN_sp = 128 if (N_ % 128 == 0) else 64
    BP_sp = 4 if BN_sp == 128 else 8
    eff_threads = 64
    num_p, num_n = P // BP_sp, N_ // BN_sp
    TILE_C = 256
    num_tiles = math.ceil(NC / TILE_C)
    uniform_tile = (NC % TILE_C == 0) or (num_tiles == 1)
    static_tile_len = TILE_C if (NC % TILE_C == 0) else NC
    preload_iters = math.ceil((static_tile_len if uniform_tile else TILE_C) / eff_threads)
    has_oct, rem_ones = NC >= 8, NC % 8
    last_base = (NC - 1 - (num_tiles - 1) * TILE_C) if reverse else ((num_tiles - 1) * TILE_C)
    last_octs = ((last_base + 1) // 8) if reverse else ((NC - last_base) // 8)
    flag_shape = (B, NC) if has_seg else (1,)
    gates_out_shape = (B, NC) if (has_seg and (not reverse)) else (1,)
    c_sign = -1 if reverse else 1
    log2e, exp_cap = _LOG2E, _EXP_CLAMP_MAX

    @T.prim_func
    def ssm2_state_passing_kernel(
        StatesIn: T.Tensor((B, H, NC, P, N_), st_ts),
        dA_cumsum: T.Tensor((B, H, NC, L), accum),
        InitState: T.Tensor((B, H, P, N_), accum),
        FlagsIn: T.Tensor(flag_shape, "int32"),
        StatesOut: T.Tensor((B, H, NC, P, N_), st_ts),
        FinalState: T.Tensor((B, H, P, N_), accum),
        GatesOut: T.Tensor(gates_out_shape, "int32"),
    ):
        with T.Kernel(num_p * num_n, H, B, threads=eff_threads) as (tile_idx, hx, bx):
            tid = T.get_thread_binding(0)
            pt = tile_idx // num_n
            nt = tile_idx % num_n
            decay_sh = T.alloc_shared((TILE_C,), accum)
            if has_seg:
                keep_sh = T.alloc_shared((TILE_C,), accum)
                if not reverse:
                    flags_sh = T.alloc_shared((TILE_C,), "int32")

            h_run = T.alloc_fragment((BP_sp, BN_sp), accum)
            s_buf0 = T.alloc_fragment((BP_sp, BN_sp), accum)
            if has_oct:
                s_buf1 = T.alloc_fragment((BP_sp, BN_sp), accum)
                s_buf2 = T.alloc_fragment((BP_sp, BN_sp), accum)
                s_buf3 = T.alloc_fragment((BP_sp, BN_sp), accum)
                s_buf4 = T.alloc_fragment((BP_sp, BN_sp), accum)
                s_buf5 = T.alloc_fragment((BP_sp, BN_sp), accum)
                s_buf6 = T.alloc_fragment((BP_sp, BN_sp), accum)
                s_buf7 = T.alloc_fragment((BP_sp, BN_sp), accum)

            d0 = T.alloc_var("float32")
            d1 = T.alloc_var("float32")
            d2 = T.alloc_var("float32")
            d3 = T.alloc_var("float32")
            d4 = T.alloc_var("float32")
            d5 = T.alloc_var("float32")
            d6 = T.alloc_var("float32")
            d7 = T.alloc_var("float32")
            if has_seg:
                k0 = T.alloc_var("float32")
                k1 = T.alloc_var("float32")
                k2 = T.alloc_var("float32")
                k3 = T.alloc_var("float32")
                k4 = T.alloc_var("float32")
                k5 = T.alloc_var("float32")
                k6 = T.alloc_var("float32")
                k7 = T.alloc_var("float32")
                if not reverse:
                    seen = T.alloc_var("int32")
                    fl_v = T.alloc_var("int32")
                    has_valid_v = T.alloc_var("int32")
                    has_break_v = T.alloc_var("int32")
                    diff_prev_v = T.alloc_var("int32")
                    reset_in_v = T.alloc_var("int32")
                    seen = 0

            for i, j in T.Parallel(BP_sp, BN_sp):
                h_run[i, j] = InitState[bx, hx, pt * BP_sp + i, nt * BN_sp + j]

            for tb in T.serial(num_tiles):
                c_base = (NC - 1 - tb * TILE_C) if reverse else (tb * TILE_C)
                rem_len = (c_base + 1) if reverse else (NC - c_base)
                cur_len = static_tile_len if uniform_tile else T.min(TILE_C, rem_len)
                cur_octs = (static_tile_len // 8) if uniform_tile else (cur_len // 8)
                for pr_i in T.serial(preload_iters):
                    ci = pr_i * eff_threads + tid
                    if ci < cur_len:
                        c_idx = c_base + c_sign * ci
                        dec = T.exp2(T.min(dA_cumsum[bx, hx, c_idx, L - 1], exp_cap) * log2e)
                        if has_seg:
                            if reverse:
                                cg_i = T.Cast("int32", FlagsIn[bx, c_idx])
                                keep_sh[ci] = T.if_then_else(((cg_i >> 1) & 1) != 0, 0.0, 1.0)
                                decay_sh[ci] = T.if_then_else((cg_i & 1) != 0, 0.0, dec)
                            else:
                                flags_sh[ci] = T.Cast("int32", FlagsIn[bx, c_idx])
                                decay_sh[ci] = dec
                        else:
                            decay_sh[ci] = dec
                T.sync_threads()
                if has_seg and (not reverse):
                    if tid == 0:
                        for ci in T.serial(cur_len):
                            fl_v = flags_sh[ci]
                            has_valid_v = fl_v & 1
                            has_break_v = (fl_v >> 1) & 1
                            diff_prev_v = (fl_v >> 2) & 1
                            reset_in_v = seen & diff_prev_v
                            keep_sh[ci] = T.if_then_else(reset_in_v != 0, 0.0, 1.0)
                            decay_sh[ci] = T.if_then_else(has_break_v != 0, 0.0, decay_sh[ci])
                            seen = seen | has_valid_v
                            if (tile_idx == 0) & (hx == 0):
                                GatesOut[bx, c_base + ci] = (reset_in_v << 1) | has_break_v
                    T.sync_threads()

                if has_oct:
                    for oc in T.serial(cur_octs):
                        o0 = oc * 8
                        c0 = c_base + c_sign * o0
                        d0 = decay_sh[o0]
                        d1 = decay_sh[o0 + 1]
                        d2 = decay_sh[o0 + 2]
                        d3 = decay_sh[o0 + 3]
                        d4 = decay_sh[o0 + 4]
                        d5 = decay_sh[o0 + 5]
                        d6 = decay_sh[o0 + 6]
                        d7 = decay_sh[o0 + 7]
                        if has_seg:
                            k0 = keep_sh[o0]
                            k1 = keep_sh[o0 + 1]
                            k2 = keep_sh[o0 + 2]
                            k3 = keep_sh[o0 + 3]
                            k4 = keep_sh[o0 + 4]
                            k5 = keep_sh[o0 + 5]
                            k6 = keep_sh[o0 + 6]
                            k7 = keep_sh[o0 + 7]
                        for i, j in T.Parallel(BP_sp, BN_sp):
                            p_i = pt * BP_sp + i
                            n_i = nt * BN_sp + j
                            s_buf0[i, j] = T.Cast(accum, StatesIn[bx, hx, c0, p_i, n_i])
                            s_buf1[i, j] = T.Cast(accum, StatesIn[bx, hx, c0 + c_sign, p_i, n_i])
                            s_buf2[i, j] = T.Cast(accum, StatesIn[bx, hx, c0 + c_sign * 2, p_i, n_i])
                            s_buf3[i, j] = T.Cast(accum, StatesIn[bx, hx, c0 + c_sign * 3, p_i, n_i])
                            s_buf4[i, j] = T.Cast(accum, StatesIn[bx, hx, c0 + c_sign * 4, p_i, n_i])
                            s_buf5[i, j] = T.Cast(accum, StatesIn[bx, hx, c0 + c_sign * 5, p_i, n_i])
                            s_buf6[i, j] = T.Cast(accum, StatesIn[bx, hx, c0 + c_sign * 6, p_i, n_i])
                            s_buf7[i, j] = T.Cast(accum, StatesIn[bx, hx, c0 + c_sign * 7, p_i, n_i])
                        T.sync_threads()
                        for i, j in T.Parallel(BP_sp, BN_sp):
                            p_i = pt * BP_sp + i
                            n_i = nt * BN_sp + j
                            v0 = (k0 * h_run[i, j]) if (has_seg and (not reverse)) else h_run[i, j]
                            StatesOut[bx, hx, c0, p_i, n_i] = T.Cast(st_ts, v0)
                            u1 = d0 * v0 + s_buf0[i, j]
                            v1 = ((k0 if reverse else k1) * u1) if has_seg else u1
                            StatesOut[bx, hx, c0 + c_sign, p_i, n_i] = T.Cast(st_ts, v1)
                            u2 = d1 * v1 + s_buf1[i, j]
                            v2 = ((k1 if reverse else k2) * u2) if has_seg else u2
                            StatesOut[bx, hx, c0 + c_sign * 2, p_i, n_i] = T.Cast(st_ts, v2)
                            u3 = d2 * v2 + s_buf2[i, j]
                            v3 = ((k2 if reverse else k3) * u3) if has_seg else u3
                            StatesOut[bx, hx, c0 + c_sign * 3, p_i, n_i] = T.Cast(st_ts, v3)
                            u4 = d3 * v3 + s_buf3[i, j]
                            v4 = ((k3 if reverse else k4) * u4) if has_seg else u4
                            StatesOut[bx, hx, c0 + c_sign * 4, p_i, n_i] = T.Cast(st_ts, v4)
                            u5 = d4 * v4 + s_buf4[i, j]
                            v5 = ((k4 if reverse else k5) * u5) if has_seg else u5
                            StatesOut[bx, hx, c0 + c_sign * 5, p_i, n_i] = T.Cast(st_ts, v5)
                            u6 = d5 * v5 + s_buf5[i, j]
                            v6 = ((k5 if reverse else k6) * u6) if has_seg else u6
                            StatesOut[bx, hx, c0 + c_sign * 6, p_i, n_i] = T.Cast(st_ts, v6)
                            u7 = d6 * v6 + s_buf6[i, j]
                            v7 = ((k6 if reverse else k7) * u7) if has_seg else u7
                            StatesOut[bx, hx, c0 + c_sign * 7, p_i, n_i] = T.Cast(st_ts, v7)
                            u8 = d7 * v7 + s_buf7[i, j]
                            h_run[i, j] = (k7 * u8) if (has_seg and reverse) else u8
                if num_tiles > 1:
                    T.sync_threads()

            if rem_ones > 0:
                for ri in T.serial(rem_ones):
                    o0 = last_octs * 8 + ri
                    c0 = last_base + c_sign * o0
                    d0 = decay_sh[o0]
                    if has_seg:
                        k0 = keep_sh[o0]
                    for i, j in T.Parallel(BP_sp, BN_sp):
                        s_buf0[i, j] = T.Cast(accum, StatesIn[bx, hx, c0, pt * BP_sp + i, nt * BN_sp + j])
                    T.sync_threads()
                    for i, j in T.Parallel(BP_sp, BN_sp):
                        v0 = (k0 * h_run[i, j]) if (has_seg and (not reverse)) else h_run[i, j]
                        StatesOut[bx, hx, c0, pt * BP_sp + i, nt * BN_sp + j] = T.Cast(st_ts, v0)
                        u1 = d0 * v0 + s_buf0[i, j]
                        h_run[i, j] = (k0 * u1) if (has_seg and reverse) else u1

            for i, j in T.Parallel(BP_sp, BN_sp):
                FinalState[bx, hx, pt * BP_sp + i, nt * BN_sp + j] = h_run[i, j]

    return ssm2_state_passing_kernel


def make_state_passing_prim_func(**kwargs):
    """Build Chunked SSD Stage 2: forward ``O(NC)`` inter-chunk state passing."""
    return _make_state_passing_prim_func(reverse=False, **kwargs)


def make_bwd_state_passing_prim_func(**kwargs):
    """Build Chunked SSD Backward Stage 2: reverse ``O(NC)`` state gradient scan."""
    return _make_state_passing_prim_func(reverse=True, **kwargs)


def make_chunk_output_sm100_tmem_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    dtype,
    state_dtype=None,
    has_seg: bool = False,
    threads: int = 256,
):
    """Build SM100 TMEM + ``tcgen05`` Chunked SSD Stage 3 (chunk output)."""
    ts = _dtype_str(dtype)
    accum = "float32"
    st_ts = accum if state_dtype is None else _dtype_str(state_dtype)
    state_matches_ts = st_ts == ts
    has_seg = bool(has_seg)
    B, S, H, G, P, N_ = int(batch), int(seq_len), int(num_heads), int(n_groups), int(head_dim), int(ssm_state_size)
    L, eff_threads = int(chunk_size), int(threads)
    _validate_sm100_tmem_ssm2_args(
        ts=ts,
        chunk_size=L,
        head_dim=P,
        ssm_state_size=N_,
        threads=eff_threads,
        kernel_name="ssm2_chunk_output_sm100_tmem",
    )

    NC, hr, num_hg, sub_per_group = _sm100_head_group_schedule(B, S, H, G, L)
    BP = 64
    BN = 128 if (N_ % 128) == 0 else 64
    num_pt, num_nt = P // BP, N_ // BN
    s_aligned = (S % L) == 0
    preload_c = num_nt == 1
    use_dt_preload = hr in (2, 4, 8)
    use_da_preload = use_dt_preload and (num_pt == 1) and preload_c
    # aux_f32_sh: [0]=dA_cs_log2, [1]=dt, [2]=decay_h, ([3]=valid_f, [4]=first_run_f if has_seg),
    #             [idx_mid]=mid/span, [idx_epos]=e_pos, [idx_eneg]=e_neg_dt
    aux_f32_rows = 8 if has_seg else 6
    idx_mid, idx_epos, idx_eneg = (5, 6, 7) if has_seg else (3, 4, 5)
    seg_shape = (B, S) if has_seg else (1,)
    log2e = _LOG2E
    exp_cap_log2 = _EXP_CLAMP_MAX * _LOG2E

    @T.prim_func
    def ssm2_chunk_output_sm100_tmem(
        X: T.Tensor((B, S, H, P), ts),
        Bp: T.Tensor((B, S, G, N_), ts),
        C: T.Tensor((B, S, G, N_), ts),
        D: T.Tensor((H,), accum),
        Dt: T.Tensor((B, S, H), accum),
        dA_cumsum: T.Tensor((B, H, NC, L), accum),
        PrevStates: T.Tensor((B, H, NC, P, N_), st_ts),
        SegIds: T.Tensor(seg_shape, "int32"),
        Y: T.Tensor((B, S, H, P), ts),
    ):
        with T.Kernel(NC, num_hg, B, threads=eff_threads) as (cx, hgx, bx):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            gx = hgx // sub_per_group

            # 2D tcgen05 SMEM tiles FIRST (all exact 1024B multiples)
            CB_sh = T.alloc_shared((L, L), ts)
            C_sh = T.alloc_shared((L, BN), ts)
            X_sh = T.alloc_shared((L, BP), ts)
            H_sh = T.alloc_shared((BP, BN), ts)

            # Aux SMEM LAST (exact 1024B multiples; <= 109 KiB -> 2 CTAs/SM)
            aux_f32_sh = T.alloc_shared((aux_f32_rows, L), accum)
            if has_seg:
                aux_i32_sh = T.alloc_shared((2, L), "int32")
            if use_dt_preload:
                dt_all_sh = T.alloc_shared((hr, L), accum)
            if use_da_preload:
                dA_all_sh = T.alloc_shared((hr, L), accum)

            # Uniform 128-row Blackwell TMEM accumulators (4x 64 cols = 256 cols -> 2 CTAs/SM)
            cb0_tmem = T.alloc_tmem((L, 64), accum)
            cb1_tmem = T.alloc_tmem((L, 64), accum)
            o_inter_tmem = T.alloc_tmem((L, BP), accum)
            o_intra_tmem = T.alloc_tmem((L, BP), accum)
            mbar_cb = T.alloc_barrier(1)
            mbar_inter = T.alloc_barrier(1)
            mbar_intra = T.alloc_barrier(1)
            p_cb = T.alloc_var("int32")
            p_cb = 0
            p_inter = T.alloc_var("int32")
            p_inter = 0
            p_intra = T.alloc_var("int32")
            p_intra = 0

            o_inter_f = T.alloc_fragment((L, BP), accum)
            o_intra_f = T.alloc_fragment((L, BP), accum)
            if use_da_preload:
                x_reg = T.alloc_fragment((L, BP), ts)
            _head_ref = T.alloc_fragment((1,), accum)
            _group_ref = T.alloc_fragment((1,), accum)
            _head_ref[0] = H
            _group_ref[0] = G

            d_val = T.alloc_var("float32")
            mx_p = T.alloc_var("float32")
            mn_p = T.alloc_var("float32")
            v_da = T.alloc_var("float32")
            mid_l2 = T.alloc_var("float32")
            span_v = T.alloc_var("float32")
            if has_seg:
                cur_seg = T.alloc_var("int32")
                prev_seg = T.alloc_var("int32")
                cur_run = T.alloc_var("int32")
                chunk_seen = T.alloc_var("int32")

                for l in T.Parallel(L):
                    t = cx * L + l
                    aux_i32_sh[0, l] = T.if_then_else(t < S, T.Cast("int32", SegIds[bx, T.min(t, S - 1)]), -1)
                T.sync_threads()
                if tid == 0:
                    cur_run = 0
                    chunk_seen = 0
                    prev_seg = -1
                    for l in T.serial(L):
                        cur_seg = aux_i32_sh[0, l]
                        if cur_seg >= 0:
                            if (chunk_seen != 0) & (cur_seg != prev_seg):
                                cur_run = cur_run + 1
                            chunk_seen = 1
                            prev_seg = cur_seg
                            aux_f32_sh[3, l] = 1.0
                            aux_f32_sh[4, l] = T.if_then_else(cur_run == 0, 1.0, 0.0)
                        else:
                            prev_seg = -1
                            aux_f32_sh[3, l] = 0.0
                            aux_f32_sh[4, l] = 0.0
                        aux_i32_sh[1, l] = cur_run
                T.sync_threads()

            if use_dt_preload:
                for l, r_i in T.Parallel(L, hr):
                    t = cx * L + l
                    cond_dt = ((t < S) & (aux_i32_sh[0, l] >= 0)) if has_seg else (t < S)
                    dt_all_sh[r_i, l] = T.if_then_else(cond_dt, Dt[bx, T.min(t, S - 1), hgx * hr + r_i], 0.0)
            if use_da_preload:
                for r_i, l in T.Parallel(hr, L):
                    dA_all_sh[r_i, l] = dA_cumsum[bx, hgx * hr + r_i, cx, l] * log2e

            # Pass 0: exact FP32 CB_raw = C @ B^T ONCE into persistent cb0_tmem + cb1_tmem
            for nt in T.serial(num_nt):
                if s_aligned:
                    T.copy(C[bx, cx * L : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], C_sh)
                    T.copy(Bp[bx, cx * L : cx * L + 64, gx, nt * BN : (nt + 1) * BN], H_sh)
                else:
                    for l, n in T.Parallel(L, BN):
                        t = cx * L + l
                        C_sh[l, n] = T.if_then_else(t < S, C[bx, T.min(t, S - 1), gx, nt * BN + n], T.Cast(ts, 0.0))
                    for l, n in T.Parallel(64, BN):
                        t0 = cx * L + l
                        H_sh[l, n] = T.if_then_else(t0 < S, Bp[bx, T.min(t0, S - 1), gx, nt * BN + n], T.Cast(ts, 0.0))
                T.sync_threads()
                T.tcgen05_gemm(C_sh, H_sh, cb0_tmem, transpose_B=True, clear_accum=(nt == 0), mbar=mbar_cb[0])
                if use_da_preload:
                    if tid < hr * 16:
                        r_p = tid // 16
                        b_p = tid % 16
                        mx_p = dA_all_sh[r_p, b_p * 8]
                        mn_p = mx_p
                        for k8 in T.unroll(7):
                            v_da = dA_all_sh[r_p, b_p * 8 + k8 + 1]
                            mx_p = T.max(mx_p, v_da)
                            mn_p = T.min(mn_p, v_da)
                        aux_f32_sh[idx_epos, tid] = mx_p
                        aux_f32_sh[idx_eneg, tid] = mn_p
                T.mbarrier_wait_parity(mbar_cb[0], p_cb)
                p_cb = p_cb ^ 1
                T.sync_threads()

                if use_da_preload:
                    if tid < hr:
                        mx_p = aux_f32_sh[idx_epos, tid * 16]
                        mn_p = aux_f32_sh[idx_eneg, tid * 16]
                        for b16 in T.unroll(15):
                            mx_p = T.max(mx_p, aux_f32_sh[idx_epos, tid * 16 + b16 + 1])
                            mn_p = T.min(mn_p, aux_f32_sh[idx_eneg, tid * 16 + b16 + 1])
                        aux_f32_sh[idx_mid, tid] = 0.5 * (mx_p + mn_p)
                        aux_f32_sh[idx_mid, 16 + tid] = mx_p - mn_p
                if s_aligned:
                    T.copy(Bp[bx, cx * L + 64 : (cx + 1) * L, gx, nt * BN : (nt + 1) * BN], H_sh)
                else:
                    for l, n in T.Parallel(64, BN):
                        t1 = cx * L + 64 + l
                        H_sh[l, n] = T.if_then_else(t1 < S, Bp[bx, T.min(t1, S - 1), gx, nt * BN + n], T.Cast(ts, 0.0))
                T.sync_threads()
                T.tcgen05_gemm(C_sh, H_sh, cb1_tmem, transpose_B=True, clear_accum=(nt == 0), mbar=mbar_cb[0])
                if use_da_preload:
                    mid_l2 = aux_f32_sh[idx_mid, 0]
                    for l in T.Parallel(L):
                        arg_l = T.max(T.min(dA_all_sh[0, l] - mid_l2, 60.0), -60.0)
                        ep = T.exp2(arg_l)
                        en = T.exp2(-arg_l) * dt_all_sh[0, l]
                        aux_f32_sh[idx_epos, l] = (ep * aux_f32_sh[3, l]) if has_seg else ep
                        aux_f32_sh[idx_eneg, l] = (en * aux_f32_sh[3, l]) if has_seg else en
                T.mbarrier_wait_parity(mbar_cb[0], p_cb)
                p_cb = p_cb ^ 1
                T.sync_threads()

            if use_da_preload:
                for p, n in T.Parallel(BP, BN):
                    H_sh[p, n] = (
                        PrevStates[bx, hgx * hr, cx, p, n]
                        if state_matches_ts
                        else T.Cast(ts, PrevStates[bx, hgx * hr, cx, p, n])
                    )
                T.sync_threads()

                # Pass 1 fast path: 2-phase overlapped inter/intra tcgen05 loop across hr heads
                for r in T.serial(hr):
                    hx = hgx * hr + r
                    d_val = D[hx]
                    span_v = aux_f32_sh[idx_mid, 16 + r]
                    T.tcgen05_gemm(C_sh, H_sh, o_inter_tmem, transpose_B=True, clear_accum=True, mbar=mbar_inter[0])
                    if s_aligned:
                        for _wr in T.serial(T.if_then_else(r > 0, 1, 0)):
                            for l, p in T.Parallel(L, BP):
                                Y[bx, cx * L + l, T.max(hx - 1, 0), p] = X_sh[l, p]
                        for l, p in T.Parallel(L, BP):
                            x_reg[l, p] = X[bx, cx * L + l, hx, p]
                    else:
                        for l, p in T.Parallel(L, BP):
                            t = cx * L + l
                            x_reg[l, p] = T.if_then_else(t < S, X[bx, T.min(t, S - 1), hx, p], T.Cast(ts, 0.0))
                    for l in T.Parallel(L):
                        dh = T.exp2(T.min(dA_all_sh[r, l], exp_cap_log2))
                        aux_f32_sh[2, l] = (dh * aux_f32_sh[4, l]) if has_seg else dh
                    T.copy(cb0_tmem, o_inter_f)
                    T.copy(cb1_tmem, o_intra_f)
                    if span_v <= 110.0:
                        for i, j in T.Parallel(L, 64):
                            v0 = ((i >= j) & (aux_i32_sh[1, i] == aux_i32_sh[1, j])) if has_seg else (i >= j)
                            s0 = aux_f32_sh[idx_epos, i] * aux_f32_sh[idx_eneg, j]
                            o_inter_f[i, j] = T.if_then_else(v0, o_inter_f[i, j] * s0, 0.0)
                        for i, j in T.Parallel(L, 64):
                            j1 = 64 + j
                            v1 = ((i >= j1) & (aux_i32_sh[1, i] == aux_i32_sh[1, j1])) if has_seg else (i >= j1)
                            s1 = aux_f32_sh[idx_epos, i] * aux_f32_sh[idx_eneg, j1]
                            o_intra_f[i, j] = T.if_then_else(v1, o_intra_f[i, j] * s1, 0.0)
                    else:
                        for i, j in T.Parallel(L, 64):
                            v0 = ((i >= j) & (aux_i32_sh[1, i] == aux_i32_sh[1, j])) if has_seg else (i >= j)
                            s0 = T.exp2(T.min(dA_all_sh[r, i] - dA_all_sh[r, j], exp_cap_log2)) * dt_all_sh[r, j]
                            s0_m = (s0 * aux_f32_sh[3, i] * aux_f32_sh[3, j]) if has_seg else s0
                            o_inter_f[i, j] = T.if_then_else(v0, o_inter_f[i, j] * s0_m, 0.0)
                        for i, j in T.Parallel(L, 64):
                            j1 = 64 + j
                            v1 = ((i >= j1) & (aux_i32_sh[1, i] == aux_i32_sh[1, j1])) if has_seg else (i >= j1)
                            s1 = T.exp2(T.min(dA_all_sh[r, i] - dA_all_sh[r, j1], exp_cap_log2)) * dt_all_sh[r, j1]
                            s1_m = (s1 * aux_f32_sh[3, i] * aux_f32_sh[3, j1]) if has_seg else s1
                            o_intra_f[i, j] = T.if_then_else(v1, o_intra_f[i, j] * s1_m, 0.0)
                    for i, j in T.Parallel(L, 64):
                        CB_sh[i, j] = T.Cast(ts, o_inter_f[i, j])
                    for i, j in T.Parallel(L, 64):
                        CB_sh[i, 64 + j] = T.Cast(ts, o_intra_f[i, j])
                    T.mbarrier_wait_parity(mbar_inter[0], p_inter)
                    p_inter = p_inter ^ 1
                    T.sync_threads()

                    for l, p in T.Parallel(L, BP):
                        X_sh[l, p] = x_reg[l, p]
                    T.sync_threads()

                    T.tcgen05_gemm(CB_sh, X_sh, o_intra_tmem, clear_accum=True, mbar=mbar_intra[0])
                    T.copy(o_inter_tmem, o_inter_f)
                    for l, p in T.Parallel(L, BP):
                        o_inter_f[l, p] = o_inter_f[l, p] * aux_f32_sh[2, l] + d_val * T.Cast(accum, X_sh[l, p])
                    for _pf in T.serial(T.if_then_else(r + 1 < hr, 1, 0)):
                        next_hx = T.min(hx + 1, H - 1)
                        next_r = T.min(r + 1, hr - 1)
                        for p, n in T.Parallel(BP, BN):
                            H_sh[p, n] = (
                                PrevStates[bx, next_hx, cx, p, n]
                                if state_matches_ts
                                else T.Cast(ts, PrevStates[bx, next_hx, cx, p, n])
                            )
                        mid_l2 = aux_f32_sh[idx_mid, next_r]
                        for l in T.Parallel(L):
                            arg_l = T.max(T.min(dA_all_sh[next_r, l] - mid_l2, 60.0), -60.0)
                            ep = T.exp2(arg_l)
                            en = T.exp2(-arg_l) * dt_all_sh[next_r, l]
                            aux_f32_sh[idx_epos, l] = (ep * aux_f32_sh[3, l]) if has_seg else ep
                            aux_f32_sh[idx_eneg, l] = (en * aux_f32_sh[3, l]) if has_seg else en
                    T.mbarrier_wait_parity(mbar_intra[0], p_intra)
                    p_intra = p_intra ^ 1
                    T.sync_threads()

                    T.copy(o_intra_tmem, o_intra_f)
                    for l, p in T.Parallel(L, BP):
                        y_v = o_inter_f[l, p] + o_intra_f[l, p]
                        X_sh[l, p] = T.Cast(ts, (y_v * aux_f32_sh[3, l]) if has_seg else y_v)
                    T.sync_threads()
                    if not s_aligned:
                        for l, p in T.Parallel(L, BP):
                            t = cx * L + l
                            if t < S:
                                Y[bx, t, hx, p] = X_sh[l, p]
                        T.sync_threads()
                if s_aligned:
                    for l, p in T.Parallel(L, BP):
                        Y[bx, cx * L + l, hgx * hr + hr - 1, p] = X_sh[l, p]
            else:
                # General multi-tile (P > 64 or N > 128 or hr == 1) path
                for r in T.serial(hr):
                    hx = hgx * hr + r
                    d_val = D[hx]
                    for l in T.Parallel(L):
                        t = cx * L + l
                        da_log2 = dA_cumsum[bx, hx, cx, l] * log2e
                        aux_f32_sh[0, l] = da_log2
                        if not use_dt_preload:
                            cond_dt = ((t < S) & (aux_i32_sh[0, l] >= 0)) if has_seg else (t < S)
                            aux_f32_sh[1, l] = T.if_then_else(cond_dt, Dt[bx, T.min(t, S - 1), hx], 0.0)
                        dh = T.exp2(T.min(da_log2, exp_cap_log2))
                        aux_f32_sh[2, l] = (dh * aux_f32_sh[4, l]) if has_seg else dh
                    T.sync_threads()

                    if tid < 16:
                        mx_p = aux_f32_sh[0, tid * 8]
                        mn_p = mx_p
                        for k8 in T.unroll(7):
                            v_da = aux_f32_sh[0, tid * 8 + k8 + 1]
                            mx_p = T.max(mx_p, v_da)
                            mn_p = T.min(mn_p, v_da)
                        aux_f32_sh[idx_mid, tid] = mx_p
                        aux_f32_sh[idx_mid, 16 + tid] = mn_p
                    T.sync_threads()
                    mx_p = aux_f32_sh[idx_mid, 0]
                    mn_p = aux_f32_sh[idx_mid, 16]
                    for b16 in T.unroll(15):
                        mx_p = T.max(mx_p, aux_f32_sh[idx_mid, b16 + 1])
                        mn_p = T.min(mn_p, aux_f32_sh[idx_mid, 17 + b16])
                    mid_l2 = 0.5 * (mx_p + mn_p)
                    span_v = mx_p - mn_p

                    for l in T.Parallel(L):
                        arg_l = T.max(T.min(aux_f32_sh[0, l] - mid_l2, 60.0), -60.0)
                        dt_v = dt_all_sh[r, l] if use_dt_preload else aux_f32_sh[1, l]
                        ep = T.exp2(arg_l)
                        en = T.exp2(-arg_l) * dt_v
                        aux_f32_sh[idx_epos, l] = (ep * aux_f32_sh[3, l]) if has_seg else ep
                        aux_f32_sh[idx_eneg, l] = (en * aux_f32_sh[3, l]) if has_seg else en
                    T.sync_threads()
                    T.copy(cb0_tmem, o_inter_f)
                    T.copy(cb1_tmem, o_intra_f)
                    if span_v <= 110.0:
                        for i, j in T.Parallel(L, 64):
                            v0 = ((i >= j) & (aux_i32_sh[1, i] == aux_i32_sh[1, j])) if has_seg else (i >= j)
                            s0 = aux_f32_sh[idx_epos, i] * aux_f32_sh[idx_eneg, j]
                            o_inter_f[i, j] = T.if_then_else(v0, o_inter_f[i, j] * s0, 0.0)
                        for i, j in T.Parallel(L, 64):
                            j1 = 64 + j
                            v1 = ((i >= j1) & (aux_i32_sh[1, i] == aux_i32_sh[1, j1])) if has_seg else (i >= j1)
                            s1 = aux_f32_sh[idx_epos, i] * aux_f32_sh[idx_eneg, j1]
                            o_intra_f[i, j] = T.if_then_else(v1, o_intra_f[i, j] * s1, 0.0)
                    else:
                        for i, j in T.Parallel(L, 64):
                            v0 = ((i >= j) & (aux_i32_sh[1, i] == aux_i32_sh[1, j])) if has_seg else (i >= j)
                            dt_j0 = dt_all_sh[r, j] if use_dt_preload else aux_f32_sh[1, j]
                            s0 = T.exp2(T.min(aux_f32_sh[0, i] - aux_f32_sh[0, j], exp_cap_log2)) * dt_j0
                            s0_m = (s0 * aux_f32_sh[3, i] * aux_f32_sh[3, j]) if has_seg else s0
                            o_inter_f[i, j] = T.if_then_else(v0, o_inter_f[i, j] * s0_m, 0.0)
                        for i, j in T.Parallel(L, 64):
                            j1 = 64 + j
                            v1 = ((i >= j1) & (aux_i32_sh[1, i] == aux_i32_sh[1, j1])) if has_seg else (i >= j1)
                            dt_j1 = dt_all_sh[r, j1] if use_dt_preload else aux_f32_sh[1, j1]
                            s1 = T.exp2(T.min(aux_f32_sh[0, i] - aux_f32_sh[0, j1], exp_cap_log2)) * dt_j1
                            s1_m = (s1 * aux_f32_sh[3, i] * aux_f32_sh[3, j1]) if has_seg else s1
                            o_intra_f[i, j] = T.if_then_else(v1, o_intra_f[i, j] * s1_m, 0.0)
                    for i, j in T.Parallel(L, 64):
                        CB_sh[i, j] = T.Cast(ts, o_inter_f[i, j])
                    for i, j in T.Parallel(L, 64):
                        CB_sh[i, 64 + j] = T.Cast(ts, o_intra_f[i, j])
                    T.sync_threads()

                    for pt in T.serial(num_pt):
                        for l, p in T.Parallel(L, BP):
                            t = cx * L + l
                            x_v = X[bx, t if s_aligned else T.min(t, S - 1), hx, pt * BP + p]
                            X_sh[l, p] = x_v if s_aligned else T.if_then_else(t < S, x_v, T.Cast(ts, 0.0))
                        for nt in T.serial(num_nt):
                            if not preload_c:
                                for l, n in T.Parallel(L, BN):
                                    t = cx * L + l
                                    c_v = C[bx, t if s_aligned else T.min(t, S - 1), gx, nt * BN + n]
                                    C_sh[l, n] = c_v if s_aligned else T.if_then_else(t < S, c_v, T.Cast(ts, 0.0))
                            for p, n in T.Parallel(BP, BN):
                                H_sh[p, n] = (
                                    PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n]
                                    if state_matches_ts
                                    else T.Cast(ts, PrevStates[bx, hx, cx, pt * BP + p, nt * BN + n])
                                )
                            T.sync_threads()
                            T.tcgen05_gemm(
                                C_sh, H_sh, o_inter_tmem, transpose_B=True, clear_accum=(nt == 0), mbar=mbar_inter[0]
                            )
                            T.mbarrier_wait_parity(mbar_inter[0], p_inter)
                            p_inter = p_inter ^ 1
                            T.sync_threads()

                        T.tcgen05_gemm(CB_sh, X_sh, o_intra_tmem, clear_accum=True, mbar=mbar_intra[0])
                        T.copy(o_inter_tmem, o_inter_f)
                        for l, p in T.Parallel(L, BP):
                            o_inter_f[l, p] = o_inter_f[l, p] * aux_f32_sh[2, l] + d_val * T.Cast(accum, X_sh[l, p])
                        T.mbarrier_wait_parity(mbar_intra[0], p_intra)
                        p_intra = p_intra ^ 1
                        T.sync_threads()

                        T.copy(o_intra_tmem, o_intra_f)
                        for l, p in T.Parallel(L, BP):
                            y_v = o_inter_f[l, p] + o_intra_f[l, p]
                            X_sh[l, p] = T.Cast(ts, (y_v * aux_f32_sh[3, l]) if has_seg else y_v)
                        T.sync_threads()
                        for l, p in T.Parallel(L, BP):
                            t = cx * L + l
                            if s_aligned:
                                Y[bx, t, hx, pt * BP + p] = X_sh[l, p]
                            elif t < S:
                                Y[bx, t, hx, pt * BP + p] = X_sh[l, p]
                        T.sync_threads()

    return ssm2_chunk_output_sm100_tmem


def make_chunk_bwd_dh_out_sm100_tmem_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    dtype,
    state_dtype=None,
    has_seg: bool = False,
    threads: int = 256,
):
    """Build SM100 TMEM + ``tcgen05`` Backward Stage 1 (``dH_out = dY_scaled^T @ C``)."""
    ts = _dtype_str(dtype)
    accum = "float32"
    st_ts = accum if state_dtype is None else _dtype_str(state_dtype)
    has_seg = bool(has_seg)
    B, S, H, G, P, N_ = int(batch), int(seq_len), int(num_heads), int(n_groups), int(head_dim), int(ssm_state_size)
    L, eff_threads = int(chunk_size), int(threads)
    _validate_sm100_tmem_ssm2_args(
        ts=ts,
        chunk_size=L,
        head_dim=P,
        ssm_state_size=N_,
        threads=eff_threads,
        kernel_name="ssm2_chunk_bwd_dh_out_sm100_tmem",
    )

    NC, hr, num_hg, sub_per_group = _sm100_head_group_schedule(B, S, H, G, L)
    transpose_out, BP, BN, TMEM_M, TMEM_N = _sm100_state_tmem_tiles(P, N_)
    num_pt, num_nt = P // BP, N_ // BN
    s_aligned = (S % L) == 0
    preload_c = (hr > 1) and (num_nt == 1)
    pipe_dh_store = preload_c and transpose_out and (num_pt == 1)
    use_decay_preload = pipe_dh_store and (hr in (2, 4, 8))
    seg_shape = (B, S) if has_seg else (1,)
    log2e, exp_cap = _LOG2E, _EXP_CLAMP_MAX

    @T.prim_func
    def ssm2_chunk_bwd_dh_out_sm100_tmem(
        dY: T.Tensor((B, S, H, P), ts),
        C: T.Tensor((B, S, G, N_), ts),
        dA_cumsum: T.Tensor((B, H, NC, L), accum),
        SegIds: T.Tensor(seg_shape, "int32"),
        dH_out: T.Tensor((B, H, NC, P, N_), st_ts),
    ):
        with T.Kernel(NC, num_hg, B, threads=eff_threads) as (cx, hgx, bx):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            gx = hgx // sub_per_group

            # 2D tcgen05 SMEM tiles FIRST (all exact 1024B multiples)
            C_sh = T.alloc_shared((L, BN), ts)
            dY_sc_sh = T.alloc_shared((L, BP), ts)
            if transpose_out:
                dH_out_sh = T.alloc_shared((BP, BN), st_ts)

            # Aux SMEM LAST (exact 1024B multiples; <= 70 KiB -> 3 CTAs/SM): [0]=decay_h, [1]=first_run_f
            aux_f32_sh = T.alloc_shared((2, L), accum)
            if has_seg:
                aux_i32_sh = T.alloc_shared((2, L), "int32")
            if use_decay_preload:
                decay_all_sh = T.alloc_shared((hr, L), accum)

            dh_tmem = T.alloc_tmem((TMEM_M, TMEM_N), accum)
            dh_local = T.alloc_fragment((TMEM_M, TMEM_N), accum)
            if s_aligned or pipe_dh_store:
                dy_reg = T.alloc_fragment((L, BP), ts)
            mbar_dh = T.alloc_barrier(1)
            p_dh = T.alloc_var("int32")
            p_dh = 0

            _head_ref = T.alloc_fragment((1,), accum)
            _group_ref = T.alloc_fragment((1,), accum)
            _head_ref[0] = H
            _group_ref[0] = G

            if has_seg:
                cur_seg = T.alloc_var("int32")
                prev_seg = T.alloc_var("int32")
                cur_run = T.alloc_var("int32")
                chunk_seen = T.alloc_var("int32")
                for l in T.Parallel(L):
                    t = cx * L + l
                    aux_i32_sh[0, l] = T.if_then_else(t < S, T.Cast("int32", SegIds[bx, T.min(t, S - 1)]), -1)
            if preload_c:
                if s_aligned:
                    T.copy(C[bx, cx * L : (cx + 1) * L, gx, 0:BN], C_sh)
                else:
                    for l, n in T.Parallel(L, BN):
                        t = cx * L + l
                        C_sh[l, n] = T.if_then_else(t < S, C[bx, T.min(t, S - 1), gx, n], T.Cast(ts, 0.0))
            if has_seg:
                T.sync_threads()
                if tid == 0:
                    cur_run = 0
                    chunk_seen = 0
                    prev_seg = -1
                    for l in T.serial(L):
                        cur_seg = aux_i32_sh[0, l]
                        if cur_seg >= 0:
                            if (chunk_seen != 0) & (cur_seg != prev_seg):
                                cur_run = cur_run + 1
                            chunk_seen = 1
                            prev_seg = cur_seg
                            aux_f32_sh[1, l] = T.if_then_else(cur_run == 0, 1.0, 0.0)
                        else:
                            prev_seg = -1
                            aux_f32_sh[1, l] = 0.0
                T.sync_threads()

            if pipe_dh_store:
                if use_decay_preload:
                    for r_i, l in T.Parallel(hr, L):
                        dec = T.exp2(T.min(dA_cumsum[bx, hgx * hr + r_i, cx, l], exp_cap) * log2e)
                        decay_all_sh[r_i, l] = (dec * aux_f32_sh[1, l]) if has_seg else dec
                else:
                    for l in T.Parallel(L):
                        dec = T.exp2(T.min(dA_cumsum[bx, hgx * hr, cx, l], exp_cap) * log2e)
                        aux_f32_sh[0, l] = (dec * aux_f32_sh[1, l]) if has_seg else dec
                for l, p in T.Parallel(L, BP):
                    t = cx * L + l
                    dy_v = dY[bx, t if s_aligned else T.min(t, S - 1), hgx * hr, p]
                    dy_reg[l, p] = dy_v if s_aligned else T.if_then_else(t < S, dy_v, T.Cast(ts, 0.0))
                T.sync_threads()
                for l, p in T.Parallel(L, BP):
                    dec0 = decay_all_sh[0, l] if use_decay_preload else aux_f32_sh[0, l]
                    dY_sc_sh[l, p] = T.Cast(ts, T.Cast(accum, dy_reg[l, p]) * dec0)
                T.sync_threads()

                for r in T.serial(hr):
                    hx = hgx * hr + r
                    T.tcgen05_gemm(C_sh, dY_sc_sh, dh_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh[0])
                    for _wr in T.serial(T.if_then_else(r > 0, 1, 0)):
                        for p, n in T.Parallel(BP, BN):
                            dH_out[bx, T.max(hx - 1, 0), cx, p, n] = dH_out_sh[p, n]
                    for _nx in T.serial(T.if_then_else(r + 1 < hr, 1, 0)):
                        nx_h = T.min(hx + 1, H - 1)
                        if not use_decay_preload:
                            for l in T.Parallel(L):
                                dec = T.exp2(T.min(dA_cumsum[bx, nx_h, cx, l], exp_cap) * log2e)
                                aux_f32_sh[0, l] = (dec * aux_f32_sh[1, l]) if has_seg else dec
                        for l, p in T.Parallel(L, BP):
                            t = cx * L + l
                            dy_v = dY[bx, t if s_aligned else T.min(t, S - 1), nx_h, p]
                            dy_reg[l, p] = dy_v if s_aligned else T.if_then_else(t < S, dy_v, T.Cast(ts, 0.0))
                    T.mbarrier_wait_parity(mbar_dh[0], p_dh)
                    p_dh = p_dh ^ 1
                    T.sync_threads()

                    T.copy(dh_tmem, dh_local)
                    for n, p in T.Parallel(BN, BP):
                        dH_out_sh[p, n] = T.Cast(st_ts, dh_local[n, p])
                    for _nx2 in T.serial(T.if_then_else(r + 1 < hr, 1, 0)):
                        nx_r = T.min(r + 1, hr - 1)
                        for l, p in T.Parallel(L, BP):
                            dec_n = decay_all_sh[nx_r, l] if use_decay_preload else aux_f32_sh[0, l]
                            dY_sc_sh[l, p] = T.Cast(ts, T.Cast(accum, dy_reg[l, p]) * dec_n)
                    T.sync_threads()

                for p, n in T.Parallel(BP, BN):
                    dH_out[bx, hgx * hr + hr - 1, cx, p, n] = dH_out_sh[p, n]
            else:
                if preload_c and (not has_seg):
                    T.sync_threads()
                for r in T.serial(hr):
                    hx = hgx * hr + r
                    for l in T.Parallel(L):
                        dec = T.exp2(T.min(dA_cumsum[bx, hx, cx, l], exp_cap) * log2e)
                        aux_f32_sh[0, l] = (dec * aux_f32_sh[1, l]) if has_seg else dec
                    T.sync_threads()

                    for pt in T.serial(num_pt):
                        if s_aligned:
                            for l, p in T.Parallel(L, BP):
                                dy_reg[l, p] = dY[bx, cx * L + l, hx, pt * BP + p]
                            for l, p in T.Parallel(L, BP):
                                dY_sc_sh[l, p] = T.Cast(ts, T.Cast(accum, dy_reg[l, p]) * aux_f32_sh[0, l])
                        else:
                            for l, p in T.Parallel(L, BP):
                                t = cx * L + l
                                dy_sc = T.Cast(
                                    ts, T.Cast(accum, dY[bx, T.min(t, S - 1), hx, pt * BP + p]) * aux_f32_sh[0, l]
                                )
                                dY_sc_sh[l, p] = T.if_then_else(t < S, dy_sc, T.Cast(ts, 0.0))
                        T.sync_threads()

                        for nt in T.serial(num_nt):
                            if not preload_c:
                                for l, n in T.Parallel(L, BN):
                                    t = cx * L + l
                                    c_v = C[bx, t if s_aligned else T.min(t, S - 1), gx, nt * BN + n]
                                    C_sh[l, n] = c_v if s_aligned else T.if_then_else(t < S, c_v, T.Cast(ts, 0.0))
                                T.sync_threads()

                            if transpose_out:
                                T.tcgen05_gemm(
                                    C_sh, dY_sc_sh, dh_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh[0]
                                )
                            else:
                                T.tcgen05_gemm(
                                    dY_sc_sh, C_sh, dh_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh[0]
                                )
                            T.mbarrier_wait_parity(mbar_dh[0], p_dh)
                            p_dh = p_dh ^ 1
                            T.copy(dh_tmem, dh_local)
                            if transpose_out:
                                for n, p in T.Parallel(BN, BP):
                                    dH_out_sh[p, n] = T.Cast(st_ts, dh_local[n, p])
                                T.sync_threads()
                                for p, n in T.Parallel(BP, BN):
                                    dH_out[bx, hx, cx, pt * BP + p, nt * BN + n] = dH_out_sh[p, n]
                            else:
                                for p, n in T.Parallel(BP, BN):
                                    dH_out[bx, hx, cx, pt * BP + p, nt * BN + n] = T.Cast(st_ts, dh_local[p, n])
                            T.sync_threads()

    return ssm2_chunk_bwd_dh_out_sm100_tmem


def make_chunk_bwd_stage3_fused_sm100_tmem_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    ssm_state_size: int,
    chunk_size: int,
    dtype,
    bc_out_dtype=None,
    state_dtype=None,
    has_seg: bool = False,
    threads: int = 256,
):
    """Build zero-scratch, zero-spill fused SM100 TMEM + ``tcgen05`` Backward Stage 3.

    Computes ``(dX, dBp_g, dC_g, dDt, dA_bhc, dD_bhc)`` in a single native-BSHP
    kernel for ``P == 64, N == 128, L == 128`` with persistent ``dC_tmem`` +
    ``dB_tmem`` (512 TMEM cols), 128 peak live fragment regs (zero spills),
    3-burst concurrent ``tcgen05`` GEMMs, and 1024B-aligned SMEM.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    ts_bc = accum if bc_out_dtype is None else _dtype_str(bc_out_dtype)
    st_ts = accum if state_dtype is None else _dtype_str(state_dtype)
    state_matches_ts = st_ts == ts
    bc_matches_ts = ts_bc == ts
    has_seg = bool(has_seg)
    B, S, H, G, P, N_ = int(batch), int(seq_len), int(num_heads), int(n_groups), int(head_dim), int(ssm_state_size)
    L, eff_threads = int(chunk_size), int(threads)
    _validate_sm100_tmem_ssm2_args(
        ts=ts,
        chunk_size=L,
        head_dim=P,
        ssm_state_size=N_,
        threads=eff_threads,
        kernel_name="ssm2_chunk_bwd_stage3_fused_sm100_tmem",
    )
    if P != 64 or N_ != 128 or eff_threads != 256:
        raise ValueError(
            "ssm2_chunk_bwd_stage3_fused_sm100_tmem requires P=64, N=128, threads=256, "
            f"got P={P}, N={N_}, threads={eff_threads}."
        )

    NC = math.ceil(S / L)
    repeat = H // G
    s_aligned = (S % L) == 0
    use_dt_preload = repeat in (2, 4, 8)
    use_da_preload = use_dt_preload and bc_matches_ts
    aux_f32_rows = 18 if has_seg else 14
    seg_shape = (B, S) if has_seg else (1,)
    log2e = _LOG2E
    exp_cap_log2 = _EXP_CLAMP_MAX * _LOG2E
    t_per_row, cols_per_t = 4, 32

    @T.prim_func
    def ssm2_chunk_bwd_stage3_fused_sm100_tmem(
        X: T.Tensor((B, S, H, P), ts),
        A: T.Tensor((H,), accum),
        Bp: T.Tensor((B, S, G, N_), ts),
        C: T.Tensor((B, S, G, N_), ts),
        D: T.Tensor((H,), accum),
        Dt: T.Tensor((B, S, H), accum),
        dA_cumsum: T.Tensor((B, H, NC, L), accum),
        PrevStates: T.Tensor((B, H, NC, P, N_), st_ts),
        dY: T.Tensor((B, S, H, P), ts),
        dZ: T.Tensor((B, H, NC, P, N_), st_ts),
        SegIds: T.Tensor(seg_shape, "int32"),
        dX: T.Tensor((B, S, H, P), ts),
        dBp_g: T.Tensor((B, S, G, N_), ts_bc),
        dC_g: T.Tensor((B, S, G, N_), ts_bc),
        dDt: T.Tensor((B, S, H), accum),
        dA_bhc: T.Tensor((B, H, NC), accum),
        dD_bhc: T.Tensor((B, H, NC), accum),
    ):
        with T.Kernel(NC, G, B, threads=eff_threads) as (cx, gx, bx):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            p_idx = tid // t_per_row
            n_base = (tid % t_per_row) * cols_per_t
            row_d = tid // 2
            half_d = tid % 2

            # 2D tcgen05 SMEM operands FIRST (all exact 1024B multiples; 192 KiB)
            C_sh = T.alloc_shared((L, 128), ts)
            B_sh = T.alloc_shared((L, 128), ts)
            W_intra_sh = T.alloc_shared((L, L), ts)
            dY_sh = T.alloc_shared((L, 64), ts)
            X_sh = T.alloc_shared((L, 64), ts)
            H_sh = T.alloc_shared((64, 128), ts)
            dZ_sh = T.alloc_shared((64, 128), ts)
            CB_raw_sh = T.alloc_shared((L, L), ts)
            if not bc_matches_ts:
                bc_f32_sh = T.alloc_shared((16, 128), accum)

            # Non-tcgen05 SMEM LAST (all exact 1024B multiples; <= 215 KiB <= 227 KiB)
            if use_dt_preload:
                dt_all_sh = T.alloc_shared((repeat, L), accum)
            if use_da_preload:
                dA_all_sh = T.alloc_shared((repeat, L), accum)
            # aux_f32_sh: [0]=da_log2->ds, [1]=dt, [2]=decay_h, [3]=decay_t->loc_run,
            # [4]=e_pos->ddt_inter, [5]=e_neg->ddt_intra, [6]=red_scratch, [7]=dD_lo->ds2a,
            # [8]=dD_hi, [9]=dD_row, [10]=ds_dot_lo, [11]=ds_dot_hi, [12]=ds1, [13]=da_stats,
            # seg-only: [14]=valid_f, [15]=first_run_f, [16]=last_run_f, [17]=pad
            aux_f32_sh = T.alloc_shared((aux_f32_rows, L), accum)
            if has_seg:
                aux_i32_sh = T.alloc_shared((4, L), "int32")  # [0]=seg, [1]=run_id, [2,0]=last_run

            # 512-col Blackwell TMEM (persistent dC_tmem + dB_tmem + work_tmem + v_tmem + u_tmem)
            dC_tmem = T.alloc_tmem((L, 128), accum)
            dB_tmem = T.alloc_tmem((L, 128), accum)
            work_tmem = T.alloc_tmem((L, 128), accum)
            v_tmem = T.alloc_tmem((L, 64), accum)
            u_tmem = T.alloc_tmem((L, 64), accum)

            mbar_cb = T.alloc_barrier(1)
            mbar_dyx = T.alloc_barrier(1)
            mbar_u = T.alloc_barrier(1)
            mbar_o = T.alloc_barrier(1)
            mbar_v = T.alloc_barrier(1)
            mbar_dc = T.alloc_barrier(1)
            mbar_db = T.alloc_barrier(1)
            mbar_dc_intra = T.alloc_barrier(1)
            mbar_db_intra = T.alloc_barrier(1)
            p_cb = T.alloc_var("int32")
            p_cb = 0
            p_dyx = T.alloc_var("int32")
            p_dyx = 0
            p_u = T.alloc_var("int32")
            p_u = 0
            p_o = T.alloc_var("int32")
            p_o = 0
            p_v = T.alloc_var("int32")
            p_v = 0
            p_dc = T.alloc_var("int32")
            p_dc = 0
            p_db = T.alloc_var("int32")
            p_db = 0
            p_dc_intra = T.alloc_var("int32")
            p_dc_intra = 0
            p_db_intra = T.alloc_var("int32")
            p_db_intra = 0

            # Register fragments (peak live 128 regs/thr -> zero spills)
            dCB_acc_f = T.alloc_fragment((L, L), accum)
            mat128_f = T.alloc_fragment((L, 128), accum)
            tile64_a = T.alloc_fragment((L, 64), accum)
            tile64_b = T.alloc_fragment((L, 64), accum)
            row128_f = T.alloc_fragment((L,), accum)
            _head_ref = T.alloc_fragment((1,), accum)
            _head_ref[0] = H

            a_val = T.alloc_var("float32")
            d_val = T.alloc_var("float32")
            dA_end = T.alloc_var("float32")
            mx_p = T.alloc_var("float32")
            mn_p = T.alloc_var("float32")
            v_da = T.alloc_var("float32")
            mid_l2 = T.alloc_var("float32")
            span_v = T.alloc_var("float32")
            dd_acc = T.alloc_var("float32")
            ds_dot_acc = T.alloc_var("float32")
            ds_p = T.alloc_var("float32")
            z_p = T.alloc_var("float32")
            d_p = T.alloc_var("float32")
            loc_run = T.alloc_var("float32")
            dt_blk_s = T.alloc_var("float32")
            da_blk_l = T.alloc_var("float32")
            z_sum = T.alloc_var("float32")
            dD_total = T.alloc_var("float32")
            dS_total = T.alloc_var("float32")
            dS_scaled = T.alloc_var("float32")
            carry_da = T.alloc_var("float32")
            blk_s = T.alloc_var("float32")
            dA_chunk = T.alloc_var("float32")
            if has_seg:
                run_da = T.alloc_var("float32")
                cur_seg = T.alloc_var("int32")
                prev_seg = T.alloc_var("int32")
                cur_run = T.alloc_var("int32")
                chunk_seen = T.alloc_var("int32")
                last_run_v = T.alloc_var("int32")
                prev_rid = T.alloc_var("int32")
                cur_rid = T.alloc_var("int32")
                do_fast = T.alloc_var("int32")
                do_fast = 1
            else:
                do_fast = 1

            # Pass 0: resident C_sh/B_sh (+ SegIds if has_seg) + clear dCB_acc_f
            if has_seg:
                for l in T.Parallel(L):
                    t = cx * L + l
                    aux_i32_sh[0, l] = T.if_then_else(t < S, T.Cast("int32", SegIds[bx, T.min(t, S - 1)]), -1)
            if s_aligned:
                T.copy(C[bx, cx * L : (cx + 1) * L, gx, 0:128], C_sh)
                T.copy(Bp[bx, cx * L : (cx + 1) * L, gx, 0:128], B_sh)
            else:
                for l, n in T.Parallel(L, 128):
                    t = cx * L + l
                    C_sh[l, n] = T.if_then_else(t < S, C[bx, T.min(t, S - 1), gx, n], T.Cast(ts, 0.0))
                    B_sh[l, n] = T.if_then_else(t < S, Bp[bx, T.min(t, S - 1), gx, n], T.Cast(ts, 0.0))
            T.clear(dCB_acc_f)
            T.sync_threads()

            if has_seg:
                if tid == 0:
                    cur_run = 0
                    chunk_seen = 0
                    prev_seg = -1
                    for l in T.serial(L):
                        cur_seg = aux_i32_sh[0, l]
                        if cur_seg >= 0:
                            if (chunk_seen != 0) & (cur_seg != prev_seg):
                                cur_run = cur_run + 1
                            chunk_seen = 1
                            prev_seg = cur_seg
                            aux_f32_sh[14, l] = 1.0
                            aux_f32_sh[15, l] = T.if_then_else(cur_run == 0, 1.0, 0.0)
                        else:
                            prev_seg = -1
                            aux_f32_sh[14, l] = 0.0
                            aux_f32_sh[15, l] = 0.0
                        aux_i32_sh[1, l] = cur_run
                    aux_i32_sh[2, 0] = cur_run
                T.sync_threads()
                last_run_v = aux_i32_sh[2, 0]
                for l in T.Parallel(L):
                    aux_f32_sh[16, l] = T.if_then_else(aux_i32_sh[1, l] == last_run_v, aux_f32_sh[14, l], 0.0)
                if use_dt_preload:
                    for l, r_i in T.Parallel(L, repeat):
                        t = cx * L + l
                        dt_all_sh[r_i, l] = T.if_then_else(
                            (t < S) & (aux_i32_sh[0, l] >= 0), Dt[bx, T.min(t, S - 1), gx * repeat + r_i], 0.0
                        )
                T.sync_threads()

            # Pass 0 GEMM: 1x 128x128x128 CB_raw -> work_tmem overlapped with preloads + head-0 loads
            for _p0 in T.serial(1):
                T.tcgen05_gemm(C_sh, B_sh, work_tmem, transpose_B=True, clear_accum=True, mbar=mbar_cb[0])
                if (not has_seg) and use_dt_preload:
                    for l, r_i in T.Parallel(L, repeat):
                        t = cx * L + l
                        dt_all_sh[r_i, l] = T.if_then_else(t < S, Dt[bx, T.min(t, S - 1), gx * repeat + r_i], 0.0)
                if use_da_preload:
                    for r_i, l in T.Parallel(repeat, L):
                        dA_all_sh[r_i, l] = dA_cumsum[bx, gx * repeat + r_i, cx, l] * log2e
                for l, p in T.Parallel(L, 64):
                    t = cx * L + l
                    ts_i = t if s_aligned else T.min(t, S - 1)
                    if s_aligned and (not has_seg):
                        dY_sh[l, p] = dY[bx, ts_i, gx * repeat, p]
                        X_sh[l, p] = X[bx, ts_i, gx * repeat, p]
                    else:
                        dy_r = dY[bx, ts_i, gx * repeat, p]
                        x_r = X[bx, ts_i, gx * repeat, p]
                        dy_m = T.Cast(ts, T.Cast(accum, dy_r) * aux_f32_sh[14, l]) if has_seg else dy_r
                        x_m = T.Cast(ts, T.Cast(accum, x_r) * aux_f32_sh[14, l]) if has_seg else x_r
                        dY_sh[l, p] = dy_m if s_aligned else T.if_then_else(t < S, dy_m, T.Cast(ts, 0.0))
                        X_sh[l, p] = x_m if s_aligned else T.if_then_else(t < S, x_m, T.Cast(ts, 0.0))
                for p, n in T.Parallel(64, 128):
                    H_sh[p, n] = (
                        PrevStates[bx, gx * repeat, cx, p, n]
                        if state_matches_ts
                        else T.Cast(ts, PrevStates[bx, gx * repeat, cx, p, n])
                    )
                    dZ_sh[p, n] = (
                        dZ[bx, gx * repeat, cx, p, n] if state_matches_ts else T.Cast(ts, dZ[bx, gx * repeat, cx, p, n])
                    )
                T.mbarrier_wait_parity(mbar_cb[0], p_cb)
                p_cb = p_cb ^ 1
                T.sync_threads()

            T.copy(work_tmem, mat128_f)
            for i, j in T.Parallel(L, L):
                CB_raw_sh[i, j] = T.Cast(ts, mat128_f[i, j])
            if use_da_preload:
                if tid < repeat * 16:
                    r_m = tid // 16
                    b_m = tid % 16
                    mx_p = dA_all_sh[r_m, b_m * 8]
                    mn_p = mx_p
                    for k8 in T.unroll(7):
                        v_da = dA_all_sh[r_m, b_m * 8 + k8 + 1]
                        mx_p = T.max(mx_p, v_da)
                        mn_p = T.min(mn_p, v_da)
                    aux_f32_sh[6, tid] = mx_p
                    aux_f32_sh[7, tid] = mn_p
                T.sync_threads()
                if tid < repeat:
                    mx_p = aux_f32_sh[6, tid * 16]
                    mn_p = aux_f32_sh[7, tid * 16]
                    for b16 in T.unroll(15):
                        mx_p = T.max(mx_p, aux_f32_sh[6, tid * 16 + b16 + 1])
                        mn_p = T.min(mn_p, aux_f32_sh[7, tid * 16 + b16 + 1])
                    aux_f32_sh[13, tid] = 0.5 * (mx_p + mn_p)
                    aux_f32_sh[13, 64 + tid] = mx_p - mn_p
            T.sync_threads()

            # Per-head fused Stage-3 loop (3 concurrent tcgen05 GEMM bursts/head, zero SMEM RMW)
            for r in T.serial(repeat):
                hx = gx * repeat + r
                a_val = A[hx]
                d_val = D[hx]
                dA_end = dA_all_sh[r, L - 1] if use_da_preload else dA_cumsum[bx, hx, cx, L - 1] * log2e

                # Burst 1: 3 concurrent GEMMs (dYX + U_inter + O_inter) overlapped with decay/dD/H*dZ
                T.tcgen05_gemm(dY_sh, X_sh, work_tmem, transpose_B=True, clear_accum=True, mbar=mbar_dyx[0])
                T.tcgen05_gemm(B_sh, dZ_sh, u_tmem, transpose_B=True, clear_accum=True, mbar=mbar_u[0])
                T.tcgen05_gemm(C_sh, H_sh, v_tmem, transpose_B=True, clear_accum=True, mbar=mbar_o[0])
                if use_da_preload:
                    mid_l2 = aux_f32_sh[13, r]
                    span_v = aux_f32_sh[13, 64 + r]
                    for l in T.Parallel(L):
                        da_l = dA_all_sh[r, l]
                        arg_l = T.max(T.min(da_l - mid_l2, 60.0), -60.0)
                        dh = T.exp2(T.min(da_l, exp_cap_log2))
                        dt_e = T.exp2(T.min(dA_end - da_l, exp_cap_log2))
                        ep = T.exp2(arg_l)
                        en = T.exp2(-arg_l)
                        aux_f32_sh[2, l] = (dh * aux_f32_sh[15, l]) if has_seg else dh
                        aux_f32_sh[3, l] = (dt_e * aux_f32_sh[16, l]) if has_seg else dt_e
                        aux_f32_sh[4, l] = (ep * aux_f32_sh[14, l]) if has_seg else ep
                        aux_f32_sh[5, l] = (en * aux_f32_sh[14, l]) if has_seg else en
                else:
                    for l in T.Parallel(L):
                        t = cx * L + l
                        da_l = dA_cumsum[bx, hx, cx, l] * log2e
                        aux_f32_sh[0, l] = da_l
                        if not use_dt_preload:
                            cond_dt = ((t < S) & (aux_i32_sh[0, l] >= 0)) if has_seg else (t < S)
                            aux_f32_sh[1, l] = T.if_then_else(cond_dt, Dt[bx, T.min(t, S - 1), hx], 0.0)
                        dh = T.exp2(T.min(da_l, exp_cap_log2))
                        dt_e = T.exp2(T.min(dA_end - da_l, exp_cap_log2))
                        aux_f32_sh[2, l] = (dh * aux_f32_sh[15, l]) if has_seg else dh
                        aux_f32_sh[3, l] = (dt_e * aux_f32_sh[16, l]) if has_seg else dt_e
                dd_acc = 0.0
                for k32 in T.serial(32):
                    dd_acc = dd_acc + T.Cast(accum, dY_sh[row_d, half_d * 32 + k32]) * T.Cast(
                        accum, X_sh[row_d, half_d * 32 + k32]
                    )
                aux_f32_sh[7 + half_d, row_d] = dd_acc
                ds_dot_acc = 0.0
                for k_i in T.serial(cols_per_t):
                    ds_dot_acc = ds_dot_acc + T.Cast(accum, H_sh[p_idx, n_base + k_i]) * T.Cast(
                        accum, dZ_sh[p_idx, n_base + k_i]
                    )
                T.mbarrier_wait_parity(mbar_dyx[0], p_dyx)
                p_dyx = p_dyx ^ 1
                T.mbarrier_wait_parity(mbar_u[0], p_u)
                p_u = p_u ^ 1
                T.mbarrier_wait_parity(mbar_o[0], p_o)
                p_o = p_o ^ 1
                T.sync_threads()

                if not use_da_preload:
                    if tid < 16:
                        mx_p = aux_f32_sh[0, tid * 8]
                        mn_p = mx_p
                        for k8 in T.unroll(7):
                            v_da = aux_f32_sh[0, tid * 8 + k8 + 1]
                            mx_p = T.max(mx_p, v_da)
                            mn_p = T.min(mn_p, v_da)
                        aux_f32_sh[6, tid] = mx_p
                        aux_f32_sh[6, 16 + tid] = mn_p
                    T.sync_threads()
                    mx_p = aux_f32_sh[6, 0]
                    mn_p = aux_f32_sh[6, 16]
                    for b16 in T.unroll(15):
                        mx_p = T.max(mx_p, aux_f32_sh[6, b16 + 1])
                        mn_p = T.min(mn_p, aux_f32_sh[6, 17 + b16])
                    mid_l2 = 0.5 * (mx_p + mn_p)
                    span_v = mx_p - mn_p
                    for l in T.Parallel(L):
                        arg_l = T.max(T.min(aux_f32_sh[0, l] - mid_l2, 60.0), -60.0)
                        ep = T.exp2(arg_l)
                        en = T.exp2(-arg_l)
                        aux_f32_sh[4, l] = (ep * aux_f32_sh[14, l]) if has_seg else ep
                        aux_f32_sh[5, l] = (en * aux_f32_sh[14, l]) if has_seg else en
                    T.sync_threads()

                # Step 2: 64-col ds1 from O_inter (v_tmem) + dD_row + CB_raw_sh -> W_intra_sh
                for l in T.Parallel(L):
                    aux_f32_sh[9, l] = aux_f32_sh[7, l] + aux_f32_sh[8, l]
                T.copy(v_tmem, tile64_a)
                for l, p in T.Parallel(L, 64):
                    tile64_a[l, p] = tile64_a[l, p] * T.Cast(accum, dY_sh[l, p]) * aux_f32_sh[2, l]
                T.reduce_sum(tile64_a, row128_f, dim=1, clear=True)
                for l in T.Parallel(L):
                    aux_f32_sh[12, l] = row128_f[l]

                # The causal and segment predicates vary within each shared-memory
                # vector. Keep these four loops scalar per thread: TileLang 0.1.9's
                # ThreadSync cannot conjoin a bool vector with the scalar span guard.
                # Its loop annotation must be a TIR IntImm, not a Python integer.
                if span_v <= 110.0:
                    for i, j in T.Parallel(L, L, coalesced_width=T.int32(1)):
                        dec = aux_f32_sh[4, i] * aux_f32_sh[5, j]
                        if has_seg:
                            dec = T.if_then_else(aux_i32_sh[1, i] == aux_i32_sh[1, j], dec, 0.0)
                        W_intra_sh[i, j] = T.Cast(ts, T.if_then_else(i >= j, T.Cast(accum, CB_raw_sh[i, j]) * dec, 0.0))
                else:
                    for i, j in T.Parallel(L, L, coalesced_width=T.int32(1)):
                        da_i = dA_all_sh[r, i] if use_da_preload else aux_f32_sh[0, i]
                        da_j = dA_all_sh[r, j] if use_da_preload else aux_f32_sh[0, j]
                        dec = T.exp2(T.min(da_i - da_j, exp_cap_log2))
                        if has_seg:
                            dec = T.if_then_else(
                                aux_i32_sh[1, i] == aux_i32_sh[1, j], dec * aux_f32_sh[14, i] * aux_f32_sh[14, j], 0.0
                            )
                        W_intra_sh[i, j] = T.Cast(ts, T.if_then_else(i >= j, T.Cast(accum, CB_raw_sh[i, j]) * dec, 0.0))
                T.sync_threads()

                # Burst 2: V_intra overlapped with dYX drain + register dCB_acc_f + ds2a reduce
                T.tcgen05_gemm(W_intra_sh, dY_sh, v_tmem, transpose_A=True, clear_accum=True, mbar=mbar_v[0])
                T.copy(work_tmem, mat128_f)
                if span_v <= 110.0:
                    for i, j in T.Parallel(L, L, coalesced_width=T.int32(1)):
                        dt_j = dt_all_sh[r, j] if use_dt_preload else aux_f32_sh[1, j]
                        dyx_dt = mat128_f[i, j] * dt_j
                        dec = aux_f32_sh[4, i] * aux_f32_sh[5, j]
                        if has_seg:
                            dec = T.if_then_else(aux_i32_sh[1, i] == aux_i32_sh[1, j], dec, 0.0)
                        dCB_acc_f[i, j] = dCB_acc_f[i, j] + T.if_then_else(i >= j, dyx_dt * dec, 0.0)
                        mat128_f[i, j] = dyx_dt * T.Cast(accum, W_intra_sh[i, j])
                else:
                    for i, j in T.Parallel(L, L, coalesced_width=T.int32(1)):
                        dt_j = dt_all_sh[r, j] if use_dt_preload else aux_f32_sh[1, j]
                        dyx_dt = mat128_f[i, j] * dt_j
                        da_i = dA_all_sh[r, i] if use_da_preload else aux_f32_sh[0, i]
                        da_j = dA_all_sh[r, j] if use_da_preload else aux_f32_sh[0, j]
                        dec = T.exp2(T.min(da_i - da_j, exp_cap_log2))
                        if has_seg:
                            dec = T.if_then_else(
                                aux_i32_sh[1, i] == aux_i32_sh[1, j], dec * aux_f32_sh[14, i] * aux_f32_sh[14, j], 0.0
                            )
                        dCB_acc_f[i, j] = dCB_acc_f[i, j] + T.if_then_else(i >= j, dyx_dt * dec, 0.0)
                        mat128_f[i, j] = dyx_dt * T.Cast(accum, W_intra_sh[i, j])
                T.reduce_sum(mat128_f, row128_f, dim=1, clear=True)
                for l in T.Parallel(L):
                    aux_f32_sh[7, l] = row128_f[l]
                T.mbarrier_wait_parity(mbar_v[0], p_v)
                p_v = p_v ^ 1
                T.sync_threads()

                # Step 3: fused u/v drain -> exact FP32 dX + ddt_inter/intra + 2-pass X_sc/dY_sc
                T.copy(u_tmem, tile64_a)
                T.copy(v_tmem, tile64_b)
                for l, p in T.Parallel(L, 64):
                    dt_l = dt_all_sh[r, l] if use_dt_preload else aux_f32_sh[1, l]
                    u_v = tile64_a[l, p] * aux_f32_sh[3, l]
                    v_v = tile64_b[l, p]
                    x_v = T.Cast(accum, X_sh[l, p])
                    dx_v = dt_l * (u_v + v_v) + d_val * T.Cast(accum, dY_sh[l, p])
                    W_intra_sh[l, p] = T.Cast(ts, (dx_v * aux_f32_sh[14, l]) if has_seg else dx_v)
                    tile64_a[l, p] = u_v * x_v
                    tile64_b[l, p] = v_v * x_v
                T.reduce_sum(tile64_a, row128_f, dim=1, clear=True)
                for l in T.Parallel(L):
                    aux_f32_sh[4, l] = row128_f[l]
                T.reduce_sum(tile64_b, row128_f, dim=1, clear=True)
                for l in T.Parallel(L):
                    aux_f32_sh[5, l] = row128_f[l]
                for l, p in T.Parallel(L, 64):
                    dt_l = dt_all_sh[r, l] if use_dt_preload else aux_f32_sh[1, l]
                    tile64_a[l, p] = T.Cast(accum, X_sh[l, p]) * dt_l * aux_f32_sh[3, l]
                    tile64_b[l, p] = T.Cast(accum, dY_sh[l, p]) * aux_f32_sh[2, l]
                T.sync_threads()
                for l, p in T.Parallel(L, 64):
                    X_sh[l, p] = T.Cast(ts, tile64_a[l, p])
                    dY_sh[l, p] = T.Cast(ts, tile64_b[l, p])
                T.sync_threads()

                # Burst 3: 2 concurrent GEMMs (dC_inter, dB_inter) overlapped with dX STG + 1D epilogue
                T.tcgen05_gemm(dY_sh, H_sh, dC_tmem, clear_accum=(r == 0), mbar=mbar_dc[0])
                T.tcgen05_gemm(X_sh, dZ_sh, dB_tmem, clear_accum=(r == 0), mbar=mbar_db[0])
                if s_aligned:
                    for l, p in T.Parallel(L, 64):
                        dX[bx, cx * L + l, hx, p] = W_intra_sh[l, p]
                for l in T.Parallel(L):
                    dt_l = dt_all_sh[r, l] if use_dt_preload else aux_f32_sh[1, l]
                    aux_f32_sh[0, l] = (
                        aux_f32_sh[12, l] + aux_f32_sh[7, l] - dt_l * (aux_f32_sh[5, l] + aux_f32_sh[4, l])
                    )
                aux_f32_sh[10 + (tid // 128), tid % 128] = ds_dot_acc
                T.sync_threads()

                if tid < 16:
                    ds_p = 0.0
                    for k8 in T.unroll(8):
                        idx8 = tid * 8 + k8
                        ds_p = ds_p + aux_f32_sh[10, idx8] + aux_f32_sh[11, idx8]
                    z_p = 0.0
                    d_p = 0.0
                    loc_run = 0.0
                    dt_blk_s = 0.0
                    da_blk_l = 0.0
                    for k_rev in T.serial(8):
                        l8 = tid * 8 + (7 - k_rev)
                        dt_v = dt_all_sh[r, l8] if use_dt_preload else aux_f32_sh[1, l8]
                        z_p = z_p + dt_v * aux_f32_sh[4, l8]
                        d_p = d_p + aux_f32_sh[9, l8]
                        loc_run = loc_run + aux_f32_sh[0, l8]
                        aux_f32_sh[3, l8] = loc_run
                        dt_blk_s = dt_blk_s + dt_v
                        da_blk_l = da_blk_l + loc_run * dt_v
                    aux_f32_sh[6, tid] = z_p
                    aux_f32_sh[6, 16 + tid] = d_p
                    aux_f32_sh[6, 32 + tid] = loc_run
                    aux_f32_sh[6, 48 + tid] = dt_blk_s
                    aux_f32_sh[6, 64 + tid] = da_blk_l
                    aux_f32_sh[6, 80 + tid] = ds_p
                T.sync_threads()

                if tid == 0:
                    z_sum = 0.0
                    dD_total = 0.0
                    dS_total = 0.0
                    for k16 in T.serial(16):
                        z_sum = z_sum + aux_f32_sh[6, k16]
                        dD_total = dD_total + aux_f32_sh[6, 16 + k16]
                        dS_total = dS_total + aux_f32_sh[6, 80 + k16]
                    if has_seg:
                        do_fast = 1
                        last_run_v = aux_i32_sh[2, 0]
                        if last_run_v != 0:
                            do_fast = 0
                            run_da = z_sum
                            dA_chunk = 0.0
                            prev_rid = aux_i32_sh[1, L - 1]
                            for rev in T.serial(L):
                                l_idx = L - 1 - rev
                                cur_rid = aux_i32_sh[1, l_idx]
                                if cur_rid != prev_rid:
                                    run_da = 0.0
                                    prev_rid = cur_rid
                                run_da = run_da + aux_f32_sh[0, l_idx]
                                aux_f32_sh[3, l_idx] = run_da
                                dt_s = dt_all_sh[r, l_idx] if use_dt_preload else aux_f32_sh[1, l_idx]
                                dA_chunk = dA_chunk + run_da * dt_s
                            for b_zero in T.serial(16):
                                aux_f32_sh[6, 32 + b_zero] = 0.0
                    if do_fast != 0:
                        dS_scaled = dS_total * T.exp2(T.min(dA_end, exp_cap_log2))
                        carry_da = dS_scaled + z_sum
                        dA_chunk = 0.0
                        for b_rev in T.serial(16):
                            b_idx = 15 - b_rev
                            blk_s = aux_f32_sh[6, 32 + b_idx]
                            aux_f32_sh[6, 32 + b_idx] = carry_da
                            dA_chunk = dA_chunk + aux_f32_sh[6, 64 + b_idx] + carry_da * aux_f32_sh[6, 48 + b_idx]
                            carry_da = carry_da + blk_s
                    dA_bhc[bx, hx, cx] = dA_chunk
                    dD_bhc[bx, hx, cx] = dD_total
                T.mbarrier_wait_parity(mbar_dc[0], p_dc)
                p_dc = p_dc ^ 1
                T.mbarrier_wait_parity(mbar_db[0], p_db)
                p_db = p_db ^ 1
                T.sync_threads()

                # Step 4: unaligned dX flush + dDt write + coalesced next-head dY/X/H/dZ load
                if not s_aligned:
                    for l, p in T.Parallel(L, 64):
                        t = cx * L + l
                        if t < S:
                            dX[bx, t, hx, p] = W_intra_sh[l, p]
                for l in T.Parallel(L):
                    da_l = aux_f32_sh[3, l] + aux_f32_sh[6, 32 + (l // 8)]
                    ddt_v = aux_f32_sh[5, l] + aux_f32_sh[4, l] + da_l * a_val
                    ddt_m = (ddt_v * aux_f32_sh[14, l]) if has_seg else ddt_v
                    if use_dt_preload:
                        dt_all_sh[r, l] = ddt_m
                    elif cx * L + l < S:
                        dDt[bx, cx * L + l, hx] = ddt_m
                for _pf in T.serial(T.if_then_else(r + 1 < repeat, 1, 0)):
                    nx_h = T.min(hx + 1, H - 1)
                    for l, p in T.Parallel(L, 64):
                        t = cx * L + l
                        ts_i = t if s_aligned else T.min(t, S - 1)
                        if s_aligned and (not has_seg):
                            dY_sh[l, p] = dY[bx, ts_i, nx_h, p]
                            X_sh[l, p] = X[bx, ts_i, nx_h, p]
                        else:
                            dy_r = dY[bx, ts_i, nx_h, p]
                            x_r = X[bx, ts_i, nx_h, p]
                            dy_m = T.Cast(ts, T.Cast(accum, dy_r) * aux_f32_sh[14, l]) if has_seg else dy_r
                            x_m = T.Cast(ts, T.Cast(accum, x_r) * aux_f32_sh[14, l]) if has_seg else x_r
                            dY_sh[l, p] = dy_m if s_aligned else T.if_then_else(t < S, dy_m, T.Cast(ts, 0.0))
                            X_sh[l, p] = x_m if s_aligned else T.if_then_else(t < S, x_m, T.Cast(ts, 0.0))
                    for p, n in T.Parallel(64, 128):
                        H_sh[p, n] = (
                            PrevStates[bx, nx_h, cx, p, n]
                            if state_matches_ts
                            else T.Cast(ts, PrevStates[bx, nx_h, cx, p, n])
                        )
                        dZ_sh[p, n] = dZ[bx, nx_h, cx, p, n] if state_matches_ts else T.Cast(ts, dZ[bx, nx_h, cx, p, n])
                T.sync_threads()

            # Pass 2 Epilogue: coalesced dDt flush + 2 concurrent 128x128x128 GEMMs into dC_tmem & dB_tmem
            if use_dt_preload:
                for l, r_i in T.Parallel(L, repeat):
                    t = cx * L + l
                    if s_aligned:
                        dDt[bx, t, gx * repeat + r_i] = dt_all_sh[r_i, l]
                    elif t < S:
                        dDt[bx, t, gx * repeat + r_i] = dt_all_sh[r_i, l]

            for _ep in T.serial(1):
                for i, j in T.Parallel(L, L):
                    W_intra_sh[i, j] = T.Cast(ts, dCB_acc_f[i, j])
                T.sync_threads()
                T.tcgen05_gemm(W_intra_sh, B_sh, dC_tmem, clear_accum=False, mbar=mbar_dc_intra[0])
                T.tcgen05_gemm(W_intra_sh, C_sh, dB_tmem, transpose_A=True, clear_accum=False, mbar=mbar_db_intra[0])
                T.mbarrier_wait_parity(mbar_dc_intra[0], p_dc_intra)
                p_dc_intra = p_dc_intra ^ 1
                T.mbarrier_wait_parity(mbar_db_intra[0], p_db_intra)
                p_db_intra = p_db_intra ^ 1
                T.sync_threads()

            if bc_matches_ts:
                T.copy(dC_tmem, mat128_f)
                for l, n in T.Parallel(L, 128):
                    B_sh[l, n] = T.Cast(ts, mat128_f[l, n])
                T.copy(dB_tmem, mat128_f)
                for l, n in T.Parallel(L, 128):
                    C_sh[l, n] = T.Cast(ts, mat128_f[l, n])
                T.sync_threads()
                for l, n in T.Parallel(L, 128):
                    t = cx * L + l
                    if s_aligned:
                        dC_g[bx, t, gx, n] = B_sh[l, n]
                        dBp_g[bx, t, gx, n] = C_sh[l, n]
                    elif t < S:
                        dC_g[bx, t, gx, n] = B_sh[l, n]
                        dBp_g[bx, t, gx, n] = C_sh[l, n]
            else:
                T.copy(dC_tmem, mat128_f)
                for l_blk in range(8):
                    for l, n in T.Parallel(L, 128):
                        if l // 16 == l_blk:
                            bc_f32_sh[l % 16, n] = mat128_f[l, n]
                    T.sync_threads()
                    for l16, n in T.Parallel(16, 128):
                        t = cx * L + l_blk * 16 + l16
                        if t < S:
                            dC_g[bx, t, gx, n] = T.Cast(ts_bc, bc_f32_sh[l16, n])
                    T.sync_threads()

                T.copy(dB_tmem, mat128_f)
                for l_blk in range(8):
                    for l, n in T.Parallel(L, 128):
                        if l // 16 == l_blk:
                            bc_f32_sh[l % 16, n] = mat128_f[l, n]
                    T.sync_threads()
                    for l16, n in T.Parallel(16, 128):
                        t = cx * L + l_blk * 16 + l16
                        if t < S:
                            dBp_g[bx, t, gx, n] = T.Cast(ts_bc, bc_f32_sh[l16, n])
                    T.sync_threads()

    return ssm2_chunk_bwd_stage3_fused_sm100_tmem


def make_init_state_prim_func(
    *, batch: int, seq_len: int, num_heads: int, head_dim: int, ssm_state_size: int, dtype, threads: int = 128
):
    """Build the SSM-2 zero-state initialiser ``@T.prim_func`` emitting fp32 ``(B, H, P, N)``."""
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, H, P, N_ = batch, seq_len, num_heads, head_dim, ssm_state_size

    @T.prim_func
    def ssm2_init_state(X: T.Tensor((B, S, H, P), ts), H0: T.Tensor((B, H, P, N_), accum)):
        with T.Kernel(H, B, threads=threads) as (hx, bx):
            _ts_ref = T.alloc_fragment((1,), ts)
            _seq_ref = T.alloc_fragment((1,), accum)
            _ts_ref[0] = X[0, 0, 0, 0]
            _seq_ref[0] = S
            for i, n in T.Parallel(P, N_):
                H0[bx, hx, i, n] = 0.0

    return ssm2_init_state


def make_reduce_bhc_prim_func(*, batch: int, num_heads: int, num_chunks: int, dtype, threads: int = 128):
    """Build parallel ``(B, H, NC) -> (H,)`` reduction for chunked ``dA`` / ``dD``."""
    ts = _dtype_str(dtype)
    accum = "float32"
    B, H, NC = batch, num_heads, num_chunks
    total_items = B * NC
    num_rounds = math.ceil(total_items / threads)

    @T.prim_func
    def ssm2_reduce_bhc(Partials: T.Tensor((B, H, NC), accum), Out: T.Tensor((H,), ts)):
        with T.Kernel(H, 1, threads=threads) as (hx, _):
            lane = T.alloc_fragment((threads,), accum)
            total = T.alloc_fragment((1,), accum)
            _batch_ref = T.alloc_fragment((1,), accum)
            _ts_ref = T.alloc_fragment((1,), ts)
            _batch_ref[0] = B
            for tid in T.Parallel(threads):
                lane[tid] = 0.0
            for r in T.serial(num_rounds):
                for tid in T.Parallel(threads):
                    idx = r * threads + tid
                    if idx < total_items:
                        lane[tid] = lane[tid] + Partials[idx // NC, hx, idx % NC]
            T.reduce_sum(lane, total, dim=0, clear=True)
            Out[hx] = T.Cast(ts, total[0])

    return ssm2_reduce_bhc


def make_reduce_bhc_pair_prim_func(*, batch: int, num_heads: int, num_chunks: int, a_dtype, d_dtype, threads: int = 128):
    """Build fused parallel ``(B, H, NC) -> (H,)`` reduction for both ``dA`` and ``dD``."""
    a_ts, d_ts = _dtype_str(a_dtype), _dtype_str(d_dtype)
    accum = "float32"
    B, H, NC = batch, num_heads, num_chunks
    total_items = B * NC
    num_rounds = math.ceil(total_items / threads)

    @T.prim_func
    def ssm2_reduce_bhc_pair(
        PartialsA: T.Tensor((B, H, NC), accum),
        PartialsD: T.Tensor((B, H, NC), accum),
        OutA: T.Tensor((H,), a_ts),
        OutD: T.Tensor((H,), d_ts),
    ):
        with T.Kernel(H, 1, threads=threads) as (hx, _):
            lane_a = T.alloc_fragment((threads,), accum)
            lane_d = T.alloc_fragment((threads,), accum)
            total_a = T.alloc_fragment((1,), accum)
            total_d = T.alloc_fragment((1,), accum)
            _batch_ref = T.alloc_fragment((1,), accum)
            _a_ref = T.alloc_fragment((1,), a_ts)
            _d_ref = T.alloc_fragment((1,), d_ts)
            _batch_ref[0] = B
            for tid in T.Parallel(threads):
                lane_a[tid] = 0.0
                lane_d[tid] = 0.0
            for r in T.serial(num_rounds):
                for tid in T.Parallel(threads):
                    idx = r * threads + tid
                    if idx < total_items:
                        b_idx = idx // NC
                        c_idx = idx % NC
                        lane_a[tid] = lane_a[tid] + PartialsA[b_idx, hx, c_idx]
                        lane_d[tid] = lane_d[tid] + PartialsD[b_idx, hx, c_idx]
            T.reduce_sum(lane_a, total_a, dim=0, clear=True)
            T.reduce_sum(lane_d, total_d, dim=0, clear=True)
            OutA[hx] = T.Cast(a_ts, total_a[0])
            OutD[hx] = T.Cast(d_ts, total_d[0])

    return ssm2_reduce_bhc_pair


def make_reduce_bshn_to_bsgn_prim_func(
    *, batch: int, seq_len: int, num_heads: int, n_groups: int, ssm_state_size: int, dtype, threads: int = 128
):
    """Build head-to-group ``(B, S, H, N) -> (B, S, G, N)`` reduction ``@T.prim_func``."""
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, H, G, N_ = batch, seq_len, num_heads, n_groups, ssm_state_size
    repeat = H // G

    @T.prim_func
    def ssm2_reduce_bshn_to_bsgn(Partials: T.Tensor((B, S, H, N_), ts), Out: T.Tensor((B, S, G, N_), ts)):
        with T.Kernel(S, G, B, threads=threads) as (tx, gx, bx):
            total = T.alloc_fragment((N_,), accum)
            _head_ref = T.alloc_fragment((1,), accum)
            _head_ref[0] = H
            for n in T.Parallel(N_):
                total[n] = 0.0
            for r in T.serial(repeat):
                hx = gx * repeat + r
                for n in T.Parallel(N_):
                    total[n] = total[n] + T.Cast(accum, Partials[bx, tx, hx, n])
            for n in T.Parallel(N_):
                Out[bx, tx, gx, n] = T.Cast(ts, total[n])

    return ssm2_reduce_bshn_to_bsgn
