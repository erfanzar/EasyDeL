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

"""Unified Blackwell SM100 TMEM + ``tcgen05`` TileLang core for chunked linear attention.

Parameterizes both Gated Delta Rule (GDR, ``vector_gate=False``, scalar decay ``g[B, S, H_v]``)
and Kernel Delta Attention (KDA, ``vector_gate=True``, per-channel decay ``g[B, H, L, K]``)
across the 5 active B300 SM100 stages (``K=128, V=128, BT=64``):

1. :func:`make_chunk_wy_prep_sm100_prim_func` — Stage 1 WY prep + ``tcgen05`` 16->32->64 inversion.
2. :func:`make_chunk_state_recurrence_sm100_prim_func` — Stage 2 ``BV=32`` inter-chunk recurrence.
3. :func:`make_chunk_output_sm100_prim_func` — Stage 3 parallel chunk output projection.
4. :func:`make_chunk_bwd_dh_sm100_prim_func` — Stage 4 reverse chunk recurrence for ``(dH, dV_new, dH0)``.
5. :func:`make_chunk_bwd_fused_128_sm100_prim_func` — Stage 5 zero-spill 3-fragment fused backward.

Plus shared utility kernels (``init_state``, ``reduce_grouped_qk``, ``build_local_run``)
and thread-safe TVM-FFI builders consumed by both ``gated_delta_rule`` and ``kda_chunk``.

Keep tensor annotations eager: TileLang 0.1.9 cannot recover shape variables
that only appear in annotations once the kernel factory's scope is gone.
"""

import functools
import math
import threading

import jax
import jax.numpy as jnp
import tilelang.language as T

from ejkernel.callib._tilelang_call import build_tilelang_call

_LOG2E: float = 1.4426950408889634
_EXP_CAP: float = 20.0
_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_SM100_PASS_CONFIGS: dict[str, bool] = {"tl.disable_warp_specialized": True}
_SM100_FAST_MATH_PASS_CONFIGS: dict[str, bool] = {"tl.enable_fast_math": True, "tl.disable_warp_specialized": True}
_SM100_NO_TMA_PASS_CONFIGS: dict[str, bool] = {"tl.disable_tma_lower": True, "tl.disable_warp_specialized": True}
_SM100_NO_TMA_FAST_MATH_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
    "tl.enable_fast_math": True,
}


def _dtype_str(dtype) -> str:
    """Convert a NumPy/JAX floating dtype to its TileLang string identifier."""
    mapping = {jnp.dtype(jnp.float16): "float16", jnp.dtype(jnp.bfloat16): "bfloat16", jnp.dtype(jnp.float32): "float32"}
    canonical = jnp.dtype(dtype)
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for SM100 chunked delta-rule: {dtype}")
    return mapping[canonical]


def pass_configs_sm100(*, fast_math: bool = True, disable_tma: bool = False) -> dict[str, bool]:
    """Return TileLang pass configs for explicit Blackwell SM100 kernels."""
    if disable_tma:
        return _SM100_NO_TMA_FAST_MATH_PASS_CONFIGS if fast_math else _SM100_NO_TMA_PASS_CONFIGS
    return _SM100_FAST_MATH_PASS_CONFIGS if fast_math else _SM100_PASS_CONFIGS


@functools.lru_cache(maxsize=1)
def _get_gpu_compute_capability() -> int | None:
    """Return active NVIDIA GPU compute capability as ``major * 10 + minor`` (e.g. ``103`` for B300)."""
    try:
        if jax.default_backend() != "gpu":
            return None
        devices = jax.devices("gpu")
        if devices and (cc := getattr(devices[0], "compute_capability", None)) is not None:
            if isinstance(cc, str) and "." in cc:
                major, minor = cc.split(".", 1)
                return int(major) * 10 + int(minor[:1] or 0)
            if isinstance(cc, tuple) and len(cc) >= 2:
                return int(cc[0]) * 10 + int(cc[1])
            cc_int = round(cc * 10) if isinstance(cc, float) else int(cc)
            return cc_int * 10 if cc_int < 20 else cc_int
    except Exception:
        pass
    return None


def is_sm100_gpu() -> bool:
    """Return True on datacenter Blackwell SM100/SM103 GPUs supporting TMEM + ``tcgen05``."""
    cc = _get_gpu_compute_capability()
    return cc is not None and 100 <= cc < 120


def _validate_sm100_128(*, ts: str, block_t: int, k_dim: int, v_dim: int, vector_gate: bool, name: str) -> None:
    if ts != "bfloat16":
        raise ValueError(f"{name} requires bfloat16 on SM100, got {ts!r}.")
    if int(block_t) != 64 or int(k_dim) != 128 or int(v_dim) != 128:
        raise ValueError(f"{name} requires BT=64, K=128, V=128; got BT={block_t}, K={k_dim}, V={v_dim}.")


def _warp_min64(row):
    # Each warp visits the entire shared row. All threads take the same
    # exponent-range branch without a per-thread scan or a CTA barrier.
    lane = T.get_thread_binding(0) % 32
    return T.warp_reduce_min(T.min(row[0, lane], row[0, lane + 32]))


def _warp_max64(row):
    lane = T.get_thread_binding(0) % 32
    return T.warp_reduce_max(T.max(row[0, lane], row[0, lane + 32]))


# ==============================================================================
# SHARED UTILITY PRIM_FUNCS
# ==============================================================================


def make_init_state_prim_func(
    batch: int,
    seq_len: int,
    num_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    dtype,
    *,
    num_qk_heads: int | None = None,
    vector_gate: bool = False,
):
    """Build a TileLang prim_func returning a zero float32 state ``(B, H, K, V)``."""
    ts = _dtype_str(dtype)
    B, S, H, Dq, Dv = int(batch), int(seq_len), int(num_heads), int(qk_head_dim), int(v_head_dim)
    Hq = H if num_qk_heads is None else int(num_qk_heads)
    q_shape = (B, Hq, S, Dq) if vector_gate else (B, S, Hq, Dq)

    @T.prim_func
    def chunked_delta_init_state(Q: T.Tensor(q_shape, ts), H0: T.Tensor((B, H, Dq, Dv), "float32")):
        with T.Kernel(H, B, threads=128) as (hx, bx):
            _ts_ref = T.alloc_var(ts)
            _seq_ref = T.alloc_var("int32")
            _ts_ref = Q[0, 0, 0, 0]
            _seq_ref = S
            for i, j in T.Parallel(Dq, Dv):
                H0[bx, hx, i, j] = 0.0

    return chunked_delta_init_state


def make_reduce_grouped_qk_prim_func(
    batch: int, seq_len: int, num_qk_heads: int, num_value_heads: int, qk_head_dim: int, dtype
):
    """Build a TileLang prim_func reducing grouped Q/K gradients from ``H_v`` back to ``H_q``."""
    ts = _dtype_str(dtype)
    B, S, Hq, Hv, Dq = int(batch), int(seq_len), int(num_qk_heads), int(num_value_heads), int(qk_head_dim)
    ratio, BT = Hv // Hq, 32

    @T.prim_func
    def gdr_reduce_grouped_qk(
        dQ_exp: T.Tensor((B, S, Hv, Dq), ts),
        dK_exp: T.Tensor((B, S, Hv, Dq), ts),
        dQ: T.Tensor((B, S, Hq, Dq), ts),
        dK: T.Tensor((B, S, Hq, Dq), ts),
    ):
        with T.Kernel(T.ceildiv(S, BT), Hq, B, threads=128) as (tx, qh, bx):
            dq_acc = T.alloc_fragment((BT, Dq), "float32")
            dk_acc = T.alloc_fragment((BT, Dq), "float32")
            T.clear(dq_acc)
            T.clear(dk_acc)
            for r in T.serial(ratio):
                for i, d in T.Parallel(BT, Dq):
                    t = tx * BT + i
                    if t < S:
                        dq_acc[i, d] = dq_acc[i, d] + T.Cast("float32", dQ_exp[bx, t, qh * ratio + r, d])
                        dk_acc[i, d] = dk_acc[i, d] + T.Cast("float32", dK_exp[bx, t, qh * ratio + r, d])
            for i, d in T.Parallel(BT, Dq):
                t = tx * BT + i
                if t < S:
                    dQ[bx, t, qh, d] = T.Cast(ts, dq_acc[i, d])
                    dK[bx, t, qh, d] = T.Cast(ts, dk_acc[i, d])

    return gdr_reduce_grouped_qk


def make_build_local_run_prim_func(
    *, batch: int, seq_len: int, seg_len: int, block_t: int, continue_initial_state: bool
):
    """Build a TileLang prim_func computing per-token ``LocalRun`` and ``Valid`` from ``SegIds``."""
    B, L, L_seg, BT = int(batch), int(seq_len), int(seg_len), int(block_t)
    NC = (L + BT - 1) // BT
    S_pad = NC * BT
    has_seg_elems = L_seg > 0
    L_seg_t = L_seg if has_seg_elems else 1

    @T.prim_func
    def kda_build_local_run(
        SegIds: T.Tensor((B, L_seg_t), "int32"),
        LocalRun: T.Tensor((B, S_pad), "int32"),
        Valid: T.Tensor((B, S_pad), "int32"),
    ):
        with T.Kernel(B, threads=32) as (bx,):
            cur_run = T.alloc_fragment((1,), "int32")
            prev_seg = T.alloc_fragment((1,), "int32")
            has_valid = T.alloc_fragment((1,), "int32")
            run_prev = T.alloc_fragment((1,), "int32")
            last_run = T.alloc_fragment((1,), "int32")
            if continue_initial_state:
                cur_run[0] = 1
                prev_seg[0] = -1
                has_valid[0] = 0
                run_prev[0] = 1
            else:
                cur_run[0] = 0
                prev_seg[0] = -2147483647
                has_valid[0] = 0
                run_prev[0] = 0
            last_run[0] = 1
            for cx in T.serial(NC):
                for i in T.serial(BT):
                    t = cx * BT + i
                    if t < L:
                        if has_seg_elems:
                            s = T.if_then_else(t < L_seg, SegIds[bx, T.min(t, L_seg - 1)], -1)
                        else:
                            s = -1
                        is_v = T.if_then_else(s >= 0, 1, 0)
                        Valid[bx, t] = is_v
                        if continue_initial_state:
                            if is_v == 1:
                                if (has_valid[0] == 1) & (s != prev_seg[0]):
                                    cur_run[0] = cur_run[0] + 1
                                prev_seg[0] = s
                                has_valid[0] = 1
                        else:
                            if (t == 0) | (s != prev_seg[0]):
                                cur_run[0] = cur_run[0] + 1
                            prev_seg[0] = s
                        last_run[0] = cur_run[0]
                    else:
                        Valid[bx, t] = 0
                    LocalRun[bx, t] = last_run[0] - run_prev[0]
                run_prev[0] = last_run[0]

    return kda_build_local_run


# ==============================================================================
# STAGE 1: UNIFIED SM100 TMEM WY PREPARATION (GDR v8 + KDA v7, 50 KiB -> 4 CTA/SM)
# ==============================================================================


def make_chunk_wy_prep_sm100_prim_func(
    batch: int,
    seq_len: int,
    num_qk_heads: int,
    num_value_heads: int,
    softmax_scale: float,
    use_decay: bool,
    use_qk_l2norm: bool,
    dtype,
    *,
    qk_head_dim: int = 128,
    v_head_dim: int = 128,
    block_t: int = 64,
    vector_gate: bool = False,
    use_seg: bool = False,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Stage 1: unified 50 KiB (4 CTAs/SM) WY preparation."""
    if vector_gate:
        from tilelang.layout import make_swizzled_layout

    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, Hq, Hv = int(batch), int(seq_len), int(num_qk_heads), int(num_value_heads)
    Kd, Vd, BT = int(qk_head_dim), int(v_head_dim), int(block_t)
    _validate_sm100_128(ts=ts, block_t=BT, k_dim=Kd, v_dim=Vd, vector_gate=vector_gate, name="chunk_wy_prep_sm100")
    if vector_gate and Hq != Hv:
        raise ValueError(f"vector_gate=True requires num_qk_heads == num_value_heads; got {Hq} vs {Hv}.")

    NC = (S + BT - 1) // BT
    S_pad = NC * BT
    ratio = Hv // Hq
    scale = (1.0 / math.sqrt(Kd)) if vector_gate else float(softmax_scale)
    s_aligned = (not use_seg) and ((S % BT) == 0)
    log2e = _LOG2E
    exp_cap_log2 = _EXP_CAP * _LOG2E

    q_shape = (B, Hq, S, 128) if vector_gate else (B, S, Hq, 128)
    v_shape = (B, Hv, S, 128) if vector_gate else (B, S, Hv, 128)
    b_shape = (B, Hv, S) if vector_gate else (B, S, Hv)
    b_ts = accum if vector_gate else ts
    g_in_shape = (B, Hv, S, 128) if vector_gate else (B, S, Hv)
    g_cs_shape = (B, Hv, S_pad, 128) if vector_gate else (B, Hv, S_pad)
    lr_shape = (B, S_pad) if use_seg else q_shape
    lr_dtype = "int32" if use_seg else ts
    aqk_shape = (B, Hv, S_pad, 64) if vector_gate else (1, 1, 1, 1)

    @T.prim_func
    def chunk_wy_prep_sm100(
        Q: T.Tensor(q_shape, ts),
        K: T.Tensor(q_shape, ts),
        V: T.Tensor(v_shape, ts),
        Beta: T.Tensor(b_shape, b_ts),
        Decay: T.Tensor(g_in_shape, b_ts),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        Valid: T.Tensor(lr_shape, lr_dtype),
        W: T.Tensor((B, Hv, S_pad, 128), ts),
        U: T.Tensor((B, Hv, S_pad, 128), ts),
        G_cs: T.Tensor(g_cs_shape, accum),
        T_mat: T.Tensor((B, Hv, S_pad, 64), ts),
        Attn_qk: T.Tensor(aqk_shape, ts),
        Q_hat: T.Tensor((B, Hq, S_pad, 128), ts),
        K_hat: T.Tensor((B, Hq, S_pad, 128), ts),
        Q_inv: T.Tensor((B, Hq, S_pad), accum),
        K_inv: T.Tensor((B, Hq, S_pad), accum),
    ):
        with T.Kernel(NC, Hq, B, threads=threads) as (cx, qh, bx):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            t_base = cx * 64

            # 50 KiB SMEM (all 2D tiles FIRST at base % 1024 == 0 -> 4 CTAs/SM on B300)
            R0_sh = T.alloc_shared((64, 64), ts)
            R1_sh = T.alloc_shared((64, 64), ts)
            M0_sh = T.alloc_shared((64, 64), ts)
            T_sh = T.alloc_shared((64, 64), ts)
            if vector_gate:
                G_s = T.alloc_shared((64, 64), accum)
                T.annotate_layout({G_s: make_swizzled_layout(G_s)})
            else:
                M1_sh = T.alloc_shared((64, 64), ts)
                Inv_a = T.alloc_shared((16, 64), accum)
                Inv_t = T.alloc_shared((16, 64), accum)

            aux_a = T.alloc_shared((4, 64), accum)
            aux_b = T.alloc_shared((4, 64), accum)
            if vector_gate and (not s_aligned):
                aux_i32_sh = T.alloc_shared((4, 64), "int32")

            A_tmem = T.alloc_tmem((64, 64), accum)
            B_tmem = T.alloc_tmem((64, 64), accum)
            mbar_a0 = T.alloc_barrier(1)
            mbar_a1 = T.alloc_barrier(1)
            if vector_gate:
                mbar_b0 = T.alloc_barrier(1)
                mbar_b1 = T.alloc_barrier(1)
            mbar_i0 = T.alloc_barrier(1)
            mbar_i1 = T.alloc_barrier(1)
            mbar_i2 = T.alloc_barrier(1)
            mbar_i3 = T.alloc_barrier(1)
            mbar_w0 = T.alloc_barrier(1)
            mbar_w1 = T.alloc_barrier(1)
            mbar_u0 = T.alloc_barrier(1)
            mbar_u1 = T.alloc_barrier(1)
            p_loop = T.alloc_var("int32")
            p_loop = 0

            # 2 FP32 (64, 64) fragments (64 regs/thr -> 4 CTAs/SM); GDR keeps F1 = KK_frag resident
            F0 = T.alloc_fragment((64, 64), accum)
            F1 = T.alloc_fragment((64, 64), accum)
            scan_acc = T.alloc_var(accum)
            inv_acc = T.alloc_var(accum)
            inv_acc2 = T.alloc_var(accum)
            v0 = T.alloc_var(accum)
            v1 = T.alloc_var(accum)
            v2 = T.alloc_var(accum)
            v3 = T.alloc_var(accum)
            if not vector_gate:
                span_v = T.alloc_var(accum)
                span_v = 0.0
                g_min_v = T.alloc_var(accum)
                g_max_v = T.alloc_var(accum)
                g_mid_v = T.alloc_var(accum)

            # 0. Prologue: LDG.128 Q+K burst (+ KDA Beta/segment meta)
            if vector_gate:
                if tid < 64:
                    t = t_base + tid
                    if use_seg:
                        aux_i32_sh[0, tid] = LocalRun[bx, t]
                        aux_i32_sh[1, tid] = Valid[bx, t]
                        aux_a[0, tid] = T.if_then_else(aux_i32_sh[1, tid] != 0, Beta[bx, qh, T.min(t, S - 1)], 0.0)
                    elif s_aligned:
                        aux_a[0, tid] = Beta[bx, qh, t]
                    else:
                        aux_i32_sh[0, tid] = 0
                        aux_i32_sh[1, tid] = T.if_then_else(t < S, 1, 0)
                        aux_a[0, tid] = T.if_then_else(aux_i32_sh[1, tid] != 0, Beta[bx, qh, T.min(t, S - 1)], 0.0)
                if not s_aligned:
                    T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    if s_aligned:
                        R0_sh[i, d] = Q[bx, qh, t_base + i, d]
                        R1_sh[i, d] = Q[bx, qh, t_base + i, 64 + d]
                        M0_sh[i, d] = K[bx, qh, t_base + i, d]
                        T_sh[i, d] = K[bx, qh, t_base + i, 64 + d]
                    else:
                        tc = T.min(t_base + i, S - 1)
                        lv = aux_i32_sh[1, i] != 0
                        R0_sh[i, d] = T.if_then_else(lv, Q[bx, qh, tc, d], T.Cast(ts, 0.0))
                        R1_sh[i, d] = T.if_then_else(lv, Q[bx, qh, tc, 64 + d], T.Cast(ts, 0.0))
                        M0_sh[i, d] = T.if_then_else(lv, K[bx, qh, tc, d], T.Cast(ts, 0.0))
                        T_sh[i, d] = T.if_then_else(lv, K[bx, qh, tc, 64 + d], T.Cast(ts, 0.0))
            else:
                for i, d in T.Parallel(64, 64):
                    if s_aligned:
                        M0_sh[i, d] = Q[bx, t_base + i, qh, d]
                        M1_sh[i, d] = Q[bx, t_base + i, qh, 64 + d]
                        R0_sh[i, d] = K[bx, t_base + i, qh, d]
                        R1_sh[i, d] = K[bx, t_base + i, qh, 64 + d]
                    else:
                        t = t_base + i
                        in_b = t < S
                        tc = T.min(t, S - 1)
                        M0_sh[i, d] = T.if_then_else(in_b, Q[bx, tc, qh, d], T.Cast(ts, 0.0))
                        M1_sh[i, d] = T.if_then_else(in_b, Q[bx, tc, qh, 64 + d], T.Cast(ts, 0.0))
                        R0_sh[i, d] = T.if_then_else(in_b, K[bx, tc, qh, d], T.Cast(ts, 0.0))
                        R1_sh[i, d] = T.if_then_else(in_b, K[bx, tc, qh, 64 + d], T.Cast(ts, 0.0))
            T.sync_threads()

            # 1. Shared 8-lane coalesced Q/K L2-norm + 1-sync in-place scaling
            if use_qk_l2norm:
                rn_base = tid // 8
                cn_lane = tid % 8
                cn_base = cn_lane * 8
                for rp in T.serial(4):
                    rn = rp * 16 + rn_base
                    v0 = 0.0
                    v1 = 0.0
                    for dk in T.serial(8):
                        if vector_gate:
                            q0v = T.Cast(accum, R0_sh[rn, cn_base + dk])
                            q1v = T.Cast(accum, R1_sh[rn, cn_base + dk])
                            k0v = T.Cast(accum, M0_sh[rn, cn_base + dk])
                            k1v = T.Cast(accum, T_sh[rn, cn_base + dk])
                        else:
                            q0v = T.Cast(accum, M0_sh[rn, cn_base + dk])
                            q1v = T.Cast(accum, M1_sh[rn, cn_base + dk])
                            k0v = T.Cast(accum, R0_sh[rn, cn_base + dk])
                            k1v = T.Cast(accum, R1_sh[rn, cn_base + dk])
                        v0 = v0 + q0v * q0v + q1v * q1v
                        v1 = v1 + k0v * k0v + k1v * k1v
                    if vector_gate:
                        G_s[rn, cn_lane] = v0
                        G_s[rn, 8 + cn_lane] = v1
                    else:
                        Inv_a[rn & 15, (rn >> 4) * 8 + cn_lane] = v0
                        Inv_t[rn & 15, (rn >> 4) * 8 + cn_lane] = v1
                T.sync_threads()
                if tid < 64:
                    v0 = 0.0
                    v1 = 0.0
                    for c8_n in T.serial(8):
                        if vector_gate:
                            v0 = v0 + G_s[tid, c8_n]
                            v1 = v1 + G_s[tid, 8 + c8_n]
                        else:
                            v0 = v0 + Inv_a[tid & 15, (tid >> 4) * 8 + c8_n]
                            v1 = v1 + Inv_t[tid & 15, (tid >> 4) * 8 + c8_n]
                    if vector_gate and s_aligned:
                        qi = 1.0 / T.sqrt(v0 + 1e-6)
                        ki = 1.0 / T.sqrt(v1 + 1e-6)
                    else:
                        if vector_gate:
                            is_live = aux_i32_sh[1, tid] != 0
                        else:
                            is_live = (t_base + tid) < S
                        qi = T.if_then_else(is_live, 1.0 / T.sqrt(v0 + 1e-6), 1.0)
                        ki = T.if_then_else(is_live, 1.0 / T.sqrt(v1 + 1e-6), 1.0)
                    aux_b[0, tid] = qi
                    aux_b[1, tid] = ki
                    Q_inv[bx, qh, t_base + tid] = qi
                    K_inv[bx, qh, t_base + tid] = ki
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    qs = aux_b[0, i] * scale
                    ki = aux_b[1, i]
                    if vector_gate:
                        R0_sh[i, d] = T.Cast(ts, T.Cast(accum, R0_sh[i, d]) * qs)
                        R1_sh[i, d] = T.Cast(ts, T.Cast(accum, R1_sh[i, d]) * qs)
                        M0_sh[i, d] = T.Cast(ts, T.Cast(accum, M0_sh[i, d]) * ki)
                        T_sh[i, d] = T.Cast(ts, T.Cast(accum, T_sh[i, d]) * ki)
                    else:
                        M0_sh[i, d] = T.Cast(ts, T.Cast(accum, M0_sh[i, d]) * qs)
                        M1_sh[i, d] = T.Cast(ts, T.Cast(accum, M1_sh[i, d]) * qs)
                        R0_sh[i, d] = T.Cast(ts, T.Cast(accum, R0_sh[i, d]) * ki)
                        R1_sh[i, d] = T.Cast(ts, T.Cast(accum, R1_sh[i, d]) * ki)
            else:
                if tid < 64:
                    Q_inv[bx, qh, t_base + tid] = 1.0
                    K_inv[bx, qh, t_base + tid] = 1.0
                for i, d in T.Parallel(64, 64):
                    if vector_gate:
                        R0_sh[i, d] = T.Cast(ts, T.Cast(accum, R0_sh[i, d]) * scale)
                        R1_sh[i, d] = T.Cast(ts, T.Cast(accum, R1_sh[i, d]) * scale)
                    else:
                        M0_sh[i, d] = T.Cast(ts, T.Cast(accum, M0_sh[i, d]) * scale)
                        M1_sh[i, d] = T.Cast(ts, T.Cast(accum, M1_sh[i, d]) * scale)
            T.sync_threads()

            # 2. GDR prologue: shared KK = K_hat @ K_hat^T overlapped with Q_hat/K_hat stores + r=0 prefetch
            if not vector_gate:
                hx0 = qh * ratio
                T.tcgen05_gemm(R0_sh, R0_sh, A_tmem, transpose_B=True, clear_accum=True, mbar=mbar_a0[0])
                T.tcgen05_gemm(R1_sh, R1_sh, A_tmem, transpose_B=True, clear_accum=False, mbar=mbar_a1[0])
                for i, d in T.Parallel(64, 64):
                    Q_hat[bx, qh, t_base + i, d] = M0_sh[i, d]
                    Q_hat[bx, qh, t_base + i, 64 + d] = M1_sh[i, d]
                    K_hat[bx, qh, t_base + i, d] = R0_sh[i, d]
                    K_hat[bx, qh, t_base + i, 64 + d] = R1_sh[i, d]
                if tid < 64:
                    t = t_base + tid
                    in_b = t < S
                    tc = T.min(t, S - 1)
                    aux_a[0, tid] = T.if_then_else(in_b, T.Cast(accum, Beta[bx, tc, hx0]), 0.0)
                    if use_decay:
                        aux_a[1, tid] = T.if_then_else(in_b, T.Cast(accum, Decay[bx, tc, hx0]), 0.0)
                    else:
                        aux_a[1, tid] = 0.0
                T.mbarrier_wait_parity(mbar_a0[0], 0)
                T.mbarrier_wait_parity(mbar_a1[0], 0)
                T.sync_threads()
                T.copy(A_tmem, F1)

            for r in T.serial(ratio):
                hx = qh * ratio + r
                hx_next = qh * ratio + T.min(r + 1, ratio - 1)

                if vector_gate:
                    d_cs = tid % 64
                    h_cs = tid // 64
                    row_base = h_cs * 32
                    for i, d in T.Parallel(64, 64):
                        Q_hat[bx, hx, t_base + i, d] = R0_sh[i, d]
                        Q_hat[bx, hx, t_base + i, 64 + d] = R1_sh[i, d]
                        K_hat[bx, hx, t_base + i, d] = M0_sh[i, d]
                        K_hat[bx, hx, t_base + i, 64 + d] = T_sh[i, d]
                        F0[i, d] = T.Cast(accum, R1_sh[i, d])
                        F1[i, d] = T.Cast(accum, T_sh[i, d])
                        if s_aligned:
                            G_s[i, d] = Decay[bx, hx, t_base + i, d]
                        else:
                            G_s[i, d] = T.if_then_else(
                                aux_i32_sh[1, i] != 0, Decay[bx, hx, T.min(t_base + i, S - 1), d], 0.0
                            )
                    T.sync_threads()

                    # kb=0 4-wide ILP prefix sum + factored pairwise MMAs (unrolled: no runtime if over sync)
                    scan_acc = 0.0
                    for i_cs in T.serial(8):
                        r_cs = row_base + i_cs * 4
                        v0 = scan_acc + G_s[r_cs, d_cs]
                        v1 = v0 + G_s[r_cs + 1, d_cs]
                        v2 = v1 + G_s[r_cs + 2, d_cs]
                        v3 = v2 + G_s[r_cs + 3, d_cs]
                        G_s[r_cs, d_cs] = v0
                        G_s[r_cs + 1, d_cs] = v1
                        G_s[r_cs + 2, d_cs] = v2
                        G_s[r_cs + 3, d_cs] = v3
                        scan_acc = v3
                    aux_b[h_cs, d_cs] = scan_acc
                    T.sync_threads()
                    if tid >= 64:
                        d_c = tid - 64
                        carry = aux_b[0, d_c]
                        for i_cs in T.serial(8):
                            r_cs = 32 + i_cs * 4
                            G_s[r_cs, d_c] = G_s[r_cs, d_c] + carry
                            G_s[r_cs + 1, d_c] = G_s[r_cs + 1, d_c] + carry
                            G_s[r_cs + 2, d_c] = G_s[r_cs + 2, d_c] + carry
                            G_s[r_cs + 3, d_c] = G_s[r_cs + 3, d_c] + carry
                    T.sync_threads()
                    if tid < 64:
                        g_hi = G_s[0, tid]
                        g_lo = G_s[63, tid]
                        g_mid = 0.5 * (g_hi + g_lo)
                        aux_a[3, tid] = g_mid
                        aux_b[2, tid] = T.exp2(T.max(T.min(g_mid * log2e, 0.0), -115.0))
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        ep = T.exp2(T.max(T.min((G_s[i, d] - aux_a[3, d]) * log2e, 115.0), -115.0))
                        R1_sh[i, d] = T.Cast(ts, T.Cast(accum, R0_sh[i, d]) * ep)
                        T_sh[i, d] = T.Cast(ts, T.Cast(accum, M0_sh[i, d]) / ep)
                    T.sync_threads()
                    T.tcgen05_gemm(R1_sh, T_sh, B_tmem, transpose_B=True, clear_accum=True, mbar=mbar_b0[0])
                    for i, d in T.Parallel(64, 64):
                        G_cs[bx, hx, t_base + i, d] = G_s[i, d]
                    T.mbarrier_wait_parity(mbar_b0[0], 0)
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        ep = T.exp2(T.max(T.min((G_s[i, d] - aux_a[3, d]) * log2e, 115.0), -115.0))
                        kb = T.Cast(accum, M0_sh[i, d]) * aux_a[0, i]
                        R1_sh[i, d] = T.Cast(ts, kb * ep)
                        R0_sh[i, d] = T.Cast(ts, kb * (ep * aux_b[2, d]))
                    T.sync_threads()
                    T.tcgen05_gemm(R1_sh, T_sh, A_tmem, transpose_B=True, clear_accum=True, mbar=mbar_a0[0])
                    for i, d in T.Parallel(64, 64):
                        if s_aligned:
                            G_s[i, d] = Decay[bx, hx, t_base + i, 64 + d]
                        else:
                            G_s[i, d] = T.if_then_else(
                                aux_i32_sh[1, i] != 0, Decay[bx, hx, T.min(t_base + i, S - 1), 64 + d], 0.0
                            )
                    T.mbarrier_wait_parity(mbar_a0[0], 0)
                    T.sync_threads()

                    # kb=1 4-wide ILP prefix sum + factored pairwise MMAs
                    scan_acc = 0.0
                    for i_cs in T.serial(8):
                        r_cs = row_base + i_cs * 4
                        v0 = scan_acc + G_s[r_cs, d_cs]
                        v1 = v0 + G_s[r_cs + 1, d_cs]
                        v2 = v1 + G_s[r_cs + 2, d_cs]
                        v3 = v2 + G_s[r_cs + 3, d_cs]
                        G_s[r_cs, d_cs] = v0
                        G_s[r_cs + 1, d_cs] = v1
                        G_s[r_cs + 2, d_cs] = v2
                        G_s[r_cs + 3, d_cs] = v3
                        scan_acc = v3
                    aux_b[h_cs, d_cs] = scan_acc
                    T.sync_threads()
                    if tid >= 64:
                        d_c = tid - 64
                        carry = aux_b[0, d_c]
                        for i_cs in T.serial(8):
                            r_cs = 32 + i_cs * 4
                            G_s[r_cs, d_c] = G_s[r_cs, d_c] + carry
                            G_s[r_cs + 1, d_c] = G_s[r_cs + 1, d_c] + carry
                            G_s[r_cs + 2, d_c] = G_s[r_cs + 2, d_c] + carry
                            G_s[r_cs + 3, d_c] = G_s[r_cs + 3, d_c] + carry
                    T.sync_threads()
                    if tid < 64:
                        g_hi = G_s[0, tid]
                        g_lo = G_s[63, tid]
                        g_mid = 0.5 * (g_hi + g_lo)
                        aux_a[3, tid] = g_mid
                        aux_b[2, tid] = T.exp2(T.max(T.min(g_mid * log2e, 0.0), -115.0))
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        ep = T.exp2(T.max(T.min((G_s[i, d] - aux_a[3, d]) * log2e, 115.0), -115.0))
                        kv = F1[i, d]
                        kb = kv * aux_a[0, i]
                        M0_sh[i, d] = T.Cast(ts, kb * ep)
                        R1_sh[i, d] = T.Cast(ts, F0[i, d] * ep)
                        T_sh[i, d] = T.Cast(ts, kv / ep)
                        F1[i, d] = kb * (ep * aux_b[2, d])
                    T.sync_threads()
                    T.tcgen05_gemm(M0_sh, T_sh, A_tmem, transpose_B=True, clear_accum=False, mbar=mbar_a1[0])
                    T.tcgen05_gemm(R1_sh, T_sh, B_tmem, transpose_B=True, clear_accum=False, mbar=mbar_b1[0])
                    for i, d in T.Parallel(64, 64):
                        G_cs[bx, hx, t_base + i, 64 + d] = G_s[i, d]
                    T.mbarrier_wait_parity(mbar_a1[0], 0)
                    T.mbarrier_wait_parity(mbar_b1[0], 0)
                    T.sync_threads()

                    for i, d in T.Parallel(64, 64):
                        R1_sh[i, d] = T.Cast(ts, F1[i, d])
                    T.copy(A_tmem, F0)
                    T.copy(B_tmem, F1)
                    for i, j in T.Parallel(64, 64):
                        va0 = T.if_then_else(i > j, F0[i, j], 0.0)
                        vq0 = T.if_then_else(i >= j, F1[i, j], 0.0)
                        if use_seg:
                            same = aux_i32_sh[0, i] == aux_i32_sh[0, j]
                            va0 = T.if_then_else(same, va0, 0.0)
                            vq0 = T.if_then_else(same, vq0, 0.0)
                        G_s[i, j] = va0
                        M0_sh[i, j] = T.Cast(ts, vq0)
                        T_sh[i, j] = T.Cast(ts, T.if_then_else(i == j, 1.0, 0.0))
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        Attn_qk[bx, hx, t_base + i, j] = M0_sh[i, j]
                else:
                    if use_decay:
                        if tid < 8:
                            g_seg = T.min(tid, 7)
                            scan_acc = 0.0
                            g_min_v = 1e30
                            g_max_v = -1e30
                            for si in T.serial(8):
                                scan_acc = scan_acc + aux_a[1, g_seg * 8 + si]
                                aux_b[0, g_seg * 8 + si] = scan_acc
                                g_min_v = T.min(g_min_v, scan_acc)
                                g_max_v = T.max(g_max_v, scan_acc)
                            aux_b[1, g_seg] = scan_acc
                            aux_b[2, g_seg] = g_min_v
                            aux_b[3, g_seg] = g_max_v
                        T.sync_threads()
                        g_min_v = aux_b[2, 0]
                        g_max_v = aux_b[3, 0]
                        scan_acc = aux_b[1, 0]
                        for gs in T.serial(7):
                            g_min_v = T.min(g_min_v, aux_b[2, gs + 1] + scan_acc)
                            g_max_v = T.max(g_max_v, aux_b[3, gs + 1] + scan_acc)
                            scan_acc = scan_acc + aux_b[1, gs + 1]
                        g_min_v = g_min_v * log2e
                        g_max_v = g_max_v * log2e
                        span_v = g_max_v - g_min_v
                        g_mid_v = 0.5 * (g_min_v + g_max_v)
                        for i in T.Parallel(64):
                            g_seg = i >> 3
                            off_v = T.alloc_var(accum)
                            off_v = 0.0
                            for gs in T.serial(7):
                                off_v = off_v + T.if_then_else(g_seg > gs, aux_b[1, gs], 0.0)
                            g_val = aux_b[0, i] + off_v
                            G_cs[bx, hx, t_base + i] = g_val
                            g_l2 = g_val * log2e
                            bi = aux_a[0, i]
                            aux_b[3, i] = g_l2
                            aux_a[1, i] = bi * T.exp2(T.min(g_l2, exp_cap_log2))
                            aux_a[2, i] = bi * T.exp2(T.max(T.min(g_l2 - g_mid_v, 115.0), -115.0))
                            aux_a[3, i] = T.exp2(T.max(T.min(g_mid_v - g_l2, 115.0), -115.0))
                    else:
                        for i in T.Parallel(64):
                            G_cs[bx, hx, t_base + i] = 0.0
                            aux_b[3, i] = 0.0
                            aux_a[1, i] = aux_a[0, i]
                            aux_a[2, i] = aux_a[0, i]
                            aux_a[3, i] = 1.0
                    T.sync_threads()
                    if (not use_decay) or (span_v <= 100.0):
                        for i, j in T.Parallel(64, 64):
                            a_v = T.if_then_else(i > j, F1[i, j] * (aux_a[2, i] * aux_a[3, j]), 0.0)
                            is_off16 = (((i >> 4) == 1) & ((j >> 4) == 0)) | (((i >> 4) == 3) & ((j >> 4) == 2))
                            M1_sh[i, j] = T.Cast(ts, a_v)
                            M0_sh[i, j] = T.Cast(ts, T.if_then_else(is_off16, a_v, 0.0))
                            T_sh[i, j] = T.Cast(ts, T.if_then_else(i == j, 1.0, 0.0))
                    else:
                        for i, j in T.Parallel(64, 64):
                            diff_l2 = T.max(T.min(aux_b[3, i] - aux_b[3, j], exp_cap_log2), -115.0)
                            a_v = T.if_then_else(i > j, F1[i, j] * aux_a[0, i] * T.exp2(diff_l2), 0.0)
                            is_off16 = (((i >> 4) == 1) & ((j >> 4) == 0)) | (((i >> 4) == 3) & ((j >> 4) == 2))
                            M1_sh[i, j] = T.Cast(ts, a_v)
                            M0_sh[i, j] = T.Cast(ts, T.if_then_else(is_off16, a_v, 0.0))
                            T_sh[i, j] = T.Cast(ts, T.if_then_else(i == j, 1.0, 0.0))
                    T.sync_threads()

                # 5a-i. SHARED exact FP32 8x8 unit lower-triangular inverse
                if tid < 64:
                    b8 = tid // 8
                    c8 = tid % 8
                    base8 = b8 * 8
                    if vector_gate:
                        inv_r_off = (b8 // 4) * 8
                        inv_c_off = 32 + (b8 % 4) * 8 + c8
                    for r8 in T.serial(8):
                        if r8 == c8:
                            inv_acc = 1.0
                        elif r8 > c8:
                            inv_acc = 0.0
                            for k8 in T.serial(8):
                                if (k8 >= c8) & (k8 < r8):
                                    if vector_gate:
                                        inv_acc = inv_acc - G_s[base8 + r8, base8 + k8] * G_s[inv_r_off + k8, inv_c_off]
                                    else:
                                        inv_acc = (
                                            inv_acc
                                            - T.Cast(accum, M1_sh[base8 + r8, base8 + k8]) * Inv_t[k8, base8 + c8]
                                        )
                        else:
                            inv_acc = 0.0
                        if vector_gate:
                            G_s[inv_r_off + r8, inv_c_off] = inv_acc
                        else:
                            Inv_t[r8, base8 + c8] = inv_acc
                        if r8 > 0:
                            T_sh[base8 + r8, base8 + c8] = T.Cast(ts, inv_acc)
                T.sync_threads()

                # 5a-ii. SHARED disjoint 8->16 merge
                b16_0 = (tid // 8) % 4
                r8_0 = (tid // 32) * 2
                c8_0 = tid % 8
                base16_0 = b16_0 * 16
                inv_acc = 0.0
                inv_acc2 = 0.0
                if vector_gate:
                    t0_r_off = (b16_0 // 2) * 8
                    t0_c_off = 32 + (b16_0 % 2) * 16 + c8_0
                    t1_c_base = 32 + (b16_0 % 2) * 16 + 8
                    for m8 in T.serial(8):
                        t8_c = G_s[t0_r_off + m8, t0_c_off]
                        inv_acc = inv_acc + G_s[base16_0 + 8 + r8_0, base16_0 + m8] * t8_c
                        inv_acc2 = inv_acc2 + G_s[base16_0 + 8 + r8_0 + 1, base16_0 + m8] * t8_c
                    G_s[16 + r8_0, 32 + b16_0 * 8 + c8_0] = inv_acc
                    G_s[16 + r8_0 + 1, 32 + b16_0 * 8 + c8_0] = inv_acc2
                else:
                    for m8 in T.serial(8):
                        t8_c = Inv_t[m8, base16_0 + c8_0]
                        inv_acc = inv_acc + T.Cast(accum, M1_sh[base16_0 + 8 + r8_0, base16_0 + m8]) * t8_c
                        inv_acc2 = inv_acc2 + T.Cast(accum, M1_sh[base16_0 + 8 + r8_0 + 1, base16_0 + m8]) * t8_c
                    Inv_a[r8_0, b16_0 * 8 + c8_0] = inv_acc
                    Inv_a[r8_0 + 1, b16_0 * 8 + c8_0] = inv_acc2
                T.sync_threads()
                inv_acc = 0.0
                inv_acc2 = 0.0
                if vector_gate:
                    for m8 in T.serial(8):
                        a8_c = G_s[16 + m8, 32 + b16_0 * 8 + c8_0]
                        inv_acc = inv_acc - G_s[t0_r_off + r8_0, t1_c_base + m8] * a8_c
                        inv_acc2 = inv_acc2 - G_s[t0_r_off + r8_0 + 1, t1_c_base + m8] * a8_c
                else:
                    for m8 in T.serial(8):
                        a8_c = Inv_a[m8, b16_0 * 8 + c8_0]
                        inv_acc = inv_acc - Inv_t[r8_0, base16_0 + 8 + m8] * a8_c
                        inv_acc2 = inv_acc2 - Inv_t[r8_0 + 1, base16_0 + 8 + m8] * a8_c
                T_sh[base16_0 + 8 + r8_0, base16_0 + c8_0] = T.Cast(ts, inv_acc)
                T_sh[base16_0 + 8 + r8_0 + 1, base16_0 + c8_0] = T.Cast(ts, inv_acc2)
                if vector_gate:
                    for i, j in T.Parallel(64, 64):
                        is_off16 = (((i >> 4) == 1) & ((j >> 4) == 0)) | (((i >> 4) == 3) & ((j >> 4) == 2))
                        M0_sh[i, j] = T.Cast(ts, T.if_then_else(is_off16, G_s[i, j], 0.0))
                T.sync_threads()

                # 5b & 5c. 100% SHARED tcgen05 16->32 and 32->64 merges (4 MMAs)
                T.tcgen05_gemm(M0_sh, T_sh, A_tmem, clear_accum=True, mbar=mbar_i0[0])
                T.mbarrier_wait_parity(mbar_i0[0], p_loop)
                T.copy(A_tmem, F0)
                for i, j in T.Parallel(64, 64):
                    M0_sh[i, j] = T.Cast(ts, -F0[i, j])
                T.sync_threads()
                T.tcgen05_gemm(T_sh, M0_sh, A_tmem, clear_accum=True, mbar=mbar_i1[0])
                T.mbarrier_wait_parity(mbar_i1[0], p_loop)
                T.copy(A_tmem, F0)
                for i, j in T.Parallel(64, 64):
                    M0_sh[i, j] = T.Cast(ts, T.Cast(accum, T_sh[i, j]) + F0[i, j])
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    if vector_gate:
                        T_sh[i, j] = T.Cast(ts, T.if_then_else((i >= 32) & (j < 32), G_s[i, j], 0.0))
                    else:
                        T_sh[i, j] = T.if_then_else((i >= 32) & (j < 32), M1_sh[i, j], T.Cast(ts, 0.0))
                T.sync_threads()
                T.tcgen05_gemm(T_sh, M0_sh, A_tmem, clear_accum=True, mbar=mbar_i2[0])
                T.mbarrier_wait_parity(mbar_i2[0], p_loop)
                T.copy(A_tmem, F0)
                for i, j in T.Parallel(64, 64):
                    T_sh[i, j] = T.Cast(ts, -F0[i, j])
                T.sync_threads()
                T.tcgen05_gemm(M0_sh, T_sh, A_tmem, clear_accum=True, mbar=mbar_i3[0])
                T.mbarrier_wait_parity(mbar_i3[0], p_loop)
                T.copy(A_tmem, F0)
                for i, j in T.Parallel(64, 64):
                    t_val = T.Cast(accum, M0_sh[i, j]) + F0[i, j]
                    if vector_gate:
                        T_sh[i, j] = T.Cast(ts, t_val)
                        F1[i, j] = t_val * aux_a[0, j]
                    else:
                        F0[i, j] = t_val
                        M1_sh[i, j] = T.Cast(ts, t_val)
                        T_sh[i, j] = T.Cast(ts, t_val * aux_a[1, j])
                T.sync_threads()

                # 6. SHARED W = T_sh @ R0_sh / R1_sh overlapped with T_mat STG.128
                T.tcgen05_gemm(T_sh, R0_sh, A_tmem, clear_accum=True, mbar=mbar_w0[0])
                T.tcgen05_gemm(T_sh, R1_sh, B_tmem, clear_accum=True, mbar=mbar_w1[0])
                if vector_gate:
                    for i, j in T.Parallel(64, 64):
                        T_mat[bx, hx, t_base + i, j] = T_sh[i, j]
                        if s_aligned:
                            M0_sh[i, j] = V[bx, hx, t_base + i, j]
                        else:
                            M0_sh[i, j] = T.if_then_else(
                                aux_i32_sh[1, i] != 0, V[bx, hx, T.min(t_base + i, S - 1), j], T.Cast(ts, 0.0)
                            )
                else:
                    for i, j in T.Parallel(64, 64):
                        T_mat[bx, hx, t_base + i, j] = M1_sh[i, j]
                        M0_sh[i, j] = T.Cast(ts, F0[i, j] * aux_a[0, j])
                T.mbarrier_wait_parity(mbar_w0[0], p_loop)
                T.mbarrier_wait_parity(mbar_w1[0], p_loop)
                T.sync_threads()

                # 7. Emit W & U = T_u @ V
                if vector_gate:
                    T.copy(A_tmem, F0)
                    for i, d in T.Parallel(64, 64):
                        T_sh[i, d] = T.Cast(ts, F1[i, d])
                        R0_sh[i, d] = T.Cast(ts, F0[i, d])
                    T.copy(B_tmem, F1)
                    for i, d in T.Parallel(64, 64):
                        R1_sh[i, d] = T.Cast(ts, F1[i, d])
                    T.sync_threads()
                    T.tcgen05_gemm(T_sh, M0_sh, A_tmem, clear_accum=True, mbar=mbar_u0[0])
                    for i, d in T.Parallel(64, 64):
                        W[bx, hx, t_base + i, d] = R0_sh[i, d]
                        W[bx, hx, t_base + i, 64 + d] = R1_sh[i, d]
                    T.mbarrier_wait_parity(mbar_u0[0], p_loop)
                    T.sync_threads()
                    T.copy(A_tmem, F0)
                    for i, d in T.Parallel(64, 64):
                        R0_sh[i, d] = T.Cast(ts, F0[i, d])
                        if s_aligned:
                            M0_sh[i, d] = V[bx, hx, t_base + i, 64 + d]
                        else:
                            M0_sh[i, d] = T.if_then_else(
                                aux_i32_sh[1, i] != 0, V[bx, hx, T.min(t_base + i, S - 1), 64 + d], T.Cast(ts, 0.0)
                            )
                    T.sync_threads()
                    T.tcgen05_gemm(T_sh, M0_sh, B_tmem, clear_accum=True, mbar=mbar_u1[0])
                    for i, d in T.Parallel(64, 64):
                        U[bx, hx, t_base + i, d] = R0_sh[i, d]
                    T.mbarrier_wait_parity(mbar_u1[0], p_loop)
                    T.sync_threads()
                    T.copy(B_tmem, F1)
                    for i, d in T.Parallel(64, 64):
                        R1_sh[i, d] = T.Cast(ts, F1[i, d])
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        U[bx, hx, t_base + i, 64 + d] = R1_sh[i, d]
                else:
                    T.copy(A_tmem, F0)
                    for i, d in T.Parallel(64, 64):
                        T_sh[i, d] = T.Cast(ts, F0[i, d])
                    T.copy(B_tmem, F0)
                    for i, d in T.Parallel(64, 64):
                        M1_sh[i, d] = T.Cast(ts, F0[i, d])
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        W[bx, hx, t_base + i, d] = T_sh[i, d]
                        W[bx, hx, t_base + i, 64 + d] = M1_sh[i, d]
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        if s_aligned:
                            T_sh[i, d] = V[bx, t_base + i, hx, d]
                            M1_sh[i, d] = V[bx, t_base + i, hx, 64 + d]
                        else:
                            t = t_base + i
                            in_b = t < S
                            tc = T.min(t, S - 1)
                            T_sh[i, d] = T.if_then_else(in_b, V[bx, tc, hx, d], T.Cast(ts, 0.0))
                            M1_sh[i, d] = T.if_then_else(in_b, V[bx, tc, hx, 64 + d], T.Cast(ts, 0.0))
                    T.sync_threads()
                    T.tcgen05_gemm(M0_sh, T_sh, A_tmem, clear_accum=True, mbar=mbar_u0[0])
                    T.tcgen05_gemm(M0_sh, M1_sh, B_tmem, clear_accum=True, mbar=mbar_u1[0])
                    if ratio > 1:
                        if tid < 64:
                            t = t_base + tid
                            in_b = t < S
                            tc = T.min(t, S - 1)
                            aux_a[0, tid] = T.if_then_else(in_b, T.Cast(accum, Beta[bx, tc, hx_next]), 0.0)
                            if use_decay:
                                aux_a[1, tid] = T.if_then_else(in_b, T.Cast(accum, Decay[bx, tc, hx_next]), 0.0)
                            else:
                                aux_a[1, tid] = 0.0
                    T.mbarrier_wait_parity(mbar_u0[0], p_loop)
                    T.mbarrier_wait_parity(mbar_u1[0], p_loop)
                    T.copy(A_tmem, F0)
                    for i, d in T.Parallel(64, 64):
                        M1_sh[i, d] = T.Cast(ts, F0[i, d])
                    T.copy(B_tmem, F0)
                    for i, d in T.Parallel(64, 64):
                        M0_sh[i, d] = T.Cast(ts, F0[i, d])
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        U[bx, hx, t_base + i, d] = M1_sh[i, d]
                        U[bx, hx, t_base + i, 64 + d] = M0_sh[i, d]
                    if ratio > 1:
                        T.sync_threads()
                p_loop = p_loop ^ 1

    return chunk_wy_prep_sm100


# ==============================================================================
# STAGE 2: UNIFIED SM100 BV=32 INTER-CHUNK STATE RECURRENCE
# ==============================================================================


def make_chunk_state_recurrence_sm100_prim_func(
    batch: int,
    seq_len: int,
    num_value_heads: int,
    use_decay: bool,
    dtype,
    *,
    qk_head_dim: int = 128,
    v_head_dim: int = 128,
    block_t: int = 64,
    num_qk_heads: int | None = None,
    vector_gate: bool = False,
    chunks_per_out: int = 1,
    emit_post_h: bool = False,
    use_seg: bool = False,
    threads: int = 128,
):
    """Blackwell SM100 Stage 2: unified ``BV=32`` atomic-free 4-CTA/head recurrence (bf16 states)."""
    ts, accum = _dtype_str(dtype), "float32"
    B, S, Hv, Kd, Vd = int(batch), int(seq_len), int(num_value_heads), int(qk_head_dim), int(v_head_dim)
    Hq, BT, CPO = (int(num_qk_heads) if num_qk_heads is not None else Hv), int(block_t), int(chunks_per_out)
    ratio = Hv // Hq
    _validate_sm100_128(
        ts=ts, block_t=BT, k_dim=Kd, v_dim=Vd, vector_gate=vector_gate, name="chunk_state_recurrence_sm100"
    )
    NC = (S + BT - 1) // BT
    NC_out, S_pad, H_pad = (NC + CPO - 1) // CPO, NC * BT, NC * Kd
    log2e, exp_cap_log2, BV32 = _LOG2E, _EXP_CAP * _LOG2E, 32
    g_cs_shape = (B, Hv, S_pad, 128) if vector_gate else (B, Hv, S_pad)
    lr_shape = (B, S_pad) if (vector_gate and use_seg) else (B, Hv, S_pad, 128)
    lr_dtype = "int32" if (vector_gate and use_seg) else ts
    post_shape = (B * NC_out, Hv, 128, 128) if (vector_gate and emit_post_h) else (1, 1, 1, 1)

    @T.prim_func
    def chunk_state_recurrence_sm100_bv32(
        W: T.Tensor((B, Hv, S_pad, 128), ts),
        U: T.Tensor((B, Hv, S_pad, 128), ts),
        K_hat: T.Tensor((B, Hq, S_pad, 128), ts),
        G_cs: T.Tensor(g_cs_shape, accum),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        H0: T.Tensor((B, Hv, 128, 128), accum),
        Hf: T.Tensor((B, Hv, 128, 128), accum),
        PrevH: T.Tensor((B, Hv, H_pad, 128), ts),
        V_new_all: T.Tensor((B, Hv, S_pad, 128), ts),
        PostH: T.Tensor(post_shape, accum),
    ):
        with T.Kernel(Vd // BV32, Hv, B, threads=threads) as (vbx, hx, bx):
            v_base = vbx * BV32
            qh = hx // ratio
            W_sh = T.alloc_shared((64, 128), ts)
            K_sh = T.alloc_shared((64, 128), ts)
            K_pre_sh = T.alloc_shared((64, 128), ts)
            H_sh = T.alloc_shared((128, BV32), ts)
            V_sh = T.alloc_shared((64, BV32), ts)
            U_sh = T.alloc_shared((64, BV32), ts)
            if vector_gate:
                G0_sh = T.alloc_shared((64, 64), accum)
                G1_sh = T.alloc_shared((64, 64), accum)
                aux_s = T.alloc_shared((2, 128), accum)
                if use_seg:
                    aux_i32 = T.alloc_shared((4, 64), "int32")
                    keep_st_v = T.alloc_var(accum)
                    keep_st_v = 1.0
            else:
                aux_s = T.alloc_shared((4, 64), accum)
                g_end_l2 = T.alloc_var(accum)
                g_end_exp = T.alloc_var(accum)
            H_frag = T.alloc_fragment((128, BV32), accum)
            VP_frag = T.alloc_fragment((64, BV32), accum)

            for i, j in T.Parallel(128, BV32):
                hv = H0[bx, hx, i, v_base + j]
                H_frag[i, j] = hv
                if not vector_gate:
                    H_sh[i, j] = T.Cast(ts, hv)
            for i, d in T.Parallel(64, 128):
                W_sh[i, d] = W[bx, hx, i, d]
                K_pre_sh[i, d] = K_hat[bx, qh, i, d]
            for i, j in T.Parallel(64, BV32):
                U_sh[i, j] = U[bx, hx, i, v_base + j]
            if vector_gate:
                for i, d in T.Parallel(64, 64):
                    G0_sh[i, d] = G_cs[bx, hx, i, d]
                    G1_sh[i, d] = G_cs[bx, hx, i, 64 + d]
                if use_seg:
                    for i in T.Parallel(64):
                        aux_i32[0, i] = LocalRun[bx, i]
            elif use_decay:
                g_end_l2 = G_cs[bx, hx, 63] * log2e
                g_end_exp = T.exp2(T.min(g_end_l2, exp_cap_log2))
                for i in T.Parallel(64):
                    aux_s[0, i] = T.exp2(T.min(g_end_l2 - G_cs[bx, hx, i] * log2e, exp_cap_log2))
            else:
                g_end_exp = 1.0
            T.sync_threads()

            for cx in T.serial(NC):
                t_base = cx * 64
                h_base = cx * 128
                next_t = t_base + 64 if vector_gate else T.min(cx + 1, NC - 1) * 64
                if vector_gate:
                    for i, j in T.Parallel(128, BV32):
                        H_sh[i, j] = T.Cast(ts, H_frag[i, j])
                    for d in T.Parallel(64):
                        aux_s[0, d] = T.exp2(T.min(G0_sh[63, d], 0.0) * log2e)
                        aux_s[0, 64 + d] = T.exp2(T.min(G1_sh[63, d], 0.0) * log2e)
                    T.sync_threads()

                T.clear(VP_frag)
                T.gemm(W_sh, H_sh, VP_frag)
                for i, j in T.Parallel(128, BV32):
                    PrevH[bx, hx, h_base + i, v_base + j] = H_sh[i, j]
                if vector_gate and use_seg:
                    keep_st_v = T.if_then_else(aux_i32[0, 63] == 0, 1.0, 0.0)
                for i, j in T.Parallel(64, BV32):
                    vp = VP_frag[i, j]
                    if vector_gate and use_seg:
                        vp = T.if_then_else(aux_i32[0, i] == 0, vp, 0.0)
                    V_sh[i, j] = T.Cast(ts, T.Cast(accum, U_sh[i, j]) - vp)
                if vector_gate:
                    for i, d in T.Parallel(64, 64):
                        kv0 = T.Cast(accum, K_pre_sh[i, d]) * T.exp2(T.min(G0_sh[63, d] - G0_sh[i, d], 0.0) * log2e)
                        kv1 = T.Cast(accum, K_pre_sh[i, 64 + d]) * T.exp2(T.min(G1_sh[63, d] - G1_sh[i, d], 0.0) * log2e)
                        if use_seg:
                            in_last = aux_i32[0, i] == aux_i32[0, 63]
                            kv0 = T.if_then_else(in_last, kv0, 0.0)
                            kv1 = T.if_then_else(in_last, kv1, 0.0)
                        K_sh[i, d] = T.Cast(ts, kv0)
                        K_sh[i, 64 + d] = T.Cast(ts, kv1)
                elif use_decay:
                    for i, d in T.Parallel(64, 128):
                        K_sh[i, d] = T.Cast(ts, T.Cast(accum, K_pre_sh[i, d]) * aux_s[0, i])
                else:
                    for i, d in T.Parallel(64, 128):
                        K_sh[i, d] = K_pre_sh[i, d]
                T.sync_threads()

                if vector_gate:
                    # KDA's two FP32 decay tiles make the raw-input refill
                    # expensive. Overlap it with the update from K_sh and V_sh.
                    # Scalar GDR keeps the cheaper synchronous schedule below.
                    if cx + 1 < NC:
                        T.async_copy(W[bx, hx, next_t : next_t + 64, 0:128], W_sh)
                        T.async_copy(U[bx, hx, next_t : next_t + 64, v_base : v_base + BV32], U_sh)
                        T.async_copy(K_hat[bx, qh, next_t : next_t + 64, 0:128], K_pre_sh)
                        T.async_copy(G_cs[bx, hx, next_t : next_t + 64, 0:64], G0_sh)
                        T.async_copy(G_cs[bx, hx, next_t : next_t + 64, 64:128], G1_sh)
                        if use_seg:
                            for i in T.Parallel(64):
                                aux_i32[0, i] = LocalRun[bx, next_t + i]
                    for i, j in T.Parallel(128, BV32):
                        dec = aux_s[0, i]
                        if use_seg:
                            dec = dec * keep_st_v
                        H_frag[i, j] = H_frag[i, j] * dec
                elif use_decay:
                    for i, j in T.Parallel(128, BV32):
                        H_frag[i, j] = H_frag[i, j] * g_end_exp
                T.gemm(K_sh, V_sh, H_frag, transpose_A=True)
                if not vector_gate:
                    for i, j in T.Parallel(128, BV32):
                        H_sh[i, j] = T.Cast(ts, H_frag[i, j])
                for i, j in T.Parallel(64, BV32):
                    V_new_all[bx, hx, t_base + i, v_base + j] = V_sh[i, j]
                    if not vector_gate:
                        U_sh[i, j] = U[bx, hx, next_t + i, v_base + j]
                if vector_gate:
                    if emit_post_h:
                        c_out = cx // CPO
                        for _emit in T.serial(T.if_then_else(((cx + 1) % CPO == 0) | (cx == NC - 1), 1, 0)):
                            for i, j in T.Parallel(128, BV32):
                                PostH[bx * NC_out + c_out, hx, i, v_base + j] = H_frag[i, j]
                    T.ptx_wait_group(0)
                else:
                    for i, d in T.Parallel(64, 128):
                        W_sh[i, d] = W[bx, hx, next_t + i, d]
                        K_pre_sh[i, d] = K_hat[bx, qh, next_t + i, d]
                    if use_decay:
                        g_end_l2 = G_cs[bx, hx, next_t + 63] * log2e
                        g_end_exp = T.exp2(T.min(g_end_l2, exp_cap_log2))
                        for i in T.Parallel(64):
                            aux_s[0, i] = T.exp2(T.min(g_end_l2 - G_cs[bx, hx, next_t + i] * log2e, exp_cap_log2))
                T.sync_threads()

            for i, j in T.Parallel(128, BV32):
                Hf[bx, hx, i, v_base + j] = H_frag[i, j]

    return chunk_state_recurrence_sm100_bv32


# ==============================================================================
# STAGE 3: UNIFIED SM100 TMEM PARALLEL CHUNK OUTPUT (3 CTAs/SM)
# ==============================================================================


def make_chunk_output_sm100_prim_func(
    batch: int,
    seq_len: int,
    num_value_heads: int,
    use_decay: bool,
    dtype,
    *,
    qk_head_dim: int = 128,
    v_head_dim: int = 128,
    block_t: int = 64,
    num_qk_heads: int | None = None,
    vector_gate: bool = False,
    use_seg: bool = False,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Stage 3: unified ``O = Q_g @ PrevH + QK_m @ V_new``."""
    ts, accum = _dtype_str(dtype), "float32"
    B, S, Hv, Kd, Vd = int(batch), int(seq_len), int(num_value_heads), int(qk_head_dim), int(v_head_dim)
    Hq, BT = (int(num_qk_heads) if num_qk_heads is not None else Hv), int(block_t)
    ratio = Hv // Hq
    _validate_sm100_128(ts=ts, block_t=BT, k_dim=Kd, v_dim=Vd, vector_gate=vector_gate, name="chunk_output_sm100")
    NC = (S + BT - 1) // BT
    S_pad, H_pad, s_aligned = NC * BT, NC * Kd, (S % BT) == 0
    log2e, exp_cap_log2 = _LOG2E, _EXP_CAP * _LOG2E
    g_cs_shape = (B, Hv, S_pad, 128) if vector_gate else (B, Hv, S_pad)
    aqk_shape = (B, Hv, S_pad, 64) if vector_gate else (B, Hq, S_pad, 128)
    lr_shape = (B, S_pad) if (vector_gate and use_seg) else (B, Hq, S_pad, 128)
    lr_dtype = "int32" if (vector_gate and use_seg) else ts
    o_shape = (B, Hv, S, 128) if vector_gate else (B, S, Hv, 128)
    o_ts = accum if vector_gate else ts

    @T.prim_func
    def chunk_output_sm100(
        Q_hat: T.Tensor((B, Hq, S_pad, 128), ts),
        K_hat: T.Tensor((B, Hq, S_pad, 128), ts),
        G_cs: T.Tensor(g_cs_shape, accum),
        Attn_qk: T.Tensor(aqk_shape, ts),
        PrevH: T.Tensor((B, Hv, H_pad, 128), ts),
        V_new_all: T.Tensor((B, Hv, S_pad, 128), ts),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        O: T.Tensor(o_shape, o_ts),
    ):
        with T.Kernel(NC, Hq, B, threads=threads) as (cx, qh, bx):
            T.use_swizzle(panel_size=16)
            t_base = cx * 64
            h_base = cx * 128
            QK_sh = T.alloc_shared((64, 64), ts)
            Qg_sh = T.alloc_shared((64, 128), ts)
            H_sh = T.alloc_shared((128, 64), ts)
            V_sh = T.alloc_shared((64, 64), ts)
            if vector_gate:
                O_out_sh = T.alloc_shared((64, 64), accum)
                if use_seg:
                    aux_i32 = T.alloc_shared((4, 64), "int32")
            else:
                Q_sh = T.alloc_shared((64, 128), ts)
                O_stage_sh = T.alloc_shared((64, 64), ts)
                aux_g = T.alloc_shared((4, 64), accum)
                aux_e = T.alloc_shared((4, 64), accum)
                g_min_v = T.alloc_var(accum)
                g_max_v = T.alloc_var(accum)
                g_mid_v = T.alloc_var(accum)
                span_v = T.alloc_var(accum)
                mbar_qk = T.alloc_barrier(1)

            T0_tmem = T.alloc_tmem((64, 64), accum)
            T1_tmem = T.alloc_tmem((64, 64), accum)
            mbar_0 = T.alloc_barrier(1)
            mbar_1 = T.alloc_barrier(1)
            F0 = T.alloc_fragment((64, 64), accum)
            F1 = T.alloc_fragment((64, 64), accum)

            if not vector_gate:
                hx0 = qh * ratio
                for i, d in T.Parallel(64, 128):
                    Q_sh[i, d] = Q_hat[bx, qh, t_base + i, d]
                    Qg_sh[i, d] = K_hat[bx, qh, t_base + i, d]
                T.sync_threads()
                T.tcgen05_gemm(Q_sh, Qg_sh, T0_tmem, transpose_B=True, clear_accum=True, mbar=mbar_qk[0])
                if use_decay:
                    for i in T.Parallel(64):
                        g_l2 = G_cs[bx, hx0, t_base + i] * log2e
                        aux_g[0, i] = g_l2
                        aux_g[1, i] = T.exp2(T.min(g_l2, exp_cap_log2))
                T.mbarrier_wait_parity(mbar_qk[0], 0)
                T.copy(T0_tmem, F0)
                T.sync_threads()

            for r in T.serial(ratio):
                hx = qh * ratio + r
                hx_next = qh * ratio + T.min(r + 1, ratio - 1)
                if vector_gate:
                    if use_seg:
                        for i in T.Parallel(64):
                            aux_i32[0, i] = LocalRun[bx, t_base + i]
                    T.copy(Attn_qk[bx, hx, t_base : t_base + 64, 0:64], QK_sh)
                    T.copy(PrevH[bx, hx, h_base : h_base + 128, 0:64], H_sh)
                    for kb_q in T.serial(2):
                        kbo = kb_q * 64
                        T.copy(Q_hat[bx, qh, t_base : t_base + 64, kbo : kbo + 64], V_sh)
                        T.copy(G_cs[bx, hx, t_base : t_base + 64, kbo : kbo + 64], O_out_sh)
                        T.sync_threads()
                        for i, d in T.Parallel(64, 64):
                            qv = T.Cast(accum, V_sh[i, d]) * T.exp2(T.min(O_out_sh[i, d], 0.0) * log2e)
                            if use_seg:
                                qv = T.if_then_else(aux_i32[0, i] == 0, qv, 0.0)
                            Qg_sh[i, kbo + d] = T.Cast(ts, qv)
                        T.sync_threads()
                    T.copy(V_new_all[bx, hx, t_base : t_base + 64, 0:64], V_sh)
                else:
                    if use_decay:
                        g_min_v = _warp_min64(aux_g)
                        g_max_v = _warp_max64(aux_g)
                        span_v = g_max_v - g_min_v
                        g_mid_v = 0.5 * (g_min_v + g_max_v)
                        for i in T.Parallel(64):
                            aux_e[0, i] = T.exp2(T.max(T.min(aux_g[0, i] - g_mid_v, 115.0), -115.0))
                            aux_e[1, i] = T.exp2(T.max(T.min(g_mid_v - aux_g[0, i], 115.0), -115.0))
                        T.sync_threads()
                        if span_v <= 100.0:
                            for i, j in T.Parallel(64, 64):
                                QK_sh[i, j] = T.Cast(
                                    ts, T.if_then_else(i >= j, F0[i, j] * (aux_e[0, i] * aux_e[1, j]), 0.0)
                                )
                        else:
                            for i, j in T.Parallel(64, 64):
                                diff_l2 = T.max(T.min(aux_g[0, i] - aux_g[0, j], exp_cap_log2), -115.0)
                                QK_sh[i, j] = T.Cast(ts, T.if_then_else(i >= j, F0[i, j] * T.exp2(diff_l2), 0.0))
                        for i, d in T.Parallel(64, 128):
                            Qg_sh[i, d] = T.Cast(ts, T.Cast(accum, Q_sh[i, d]) * aux_g[1, i])
                    else:
                        for i, j in T.Parallel(64, 64):
                            QK_sh[i, j] = T.Cast(ts, T.if_then_else(i >= j, F0[i, j], 0.0))
                    for d, j in T.Parallel(128, 64):
                        H_sh[d, j] = PrevH[bx, hx, h_base + d, j]
                    for i, j in T.Parallel(64, 64):
                        V_sh[i, j] = V_new_all[bx, hx, t_base + i, j]
                T.sync_threads()

                # vb = 0 (parity 0)
                if vector_gate:
                    T.tcgen05_gemm(Qg_sh, H_sh, T0_tmem, clear_accum=True, mbar=mbar_0[0])
                    T.tcgen05_gemm(QK_sh, V_sh, T1_tmem, clear_accum=True, mbar=mbar_1[0])
                else:
                    if use_decay:
                        T.tcgen05_gemm(Qg_sh, H_sh, T1_tmem, clear_accum=True, mbar=mbar_0[0])
                    else:
                        T.tcgen05_gemm(Q_sh, H_sh, T1_tmem, clear_accum=True, mbar=mbar_0[0])
                    T.tcgen05_gemm(QK_sh, V_sh, T1_tmem, clear_accum=False, mbar=mbar_1[0])
                    for i, j in T.Parallel(64, 64):
                        O_stage_sh[i, j] = V_new_all[bx, hx, t_base + i, 64 + j]
                T.mbarrier_wait_parity(mbar_0[0], 0)
                T.mbarrier_wait_parity(mbar_1[0], 0)
                if vector_gate:
                    T.sync_threads()
                    T.copy(T0_tmem, F0)
                    T.copy(T1_tmem, F1)
                    for i, j in T.Parallel(64, 64):
                        O_out_sh[i, j] = F0[i, j] + F1[i, j]
                    T.copy(PrevH[bx, hx, h_base : h_base + 128, 64:128], H_sh)
                    T.copy(V_new_all[bx, hx, t_base : t_base + 64, 64:128], V_sh)
                else:
                    T.copy(T1_tmem, F1)
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        V_sh[i, j] = T.Cast(ts, F1[i, j])
                    for d, j in T.Parallel(128, 64):
                        H_sh[d, j] = PrevH[bx, hx, h_base + d, 64 + j]
                T.sync_threads()

                # vb = 1 (parity 1) overlapped with O[:, 0:64] STG.128
                if vector_gate:
                    T.tcgen05_gemm(Qg_sh, H_sh, T0_tmem, clear_accum=True, mbar=mbar_0[0])
                    T.tcgen05_gemm(QK_sh, V_sh, T1_tmem, clear_accum=True, mbar=mbar_1[0])
                    for i, j in T.Parallel(64, 64):
                        if s_aligned:
                            O[bx, hx, t_base + i, j] = O_out_sh[i, j]
                        elif (t_base + i) < S:
                            O[bx, hx, t_base + i, j] = O_out_sh[i, j]
                else:
                    if use_decay:
                        T.tcgen05_gemm(Qg_sh, H_sh, T1_tmem, clear_accum=True, mbar=mbar_0[0])
                    else:
                        T.tcgen05_gemm(Q_sh, H_sh, T1_tmem, clear_accum=True, mbar=mbar_0[0])
                    T.tcgen05_gemm(QK_sh, O_stage_sh, T1_tmem, clear_accum=False, mbar=mbar_1[0])
                    for i, j in T.Parallel(64, 64):
                        if s_aligned:
                            O[bx, t_base + i, hx, j] = V_sh[i, j]
                        elif (t_base + i) < S:
                            O[bx, t_base + i, hx, j] = V_sh[i, j]
                    if use_decay and (ratio > 1):
                        for i in T.Parallel(64):
                            g_l2 = G_cs[bx, hx_next, t_base + i] * log2e
                            aux_g[0, i] = g_l2
                            aux_g[1, i] = T.exp2(T.min(g_l2, exp_cap_log2))
                T.mbarrier_wait_parity(mbar_0[0], 1)
                T.mbarrier_wait_parity(mbar_1[0], 1)
                if vector_gate:
                    T.sync_threads()
                    T.copy(T0_tmem, F0)
                    T.copy(T1_tmem, F1)
                    for i, j in T.Parallel(64, 64):
                        O_out_sh[i, j] = F0[i, j] + F1[i, j]
                    T.sync_threads()
                    if s_aligned:
                        T.copy(O_out_sh, O[bx, hx, t_base : t_base + 64, 64:128])
                    else:
                        for i, j in T.Parallel(64, 64):
                            if (t_base + i) < S:
                                O[bx, hx, t_base + i, 64 + j] = O_out_sh[i, j]
                else:
                    T.copy(T1_tmem, F1)
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        O_stage_sh[i, j] = T.Cast(ts, F1[i, j])
                    T.sync_threads()
                    for i, j in T.Parallel(64, 64):
                        if s_aligned:
                            O[bx, t_base + i, hx, 64 + j] = O_stage_sh[i, j]
                        elif (t_base + i) < S:
                            O[bx, t_base + i, hx, 64 + j] = O_stage_sh[i, j]
                    if ratio > 1:
                        T.sync_threads()

    return chunk_output_sm100


# ==============================================================================
# STAGE 4: UNIFIED SM100 TMEM BACKWARD dH REVERSE RECURRENCE (BV=64)
# ==============================================================================


def make_chunk_bwd_dh_sm100_prim_func(
    batch: int,
    seq_len: int,
    num_value_heads: int,
    use_decay: bool,
    dtype,
    *,
    qk_head_dim: int = 128,
    v_head_dim: int = 128,
    block_t: int = 64,
    num_qk_heads: int | None = None,
    vector_gate: bool = False,
    chunks_per_out: int = 1,
    use_seg: bool = False,
    use_post_grad: bool = False,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Stage 4: unified reverse recurrence for ``(dH, dV_new, dH0)``."""
    ts, accum = _dtype_str(dtype), "float32"
    B, S, Hv, Kd, Vd = int(batch), int(seq_len), int(num_value_heads), int(qk_head_dim), int(v_head_dim)
    Hq, BT, CPO = (int(num_qk_heads) if num_qk_heads is not None else Hv), int(block_t), int(chunks_per_out)
    ratio = Hv // Hq
    _validate_sm100_128(ts=ts, block_t=BT, k_dim=Kd, v_dim=Vd, vector_gate=vector_gate, name="chunk_bwd_dh_sm100")
    NC = (S + BT - 1) // BT
    NC_out, S_pad, H_pad, s_aligned = (NC + CPO - 1) // CPO, NC * BT, NC * Kd, (S % BT) == 0
    log2e, exp_cap_log2 = _LOG2E, _EXP_CAP * _LOG2E
    g_cs_shape = (B, Hv, S_pad, 128) if vector_gate else (B, Hv, S_pad)
    aqk_shape = (B, Hv, S_pad, 64) if vector_gate else (B, Hq, S_pad, 128)
    lr_shape = (B, S_pad) if (vector_gate and use_seg) else (B, Hq, S_pad, 128)
    lr_dtype = "int32" if (vector_gate and use_seg) else ts
    do_shape = (B, Hv, S, 128) if vector_gate else (B, S, Hv, 128)
    dpost_shape = (B * NC_out, Hv, 128, 128) if (vector_gate and use_post_grad) else (B, Hv, 128, 128)

    @T.prim_func
    def chunk_bwd_dh_sm100(
        Q_hat: T.Tensor((B, Hq, S_pad, 128), ts),
        K_hat: T.Tensor((B, Hq, S_pad, 128), ts),
        W: T.Tensor((B, Hv, S_pad, 128), ts),
        G_cs: T.Tensor(g_cs_shape, accum),
        Attn_qk: T.Tensor(aqk_shape, ts),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        dO: T.Tensor(do_shape, ts),
        dHf: T.Tensor((B, Hv, 128, 128), accum),
        dPostH: T.Tensor(dpost_shape, accum),
        dH_all: T.Tensor((B, Hv, H_pad, 128), ts),
        dV_new_all: T.Tensor((B, Hv, S_pad, 128), ts),
        dH0: T.Tensor((B, Hv, 128, 128), accum),
    ):
        with T.Kernel(Vd // 64, Hv, B, threads=threads) as (vbx, hx, bx):
            T.use_swizzle(panel_size=16)
            v_base = vbx * 64
            qh = hx // ratio
            QK_sh = T.alloc_shared((64, 64), ts)
            dO_sh = T.alloc_shared((64, 64), ts)
            Qg0_sh = T.alloc_shared((64, 64), ts)
            Qg1_sh = T.alloc_shared((64, 64), ts)
            W0_sh = T.alloc_shared((64, 64), ts)
            W1_sh = T.alloc_shared((64, 64), ts)
            dVn_sh = T.alloc_shared((64, 64), ts)
            if vector_gate:
                dH_sh = T.alloc_shared((128, 64), ts)
                Kdec_sh = T.alloc_shared((64, 128), ts)
                Ktmp_sh = T.alloc_shared((64, 128), ts)
                Qtmp_sh = T.alloc_shared((64, 128), ts)
                G_sh = T.alloc_shared((64, 64), accum)
                G1_sh = T.alloc_shared((64, 64), accum)
                aux_dec = T.alloc_shared((4, 64), accum)
                if use_seg:
                    aux_i32 = T.alloc_shared((4, 64), "int32")
                    keep_st_v = T.alloc_var(accum)
                    keep_st_v = 1.0
                dVn_f = T.alloc_fragment((64, 64), accum)
            else:
                Q0_pre = T.alloc_shared((64, 64), ts)
                Q1_pre = T.alloc_shared((64, 64), ts)
                K0_sh = T.alloc_shared((64, 64), ts)
                K1_sh = T.alloc_shared((64, 64), ts)
                K0_pre = T.alloc_shared((64, 64), ts)
                K1_pre = T.alloc_shared((64, 64), ts)
                dO_pre = T.alloc_shared((64, 64), ts)
                dH1_sh = T.alloc_shared((64, 64), ts)
                aux_g = T.alloc_shared((4, 64), accum)
                aux_e = T.alloc_shared((4, 64), accum)
                QK_next_tmem = T.alloc_tmem((64, 64), accum)
                mbar_p0 = T.alloc_barrier(1)
                mbar_p1 = T.alloc_barrier(1)
                mbar_dv2 = T.alloc_barrier(1)
                mbar_qk0 = T.alloc_barrier(1)
                mbar_qk1 = T.alloc_barrier(1)
                g_end_exp = T.alloc_var(accum)
                g_min_v = T.alloc_var(accum)
                g_max_v = T.alloc_var(accum)
                g_mid_v = T.alloc_var(accum)
                span_v = T.alloc_var(accum)

            acc_tmem = T.alloc_tmem((64, 64), accum)
            acc2_tmem = T.alloc_tmem((64, 64), accum)
            mbar_dv0 = T.alloc_barrier(1)
            mbar_dv1 = T.alloc_barrier(1)
            mbar_dh0a = T.alloc_barrier(1)
            mbar_dh0b = T.alloc_barrier(1)
            mbar_dh1a = T.alloc_barrier(1)
            mbar_dh1b = T.alloc_barrier(1)
            p_loop = T.alloc_var("int32")
            p_loop = 0
            dH0_f = T.alloc_fragment((64, 64), accum)
            dH1_f = T.alloc_fragment((64, 64), accum)
            Tmp_f = T.alloc_fragment((64, 64), accum)

            t_last = (NC - 1) * 64
            if vector_gate:
                T.copy(dHf[bx, hx, 0:64, v_base : v_base + 64], G_sh)
                T.copy(dHf[bx, hx, 64:128, v_base : v_base + 64], G1_sh)
                T.sync_threads()
                for i, j in T.Parallel(64, 64):
                    dH0_f[i, j] = G_sh[i, j]
                    dH1_f[i, j] = G1_sh[i, j]
                T.sync_threads()
                T.copy(G_cs[bx, hx, t_last : t_last + 64, 0:64], G_sh)
                T.copy(G_cs[bx, hx, t_last : t_last + 64, 64:128], G1_sh)
                T.copy(K_hat[bx, qh, t_last : t_last + 64, 0:128], Ktmp_sh)
                T.copy(Q_hat[bx, qh, t_last : t_last + 64, 0:128], Qtmp_sh)
                T.copy(W[bx, hx, t_last : t_last + 64, 0:64], W0_sh)
                T.copy(W[bx, hx, t_last : t_last + 64, 64:128], W1_sh)
                T.copy(Attn_qk[bx, hx, t_last : t_last + 64, 0:64], QK_sh)
                if s_aligned:
                    T.copy(dO[bx, hx, t_last : t_last + 64, v_base : v_base + 64], dO_sh)
                else:
                    for i, j in T.Parallel(64, 64):
                        t = t_last + i
                        dO_sh[i, j] = T.if_then_else(t < S, dO[bx, hx, T.min(t, S - 1), v_base + j], T.Cast(ts, 0.0))
                if use_seg:
                    for i in T.Parallel(64):
                        aux_i32[0, i] = LocalRun[bx, t_last + i]
                T.sync_threads()
            else:
                if use_decay:
                    for i in T.Parallel(64):
                        aux_g[0, i] = G_cs[bx, hx, t_last + i] * log2e
                for i, d in T.Parallel(64, 64):
                    Q0_pre[i, d] = Q_hat[bx, qh, t_last + i, d]
                    K0_pre[i, d] = K_hat[bx, qh, t_last + i, d]
                    Q1_pre[i, d] = Q_hat[bx, qh, t_last + i, 64 + d]
                    K1_pre[i, d] = K_hat[bx, qh, t_last + i, 64 + d]
                    if s_aligned:
                        dO_pre[i, d] = dO[bx, t_last + i, hx, v_base + d]
                    else:
                        t = t_last + i
                        dO_pre[i, d] = T.if_then_else(t < S, dO[bx, T.min(t, S - 1), hx, v_base + d], T.Cast(ts, 0.0))
                    dH0_f[i, d] = dHf[bx, hx, i, v_base + d]
                    dH1_f[i, d] = dHf[bx, hx, 64 + i, v_base + d]
                T.sync_threads()
                T.tcgen05_gemm(Q0_pre, K0_pre, QK_next_tmem, transpose_B=True, clear_accum=True, mbar=mbar_p0[0])
                T.tcgen05_gemm(Q1_pre, K1_pre, QK_next_tmem, transpose_B=True, clear_accum=False, mbar=mbar_p1[0])
                T.mbarrier_wait_parity(mbar_p0[0], 0)
                T.mbarrier_wait_parity(mbar_p1[0], 0)
                T.sync_threads()

            for c_rev in T.serial(NC):
                cx = NC - 1 - c_rev
                t_base = cx * 64
                h_base = cx * 128
                prev_t = T.max(cx - 1, 0) * 64

                if vector_gate:
                    if use_post_grad:
                        c_out = cx // CPO
                        for _pg in T.serial(T.if_then_else(((cx + 1) % CPO == 0) | (cx == NC - 1), 1, 0)):
                            for i, j in T.Parallel(64, 64):
                                dH0_f[i, j] = dH0_f[i, j] + dPostH[bx * NC_out + c_out, hx, i, v_base + j]
                                dH1_f[i, j] = dH1_f[i, j] + dPostH[bx * NC_out + c_out, hx, 64 + i, v_base + j]
                    for d in T.Parallel(64):
                        aux_dec[0, d] = G_sh[63, d]
                        aux_dec[1, d] = G1_sh[63, d]
                        aux_dec[2, d] = T.exp2(T.min(G_sh[63, d], 0.0) * log2e)
                        aux_dec[3, d] = T.exp2(T.min(G1_sh[63, d], 0.0) * log2e)
                    for i, j in T.Parallel(64, 64):
                        dH_sh[i, j] = T.Cast(ts, dH0_f[i, j])
                        dH_sh[64 + i, j] = T.Cast(ts, dH1_f[i, j])
                    if use_seg:
                        keep_st_v = T.if_then_else(aux_i32[0, 63] == 0, 1.0, 0.0)
                    T.sync_threads()
                    lane = T.get_thread_binding(0) % 32
                    lo = T.min(aux_dec[0, lane], aux_dec[0, lane + 32])
                    hi = T.min(aux_dec[1, lane], aux_dec[1, lane + 32])
                    fast_eg = T.warp_reduce_min(T.min(lo, hi)) >= -70.0
                    for i, d in T.Parallel(64, 64):
                        eg0 = T.exp2(T.min(G_sh[i, d], 0.0) * log2e)
                        eg1 = T.exp2(T.min(G1_sh[i, d], 0.0) * log2e)
                        dk0 = T.if_then_else(
                            fast_eg,
                            T.min(aux_dec[2, d] / eg0, 1.0),
                            T.exp2(T.min(aux_dec[0, d] - G_sh[i, d], 0.0) * log2e),
                        )
                        dk1 = T.if_then_else(
                            fast_eg,
                            T.min(aux_dec[3, d] / eg1, 1.0),
                            T.exp2(T.min(aux_dec[1, d] - G1_sh[i, d], 0.0) * log2e),
                        )
                        kv0 = T.Cast(accum, Ktmp_sh[i, d]) * dk0
                        kv1 = T.Cast(accum, Ktmp_sh[i, 64 + d]) * dk1
                        qv0 = T.Cast(accum, Qtmp_sh[i, d]) * eg0
                        qv1 = T.Cast(accum, Qtmp_sh[i, 64 + d]) * eg1
                        if use_seg:
                            in_last = aux_i32[0, i] == aux_i32[0, 63]
                            use_st = aux_i32[0, i] == 0
                            kv0 = T.if_then_else(in_last, kv0, 0.0)
                            kv1 = T.if_then_else(in_last, kv1, 0.0)
                            qv0 = T.if_then_else(use_st, qv0, 0.0)
                            qv1 = T.if_then_else(use_st, qv1, 0.0)
                        Kdec_sh[i, d] = T.Cast(ts, kv0)
                        Kdec_sh[i, 64 + d] = T.Cast(ts, kv1)
                        Qg0_sh[i, d] = T.Cast(ts, qv0)
                        Qg1_sh[i, d] = T.Cast(ts, qv1)
                else:
                    if use_decay:
                        g_end_exp = T.exp2(T.min(aux_g[0, 63], exp_cap_log2))
                        g_min_v = _warp_min64(aux_g)
                        g_max_v = _warp_max64(aux_g)
                        span_v = g_max_v - g_min_v
                        g_mid_v = 0.5 * (g_min_v + g_max_v)
                        for i in T.Parallel(64):
                            aux_e[0, i] = T.exp2(T.min(aux_g[0, i], exp_cap_log2))
                            aux_e[1, i] = T.exp2(T.min(aux_g[0, 63] - aux_g[0, i], exp_cap_log2))
                            aux_e[2, i] = T.exp2(T.max(T.min(aux_g[0, i] - g_mid_v, 115.0), -115.0))
                            aux_e[3, i] = T.exp2(T.max(T.min(g_mid_v - aux_g[0, i], 115.0), -115.0))
                        T.sync_threads()
                    else:
                        g_end_exp = 1.0
                    T.copy(QK_next_tmem, Tmp_f)
                    if use_decay:
                        if span_v <= 100.0:
                            for i, j in T.Parallel(64, 64):
                                QK_sh[i, j] = T.Cast(
                                    ts, T.if_then_else(i >= j, Tmp_f[i, j] * (aux_e[2, i] * aux_e[3, j]), 0.0)
                                )
                        else:
                            for i, j in T.Parallel(64, 64):
                                diff_l2 = T.max(T.min(aux_g[0, i] - aux_g[0, j], exp_cap_log2), -115.0)
                                QK_sh[i, j] = T.Cast(ts, T.if_then_else(i >= j, Tmp_f[i, j] * T.exp2(diff_l2), 0.0))
                        for i, d in T.Parallel(64, 64):
                            K0_sh[i, d] = T.Cast(ts, T.Cast(accum, K0_pre[i, d]) * aux_e[1, i])
                            Qg0_sh[i, d] = T.Cast(ts, T.Cast(accum, Q0_pre[i, d]) * aux_e[0, i])
                            K1_sh[i, d] = T.Cast(ts, T.Cast(accum, K1_pre[i, d]) * aux_e[1, i])
                            Qg1_sh[i, d] = T.Cast(ts, T.Cast(accum, Q1_pre[i, d]) * aux_e[0, i])
                    else:
                        for i, j in T.Parallel(64, 64):
                            QK_sh[i, j] = T.Cast(ts, T.if_then_else(i >= j, Tmp_f[i, j], 0.0))
                            K0_sh[i, j] = K0_pre[i, j]
                            Qg0_sh[i, j] = Q0_pre[i, j]
                            K1_sh[i, j] = K1_pre[i, j]
                            Qg1_sh[i, j] = Q1_pre[i, j]
                    for i, j in T.Parallel(64, 64):
                        dO_sh[i, j] = dO_pre[i, j]
                        dVn_sh[i, j] = T.Cast(ts, dH0_f[i, j])
                        dH1_sh[i, j] = T.Cast(ts, dH1_f[i, j])
                T.sync_threads()

                # Wave A: dV_new = QK^T @ dO + K_dec @ dH overlapped with dH_all STG.128
                T.tcgen05_gemm(QK_sh, dO_sh, acc_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dv0[0])
                if vector_gate:
                    T.tcgen05_gemm(Kdec_sh, dH_sh, acc2_tmem, clear_accum=True, mbar=mbar_dv1[0])
                    # G, K and Q are dead after the preceding CTA barrier.
                    # Keep dO, QK, W and the current run IDs live for wave B.
                    if cx > 0:
                        T.async_copy(G_cs[bx, hx, prev_t : prev_t + 64, 0:64], G_sh)
                        T.async_copy(G_cs[bx, hx, prev_t : prev_t + 64, 64:128], G1_sh)
                        T.async_copy(K_hat[bx, qh, prev_t : prev_t + 64, 0:128], Ktmp_sh)
                        T.async_copy(Q_hat[bx, qh, prev_t : prev_t + 64, 0:128], Qtmp_sh)
                    for i, j in T.Parallel(128, 64):
                        dH_all[bx, hx, h_base + i, v_base + j] = dH_sh[i, j]
                    for i, j in T.Parallel(64, 64):
                        dec0 = aux_dec[2, i]
                        dec1 = aux_dec[3, i]
                        if use_seg:
                            dec0 = dec0 * keep_st_v
                            dec1 = dec1 * keep_st_v
                        dH0_f[i, j] = dH0_f[i, j] * dec0
                        dH1_f[i, j] = dH1_f[i, j] * dec1
                else:
                    T.tcgen05_gemm(K0_sh, dVn_sh, acc_tmem, clear_accum=False, mbar=mbar_dv1[0])
                    T.tcgen05_gemm(K1_sh, dH1_sh, acc_tmem, clear_accum=False, mbar=mbar_dv2[0])
                    # Preserve scalar GDR's synchronous refill and decay ordering.
                    for i, d in T.Parallel(64, 64):
                        dH_all[bx, hx, h_base + i, v_base + d] = dVn_sh[i, d]
                        dH_all[bx, hx, h_base + 64 + i, v_base + d] = dH1_sh[i, d]
                        W0_sh[i, d] = W[bx, hx, t_base + i, d]
                        Q0_pre[i, d] = Q_hat[bx, qh, prev_t + i, d]
                        K0_pre[i, d] = K_hat[bx, qh, prev_t + i, d]
                        W1_sh[i, d] = W[bx, hx, t_base + i, 64 + d]
                        Q1_pre[i, d] = Q_hat[bx, qh, prev_t + i, 64 + d]
                        K1_pre[i, d] = K_hat[bx, qh, prev_t + i, 64 + d]
                    if use_decay:
                        for i in T.Parallel(64):
                            aux_g[0, i] = G_cs[bx, hx, prev_t + i] * log2e
                T.mbarrier_wait_parity(mbar_dv0[0], p_loop)
                T.mbarrier_wait_parity(mbar_dv1[0], p_loop)
                if not vector_gate:
                    T.mbarrier_wait_parity(mbar_dv2[0], p_loop)
                T.sync_threads()

                if vector_gate:
                    T.copy(acc_tmem, dVn_f)
                    T.copy(acc2_tmem, Tmp_f)
                    for i, j in T.Parallel(64, 64):
                        vn_v = dVn_f[i, j] + Tmp_f[i, j]
                        dVn_sh[i, j] = T.Cast(ts, vn_v)
                        dvp = -vn_v
                        if use_seg:
                            dvp = T.if_then_else(aux_i32[0, i] == 0, dvp, 0.0)
                        QK_sh[i, j] = T.Cast(ts, dvp)
                else:
                    T.copy(acc_tmem, Tmp_f)
                    for i, j in T.Parallel(64, 64):
                        dVn_sh[i, j] = T.Cast(ts, Tmp_f[i, j])
                        QK_sh[i, j] = T.Cast(ts, -Tmp_f[i, j])
                T.sync_threads()

                # SHARED Wave B: 4 dH MMAs (+ 2 pipelined QK[cx-1] MMAs for GDR)
                T.tcgen05_gemm(Qg0_sh, dO_sh, acc_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh0a[0])
                T.tcgen05_gemm(W0_sh, QK_sh, acc_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dh0b[0])
                T.tcgen05_gemm(Qg1_sh, dO_sh, acc2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dh1a[0])
                T.tcgen05_gemm(W1_sh, QK_sh, acc2_tmem, transpose_A=True, clear_accum=False, mbar=mbar_dh1b[0])
                if not vector_gate:
                    T.tcgen05_gemm(Q0_pre, K0_pre, QK_next_tmem, transpose_B=True, clear_accum=True, mbar=mbar_qk0[0])
                    T.tcgen05_gemm(Q1_pre, K1_pre, QK_next_tmem, transpose_B=True, clear_accum=False, mbar=mbar_qk1[0])
                for i, j in T.Parallel(64, 64):
                    dV_new_all[bx, hx, t_base + i, v_base + j] = dVn_sh[i, j]
                if not vector_gate:
                    for i, j in T.Parallel(64, 64):
                        if use_decay:
                            dH0_f[i, j] = dH0_f[i, j] * g_end_exp
                            dH1_f[i, j] = dH1_f[i, j] * g_end_exp
                        if s_aligned:
                            dO_pre[i, j] = dO[bx, prev_t + i, hx, v_base + j]
                        else:
                            t = prev_t + i
                            dO_pre[i, j] = T.if_then_else(
                                t < S, dO[bx, T.min(t, S - 1), hx, v_base + j], T.Cast(ts, 0.0)
                            )
                T.mbarrier_wait_parity(mbar_dh0a[0], p_loop)
                T.mbarrier_wait_parity(mbar_dh0b[0], p_loop)
                T.copy(acc_tmem, Tmp_f)
                for i, j in T.Parallel(64, 64):
                    dH0_f[i, j] = dH0_f[i, j] + Tmp_f[i, j]
                T.mbarrier_wait_parity(mbar_dh1a[0], p_loop)
                T.mbarrier_wait_parity(mbar_dh1b[0], p_loop)
                T.copy(acc2_tmem, Tmp_f)
                for i, j in T.Parallel(64, 64):
                    dH1_f[i, j] = dH1_f[i, j] + Tmp_f[i, j]
                if vector_gate:
                    T.ptx_wait_group(0)
                    T.copy(W[bx, hx, prev_t : prev_t + 64, 0:64], W0_sh)
                    T.copy(W[bx, hx, prev_t : prev_t + 64, 64:128], W1_sh)
                    T.copy(Attn_qk[bx, hx, prev_t : prev_t + 64, 0:64], QK_sh)
                    if s_aligned:
                        T.copy(dO[bx, hx, prev_t : prev_t + 64, v_base : v_base + 64], dO_sh)
                    else:
                        for i, j in T.Parallel(64, 64):
                            t = prev_t + i
                            dO_sh[i, j] = T.if_then_else(t < S, dO[bx, hx, T.min(t, S - 1), v_base + j], T.Cast(ts, 0.0))
                    if use_seg:
                        for i in T.Parallel(64):
                            aux_i32[0, i] = LocalRun[bx, prev_t + i]
                else:
                    T.mbarrier_wait_parity(mbar_qk0[0], p_loop)
                    T.mbarrier_wait_parity(mbar_qk1[0], p_loop)
                p_loop = p_loop ^ 1
                T.sync_threads()

            if vector_gate:
                for i, j in T.Parallel(64, 64):
                    G_sh[i, j] = dH0_f[i, j]
                    G1_sh[i, j] = dH1_f[i, j]
                T.sync_threads()
                T.copy(G_sh, dH0[bx, hx, 0:64, v_base : v_base + 64])
                T.copy(G1_sh, dH0[bx, hx, 64:128, v_base : v_base + 64])
            else:
                for i, j in T.Parallel(64, 64):
                    dH0[bx, hx, i, v_base + j] = dH0_f[i, j]
                    dH0[bx, hx, 64 + i, v_base + j] = dH1_f[i, j]

    return chunk_bwd_dh_sm100


# ==============================================================================
# STAGE 5: UNIFIED SM100 TMEM ZERO-SPILL 3-FRAGMENT FUSED BACKWARD (2 CTAs/SM)
# ==============================================================================


def make_chunk_bwd_fused_128_sm100_prim_func(
    batch: int,
    seq_len: int,
    num_value_heads: int,
    softmax_scale: float,
    use_decay: bool,
    use_qk_l2norm: bool,
    dtype,
    *,
    qk_head_dim: int = 128,
    v_head_dim: int = 128,
    block_t: int = 64,
    num_qk_heads: int | None = None,
    vector_gate: bool = False,
    use_seg: bool = False,
    threads: int = 128,
):
    """Blackwell SM100 TMEM + ``tcgen05`` Stage 5: unified 3-fragment fused backward (``K=V=128``)."""
    if vector_gate:
        from tilelang.layout import make_swizzled_layout

    ts, accum = _dtype_str(dtype), "float32"
    B, S, Hv, Kd, Vd = int(batch), int(seq_len), int(num_value_heads), int(qk_head_dim), int(v_head_dim)
    Hq, BT = (int(num_qk_heads) if num_qk_heads is not None else Hv), int(block_t)
    ratio = Hv // Hq
    _validate_sm100_128(ts=ts, block_t=BT, k_dim=Kd, v_dim=Vd, vector_gate=vector_gate, name="chunk_bwd_fused_128_sm100")
    if vector_gate and Hq != Hv:
        raise ValueError(f"vector_gate=True requires num_qk_heads == num_value_heads; got {Hq} vs {Hv}.")

    NC = (S + BT - 1) // BT
    S_pad, H_pad = NC * BT, NC * Kd
    scale = (1.0 / math.sqrt(Kd)) if vector_gate else float(softmax_scale)
    inv_scale = math.sqrt(Kd) if vector_gate else (1.0 / scale)
    s_aligned = ((not use_seg) if vector_gate else True) and ((S % BT) == 0)
    need_dot_q = use_decay or use_qk_l2norm
    need_dot_k = use_decay or use_qk_l2norm
    log2e, exp_cap_log2 = _LOG2E, _EXP_CAP * _LOG2E

    v_shape = (B, Hv, S, 128) if vector_gate else (B, S, Hv, 128)
    b_shape = (B, Hv, S) if vector_gate else (B, S, Hv)
    b_ts = accum if vector_gate else ts
    g_cs_shape = (B, Hv, S_pad, 128) if vector_gate else (B, Hv, S_pad)
    dg_shape = (B, Hv, S, 128) if vector_gate else (B, S, Hv)
    lr_shape = (B, S_pad) if (vector_gate and use_seg) else (B, Hq, S_pad, 128)
    lr_dtype = "int32" if (vector_gate and use_seg) else ts

    @T.prim_func
    def chunk_bwd_fused_128_sm100(
        V: T.Tensor(v_shape, ts),
        Beta: T.Tensor(b_shape, b_ts),
        Q_hat: T.Tensor((B, Hq, S_pad, 128), ts),
        K_hat: T.Tensor((B, Hq, S_pad, 128), ts),
        Q_inv: T.Tensor((B, Hq, S_pad), accum),
        K_inv: T.Tensor((B, Hq, S_pad), accum),
        G_cs: T.Tensor(g_cs_shape, accum),
        T_mat: T.Tensor((B, Hv, S_pad, 64), ts),
        W: T.Tensor((B, Hv, S_pad, 128), ts),
        PrevH: T.Tensor((B, Hv, H_pad, 128), ts),
        dH_all: T.Tensor((B, Hv, H_pad, 128), ts),
        V_new_all: T.Tensor((B, Hv, S_pad, 128), ts),
        dV_new_all: T.Tensor((B, Hv, S_pad, 128), ts),
        dO: T.Tensor(v_shape, ts),
        LocalRun: T.Tensor(lr_shape, lr_dtype),
        Valid: T.Tensor(lr_shape, lr_dtype),
        dQ_out: T.Tensor(v_shape, ts),
        dK_out: T.Tensor(v_shape, ts),
        dV_out: T.Tensor(v_shape, ts),
        dBeta_out: T.Tensor(b_shape, b_ts),
        dDecay_out: T.Tensor(dg_shape, b_ts),
    ):
        with T.Kernel(NC, Hv, B, threads=threads) as (cx, hx, bx):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            qh = hx // ratio
            t_base = cx * 64
            h_base = cx * 128

            # ALL 2D SMEM tiles allocated FIRST and populated in Prologue BEFORE first T.reduce_sum
            # -> strict SWIZZLE_128B base % 1024 == 0 (99 KiB GDR / 100 KiB KDA -> 2 CTAs/SM!).
            T_sh = T.alloc_shared((64, 64), ts)
            C_sh = T.alloc_shared((64, 64), ts)
            X0_sh = T.alloc_shared((64, 64), ts)
            X1_sh = T.alloc_shared((64, 64), ts)
            Y0_sh = T.alloc_shared((64, 64), ts)
            Z0_sh = T.alloc_shared((64, 64), ts)
            Z1_sh = T.alloc_shared((64, 64), ts)
            P0_sh = T.alloc_shared((64, 64), ts)
            P1_sh = T.alloc_shared((64, 64), ts)
            H0_sh = T.alloc_shared((64, 64), ts)
            if vector_gate:
                G_sh = T.alloc_shared((64, 64), accum)
                T.annotate_layout({G_sh: make_swizzled_layout(G_sh)})
                aux_ro = T.alloc_shared((8, 64), accum)
                aux_rw = T.alloc_shared((8, 64), accum)
                if not s_aligned:
                    aux_i32_sh = T.alloc_shared((4, 64), "int32")
            else:
                Y1_sh = T.alloc_shared((64, 64), ts)
                H1_sh = T.alloc_shared((64, 64), ts)
                aux_s = T.alloc_shared((12, 64), accum)

            T0_tmem = T.alloc_tmem((64, 64), accum)
            T1_tmem = T.alloc_tmem((64, 64), accum)
            T2_tmem = T.alloc_tmem((64, 64), accum)
            T3_tmem = T.alloc_tmem((64, 64), accum)
            mbar_t0a = T.alloc_barrier(1)
            mbar_t0b = T.alloc_barrier(1)
            if vector_gate:
                mbar_t0c = T.alloc_barrier(1)
            mbar_t1a = T.alloc_barrier(1)
            mbar_t1b = T.alloc_barrier(1)
            mbar_t2a = T.alloc_barrier(1)
            mbar_t2b = T.alloc_barrier(1)
            mbar_t3a = T.alloc_barrier(1)
            mbar_t3b = T.alloc_barrier(1)
            F0 = T.alloc_fragment((64, 64), accum)
            F1 = T.alloc_fragment((64, 64), accum)
            F2 = T.alloc_fragment((64, 64), accum)
            row_f = T.alloc_fragment((64,), accum)

            if vector_gate:
                suf_acc = T.alloc_var(accum)
                a0 = T.alloc_var(accum)
                a1 = T.alloc_var(accum)
                a2 = T.alloc_var(accum)
                a3 = T.alloc_var(accum)
                s_v0 = T.alloc_var(accum)
                s_v1 = T.alloc_var(accum)
                d_cs = tid % 64
                h_cs = tid // 64
                row_top = h_cs * 32 + 31
                rn_base = tid // 4
                cn_lane = tid % 4
                cn_base = cn_lane * 16
            elif use_decay:
                g_min_v = T.alloc_var(accum)
                g_max_v = T.alloc_var(accum)
                g_mid_v = T.alloc_var(accum)
                span_v = T.alloc_var(accum)
                dg_state_v = T.alloc_var(accum)
                dg_end_pkd_v = T.alloc_var(accum)
                rev_acc = T.alloc_var(accum)
                dg_state_v = 0.0
                dg_end_pkd_v = 0.0

            # 0. SHARED PROLOGUE: populate ALL 2D SMEM tiles in ONE pure uint4 LDG.128 burst!
            for i, d in T.Parallel(64, 64):
                T_sh[i, d] = T_mat[bx, hx, t_base + i, d]
                X0_sh[i, d] = dV_new_all[bx, hx, t_base + i, d]
                X1_sh[i, d] = dV_new_all[bx, hx, t_base + i, 64 + d]
                Z0_sh[i, d] = V_new_all[bx, hx, t_base + i, d]
                Z1_sh[i, d] = V_new_all[bx, hx, t_base + i, 64 + d]
                P0_sh[i, d] = PrevH[bx, hx, h_base + i, d]
                P1_sh[i, d] = PrevH[bx, hx, h_base + i, 64 + d]
                H0_sh[i, d] = dH_all[bx, hx, h_base + i, d]
                if vector_gate:
                    C_sh[i, d] = dH_all[bx, hx, h_base + i, 64 + d]
                else:
                    H1_sh[i, d] = dH_all[bx, hx, h_base + i, 64 + d]

            if vector_gate:
                if tid < 64:
                    t = t_base + tid
                    if use_seg:
                        aux_i32_sh[0, tid] = LocalRun[bx, t]
                        aux_i32_sh[1, tid] = Valid[bx, t]
                        aux_ro[0, tid] = T.if_then_else(aux_i32_sh[1, tid] != 0, Beta[bx, hx, T.min(t, S - 1)], 0.0)
                    elif s_aligned:
                        aux_ro[0, tid] = Beta[bx, hx, t]
                    else:
                        aux_i32_sh[0, tid] = 0
                        aux_i32_sh[1, tid] = T.if_then_else(t < S, 1, 0)
                        aux_ro[0, tid] = T.if_then_else(aux_i32_sh[1, tid] != 0, Beta[bx, hx, T.min(t, S - 1)], 0.0)
                    if use_qk_l2norm:
                        aux_ro[1, tid] = Q_inv[bx, qh, t]
                        aux_ro[2, tid] = K_inv[bx, qh, t]
                    else:
                        aux_ro[1, tid] = 1.0
                        aux_ro[2, tid] = 1.0
                    aux_ro[7, tid] = T.exp2(T.min(G_cs[bx, hx, t_base + 63, 64 + tid], 0.0) * log2e)
                for i, d in T.Parallel(64, 64):
                    G_sh[i, d] = G_cs[bx, hx, t_base + i, d]
                if s_aligned:
                    for i, d in T.Parallel(64, 64):
                        Y0_sh[i, d] = V[bx, hx, t_base + i, d]
                else:
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        tc = T.min(t_base + i, S - 1)
                        Y0_sh[i, d] = T.if_then_else(aux_i32_sh[1, i] != 0, V[bx, hx, tc, d], T.Cast(ts, 0.0))
            else:
                if tid < 64:
                    t = t_base + tid
                    aux_s[3, tid] = T.if_then_else(t < S, T.Cast(accum, Beta[bx, T.min(t, S - 1), hx]), 0.0)
                    if use_decay:
                        aux_s[0, tid] = G_cs[bx, hx, t_base + tid] * log2e
                    else:
                        aux_s[0, tid] = 0.0
                    aux_s[4, tid] = Q_inv[bx, qh, t_base + tid]
                    aux_s[5, tid] = K_inv[bx, qh, t_base + tid]
                for i, d in T.Parallel(64, 64):
                    if s_aligned:
                        C_sh[i, d] = dO[bx, t_base + i, hx, d]
                        Y0_sh[i, d] = V[bx, t_base + i, hx, d]
                        Y1_sh[i, d] = V[bx, t_base + i, hx, 64 + d]
                    else:
                        t = t_base + i
                        in_b = t < S
                        tc = T.min(t, S - 1)
                        C_sh[i, d] = T.if_then_else(in_b, dO[bx, tc, hx, d], T.Cast(ts, 0.0))
                        Y0_sh[i, d] = T.if_then_else(in_b, V[bx, tc, hx, d], T.Cast(ts, 0.0))
                        Y1_sh[i, d] = T.if_then_else(in_b, V[bx, tc, hx, 64 + d], T.Cast(ts, 0.0))
            T.sync_threads()

            # SHARED WAVE 1: T0=dV_beta0, T1=dV_beta1, T3=dK_inter0/d_ks0 (+ T2=-dW0 when unsegmented)
            T.tcgen05_gemm(T_sh, X0_sh, T0_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t0a[0])
            T.tcgen05_gemm(T_sh, X1_sh, T1_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t1a[0])
            T.tcgen05_gemm(Z0_sh, H0_sh, T3_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t3a[0])
            if vector_gate:
                T.tcgen05_gemm(Z1_sh, C_sh, T3_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t3b[0])
            else:
                T.tcgen05_gemm(Z1_sh, H1_sh, T3_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t3b[0])
            if (not vector_gate) or (not use_seg):
                T.tcgen05_gemm(X0_sh, P0_sh, T2_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t2a[0])
                T.tcgen05_gemm(X1_sh, P1_sh, T2_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t2b[0])
            if vector_gate:
                s_v0 = 0.0
                s_v1 = 0.0
                for jr in T.serial(16):
                    j_c = cn_base + jr
                    s_v0 = (
                        s_v0
                        + T.Cast(accum, P0_sh[rn_base, j_c]) * T.Cast(accum, H0_sh[rn_base, j_c])
                        + T.Cast(accum, P1_sh[rn_base, j_c]) * T.Cast(accum, C_sh[rn_base, j_c])
                    )
                    s_v1 = (
                        s_v1
                        + T.Cast(accum, P0_sh[32 + rn_base, j_c]) * T.Cast(accum, H0_sh[32 + rn_base, j_c])
                        + T.Cast(accum, P1_sh[32 + rn_base, j_c]) * T.Cast(accum, C_sh[32 + rn_base, j_c])
                    )
            elif use_decay:
                g_min_v = _warp_min64(aux_s)
                g_max_v = _warp_max64(aux_s)
                span_v = g_max_v - g_min_v
                g_mid_v = 0.5 * (g_min_v + g_max_v)
                for i in T.Parallel(64):
                    aux_s[1, i] = T.exp2(T.min(aux_s[0, i], exp_cap_log2))
                    aux_s[2, i] = T.exp2(T.min(aux_s[0, 63] - aux_s[0, i], exp_cap_log2))
                    aux_s[6, i] = T.exp2(T.max(T.min(aux_s[0, i] - g_mid_v, 115.0), -115.0))
                    aux_s[7, i] = T.exp2(T.max(T.min(g_mid_v - aux_s[0, i], 115.0), -115.0))
                for d, j in T.Parallel(64, 64):
                    F0[d, j] = T.Cast(accum, P0_sh[d, j]) * T.Cast(accum, H0_sh[d, j]) + T.Cast(
                        accum, P1_sh[d, j]
                    ) * T.Cast(accum, H1_sh[d, j])
            else:
                for i in T.Parallel(64):
                    aux_s[1, i] = 1.0
                    aux_s[2, i] = 1.0
                    aux_s[6, i] = 1.0
                    aux_s[7, i] = 1.0
            T.mbarrier_wait_parity(mbar_t0a[0], 0)
            T.mbarrier_wait_parity(mbar_t1a[0], 0)
            T.mbarrier_wait_parity(mbar_t3a[0], 0)
            T.mbarrier_wait_parity(mbar_t3b[0], 0)
            if (not vector_gate) or (not use_seg):
                T.mbarrier_wait_parity(mbar_t2a[0], 0)
                T.mbarrier_wait_parity(mbar_t2b[0], 0)
            T.sync_threads()

            if vector_gate:
                aux_rw[2 + cn_lane, rn_base] = s_v0
                aux_rw[2 + cn_lane, 32 + rn_base] = s_v1
                if tid < 64:
                    g0_0 = G_sh[0, tid]
                    g63_0 = G_sh[63, tid]
                    g_mid0 = 0.5 * (g0_0 + g63_0)
                    aux_rw[6, tid] = g_mid0
                    aux_ro[3, tid] = T.exp2(T.max(T.min((g63_0 - g_mid0) * log2e, 115.0), -115.0))
                    aux_rw[1, tid] = T.exp2(T.max(T.min(g_mid0 * log2e, 0.0), -115.0))
                if s_aligned:
                    for i, d in T.Parallel(64, 64):
                        C_sh[i, d] = V[bx, hx, t_base + i, 64 + d]
                else:
                    for i, d in T.Parallel(64, 64):
                        tc = T.min(t_base + i, S - 1)
                        C_sh[i, d] = T.if_then_else(aux_i32_sh[1, i] != 0, V[bx, hx, tc, 64 + d], T.Cast(ts, 0.0))
                T.sync_threads()
            elif use_decay:
                T.reduce_sum(F0, row_f, dim=1, clear=True)
                for d in T.Parallel(64):
                    aux_s[11, d] = row_f[d]

            # SHARED Post-Wave 1: dBeta_v reduction + dV_out staging + V*beta prep
            T.copy(T0_tmem, F0)
            T.copy(T1_tmem, F1)
            for i, d in T.Parallel(64, 64):
                v0 = T.Cast(accum, Y0_sh[i, d])
                if vector_gate:
                    v1 = T.Cast(accum, C_sh[i, d])
                    bi = aux_ro[0, i]
                else:
                    v1 = T.Cast(accum, Y1_sh[i, d])
                    bi = aux_s[3, i]
                F2[i, d] = F0[i, d] * v0 + F1[i, d] * v1
                if vector_gate:
                    if s_aligned:
                        H0_sh[i, d] = T.Cast(ts, F0[i, d] * bi)
                        F1[i, d] = F1[i, d] * bi
                    else:
                        is_live = aux_i32_sh[1, i] != 0
                        H0_sh[i, d] = T.Cast(ts, T.if_then_else(is_live, F0[i, d] * bi, 0.0))
                        F1[i, d] = T.if_then_else(is_live, F1[i, d] * bi, 0.0)
                else:
                    H0_sh[i, d] = T.Cast(ts, F0[i, d] * bi)
                    H1_sh[i, d] = T.Cast(ts, F1[i, d] * bi)
                    F1[i, d] = v1 * bi
                F0[i, d] = v0 * bi
            T.reduce_sum(F2, row_f, dim=1, clear=True)
            for i in T.Parallel(64):
                if vector_gate:
                    aux_rw[0, i] = row_f[i]
                else:
                    aux_s[10, i] = row_f[i]
            T.sync_threads()
            if vector_gate:
                for i, d in T.Parallel(64, 64):
                    if s_aligned:
                        dV_out[bx, hx, t_base + i, d] = H0_sh[i, d]
                    elif (t_base + i) < S:
                        dV_out[bx, hx, t_base + i, d] = H0_sh[i, d]
                    Y0_sh[i, d] = T.Cast(ts, F0[i, d])
                    F0[i, d] = T.Cast(accum, C_sh[i, d]) * aux_ro[0, i]
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    C_sh[i, d] = T.Cast(ts, F0[i, d])
                    H0_sh[i, d] = T.Cast(ts, F1[i, d])
            else:
                for i, d in T.Parallel(64, 64):
                    Y0_sh[i, d] = T.Cast(ts, F0[i, d])
                    Y1_sh[i, d] = T.Cast(ts, F1[i, d])
            T.copy(T3_tmem, F2)
            T.sync_threads()

            # SHARED WAVE 2: T0=dT_v (+ GDR T1=dO0@PrevH00^T) overlapped with dV_out STG.128
            T.tcgen05_gemm(X0_sh, Y0_sh, T0_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t0a[0])
            if vector_gate:
                T.tcgen05_gemm(X1_sh, C_sh, T0_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t0b[0])
                for i, d in T.Parallel(64, 64):
                    if s_aligned:
                        dV_out[bx, hx, t_base + i, 64 + d] = H0_sh[i, d]
                    elif (t_base + i) < S:
                        dV_out[bx, hx, t_base + i, 64 + d] = H0_sh[i, d]
                if tid < 64:
                    gl0 = (aux_rw[2, tid] + aux_rw[3, tid] + aux_rw[4, tid] + aux_rw[5, tid]) * T.exp2(
                        T.min(G_sh[63, tid], 0.0) * log2e
                    )
                    if use_seg:
                        gl0 = T.if_then_else(aux_i32_sh[0, 63] == 0, gl0, 0.0)
                    aux_ro[5, tid] = gl0
            else:
                T.tcgen05_gemm(X1_sh, Y1_sh, T0_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t0b[0])
                T.tcgen05_gemm(C_sh, P0_sh, T1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t1a[0])
                for i, d in T.Parallel(64, 64):
                    if s_aligned:
                        dV_out[bx, t_base + i, hx, d] = H0_sh[i, d]
                        dV_out[bx, t_base + i, hx, 64 + d] = H1_sh[i, d]
                    elif (t_base + i) < S:
                        dV_out[bx, t_base + i, hx, d] = H0_sh[i, d]
                        dV_out[bx, t_base + i, hx, 64 + d] = H1_sh[i, d]
                if use_decay:
                    for gi in T.serial(64):
                        dg_state_v = dg_state_v + aux_s[11, gi]
            T.mbarrier_wait_parity(mbar_t0a[0], 1)
            T.mbarrier_wait_parity(mbar_t0b[0], 0)
            if not vector_gate:
                T.mbarrier_wait_parity(mbar_t1a[0], 1)
            T.sync_threads()

            if vector_gate:
                if use_seg:
                    for i, d in T.Parallel(64, 64):
                        use_st = aux_i32_sh[0, i] == 0
                        F0[i, d] = T.if_then_else(use_st, T.Cast(accum, X0_sh[i, d]), 0.0)
                        F1[i, d] = T.if_then_else(use_st, T.Cast(accum, X1_sh[i, d]), 0.0)
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        X0_sh[i, d] = T.Cast(ts, F0[i, d])
                        X1_sh[i, d] = T.Cast(ts, F1[i, d])
                        t = t_base + i
                        tc = T.min(t, S - 1)
                        use_st = (t < S) & (aux_i32_sh[0, i] == 0)
                        Y0_sh[i, d] = T.if_then_else(use_st, dO[bx, hx, tc, d], T.Cast(ts, 0.0))
                        C_sh[i, d] = T.if_then_else(use_st, dO[bx, hx, tc, 64 + d], T.Cast(ts, 0.0))
                elif s_aligned:
                    for i, d in T.Parallel(64, 64):
                        Y0_sh[i, d] = dO[bx, hx, t_base + i, d]
                        C_sh[i, d] = dO[bx, hx, t_base + i, 64 + d]
                else:
                    for i, d in T.Parallel(64, 64):
                        t = t_base + i
                        tc = T.min(t, S - 1)
                        Y0_sh[i, d] = T.if_then_else(t < S, dO[bx, hx, tc, d], T.Cast(ts, 0.0))
                        C_sh[i, d] = T.if_then_else(t < S, dO[bx, hx, tc, 64 + d], T.Cast(ts, 0.0))
                for i, d in T.Parallel(64, 64):
                    H0_sh[i, d] = dH_all[bx, hx, h_base + 64 + i, d]
                T.sync_threads()

                # KDA WAVE 3: T1=d_qeg0, T3=Z0@dH1_0^T (+ T2=-dW0 if use_seg)
                T.tcgen05_gemm(Y0_sh, P0_sh, T1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t1a[0])
                T.tcgen05_gemm(C_sh, P1_sh, T1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t1b[0])
                T.tcgen05_gemm(Z0_sh, H0_sh, T3_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t3a[0])
                if use_seg:
                    T.tcgen05_gemm(X0_sh, P0_sh, T2_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t2a[0])
                    T.tcgen05_gemm(X1_sh, P1_sh, T2_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t2b[0])
                T.mbarrier_wait_parity(mbar_t1a[0], 1)
                T.mbarrier_wait_parity(mbar_t1b[0], 0)
                T.mbarrier_wait_parity(mbar_t3a[0], 1)
                if use_seg:
                    T.mbarrier_wait_parity(mbar_t2a[0], 0)
                    T.mbarrier_wait_parity(mbar_t2b[0], 0)
                T.sync_threads()

                T.copy(T1_tmem, F0)
                T.copy(T2_tmem, F1)
                for i, d in T.Parallel(64, 64):
                    P0_sh[i, d] = PrevH[bx, hx, h_base + 64 + i, d]
                    P1_sh[i, d] = PrevH[bx, hx, h_base + 64 + i, 64 + d]
                T.sync_threads()
                s_v0 = 0.0
                s_v1 = 0.0
                for jr in T.serial(16):
                    s_v0 = s_v0 + T.Cast(accum, P0_sh[rn_base, cn_base + jr]) * T.Cast(
                        accum, H0_sh[rn_base, cn_base + jr]
                    )
                    s_v1 = s_v1 + T.Cast(accum, P0_sh[32 + rn_base, cn_base + jr]) * T.Cast(
                        accum, H0_sh[32 + rn_base, cn_base + jr]
                    )
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    H0_sh[i, d] = dH_all[bx, hx, h_base + 64 + i, 64 + d]
                T.sync_threads()

                # KDA WAVE 4: T1=d_qeg1, T2=-dW1, T3+=Z1@dH1_1^T + 2nd half d_gl_state_1
                T.tcgen05_gemm(Y0_sh, P0_sh, T1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t1a[0])
                T.tcgen05_gemm(C_sh, P1_sh, T1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t1b[0])
                T.tcgen05_gemm(X0_sh, P0_sh, T2_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t2a[0])
                T.tcgen05_gemm(X1_sh, P1_sh, T2_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t2b[0])
                T.tcgen05_gemm(Z1_sh, H0_sh, T3_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t3b[0])
                for jr in T.serial(16):
                    s_v0 = s_v0 + T.Cast(accum, P1_sh[rn_base, cn_base + jr]) * T.Cast(
                        accum, H0_sh[rn_base, cn_base + jr]
                    )
                    s_v1 = s_v1 + T.Cast(accum, P1_sh[32 + rn_base, cn_base + jr]) * T.Cast(
                        accum, H0_sh[32 + rn_base, cn_base + jr]
                    )
                T.mbarrier_wait_parity(mbar_t1a[0], 0)
                T.mbarrier_wait_parity(mbar_t1b[0], 1)
                T.mbarrier_wait_parity(mbar_t2a[0], 1)
                T.mbarrier_wait_parity(mbar_t2b[0], 1)
                T.mbarrier_wait_parity(mbar_t3b[0], 1)
                T.sync_threads()

                aux_rw[2 + cn_lane, rn_base] = s_v0
                aux_rw[2 + cn_lane, 32 + rn_base] = s_v1
                for i, d in T.Parallel(64, 64):
                    X0_sh[i, d] = T.Cast(ts, -F1[i, d])
                T.copy(T2_tmem, F1)
                for i, d in T.Parallel(64, 64):
                    X1_sh[i, d] = T.Cast(ts, -F1[i, d])
                T.copy(T0_tmem, F1)
                for i, d in T.Parallel(64, 64):
                    H0_sh[i, d] = T.Cast(ts, F1[i, d])
                    P0_sh[i, d] = K_hat[bx, qh, t_base + i, d]
                    P1_sh[i, d] = K_hat[bx, qh, t_base + i, 64 + d]
                if use_seg:
                    for i, d in T.Parallel(64, 64):
                        t = t_base + i
                        tc = T.min(t, S - 1)
                        Y0_sh[i, d] = T.if_then_else(t < S, dO[bx, hx, tc, d], T.Cast(ts, 0.0))
                        C_sh[i, d] = T.if_then_else(t < S, dO[bx, hx, tc, 64 + d], T.Cast(ts, 0.0))
                T.sync_threads()

                # KDA WAVE 5: T2=d_aqk, T0=T^T@dT_v + d_gl_state_1 finish
                T.tcgen05_gemm(Y0_sh, Z0_sh, T2_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t2a[0])
                T.tcgen05_gemm(C_sh, Z1_sh, T2_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t2b[0])
                T.tcgen05_gemm(T_sh, H0_sh, T0_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t0a[0])
                if tid < 64:
                    gl1 = (aux_rw[2, tid] + aux_rw[3, tid] + aux_rw[4, tid] + aux_rw[5, tid]) * aux_ro[7, tid]
                    if use_seg:
                        gl1 = T.if_then_else(aux_i32_sh[0, 63] == 0, gl1, 0.0)
                    aux_ro[6, tid] = gl1
                T.mbarrier_wait_parity(mbar_t2a[0], 0)
                T.mbarrier_wait_parity(mbar_t2b[0], 0)
                T.mbarrier_wait_parity(mbar_t0a[0], 0)
                T.sync_threads()

                T.copy(T2_tmem, F1)
                for i, j in T.Parallel(64, 64):
                    valid_pair = i >= j
                    if use_seg:
                        valid_pair = valid_pair & (aux_i32_sh[0, i] == aux_i32_sh[0, j])
                    C_sh[i, j] = T.Cast(ts, T.if_then_else(valid_pair, F1[i, j], 0.0))
                T.copy(T0_tmem, F1)
                for i, j in T.Parallel(64, 64):
                    Y0_sh[i, j] = T.Cast(ts, F1[i, j])
                    Z0_sh[i, j] = Q_hat[bx, qh, t_base + i, j]
                    H0_sh[i, j] = W[bx, hx, t_base + i, j]
                    Z1_sh[i, j] = W[bx, hx, t_base + i, 64 + j]
                T.sync_threads()

                # KDA WAVE 6: T0=d_kbeg0, T2=d_kbeg1 + 1st 2D exp2 pass (kb=0)
                T.tcgen05_gemm(T_sh, X0_sh, T0_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t0a[0])
                T.tcgen05_gemm(T_sh, X1_sh, T2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t2a[0])
                for i, d in T.Parallel(64, 64):
                    ep = T.exp2(T.max(T.min((G_sh[i, d] - aux_rw[6, d]) * log2e, 115.0), -115.0))
                    eks = aux_ro[3, d] / ep
                    if use_seg:
                        dks_e = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], F2[i, d] * eks, 0.0)
                    else:
                        dks_e = F2[i, d] * eks
                    F0[i, d] = F0[i, d] * (ep * aux_rw[1, d])
                    F2[i, d] = dks_e
                    F1[i, d] = ep
                T.mbarrier_wait_parity(mbar_t0a[0], 1)
                T.mbarrier_wait_parity(mbar_t2a[0], 1)
                T.sync_threads()

                for i, d in T.Parallel(64, 64):
                    G_sh[i, d] = F2[i, d] * T.Cast(accum, P0_sh[i, d])
                T.sync_threads()
                a0 = 0.0
                a1 = 0.0
                a2 = 0.0
                a3 = 0.0
                for step in T.serial(8):
                    r_k = row_top - step * 4
                    a0 = a0 + G_sh[r_k, d_cs]
                    a1 = a1 + G_sh[r_k - 1, d_cs]
                    a2 = a2 + G_sh[r_k - 2, d_cs]
                    a3 = a3 + G_sh[r_k - 3, d_cs]
                aux_rw[4 + h_cs, d_cs] = (a0 + a1) + (a2 + a3)
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    G_sh[i, d] = F1[i, d]
                T.copy(T0_tmem, F1)
                for i, d in T.Parallel(64, 64):
                    X0_sh[i, d] = T.Cast(ts, F1[i, d])
                T.copy(T2_tmem, F1)
                for i, d in T.Parallel(64, 64):
                    X1_sh[i, d] = T.Cast(ts, F1[i, d])
                T.sync_threads()

                # KDA WAVE 7: algebraic -dA = (T^T dT_v)T^T + d_kbeg0@W0^T + d_kbeg1@W1^T
                T.tcgen05_gemm(Y0_sh, T_sh, T0_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t0a[0])
                T.tcgen05_gemm(X0_sh, H0_sh, T0_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t0b[0])
                T.tcgen05_gemm(X1_sh, Z1_sh, T0_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t0c[0])
                T.mbarrier_wait_parity(mbar_t0a[0], 0)
                T.mbarrier_wait_parity(mbar_t0b[0], 1)
                T.mbarrier_wait_parity(mbar_t0c[0], 0)
                T.sync_threads()

                T.copy(T0_tmem, F1)
                for i, j in T.Parallel(64, 64):
                    valid_pair = i > j
                    if use_seg:
                        valid_pair = valid_pair & (aux_i32_sh[0, i] == aux_i32_sh[0, j])
                    T_sh[i, j] = T.Cast(ts, T.if_then_else(valid_pair, -F1[i, j], 0.0))
                for i, d in T.Parallel(64, 64):
                    ep = G_sh[i, d]
                    H0_sh[i, d] = T.Cast(ts, T.Cast(accum, P0_sh[i, d]) / ep)
                    Y0_sh[i, d] = T.Cast(ts, T.Cast(accum, X0_sh[i, d]) * (ep * aux_rw[1, d]))
                    F1[i, d] = T.Cast(accum, Z0_sh[i, d]) * ep
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    X0_sh[i, d] = T.Cast(ts, F1[i, d])
                    Z1_sh[i, d] = Q_hat[bx, qh, t_base + i, 64 + d]
                T.sync_threads()

                # KDA WAVE 8 (kb=0 #1): T0=d_aqk@(K0/ep0), T2=d_pair@(K0/ep0)
                T.tcgen05_gemm(C_sh, H0_sh, T0_tmem, clear_accum=True, mbar=mbar_t0a[0])
                T.tcgen05_gemm(T_sh, H0_sh, T2_tmem, clear_accum=True, mbar=mbar_t2a[0])
                T.mbarrier_wait_parity(mbar_t0a[0], 1)
                T.mbarrier_wait_parity(mbar_t2a[0], 0)
                T.sync_threads()
                T.copy(T0_tmem, F1)
                for i, d in T.Parallel(64, 64):
                    dq0 = F0[i, d] + F1[i, d] * G_sh[i, d]
                    F0[i, d] = dq0
                    H0_sh[i, d] = Y0_sh[i, d]
                    if use_qk_l2norm:
                        F1[i, d] = dq0 * T.Cast(accum, Z0_sh[i, d])
                if use_qk_l2norm:
                    T.reduce_sum(F1, row_f, dim=1, clear=True)
                    for i in T.Parallel(64):
                        aux_rw[1, i] = row_f[i]
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    Y0_sh[i, d] = T.Cast(ts, T.Cast(accum, P0_sh[i, d]) * aux_ro[0, i] * G_sh[i, d])
                T.sync_threads()

                # KDA WAVE 9 (kb=0 #2): fused dK_ap0
                T.tcgen05_gemm(C_sh, X0_sh, T0_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t0a[0])
                T.tcgen05_gemm(T_sh, Y0_sh, T0_tmem, transpose_A=True, clear_accum=False, mbar=mbar_t0b[0])
                T.mbarrier_wait_parity(mbar_t0a[0], 0)
                T.mbarrier_wait_parity(mbar_t0b[0], 0)
                T.sync_threads()

                T.copy(T0_tmem, F1)
                for i, d in T.Parallel(64, 64):
                    F2[i, d] = F2[i, d] + F1[i, d] / G_sh[i, d]
                T.copy(T2_tmem, F1)
                for i, d in T.Parallel(64, 64):
                    F1[i, d] = T.Cast(accum, H0_sh[i, d]) + F1[i, d] * G_sh[i, d]
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    dkb_val = F1[i, d]
                    kv = T.Cast(accum, P0_sh[i, d])
                    qv = T.Cast(accum, Z0_sh[i, d])
                    bi = aux_ro[0, i]
                    dk0_base = F2[i, d]
                    G_sh[i, d] = qv * F0[i, d] - kv * dk0_base + (kv * bi) * dkb_val
                    F0[i, d] = F0[i, d] * scale
                    F2[i, d] = dk0_base + dkb_val * bi
                    F1[i, d] = dkb_val * kv
                T.reduce_sum(F1, row_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    aux_ro[7, i] = row_f[i]
                T.sync_threads()

                suf_acc = 0.0
                for step in T.serial(8):
                    r_s = row_top - step * 4
                    a0 = suf_acc + G_sh[r_s, d_cs]
                    a1 = a0 + G_sh[r_s - 1, d_cs]
                    a2 = a1 + G_sh[r_s - 2, d_cs]
                    a3 = a2 + G_sh[r_s - 3, d_cs]
                    G_sh[r_s, d_cs] = a0
                    G_sh[r_s - 1, d_cs] = a1
                    G_sh[r_s - 2, d_cs] = a2
                    G_sh[r_s - 3, d_cs] = a3
                    suf_acc = a3
                aux_rw[6 + h_cs, d_cs] = suf_acc
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    add_i = aux_ro[5, d] + aux_rw[4, d] + aux_rw[5, d] + T.if_then_else(i < 32, aux_rw[7, d], 0.0)
                    if s_aligned:
                        dDecay_out[bx, hx, t_base + i, d] = G_sh[i, d] + add_i
                    elif (t_base + i) < S:
                        dDecay_out[bx, hx, t_base + i, d] = T.if_then_else(
                            aux_i32_sh[1, i] != 0, G_sh[i, d] + add_i, 0.0
                        )

                if use_qk_l2norm:
                    for i, d in T.Parallel(64, 64):
                        F1[i, d] = F2[i, d] * T.Cast(accum, P0_sh[i, d])
                    T.reduce_sum(F1, row_f, dim=1, clear=True)
                    for i in T.Parallel(64):
                        aux_rw[2, i] = row_f[i]
                    T.sync_threads()
                else:
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        q0v = F0[i, d]
                        k0v = F2[i, d]
                        if not s_aligned:
                            is_live = aux_i32_sh[1, i] != 0
                            q0v = T.if_then_else(is_live, q0v, 0.0)
                            k0v = T.if_then_else(is_live, k0v, 0.0)
                        Y0_sh[i, d] = T.Cast(ts, q0v)
                        H0_sh[i, d] = T.Cast(ts, k0v)
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        if s_aligned:
                            dQ_out[bx, hx, t_base + i, d] = Y0_sh[i, d]
                            dK_out[bx, hx, t_base + i, d] = H0_sh[i, d]
                        elif (t_base + i) < S:
                            dQ_out[bx, hx, t_base + i, d] = Y0_sh[i, d]
                            dK_out[bx, hx, t_base + i, d] = H0_sh[i, d]
                    T.sync_threads()

                # KDA kb=1: single HBM read of G_cs[64:128] + 2nd & FINAL 2D exp2 pass
                for i, d in T.Parallel(64, 64):
                    G_sh[i, d] = G_cs[bx, hx, t_base + i, 64 + d]
                T.sync_threads()
                if tid < 64:
                    g0_1 = G_sh[0, tid]
                    g63_1 = G_sh[63, tid]
                    g_mid1 = 0.5 * (g0_1 + g63_1)
                    aux_rw[6, tid] = g_mid1
                    aux_ro[4, tid] = T.exp2(T.max(T.min((g63_1 - g_mid1) * log2e, 115.0), -115.0))
                    aux_rw[5, tid] = T.exp2(T.max(T.min(g_mid1 * log2e, 0.0), -115.0))
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    ep = T.exp2(T.max(T.min((G_sh[i, d] - aux_rw[6, d]) * log2e, 115.0), -115.0))
                    F1[i, d] = ep
                    Y0_sh[i, d] = T.Cast(ts, T.Cast(accum, X1_sh[i, d]) * (ep * aux_rw[5, d]))
                    H0_sh[i, d] = T.Cast(ts, T.Cast(accum, P1_sh[i, d]) / ep)
                    X0_sh[i, d] = T.Cast(ts, T.Cast(accum, Z1_sh[i, d]) * ep)
                T.sync_threads()

                # KDA WAVE 10 (kb=1 #1): T0=d_aqk@(K1/ep1), T2=d_pair@(K1/ep1)
                T.tcgen05_gemm(C_sh, H0_sh, T0_tmem, clear_accum=True, mbar=mbar_t0a[0])
                T.tcgen05_gemm(T_sh, H0_sh, T2_tmem, clear_accum=True, mbar=mbar_t2a[0])
                for i, d in T.Parallel(64, 64):
                    G_sh[i, d] = F1[i, d]
                    X1_sh[i, d] = Y0_sh[i, d]
                T.mbarrier_wait_parity(mbar_t0a[0], 1)
                T.mbarrier_wait_parity(mbar_t2a[0], 1)
                T.sync_threads()

                T.copy(T1_tmem, F1)
                for i, d in T.Parallel(64, 64):
                    H0_sh[i, d] = T.Cast(ts, F1[i, d] * (G_sh[i, d] * aux_rw[5, d]))
                T.sync_threads()
                if use_qk_l2norm:
                    T.copy(T0_tmem, F1)
                    for i, d in T.Parallel(64, 64):
                        F1[i, d] = (T.Cast(accum, H0_sh[i, d]) + F1[i, d] * G_sh[i, d]) * T.Cast(accum, Z1_sh[i, d])
                    T.reduce_sum(F1, row_f, dim=1, clear=True)
                    for i in T.Parallel(64):
                        aux_rw[3, i] = row_f[i]
                T.copy(T0_tmem, F1)
                for i, d in T.Parallel(64, 64):
                    ep = G_sh[i, d]
                    F1[i, d] = T.Cast(accum, H0_sh[i, d]) + F1[i, d] * ep
                    Y0_sh[i, d] = T.Cast(ts, T.Cast(accum, P1_sh[i, d]) * aux_ro[0, i] * ep)
                T.sync_threads()
                if use_qk_l2norm:
                    for i, d in T.Parallel(64, 64):
                        dot_q = aux_rw[1, i] + aux_rw[3, i]
                        dq1v = aux_ro[1, i] * (F1[i, d] * scale - T.Cast(accum, Z1_sh[i, d]) * inv_scale * dot_q)
                        dq0v = aux_ro[1, i] * (F0[i, d] - T.Cast(accum, Z0_sh[i, d]) * inv_scale * dot_q)
                        if not s_aligned:
                            is_live = aux_i32_sh[1, i] != 0
                            dq1v = T.if_then_else(is_live, dq1v, 0.0)
                            dq0v = T.if_then_else(is_live, dq0v, 0.0)
                        H0_sh[i, d] = T.Cast(ts, dq1v)
                        F0[i, d] = dq0v
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        Z0_sh[i, d] = T.Cast(ts, F0[i, d])
                else:
                    for i, d in T.Parallel(64, 64):
                        dq1v = F1[i, d] * scale
                        if not s_aligned:
                            dq1v = T.if_then_else(aux_i32_sh[1, i] != 0, dq1v, 0.0)
                        H0_sh[i, d] = T.Cast(ts, dq1v)
                T.sync_threads()

                # KDA WAVE 11 (FINAL): fused dK_ap1 overlapped with dQ_out STG.128
                T.tcgen05_gemm(C_sh, X0_sh, T0_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t0a[0])
                T.tcgen05_gemm(T_sh, Y0_sh, T0_tmem, transpose_A=True, clear_accum=False, mbar=mbar_t0b[0])
                for i, d in T.Parallel(64, 64):
                    if s_aligned:
                        dQ_out[bx, hx, t_base + i, 64 + d] = H0_sh[i, d]
                        if use_qk_l2norm:
                            dQ_out[bx, hx, t_base + i, d] = Z0_sh[i, d]
                    elif (t_base + i) < S:
                        dQ_out[bx, hx, t_base + i, 64 + d] = H0_sh[i, d]
                        if use_qk_l2norm:
                            dQ_out[bx, hx, t_base + i, d] = Z0_sh[i, d]
                T.mbarrier_wait_parity(mbar_t0a[0], 0)
                T.mbarrier_wait_parity(mbar_t0b[0], 1)
                T.sync_threads()

                T.copy(T0_tmem, F0)
                for i, d in T.Parallel(64, 64):
                    H0_sh[i, d] = T.Cast(ts, F0[i, d] / G_sh[i, d])
                T.copy(T2_tmem, F0)
                for i, d in T.Parallel(64, 64):
                    dkb_val = T.Cast(accum, X1_sh[i, d]) + F0[i, d] * G_sh[i, d]
                    Y0_sh[i, d] = T.Cast(ts, dkb_val)
                    F0[i, d] = dkb_val * T.Cast(accum, P1_sh[i, d])
                T.reduce_sum(F0, row_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    aux_rw[3, i] = row_f[i]
                T.copy(T3_tmem, F0)
                for i, d in T.Parallel(64, 64):
                    eks = aux_ro[4, d] / G_sh[i, d]
                    if use_seg:
                        F0[i, d] = T.if_then_else(aux_i32_sh[0, i] == aux_i32_sh[0, 63], F0[i, d] * eks, 0.0)
                    else:
                        F0[i, d] = F0[i, d] * eks
                T.sync_threads()

                if tid < 64:
                    t = t_base + tid
                    s_b = aux_rw[0, tid] + aux_ro[7, tid] + aux_rw[3, tid]
                    if s_aligned:
                        dBeta_out[bx, hx, t] = s_b
                    elif t < S:
                        dBeta_out[bx, hx, t] = T.if_then_else(aux_i32_sh[1, tid] != 0, s_b, 0.0)
                for i, d in T.Parallel(64, 64):
                    dks_e = F0[i, d]
                    kv = T.Cast(accum, P1_sh[i, d])
                    qv = T.Cast(accum, Z1_sh[i, d])
                    bi = aux_ro[0, i]
                    dkap = T.Cast(accum, H0_sh[i, d])
                    dkb_val = T.Cast(accum, Y0_sh[i, d])
                    G_sh[i, d] = dks_e * kv
                    F1[i, d] = -dks_e * kv + qv * F1[i, d] + (kv * bi) * dkb_val - kv * dkap
                    F0[i, d] = dks_e + dkap + dkb_val * bi
                T.sync_threads()

                a0 = 0.0
                a1 = 0.0
                a2 = 0.0
                a3 = 0.0
                for step in T.serial(8):
                    r_k = row_top - step * 4
                    a0 = a0 + G_sh[r_k, d_cs]
                    a1 = a1 + G_sh[r_k - 1, d_cs]
                    a2 = a2 + G_sh[r_k - 2, d_cs]
                    a3 = a3 + G_sh[r_k - 3, d_cs]
                aux_rw[4 + h_cs, d_cs] = (a0 + a1) + (a2 + a3)
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    G_sh[i, d] = F1[i, d]
                T.sync_threads()
                suf_acc = 0.0
                for step in T.serial(8):
                    r_s = row_top - step * 4
                    a0 = suf_acc + G_sh[r_s, d_cs]
                    a1 = a0 + G_sh[r_s - 1, d_cs]
                    a2 = a1 + G_sh[r_s - 2, d_cs]
                    a3 = a2 + G_sh[r_s - 3, d_cs]
                    G_sh[r_s, d_cs] = a0
                    G_sh[r_s - 1, d_cs] = a1
                    G_sh[r_s - 2, d_cs] = a2
                    G_sh[r_s - 3, d_cs] = a3
                    suf_acc = a3
                aux_rw[6 + h_cs, d_cs] = suf_acc
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    add_i = aux_ro[6, d] + aux_rw[4, d] + aux_rw[5, d] + T.if_then_else(i < 32, aux_rw[7, d], 0.0)
                    if s_aligned:
                        dDecay_out[bx, hx, t_base + i, 64 + d] = G_sh[i, d] + add_i
                    elif (t_base + i) < S:
                        dDecay_out[bx, hx, t_base + i, 64 + d] = T.if_then_else(
                            aux_i32_sh[1, i] != 0, G_sh[i, d] + add_i, 0.0
                        )

                if use_qk_l2norm:
                    for i, d in T.Parallel(64, 64):
                        F1[i, d] = F0[i, d] * T.Cast(accum, P1_sh[i, d])
                    T.reduce_sum(F1, row_f, dim=1, clear=True)
                    for i in T.Parallel(64):
                        aux_rw[3, i] = row_f[i]
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        dot_k = aux_rw[2, i] + aux_rw[3, i]
                        dk1v = aux_ro[2, i] * (F0[i, d] - T.Cast(accum, P1_sh[i, d]) * dot_k)
                        dk0v = aux_ro[2, i] * (F2[i, d] - T.Cast(accum, P0_sh[i, d]) * dot_k)
                        if not s_aligned:
                            is_live = aux_i32_sh[1, i] != 0
                            dk1v = T.if_then_else(is_live, dk1v, 0.0)
                            dk0v = T.if_then_else(is_live, dk0v, 0.0)
                        Y0_sh[i, d] = T.Cast(ts, dk1v)
                        Z0_sh[i, d] = T.Cast(ts, dk0v)
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        if s_aligned:
                            dK_out[bx, hx, t_base + i, 64 + d] = Y0_sh[i, d]
                            dK_out[bx, hx, t_base + i, d] = Z0_sh[i, d]
                        elif (t_base + i) < S:
                            dK_out[bx, hx, t_base + i, 64 + d] = Y0_sh[i, d]
                            dK_out[bx, hx, t_base + i, d] = Z0_sh[i, d]
                else:
                    for i, d in T.Parallel(64, 64):
                        dk1v = F0[i, d]
                        if not s_aligned:
                            dk1v = T.if_then_else(aux_i32_sh[1, i] != 0, dk1v, 0.0)
                        Y0_sh[i, d] = T.Cast(ts, dk1v)
                    T.sync_threads()
                    for i, d in T.Parallel(64, 64):
                        if s_aligned:
                            dK_out[bx, hx, t_base + i, 64 + d] = Y0_sh[i, d]
                        elif (t_base + i) < S:
                            dK_out[bx, hx, t_base + i, 64 + d] = Y0_sh[i, d]
            else:
                for i, d in T.Parallel(64, 64):
                    if s_aligned:
                        Y1_sh[i, d] = dO[bx, t_base + i, hx, 64 + d]
                    else:
                        t = t_base + i
                        Y1_sh[i, d] = T.if_then_else(t < S, dO[bx, T.min(t, S - 1), hx, 64 + d], T.Cast(ts, 0.0))
                    H0_sh[i, d] = dH_all[bx, hx, h_base + 64 + i, d]
                    H1_sh[i, d] = dH_all[bx, hx, h_base + 64 + i, 64 + d]
                T.copy(T2_tmem, F0)
                T.sync_threads()

                # GDR WAVE 3: T1+=dO1@PrevH01^T, T2=dQK_raw, T3=dK_inter1 + PrevH[64:128] load
                T.tcgen05_gemm(Y1_sh, P1_sh, T1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t1b[0])
                T.tcgen05_gemm(C_sh, Z0_sh, T2_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t2a[0])
                T.tcgen05_gemm(Y1_sh, Z1_sh, T2_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t2b[0])
                T.tcgen05_gemm(Z0_sh, H0_sh, T3_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t3a[0])
                T.tcgen05_gemm(Z1_sh, H1_sh, T3_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t3b[0])
                for i, d in T.Parallel(64, 64):
                    P0_sh[i, d] = PrevH[bx, hx, h_base + 64 + i, d]
                    Y0_sh[i, d] = PrevH[bx, hx, h_base + 64 + i, 64 + d]
                T.mbarrier_wait_parity(mbar_t1b[0], 0)
                T.mbarrier_wait_parity(mbar_t2a[0], 1)
                T.mbarrier_wait_parity(mbar_t2b[0], 1)
                T.mbarrier_wait_parity(mbar_t3a[0], 1)
                T.mbarrier_wait_parity(mbar_t3b[0], 1)
                T.sync_threads()

                for i, d in T.Parallel(64, 64):
                    Z0_sh[i, d] = T.Cast(ts, -F0[i, d])
                T.copy(T1_tmem, F1)
                T.copy(T2_tmem, F0)
                if use_decay:
                    if span_v <= 100.0:
                        for i, j in T.Parallel(64, 64):
                            P1_sh[i, j] = T.Cast(ts, T.if_then_else(i >= j, F0[i, j] * (aux_s[6, i] * aux_s[7, j]), 0.0))
                    else:
                        for i, j in T.Parallel(64, 64):
                            diff_l2 = T.max(T.min(aux_s[0, i] - aux_s[0, j], exp_cap_log2), -115.0)
                            P1_sh[i, j] = T.Cast(ts, T.if_then_else(i >= j, F0[i, j] * T.exp2(diff_l2), 0.0))
                    for i, d in T.Parallel(64, 64):
                        eg_i = aux_s[1, i]
                        C_sh[i, d] = T.Cast(ts, T.Cast(accum, C_sh[i, d]) * eg_i)
                        Y1_sh[i, d] = T.Cast(ts, T.Cast(accum, Y1_sh[i, d]) * eg_i)
                else:
                    for i, j in T.Parallel(64, 64):
                        P1_sh[i, j] = T.Cast(ts, T.if_then_else(i >= j, F0[i, j], 0.0))
                T.sync_threads()

                # GDR WAVE 4: T1=dQ_inter1*eg, T2=-dW1 + PrevH*dH[64:128] + K_hat[64:128]
                T.tcgen05_gemm(C_sh, P0_sh, T1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t1a[0])
                T.tcgen05_gemm(Y1_sh, Y0_sh, T1_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t1b[0])
                T.tcgen05_gemm(X0_sh, P0_sh, T2_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t2a[0])
                T.tcgen05_gemm(X1_sh, Y0_sh, T2_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t2b[0])
                if use_decay:
                    for d, j in T.Parallel(64, 64):
                        F0[d, j] = T.Cast(accum, P0_sh[d, j]) * T.Cast(accum, H0_sh[d, j]) + T.Cast(
                            accum, Y0_sh[d, j]
                        ) * T.Cast(accum, H1_sh[d, j])
                for i, d in T.Parallel(64, 64):
                    Z1_sh[i, d] = K_hat[bx, qh, t_base + i, 64 + d]
                T.mbarrier_wait_parity(mbar_t1a[0], 0)
                T.mbarrier_wait_parity(mbar_t1b[0], 1)
                T.mbarrier_wait_parity(mbar_t2a[0], 0)
                T.mbarrier_wait_parity(mbar_t2b[0], 0)
                T.sync_threads()

                if use_decay:
                    T.reduce_sum(F0, row_f, dim=1, clear=True)
                    for d in T.Parallel(64):
                        aux_s[11, d] = row_f[d]
                T.copy(T2_tmem, F0)
                for i, d in T.Parallel(64, 64):
                    X1_sh[i, d] = T.Cast(ts, -F0[i, d])
                    H0_sh[i, d] = Q_hat[bx, qh, t_base + i, d]
                    H1_sh[i, d] = Q_hat[bx, qh, t_base + i, 64 + d]
                    P0_sh[i, d] = K_hat[bx, qh, t_base + i, d]
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    be = aux_s[3, i] * aux_s[1, i]
                    Y0_sh[i, d] = T.Cast(ts, T.Cast(accum, P0_sh[i, d]) * be)
                    Y1_sh[i, d] = T.Cast(ts, T.Cast(accum, Z1_sh[i, d]) * be)
                T.sync_threads()

                # GDR WAVE 5: T0+=dT_w, T2=dQ_intra0, T1+=dQ_intra1 + dg_state1 + dK_inter0*ed + K_beta
                T.tcgen05_gemm(Z0_sh, Y0_sh, T0_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t0a[0])
                T.tcgen05_gemm(X1_sh, Y1_sh, T0_tmem, transpose_B=True, clear_accum=False, mbar=mbar_t0b[0])
                T.tcgen05_gemm(P1_sh, P0_sh, T2_tmem, clear_accum=True, mbar=mbar_t2a[0])
                T.tcgen05_gemm(P1_sh, Z1_sh, T1_tmem, clear_accum=False, mbar=mbar_t1a[0])
                if use_decay:
                    for gi in T.serial(64):
                        dg_state_v = dg_state_v + aux_s[11, gi]
                for i, d in T.Parallel(64, 64):
                    F2[i, d] = F2[i, d] * aux_s[2, i]
                    bi = aux_s[3, i]
                    C_sh[i, d] = T.Cast(ts, T.Cast(accum, P0_sh[i, d]) * bi)
                    X0_sh[i, d] = T.Cast(ts, T.Cast(accum, Z1_sh[i, d]) * bi)
                T.mbarrier_wait_parity(mbar_t0a[0], 0)
                T.mbarrier_wait_parity(mbar_t0b[0], 1)
                T.mbarrier_wait_parity(mbar_t1a[0], 1)
                T.mbarrier_wait_parity(mbar_t2a[0], 1)
                T.sync_threads()

                T.copy(T2_tmem, F0)
                for i, d in T.Parallel(64, 64):
                    F1[i, d] = F1[i, d] * aux_s[1, i] + F0[i, d]
                if need_dot_q:
                    for i, d in T.Parallel(64, 64):
                        F0[i, d] = F1[i, d] * T.Cast(accum, H0_sh[i, d])
                    T.reduce_sum(F0, row_f, dim=1, clear=True)
                    for i in T.Parallel(64):
                        aux_s[9, i] = row_f[i]
                T.copy(T0_tmem, F0)
                for i, j in T.Parallel(64, 64):
                    Y0_sh[i, j] = T.Cast(ts, F0[i, j])
                if need_dot_q:
                    T.copy(T1_tmem, F0)
                    for i, d in T.Parallel(64, 64):
                        F0[i, d] = F0[i, d] * T.Cast(accum, H1_sh[i, d])
                    T.reduce_sum(F0, row_f, dim=1, clear=True)
                    for i in T.Parallel(64):
                        aux_s[8, i] = aux_s[9, i] + row_f[i]
                T.copy(T1_tmem, F0)
                T.sync_threads()

                # GDR WAVE 6: T0=T^T@dT, T1=dK_beta_g0, T2=dK_beta_g1 + dQ_out[0:64] stage
                T.tcgen05_gemm(T_sh, Y0_sh, T0_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t0a[0])
                T.tcgen05_gemm(T_sh, Z0_sh, T1_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t1a[0])
                T.tcgen05_gemm(T_sh, X1_sh, T2_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t2a[0])
                for i, d in T.Parallel(64, 64):
                    if use_qk_l2norm:
                        Y1_sh[i, d] = T.Cast(
                            ts, aux_s[4, i] * (F1[i, d] * scale - T.Cast(accum, H0_sh[i, d]) * inv_scale * aux_s[8, i])
                        )
                    else:
                        Y1_sh[i, d] = T.Cast(ts, F1[i, d] * scale)
                T.mbarrier_wait_parity(mbar_t0a[0], 1)
                T.mbarrier_wait_parity(mbar_t1a[0], 0)
                T.mbarrier_wait_parity(mbar_t2a[0], 0)
                T.sync_threads()

                if use_qk_l2norm:
                    for i, d in T.Parallel(64, 64):
                        Z0_sh[i, d] = T.Cast(
                            ts, aux_s[4, i] * (F0[i, d] * scale - T.Cast(accum, H1_sh[i, d]) * inv_scale * aux_s[8, i])
                        )
                else:
                    for i, d in T.Parallel(64, 64):
                        Z0_sh[i, d] = T.Cast(ts, F0[i, d] * scale)
                T.copy(T0_tmem, F0)
                for i, j in T.Parallel(64, 64):
                    Y0_sh[i, j] = T.Cast(ts, -F0[i, j])
                T.copy(T3_tmem, F1)
                for i, d in T.Parallel(64, 64):
                    F1[i, d] = F1[i, d] * aux_s[2, i]
                if use_decay:
                    for i, d in T.Parallel(64, 64):
                        F0[i, d] = F2[i, d] * T.Cast(accum, P0_sh[i, d]) + F1[i, d] * T.Cast(accum, Z1_sh[i, d])
                    T.reduce_sum(F0, row_f, dim=1, clear=True)
                    for i in T.Parallel(64):
                        aux_s[11, i] = row_f[i]
                T.sync_threads()

                # GDR WAVE 7: T0=dA, T3=dQK_m^T@Q0 + dQ_out STG.128 + dg_end_pkd
                T.tcgen05_gemm(Y0_sh, T_sh, T0_tmem, transpose_B=True, clear_accum=True, mbar=mbar_t0a[0])
                T.tcgen05_gemm(P1_sh, H0_sh, T3_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t3a[0])
                for i, d in T.Parallel(64, 64):
                    if s_aligned:
                        dQ_out[bx, t_base + i, hx, d] = Y1_sh[i, d]
                        dQ_out[bx, t_base + i, hx, 64 + d] = Z0_sh[i, d]
                    elif (t_base + i) < S:
                        dQ_out[bx, t_base + i, hx, d] = Y1_sh[i, d]
                        dQ_out[bx, t_base + i, hx, 64 + d] = Z0_sh[i, d]
                if use_decay:
                    for gi in T.serial(64):
                        dg_end_pkd_v = dg_end_pkd_v + aux_s[11, gi]
                T.mbarrier_wait_parity(mbar_t0a[0], 0)
                T.mbarrier_wait_parity(mbar_t3a[0], 0)
                T.sync_threads()

                T.copy(T3_tmem, F0)
                for i, d in T.Parallel(64, 64):
                    F2[i, d] = F2[i, d] + F0[i, d]
                T.copy(T0_tmem, F0)
                if use_decay:
                    if span_v <= 100.0:
                        for i, j in T.Parallel(64, 64):
                            T_sh[i, j] = T.Cast(ts, T.if_then_else(i > j, F0[i, j] * (aux_s[6, i] * aux_s[7, j]), 0.0))
                    else:
                        for i, j in T.Parallel(64, 64):
                            diff_l2 = T.max(T.min(aux_s[0, i] - aux_s[0, j], exp_cap_log2), -115.0)
                            T_sh[i, j] = T.Cast(ts, T.if_then_else(i > j, F0[i, j] * T.exp2(diff_l2), 0.0))
                else:
                    for i, j in T.Parallel(64, 64):
                        T_sh[i, j] = T.Cast(ts, T.if_then_else(i > j, F0[i, j], 0.0))
                T.copy(T1_tmem, F0)
                for i, d in T.Parallel(64, 64):
                    bg0 = F0[i, d] * aux_s[1, i]
                    F2[i, d] = F2[i, d] + bg0 * aux_s[3, i]
                    F0[i, d] = bg0 * T.Cast(accum, P0_sh[i, d])
                T.reduce_sum(F0, row_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    aux_s[6, i] = row_f[i]
                T.copy(T2_tmem, F0)
                for i, d in T.Parallel(64, 64):
                    bg1 = F0[i, d] * aux_s[1, i]
                    F1[i, d] = F1[i, d] + bg1 * aux_s[3, i]
                    F0[i, d] = bg1 * T.Cast(accum, Z1_sh[i, d])
                T.reduce_sum(F0, row_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    aux_s[7, i] = row_f[i]
                T.sync_threads()

                # GDR WAVE 8 (FINAL): 5 MMAs across ALL 4 TMEM tiles
                T.tcgen05_gemm(P1_sh, H1_sh, T0_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t0a[0])
                T.tcgen05_gemm(T_sh, X0_sh, T0_tmem, transpose_A=True, clear_accum=False, mbar=mbar_t0b[0])
                T.tcgen05_gemm(T_sh, P0_sh, T1_tmem, clear_accum=True, mbar=mbar_t1a[0])
                T.tcgen05_gemm(T_sh, Z1_sh, T2_tmem, clear_accum=True, mbar=mbar_t2a[0])
                T.tcgen05_gemm(T_sh, C_sh, T3_tmem, transpose_A=True, clear_accum=True, mbar=mbar_t3a[0])
                T.mbarrier_wait_parity(mbar_t0a[0], 1)
                T.mbarrier_wait_parity(mbar_t0b[0], 0)
                T.mbarrier_wait_parity(mbar_t1a[0], 1)
                T.mbarrier_wait_parity(mbar_t2a[0], 1)
                T.mbarrier_wait_parity(mbar_t3a[0], 1)
                T.sync_threads()

                T.copy(T0_tmem, F0)
                for i, d in T.Parallel(64, 64):
                    F1[i, d] = F1[i, d] + F0[i, d]
                T.copy(T3_tmem, F0)
                for i, d in T.Parallel(64, 64):
                    F2[i, d] = F2[i, d] + F0[i, d]
                T.copy(T1_tmem, F0)
                for i, d in T.Parallel(64, 64):
                    dkk0 = F0[i, d]
                    F2[i, d] = F2[i, d] + dkk0 * aux_s[3, i]
                    F0[i, d] = dkk0 * T.Cast(accum, P0_sh[i, d])
                T.reduce_sum(F0, row_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    aux_s[0, i] = row_f[i]
                T.copy(T2_tmem, F0)
                for i, d in T.Parallel(64, 64):
                    dkk1 = F0[i, d]
                    F1[i, d] = F1[i, d] + dkk1 * aux_s[3, i]
                    F0[i, d] = dkk1 * T.Cast(accum, Z1_sh[i, d])
                T.reduce_sum(F0, row_f, dim=1, clear=True)
                for i in T.Parallel(64):
                    aux_s[11, i] = row_f[i]
                if need_dot_k:
                    for i, d in T.Parallel(64, 64):
                        F0[i, d] = F2[i, d] * T.Cast(accum, P0_sh[i, d]) + F1[i, d] * T.Cast(accum, Z1_sh[i, d])
                    T.reduce_sum(F0, row_f, dim=1, clear=True)
                    for i in T.Parallel(64):
                        aux_s[9, i] = row_f[i]
                T.sync_threads()

                for i, d in T.Parallel(64, 64):
                    if use_qk_l2norm:
                        ki = aux_s[5, i]
                        dk = aux_s[9, i]
                        Y0_sh[i, d] = T.Cast(ts, ki * (F2[i, d] - T.Cast(accum, P0_sh[i, d]) * dk))
                        Y1_sh[i, d] = T.Cast(ts, ki * (F1[i, d] - T.Cast(accum, Z1_sh[i, d]) * dk))
                    else:
                        Y0_sh[i, d] = T.Cast(ts, F2[i, d])
                        Y1_sh[i, d] = T.Cast(ts, F1[i, d])
                T.sync_threads()
                for i, d in T.Parallel(64, 64):
                    if s_aligned:
                        dK_out[bx, t_base + i, hx, d] = Y0_sh[i, d]
                        dK_out[bx, t_base + i, hx, 64 + d] = Y1_sh[i, d]
                    elif (t_base + i) < S:
                        dK_out[bx, t_base + i, hx, d] = Y0_sh[i, d]
                        dK_out[bx, t_base + i, hx, 64 + d] = Y1_sh[i, d]

                if tid < 64:
                    pk_i = aux_s[6, tid] + aux_s[7, tid] + aux_s[0, tid] + aux_s[11, tid]
                    t = t_base + tid
                    if t < S:
                        dBeta_out[bx, t, hx] = T.Cast(ts, aux_s[10, tid] + pk_i)
                    if use_decay:
                        dg_i = aux_s[8, tid] + 2.0 * aux_s[3, tid] * pk_i - aux_s[9, tid]
                        extra = T.if_then_else(tid == 63, dg_state_v * aux_s[1, 63] + dg_end_pkd_v, 0.0)
                        aux_s[2, tid] = dg_i + extra
                if use_decay:
                    T.sync_threads()
                    if tid < 4:
                        g_seg = T.min(tid, 3)
                        rev_acc = 0.0
                        for si in T.serial(16):
                            idx = g_seg * 16 + (15 - si)
                            rev_acc = rev_acc + aux_s[2, idx]
                            aux_s[6, idx] = rev_acc
                        aux_s[7, g_seg] = rev_acc
                    T.sync_threads()
                    if tid < 64:
                        g_seg = tid >> 4
                        off_v = (
                            T.if_then_else(g_seg <= 2, aux_s[7, 3], 0.0)
                            + T.if_then_else(g_seg <= 1, aux_s[7, 2], 0.0)
                            + T.if_then_else(g_seg <= 0, aux_s[7, 1], 0.0)
                        )
                        t = t_base + tid
                        if t < S:
                            dDecay_out[bx, t, hx] = T.Cast(ts, aux_s[6, tid] + off_v)
                else:
                    if tid < 64:
                        t = t_base + tid
                        if t < S:
                            dDecay_out[bx, t, hx] = T.Cast(ts, 0.0)

    return chunk_bwd_fused_128_sm100


# ==============================================================================
# UNIFIED THREAD-SAFE TVM-FFI BUILDERS (SHARED BY GDR & KDA WRAPPERS)
# ==============================================================================

_FFI_CACHE: dict[tuple, object] = {}
_FFI_LOCK = threading.Lock()
_SDS = jax.ShapeDtypeStruct


def _tl_ffi(key: tuple, prim_fn, out_specs, *, pass_configs=None):
    with _FFI_LOCK:
        fn = _FFI_CACHE.get(key)
        if fn is None:
            kw = {"output_shape_dtype": out_specs, "compile_flags": _DEFAULT_COMPILE_FLAGS}
            if pass_configs is not None:
                kw["pass_configs"] = pass_configs
            fn = build_tilelang_call(prim_fn(), **kw)
            _FFI_CACHE[key] = fn
        return fn


def get_sm100_init_ffi(B, S, Hq, Hv, Dq, Dv, dtype, *, vector_gate: bool = False):
    key = ("init", B, S, Hq, Hv, Dq, Dv, str(jnp.dtype(dtype)), vector_gate)
    return _tl_ffi(
        key,
        lambda: make_init_state_prim_func(B, S, Hv, Dq, Dv, dtype, num_qk_heads=Hq, vector_gate=vector_gate),
        _SDS((B, Hv, Dq, Dv), jnp.float32),
    )


def get_sm100_reduce_qk_ffi(B, S, Hq, Hv, Dq, dtype):
    key, s = ("red_qk", B, S, Hq, Hv, Dq, str(jnp.dtype(dtype))), _SDS((B, S, Hq, Dq), dtype)
    return _tl_ffi(key, lambda: make_reduce_grouped_qk_prim_func(B, S, Hq, Hv, Dq, dtype), (s, s))


def get_sm100_local_run_ffi(B, L, L_seg, continue_initial_state: bool):
    key, s = ("lrun", B, L, L_seg, bool(continue_initial_state)), _SDS((B, ((L + 63) // 64) * 64), jnp.int32)
    return _tl_ffi(
        key,
        lambda: make_build_local_run_prim_func(
            batch=B, seq_len=L, seg_len=L_seg, block_t=64, continue_initial_state=continue_initial_state
        ),
        (s, s),
    )


def get_sm100_wy_prep_ffi(B, S, Hq, Hv, scale, use_decay, use_qk_l2norm, dtype, *, vector_gate, use_seg=False):
    k = (
        "wy",
        B,
        S,
        Hq,
        Hv,
        round(float(scale), 8),
        bool(use_decay),
        bool(use_qk_l2norm),
        str(jnp.dtype(dtype)),
        vector_gate,
        bool(use_seg),
    )
    Sp, f32 = ((S + 63) // 64) * 64, jnp.float32
    s_v, s_q, s_q1 = _SDS((B, Hv, Sp, 128), dtype), _SDS((B, Hq, Sp, 128), dtype), _SDS((B, Hq, Sp), f32)
    specs = (
        s_v,
        s_v,
        _SDS((B, Hv, Sp, 128) if vector_gate else (B, Hv, Sp), f32),
        _SDS((B, Hv, Sp, 64), dtype),
        _SDS((B, Hv, Sp, 64) if vector_gate else (1, 1, 1, 1), dtype),
        s_q,
        s_q,
        s_q1,
        s_q1,
    )
    return _tl_ffi(
        k,
        functools.partial(
            make_chunk_wy_prep_sm100_prim_func,
            B,
            S,
            Hq,
            Hv,
            float(scale),
            use_decay,
            use_qk_l2norm,
            dtype,
            vector_gate=vector_gate,
            use_seg=use_seg,
        ),
        specs,
        pass_configs=pass_configs_sm100(),
    )


def get_sm100_state_rec_ffi(B, S, Hq, Hv, use_decay, dtype, *, vector_gate, cpo=1, emit_post_h=False, use_seg=False):
    k = ("rec", B, S, Hq, Hv, bool(use_decay), str(jnp.dtype(dtype)), vector_gate, cpo, bool(emit_post_h), bool(use_seg))
    NC = (S + 63) // 64
    ps = (B * ((NC + cpo - 1) // cpo), Hv, 128, 128) if (vector_gate and emit_post_h) else (1, 1, 1, 1)
    specs = (
        _SDS((B, Hv, 128, 128), jnp.float32),
        _SDS((B, Hv, NC * 128, 128), dtype),
        _SDS((B, Hv, NC * 64, 128), dtype),
        _SDS(ps, jnp.float32),
    )
    return _tl_ffi(
        k,
        functools.partial(
            make_chunk_state_recurrence_sm100_prim_func,
            B,
            S,
            Hv,
            use_decay,
            dtype,
            num_qk_heads=Hq,
            vector_gate=vector_gate,
            chunks_per_out=cpo,
            emit_post_h=emit_post_h,
            use_seg=use_seg,
        ),
        specs,
        pass_configs=pass_configs_sm100(disable_tma=True),
    )


def get_sm100_chunk_out_ffi(B, S, Hq, Hv, use_decay, dtype, *, vector_gate, use_seg=False):
    k = ("out", B, S, Hq, Hv, bool(use_decay), str(jnp.dtype(dtype)), vector_gate, bool(use_seg))
    spec = _SDS((B, Hv, S, 128) if vector_gate else (B, S, Hv, 128), jnp.float32 if vector_gate else dtype)
    return _tl_ffi(
        k,
        functools.partial(
            make_chunk_output_sm100_prim_func,
            B,
            S,
            Hv,
            use_decay,
            dtype,
            num_qk_heads=Hq,
            vector_gate=vector_gate,
            use_seg=use_seg,
        ),
        spec,
        pass_configs=pass_configs_sm100(),
    )


def get_sm100_bwd_dh_ffi(B, S, Hq, Hv, use_decay, dtype, *, vector_gate, cpo=1, use_seg=False, use_post_grad=False):
    k = (
        "dh",
        B,
        S,
        Hq,
        Hv,
        bool(use_decay),
        str(jnp.dtype(dtype)),
        vector_gate,
        cpo,
        bool(use_seg),
        bool(use_post_grad),
    )
    NC = (S + 63) // 64
    specs = (
        _SDS((B, Hv, NC * 128, 128), dtype),
        _SDS((B, Hv, NC * 64, 128), dtype),
        _SDS((B, Hv, 128, 128), jnp.float32),
    )
    return _tl_ffi(
        k,
        functools.partial(
            make_chunk_bwd_dh_sm100_prim_func,
            B,
            S,
            Hv,
            use_decay,
            dtype,
            num_qk_heads=Hq,
            vector_gate=vector_gate,
            chunks_per_out=cpo,
            use_seg=use_seg,
            use_post_grad=use_post_grad,
        ),
        specs,
        pass_configs=pass_configs_sm100(),
    )


def get_sm100_bwd_fused_ffi(B, S, Hq, Hv, scale, use_decay, use_qk_l2norm, dtype, *, vector_gate, use_seg=False):
    k = (
        "bwd",
        B,
        S,
        Hq,
        Hv,
        round(float(scale), 8),
        bool(use_decay),
        bool(use_qk_l2norm),
        str(jnp.dtype(dtype)),
        vector_gate,
        bool(use_seg),
    )
    vs, b_dt = _SDS((B, Hv, S, 128) if vector_gate else (B, S, Hv, 128), dtype), (jnp.float32 if vector_gate else dtype)
    specs = (
        vs,
        vs,
        vs,
        _SDS((B, Hv, S) if vector_gate else (B, S, Hv), b_dt),
        _SDS((B, Hv, S, 128) if vector_gate else (B, S, Hv), b_dt),
    )
    return _tl_ffi(
        k,
        functools.partial(
            make_chunk_bwd_fused_128_sm100_prim_func,
            B,
            S,
            Hv,
            float(scale),
            use_decay,
            use_qk_l2norm,
            dtype,
            num_qk_heads=Hq,
            vector_gate=vector_gate,
            use_seg=use_seg,
        ),
        specs,
        pass_configs=pass_configs_sm100(),
    )
