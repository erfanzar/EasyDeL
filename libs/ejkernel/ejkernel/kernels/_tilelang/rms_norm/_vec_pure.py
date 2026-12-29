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

"""SMSP-balanced 128-bit pure-``T.vectorized`` ``@T.prim_func`` builders for TileLang ``rms_norm``.

Uses ONLY power-of-two, 4-SMSP-balanced block widths ``BV in {128, 256}`` (4 or 8
warps/CTA -> exactly 1 or 2 warps per SM sub-partition on Blackwell SM100/SM103)
so every production width ``H in {1024, 2048, 2304, 2560, 2688, 3072, 4096, 5120,
6144, 7168, 8192}`` avoids SMSP register-file imbalance and persistent tail waves:

- ``HT = 1`` (``128 <= GV <= 256``, ``BV in {128, 256}``):
  ``H=1024/2048`` bf16. Forward processes 2x4 rows/CTA with branch-free 4x
  ``LDG.E.128`` loads; backward uses paired 2-row persistent CTAs (``4/SM`` for
  ``BV=256``, ``8/SM`` for ``BV=128`` -> exact 1.00 full GPU wave, zero tail).
- ``HT = 2`` (``384 < GV <= 512``, ``BV = 256``):
  ``H=4096`` bf16 / ``H=2048`` fp32. Forward processes 2x2 rows/CTA (4x
  ``LDG.E.128``); backward keeps ``w_sh`` & bank-conflict-free ``dw_sh[2, VEC, 257]``
  in SMEM at ~40 regs/thread (``4/SM`` -> exact 1.00 wave).
- ``HT = 3`` (``256 < GV <= 384 -> BV=128``, ``512 < GV <= 768 -> BV=256``):
  ``H=2304/2560/2688/3072/5120/6144`` bf16 & ``H=2560/2688/3072`` fp32. Forward
  processes 2x2 rows/CTA (6x ``LDG.E.128``); backward keeps ``w_sh`` & ``dw_sh``
  in bank-conflict-free SMEM (~44-48 regs/thread, ``8/SM`` for ``BV=128``, ``4/SM``
  for ``BV=256`` -> 1024 threads/SM, exact 1.00 wave).
- ``HT = 4`` (``768 < GV <= 1024``, ``BV = 256``):
  ``H=7168/8192`` bf16 / ``H=4096`` fp32. Forward processes 4 rows/CTA (4x
  ``LDG.E.128``); backward uses ``w_sh`` & ``dw_sh`` in SMEM (``4/SM`` -> 1.00 wave).

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local annotations cleanly. Contains zero ``ast.IfExp``,
    zero ``T.rsqrt``, exact IEEE FP32 math, and zero ``T.sync_threads()``
    inside divergent runtime branches.
"""

try:
    import tilelang.language as T
except ModuleNotFoundError:  # pragma: no cover - tilelang is optional on CPU/TPU hosts
    T = None

from ejkernel.callib._tilelang_ffi import tilelang_dynamic


def resolve_rms_pure_vec_tiling(
    group_size: int,
    vec: int,
    *,
    threads: int | None = None,
) -> tuple[int, int, int]:
    """Return ``(vec, bv, ht)`` using strictly 4-SMSP-balanced ``bv in {128, 256}``.

    Returns ``(vec, 0, 0)`` outside ``128 <= GV <= 1024``, when ``vec < 2``, or
    when an explicit ``threads`` override is requested.
    """
    if threads is not None or vec < 2:
        return 1, 0, 0
    gv = int(group_size) // int(vec)
    if 128 <= gv <= 256:
        bv = 128 if gv <= 128 else 256
        return int(vec), bv, 1
    if 256 < gv <= 384:
        return int(vec), 128, 3
    if 384 < gv <= 512:
        return int(vec), 256, 2
    if 512 < gv <= 768:
        return int(vec), 256, 3
    if 768 < gv <= 1024:
        return int(vec), 256, 4
    return int(vec), 0, 0


def resolve_pure_vec_row_blocks(num_rows: int, n_groups: int, bv: int, ht: int) -> int:
    """Choose tail-wave-free persistent ``PB`` across 148 B300 SMs for ``bv in {128, 256}``.

    Launches exact power-of-two CTAs/SM matching SM100's 4-SMSP resident capacity:
    ``8 CTAs/SM`` for ``BV=128`` (1 warp/SMSP) and ``4 CTAs/SM`` for ``BV=256``
    (2 warps/SMSP), both yielding 1024 threads/SM in 1.00 exact wave with zero
    persistent tail waves and L2-resident ``DWPartials`` (4.8-19.4 MB).
    """
    _ = ht
    nr = int(num_rows)
    ng = max(1, int(n_groups))
    ctas_per_sm = 8 if int(bv) <= 128 else 4
    target_ctas = 148 * ctas_per_sm
    max_pb = max(1, min(target_ctas, (target_ctas + ng - 1) // ng))
    return max(1, min(max_pb, nr))


def build_rms_norm_fwd_vec_pure(
    *,
    ng: int,
    g: int,
    gv: int,
    vec: int,
    pure_bv: int,
    pure_ht: int,
    has_weight: bool,
    has_offset: bool,
    fp32_scale: bool,
    save_rstd: bool,
    eps_f: float,
    offset_f: float,
    x_ts: str,
    w_ts: str,
    comp_ts: str,
    out_ts: str,
):
    """Build SMSP-balanced pure-``T.vectorized`` ``RMSNorm`` forward ``@T.prim_func``."""
    accum = "float32"
    NG = int(ng)
    GV = int(gv)
    VEC = int(vec)
    PURE_BV = int(pure_bv)
    PURE_HT = int(pure_ht)
    NUM_WARPS = PURE_BV // 32
    G_f = float(g)
    HAS_WEIGHT = bool(has_weight)
    HAS_OFFSET = bool(has_offset)
    SAVE_RSTD = bool(save_rstd)
    COMP_IS_F32 = comp_ts == accum
    OUT_IS_F32 = out_ts == accum
    DIRECT_SCALE = bool(fp32_scale) or COMP_IS_F32
    W_SPLIT4 = (VEC == 8) and (w_ts == accum)
    OUT_SPLIT4 = (VEC == 8) and (out_ts == accum)

    N = tilelang_dynamic("N", "int32")
    RSTD_N = N if SAVE_RSTD else 1
    RSTD_G = NG if SAVE_RSTD else 1
    W_NG = NG if HAS_WEIGHT else 1
    W_GV = GV if HAS_WEIGHT else 1
    W_VEC = VEC if HAS_WEIGHT else 1

    if PURE_HT == 1:

        @T.prim_func
        def rms_norm_fwd_vec_pure_ht1(
            X: T.Tensor((N, NG, GV, VEC), x_ts),
            Weight: T.Tensor((W_NG, W_GV, W_VEC), w_ts),
            Out: T.Tensor((N, NG, GV, VEC), out_ts),
            Rstd: T.Tensor((RSTD_N, RSTD_G), accum),
        ):
            with T.Kernel(T.ceildiv(N, 8), NG, threads=PURE_BV) as (bx, g_idx):
                tid = T.get_thread_binding(0)

                s_red = T.alloc_shared((4, PURE_BV), accum)
                s_w0 = T.alloc_shared((4, 33), accum)
                stat_sh = T.alloc_shared((4,), accum)

                x0 = T.alloc_local((VEC,), x_ts)
                x1 = T.alloc_local((VEC,), x_ts)
                x2 = T.alloc_local((VEC,), x_ts)
                x3 = T.alloc_local((VEC,), x_ts)
                out_loc = T.alloc_local((VEC,), out_ts)
                if HAS_WEIGHT:
                    w_raw = T.alloc_local((VEC,), w_ts)
                    w_eff_loc = T.alloc_local((VEC,), accum)
                else:
                    _w_ref = T.alloc_local((1,), w_ts)
                    _w_ref[0] = Weight[0, 0, 0]

                r_base = T.alloc_var("int32")
                r0 = T.alloc_var("int32")
                r1 = T.alloc_var("int32")
                r2 = T.alloc_var("int32")
                r3 = T.alloc_var("int32")
                sr0 = T.alloc_var("int32")
                sr1 = T.alloc_var("int32")
                sr2 = T.alloc_var("int32")
                sr3 = T.alloc_var("int32")
                offset_c = T.alloc_var(accum)
                s0 = T.alloc_var(accum)
                s1 = T.alloc_var(accum)
                s2 = T.alloc_var(accum)
                s3 = T.alloc_var(accum)
                xv = T.alloc_var(accum)
                acc_w = T.alloc_var(accum)
                acc0 = T.alloc_var(accum)
                acc1 = T.alloc_var(accum)
                acc2 = T.alloc_var(accum)
                acc3 = T.alloc_var(accum)
                inv_t = T.alloc_var(accum)
                inv0 = T.alloc_var(accum)
                inv1 = T.alloc_var(accum)
                inv2 = T.alloc_var(accum)
                inv3 = T.alloc_var(accum)
                val_out = T.alloc_var(accum)
                x_hat_c = T.alloc_var(accum)

                if not SAVE_RSTD:
                    if (bx == 0) & (g_idx == 0) & (tid == 0):
                        Rstd[0, 0] = 0.0

                if (not DIRECT_SCALE) and HAS_OFFSET:
                    offset_c = T.Cast(accum, T.Cast(comp_ts, offset_f))
                else:
                    offset_c = offset_f

                if HAS_WEIGHT:
                    if tid < GV:
                        if W_SPLIT4:
                            for e in T.vectorized(4):
                                w_raw[e] = Weight[g_idx, tid, e]
                            for e in T.vectorized(4):
                                w_raw[4 + e] = Weight[g_idx, tid, 4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                w_raw[e] = Weight[g_idx, tid, e]
                        for e in T.unroll(VEC):
                            if DIRECT_SCALE:
                                if HAS_OFFSET:
                                    w_eff_loc[e] = T.Cast(accum, w_raw[e]) + offset_f
                                else:
                                    w_eff_loc[e] = T.Cast(accum, w_raw[e])
                            else:
                                w_bc = T.Cast(accum, T.Cast(comp_ts, w_raw[e]))
                                if HAS_OFFSET:
                                    w_eff_loc[e] = T.Cast(accum, T.Cast(comp_ts, w_bc + offset_c))
                                else:
                                    w_eff_loc[e] = w_bc

                for b_it in T.serial(2):
                    r_base = bx * 8 + b_it * 4
                    r0 = r_base
                    r1 = r_base + 1
                    r2 = r_base + 2
                    r3 = r_base + 3
                    sr0 = T.min(r0, N - 1)
                    sr1 = T.min(r1, N - 1)
                    sr2 = T.min(r2, N - 1)
                    sr3 = T.min(r3, N - 1)

                    # Branch-free 4x LDG.E.128 loads in one basic block.
                    s0 = 0.0
                    s1 = 0.0
                    s2 = 0.0
                    s3 = 0.0
                    if tid < GV:
                        for e in T.vectorized(VEC):
                            x0[e] = X[sr0, g_idx, tid, e]
                        for e in T.vectorized(VEC):
                            x1[e] = X[sr1, g_idx, tid, e]
                        for e in T.vectorized(VEC):
                            x2[e] = X[sr2, g_idx, tid, e]
                        for e in T.vectorized(VEC):
                            x3[e] = X[sr3, g_idx, tid, e]
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x0[e])
                            s0 = s0 + xv * xv
                            xv = T.Cast(accum, x1[e])
                            s1 = s1 + xv * xv
                            xv = T.Cast(accum, x2[e])
                            s2 = s2 + xv * xv
                            xv = T.Cast(accum, x3[e])
                            s3 = s3 + xv * xv

                    s_red[0, tid] = s0
                    s_red[1, tid] = s1
                    s_red[2, tid] = s2
                    s_red[3, tid] = s3
                    T.sync_threads()

                    if tid < 128:
                        rr = tid // 32
                        ll = tid - rr * 32
                        acc_w = 0.0
                        for w_i in T.unroll(NUM_WARPS):
                            acc_w = acc_w + s_red[rr, w_i * 32 + ll]
                        s_w0[rr, ll] = acc_w
                    T.sync_threads()

                    if tid < 4:
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(8):
                            acc0 = acc0 + s_w0[tid, k * 4 + 0]
                            acc1 = acc1 + s_w0[tid, k * 4 + 1]
                            acc2 = acc2 + s_w0[tid, k * 4 + 2]
                            acc3 = acc3 + s_w0[tid, k * 4 + 3]
                        inv_t = 1.0 / T.sqrt(((acc0 + acc1) + (acc2 + acc3)) / G_f + eps_f)
                        stat_sh[tid] = inv_t
                        if SAVE_RSTD:
                            if (r_base + tid) < N:
                                Rstd[r_base + tid, g_idx] = inv_t
                    T.sync_threads()

                    inv0 = stat_sh[0]
                    inv1 = stat_sh[1]
                    inv2 = stat_sh[2]
                    inv3 = stat_sh[3]

                    if tid < GV:
                        if r3 < N:
                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x0[e]) * inv0
                                if DIRECT_SCALE:
                                    if HAS_WEIGHT:
                                        val_out = w_eff_loc[e] * xv
                                    else:
                                        val_out = xv
                                else:
                                    x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                                    if HAS_WEIGHT:
                                        val_out = T.Cast(accum, T.Cast(comp_ts, w_eff_loc[e] * x_hat_c))
                                    else:
                                        val_out = x_hat_c
                                if OUT_IS_F32:
                                    out_loc[e] = val_out
                                else:
                                    out_loc[e] = T.Cast(out_ts, val_out)
                            if OUT_SPLIT4:
                                for e in T.vectorized(4):
                                    Out[r0, g_idx, tid, e] = out_loc[e]
                                for e in T.vectorized(4):
                                    Out[r0, g_idx, tid, 4 + e] = out_loc[4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    Out[r0, g_idx, tid, e] = out_loc[e]

                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x1[e]) * inv1
                                if DIRECT_SCALE:
                                    if HAS_WEIGHT:
                                        val_out = w_eff_loc[e] * xv
                                    else:
                                        val_out = xv
                                else:
                                    x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                                    if HAS_WEIGHT:
                                        val_out = T.Cast(accum, T.Cast(comp_ts, w_eff_loc[e] * x_hat_c))
                                    else:
                                        val_out = x_hat_c
                                if OUT_IS_F32:
                                    out_loc[e] = val_out
                                else:
                                    out_loc[e] = T.Cast(out_ts, val_out)
                            if OUT_SPLIT4:
                                for e in T.vectorized(4):
                                    Out[r1, g_idx, tid, e] = out_loc[e]
                                for e in T.vectorized(4):
                                    Out[r1, g_idx, tid, 4 + e] = out_loc[4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    Out[r1, g_idx, tid, e] = out_loc[e]

                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x2[e]) * inv2
                                if DIRECT_SCALE:
                                    if HAS_WEIGHT:
                                        val_out = w_eff_loc[e] * xv
                                    else:
                                        val_out = xv
                                else:
                                    x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                                    if HAS_WEIGHT:
                                        val_out = T.Cast(accum, T.Cast(comp_ts, w_eff_loc[e] * x_hat_c))
                                    else:
                                        val_out = x_hat_c
                                if OUT_IS_F32:
                                    out_loc[e] = val_out
                                else:
                                    out_loc[e] = T.Cast(out_ts, val_out)
                            if OUT_SPLIT4:
                                for e in T.vectorized(4):
                                    Out[r2, g_idx, tid, e] = out_loc[e]
                                for e in T.vectorized(4):
                                    Out[r2, g_idx, tid, 4 + e] = out_loc[4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    Out[r2, g_idx, tid, e] = out_loc[e]

                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x3[e]) * inv3
                                if DIRECT_SCALE:
                                    if HAS_WEIGHT:
                                        val_out = w_eff_loc[e] * xv
                                    else:
                                        val_out = xv
                                else:
                                    x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                                    if HAS_WEIGHT:
                                        val_out = T.Cast(accum, T.Cast(comp_ts, w_eff_loc[e] * x_hat_c))
                                    else:
                                        val_out = x_hat_c
                                if OUT_IS_F32:
                                    out_loc[e] = val_out
                                else:
                                    out_loc[e] = T.Cast(out_ts, val_out)
                            if OUT_SPLIT4:
                                for e in T.vectorized(4):
                                    Out[r3, g_idx, tid, e] = out_loc[e]
                                for e in T.vectorized(4):
                                    Out[r3, g_idx, tid, 4 + e] = out_loc[4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    Out[r3, g_idx, tid, e] = out_loc[e]
                        else:
                            if r0 < N:
                                for e in T.unroll(VEC):
                                    xv = T.Cast(accum, x0[e]) * inv0
                                    if DIRECT_SCALE:
                                        if HAS_WEIGHT:
                                            val_out = w_eff_loc[e] * xv
                                        else:
                                            val_out = xv
                                    else:
                                        x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                                        if HAS_WEIGHT:
                                            val_out = T.Cast(accum, T.Cast(comp_ts, w_eff_loc[e] * x_hat_c))
                                        else:
                                            val_out = x_hat_c
                                    if OUT_IS_F32:
                                        out_loc[e] = val_out
                                    else:
                                        out_loc[e] = T.Cast(out_ts, val_out)
                                if OUT_SPLIT4:
                                    for e in T.vectorized(4):
                                        Out[r0, g_idx, tid, e] = out_loc[e]
                                    for e in T.vectorized(4):
                                        Out[r0, g_idx, tid, 4 + e] = out_loc[4 + e]
                                else:
                                    for e in T.vectorized(VEC):
                                        Out[r0, g_idx, tid, e] = out_loc[e]
                            if r1 < N:
                                for e in T.unroll(VEC):
                                    xv = T.Cast(accum, x1[e]) * inv1
                                    if DIRECT_SCALE:
                                        if HAS_WEIGHT:
                                            val_out = w_eff_loc[e] * xv
                                        else:
                                            val_out = xv
                                    else:
                                        x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                                        if HAS_WEIGHT:
                                            val_out = T.Cast(accum, T.Cast(comp_ts, w_eff_loc[e] * x_hat_c))
                                        else:
                                            val_out = x_hat_c
                                    if OUT_IS_F32:
                                        out_loc[e] = val_out
                                    else:
                                        out_loc[e] = T.Cast(out_ts, val_out)
                                if OUT_SPLIT4:
                                    for e in T.vectorized(4):
                                        Out[r1, g_idx, tid, e] = out_loc[e]
                                    for e in T.vectorized(4):
                                        Out[r1, g_idx, tid, 4 + e] = out_loc[4 + e]
                                else:
                                    for e in T.vectorized(VEC):
                                        Out[r1, g_idx, tid, e] = out_loc[e]
                            if r2 < N:
                                for e in T.unroll(VEC):
                                    xv = T.Cast(accum, x2[e]) * inv2
                                    if DIRECT_SCALE:
                                        if HAS_WEIGHT:
                                            val_out = w_eff_loc[e] * xv
                                        else:
                                            val_out = xv
                                    else:
                                        x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                                        if HAS_WEIGHT:
                                            val_out = T.Cast(accum, T.Cast(comp_ts, w_eff_loc[e] * x_hat_c))
                                        else:
                                            val_out = x_hat_c
                                    if OUT_IS_F32:
                                        out_loc[e] = val_out
                                    else:
                                        out_loc[e] = T.Cast(out_ts, val_out)
                                if OUT_SPLIT4:
                                    for e in T.vectorized(4):
                                        Out[r2, g_idx, tid, e] = out_loc[e]
                                    for e in T.vectorized(4):
                                        Out[r2, g_idx, tid, 4 + e] = out_loc[4 + e]
                                else:
                                    for e in T.vectorized(VEC):
                                        Out[r2, g_idx, tid, e] = out_loc[e]

        return rms_norm_fwd_vec_pure_ht1

    if PURE_HT == 2:

        @T.prim_func
        def rms_norm_fwd_vec_pure_ht2(
            X: T.Tensor((N, NG, GV, VEC), x_ts),
            Weight: T.Tensor((W_NG, W_GV, W_VEC), w_ts),
            Out: T.Tensor((N, NG, GV, VEC), out_ts),
            Rstd: T.Tensor((RSTD_N, RSTD_G), accum),
        ):
            with T.Kernel(T.ceildiv(N, 4), NG, threads=PURE_BV) as (bx, g_idx):
                tid = T.get_thread_binding(0)
                v0 = tid
                v1 = PURE_BV + tid

                s_red = T.alloc_shared((2, PURE_BV), accum)
                s_w0 = T.alloc_shared((2, 33), accum)
                stat_sh = T.alloc_shared((2,), accum)
                if HAS_WEIGHT:
                    w_sh = T.alloc_shared((2, VEC, PURE_BV + 1), accum)
                    w_raw = T.alloc_local((VEC,), w_ts)
                else:
                    _w_ref = T.alloc_local((1,), w_ts)
                    _w_ref[0] = Weight[0, 0, 0]

                x0_a = T.alloc_local((VEC,), x_ts)
                x0_b = T.alloc_local((VEC,), x_ts)
                x1_a = T.alloc_local((VEC,), x_ts)
                x1_b = T.alloc_local((VEC,), x_ts)
                out_loc = T.alloc_local((VEC,), out_ts)

                r_base = T.alloc_var("int32")
                r0 = T.alloc_var("int32")
                r1 = T.alloc_var("int32")
                sr0 = T.alloc_var("int32")
                sr1 = T.alloc_var("int32")
                offset_c = T.alloc_var(accum)
                s0 = T.alloc_var(accum)
                s1 = T.alloc_var(accum)
                xv = T.alloc_var(accum)
                acc_w = T.alloc_var(accum)
                acc0 = T.alloc_var(accum)
                acc1 = T.alloc_var(accum)
                acc2 = T.alloc_var(accum)
                acc3 = T.alloc_var(accum)
                inv_t = T.alloc_var(accum)
                inv0 = T.alloc_var(accum)
                inv1 = T.alloc_var(accum)
                val_out = T.alloc_var(accum)
                x_hat_c = T.alloc_var(accum)

                if not SAVE_RSTD:
                    if (bx == 0) & (g_idx == 0) & (tid == 0):
                        Rstd[0, 0] = 0.0

                if (not DIRECT_SCALE) and HAS_OFFSET:
                    offset_c = T.Cast(accum, T.Cast(comp_ts, offset_f))
                else:
                    offset_c = offset_f

                if HAS_WEIGHT:
                    if W_SPLIT4:
                        for e in T.vectorized(4):
                            w_raw[e] = Weight[g_idx, v0, e]
                        for e in T.vectorized(4):
                            w_raw[4 + e] = Weight[g_idx, v0, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            w_raw[e] = Weight[g_idx, v0, e]
                    for e in T.unroll(VEC):
                        if DIRECT_SCALE:
                            if HAS_OFFSET:
                                w_sh[0, e, tid] = T.Cast(accum, w_raw[e]) + offset_f
                            else:
                                w_sh[0, e, tid] = T.Cast(accum, w_raw[e])
                        else:
                            w_bc = T.Cast(accum, T.Cast(comp_ts, w_raw[e]))
                            if HAS_OFFSET:
                                w_sh[0, e, tid] = T.Cast(accum, T.Cast(comp_ts, w_bc + offset_c))
                            else:
                                w_sh[0, e, tid] = w_bc
                    if v1 < GV:
                        if W_SPLIT4:
                            for e in T.vectorized(4):
                                w_raw[e] = Weight[g_idx, v1, e]
                            for e in T.vectorized(4):
                                w_raw[4 + e] = Weight[g_idx, v1, 4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                w_raw[e] = Weight[g_idx, v1, e]
                        for e in T.unroll(VEC):
                            if DIRECT_SCALE:
                                if HAS_OFFSET:
                                    w_sh[1, e, tid] = T.Cast(accum, w_raw[e]) + offset_f
                                else:
                                    w_sh[1, e, tid] = T.Cast(accum, w_raw[e])
                            else:
                                w_bc = T.Cast(accum, T.Cast(comp_ts, w_raw[e]))
                                if HAS_OFFSET:
                                    w_sh[1, e, tid] = T.Cast(accum, T.Cast(comp_ts, w_bc + offset_c))
                                else:
                                    w_sh[1, e, tid] = w_bc

                for b_it in T.serial(2):
                    r_base = bx * 4 + b_it * 2
                    r0 = r_base
                    r1 = r_base + 1
                    sr0 = T.min(r0, N - 1)
                    sr1 = T.min(r1, N - 1)

                    for e in T.vectorized(VEC):
                        x0_a[e] = X[sr0, g_idx, v0, e]
                    for e in T.vectorized(VEC):
                        x1_a[e] = X[sr1, g_idx, v0, e]
                    if v1 < GV:
                        for e in T.vectorized(VEC):
                            x0_b[e] = X[sr0, g_idx, v1, e]
                        for e in T.vectorized(VEC):
                            x1_b[e] = X[sr1, g_idx, v1, e]

                    s0 = 0.0
                    s1 = 0.0
                    for e in T.unroll(VEC):
                        xv = T.Cast(accum, x0_a[e])
                        s0 = s0 + xv * xv
                        xv = T.Cast(accum, x1_a[e])
                        s1 = s1 + xv * xv
                    if v1 < GV:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x0_b[e])
                            s0 = s0 + xv * xv
                            xv = T.Cast(accum, x1_b[e])
                            s1 = s1 + xv * xv

                    s_red[0, tid] = s0
                    s_red[1, tid] = s1
                    T.sync_threads()

                    if tid < 64:
                        rr = tid // 32
                        ll = tid - rr * 32
                        acc_w = 0.0
                        for w_i in T.unroll(NUM_WARPS):
                            acc_w = acc_w + s_red[rr, w_i * 32 + ll]
                        s_w0[rr, ll] = acc_w
                    T.sync_threads()

                    if tid < 2:
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(8):
                            acc0 = acc0 + s_w0[tid, k * 4 + 0]
                            acc1 = acc1 + s_w0[tid, k * 4 + 1]
                            acc2 = acc2 + s_w0[tid, k * 4 + 2]
                            acc3 = acc3 + s_w0[tid, k * 4 + 3]
                        inv_t = 1.0 / T.sqrt(((acc0 + acc1) + (acc2 + acc3)) / G_f + eps_f)
                        stat_sh[tid] = inv_t
                        if SAVE_RSTD:
                            if (r_base + tid) < N:
                                Rstd[r_base + tid, g_idx] = inv_t
                    T.sync_threads()

                    inv0 = stat_sh[0]
                    inv1 = stat_sh[1]

                    if r0 < N:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x0_a[e]) * inv0
                            if DIRECT_SCALE:
                                if HAS_WEIGHT:
                                    val_out = w_sh[0, e, tid] * xv
                                else:
                                    val_out = xv
                            else:
                                x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                                if HAS_WEIGHT:
                                    val_out = T.Cast(accum, T.Cast(comp_ts, w_sh[0, e, tid] * x_hat_c))
                                else:
                                    val_out = x_hat_c
                            if OUT_IS_F32:
                                out_loc[e] = val_out
                            else:
                                out_loc[e] = T.Cast(out_ts, val_out)
                        if OUT_SPLIT4:
                            for e in T.vectorized(4):
                                Out[r0, g_idx, v0, e] = out_loc[e]
                            for e in T.vectorized(4):
                                Out[r0, g_idx, v0, 4 + e] = out_loc[4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                Out[r0, g_idx, v0, e] = out_loc[e]
                        if v1 < GV:
                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x0_b[e]) * inv0
                                if DIRECT_SCALE:
                                    if HAS_WEIGHT:
                                        val_out = w_sh[1, e, tid] * xv
                                    else:
                                        val_out = xv
                                else:
                                    x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                                    if HAS_WEIGHT:
                                        val_out = T.Cast(accum, T.Cast(comp_ts, w_sh[1, e, tid] * x_hat_c))
                                    else:
                                        val_out = x_hat_c
                                if OUT_IS_F32:
                                    out_loc[e] = val_out
                                else:
                                    out_loc[e] = T.Cast(out_ts, val_out)
                            if OUT_SPLIT4:
                                for e in T.vectorized(4):
                                    Out[r0, g_idx, v1, e] = out_loc[e]
                                for e in T.vectorized(4):
                                    Out[r0, g_idx, v1, 4 + e] = out_loc[4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    Out[r0, g_idx, v1, e] = out_loc[e]

                    if r1 < N:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x1_a[e]) * inv1
                            if DIRECT_SCALE:
                                if HAS_WEIGHT:
                                    val_out = w_sh[0, e, tid] * xv
                                else:
                                    val_out = xv
                            else:
                                x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                                if HAS_WEIGHT:
                                    val_out = T.Cast(accum, T.Cast(comp_ts, w_sh[0, e, tid] * x_hat_c))
                                else:
                                    val_out = x_hat_c
                            if OUT_IS_F32:
                                out_loc[e] = val_out
                            else:
                                out_loc[e] = T.Cast(out_ts, val_out)
                        if OUT_SPLIT4:
                            for e in T.vectorized(4):
                                Out[r1, g_idx, v0, e] = out_loc[e]
                            for e in T.vectorized(4):
                                Out[r1, g_idx, v0, 4 + e] = out_loc[4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                Out[r1, g_idx, v0, e] = out_loc[e]
                        if v1 < GV:
                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x1_b[e]) * inv1
                                if DIRECT_SCALE:
                                    if HAS_WEIGHT:
                                        val_out = w_sh[1, e, tid] * xv
                                    else:
                                        val_out = xv
                                else:
                                    x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                                    if HAS_WEIGHT:
                                        val_out = T.Cast(accum, T.Cast(comp_ts, w_sh[1, e, tid] * x_hat_c))
                                    else:
                                        val_out = x_hat_c
                                if OUT_IS_F32:
                                    out_loc[e] = val_out
                                else:
                                    out_loc[e] = T.Cast(out_ts, val_out)
                            if OUT_SPLIT4:
                                for e in T.vectorized(4):
                                    Out[r1, g_idx, v1, e] = out_loc[e]
                                for e in T.vectorized(4):
                                    Out[r1, g_idx, v1, 4 + e] = out_loc[4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    Out[r1, g_idx, v1, e] = out_loc[e]

        return rms_norm_fwd_vec_pure_ht2

    if PURE_HT == 3:

        @T.prim_func
        def rms_norm_fwd_vec_pure_ht3(
            X: T.Tensor((N, NG, GV, VEC), x_ts),
            Weight: T.Tensor((W_NG, W_GV, W_VEC), w_ts),
            Out: T.Tensor((N, NG, GV, VEC), out_ts),
            Rstd: T.Tensor((RSTD_N, RSTD_G), accum),
        ):
            with T.Kernel(T.ceildiv(N, 4), NG, threads=PURE_BV) as (bx, g_idx):
                tid = T.get_thread_binding(0)
                v0 = tid
                v1 = PURE_BV + tid
                v2 = 2 * PURE_BV + tid

                s_red = T.alloc_shared((2, PURE_BV), accum)
                s_w0 = T.alloc_shared((2, 33), accum)
                stat_sh = T.alloc_shared((2,), accum)
                if HAS_WEIGHT:
                    w_sh = T.alloc_shared((3, VEC, PURE_BV + 1), accum)
                    w_raw = T.alloc_local((VEC,), w_ts)
                else:
                    _w_ref = T.alloc_local((1,), w_ts)
                    _w_ref[0] = Weight[0, 0, 0]

                x0_a = T.alloc_local((VEC,), x_ts)
                x0_b = T.alloc_local((VEC,), x_ts)
                x0_c = T.alloc_local((VEC,), x_ts)
                x1_a = T.alloc_local((VEC,), x_ts)
                x1_b = T.alloc_local((VEC,), x_ts)
                x1_c = T.alloc_local((VEC,), x_ts)
                out_loc = T.alloc_local((VEC,), out_ts)

                r_base = T.alloc_var("int32")
                r0 = T.alloc_var("int32")
                r1 = T.alloc_var("int32")
                sr0 = T.alloc_var("int32")
                sr1 = T.alloc_var("int32")
                offset_c = T.alloc_var(accum)
                s0 = T.alloc_var(accum)
                s1 = T.alloc_var(accum)
                xv = T.alloc_var(accum)
                acc_w = T.alloc_var(accum)
                acc0 = T.alloc_var(accum)
                acc1 = T.alloc_var(accum)
                acc2 = T.alloc_var(accum)
                acc3 = T.alloc_var(accum)
                inv_t = T.alloc_var(accum)
                inv0 = T.alloc_var(accum)
                inv1 = T.alloc_var(accum)
                val_out = T.alloc_var(accum)
                x_hat_c = T.alloc_var(accum)

                if not SAVE_RSTD:
                    if (bx == 0) & (g_idx == 0) & (tid == 0):
                        Rstd[0, 0] = 0.0

                if (not DIRECT_SCALE) and HAS_OFFSET:
                    offset_c = T.Cast(accum, T.Cast(comp_ts, offset_f))
                else:
                    offset_c = offset_f

                if HAS_WEIGHT:
                    for ht_i in T.unroll(2):
                        vt = ht_i * PURE_BV + tid
                        if W_SPLIT4:
                            for e in T.vectorized(4):
                                w_raw[e] = Weight[g_idx, vt, e]
                            for e in T.vectorized(4):
                                w_raw[4 + e] = Weight[g_idx, vt, 4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                w_raw[e] = Weight[g_idx, vt, e]
                        for e in T.unroll(VEC):
                            if DIRECT_SCALE:
                                if HAS_OFFSET:
                                    w_sh[ht_i, e, tid] = T.Cast(accum, w_raw[e]) + offset_f
                                else:
                                    w_sh[ht_i, e, tid] = T.Cast(accum, w_raw[e])
                            else:
                                w_bc = T.Cast(accum, T.Cast(comp_ts, w_raw[e]))
                                if HAS_OFFSET:
                                    w_sh[ht_i, e, tid] = T.Cast(accum, T.Cast(comp_ts, w_bc + offset_c))
                                else:
                                    w_sh[ht_i, e, tid] = w_bc
                    if v2 < GV:
                        if W_SPLIT4:
                            for e in T.vectorized(4):
                                w_raw[e] = Weight[g_idx, v2, e]
                            for e in T.vectorized(4):
                                w_raw[4 + e] = Weight[g_idx, v2, 4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                w_raw[e] = Weight[g_idx, v2, e]
                        for e in T.unroll(VEC):
                            if DIRECT_SCALE:
                                if HAS_OFFSET:
                                    w_sh[2, e, tid] = T.Cast(accum, w_raw[e]) + offset_f
                                else:
                                    w_sh[2, e, tid] = T.Cast(accum, w_raw[e])
                            else:
                                w_bc = T.Cast(accum, T.Cast(comp_ts, w_raw[e]))
                                if HAS_OFFSET:
                                    w_sh[2, e, tid] = T.Cast(accum, T.Cast(comp_ts, w_bc + offset_c))
                                else:
                                    w_sh[2, e, tid] = w_bc

                for b_it in T.serial(2):
                    r_base = bx * 4 + b_it * 2
                    r0 = r_base
                    r1 = r_base + 1
                    sr0 = T.min(r0, N - 1)
                    sr1 = T.min(r1, N - 1)

                    # 6 back-to-back branch-free 128-bit LDG.E.128 loads in flight.
                    for e in T.vectorized(VEC):
                        x0_a[e] = X[sr0, g_idx, v0, e]
                    for e in T.vectorized(VEC):
                        x0_b[e] = X[sr0, g_idx, v1, e]
                    for e in T.vectorized(VEC):
                        x1_a[e] = X[sr1, g_idx, v0, e]
                    for e in T.vectorized(VEC):
                        x1_b[e] = X[sr1, g_idx, v1, e]
                    if v2 < GV:
                        for e in T.vectorized(VEC):
                            x0_c[e] = X[sr0, g_idx, v2, e]
                        for e in T.vectorized(VEC):
                            x1_c[e] = X[sr1, g_idx, v2, e]

                    s0 = 0.0
                    s1 = 0.0
                    for e in T.unroll(VEC):
                        xv = T.Cast(accum, x0_a[e])
                        s0 = s0 + xv * xv
                        xv = T.Cast(accum, x0_b[e])
                        s0 = s0 + xv * xv
                        xv = T.Cast(accum, x1_a[e])
                        s1 = s1 + xv * xv
                        xv = T.Cast(accum, x1_b[e])
                        s1 = s1 + xv * xv
                    if v2 < GV:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x0_c[e])
                            s0 = s0 + xv * xv
                            xv = T.Cast(accum, x1_c[e])
                            s1 = s1 + xv * xv

                    s_red[0, tid] = s0
                    s_red[1, tid] = s1
                    T.sync_threads()

                    if tid < 64:
                        rr = tid // 32
                        ll = tid - rr * 32
                        acc_w = 0.0
                        for w_i in T.unroll(NUM_WARPS):
                            acc_w = acc_w + s_red[rr, w_i * 32 + ll]
                        s_w0[rr, ll] = acc_w
                    T.sync_threads()

                    if tid < 2:
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(8):
                            acc0 = acc0 + s_w0[tid, k * 4 + 0]
                            acc1 = acc1 + s_w0[tid, k * 4 + 1]
                            acc2 = acc2 + s_w0[tid, k * 4 + 2]
                            acc3 = acc3 + s_w0[tid, k * 4 + 3]
                        inv_t = 1.0 / T.sqrt(((acc0 + acc1) + (acc2 + acc3)) / G_f + eps_f)
                        stat_sh[tid] = inv_t
                        if SAVE_RSTD:
                            if (r_base + tid) < N:
                                Rstd[r_base + tid, g_idx] = inv_t
                    T.sync_threads()

                    inv0 = stat_sh[0]
                    inv1 = stat_sh[1]

                    if r0 < N:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x0_a[e]) * inv0
                            if DIRECT_SCALE:
                                if HAS_WEIGHT:
                                    val_out = w_sh[0, e, tid] * xv
                                else:
                                    val_out = xv
                            else:
                                x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                                if HAS_WEIGHT:
                                    val_out = T.Cast(accum, T.Cast(comp_ts, w_sh[0, e, tid] * x_hat_c))
                                else:
                                    val_out = x_hat_c
                            if OUT_IS_F32:
                                out_loc[e] = val_out
                            else:
                                out_loc[e] = T.Cast(out_ts, val_out)
                        if OUT_SPLIT4:
                            for e in T.vectorized(4):
                                Out[r0, g_idx, v0, e] = out_loc[e]
                            for e in T.vectorized(4):
                                Out[r0, g_idx, v0, 4 + e] = out_loc[4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                Out[r0, g_idx, v0, e] = out_loc[e]

                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x0_b[e]) * inv0
                            if DIRECT_SCALE:
                                if HAS_WEIGHT:
                                    val_out = w_sh[1, e, tid] * xv
                                else:
                                    val_out = xv
                            else:
                                x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                                if HAS_WEIGHT:
                                    val_out = T.Cast(accum, T.Cast(comp_ts, w_sh[1, e, tid] * x_hat_c))
                                else:
                                    val_out = x_hat_c
                            if OUT_IS_F32:
                                out_loc[e] = val_out
                            else:
                                out_loc[e] = T.Cast(out_ts, val_out)
                        if OUT_SPLIT4:
                            for e in T.vectorized(4):
                                Out[r0, g_idx, v1, e] = out_loc[e]
                            for e in T.vectorized(4):
                                Out[r0, g_idx, v1, 4 + e] = out_loc[4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                Out[r0, g_idx, v1, e] = out_loc[e]

                        if v2 < GV:
                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x0_c[e]) * inv0
                                if DIRECT_SCALE:
                                    if HAS_WEIGHT:
                                        val_out = w_sh[2, e, tid] * xv
                                    else:
                                        val_out = xv
                                else:
                                    x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                                    if HAS_WEIGHT:
                                        val_out = T.Cast(accum, T.Cast(comp_ts, w_sh[2, e, tid] * x_hat_c))
                                    else:
                                        val_out = x_hat_c
                                if OUT_IS_F32:
                                    out_loc[e] = val_out
                                else:
                                    out_loc[e] = T.Cast(out_ts, val_out)
                            if OUT_SPLIT4:
                                for e in T.vectorized(4):
                                    Out[r0, g_idx, v2, e] = out_loc[e]
                                for e in T.vectorized(4):
                                    Out[r0, g_idx, v2, 4 + e] = out_loc[4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    Out[r0, g_idx, v2, e] = out_loc[e]

                    if r1 < N:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x1_a[e]) * inv1
                            if DIRECT_SCALE:
                                if HAS_WEIGHT:
                                    val_out = w_sh[0, e, tid] * xv
                                else:
                                    val_out = xv
                            else:
                                x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                                if HAS_WEIGHT:
                                    val_out = T.Cast(accum, T.Cast(comp_ts, w_sh[0, e, tid] * x_hat_c))
                                else:
                                    val_out = x_hat_c
                            if OUT_IS_F32:
                                out_loc[e] = val_out
                            else:
                                out_loc[e] = T.Cast(out_ts, val_out)
                        if OUT_SPLIT4:
                            for e in T.vectorized(4):
                                Out[r1, g_idx, v0, e] = out_loc[e]
                            for e in T.vectorized(4):
                                Out[r1, g_idx, v0, 4 + e] = out_loc[4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                Out[r1, g_idx, v0, e] = out_loc[e]

                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x1_b[e]) * inv1
                            if DIRECT_SCALE:
                                if HAS_WEIGHT:
                                    val_out = w_sh[1, e, tid] * xv
                                else:
                                    val_out = xv
                            else:
                                x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                                if HAS_WEIGHT:
                                    val_out = T.Cast(accum, T.Cast(comp_ts, w_sh[1, e, tid] * x_hat_c))
                                else:
                                    val_out = x_hat_c
                            if OUT_IS_F32:
                                out_loc[e] = val_out
                            else:
                                out_loc[e] = T.Cast(out_ts, val_out)
                        if OUT_SPLIT4:
                            for e in T.vectorized(4):
                                Out[r1, g_idx, v1, e] = out_loc[e]
                            for e in T.vectorized(4):
                                Out[r1, g_idx, v1, 4 + e] = out_loc[4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                Out[r1, g_idx, v1, e] = out_loc[e]

                        if v2 < GV:
                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x1_c[e]) * inv1
                                if DIRECT_SCALE:
                                    if HAS_WEIGHT:
                                        val_out = w_sh[2, e, tid] * xv
                                    else:
                                        val_out = xv
                                else:
                                    x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                                    if HAS_WEIGHT:
                                        val_out = T.Cast(accum, T.Cast(comp_ts, w_sh[2, e, tid] * x_hat_c))
                                    else:
                                        val_out = x_hat_c
                                if OUT_IS_F32:
                                    out_loc[e] = val_out
                                else:
                                    out_loc[e] = T.Cast(out_ts, val_out)
                            if OUT_SPLIT4:
                                for e in T.vectorized(4):
                                    Out[r1, g_idx, v2, e] = out_loc[e]
                                for e in T.vectorized(4):
                                    Out[r1, g_idx, v2, 4 + e] = out_loc[4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    Out[r1, g_idx, v2, e] = out_loc[e]

        return rms_norm_fwd_vec_pure_ht3

    @T.prim_func
    def rms_norm_fwd_vec_pure_ht4(
        X: T.Tensor((N, NG, GV, VEC), x_ts),
        Weight: T.Tensor((W_NG, W_GV, W_VEC), w_ts),
        Out: T.Tensor((N, NG, GV, VEC), out_ts),
        Rstd: T.Tensor((RSTD_N, RSTD_G), accum),
    ):
        with T.Kernel(T.ceildiv(N, 4), NG, threads=PURE_BV) as (bx, g_idx):
            tid = T.get_thread_binding(0)
            v0 = tid
            v1 = PURE_BV + tid
            v2 = 2 * PURE_BV + tid
            v3 = 3 * PURE_BV + tid

            s_red = T.alloc_shared((1, PURE_BV), accum)
            s_w0 = T.alloc_shared((1, 33), accum)
            stat_sh = T.alloc_shared((1,), accum)
            if HAS_WEIGHT:
                w_sh = T.alloc_shared((4, VEC, PURE_BV + 1), accum)
                w_raw = T.alloc_local((VEC,), w_ts)
            else:
                _w_ref = T.alloc_local((1,), w_ts)
                _w_ref[0] = Weight[0, 0, 0]

            xa = T.alloc_local((VEC,), x_ts)
            xb = T.alloc_local((VEC,), x_ts)
            xc = T.alloc_local((VEC,), x_ts)
            xd = T.alloc_local((VEC,), x_ts)
            out_loc = T.alloc_local((VEC,), out_ts)

            r0 = T.alloc_var("int32")
            sr0 = T.alloc_var("int32")
            offset_c = T.alloc_var(accum)
            s0 = T.alloc_var(accum)
            xv = T.alloc_var(accum)
            acc_w = T.alloc_var(accum)
            acc0 = T.alloc_var(accum)
            acc1 = T.alloc_var(accum)
            acc2 = T.alloc_var(accum)
            acc3 = T.alloc_var(accum)
            inv0 = T.alloc_var(accum)
            val_out = T.alloc_var(accum)
            x_hat_c = T.alloc_var(accum)

            if not SAVE_RSTD:
                if (bx == 0) & (g_idx == 0) & (tid == 0):
                    Rstd[0, 0] = 0.0

            if (not DIRECT_SCALE) and HAS_OFFSET:
                offset_c = T.Cast(accum, T.Cast(comp_ts, offset_f))
            else:
                offset_c = offset_f

            if HAS_WEIGHT:
                for ht_i in T.unroll(3):
                    vt = ht_i * PURE_BV + tid
                    if W_SPLIT4:
                        for e in T.vectorized(4):
                            w_raw[e] = Weight[g_idx, vt, e]
                        for e in T.vectorized(4):
                            w_raw[4 + e] = Weight[g_idx, vt, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            w_raw[e] = Weight[g_idx, vt, e]
                    for e in T.unroll(VEC):
                        if DIRECT_SCALE:
                            if HAS_OFFSET:
                                w_sh[ht_i, e, tid] = T.Cast(accum, w_raw[e]) + offset_f
                            else:
                                w_sh[ht_i, e, tid] = T.Cast(accum, w_raw[e])
                        else:
                            w_bc = T.Cast(accum, T.Cast(comp_ts, w_raw[e]))
                            if HAS_OFFSET:
                                w_sh[ht_i, e, tid] = T.Cast(accum, T.Cast(comp_ts, w_bc + offset_c))
                            else:
                                w_sh[ht_i, e, tid] = w_bc
                if v3 < GV:
                    if W_SPLIT4:
                        for e in T.vectorized(4):
                            w_raw[e] = Weight[g_idx, v3, e]
                        for e in T.vectorized(4):
                            w_raw[4 + e] = Weight[g_idx, v3, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            w_raw[e] = Weight[g_idx, v3, e]
                    for e in T.unroll(VEC):
                        if DIRECT_SCALE:
                            if HAS_OFFSET:
                                w_sh[3, e, tid] = T.Cast(accum, w_raw[e]) + offset_f
                            else:
                                w_sh[3, e, tid] = T.Cast(accum, w_raw[e])
                        else:
                            w_bc = T.Cast(accum, T.Cast(comp_ts, w_raw[e]))
                            if HAS_OFFSET:
                                w_sh[3, e, tid] = T.Cast(accum, T.Cast(comp_ts, w_bc + offset_c))
                            else:
                                w_sh[3, e, tid] = w_bc

            for r_off in T.serial(4):
                r0 = bx * 4 + r_off
                sr0 = T.min(r0, N - 1)

                for e in T.vectorized(VEC):
                    xa[e] = X[sr0, g_idx, v0, e]
                for e in T.vectorized(VEC):
                    xb[e] = X[sr0, g_idx, v1, e]
                for e in T.vectorized(VEC):
                    xc[e] = X[sr0, g_idx, v2, e]
                if v3 < GV:
                    for e in T.vectorized(VEC):
                        xd[e] = X[sr0, g_idx, v3, e]

                s0 = 0.0
                for e in T.unroll(VEC):
                    xv = T.Cast(accum, xa[e])
                    s0 = s0 + xv * xv
                    xv = T.Cast(accum, xb[e])
                    s0 = s0 + xv * xv
                    xv = T.Cast(accum, xc[e])
                    s0 = s0 + xv * xv
                if v3 < GV:
                    for e in T.unroll(VEC):
                        xv = T.Cast(accum, xd[e])
                        s0 = s0 + xv * xv

                s_red[0, tid] = s0
                T.sync_threads()

                if tid < 32:
                    acc_w = 0.0
                    for w_i in T.unroll(NUM_WARPS):
                        acc_w = acc_w + s_red[0, w_i * 32 + tid]
                    s_w0[0, tid] = acc_w
                T.sync_threads()

                if tid == 0:
                    acc0 = 0.0
                    acc1 = 0.0
                    acc2 = 0.0
                    acc3 = 0.0
                    for k in T.unroll(8):
                        acc0 = acc0 + s_w0[0, k * 4 + 0]
                        acc1 = acc1 + s_w0[0, k * 4 + 1]
                        acc2 = acc2 + s_w0[0, k * 4 + 2]
                        acc3 = acc3 + s_w0[0, k * 4 + 3]
                    inv0 = 1.0 / T.sqrt(((acc0 + acc1) + (acc2 + acc3)) / G_f + eps_f)
                    stat_sh[0] = inv0
                    if SAVE_RSTD:
                        if r0 < N:
                            Rstd[r0, g_idx] = inv0
                T.sync_threads()

                inv0 = stat_sh[0]
                if r0 < N:
                    for e in T.unroll(VEC):
                        xv = T.Cast(accum, xa[e]) * inv0
                        if DIRECT_SCALE:
                            if HAS_WEIGHT:
                                val_out = w_sh[0, e, tid] * xv
                            else:
                                val_out = xv
                        else:
                            x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                            if HAS_WEIGHT:
                                val_out = T.Cast(accum, T.Cast(comp_ts, w_sh[0, e, tid] * x_hat_c))
                            else:
                                val_out = x_hat_c
                        if OUT_IS_F32:
                            out_loc[e] = val_out
                        else:
                            out_loc[e] = T.Cast(out_ts, val_out)
                    if OUT_SPLIT4:
                        for e in T.vectorized(4):
                            Out[r0, g_idx, v0, e] = out_loc[e]
                        for e in T.vectorized(4):
                            Out[r0, g_idx, v0, 4 + e] = out_loc[4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            Out[r0, g_idx, v0, e] = out_loc[e]

                    for e in T.unroll(VEC):
                        xv = T.Cast(accum, xb[e]) * inv0
                        if DIRECT_SCALE:
                            if HAS_WEIGHT:
                                val_out = w_sh[1, e, tid] * xv
                            else:
                                val_out = xv
                        else:
                            x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                            if HAS_WEIGHT:
                                val_out = T.Cast(accum, T.Cast(comp_ts, w_sh[1, e, tid] * x_hat_c))
                            else:
                                val_out = x_hat_c
                        if OUT_IS_F32:
                            out_loc[e] = val_out
                        else:
                            out_loc[e] = T.Cast(out_ts, val_out)
                    if OUT_SPLIT4:
                        for e in T.vectorized(4):
                            Out[r0, g_idx, v1, e] = out_loc[e]
                        for e in T.vectorized(4):
                            Out[r0, g_idx, v1, 4 + e] = out_loc[4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            Out[r0, g_idx, v1, e] = out_loc[e]

                    for e in T.unroll(VEC):
                        xv = T.Cast(accum, xc[e]) * inv0
                        if DIRECT_SCALE:
                            if HAS_WEIGHT:
                                val_out = w_sh[2, e, tid] * xv
                            else:
                                val_out = xv
                        else:
                            x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                            if HAS_WEIGHT:
                                val_out = T.Cast(accum, T.Cast(comp_ts, w_sh[2, e, tid] * x_hat_c))
                            else:
                                val_out = x_hat_c
                        if OUT_IS_F32:
                            out_loc[e] = val_out
                        else:
                            out_loc[e] = T.Cast(out_ts, val_out)
                    if OUT_SPLIT4:
                        for e in T.vectorized(4):
                            Out[r0, g_idx, v2, e] = out_loc[e]
                        for e in T.vectorized(4):
                            Out[r0, g_idx, v2, 4 + e] = out_loc[4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            Out[r0, g_idx, v2, e] = out_loc[e]

                    if v3 < GV:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, xd[e]) * inv0
                            if DIRECT_SCALE:
                                if HAS_WEIGHT:
                                    val_out = w_sh[3, e, tid] * xv
                                else:
                                    val_out = xv
                            else:
                                x_hat_c = T.Cast(accum, T.Cast(comp_ts, xv))
                                if HAS_WEIGHT:
                                    val_out = T.Cast(accum, T.Cast(comp_ts, w_sh[3, e, tid] * x_hat_c))
                                else:
                                    val_out = x_hat_c
                            if OUT_IS_F32:
                                out_loc[e] = val_out
                            else:
                                out_loc[e] = T.Cast(out_ts, val_out)
                        if OUT_SPLIT4:
                            for e in T.vectorized(4):
                                Out[r0, g_idx, v3, e] = out_loc[e]
                            for e in T.vectorized(4):
                                Out[r0, g_idx, v3, 4 + e] = out_loc[4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                Out[r0, g_idx, v3, e] = out_loc[e]

    return rms_norm_fwd_vec_pure_ht4


def build_rms_norm_bwd_vec_pure(
    *,
    ng: int,
    g: int,
    gv: int,
    vec: int,
    pure_bv: int,
    pure_ht: int,
    has_weight: bool,
    has_offset: bool,
    offset_f: float,
    x_ts: str,
    w_ts: str,
    dy_ts: str,
):
    """Build SMSP-balanced pure-``T.vectorized`` ``RMSNorm`` Stage-1 backward ``@T.prim_func``."""
    accum = "float32"
    NG = int(ng)
    GV = int(gv)
    VEC = int(vec)
    PURE_BV = int(pure_bv)
    PURE_HT = int(pure_ht)
    NUM_WARPS = PURE_BV // 32
    G_f = float(g)
    HAS_WEIGHT = bool(has_weight)
    HAS_OFFSET = bool(has_offset)
    X_IS_F32 = x_ts == accum
    W_SPLIT4 = (VEC == 8) and (w_ts == accum)
    DY_SPLIT4 = (VEC == 8) and (dy_ts == accum)
    DW_SPLIT4 = VEC == 8

    N = tilelang_dynamic("N", "int32")

    if PURE_HT == 1:
        if not HAS_WEIGHT:

            @T.prim_func
            def rms_norm_bwd_dx_only_vec_pure_ht1(
                X: T.Tensor((N, NG, GV, VEC), x_ts),
                Weight: T.Tensor((1, 1, 1), w_ts),
                DY: T.Tensor((N, NG, GV, VEC), dy_ts),
                Rstd: T.Tensor((N, NG), accum),
                DX: T.Tensor((N, NG, GV, VEC), x_ts),
                DWPartials: T.Tensor((1, 1, 1, 1), accum),
            ):
                with T.Kernel(T.ceildiv(N, 2), NG, threads=PURE_BV) as (bx, g_idx):
                    tid = T.get_thread_binding(0)
                    r0 = bx * 2
                    r1 = r0 + 1

                    s_red = T.alloc_shared((2, PURE_BV), accum)
                    s_w0 = T.alloc_shared((2, 33), accum)
                    stat_sh = T.alloc_shared((2,), accum)

                    x0 = T.alloc_local((VEC,), x_ts)
                    dy0 = T.alloc_local((VEC,), dy_ts)
                    x1 = T.alloc_local((VEC,), x_ts)
                    dy1 = T.alloc_local((VEC,), dy_ts)
                    dx_loc = T.alloc_local((VEC,), x_ts)
                    _w_ref = T.alloc_local((1,), w_ts)

                    rstd0 = T.alloc_var(accum)
                    rstd1 = T.alloc_var(accum)
                    dot0 = T.alloc_var(accum)
                    dot1 = T.alloc_var(accum)
                    acc_w = T.alloc_var(accum)
                    acc0 = T.alloc_var(accum)
                    acc1 = T.alloc_var(accum)
                    acc2 = T.alloc_var(accum)
                    acc3 = T.alloc_var(accum)
                    c1_0 = T.alloc_var(accum)
                    c1_1 = T.alloc_var(accum)
                    dx_v = T.alloc_var(accum)

                    _w_ref[0] = Weight[0, 0, 0]
                    if (bx == 0) & (g_idx == 0) & (tid == 0):
                        DWPartials[0, 0, 0, 0] = 0.0

                    rstd0 = 0.0
                    rstd1 = 0.0
                    if r0 < N:
                        rstd0 = Rstd[r0, g_idx]
                    if r1 < N:
                        rstd1 = Rstd[r1, g_idx]

                    if tid < GV:
                        if r0 < N:
                            for e in T.vectorized(VEC):
                                x0[e] = X[r0, g_idx, tid, e]
                            if DY_SPLIT4:
                                for e in T.vectorized(4):
                                    dy0[e] = DY[r0, g_idx, tid, e]
                                for e in T.vectorized(4):
                                    dy0[4 + e] = DY[r0, g_idx, tid, 4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    dy0[e] = DY[r0, g_idx, tid, e]
                        if r1 < N:
                            for e in T.vectorized(VEC):
                                x1[e] = X[r1, g_idx, tid, e]
                            if DY_SPLIT4:
                                for e in T.vectorized(4):
                                    dy1[e] = DY[r1, g_idx, tid, e]
                                for e in T.vectorized(4):
                                    dy1[4 + e] = DY[r1, g_idx, tid, 4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    dy1[e] = DY[r1, g_idx, tid, e]

                    dot0 = 0.0
                    dot1 = 0.0
                    if tid < GV:
                        if r0 < N:
                            for e in T.unroll(VEC):
                                dot0 = dot0 + T.Cast(accum, dy0[e]) * (T.Cast(accum, x0[e]) * rstd0)
                        if r1 < N:
                            for e in T.unroll(VEC):
                                dot1 = dot1 + T.Cast(accum, dy1[e]) * (T.Cast(accum, x1[e]) * rstd1)

                    s_red[0, tid] = dot0
                    s_red[1, tid] = dot1
                    T.sync_threads()

                    if tid < 64:
                        rr = tid // 32
                        ll = tid - rr * 32
                        acc_w = 0.0
                        for w_i in T.unroll(NUM_WARPS):
                            acc_w = acc_w + s_red[rr, w_i * 32 + ll]
                        s_w0[rr, ll] = acc_w
                    T.sync_threads()

                    if tid < 2:
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(8):
                            acc0 = acc0 + s_w0[tid, k * 4 + 0]
                            acc1 = acc1 + s_w0[tid, k * 4 + 1]
                            acc2 = acc2 + s_w0[tid, k * 4 + 2]
                            acc3 = acc3 + s_w0[tid, k * 4 + 3]
                        stat_sh[tid] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                    T.sync_threads()

                    c1_0 = stat_sh[0]
                    c1_1 = stat_sh[1]

                    if tid < GV:
                        if r0 < N:
                            for e in T.unroll(VEC):
                                dx_v = rstd0 * (T.Cast(accum, dy0[e]) - (T.Cast(accum, x0[e]) * rstd0) * c1_0)
                                if X_IS_F32:
                                    dx_loc[e] = dx_v
                                else:
                                    dx_loc[e] = T.Cast(x_ts, dx_v)
                            for e in T.vectorized(VEC):
                                DX[r0, g_idx, tid, e] = dx_loc[e]
                        if r1 < N:
                            for e in T.unroll(VEC):
                                dx_v = rstd1 * (T.Cast(accum, dy1[e]) - (T.Cast(accum, x1[e]) * rstd1) * c1_1)
                                if X_IS_F32:
                                    dx_loc[e] = dx_v
                                else:
                                    dx_loc[e] = T.Cast(x_ts, dx_v)
                            for e in T.vectorized(VEC):
                                DX[r1, g_idx, tid, e] = dx_loc[e]

            return rms_norm_bwd_dx_only_vec_pure_ht1

        PB = tilelang_dynamic("PB", "int32")

        @T.prim_func
        def rms_norm_bwd_dx_dw_vec_pure_ht1(
            X: T.Tensor((N, NG, GV, VEC), x_ts),
            Weight: T.Tensor((NG, GV, VEC), w_ts),
            DY: T.Tensor((N, NG, GV, VEC), dy_ts),
            Rstd: T.Tensor((N, NG), accum),
            DX: T.Tensor((N, NG, GV, VEC), x_ts),
            DWPartials: T.Tensor((PB, NG, GV, VEC), accum),
        ):
            with T.Kernel(PB, NG, threads=PURE_BV) as (bx, g_idx):
                tid = T.get_thread_binding(0)

                s_red = T.alloc_shared((2, PURE_BV), accum)
                s_w0 = T.alloc_shared((2, 33), accum)
                stat_sh = T.alloc_shared((2,), accum)

                w_loc = T.alloc_local((VEC,), w_ts)
                dw_loc = T.alloc_local((VEC,), accum)
                x0 = T.alloc_local((VEC,), x_ts)
                dy0 = T.alloc_local((VEC,), dy_ts)
                x1 = T.alloc_local((VEC,), x_ts)
                dy1 = T.alloc_local((VEC,), dy_ts)
                dx_loc = T.alloc_local((VEC,), x_ts)

                r0 = T.alloc_var("int32")
                r1 = T.alloc_var("int32")
                rstd0 = T.alloc_var(accum)
                rstd1 = T.alloc_var(accum)
                dot0 = T.alloc_var(accum)
                dot1 = T.alloc_var(accum)
                wv = T.alloc_var(accum)
                xh = T.alloc_var(accum)
                dyv = T.alloc_var(accum)
                acc_w = T.alloc_var(accum)
                acc0 = T.alloc_var(accum)
                acc1 = T.alloc_var(accum)
                acc2 = T.alloc_var(accum)
                acc3 = T.alloc_var(accum)
                c1_0 = T.alloc_var(accum)
                c1_1 = T.alloc_var(accum)
                dx_v = T.alloc_var(accum)

                for e in T.unroll(VEC):
                    dw_loc[e] = 0.0
                if tid < GV:
                    if W_SPLIT4:
                        for e in T.vectorized(4):
                            w_loc[e] = Weight[g_idx, tid, e]
                        for e in T.vectorized(4):
                            w_loc[4 + e] = Weight[g_idx, tid, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            w_loc[e] = Weight[g_idx, tid, e]

                base_rows = N // PB
                rem_rows = N % PB
                r_start = bx * base_rows + T.min(bx, rem_rows)
                r_count = base_rows + T.if_then_else(bx < rem_rows, 1, 0)
                pair_count = r_count // 2
                has_tail = r_count - pair_count * 2

                for step in T.serial(pair_count):
                    r0 = r_start + step * 2
                    r1 = r0 + 1
                    rstd0 = Rstd[r0, g_idx]
                    rstd1 = Rstd[r1, g_idx]

                    if tid < GV:
                        for e in T.vectorized(VEC):
                            x0[e] = X[r0, g_idx, tid, e]
                        if DY_SPLIT4:
                            for e in T.vectorized(4):
                                dy0[e] = DY[r0, g_idx, tid, e]
                            for e in T.vectorized(4):
                                dy0[4 + e] = DY[r0, g_idx, tid, 4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                dy0[e] = DY[r0, g_idx, tid, e]
                        for e in T.vectorized(VEC):
                            x1[e] = X[r1, g_idx, tid, e]
                        if DY_SPLIT4:
                            for e in T.vectorized(4):
                                dy1[e] = DY[r1, g_idx, tid, e]
                            for e in T.vectorized(4):
                                dy1[4 + e] = DY[r1, g_idx, tid, 4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                dy1[e] = DY[r1, g_idx, tid, e]

                    dot0 = 0.0
                    dot1 = 0.0
                    if tid < GV:
                        for e in T.unroll(VEC):
                            if HAS_OFFSET:
                                wv = T.Cast(accum, w_loc[e]) + offset_f
                            else:
                                wv = T.Cast(accum, w_loc[e])
                            xh = T.Cast(accum, x0[e]) * rstd0
                            dyv = T.Cast(accum, dy0[e])
                            dw_loc[e] = dw_loc[e] + dyv * xh
                            dot0 = dot0 + (dyv * wv) * xh

                            xh = T.Cast(accum, x1[e]) * rstd1
                            dyv = T.Cast(accum, dy1[e])
                            dw_loc[e] = dw_loc[e] + dyv * xh
                            dot1 = dot1 + (dyv * wv) * xh

                    s_red[0, tid] = dot0
                    s_red[1, tid] = dot1
                    T.sync_threads()

                    if tid < 64:
                        rr = tid // 32
                        ll = tid - rr * 32
                        acc_w = 0.0
                        for w_i in T.unroll(NUM_WARPS):
                            acc_w = acc_w + s_red[rr, w_i * 32 + ll]
                        s_w0[rr, ll] = acc_w
                    T.sync_threads()

                    if tid < 2:
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(8):
                            acc0 = acc0 + s_w0[tid, k * 4 + 0]
                            acc1 = acc1 + s_w0[tid, k * 4 + 1]
                            acc2 = acc2 + s_w0[tid, k * 4 + 2]
                            acc3 = acc3 + s_w0[tid, k * 4 + 3]
                        stat_sh[tid] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                    T.sync_threads()

                    c1_0 = stat_sh[0]
                    c1_1 = stat_sh[1]

                    if tid < GV:
                        for e in T.unroll(VEC):
                            if HAS_OFFSET:
                                wv = T.Cast(accum, w_loc[e]) + offset_f
                            else:
                                wv = T.Cast(accum, w_loc[e])
                            xh = T.Cast(accum, x0[e]) * rstd0
                            dx_v = rstd0 * (T.Cast(accum, dy0[e]) * wv - xh * c1_0)
                            if X_IS_F32:
                                dx_loc[e] = dx_v
                            else:
                                dx_loc[e] = T.Cast(x_ts, dx_v)
                        for e in T.vectorized(VEC):
                            DX[r0, g_idx, tid, e] = dx_loc[e]

                        for e in T.unroll(VEC):
                            if HAS_OFFSET:
                                wv = T.Cast(accum, w_loc[e]) + offset_f
                            else:
                                wv = T.Cast(accum, w_loc[e])
                            xh = T.Cast(accum, x1[e]) * rstd1
                            dx_v = rstd1 * (T.Cast(accum, dy1[e]) * wv - xh * c1_1)
                            if X_IS_F32:
                                dx_loc[e] = dx_v
                            else:
                                dx_loc[e] = T.Cast(x_ts, dx_v)
                        for e in T.vectorized(VEC):
                            DX[r1, g_idx, tid, e] = dx_loc[e]

                for _tail in T.serial(has_tail):
                    r0 = r_start + pair_count * 2
                    rstd0 = Rstd[r0, g_idx]

                    if tid < GV:
                        for e in T.vectorized(VEC):
                            x0[e] = X[r0, g_idx, tid, e]
                        if DY_SPLIT4:
                            for e in T.vectorized(4):
                                dy0[e] = DY[r0, g_idx, tid, e]
                            for e in T.vectorized(4):
                                dy0[4 + e] = DY[r0, g_idx, tid, 4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                dy0[e] = DY[r0, g_idx, tid, e]

                    dot0 = 0.0
                    if tid < GV:
                        for e in T.unroll(VEC):
                            if HAS_OFFSET:
                                wv = T.Cast(accum, w_loc[e]) + offset_f
                            else:
                                wv = T.Cast(accum, w_loc[e])
                            xh = T.Cast(accum, x0[e]) * rstd0
                            dyv = T.Cast(accum, dy0[e])
                            dw_loc[e] = dw_loc[e] + dyv * xh
                            dot0 = dot0 + (dyv * wv) * xh

                    s_red[0, tid] = dot0
                    T.sync_threads()

                    if tid < 32:
                        acc_w = 0.0
                        for w_i in T.unroll(NUM_WARPS):
                            acc_w = acc_w + s_red[0, w_i * 32 + tid]
                        s_w0[0, tid] = acc_w
                    T.sync_threads()

                    if tid == 0:
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(8):
                            acc0 = acc0 + s_w0[0, k * 4 + 0]
                            acc1 = acc1 + s_w0[0, k * 4 + 1]
                            acc2 = acc2 + s_w0[0, k * 4 + 2]
                            acc3 = acc3 + s_w0[0, k * 4 + 3]
                        stat_sh[0] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                    T.sync_threads()

                    c1_0 = stat_sh[0]
                    if tid < GV:
                        for e in T.unroll(VEC):
                            if HAS_OFFSET:
                                wv = T.Cast(accum, w_loc[e]) + offset_f
                            else:
                                wv = T.Cast(accum, w_loc[e])
                            xh = T.Cast(accum, x0[e]) * rstd0
                            dx_v = rstd0 * (T.Cast(accum, dy0[e]) * wv - xh * c1_0)
                            if X_IS_F32:
                                dx_loc[e] = dx_v
                            else:
                                dx_loc[e] = T.Cast(x_ts, dx_v)
                        for e in T.vectorized(VEC):
                            DX[r0, g_idx, tid, e] = dx_loc[e]

                if tid < GV:
                    if DW_SPLIT4:
                        for e in T.vectorized(4):
                            DWPartials[bx, g_idx, tid, e] = dw_loc[e]
                        for e in T.vectorized(4):
                            DWPartials[bx, g_idx, tid, 4 + e] = dw_loc[4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            DWPartials[bx, g_idx, tid, e] = dw_loc[e]

        return rms_norm_bwd_dx_dw_vec_pure_ht1

    if PURE_HT == 2:
        if not HAS_WEIGHT:

            @T.prim_func
            def rms_norm_bwd_dx_only_vec_pure_ht2(
                X: T.Tensor((N, NG, GV, VEC), x_ts),
                Weight: T.Tensor((1, 1, 1), w_ts),
                DY: T.Tensor((N, NG, GV, VEC), dy_ts),
                Rstd: T.Tensor((N, NG), accum),
                DX: T.Tensor((N, NG, GV, VEC), x_ts),
                DWPartials: T.Tensor((1, 1, 1, 1), accum),
            ):
                with T.Kernel(T.ceildiv(N, 2), NG, threads=PURE_BV) as (bx, g_idx):
                    tid = T.get_thread_binding(0)
                    v0 = tid
                    v1 = PURE_BV + tid

                    s_red = T.alloc_shared((1, PURE_BV), accum)
                    s_w0 = T.alloc_shared((1, 33), accum)
                    stat_sh = T.alloc_shared((1,), accum)

                    xa = T.alloc_local((VEC,), x_ts)
                    dya = T.alloc_local((VEC,), dy_ts)
                    xb = T.alloc_local((VEC,), x_ts)
                    dyb = T.alloc_local((VEC,), dy_ts)
                    dx_loc = T.alloc_local((VEC,), x_ts)
                    _w_ref = T.alloc_local((1,), w_ts)

                    r_v = T.alloc_var("int32")
                    rstd_v = T.alloc_var(accum)
                    dot_v = T.alloc_var(accum)
                    acc_w = T.alloc_var(accum)
                    acc0 = T.alloc_var(accum)
                    acc1 = T.alloc_var(accum)
                    acc2 = T.alloc_var(accum)
                    acc3 = T.alloc_var(accum)
                    c1_v = T.alloc_var(accum)
                    dx_v = T.alloc_var(accum)

                    _w_ref[0] = Weight[0, 0, 0]
                    if (bx == 0) & (g_idx == 0) & (tid == 0):
                        DWPartials[0, 0, 0, 0] = 0.0

                    for r_off in T.serial(2):
                        r_v = bx * 2 + r_off
                        dot_v = 0.0
                        rstd_v = 0.0
                        if r_v < N:
                            rstd_v = Rstd[r_v, g_idx]
                            for e in T.vectorized(VEC):
                                xa[e] = X[r_v, g_idx, v0, e]
                            if DY_SPLIT4:
                                for e in T.vectorized(4):
                                    dya[e] = DY[r_v, g_idx, v0, e]
                                for e in T.vectorized(4):
                                    dya[4 + e] = DY[r_v, g_idx, v0, 4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    dya[e] = DY[r_v, g_idx, v0, e]
                            if v1 < GV:
                                for e in T.vectorized(VEC):
                                    xb[e] = X[r_v, g_idx, v1, e]
                                if DY_SPLIT4:
                                    for e in T.vectorized(4):
                                        dyb[e] = DY[r_v, g_idx, v1, e]
                                    for e in T.vectorized(4):
                                        dyb[4 + e] = DY[r_v, g_idx, v1, 4 + e]
                                else:
                                    for e in T.vectorized(VEC):
                                        dyb[e] = DY[r_v, g_idx, v1, e]
                            for e in T.unroll(VEC):
                                dot_v = dot_v + T.Cast(accum, dya[e]) * (T.Cast(accum, xa[e]) * rstd_v)
                            if v1 < GV:
                                for e in T.unroll(VEC):
                                    dot_v = dot_v + T.Cast(accum, dyb[e]) * (T.Cast(accum, xb[e]) * rstd_v)

                        s_red[0, tid] = dot_v
                        T.sync_threads()

                        if tid < 32:
                            acc_w = 0.0
                            for w_i in T.unroll(NUM_WARPS):
                                acc_w = acc_w + s_red[0, w_i * 32 + tid]
                            s_w0[0, tid] = acc_w
                        T.sync_threads()

                        if tid == 0:
                            acc0 = 0.0
                            acc1 = 0.0
                            acc2 = 0.0
                            acc3 = 0.0
                            for k in T.unroll(8):
                                acc0 = acc0 + s_w0[0, k * 4 + 0]
                                acc1 = acc1 + s_w0[0, k * 4 + 1]
                                acc2 = acc2 + s_w0[0, k * 4 + 2]
                                acc3 = acc3 + s_w0[0, k * 4 + 3]
                            stat_sh[0] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                        T.sync_threads()

                        c1_v = stat_sh[0]
                        if r_v < N:
                            for e in T.unroll(VEC):
                                dx_v = rstd_v * (T.Cast(accum, dya[e]) - (T.Cast(accum, xa[e]) * rstd_v) * c1_v)
                                if X_IS_F32:
                                    dx_loc[e] = dx_v
                                else:
                                    dx_loc[e] = T.Cast(x_ts, dx_v)
                            for e in T.vectorized(VEC):
                                DX[r_v, g_idx, v0, e] = dx_loc[e]
                            if v1 < GV:
                                for e in T.unroll(VEC):
                                    dx_v = rstd_v * (T.Cast(accum, dyb[e]) - (T.Cast(accum, xb[e]) * rstd_v) * c1_v)
                                    if X_IS_F32:
                                        dx_loc[e] = dx_v
                                    else:
                                        dx_loc[e] = T.Cast(x_ts, dx_v)
                                for e in T.vectorized(VEC):
                                    DX[r_v, g_idx, v1, e] = dx_loc[e]

            return rms_norm_bwd_dx_only_vec_pure_ht2

        PB = tilelang_dynamic("PB", "int32")

        @T.prim_func
        def rms_norm_bwd_dx_dw_vec_pure_ht2(
            X: T.Tensor((N, NG, GV, VEC), x_ts),
            Weight: T.Tensor((NG, GV, VEC), w_ts),
            DY: T.Tensor((N, NG, GV, VEC), dy_ts),
            Rstd: T.Tensor((N, NG), accum),
            DX: T.Tensor((N, NG, GV, VEC), x_ts),
            DWPartials: T.Tensor((PB, NG, GV, VEC), accum),
        ):
            with T.Kernel(PB, NG, threads=PURE_BV) as (bx, g_idx):
                tid = T.get_thread_binding(0)
                v0 = tid
                v1 = PURE_BV + tid

                s_red = T.alloc_shared((1, PURE_BV), accum)
                s_w0 = T.alloc_shared((1, 33), accum)
                stat_sh = T.alloc_shared((1,), accum)
                w_sh = T.alloc_shared((2, VEC, PURE_BV + 1), w_ts)
                dw_sh = T.alloc_shared((2, VEC, PURE_BV + 1), accum)

                w_raw = T.alloc_local((VEC,), w_ts)
                xa = T.alloc_local((VEC,), x_ts)
                dya = T.alloc_local((VEC,), dy_ts)
                xb = T.alloc_local((VEC,), x_ts)
                dyb = T.alloc_local((VEC,), dy_ts)
                dx_loc = T.alloc_local((VEC,), x_ts)
                dw_out = T.alloc_local((VEC,), accum)

                r_v = T.alloc_var("int32")
                rstd_v = T.alloc_var(accum)
                dot_v = T.alloc_var(accum)
                wv = T.alloc_var(accum)
                xh = T.alloc_var(accum)
                dyv = T.alloc_var(accum)
                acc_w = T.alloc_var(accum)
                acc0 = T.alloc_var(accum)
                acc1 = T.alloc_var(accum)
                acc2 = T.alloc_var(accum)
                acc3 = T.alloc_var(accum)
                c1_v = T.alloc_var(accum)
                dx_v = T.alloc_var(accum)

                for e in T.unroll(VEC):
                    dw_sh[0, e, tid] = 0.0
                    dw_sh[1, e, tid] = 0.0

                if W_SPLIT4:
                    for e in T.vectorized(4):
                        w_raw[e] = Weight[g_idx, v0, e]
                    for e in T.vectorized(4):
                        w_raw[4 + e] = Weight[g_idx, v0, 4 + e]
                else:
                    for e in T.vectorized(VEC):
                        w_raw[e] = Weight[g_idx, v0, e]
                for e in T.unroll(VEC):
                    w_sh[0, e, tid] = w_raw[e]

                if v1 < GV:
                    if W_SPLIT4:
                        for e in T.vectorized(4):
                            w_raw[e] = Weight[g_idx, v1, e]
                        for e in T.vectorized(4):
                            w_raw[4 + e] = Weight[g_idx, v1, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            w_raw[e] = Weight[g_idx, v1, e]
                    for e in T.unroll(VEC):
                        w_sh[1, e, tid] = w_raw[e]

                base_rows = N // PB
                rem_rows = N % PB
                r_start = bx * base_rows + T.min(bx, rem_rows)
                r_count = base_rows + T.if_then_else(bx < rem_rows, 1, 0)

                for step in T.serial(r_count):
                    r_v = r_start + step
                    rstd_v = Rstd[r_v, g_idx]

                    for e in T.vectorized(VEC):
                        xa[e] = X[r_v, g_idx, v0, e]
                    if DY_SPLIT4:
                        for e in T.vectorized(4):
                            dya[e] = DY[r_v, g_idx, v0, e]
                        for e in T.vectorized(4):
                            dya[4 + e] = DY[r_v, g_idx, v0, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            dya[e] = DY[r_v, g_idx, v0, e]
                    if v1 < GV:
                        for e in T.vectorized(VEC):
                            xb[e] = X[r_v, g_idx, v1, e]
                        if DY_SPLIT4:
                            for e in T.vectorized(4):
                                dyb[e] = DY[r_v, g_idx, v1, e]
                            for e in T.vectorized(4):
                                dyb[4 + e] = DY[r_v, g_idx, v1, 4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                dyb[e] = DY[r_v, g_idx, v1, e]

                    dot_v = 0.0
                    for e in T.unroll(VEC):
                        wv = T.Cast(accum, w_sh[0, e, tid])
                        if HAS_OFFSET:
                            wv = wv + offset_f
                        xh = T.Cast(accum, xa[e]) * rstd_v
                        dyv = T.Cast(accum, dya[e])
                        dw_sh[0, e, tid] = dw_sh[0, e, tid] + dyv * xh
                        dot_v = dot_v + (dyv * wv) * xh
                    if v1 < GV:
                        for e in T.unroll(VEC):
                            wv = T.Cast(accum, w_sh[1, e, tid])
                            if HAS_OFFSET:
                                wv = wv + offset_f
                            xh = T.Cast(accum, xb[e]) * rstd_v
                            dyv = T.Cast(accum, dyb[e])
                            dw_sh[1, e, tid] = dw_sh[1, e, tid] + dyv * xh
                            dot_v = dot_v + (dyv * wv) * xh

                    s_red[0, tid] = dot_v
                    T.sync_threads()

                    if tid < 32:
                        acc_w = 0.0
                        for w_i in T.unroll(NUM_WARPS):
                            acc_w = acc_w + s_red[0, w_i * 32 + tid]
                        s_w0[0, tid] = acc_w
                    T.sync_threads()

                    if tid == 0:
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(8):
                            acc0 = acc0 + s_w0[0, k * 4 + 0]
                            acc1 = acc1 + s_w0[0, k * 4 + 1]
                            acc2 = acc2 + s_w0[0, k * 4 + 2]
                            acc3 = acc3 + s_w0[0, k * 4 + 3]
                        stat_sh[0] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                    T.sync_threads()

                    c1_v = stat_sh[0]
                    for e in T.unroll(VEC):
                        wv = T.Cast(accum, w_sh[0, e, tid])
                        if HAS_OFFSET:
                            wv = wv + offset_f
                        xh = T.Cast(accum, xa[e]) * rstd_v
                        dx_v = rstd_v * (T.Cast(accum, dya[e]) * wv - xh * c1_v)
                        if X_IS_F32:
                            dx_loc[e] = dx_v
                        else:
                            dx_loc[e] = T.Cast(x_ts, dx_v)
                    for e in T.vectorized(VEC):
                        DX[r_v, g_idx, v0, e] = dx_loc[e]

                    if v1 < GV:
                        for e in T.unroll(VEC):
                            wv = T.Cast(accum, w_sh[1, e, tid])
                            if HAS_OFFSET:
                                wv = wv + offset_f
                            xh = T.Cast(accum, xb[e]) * rstd_v
                            dx_v = rstd_v * (T.Cast(accum, dyb[e]) * wv - xh * c1_v)
                            if X_IS_F32:
                                dx_loc[e] = dx_v
                            else:
                                dx_loc[e] = T.Cast(x_ts, dx_v)
                        for e in T.vectorized(VEC):
                            DX[r_v, g_idx, v1, e] = dx_loc[e]

                for e in T.unroll(VEC):
                    dw_out[e] = dw_sh[0, e, tid]
                if DW_SPLIT4:
                    for e in T.vectorized(4):
                        DWPartials[bx, g_idx, v0, e] = dw_out[e]
                    for e in T.vectorized(4):
                        DWPartials[bx, g_idx, v0, 4 + e] = dw_out[4 + e]
                else:
                    for e in T.vectorized(VEC):
                        DWPartials[bx, g_idx, v0, e] = dw_out[e]
                if v1 < GV:
                    for e in T.unroll(VEC):
                        dw_out[e] = dw_sh[1, e, tid]
                    if DW_SPLIT4:
                        for e in T.vectorized(4):
                            DWPartials[bx, g_idx, v1, e] = dw_out[e]
                        for e in T.vectorized(4):
                            DWPartials[bx, g_idx, v1, 4 + e] = dw_out[4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            DWPartials[bx, g_idx, v1, e] = dw_out[e]

        return rms_norm_bwd_dx_dw_vec_pure_ht2

    if PURE_HT == 3:
        if not HAS_WEIGHT:

            @T.prim_func
            def rms_norm_bwd_dx_only_vec_pure_ht3(
                X: T.Tensor((N, NG, GV, VEC), x_ts),
                Weight: T.Tensor((1, 1, 1), w_ts),
                DY: T.Tensor((N, NG, GV, VEC), dy_ts),
                Rstd: T.Tensor((N, NG), accum),
                DX: T.Tensor((N, NG, GV, VEC), x_ts),
                DWPartials: T.Tensor((1, 1, 1, 1), accum),
            ):
                with T.Kernel(T.ceildiv(N, 2), NG, threads=PURE_BV) as (bx, g_idx):
                    tid = T.get_thread_binding(0)
                    v0 = tid
                    v1 = PURE_BV + tid
                    v2 = 2 * PURE_BV + tid

                    s_red = T.alloc_shared((1, PURE_BV), accum)
                    s_w0 = T.alloc_shared((1, 33), accum)
                    stat_sh = T.alloc_shared((1,), accum)

                    xa = T.alloc_local((VEC,), x_ts)
                    dya = T.alloc_local((VEC,), dy_ts)
                    xb = T.alloc_local((VEC,), x_ts)
                    dyb = T.alloc_local((VEC,), dy_ts)
                    xc = T.alloc_local((VEC,), x_ts)
                    dyc = T.alloc_local((VEC,), dy_ts)
                    dx_loc = T.alloc_local((VEC,), x_ts)
                    _w_ref = T.alloc_local((1,), w_ts)

                    r_v = T.alloc_var("int32")
                    rstd_v = T.alloc_var(accum)
                    dot_v = T.alloc_var(accum)
                    acc_w = T.alloc_var(accum)
                    acc0 = T.alloc_var(accum)
                    acc1 = T.alloc_var(accum)
                    acc2 = T.alloc_var(accum)
                    acc3 = T.alloc_var(accum)
                    c1_v = T.alloc_var(accum)
                    dx_v = T.alloc_var(accum)

                    _w_ref[0] = Weight[0, 0, 0]
                    if (bx == 0) & (g_idx == 0) & (tid == 0):
                        DWPartials[0, 0, 0, 0] = 0.0

                    for r_off in T.serial(2):
                        r_v = bx * 2 + r_off
                        dot_v = 0.0
                        rstd_v = 0.0
                        if r_v < N:
                            rstd_v = Rstd[r_v, g_idx]
                            for e in T.vectorized(VEC):
                                xa[e] = X[r_v, g_idx, v0, e]
                            for e in T.vectorized(VEC):
                                xb[e] = X[r_v, g_idx, v1, e]
                            if DY_SPLIT4:
                                for e in T.vectorized(4):
                                    dya[e] = DY[r_v, g_idx, v0, e]
                                for e in T.vectorized(4):
                                    dya[4 + e] = DY[r_v, g_idx, v0, 4 + e]
                                for e in T.vectorized(4):
                                    dyb[e] = DY[r_v, g_idx, v1, e]
                                for e in T.vectorized(4):
                                    dyb[4 + e] = DY[r_v, g_idx, v1, 4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    dya[e] = DY[r_v, g_idx, v0, e]
                                for e in T.vectorized(VEC):
                                    dyb[e] = DY[r_v, g_idx, v1, e]
                            if v2 < GV:
                                for e in T.vectorized(VEC):
                                    xc[e] = X[r_v, g_idx, v2, e]
                                if DY_SPLIT4:
                                    for e in T.vectorized(4):
                                        dyc[e] = DY[r_v, g_idx, v2, e]
                                    for e in T.vectorized(4):
                                        dyc[4 + e] = DY[r_v, g_idx, v2, 4 + e]
                                else:
                                    for e in T.vectorized(VEC):
                                        dyc[e] = DY[r_v, g_idx, v2, e]
                            for e in T.unroll(VEC):
                                dot_v = dot_v + T.Cast(accum, dya[e]) * (T.Cast(accum, xa[e]) * rstd_v)
                                dot_v = dot_v + T.Cast(accum, dyb[e]) * (T.Cast(accum, xb[e]) * rstd_v)
                            if v2 < GV:
                                for e in T.unroll(VEC):
                                    dot_v = dot_v + T.Cast(accum, dyc[e]) * (T.Cast(accum, xc[e]) * rstd_v)

                        s_red[0, tid] = dot_v
                        T.sync_threads()

                        if tid < 32:
                            acc_w = 0.0
                            for w_i in T.unroll(NUM_WARPS):
                                acc_w = acc_w + s_red[0, w_i * 32 + tid]
                            s_w0[0, tid] = acc_w
                        T.sync_threads()

                        if tid == 0:
                            acc0 = 0.0
                            acc1 = 0.0
                            acc2 = 0.0
                            acc3 = 0.0
                            for k in T.unroll(8):
                                acc0 = acc0 + s_w0[0, k * 4 + 0]
                                acc1 = acc1 + s_w0[0, k * 4 + 1]
                                acc2 = acc2 + s_w0[0, k * 4 + 2]
                                acc3 = acc3 + s_w0[0, k * 4 + 3]
                            stat_sh[0] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                        T.sync_threads()

                        c1_v = stat_sh[0]
                        if r_v < N:
                            for e in T.unroll(VEC):
                                dx_v = rstd_v * (T.Cast(accum, dya[e]) - (T.Cast(accum, xa[e]) * rstd_v) * c1_v)
                                if X_IS_F32:
                                    dx_loc[e] = dx_v
                                else:
                                    dx_loc[e] = T.Cast(x_ts, dx_v)
                            for e in T.vectorized(VEC):
                                DX[r_v, g_idx, v0, e] = dx_loc[e]
                            for e in T.unroll(VEC):
                                dx_v = rstd_v * (T.Cast(accum, dyb[e]) - (T.Cast(accum, xb[e]) * rstd_v) * c1_v)
                                if X_IS_F32:
                                    dx_loc[e] = dx_v
                                else:
                                    dx_loc[e] = T.Cast(x_ts, dx_v)
                            for e in T.vectorized(VEC):
                                DX[r_v, g_idx, v1, e] = dx_loc[e]
                            if v2 < GV:
                                for e in T.unroll(VEC):
                                    dx_v = rstd_v * (T.Cast(accum, dyc[e]) - (T.Cast(accum, xc[e]) * rstd_v) * c1_v)
                                    if X_IS_F32:
                                        dx_loc[e] = dx_v
                                    else:
                                        dx_loc[e] = T.Cast(x_ts, dx_v)
                                for e in T.vectorized(VEC):
                                    DX[r_v, g_idx, v2, e] = dx_loc[e]

            return rms_norm_bwd_dx_only_vec_pure_ht3

        PB = tilelang_dynamic("PB", "int32")

        @T.prim_func
        def rms_norm_bwd_dx_dw_vec_pure_ht3(
            X: T.Tensor((N, NG, GV, VEC), x_ts),
            Weight: T.Tensor((NG, GV, VEC), w_ts),
            DY: T.Tensor((N, NG, GV, VEC), dy_ts),
            Rstd: T.Tensor((N, NG), accum),
            DX: T.Tensor((N, NG, GV, VEC), x_ts),
            DWPartials: T.Tensor((PB, NG, GV, VEC), accum),
        ):
            with T.Kernel(PB, NG, threads=PURE_BV) as (bx, g_idx):
                tid = T.get_thread_binding(0)
                v0 = tid
                v1 = PURE_BV + tid
                v2 = 2 * PURE_BV + tid

                s_red = T.alloc_shared((1, PURE_BV), accum)
                s_w0 = T.alloc_shared((1, 33), accum)
                stat_sh = T.alloc_shared((1,), accum)
                w_sh = T.alloc_shared((3, VEC, PURE_BV + 1), w_ts)
                dw_sh = T.alloc_shared((3, VEC, PURE_BV + 1), accum)

                w_raw = T.alloc_local((VEC,), w_ts)
                xa = T.alloc_local((VEC,), x_ts)
                dya = T.alloc_local((VEC,), dy_ts)
                xb = T.alloc_local((VEC,), x_ts)
                dyb = T.alloc_local((VEC,), dy_ts)
                xc = T.alloc_local((VEC,), x_ts)
                dyc = T.alloc_local((VEC,), dy_ts)
                dx_loc = T.alloc_local((VEC,), x_ts)
                dw_out = T.alloc_local((VEC,), accum)

                r_v = T.alloc_var("int32")
                rstd_v = T.alloc_var(accum)
                dot_v = T.alloc_var(accum)
                wv = T.alloc_var(accum)
                xh = T.alloc_var(accum)
                dyv = T.alloc_var(accum)
                acc_w = T.alloc_var(accum)
                acc0 = T.alloc_var(accum)
                acc1 = T.alloc_var(accum)
                acc2 = T.alloc_var(accum)
                acc3 = T.alloc_var(accum)
                c1_v = T.alloc_var(accum)
                dx_v = T.alloc_var(accum)

                for e in T.unroll(VEC):
                    dw_sh[0, e, tid] = 0.0
                    dw_sh[1, e, tid] = 0.0
                    dw_sh[2, e, tid] = 0.0

                for ht_i in T.unroll(2):
                    vt = ht_i * PURE_BV + tid
                    if W_SPLIT4:
                        for e in T.vectorized(4):
                            w_raw[e] = Weight[g_idx, vt, e]
                        for e in T.vectorized(4):
                            w_raw[4 + e] = Weight[g_idx, vt, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            w_raw[e] = Weight[g_idx, vt, e]
                    for e in T.unroll(VEC):
                        w_sh[ht_i, e, tid] = w_raw[e]

                if v2 < GV:
                    if W_SPLIT4:
                        for e in T.vectorized(4):
                            w_raw[e] = Weight[g_idx, v2, e]
                        for e in T.vectorized(4):
                            w_raw[4 + e] = Weight[g_idx, v2, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            w_raw[e] = Weight[g_idx, v2, e]
                    for e in T.unroll(VEC):
                        w_sh[2, e, tid] = w_raw[e]

                base_rows = N // PB
                rem_rows = N % PB
                r_start = bx * base_rows + T.min(bx, rem_rows)
                r_count = base_rows + T.if_then_else(bx < rem_rows, 1, 0)

                for step in T.serial(r_count):
                    r_v = r_start + step
                    rstd_v = Rstd[r_v, g_idx]

                    # 6 back-to-back 128-bit LDG.E.128 loads in flight.
                    for e in T.vectorized(VEC):
                        xa[e] = X[r_v, g_idx, v0, e]
                    for e in T.vectorized(VEC):
                        xb[e] = X[r_v, g_idx, v1, e]
                    if DY_SPLIT4:
                        for e in T.vectorized(4):
                            dya[e] = DY[r_v, g_idx, v0, e]
                        for e in T.vectorized(4):
                            dya[4 + e] = DY[r_v, g_idx, v0, 4 + e]
                        for e in T.vectorized(4):
                            dyb[e] = DY[r_v, g_idx, v1, e]
                        for e in T.vectorized(4):
                            dyb[4 + e] = DY[r_v, g_idx, v1, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            dya[e] = DY[r_v, g_idx, v0, e]
                        for e in T.vectorized(VEC):
                            dyb[e] = DY[r_v, g_idx, v1, e]
                    if v2 < GV:
                        for e in T.vectorized(VEC):
                            xc[e] = X[r_v, g_idx, v2, e]
                        if DY_SPLIT4:
                            for e in T.vectorized(4):
                                dyc[e] = DY[r_v, g_idx, v2, e]
                            for e in T.vectorized(4):
                                dyc[4 + e] = DY[r_v, g_idx, v2, 4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                dyc[e] = DY[r_v, g_idx, v2, e]

                    dot_v = 0.0
                    for e in T.unroll(VEC):
                        wv = T.Cast(accum, w_sh[0, e, tid])
                        if HAS_OFFSET:
                            wv = wv + offset_f
                        xh = T.Cast(accum, xa[e]) * rstd_v
                        dyv = T.Cast(accum, dya[e])
                        dw_sh[0, e, tid] = dw_sh[0, e, tid] + dyv * xh
                        dot_v = dot_v + (dyv * wv) * xh

                        wv = T.Cast(accum, w_sh[1, e, tid])
                        if HAS_OFFSET:
                            wv = wv + offset_f
                        xh = T.Cast(accum, xb[e]) * rstd_v
                        dyv = T.Cast(accum, dyb[e])
                        dw_sh[1, e, tid] = dw_sh[1, e, tid] + dyv * xh
                        dot_v = dot_v + (dyv * wv) * xh

                    if v2 < GV:
                        for e in T.unroll(VEC):
                            wv = T.Cast(accum, w_sh[2, e, tid])
                            if HAS_OFFSET:
                                wv = wv + offset_f
                            xh = T.Cast(accum, xc[e]) * rstd_v
                            dyv = T.Cast(accum, dyc[e])
                            dw_sh[2, e, tid] = dw_sh[2, e, tid] + dyv * xh
                            dot_v = dot_v + (dyv * wv) * xh

                    s_red[0, tid] = dot_v
                    T.sync_threads()

                    if tid < 32:
                        acc_w = 0.0
                        for w_i in T.unroll(NUM_WARPS):
                            acc_w = acc_w + s_red[0, w_i * 32 + tid]
                        s_w0[0, tid] = acc_w
                    T.sync_threads()

                    if tid == 0:
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(8):
                            acc0 = acc0 + s_w0[0, k * 4 + 0]
                            acc1 = acc1 + s_w0[0, k * 4 + 1]
                            acc2 = acc2 + s_w0[0, k * 4 + 2]
                            acc3 = acc3 + s_w0[0, k * 4 + 3]
                        stat_sh[0] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                    T.sync_threads()

                    c1_v = stat_sh[0]
                    for e in T.unroll(VEC):
                        wv = T.Cast(accum, w_sh[0, e, tid])
                        if HAS_OFFSET:
                            wv = wv + offset_f
                        xh = T.Cast(accum, xa[e]) * rstd_v
                        dx_v = rstd_v * (T.Cast(accum, dya[e]) * wv - xh * c1_v)
                        if X_IS_F32:
                            dx_loc[e] = dx_v
                        else:
                            dx_loc[e] = T.Cast(x_ts, dx_v)
                    for e in T.vectorized(VEC):
                        DX[r_v, g_idx, v0, e] = dx_loc[e]

                    for e in T.unroll(VEC):
                        wv = T.Cast(accum, w_sh[1, e, tid])
                        if HAS_OFFSET:
                            wv = wv + offset_f
                        xh = T.Cast(accum, xb[e]) * rstd_v
                        dx_v = rstd_v * (T.Cast(accum, dyb[e]) * wv - xh * c1_v)
                        if X_IS_F32:
                            dx_loc[e] = dx_v
                        else:
                            dx_loc[e] = T.Cast(x_ts, dx_v)
                    for e in T.vectorized(VEC):
                        DX[r_v, g_idx, v1, e] = dx_loc[e]

                    if v2 < GV:
                        for e in T.unroll(VEC):
                            wv = T.Cast(accum, w_sh[2, e, tid])
                            if HAS_OFFSET:
                                wv = wv + offset_f
                            xh = T.Cast(accum, xc[e]) * rstd_v
                            dx_v = rstd_v * (T.Cast(accum, dyc[e]) * wv - xh * c1_v)
                            if X_IS_F32:
                                dx_loc[e] = dx_v
                            else:
                                dx_loc[e] = T.Cast(x_ts, dx_v)
                        for e in T.vectorized(VEC):
                            DX[r_v, g_idx, v2, e] = dx_loc[e]

                for ht_i in T.unroll(2):
                    vt = ht_i * PURE_BV + tid
                    for e in T.unroll(VEC):
                        dw_out[e] = dw_sh[ht_i, e, tid]
                    if DW_SPLIT4:
                        for e in T.vectorized(4):
                            DWPartials[bx, g_idx, vt, e] = dw_out[e]
                        for e in T.vectorized(4):
                            DWPartials[bx, g_idx, vt, 4 + e] = dw_out[4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            DWPartials[bx, g_idx, vt, e] = dw_out[e]
                if v2 < GV:
                    for e in T.unroll(VEC):
                        dw_out[e] = dw_sh[2, e, tid]
                    if DW_SPLIT4:
                        for e in T.vectorized(4):
                            DWPartials[bx, g_idx, v2, e] = dw_out[e]
                        for e in T.vectorized(4):
                            DWPartials[bx, g_idx, v2, 4 + e] = dw_out[4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            DWPartials[bx, g_idx, v2, e] = dw_out[e]

        return rms_norm_bwd_dx_dw_vec_pure_ht3

    if not HAS_WEIGHT:

        @T.prim_func
        def rms_norm_bwd_dx_only_vec_pure_ht4(
            X: T.Tensor((N, NG, GV, VEC), x_ts),
            Weight: T.Tensor((1, 1, 1), w_ts),
            DY: T.Tensor((N, NG, GV, VEC), dy_ts),
            Rstd: T.Tensor((N, NG), accum),
            DX: T.Tensor((N, NG, GV, VEC), x_ts),
            DWPartials: T.Tensor((1, 1, 1, 1), accum),
        ):
            with T.Kernel(T.ceildiv(N, 2), NG, threads=PURE_BV) as (bx, g_idx):
                tid = T.get_thread_binding(0)
                v0 = tid
                v1 = PURE_BV + tid
                v2 = 2 * PURE_BV + tid
                v3 = 3 * PURE_BV + tid

                s_red = T.alloc_shared((1, PURE_BV), accum)
                s_w0 = T.alloc_shared((1, 33), accum)
                stat_sh = T.alloc_shared((1,), accum)

                xa = T.alloc_local((VEC,), x_ts)
                dya = T.alloc_local((VEC,), dy_ts)
                xb = T.alloc_local((VEC,), x_ts)
                dyb = T.alloc_local((VEC,), dy_ts)
                xc = T.alloc_local((VEC,), x_ts)
                dyc = T.alloc_local((VEC,), dy_ts)
                xd = T.alloc_local((VEC,), x_ts)
                dyd = T.alloc_local((VEC,), dy_ts)
                dx_loc = T.alloc_local((VEC,), x_ts)
                _w_ref = T.alloc_local((1,), w_ts)

                r_v = T.alloc_var("int32")
                rstd_v = T.alloc_var(accum)
                dot_v = T.alloc_var(accum)
                acc_w = T.alloc_var(accum)
                acc0 = T.alloc_var(accum)
                acc1 = T.alloc_var(accum)
                acc2 = T.alloc_var(accum)
                acc3 = T.alloc_var(accum)
                c1_v = T.alloc_var(accum)
                dx_v = T.alloc_var(accum)

                _w_ref[0] = Weight[0, 0, 0]
                if (bx == 0) & (g_idx == 0) & (tid == 0):
                    DWPartials[0, 0, 0, 0] = 0.0

                for r_off in T.serial(2):
                    r_v = bx * 2 + r_off
                    dot_v = 0.0
                    rstd_v = 0.0
                    if r_v < N:
                        rstd_v = Rstd[r_v, g_idx]
                        for e in T.vectorized(VEC):
                            xa[e] = X[r_v, g_idx, v0, e]
                        for e in T.vectorized(VEC):
                            xb[e] = X[r_v, g_idx, v1, e]
                        for e in T.vectorized(VEC):
                            xc[e] = X[r_v, g_idx, v2, e]
                        if DY_SPLIT4:
                            for e in T.vectorized(4):
                                dya[e] = DY[r_v, g_idx, v0, e]
                            for e in T.vectorized(4):
                                dya[4 + e] = DY[r_v, g_idx, v0, 4 + e]
                            for e in T.vectorized(4):
                                dyb[e] = DY[r_v, g_idx, v1, e]
                            for e in T.vectorized(4):
                                dyb[4 + e] = DY[r_v, g_idx, v1, 4 + e]
                            for e in T.vectorized(4):
                                dyc[e] = DY[r_v, g_idx, v2, e]
                            for e in T.vectorized(4):
                                dyc[4 + e] = DY[r_v, g_idx, v2, 4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                dya[e] = DY[r_v, g_idx, v0, e]
                            for e in T.vectorized(VEC):
                                dyb[e] = DY[r_v, g_idx, v1, e]
                            for e in T.vectorized(VEC):
                                dyc[e] = DY[r_v, g_idx, v2, e]
                        if v3 < GV:
                            for e in T.vectorized(VEC):
                                xd[e] = X[r_v, g_idx, v3, e]
                            if DY_SPLIT4:
                                for e in T.vectorized(4):
                                    dyd[e] = DY[r_v, g_idx, v3, e]
                                for e in T.vectorized(4):
                                    dyd[4 + e] = DY[r_v, g_idx, v3, 4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    dyd[e] = DY[r_v, g_idx, v3, e]
                        for e in T.unroll(VEC):
                            dot_v = dot_v + T.Cast(accum, dya[e]) * (T.Cast(accum, xa[e]) * rstd_v)
                            dot_v = dot_v + T.Cast(accum, dyb[e]) * (T.Cast(accum, xb[e]) * rstd_v)
                            dot_v = dot_v + T.Cast(accum, dyc[e]) * (T.Cast(accum, xc[e]) * rstd_v)
                        if v3 < GV:
                            for e in T.unroll(VEC):
                                dot_v = dot_v + T.Cast(accum, dyd[e]) * (T.Cast(accum, xd[e]) * rstd_v)

                    s_red[0, tid] = dot_v
                    T.sync_threads()

                    if tid < 32:
                        acc_w = 0.0
                        for w_i in T.unroll(NUM_WARPS):
                            acc_w = acc_w + s_red[0, w_i * 32 + tid]
                        s_w0[0, tid] = acc_w
                    T.sync_threads()

                    if tid == 0:
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(8):
                            acc0 = acc0 + s_w0[0, k * 4 + 0]
                            acc1 = acc1 + s_w0[0, k * 4 + 1]
                            acc2 = acc2 + s_w0[0, k * 4 + 2]
                            acc3 = acc3 + s_w0[0, k * 4 + 3]
                        stat_sh[0] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                    T.sync_threads()

                    c1_v = stat_sh[0]
                    if r_v < N:
                        for e in T.unroll(VEC):
                            dx_v = rstd_v * (T.Cast(accum, dya[e]) - (T.Cast(accum, xa[e]) * rstd_v) * c1_v)
                            if X_IS_F32:
                                dx_loc[e] = dx_v
                            else:
                                dx_loc[e] = T.Cast(x_ts, dx_v)
                        for e in T.vectorized(VEC):
                            DX[r_v, g_idx, v0, e] = dx_loc[e]
                        for e in T.unroll(VEC):
                            dx_v = rstd_v * (T.Cast(accum, dyb[e]) - (T.Cast(accum, xb[e]) * rstd_v) * c1_v)
                            if X_IS_F32:
                                dx_loc[e] = dx_v
                            else:
                                dx_loc[e] = T.Cast(x_ts, dx_v)
                        for e in T.vectorized(VEC):
                            DX[r_v, g_idx, v1, e] = dx_loc[e]
                        for e in T.unroll(VEC):
                            dx_v = rstd_v * (T.Cast(accum, dyc[e]) - (T.Cast(accum, xc[e]) * rstd_v) * c1_v)
                            if X_IS_F32:
                                dx_loc[e] = dx_v
                            else:
                                dx_loc[e] = T.Cast(x_ts, dx_v)
                        for e in T.vectorized(VEC):
                            DX[r_v, g_idx, v2, e] = dx_loc[e]
                        if v3 < GV:
                            for e in T.unroll(VEC):
                                dx_v = rstd_v * (T.Cast(accum, dyd[e]) - (T.Cast(accum, xd[e]) * rstd_v) * c1_v)
                                if X_IS_F32:
                                    dx_loc[e] = dx_v
                                else:
                                    dx_loc[e] = T.Cast(x_ts, dx_v)
                            for e in T.vectorized(VEC):
                                DX[r_v, g_idx, v3, e] = dx_loc[e]

        return rms_norm_bwd_dx_only_vec_pure_ht4

    PB = tilelang_dynamic("PB", "int32")

    @T.prim_func
    def rms_norm_bwd_dx_dw_vec_pure_ht4(
        X: T.Tensor((N, NG, GV, VEC), x_ts),
        Weight: T.Tensor((NG, GV, VEC), w_ts),
        DY: T.Tensor((N, NG, GV, VEC), dy_ts),
        Rstd: T.Tensor((N, NG), accum),
        DX: T.Tensor((N, NG, GV, VEC), x_ts),
        DWPartials: T.Tensor((PB, NG, GV, VEC), accum),
    ):
        with T.Kernel(PB, NG, threads=PURE_BV) as (bx, g_idx):
            tid = T.get_thread_binding(0)
            v0 = tid
            v1 = PURE_BV + tid
            v2 = 2 * PURE_BV + tid
            v3 = 3 * PURE_BV + tid

            s_red = T.alloc_shared((1, PURE_BV), accum)
            s_w0 = T.alloc_shared((1, 33), accum)
            stat_sh = T.alloc_shared((1,), accum)
            w_sh = T.alloc_shared((4, VEC, PURE_BV + 1), w_ts)
            dw_sh = T.alloc_shared((4, VEC, PURE_BV + 1), accum)

            w_raw = T.alloc_local((VEC,), w_ts)
            xa = T.alloc_local((VEC,), x_ts)
            dya = T.alloc_local((VEC,), dy_ts)
            xb = T.alloc_local((VEC,), x_ts)
            dyb = T.alloc_local((VEC,), dy_ts)
            xc = T.alloc_local((VEC,), x_ts)
            dyc = T.alloc_local((VEC,), dy_ts)
            xd = T.alloc_local((VEC,), x_ts)
            dyd = T.alloc_local((VEC,), dy_ts)
            dx_loc = T.alloc_local((VEC,), x_ts)
            dw_out = T.alloc_local((VEC,), accum)

            r_v = T.alloc_var("int32")
            rstd_v = T.alloc_var(accum)
            dot_v = T.alloc_var(accum)
            wv = T.alloc_var(accum)
            xh = T.alloc_var(accum)
            dyv = T.alloc_var(accum)
            acc_w = T.alloc_var(accum)
            acc0 = T.alloc_var(accum)
            acc1 = T.alloc_var(accum)
            acc2 = T.alloc_var(accum)
            acc3 = T.alloc_var(accum)
            c1_v = T.alloc_var(accum)
            dx_v = T.alloc_var(accum)

            for e in T.unroll(VEC):
                dw_sh[0, e, tid] = 0.0
                dw_sh[1, e, tid] = 0.0
                dw_sh[2, e, tid] = 0.0
                dw_sh[3, e, tid] = 0.0

            for ht_i in T.unroll(3):
                vt = ht_i * PURE_BV + tid
                if W_SPLIT4:
                    for e in T.vectorized(4):
                        w_raw[e] = Weight[g_idx, vt, e]
                    for e in T.vectorized(4):
                        w_raw[4 + e] = Weight[g_idx, vt, 4 + e]
                else:
                    for e in T.vectorized(VEC):
                        w_raw[e] = Weight[g_idx, vt, e]
                for e in T.unroll(VEC):
                    w_sh[ht_i, e, tid] = w_raw[e]

            if v3 < GV:
                if W_SPLIT4:
                    for e in T.vectorized(4):
                        w_raw[e] = Weight[g_idx, v3, e]
                    for e in T.vectorized(4):
                        w_raw[4 + e] = Weight[g_idx, v3, 4 + e]
                else:
                    for e in T.vectorized(VEC):
                        w_raw[e] = Weight[g_idx, v3, e]
                for e in T.unroll(VEC):
                    w_sh[3, e, tid] = w_raw[e]

            base_rows = N // PB
            rem_rows = N % PB
            r_start = bx * base_rows + T.min(bx, rem_rows)
            r_count = base_rows + T.if_then_else(bx < rem_rows, 1, 0)

            for step in T.serial(r_count):
                r_v = r_start + step
                rstd_v = Rstd[r_v, g_idx]

                for e in T.vectorized(VEC):
                    xa[e] = X[r_v, g_idx, v0, e]
                for e in T.vectorized(VEC):
                    xb[e] = X[r_v, g_idx, v1, e]
                for e in T.vectorized(VEC):
                    xc[e] = X[r_v, g_idx, v2, e]
                if DY_SPLIT4:
                    for e in T.vectorized(4):
                        dya[e] = DY[r_v, g_idx, v0, e]
                    for e in T.vectorized(4):
                        dya[4 + e] = DY[r_v, g_idx, v0, 4 + e]
                    for e in T.vectorized(4):
                        dyb[e] = DY[r_v, g_idx, v1, e]
                    for e in T.vectorized(4):
                        dyb[4 + e] = DY[r_v, g_idx, v1, 4 + e]
                    for e in T.vectorized(4):
                        dyc[e] = DY[r_v, g_idx, v2, e]
                    for e in T.vectorized(4):
                        dyc[4 + e] = DY[r_v, g_idx, v2, 4 + e]
                else:
                    for e in T.vectorized(VEC):
                        dya[e] = DY[r_v, g_idx, v0, e]
                    for e in T.vectorized(VEC):
                        dyb[e] = DY[r_v, g_idx, v1, e]
                    for e in T.vectorized(VEC):
                        dyc[e] = DY[r_v, g_idx, v2, e]
                if v3 < GV:
                    for e in T.vectorized(VEC):
                        xd[e] = X[r_v, g_idx, v3, e]
                    if DY_SPLIT4:
                        for e in T.vectorized(4):
                            dyd[e] = DY[r_v, g_idx, v3, e]
                        for e in T.vectorized(4):
                            dyd[4 + e] = DY[r_v, g_idx, v3, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            dyd[e] = DY[r_v, g_idx, v3, e]

                dot_v = 0.0
                for e in T.unroll(VEC):
                    wv = T.Cast(accum, w_sh[0, e, tid])
                    if HAS_OFFSET:
                        wv = wv + offset_f
                    xh = T.Cast(accum, xa[e]) * rstd_v
                    dyv = T.Cast(accum, dya[e])
                    dw_sh[0, e, tid] = dw_sh[0, e, tid] + dyv * xh
                    dot_v = dot_v + (dyv * wv) * xh

                    wv = T.Cast(accum, w_sh[1, e, tid])
                    if HAS_OFFSET:
                        wv = wv + offset_f
                    xh = T.Cast(accum, xb[e]) * rstd_v
                    dyv = T.Cast(accum, dyb[e])
                    dw_sh[1, e, tid] = dw_sh[1, e, tid] + dyv * xh
                    dot_v = dot_v + (dyv * wv) * xh

                    wv = T.Cast(accum, w_sh[2, e, tid])
                    if HAS_OFFSET:
                        wv = wv + offset_f
                    xh = T.Cast(accum, xc[e]) * rstd_v
                    dyv = T.Cast(accum, dyc[e])
                    dw_sh[2, e, tid] = dw_sh[2, e, tid] + dyv * xh
                    dot_v = dot_v + (dyv * wv) * xh

                if v3 < GV:
                    for e in T.unroll(VEC):
                        wv = T.Cast(accum, w_sh[3, e, tid])
                        if HAS_OFFSET:
                            wv = wv + offset_f
                        xh = T.Cast(accum, xd[e]) * rstd_v
                        dyv = T.Cast(accum, dyd[e])
                        dw_sh[3, e, tid] = dw_sh[3, e, tid] + dyv * xh
                        dot_v = dot_v + (dyv * wv) * xh

                s_red[0, tid] = dot_v
                T.sync_threads()

                if tid < 32:
                    acc_w = 0.0
                    for w_i in T.unroll(NUM_WARPS):
                        acc_w = acc_w + s_red[0, w_i * 32 + tid]
                    s_w0[0, tid] = acc_w
                T.sync_threads()

                if tid == 0:
                    acc0 = 0.0
                    acc1 = 0.0
                    acc2 = 0.0
                    acc3 = 0.0
                    for k in T.unroll(8):
                        acc0 = acc0 + s_w0[0, k * 4 + 0]
                        acc1 = acc1 + s_w0[0, k * 4 + 1]
                        acc2 = acc2 + s_w0[0, k * 4 + 2]
                        acc3 = acc3 + s_w0[0, k * 4 + 3]
                    stat_sh[0] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                T.sync_threads()

                c1_v = stat_sh[0]
                for e in T.unroll(VEC):
                    wv = T.Cast(accum, w_sh[0, e, tid])
                    if HAS_OFFSET:
                        wv = wv + offset_f
                    xh = T.Cast(accum, xa[e]) * rstd_v
                    dx_v = rstd_v * (T.Cast(accum, dya[e]) * wv - xh * c1_v)
                    if X_IS_F32:
                        dx_loc[e] = dx_v
                    else:
                        dx_loc[e] = T.Cast(x_ts, dx_v)
                for e in T.vectorized(VEC):
                    DX[r_v, g_idx, v0, e] = dx_loc[e]

                for e in T.unroll(VEC):
                    wv = T.Cast(accum, w_sh[1, e, tid])
                    if HAS_OFFSET:
                        wv = wv + offset_f
                    xh = T.Cast(accum, xb[e]) * rstd_v
                    dx_v = rstd_v * (T.Cast(accum, dyb[e]) * wv - xh * c1_v)
                    if X_IS_F32:
                        dx_loc[e] = dx_v
                    else:
                        dx_loc[e] = T.Cast(x_ts, dx_v)
                for e in T.vectorized(VEC):
                    DX[r_v, g_idx, v1, e] = dx_loc[e]

                for e in T.unroll(VEC):
                    wv = T.Cast(accum, w_sh[2, e, tid])
                    if HAS_OFFSET:
                        wv = wv + offset_f
                    xh = T.Cast(accum, xc[e]) * rstd_v
                    dx_v = rstd_v * (T.Cast(accum, dyc[e]) * wv - xh * c1_v)
                    if X_IS_F32:
                        dx_loc[e] = dx_v
                    else:
                        dx_loc[e] = T.Cast(x_ts, dx_v)
                for e in T.vectorized(VEC):
                    DX[r_v, g_idx, v2, e] = dx_loc[e]

                if v3 < GV:
                    for e in T.unroll(VEC):
                        wv = T.Cast(accum, w_sh[3, e, tid])
                        if HAS_OFFSET:
                            wv = wv + offset_f
                        xh = T.Cast(accum, xd[e]) * rstd_v
                        dx_v = rstd_v * (T.Cast(accum, dyd[e]) * wv - xh * c1_v)
                        if X_IS_F32:
                            dx_loc[e] = dx_v
                        else:
                            dx_loc[e] = T.Cast(x_ts, dx_v)
                    for e in T.vectorized(VEC):
                        DX[r_v, g_idx, v3, e] = dx_loc[e]

            for ht_i in T.unroll(3):
                vt = ht_i * PURE_BV + tid
                for e in T.unroll(VEC):
                    dw_out[e] = dw_sh[ht_i, e, tid]
                if DW_SPLIT4:
                    for e in T.vectorized(4):
                        DWPartials[bx, g_idx, vt, e] = dw_out[e]
                    for e in T.vectorized(4):
                        DWPartials[bx, g_idx, vt, 4 + e] = dw_out[4 + e]
                else:
                    for e in T.vectorized(VEC):
                        DWPartials[bx, g_idx, vt, e] = dw_out[e]
            if v3 < GV:
                for e in T.unroll(VEC):
                    dw_out[e] = dw_sh[3, e, tid]
                if DW_SPLIT4:
                    for e in T.vectorized(4):
                        DWPartials[bx, g_idx, v3, e] = dw_out[e]
                    for e in T.vectorized(4):
                        DWPartials[bx, g_idx, v3, 4 + e] = dw_out[4 + e]
                else:
                    for e in T.vectorized(VEC):
                        DWPartials[bx, g_idx, v3, e] = dw_out[e]

    return rms_norm_bwd_dx_dw_vec_pure_ht4


__all__ = (
    "build_rms_norm_bwd_vec_pure",
    "build_rms_norm_fwd_vec_pure",
    "resolve_pure_vec_row_blocks",
    "resolve_rms_pure_vec_tiling",
)
