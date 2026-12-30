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

"""Blackwell SM100/SM103 pure-``T.vectorized`` register-resident ``rms_norm_gated`` builders.

Eliminates the three primary B300 HBM3e limiters in legacy ``rms_norm_gated``:

1. **Multi-row pure-vec** (``NG == 1``, ``G in {128, 256, 512}`` bf16/fp16 —
   **Kimi-K3, Qwen3.5, Qwen4-MoE, Qwen4-Exp** GDN/KDA output head norm):
   Maps ``WR in {8, 4}`` contiguous rows across ``THREADS in {128, 256}``
   (4-SMSP-balanced) with 1:1 ``(ri, vc)`` thread ownership, 100%
   register-resident ``w_loc`` / ``dw_loc`` (zero ``w_sh`` reads in loop),
   direct L1-cached ``Rstd`` reads (zero ``rstd_sh`` pre-load barriers),
   2-batch row pairing (6 back-to-back ``LDG.E.128`` loads/thread in backward),
   and 2 CTA barriers per ``2 * WR`` rows (6x fewer barriers than legacy
   ``T.reduce_sum`` + ``rstd_sh``).
2. **Group-pack pure-vec** (``NG >= 2``, ``G in {128, 256, 512, 1024}`` bf16/fp16 —
   **Nemotron 3.5** Mamba2 ``D=4096, NG=8, G=512`` & ``D=8192, NG=8, G=1024``):
   Uses **group-inner CUDA grid order ``(NGP, bx)``** (streaming all groups of
   each token contiguously through HBM3e DRAM pages), 1:1 ``(gi, vc)`` thread
   mapping, 100% register-resident ``w_loc`` / ``dw_loc`` with direct
   ``STG.E.128`` epilogue (zero SMEM ``dw`` reduction), 2-row paired loads
   (6 ``LDG.E.128`` in flight/thread), and 2 CTA barriers per 2 rows
   (1.0 barrier/row vs 6.0 barriers/row in legacy ``group_pack``).
3. **Full-group pure-vec** (``128 <= GV <= 768`` non-packed — e.g.
   ``D=2048/2304/2560/2688/3072/4096/5120/6144`` bf16 & ``D=512..3072`` fp32):
   Adopts ``rms_norm`` v4's strictly 4-SMSP-balanced ``BV in {128, 256}``,
   ``HT in {1, 2, 3}``, group-inner ``(NG, bx)`` grid, register-resident
   ``w`` / ``dw``, and 2-barrier warp-strided reductions.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local annotations cleanly. Contains zero ``ast.IfExp``,
    zero ``T.rsqrt``, and zero ``T.sync_threads()`` inside divergent runtime
    branches.
"""

try:
    import tilelang.language as T
except ModuleNotFoundError:  # pragma: no cover - tilelang is optional on CPU/TPU hosts
    T = None

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

_LOG2E = 1.4426950408889634


def resolve_gated_pure_vec_mode(
    dim: int,
    n_groups: int,
    vec: int,
    itemsize: int,
    *,
    threads: int | None = None,
) -> tuple[str, int, int, int]:
    """Select pure-vec mode for ``rms_norm_gated``.

    Returns ``(mode, factor, bv, ht)``:
    - ``("multi_row", wr, threads, 1)`` for ``ng == 1``, 16-bit ``G in {128, 256, 512}``.
    - ``("group_pack", gr, threads, 1)`` for ``ng >= 2``, 16-bit ``G in {128, 256, 512, 1024}``.
    - ``("full_group", 1, bv, ht)`` for ``128 <= gv <= 768`` with ``bv in {128, 256}``, ``ht in {1, 2, 3}``.
    - ``("none", 1, 0, 0)`` otherwise.
    """
    if threads is not None or vec < 2:
        return "none", 1, 0, 0
    d = int(dim)
    ng = int(n_groups)
    g = d // ng
    gv = g // int(vec)

    if int(itemsize) == 2 and int(vec) == 8:
        if ng == 1:
            if g == 128:
                return "multi_row", 8, 128, 1
            if g == 256:
                return "multi_row", 4, 128, 1
            if g == 512:
                return "multi_row", 4, 256, 1
        else:
            if g == 128:
                if (ng % 8) == 0:
                    return "group_pack", 8, 128, 1
                if (ng % 4) == 0:
                    return "group_pack", 4, 64, 1
            elif g == 256 and (ng % 4) == 0:
                return "group_pack", 4, 128, 1
            elif g == 512:
                if (ng % 4) == 0:
                    return "group_pack", 4, 256, 1
                if (ng % 2) == 0:
                    return "group_pack", 2, 128, 1
            elif g == 1024 and (ng % 2) == 0:
                return "group_pack", 2, 256, 1

    if 128 <= gv <= 256:
        bv = 128 if gv <= 128 else 256
        return "full_group", 1, bv, 1
    if 256 < gv <= 384:
        return "full_group", 1, 128, 3
    if 384 < gv <= 512:
        return "full_group", 1, 256, 2
    if 512 < gv <= 768:
        return "full_group", 1, 256, 3
    return "none", 1, 0, 0


def resolve_gated_pure_vec_row_blocks(
    num_rows: int,
    n_groups: int,
    mode: str,
    factor: int,
    bv: int,
    ht: int,
    *,
    norm_before_gate: bool = False,
) -> int:
    """Choose tail-wave-free persistent ``PB`` across 148 B300 SMs for pure-vec gated backward."""
    nr = int(num_rows)
    ng = max(1, int(n_groups))
    pf = max(1, int(factor))
    th = int(bv)
    ht_i = int(ht)

    if mode == "multi_row":
        ctas_per_sm = 8 if th <= 128 else 4
        target_ctas = 148 * ctas_per_sm
        n_blks = (nr + pf - 1) // pf
        return max(1, min(target_ctas, n_blks))

    if mode == "group_pack":
        # 2-row paired GATE_BEFORE_NORM caches sig0+sig1 (~68-74 regs/thr -> 3 CTAs/SM at 256 thr);
        # GATE_AFTER_NORM or smaller thread counts fit 4-8 CTAs/SM cleanly.
        if th >= 256:
            ctas_per_sm = 4 if norm_before_gate else 3
        elif th >= 128:
            ctas_per_sm = 6 if norm_before_gate else 5
        else:
            ctas_per_sm = 8
        ngp = max(1, ng // pf)
        target_ctas = 148 * ctas_per_sm
        max_pb = max(1, (target_ctas + ngp - 1) // ngp)
        return max(1, min(max_pb, nr))

    # full_group
    if ht_i <= 1:
        ctas_per_sm = 6 if th <= 128 else 3
    elif ht_i == 2:
        ctas_per_sm = 2
    else:
        ctas_per_sm = 3 if th <= 128 else 2
    target_ctas = 148 * ctas_per_sm
    max_pb = max(1, min(target_ctas, (target_ctas + ng - 1) // ng))
    return max(1, min(max_pb, nr))


def build_rms_norm_gated_fwd_multi_row_pure(
    *,
    g: int,
    gv: int,
    vec: int,
    wr: int,
    threads: int,
    has_gate: bool,
    use_silu: bool,
    norm_before_gate: bool,
    rms_norm: bool,
    save_stats: bool,
    eps_f: float,
    x_ts: str,
    g_ts: str,
    w_ts: str,
):
    """Build 128-bit pure-``T.vectorized`` multi-row ``RMSNormGated`` forward ``@T.prim_func``."""
    accum = "float32"
    G_f = float(g)
    GV = int(gv)
    VEC = int(vec)
    WR = int(wr)
    THREADS = int(threads)
    Q_STEPS = GV // 4
    HAS_GATE = bool(has_gate)
    USE_SILU = bool(use_silu)
    GATE_BEFORE_NORM = HAS_GATE and (not bool(norm_before_gate))
    GATE_AFTER_NORM = HAS_GATE and bool(norm_before_gate)
    RMS_NORM = bool(rms_norm)
    SAVE_STATS = bool(save_stats)
    SAVE_MEAN = SAVE_STATS and (not RMS_NORM)
    W_SPLIT4 = (VEC == 8) and (w_ts == accum)
    G_SPLIT4 = (VEC == 8) and (g_ts == accum)

    N = tilelang_dynamic("N", "int32")
    GATE_N = N if HAS_GATE else 1
    GATE_GV = GV if HAS_GATE else 1
    GATE_VEC = VEC if HAS_GATE else 1
    RSTD_N = N if SAVE_STATS else 1
    MEAN_N = N if SAVE_MEAN else 1

    @T.prim_func
    def rms_norm_gated_fwd_multi_row_pure(
        X: T.Tensor((N, 1, GV, VEC), x_ts),
        Gate: T.Tensor((GATE_N, 1, GATE_GV, GATE_VEC), g_ts),
        Weight: T.Tensor((1, GV, VEC), w_ts),
        Out: T.Tensor((N, 1, GV, VEC), x_ts),
        Rstd: T.Tensor((RSTD_N, 1), accum),
        Mean: T.Tensor((MEAN_N, 1), accum),
    ):
        with T.Kernel(T.ceildiv(N, WR * 4), threads=THREADS) as bx:
            tid = T.get_thread_binding(0)
            ri = tid // GV
            vc = tid - ri * GV

            s_red = T.alloc_shared((2, THREADS), accum)
            stat_sh = T.alloc_shared((2, WR), accum)
            if not RMS_NORM:
                mean_sh = T.alloc_shared((2, WR), accum)

            w_loc = T.alloc_local((VEC,), w_ts)
            x0 = T.alloc_local((VEC,), x_ts)
            x1 = T.alloc_local((VEC,), x_ts)
            if HAS_GATE:
                g0 = T.alloc_local((VEC,), g_ts)
                g1 = T.alloc_local((VEC,), g_ts)
            else:
                _g_ref = T.alloc_local((1,), g_ts)
                _g_ref[0] = Gate[0, 0, 0, 0]
            if GATE_BEFORE_NORM:
                u0 = T.alloc_local((VEC,), accum)
                u1 = T.alloc_local((VEC,), accum)
            out_loc = T.alloc_local((VEC,), x_ts)

            r_base = T.alloc_var("int32")
            r0 = T.alloc_var("int32")
            r1 = T.alloc_var("int32")
            sr0 = T.alloc_var("int32")
            sr1 = T.alloc_var("int32")
            s0 = T.alloc_var(accum)
            s1 = T.alloc_var(accum)
            xv = T.alloc_var(accum)
            gv_v = T.alloc_var(accum)
            sig_v = T.alloc_var(accum)
            uv = T.alloc_var(accum)
            acc0 = T.alloc_var(accum)
            acc1 = T.alloc_var(accum)
            acc2 = T.alloc_var(accum)
            acc3 = T.alloc_var(accum)
            inv_t = T.alloc_var(accum)
            mean_t = T.alloc_var(accum)
            inv0 = T.alloc_var(accum)
            inv1 = T.alloc_var(accum)
            m0 = T.alloc_var(accum)
            m1 = T.alloc_var(accum)
            raw_v = T.alloc_var(accum)
            val_b = T.alloc_var(accum)
            val_o = T.alloc_var(accum)

            if not SAVE_STATS:
                if (bx == 0) & (tid == 0):
                    Rstd[0, 0] = 0.0
            if not SAVE_MEAN:
                if (bx == 0) & (tid == 0):
                    Mean[0, 0] = 0.0

            if W_SPLIT4:
                for e in T.vectorized(4):
                    w_loc[e] = Weight[0, vc, e]
                for e in T.vectorized(4):
                    w_loc[4 + e] = Weight[0, vc, 4 + e]
            else:
                for e in T.vectorized(VEC):
                    w_loc[e] = Weight[0, vc, e]

            for b_it in T.serial(2):
                r_base = bx * (4 * WR) + b_it * (2 * WR)
                r0 = r_base + ri
                r1 = r_base + WR + ri
                sr0 = T.min(r0, N - 1)
                sr1 = T.min(r1, N - 1)

                # Back-to-back 128-bit LDG.E.128 across paired row batches.
                for e in T.vectorized(VEC):
                    x0[e] = X[sr0, 0, vc, e]
                for e in T.vectorized(VEC):
                    x1[e] = X[sr1, 0, vc, e]
                if HAS_GATE:
                    if G_SPLIT4:
                        for e in T.vectorized(4):
                            g0[e] = Gate[sr0, 0, vc, e]
                        for e in T.vectorized(4):
                            g0[4 + e] = Gate[sr0, 0, vc, 4 + e]
                        for e in T.vectorized(4):
                            g1[e] = Gate[sr1, 0, vc, e]
                        for e in T.vectorized(4):
                            g1[4 + e] = Gate[sr1, 0, vc, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            g0[e] = Gate[sr0, 0, vc, e]
                        for e in T.vectorized(VEC):
                            g1[e] = Gate[sr1, 0, vc, e]

                s0 = 0.0
                s1 = 0.0
                if GATE_BEFORE_NORM:
                    for e in T.unroll(VEC):
                        xv = T.Cast(accum, x0[e])
                        gv_v = T.Cast(accum, g0[e])
                        sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                        if USE_SILU:
                            uv = xv * (gv_v * sig_v)
                        else:
                            uv = xv * sig_v
                        u0[e] = uv
                        if RMS_NORM:
                            s0 = s0 + uv * uv
                        else:
                            s0 = s0 + uv

                        xv = T.Cast(accum, x1[e])
                        gv_v = T.Cast(accum, g1[e])
                        sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                        if USE_SILU:
                            uv = xv * (gv_v * sig_v)
                        else:
                            uv = xv * sig_v
                        u1[e] = uv
                        if RMS_NORM:
                            s1 = s1 + uv * uv
                        else:
                            s1 = s1 + uv
                else:
                    for e in T.unroll(VEC):
                        xv = T.Cast(accum, x0[e])
                        if RMS_NORM:
                            s0 = s0 + xv * xv
                        else:
                            s0 = s0 + xv
                        xv = T.Cast(accum, x1[e])
                        if RMS_NORM:
                            s1 = s1 + xv * xv
                        else:
                            s1 = s1 + xv

                s_red[0, tid] = s0
                s_red[1, tid] = s1
                T.sync_threads()

                if tid < 2 * WR:
                    b_id = tid // WR
                    r_id = tid - b_id * WR
                    off = r_id * GV
                    acc0 = 0.0
                    acc1 = 0.0
                    acc2 = 0.0
                    acc3 = 0.0
                    for k in T.unroll(Q_STEPS):
                        acc0 = acc0 + s_red[b_id, off + k * 4 + 0]
                        acc1 = acc1 + s_red[b_id, off + k * 4 + 1]
                        acc2 = acc2 + s_red[b_id, off + k * 4 + 2]
                        acc3 = acc3 + s_red[b_id, off + k * 4 + 3]
                    if RMS_NORM:
                        inv_t = 1.0 / T.sqrt(((acc0 + acc1) + (acc2 + acc3)) / G_f + eps_f)
                        stat_sh[b_id, r_id] = inv_t
                        if SAVE_STATS:
                            if (r_base + tid) < N:
                                Rstd[r_base + tid, 0] = inv_t
                    else:
                        mean_t = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                        mean_sh[b_id, r_id] = mean_t
                        if SAVE_MEAN:
                            if (r_base + tid) < N:
                                Mean[r_base + tid, 0] = mean_t
                T.sync_threads()

                if not RMS_NORM:
                    m0 = mean_sh[0, ri]
                    m1 = mean_sh[1, ri]
                    s0 = 0.0
                    s1 = 0.0
                    for e in T.unroll(VEC):
                        if GATE_BEFORE_NORM:
                            raw_v = u0[e] - m0
                        else:
                            raw_v = T.Cast(accum, x0[e]) - m0
                        s0 = s0 + raw_v * raw_v
                        if GATE_BEFORE_NORM:
                            raw_v = u1[e] - m1
                        else:
                            raw_v = T.Cast(accum, x1[e]) - m1
                        s1 = s1 + raw_v * raw_v
                    s_red[0, tid] = s0
                    s_red[1, tid] = s1
                    T.sync_threads()

                    if tid < 2 * WR:
                        b_id = tid // WR
                        r_id = tid - b_id * WR
                        off = r_id * GV
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(Q_STEPS):
                            acc0 = acc0 + s_red[b_id, off + k * 4 + 0]
                            acc1 = acc1 + s_red[b_id, off + k * 4 + 1]
                            acc2 = acc2 + s_red[b_id, off + k * 4 + 2]
                            acc3 = acc3 + s_red[b_id, off + k * 4 + 3]
                        inv_t = 1.0 / T.sqrt(((acc0 + acc1) + (acc2 + acc3)) / G_f + eps_f)
                        stat_sh[b_id, r_id] = inv_t
                        if SAVE_STATS:
                            if (r_base + tid) < N:
                                Rstd[r_base + tid, 0] = inv_t
                    T.sync_threads()

                inv0 = stat_sh[0, ri]
                inv1 = stat_sh[1, ri]
                if not RMS_NORM:
                    m0 = mean_sh[0, ri]
                    m1 = mean_sh[1, ri]

                if r0 < N:
                    for e in T.unroll(VEC):
                        if GATE_BEFORE_NORM:
                            raw_v = u0[e]
                        else:
                            raw_v = T.Cast(accum, x0[e])
                        if not RMS_NORM:
                            raw_v = raw_v - m0
                        val_b = T.Cast(accum, w_loc[e]) * (raw_v * inv0)
                        if GATE_AFTER_NORM:
                            gv_v = T.Cast(accum, g0[e])
                            sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                            if USE_SILU:
                                val_o = val_b * (gv_v * sig_v)
                            else:
                                val_o = val_b * sig_v
                        else:
                            val_o = val_b
                        out_loc[e] = T.Cast(x_ts, val_o)
                    for e in T.vectorized(VEC):
                        Out[r0, 0, vc, e] = out_loc[e]

                if r1 < N:
                    for e in T.unroll(VEC):
                        if GATE_BEFORE_NORM:
                            raw_v = u1[e]
                        else:
                            raw_v = T.Cast(accum, x1[e])
                        if not RMS_NORM:
                            raw_v = raw_v - m1
                        val_b = T.Cast(accum, w_loc[e]) * (raw_v * inv1)
                        if GATE_AFTER_NORM:
                            gv_v = T.Cast(accum, g1[e])
                            sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                            if USE_SILU:
                                val_o = val_b * (gv_v * sig_v)
                            else:
                                val_o = val_b * sig_v
                        else:
                            val_o = val_b
                        out_loc[e] = T.Cast(x_ts, val_o)
                    for e in T.vectorized(VEC):
                        Out[r1, 0, vc, e] = out_loc[e]

    return rms_norm_gated_fwd_multi_row_pure


def build_rms_norm_gated_bwd_multi_row_pure(
    *,
    g: int,
    gv: int,
    vec: int,
    wr: int,
    threads: int,
    has_gate: bool,
    use_silu: bool,
    norm_before_gate: bool,
    rms_norm: bool,
    x_ts: str,
    g_ts: str,
    w_ts: str,
    dy_ts: str,
):
    """Build 128-bit pure-``T.vectorized`` multi-row ``RMSNormGated`` Stage-1 backward ``@T.prim_func``."""
    accum = "float32"
    G_f = float(g)
    GV = int(gv)
    VEC = int(vec)
    WR = int(wr)
    THREADS = int(threads)
    Q_STEPS = GV // 4
    HAS_GATE = bool(has_gate)
    USE_SILU = bool(use_silu)
    GATE_BEFORE_NORM = HAS_GATE and (not bool(norm_before_gate))
    GATE_AFTER_NORM = HAS_GATE and bool(norm_before_gate)
    RMS_NORM = bool(rms_norm)
    G_IS_F32 = g_ts == accum
    W_SPLIT4 = (VEC == 8) and (w_ts == accum)
    G_SPLIT4 = (VEC == 8) and (g_ts == accum)
    DY_SPLIT4 = (VEC == 8) and (dy_ts == accum)
    DW_SPLIT4 = VEC == 8

    N = tilelang_dynamic("N", "int32")
    PB = tilelang_dynamic("PB", "int32")
    GATE_N = N if HAS_GATE else 1
    GATE_GV = GV if HAS_GATE else 1
    GATE_VEC = VEC if HAS_GATE else 1
    MEAN_N = 1 if RMS_NORM else N

    @T.prim_func
    def rms_norm_gated_bwd_multi_row_pure(
        X: T.Tensor((N, 1, GV, VEC), x_ts),
        Gate: T.Tensor((GATE_N, 1, GATE_GV, GATE_VEC), g_ts),
        Weight: T.Tensor((1, GV, VEC), w_ts),
        DY: T.Tensor((N, 1, GV, VEC), dy_ts),
        Rstd: T.Tensor((N, 1), accum),
        Mean: T.Tensor((MEAN_N, 1), accum),
        DX: T.Tensor((N, 1, GV, VEC), x_ts),
        DGate: T.Tensor((GATE_N, 1, GATE_GV, GATE_VEC), g_ts),
        DWPartials: T.Tensor((PB, 1, GV, VEC), accum),
    ):
        with T.Kernel(PB, threads=THREADS) as bx:
            tid = T.get_thread_binding(0)
            ri = tid // GV
            vc = tid - ri * GV

            s_red = T.alloc_shared((2, THREADS), accum)
            c1_sh = T.alloc_shared((2, WR), accum)
            if not RMS_NORM:
                s_red0 = T.alloc_shared((2, THREADS), accum)
                c0_sh = T.alloc_shared((2, WR), accum)
            dw_sh = T.alloc_shared((WR, GV, VEC), accum)

            w_loc = T.alloc_local((VEC,), w_ts)
            dw_loc = T.alloc_local((VEC,), accum)
            x0 = T.alloc_local((VEC,), x_ts)
            x1 = T.alloc_local((VEC,), x_ts)
            dy0 = T.alloc_local((VEC,), dy_ts)
            dy1 = T.alloc_local((VEC,), dy_ts)
            dx_loc = T.alloc_local((VEC,), x_ts)
            if HAS_GATE:
                g0 = T.alloc_local((VEC,), g_ts)
                g1 = T.alloc_local((VEC,), g_ts)
                dg_loc = T.alloc_local((VEC,), g_ts)
            else:
                _g_ref = T.alloc_local((1,), g_ts)
                _g_ref[0] = Gate[0, 0, 0, 0]
                if (bx == 0) & (tid == 0):
                    DGate[0, 0, 0, 0] = _g_ref[0]
            if GATE_BEFORE_NORM:
                sig0 = T.alloc_local((VEC,), accum)
                sig1 = T.alloc_local((VEC,), accum)
            elif GATE_AFTER_NORM:
                dz0 = T.alloc_local((VEC,), accum)
                dz1 = T.alloc_local((VEC,), accum)
            if RMS_NORM:
                _m_ref = T.alloc_local((1,), accum)
                _m_ref[0] = Mean[0, 0]

            r_base = T.alloc_var("int32")
            r0 = T.alloc_var("int32")
            r1 = T.alloc_var("int32")
            sr0 = T.alloc_var("int32")
            sr1 = T.alloc_var("int32")
            rstd0 = T.alloc_var(accum)
            rstd1 = T.alloc_var(accum)
            mean0 = T.alloc_var(accum)
            mean1 = T.alloc_var(accum)
            dot0 = T.alloc_var(accum)
            dot1 = T.alloc_var(accum)
            sum0_0 = T.alloc_var(accum)
            sum0_1 = T.alloc_var(accum)
            xv = T.alloc_var(accum)
            gv_v = T.alloc_var(accum)
            dyv = T.alloc_var(accum)
            wv = T.alloc_var(accum)
            sig_v = T.alloc_var(accum)
            g_act = T.alloc_var(accum)
            g_prime = T.alloc_var(accum)
            xh = T.alloc_var(accum)
            dz_v = T.alloc_var(accum)
            d_xhat = T.alloc_var(accum)
            dg_v = T.alloc_var(accum)
            du_v = T.alloc_var(accum)
            dx_v = T.alloc_var(accum)
            c1_0 = T.alloc_var(accum)
            c1_1 = T.alloc_var(accum)
            c0_0 = T.alloc_var(accum)
            c0_1 = T.alloc_var(accum)
            acc0 = T.alloc_var(accum)
            acc1 = T.alloc_var(accum)
            acc2 = T.alloc_var(accum)
            acc3 = T.alloc_var(accum)

            for e in T.unroll(VEC):
                dw_loc[e] = 0.0
            if W_SPLIT4:
                for e in T.vectorized(4):
                    w_loc[e] = Weight[0, vc, e]
                for e in T.vectorized(4):
                    w_loc[4 + e] = Weight[0, vc, 4 + e]
            else:
                for e in T.vectorized(VEC):
                    w_loc[e] = Weight[0, vc, e]

            n_blks = T.ceildiv(N, WR)
            base_blks = n_blks // PB
            rem_blks = n_blks % PB
            blk_start = bx * base_blks + T.min(bx, rem_blks)
            blk_count = base_blks + T.if_then_else(bx < rem_blks, 1, 0)
            pair_count = blk_count // 2
            has_tail = blk_count - pair_count * 2

            for step in T.serial(pair_count):
                r_base = (blk_start + step * 2) * WR
                r0 = r_base + ri
                r1 = r_base + WR + ri
                sr0 = T.min(r0, N - 1)
                sr1 = T.min(r1, N - 1)

                rstd0 = Rstd[sr0, 0]
                rstd1 = Rstd[sr1, 0]
                mean0 = 0.0
                mean1 = 0.0
                if not RMS_NORM:
                    mean0 = Mean[sr0, 0]
                    mean1 = Mean[sr1, 0]

                # Issue 6 back-to-back 128-bit LDG.E.128 loads in flight.
                for e in T.vectorized(VEC):
                    x0[e] = X[sr0, 0, vc, e]
                for e in T.vectorized(VEC):
                    x1[e] = X[sr1, 0, vc, e]
                if HAS_GATE:
                    if G_SPLIT4:
                        for e in T.vectorized(4):
                            g0[e] = Gate[sr0, 0, vc, e]
                        for e in T.vectorized(4):
                            g0[4 + e] = Gate[sr0, 0, vc, 4 + e]
                        for e in T.vectorized(4):
                            g1[e] = Gate[sr1, 0, vc, e]
                        for e in T.vectorized(4):
                            g1[4 + e] = Gate[sr1, 0, vc, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            g0[e] = Gate[sr0, 0, vc, e]
                        for e in T.vectorized(VEC):
                            g1[e] = Gate[sr1, 0, vc, e]
                if DY_SPLIT4:
                    for e in T.vectorized(4):
                        dy0[e] = DY[sr0, 0, vc, e]
                    for e in T.vectorized(4):
                        dy0[4 + e] = DY[sr0, 0, vc, 4 + e]
                    for e in T.vectorized(4):
                        dy1[e] = DY[sr1, 0, vc, e]
                    for e in T.vectorized(4):
                        dy1[4 + e] = DY[sr1, 0, vc, 4 + e]
                else:
                    for e in T.vectorized(VEC):
                        dy0[e] = DY[sr0, 0, vc, e]
                    for e in T.vectorized(VEC):
                        dy1[e] = DY[sr1, 0, vc, e]

                dot0 = 0.0
                dot1 = 0.0
                sum0_0 = 0.0
                sum0_1 = 0.0

                if GATE_BEFORE_NORM:
                    if r0 < N:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x0[e])
                            gv_v = T.Cast(accum, g0[e])
                            dyv = T.Cast(accum, dy0[e])
                            wv = T.Cast(accum, w_loc[e])
                            sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                            sig0[e] = sig_v
                            if USE_SILU:
                                g_act = gv_v * sig_v
                            else:
                                g_act = sig_v
                            if RMS_NORM:
                                xh = (xv * g_act) * rstd0
                            else:
                                xh = (xv * g_act - mean0) * rstd0
                            dw_loc[e] = dw_loc[e] + dyv * xh
                            d_xhat = dyv * wv
                            dot0 = dot0 + d_xhat * xh
                            if not RMS_NORM:
                                sum0_0 = sum0_0 + d_xhat
                    if r1 < N:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x1[e])
                            gv_v = T.Cast(accum, g1[e])
                            dyv = T.Cast(accum, dy1[e])
                            wv = T.Cast(accum, w_loc[e])
                            sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                            sig1[e] = sig_v
                            if USE_SILU:
                                g_act = gv_v * sig_v
                            else:
                                g_act = sig_v
                            if RMS_NORM:
                                xh = (xv * g_act) * rstd1
                            else:
                                xh = (xv * g_act - mean1) * rstd1
                            dw_loc[e] = dw_loc[e] + dyv * xh
                            d_xhat = dyv * wv
                            dot1 = dot1 + d_xhat * xh
                            if not RMS_NORM:
                                sum0_1 = sum0_1 + d_xhat
                elif GATE_AFTER_NORM:
                    if r0 < N:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x0[e])
                            gv_v = T.Cast(accum, g0[e])
                            dyv = T.Cast(accum, dy0[e])
                            wv = T.Cast(accum, w_loc[e])
                            if RMS_NORM:
                                xh = xv * rstd0
                            else:
                                xh = (xv - mean0) * rstd0
                            sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                            if USE_SILU:
                                g_act = gv_v * sig_v
                                g_prime = sig_v * (1.0 + gv_v * (1.0 - sig_v))
                            else:
                                g_act = sig_v
                                g_prime = sig_v * (1.0 - sig_v)
                            dg_v = dyv * (wv * xh) * g_prime
                            if G_IS_F32:
                                dg_loc[e] = dg_v
                            else:
                                dg_loc[e] = T.Cast(g_ts, dg_v)
                            dz_v = dyv * g_act
                            dz0[e] = dz_v
                            dw_loc[e] = dw_loc[e] + dz_v * xh
                            d_xhat = dz_v * wv
                            dot0 = dot0 + d_xhat * xh
                            if not RMS_NORM:
                                sum0_0 = sum0_0 + d_xhat
                        if G_SPLIT4:
                            for e in T.vectorized(4):
                                DGate[r0, 0, vc, e] = dg_loc[e]
                            for e in T.vectorized(4):
                                DGate[r0, 0, vc, 4 + e] = dg_loc[4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                DGate[r0, 0, vc, e] = dg_loc[e]
                    if r1 < N:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x1[e])
                            gv_v = T.Cast(accum, g1[e])
                            dyv = T.Cast(accum, dy1[e])
                            wv = T.Cast(accum, w_loc[e])
                            if RMS_NORM:
                                xh = xv * rstd1
                            else:
                                xh = (xv - mean1) * rstd1
                            sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                            if USE_SILU:
                                g_act = gv_v * sig_v
                                g_prime = sig_v * (1.0 + gv_v * (1.0 - sig_v))
                            else:
                                g_act = sig_v
                                g_prime = sig_v * (1.0 - sig_v)
                            dg_v = dyv * (wv * xh) * g_prime
                            if G_IS_F32:
                                dg_loc[e] = dg_v
                            else:
                                dg_loc[e] = T.Cast(g_ts, dg_v)
                            dz_v = dyv * g_act
                            dz1[e] = dz_v
                            dw_loc[e] = dw_loc[e] + dz_v * xh
                            d_xhat = dz_v * wv
                            dot1 = dot1 + d_xhat * xh
                            if not RMS_NORM:
                                sum0_1 = sum0_1 + d_xhat
                        if G_SPLIT4:
                            for e in T.vectorized(4):
                                DGate[r1, 0, vc, e] = dg_loc[e]
                            for e in T.vectorized(4):
                                DGate[r1, 0, vc, 4 + e] = dg_loc[4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                DGate[r1, 0, vc, e] = dg_loc[e]
                else:
                    if r0 < N:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x0[e])
                            dyv = T.Cast(accum, dy0[e])
                            wv = T.Cast(accum, w_loc[e])
                            if RMS_NORM:
                                xh = xv * rstd0
                            else:
                                xh = (xv - mean0) * rstd0
                            dw_loc[e] = dw_loc[e] + dyv * xh
                            d_xhat = dyv * wv
                            dot0 = dot0 + d_xhat * xh
                            if not RMS_NORM:
                                sum0_0 = sum0_0 + d_xhat
                    if r1 < N:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x1[e])
                            dyv = T.Cast(accum, dy1[e])
                            wv = T.Cast(accum, w_loc[e])
                            if RMS_NORM:
                                xh = xv * rstd1
                            else:
                                xh = (xv - mean1) * rstd1
                            dw_loc[e] = dw_loc[e] + dyv * xh
                            d_xhat = dyv * wv
                            dot1 = dot1 + d_xhat * xh
                            if not RMS_NORM:
                                sum0_1 = sum0_1 + d_xhat

                s_red[0, tid] = dot0
                s_red[1, tid] = dot1
                if not RMS_NORM:
                    s_red0[0, tid] = sum0_0
                    s_red0[1, tid] = sum0_1
                T.sync_threads()

                if tid < 2 * WR:
                    b_id = tid // WR
                    r_id = tid - b_id * WR
                    off = r_id * GV
                    acc0 = 0.0
                    acc1 = 0.0
                    acc2 = 0.0
                    acc3 = 0.0
                    for k in T.unroll(Q_STEPS):
                        acc0 = acc0 + s_red[b_id, off + k * 4 + 0]
                        acc1 = acc1 + s_red[b_id, off + k * 4 + 1]
                        acc2 = acc2 + s_red[b_id, off + k * 4 + 2]
                        acc3 = acc3 + s_red[b_id, off + k * 4 + 3]
                    c1_sh[b_id, r_id] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                    if not RMS_NORM:
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(Q_STEPS):
                            acc0 = acc0 + s_red0[b_id, off + k * 4 + 0]
                            acc1 = acc1 + s_red0[b_id, off + k * 4 + 1]
                            acc2 = acc2 + s_red0[b_id, off + k * 4 + 2]
                            acc3 = acc3 + s_red0[b_id, off + k * 4 + 3]
                        c0_sh[b_id, r_id] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                T.sync_threads()

                c1_0 = c1_sh[0, ri]
                c1_1 = c1_sh[1, ri]
                c0_0 = 0.0
                c0_1 = 0.0
                if not RMS_NORM:
                    c0_0 = c0_sh[0, ri]
                    c0_1 = c0_sh[1, ri]

                if r0 < N:
                    for e in T.unroll(VEC):
                        xv = T.Cast(accum, x0[e])
                        wv = T.Cast(accum, w_loc[e])
                        if GATE_BEFORE_NORM:
                            gv_v = T.Cast(accum, g0[e])
                            dyv = T.Cast(accum, dy0[e])
                            sig_v = sig0[e]
                            if USE_SILU:
                                g_act = gv_v * sig_v
                                g_prime = sig_v * (1.0 + gv_v * (1.0 - sig_v))
                            else:
                                g_act = sig_v
                                g_prime = sig_v * (1.0 - sig_v)
                            if RMS_NORM:
                                xh = (xv * g_act) * rstd0
                                du_v = rstd0 * (dyv * wv - xh * c1_0)
                            else:
                                xh = (xv * g_act - mean0) * rstd0
                                du_v = rstd0 * (dyv * wv - c0_0 - xh * c1_0)
                            dx_v = du_v * g_act
                            dg_v = du_v * xv * g_prime
                            if G_IS_F32:
                                dg_loc[e] = dg_v
                            else:
                                dg_loc[e] = T.Cast(g_ts, dg_v)
                        else:
                            if RMS_NORM:
                                xh = xv * rstd0
                            else:
                                xh = (xv - mean0) * rstd0
                            if GATE_AFTER_NORM:
                                dz_v = dz0[e]
                            else:
                                dz_v = T.Cast(accum, dy0[e])
                            if RMS_NORM:
                                dx_v = rstd0 * (dz_v * wv - xh * c1_0)
                            else:
                                dx_v = rstd0 * (dz_v * wv - c0_0 - xh * c1_0)
                        dx_loc[e] = T.Cast(x_ts, dx_v)
                    for e in T.vectorized(VEC):
                        DX[r0, 0, vc, e] = dx_loc[e]
                    if GATE_BEFORE_NORM:
                        if G_SPLIT4:
                            for e in T.vectorized(4):
                                DGate[r0, 0, vc, e] = dg_loc[e]
                            for e in T.vectorized(4):
                                DGate[r0, 0, vc, 4 + e] = dg_loc[4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                DGate[r0, 0, vc, e] = dg_loc[e]

                if r1 < N:
                    for e in T.unroll(VEC):
                        xv = T.Cast(accum, x1[e])
                        wv = T.Cast(accum, w_loc[e])
                        if GATE_BEFORE_NORM:
                            gv_v = T.Cast(accum, g1[e])
                            dyv = T.Cast(accum, dy1[e])
                            sig_v = sig1[e]
                            if USE_SILU:
                                g_act = gv_v * sig_v
                                g_prime = sig_v * (1.0 + gv_v * (1.0 - sig_v))
                            else:
                                g_act = sig_v
                                g_prime = sig_v * (1.0 - sig_v)
                            if RMS_NORM:
                                xh = (xv * g_act) * rstd1
                                du_v = rstd1 * (dyv * wv - xh * c1_1)
                            else:
                                xh = (xv * g_act - mean1) * rstd1
                                du_v = rstd1 * (dyv * wv - c0_1 - xh * c1_1)
                            dx_v = du_v * g_act
                            dg_v = du_v * xv * g_prime
                            if G_IS_F32:
                                dg_loc[e] = dg_v
                            else:
                                dg_loc[e] = T.Cast(g_ts, dg_v)
                        else:
                            if RMS_NORM:
                                xh = xv * rstd1
                            else:
                                xh = (xv - mean1) * rstd1
                            if GATE_AFTER_NORM:
                                dz_v = dz1[e]
                            else:
                                dz_v = T.Cast(accum, dy1[e])
                            if RMS_NORM:
                                dx_v = rstd1 * (dz_v * wv - xh * c1_1)
                            else:
                                dx_v = rstd1 * (dz_v * wv - c0_1 - xh * c1_1)
                        dx_loc[e] = T.Cast(x_ts, dx_v)
                    for e in T.vectorized(VEC):
                        DX[r1, 0, vc, e] = dx_loc[e]
                    if GATE_BEFORE_NORM:
                        if G_SPLIT4:
                            for e in T.vectorized(4):
                                DGate[r1, 0, vc, e] = dg_loc[e]
                            for e in T.vectorized(4):
                                DGate[r1, 0, vc, 4 + e] = dg_loc[4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                DGate[r1, 0, vc, e] = dg_loc[e]

            # CTA-uniform tail block when blk_count is odd.
            for _t in T.serial(has_tail):
                r_base = (blk_start + pair_count * 2) * WR
                r0 = r_base + ri
                sr0 = T.min(r0, N - 1)
                rstd0 = Rstd[sr0, 0]
                mean0 = 0.0
                if not RMS_NORM:
                    mean0 = Mean[sr0, 0]

                for e in T.vectorized(VEC):
                    x0[e] = X[sr0, 0, vc, e]
                if HAS_GATE:
                    if G_SPLIT4:
                        for e in T.vectorized(4):
                            g0[e] = Gate[sr0, 0, vc, e]
                        for e in T.vectorized(4):
                            g0[4 + e] = Gate[sr0, 0, vc, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            g0[e] = Gate[sr0, 0, vc, e]
                if DY_SPLIT4:
                    for e in T.vectorized(4):
                        dy0[e] = DY[sr0, 0, vc, e]
                    for e in T.vectorized(4):
                        dy0[4 + e] = DY[sr0, 0, vc, 4 + e]
                else:
                    for e in T.vectorized(VEC):
                        dy0[e] = DY[sr0, 0, vc, e]

                dot0 = 0.0
                sum0_0 = 0.0
                if r0 < N:
                    if GATE_BEFORE_NORM:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x0[e])
                            gv_v = T.Cast(accum, g0[e])
                            dyv = T.Cast(accum, dy0[e])
                            wv = T.Cast(accum, w_loc[e])
                            sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                            sig0[e] = sig_v
                            if USE_SILU:
                                g_act = gv_v * sig_v
                            else:
                                g_act = sig_v
                            if RMS_NORM:
                                xh = (xv * g_act) * rstd0
                            else:
                                xh = (xv * g_act - mean0) * rstd0
                            dw_loc[e] = dw_loc[e] + dyv * xh
                            d_xhat = dyv * wv
                            dot0 = dot0 + d_xhat * xh
                            if not RMS_NORM:
                                sum0_0 = sum0_0 + d_xhat
                    elif GATE_AFTER_NORM:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x0[e])
                            gv_v = T.Cast(accum, g0[e])
                            dyv = T.Cast(accum, dy0[e])
                            wv = T.Cast(accum, w_loc[e])
                            if RMS_NORM:
                                xh = xv * rstd0
                            else:
                                xh = (xv - mean0) * rstd0
                            sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                            if USE_SILU:
                                g_act = gv_v * sig_v
                                g_prime = sig_v * (1.0 + gv_v * (1.0 - sig_v))
                            else:
                                g_act = sig_v
                                g_prime = sig_v * (1.0 - sig_v)
                            dg_v = dyv * (wv * xh) * g_prime
                            if G_IS_F32:
                                dg_loc[e] = dg_v
                            else:
                                dg_loc[e] = T.Cast(g_ts, dg_v)
                            dz_v = dyv * g_act
                            dz0[e] = dz_v
                            dw_loc[e] = dw_loc[e] + dz_v * xh
                            d_xhat = dz_v * wv
                            dot0 = dot0 + d_xhat * xh
                            if not RMS_NORM:
                                sum0_0 = sum0_0 + d_xhat
                        if G_SPLIT4:
                            for e in T.vectorized(4):
                                DGate[r0, 0, vc, e] = dg_loc[e]
                            for e in T.vectorized(4):
                                DGate[r0, 0, vc, 4 + e] = dg_loc[4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                DGate[r0, 0, vc, e] = dg_loc[e]
                    else:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x0[e])
                            dyv = T.Cast(accum, dy0[e])
                            wv = T.Cast(accum, w_loc[e])
                            if RMS_NORM:
                                xh = xv * rstd0
                            else:
                                xh = (xv - mean0) * rstd0
                            dw_loc[e] = dw_loc[e] + dyv * xh
                            d_xhat = dyv * wv
                            dot0 = dot0 + d_xhat * xh
                            if not RMS_NORM:
                                sum0_0 = sum0_0 + d_xhat

                s_red[0, tid] = dot0
                if not RMS_NORM:
                    s_red0[0, tid] = sum0_0
                T.sync_threads()

                if tid < WR:
                    off = tid * GV
                    acc0 = 0.0
                    acc1 = 0.0
                    acc2 = 0.0
                    acc3 = 0.0
                    for k in T.unroll(Q_STEPS):
                        acc0 = acc0 + s_red[0, off + k * 4 + 0]
                        acc1 = acc1 + s_red[0, off + k * 4 + 1]
                        acc2 = acc2 + s_red[0, off + k * 4 + 2]
                        acc3 = acc3 + s_red[0, off + k * 4 + 3]
                    c1_sh[0, tid] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                    if not RMS_NORM:
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(Q_STEPS):
                            acc0 = acc0 + s_red0[0, off + k * 4 + 0]
                            acc1 = acc1 + s_red0[0, off + k * 4 + 1]
                            acc2 = acc2 + s_red0[0, off + k * 4 + 2]
                            acc3 = acc3 + s_red0[0, off + k * 4 + 3]
                        c0_sh[0, tid] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                T.sync_threads()

                c1_0 = c1_sh[0, ri]
                c0_0 = 0.0
                if not RMS_NORM:
                    c0_0 = c0_sh[0, ri]

                if r0 < N:
                    for e in T.unroll(VEC):
                        xv = T.Cast(accum, x0[e])
                        wv = T.Cast(accum, w_loc[e])
                        if GATE_BEFORE_NORM:
                            gv_v = T.Cast(accum, g0[e])
                            dyv = T.Cast(accum, dy0[e])
                            sig_v = sig0[e]
                            if USE_SILU:
                                g_act = gv_v * sig_v
                                g_prime = sig_v * (1.0 + gv_v * (1.0 - sig_v))
                            else:
                                g_act = sig_v
                                g_prime = sig_v * (1.0 - sig_v)
                            if RMS_NORM:
                                xh = (xv * g_act) * rstd0
                                du_v = rstd0 * (dyv * wv - xh * c1_0)
                            else:
                                xh = (xv * g_act - mean0) * rstd0
                                du_v = rstd0 * (dyv * wv - c0_0 - xh * c1_0)
                            dx_v = du_v * g_act
                            dg_v = du_v * xv * g_prime
                            if G_IS_F32:
                                dg_loc[e] = dg_v
                            else:
                                dg_loc[e] = T.Cast(g_ts, dg_v)
                        else:
                            if RMS_NORM:
                                xh = xv * rstd0
                            else:
                                xh = (xv - mean0) * rstd0
                            if GATE_AFTER_NORM:
                                dz_v = dz0[e]
                            else:
                                dz_v = T.Cast(accum, dy0[e])
                            if RMS_NORM:
                                dx_v = rstd0 * (dz_v * wv - xh * c1_0)
                            else:
                                dx_v = rstd0 * (dz_v * wv - c0_0 - xh * c1_0)
                        dx_loc[e] = T.Cast(x_ts, dx_v)
                    for e in T.vectorized(VEC):
                        DX[r0, 0, vc, e] = dx_loc[e]
                    if GATE_BEFORE_NORM:
                        if G_SPLIT4:
                            for e in T.vectorized(4):
                                DGate[r0, 0, vc, e] = dg_loc[e]
                            for e in T.vectorized(4):
                                DGate[r0, 0, vc, 4 + e] = dg_loc[4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                DGate[r0, 0, vc, e] = dg_loc[e]

            # Epilogue: fold WR rows of dw_loc in SMEM -> coalesced STG.E.128 to DWPartials.
            for e in T.unroll(VEC):
                dw_sh[ri, vc, e] = dw_loc[e]
            T.sync_threads()
            if tid < GV:
                for e in T.unroll(VEC):
                    dw_loc[e] = 0.0
                for rw in T.unroll(WR):
                    for e in T.unroll(VEC):
                        dw_loc[e] = dw_loc[e] + dw_sh[rw, tid, e]
                if DW_SPLIT4:
                    for e in T.vectorized(4):
                        DWPartials[bx, 0, tid, e] = dw_loc[e]
                    for e in T.vectorized(4):
                        DWPartials[bx, 0, tid, 4 + e] = dw_loc[4 + e]
                else:
                    for e in T.vectorized(VEC):
                        DWPartials[bx, 0, tid, e] = dw_loc[e]

    return rms_norm_gated_bwd_multi_row_pure


def build_rms_norm_gated_fwd_group_pack_pure(
    *,
    ng: int,
    g: int,
    gv: int,
    vec: int,
    gr: int,
    threads: int,
    has_gate: bool,
    use_silu: bool,
    norm_before_gate: bool,
    rms_norm: bool,
    save_stats: bool,
    eps_f: float,
    x_ts: str,
    g_ts: str,
    w_ts: str,
):
    """Build 128-bit pure-``T.vectorized`` group-inner ``(NGP, bx)`` ``RMSNormGated`` forward."""
    accum = "float32"
    NG = int(ng)
    G_f = float(g)
    GV = int(gv)
    VEC = int(vec)
    GR = int(gr)
    NGP = NG // GR
    THREADS = int(threads)
    TWO_STAGE_RED = GV > 64  # GV == 128 (4 warps/group) uses 2-stage warp reduction
    WARPS_PER_GRP = GV // 32 if TWO_STAGE_RED else 1
    Q_STEPS = 8 if TWO_STAGE_RED else (GV // 4)
    HAS_GATE = bool(has_gate)
    USE_SILU = bool(use_silu)
    GATE_BEFORE_NORM = HAS_GATE and (not bool(norm_before_gate))
    GATE_AFTER_NORM = HAS_GATE and bool(norm_before_gate)
    RMS_NORM = bool(rms_norm)
    SAVE_STATS = bool(save_stats)
    SAVE_MEAN = SAVE_STATS and (not RMS_NORM)
    W_SPLIT4 = (VEC == 8) and (w_ts == accum)
    G_SPLIT4 = (VEC == 8) and (g_ts == accum)

    N = tilelang_dynamic("N", "int32")
    GATE_N = N if HAS_GATE else 1
    GATE_NG = NG if HAS_GATE else 1
    GATE_GV = GV if HAS_GATE else 1
    GATE_VEC = VEC if HAS_GATE else 1
    RSTD_N = N if SAVE_STATS else 1
    RSTD_G = NG if SAVE_STATS else 1
    MEAN_N = N if SAVE_MEAN else 1
    MEAN_G = NG if SAVE_MEAN else 1

    @T.prim_func
    def rms_norm_gated_fwd_group_pack_pure(
        X: T.Tensor((N, NG, GV, VEC), x_ts),
        Gate: T.Tensor((GATE_N, GATE_NG, GATE_GV, GATE_VEC), g_ts),
        Weight: T.Tensor((NG, GV, VEC), w_ts),
        Out: T.Tensor((N, NG, GV, VEC), x_ts),
        Rstd: T.Tensor((RSTD_N, RSTD_G), accum),
        Mean: T.Tensor((MEAN_N, MEAN_G), accum),
    ):
        with T.Kernel(T.ceildiv(N, 4) * NGP, threads=THREADS) as pid:
            gp = pid % NGP
            bx = pid // NGP
            tid = T.get_thread_binding(0)
            gi = tid // GV
            vc = tid - gi * GV
            g0_base = gp * GR
            g_idx = g0_base + gi

            s_red = T.alloc_shared((2, THREADS), accum)
            if TWO_STAGE_RED:
                s_w0 = T.alloc_shared((2 * GR, 33), accum)
            stat_sh = T.alloc_shared((2, GR), accum)
            if not RMS_NORM:
                mean_sh = T.alloc_shared((2, GR), accum)

            w_loc = T.alloc_local((VEC,), w_ts)
            x0 = T.alloc_local((VEC,), x_ts)
            x1 = T.alloc_local((VEC,), x_ts)
            if HAS_GATE:
                g0_loc = T.alloc_local((VEC,), g_ts)
                g1_loc = T.alloc_local((VEC,), g_ts)
            else:
                _g_ref = T.alloc_local((1,), g_ts)
                _g_ref[0] = Gate[0, 0, 0, 0]
            if GATE_BEFORE_NORM:
                u0 = T.alloc_local((VEC,), accum)
                u1 = T.alloc_local((VEC,), accum)
            out_loc = T.alloc_local((VEC,), x_ts)

            r_base = T.alloc_var("int32")
            r0 = T.alloc_var("int32")
            r1 = T.alloc_var("int32")
            sr0 = T.alloc_var("int32")
            sr1 = T.alloc_var("int32")
            s0 = T.alloc_var(accum)
            s1 = T.alloc_var(accum)
            xv = T.alloc_var(accum)
            gv_v = T.alloc_var(accum)
            sig_v = T.alloc_var(accum)
            uv = T.alloc_var(accum)
            acc_w = T.alloc_var(accum)
            acc0 = T.alloc_var(accum)
            acc1 = T.alloc_var(accum)
            acc2 = T.alloc_var(accum)
            acc3 = T.alloc_var(accum)
            inv_t = T.alloc_var(accum)
            mean_t = T.alloc_var(accum)
            inv0 = T.alloc_var(accum)
            inv1 = T.alloc_var(accum)
            m0 = T.alloc_var(accum)
            m1 = T.alloc_var(accum)
            raw_v = T.alloc_var(accum)
            val_b = T.alloc_var(accum)
            val_o = T.alloc_var(accum)

            if not SAVE_STATS:
                if (gp == 0) & (bx == 0) & (tid == 0):
                    Rstd[0, 0] = 0.0
            if not SAVE_MEAN:
                if (gp == 0) & (bx == 0) & (tid == 0):
                    Mean[0, 0] = 0.0

            if W_SPLIT4:
                for e in T.vectorized(4):
                    w_loc[e] = Weight[g_idx, vc, e]
                for e in T.vectorized(4):
                    w_loc[4 + e] = Weight[g_idx, vc, 4 + e]
            else:
                for e in T.vectorized(VEC):
                    w_loc[e] = Weight[g_idx, vc, e]

            for b_it in T.serial(2):
                r_base = bx * 4 + b_it * 2
                r0 = r_base
                r1 = r_base + 1
                sr0 = T.min(r0, N - 1)
                sr1 = T.min(r1, N - 1)

                for e in T.vectorized(VEC):
                    x0[e] = X[sr0, g_idx, vc, e]
                for e in T.vectorized(VEC):
                    x1[e] = X[sr1, g_idx, vc, e]
                if HAS_GATE:
                    if G_SPLIT4:
                        for e in T.vectorized(4):
                            g0_loc[e] = Gate[sr0, g_idx, vc, e]
                        for e in T.vectorized(4):
                            g0_loc[4 + e] = Gate[sr0, g_idx, vc, 4 + e]
                        for e in T.vectorized(4):
                            g1_loc[e] = Gate[sr1, g_idx, vc, e]
                        for e in T.vectorized(4):
                            g1_loc[4 + e] = Gate[sr1, g_idx, vc, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            g0_loc[e] = Gate[sr0, g_idx, vc, e]
                        for e in T.vectorized(VEC):
                            g1_loc[e] = Gate[sr1, g_idx, vc, e]

                s0 = 0.0
                s1 = 0.0
                if GATE_BEFORE_NORM:
                    for e in T.unroll(VEC):
                        xv = T.Cast(accum, x0[e])
                        gv_v = T.Cast(accum, g0_loc[e])
                        sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                        if USE_SILU:
                            uv = xv * (gv_v * sig_v)
                        else:
                            uv = xv * sig_v
                        u0[e] = uv
                        if RMS_NORM:
                            s0 = s0 + uv * uv
                        else:
                            s0 = s0 + uv

                        xv = T.Cast(accum, x1[e])
                        gv_v = T.Cast(accum, g1_loc[e])
                        sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                        if USE_SILU:
                            uv = xv * (gv_v * sig_v)
                        else:
                            uv = xv * sig_v
                        u1[e] = uv
                        if RMS_NORM:
                            s1 = s1 + uv * uv
                        else:
                            s1 = s1 + uv
                else:
                    for e in T.unroll(VEC):
                        xv = T.Cast(accum, x0[e])
                        if RMS_NORM:
                            s0 = s0 + xv * xv
                        else:
                            s0 = s0 + xv
                        xv = T.Cast(accum, x1[e])
                        if RMS_NORM:
                            s1 = s1 + xv * xv
                        else:
                            s1 = s1 + xv

                s_red[0, tid] = s0
                s_red[1, tid] = s1
                T.sync_threads()

                if TWO_STAGE_RED:
                    if tid < 2 * GR * 32:
                        slot = tid // 32
                        ll = tid - slot * 32
                        b_id = slot // GR
                        g_id = slot - b_id * GR
                        off = g_id * GV
                        acc_w = 0.0
                        for w_i in T.unroll(WARPS_PER_GRP):
                            acc_w = acc_w + s_red[b_id, off + w_i * 32 + ll]
                        s_w0[slot, ll] = acc_w
                    T.sync_threads()
                    if tid < 2 * GR:
                        b_id = tid // GR
                        g_id = tid - b_id * GR
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(8):
                            acc0 = acc0 + s_w0[tid, k * 4 + 0]
                            acc1 = acc1 + s_w0[tid, k * 4 + 1]
                            acc2 = acc2 + s_w0[tid, k * 4 + 2]
                            acc3 = acc3 + s_w0[tid, k * 4 + 3]
                        if RMS_NORM:
                            inv_t = 1.0 / T.sqrt(((acc0 + acc1) + (acc2 + acc3)) / G_f + eps_f)
                            stat_sh[b_id, g_id] = inv_t
                            if SAVE_STATS:
                                if (r_base + b_id) < N:
                                    Rstd[r_base + b_id, g0_base + g_id] = inv_t
                        else:
                            mean_t = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                            mean_sh[b_id, g_id] = mean_t
                            if SAVE_MEAN:
                                if (r_base + b_id) < N:
                                    Mean[r_base + b_id, g0_base + g_id] = mean_t
                    T.sync_threads()
                else:
                    if tid < 2 * GR:
                        b_id = tid // GR
                        g_id = tid - b_id * GR
                        off = g_id * GV
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(Q_STEPS):
                            acc0 = acc0 + s_red[b_id, off + k * 4 + 0]
                            acc1 = acc1 + s_red[b_id, off + k * 4 + 1]
                            acc2 = acc2 + s_red[b_id, off + k * 4 + 2]
                            acc3 = acc3 + s_red[b_id, off + k * 4 + 3]
                        if RMS_NORM:
                            inv_t = 1.0 / T.sqrt(((acc0 + acc1) + (acc2 + acc3)) / G_f + eps_f)
                            stat_sh[b_id, g_id] = inv_t
                            if SAVE_STATS:
                                if (r_base + b_id) < N:
                                    Rstd[r_base + b_id, g0_base + g_id] = inv_t
                        else:
                            mean_t = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                            mean_sh[b_id, g_id] = mean_t
                            if SAVE_MEAN:
                                if (r_base + b_id) < N:
                                    Mean[r_base + b_id, g0_base + g_id] = mean_t
                    T.sync_threads()

                if not RMS_NORM:
                    m0 = mean_sh[0, gi]
                    m1 = mean_sh[1, gi]
                    s0 = 0.0
                    s1 = 0.0
                    for e in T.unroll(VEC):
                        if GATE_BEFORE_NORM:
                            raw_v = u0[e] - m0
                        else:
                            raw_v = T.Cast(accum, x0[e]) - m0
                        s0 = s0 + raw_v * raw_v
                        if GATE_BEFORE_NORM:
                            raw_v = u1[e] - m1
                        else:
                            raw_v = T.Cast(accum, x1[e]) - m1
                        s1 = s1 + raw_v * raw_v
                    s_red[0, tid] = s0
                    s_red[1, tid] = s1
                    T.sync_threads()

                    if TWO_STAGE_RED:
                        if tid < 2 * GR * 32:
                            slot = tid // 32
                            ll = tid - slot * 32
                            b_id = slot // GR
                            g_id = slot - b_id * GR
                            off = g_id * GV
                            acc_w = 0.0
                            for w_i in T.unroll(WARPS_PER_GRP):
                                acc_w = acc_w + s_red[b_id, off + w_i * 32 + ll]
                            s_w0[slot, ll] = acc_w
                        T.sync_threads()
                        if tid < 2 * GR:
                            b_id = tid // GR
                            g_id = tid - b_id * GR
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
                            stat_sh[b_id, g_id] = inv_t
                            if SAVE_STATS:
                                if (r_base + b_id) < N:
                                    Rstd[r_base + b_id, g0_base + g_id] = inv_t
                        T.sync_threads()
                    else:
                        if tid < 2 * GR:
                            b_id = tid // GR
                            g_id = tid - b_id * GR
                            off = g_id * GV
                            acc0 = 0.0
                            acc1 = 0.0
                            acc2 = 0.0
                            acc3 = 0.0
                            for k in T.unroll(Q_STEPS):
                                acc0 = acc0 + s_red[b_id, off + k * 4 + 0]
                                acc1 = acc1 + s_red[b_id, off + k * 4 + 1]
                                acc2 = acc2 + s_red[b_id, off + k * 4 + 2]
                                acc3 = acc3 + s_red[b_id, off + k * 4 + 3]
                            inv_t = 1.0 / T.sqrt(((acc0 + acc1) + (acc2 + acc3)) / G_f + eps_f)
                            stat_sh[b_id, g_id] = inv_t
                            if SAVE_STATS:
                                if (r_base + b_id) < N:
                                    Rstd[r_base + b_id, g0_base + g_id] = inv_t
                        T.sync_threads()

                inv0 = stat_sh[0, gi]
                inv1 = stat_sh[1, gi]
                if not RMS_NORM:
                    m0 = mean_sh[0, gi]
                    m1 = mean_sh[1, gi]

                if r0 < N:
                    for e in T.unroll(VEC):
                        if GATE_BEFORE_NORM:
                            raw_v = u0[e]
                        else:
                            raw_v = T.Cast(accum, x0[e])
                        if not RMS_NORM:
                            raw_v = raw_v - m0
                        val_b = T.Cast(accum, w_loc[e]) * (raw_v * inv0)
                        if GATE_AFTER_NORM:
                            gv_v = T.Cast(accum, g0_loc[e])
                            sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                            if USE_SILU:
                                val_o = val_b * (gv_v * sig_v)
                            else:
                                val_o = val_b * sig_v
                        else:
                            val_o = val_b
                        out_loc[e] = T.Cast(x_ts, val_o)
                    for e in T.vectorized(VEC):
                        Out[r0, g_idx, vc, e] = out_loc[e]

                if r1 < N:
                    for e in T.unroll(VEC):
                        if GATE_BEFORE_NORM:
                            raw_v = u1[e]
                        else:
                            raw_v = T.Cast(accum, x1[e])
                        if not RMS_NORM:
                            raw_v = raw_v - m1
                        val_b = T.Cast(accum, w_loc[e]) * (raw_v * inv1)
                        if GATE_AFTER_NORM:
                            gv_v = T.Cast(accum, g1_loc[e])
                            sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                            if USE_SILU:
                                val_o = val_b * (gv_v * sig_v)
                            else:
                                val_o = val_b * sig_v
                        else:
                            val_o = val_b
                        out_loc[e] = T.Cast(x_ts, val_o)
                    for e in T.vectorized(VEC):
                        Out[r1, g_idx, vc, e] = out_loc[e]

    return rms_norm_gated_fwd_group_pack_pure


def build_rms_norm_gated_bwd_group_pack_pure(
    *,
    ng: int,
    g: int,
    gv: int,
    vec: int,
    gr: int,
    threads: int,
    has_gate: bool,
    use_silu: bool,
    norm_before_gate: bool,
    rms_norm: bool,
    x_ts: str,
    g_ts: str,
    w_ts: str,
    dy_ts: str,
):
    """Build 128-bit pure-``T.vectorized`` group-inner ``(NGP, PB)`` ``RMSNormGated`` Stage-1 backward."""
    accum = "float32"
    NG = int(ng)
    G_f = float(g)
    GV = int(gv)
    VEC = int(vec)
    GR = int(gr)
    NGP = NG // GR
    THREADS = int(threads)
    TWO_STAGE_RED = GV > 64
    WARPS_PER_GRP = GV // 32 if TWO_STAGE_RED else 1
    Q_STEPS = 8 if TWO_STAGE_RED else (GV // 4)
    HAS_GATE = bool(has_gate)
    USE_SILU = bool(use_silu)
    GATE_BEFORE_NORM = HAS_GATE and (not bool(norm_before_gate))
    GATE_AFTER_NORM = HAS_GATE and bool(norm_before_gate)
    RMS_NORM = bool(rms_norm)
    G_IS_F32 = g_ts == accum
    W_SPLIT4 = (VEC == 8) and (w_ts == accum)
    G_SPLIT4 = (VEC == 8) and (g_ts == accum)
    DY_SPLIT4 = (VEC == 8) and (dy_ts == accum)
    DW_SPLIT4 = VEC == 8

    N = tilelang_dynamic("N", "int32")
    PB = tilelang_dynamic("PB", "int32")
    GATE_N = N if HAS_GATE else 1
    GATE_NG = NG if HAS_GATE else 1
    GATE_GV = GV if HAS_GATE else 1
    GATE_VEC = VEC if HAS_GATE else 1
    MEAN_N = 1 if RMS_NORM else N
    MEAN_G = 1 if RMS_NORM else NG

    @T.prim_func
    def rms_norm_gated_bwd_group_pack_pure(
        X: T.Tensor((N, NG, GV, VEC), x_ts),
        Gate: T.Tensor((GATE_N, GATE_NG, GATE_GV, GATE_VEC), g_ts),
        Weight: T.Tensor((NG, GV, VEC), w_ts),
        DY: T.Tensor((N, NG, GV, VEC), dy_ts),
        Rstd: T.Tensor((N, NG), accum),
        Mean: T.Tensor((MEAN_N, MEAN_G), accum),
        DX: T.Tensor((N, NG, GV, VEC), x_ts),
        DGate: T.Tensor((GATE_N, GATE_NG, GATE_GV, GATE_VEC), g_ts),
        DWPartials: T.Tensor((PB, NG, GV, VEC), accum),
    ):
        with T.Kernel(NGP, PB, threads=THREADS) as (gp, bx):
            tid = T.get_thread_binding(0)
            gi = tid // GV
            vc = tid - gi * GV
            g0_base = gp * GR
            g_idx = g0_base + gi

            s_red = T.alloc_shared((2, THREADS), accum)
            if TWO_STAGE_RED:
                s_w0 = T.alloc_shared((2 * GR, 33), accum)
            c1_sh = T.alloc_shared((2, GR), accum)
            if not RMS_NORM:
                s_red0 = T.alloc_shared((2, THREADS), accum)
                if TWO_STAGE_RED:
                    s_w0_0 = T.alloc_shared((2 * GR, 33), accum)
                c0_sh = T.alloc_shared((2, GR), accum)

            w_loc = T.alloc_local((VEC,), w_ts)
            dw_loc = T.alloc_local((VEC,), accum)
            x0 = T.alloc_local((VEC,), x_ts)
            x1 = T.alloc_local((VEC,), x_ts)
            dy0 = T.alloc_local((VEC,), dy_ts)
            dy1 = T.alloc_local((VEC,), dy_ts)
            dx_loc = T.alloc_local((VEC,), x_ts)
            if HAS_GATE:
                g0_loc = T.alloc_local((VEC,), g_ts)
                g1_loc = T.alloc_local((VEC,), g_ts)
                dg_loc = T.alloc_local((VEC,), g_ts)
            else:
                _g_ref = T.alloc_local((1,), g_ts)
                _g_ref[0] = Gate[0, 0, 0, 0]
                if (gp == 0) & (bx == 0) & (tid == 0):
                    DGate[0, 0, 0, 0] = _g_ref[0]
            if GATE_BEFORE_NORM:
                sig0 = T.alloc_local((VEC,), accum)
                sig1 = T.alloc_local((VEC,), accum)
            elif GATE_AFTER_NORM:
                dz0 = T.alloc_local((VEC,), accum)
                dz1 = T.alloc_local((VEC,), accum)
            if RMS_NORM:
                _m_ref = T.alloc_local((1,), accum)
                _m_ref[0] = Mean[0, 0]

            r0 = T.alloc_var("int32")
            r1 = T.alloc_var("int32")
            rstd0 = T.alloc_var(accum)
            rstd1 = T.alloc_var(accum)
            mean0 = T.alloc_var(accum)
            mean1 = T.alloc_var(accum)
            dot0 = T.alloc_var(accum)
            dot1 = T.alloc_var(accum)
            sum0_0 = T.alloc_var(accum)
            sum0_1 = T.alloc_var(accum)
            xv = T.alloc_var(accum)
            gv_v = T.alloc_var(accum)
            dyv = T.alloc_var(accum)
            wv = T.alloc_var(accum)
            sig_v = T.alloc_var(accum)
            g_act = T.alloc_var(accum)
            g_prime = T.alloc_var(accum)
            xh = T.alloc_var(accum)
            dz_v = T.alloc_var(accum)
            d_xhat = T.alloc_var(accum)
            dg_v = T.alloc_var(accum)
            du_v = T.alloc_var(accum)
            dx_v = T.alloc_var(accum)
            c1_0 = T.alloc_var(accum)
            c1_1 = T.alloc_var(accum)
            c0_0 = T.alloc_var(accum)
            c0_1 = T.alloc_var(accum)
            acc_w = T.alloc_var(accum)
            acc0 = T.alloc_var(accum)
            acc1 = T.alloc_var(accum)
            acc2 = T.alloc_var(accum)
            acc3 = T.alloc_var(accum)

            for e in T.unroll(VEC):
                dw_loc[e] = 0.0
            if W_SPLIT4:
                for e in T.vectorized(4):
                    w_loc[e] = Weight[g_idx, vc, e]
                for e in T.vectorized(4):
                    w_loc[4 + e] = Weight[g_idx, vc, 4 + e]
            else:
                for e in T.vectorized(VEC):
                    w_loc[e] = Weight[g_idx, vc, e]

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
                mean0 = 0.0
                mean1 = 0.0
                if not RMS_NORM:
                    mean0 = Mean[r0, g_idx]
                    mean1 = Mean[r1, g_idx]

                for e in T.vectorized(VEC):
                    x0[e] = X[r0, g_idx, vc, e]
                for e in T.vectorized(VEC):
                    x1[e] = X[r1, g_idx, vc, e]
                if HAS_GATE:
                    if G_SPLIT4:
                        for e in T.vectorized(4):
                            g0_loc[e] = Gate[r0, g_idx, vc, e]
                        for e in T.vectorized(4):
                            g0_loc[4 + e] = Gate[r0, g_idx, vc, 4 + e]
                        for e in T.vectorized(4):
                            g1_loc[e] = Gate[r1, g_idx, vc, e]
                        for e in T.vectorized(4):
                            g1_loc[4 + e] = Gate[r1, g_idx, vc, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            g0_loc[e] = Gate[r0, g_idx, vc, e]
                        for e in T.vectorized(VEC):
                            g1_loc[e] = Gate[r1, g_idx, vc, e]
                if DY_SPLIT4:
                    for e in T.vectorized(4):
                        dy0[e] = DY[r0, g_idx, vc, e]
                    for e in T.vectorized(4):
                        dy0[4 + e] = DY[r0, g_idx, vc, 4 + e]
                    for e in T.vectorized(4):
                        dy1[e] = DY[r1, g_idx, vc, e]
                    for e in T.vectorized(4):
                        dy1[4 + e] = DY[r1, g_idx, vc, 4 + e]
                else:
                    for e in T.vectorized(VEC):
                        dy0[e] = DY[r0, g_idx, vc, e]
                    for e in T.vectorized(VEC):
                        dy1[e] = DY[r1, g_idx, vc, e]

                dot0 = 0.0
                dot1 = 0.0
                sum0_0 = 0.0
                sum0_1 = 0.0

                if GATE_BEFORE_NORM:
                    for e in T.unroll(VEC):
                        wv = T.Cast(accum, w_loc[e])

                        xv = T.Cast(accum, x0[e])
                        gv_v = T.Cast(accum, g0_loc[e])
                        dyv = T.Cast(accum, dy0[e])
                        sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                        sig0[e] = sig_v
                        if USE_SILU:
                            g_act = gv_v * sig_v
                        else:
                            g_act = sig_v
                        if RMS_NORM:
                            xh = (xv * g_act) * rstd0
                        else:
                            xh = (xv * g_act - mean0) * rstd0
                        dw_loc[e] = dw_loc[e] + dyv * xh
                        d_xhat = dyv * wv
                        dot0 = dot0 + d_xhat * xh
                        if not RMS_NORM:
                            sum0_0 = sum0_0 + d_xhat

                        xv = T.Cast(accum, x1[e])
                        gv_v = T.Cast(accum, g1_loc[e])
                        dyv = T.Cast(accum, dy1[e])
                        sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                        sig1[e] = sig_v
                        if USE_SILU:
                            g_act = gv_v * sig_v
                        else:
                            g_act = sig_v
                        if RMS_NORM:
                            xh = (xv * g_act) * rstd1
                        else:
                            xh = (xv * g_act - mean1) * rstd1
                        dw_loc[e] = dw_loc[e] + dyv * xh
                        d_xhat = dyv * wv
                        dot1 = dot1 + d_xhat * xh
                        if not RMS_NORM:
                            sum0_1 = sum0_1 + d_xhat
                elif GATE_AFTER_NORM:
                    for e in T.unroll(VEC):
                        xv = T.Cast(accum, x0[e])
                        gv_v = T.Cast(accum, g0_loc[e])
                        dyv = T.Cast(accum, dy0[e])
                        wv = T.Cast(accum, w_loc[e])
                        if RMS_NORM:
                            xh = xv * rstd0
                        else:
                            xh = (xv - mean0) * rstd0
                        sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                        if USE_SILU:
                            g_act = gv_v * sig_v
                            g_prime = sig_v * (1.0 + gv_v * (1.0 - sig_v))
                        else:
                            g_act = sig_v
                            g_prime = sig_v * (1.0 - sig_v)
                        dg_v = dyv * (wv * xh) * g_prime
                        if G_IS_F32:
                            dg_loc[e] = dg_v
                        else:
                            dg_loc[e] = T.Cast(g_ts, dg_v)
                        dz_v = dyv * g_act
                        dz0[e] = dz_v
                        dw_loc[e] = dw_loc[e] + dz_v * xh
                        d_xhat = dz_v * wv
                        dot0 = dot0 + d_xhat * xh
                        if not RMS_NORM:
                            sum0_0 = sum0_0 + d_xhat
                    if G_SPLIT4:
                        for e in T.vectorized(4):
                            DGate[r0, g_idx, vc, e] = dg_loc[e]
                        for e in T.vectorized(4):
                            DGate[r0, g_idx, vc, 4 + e] = dg_loc[4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            DGate[r0, g_idx, vc, e] = dg_loc[e]

                    for e in T.unroll(VEC):
                        xv = T.Cast(accum, x1[e])
                        gv_v = T.Cast(accum, g1_loc[e])
                        dyv = T.Cast(accum, dy1[e])
                        wv = T.Cast(accum, w_loc[e])
                        if RMS_NORM:
                            xh = xv * rstd1
                        else:
                            xh = (xv - mean1) * rstd1
                        sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                        if USE_SILU:
                            g_act = gv_v * sig_v
                            g_prime = sig_v * (1.0 + gv_v * (1.0 - sig_v))
                        else:
                            g_act = sig_v
                            g_prime = sig_v * (1.0 - sig_v)
                        dg_v = dyv * (wv * xh) * g_prime
                        if G_IS_F32:
                            dg_loc[e] = dg_v
                        else:
                            dg_loc[e] = T.Cast(g_ts, dg_v)
                        dz_v = dyv * g_act
                        dz1[e] = dz_v
                        dw_loc[e] = dw_loc[e] + dz_v * xh
                        d_xhat = dz_v * wv
                        dot1 = dot1 + d_xhat * xh
                        if not RMS_NORM:
                            sum0_1 = sum0_1 + d_xhat
                    if G_SPLIT4:
                        for e in T.vectorized(4):
                            DGate[r1, g_idx, vc, e] = dg_loc[e]
                        for e in T.vectorized(4):
                            DGate[r1, g_idx, vc, 4 + e] = dg_loc[4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            DGate[r1, g_idx, vc, e] = dg_loc[e]
                else:
                    for e in T.unroll(VEC):
                        wv = T.Cast(accum, w_loc[e])
                        xv = T.Cast(accum, x0[e])
                        dyv = T.Cast(accum, dy0[e])
                        if RMS_NORM:
                            xh = xv * rstd0
                        else:
                            xh = (xv - mean0) * rstd0
                        dw_loc[e] = dw_loc[e] + dyv * xh
                        d_xhat = dyv * wv
                        dot0 = dot0 + d_xhat * xh
                        if not RMS_NORM:
                            sum0_0 = sum0_0 + d_xhat

                        xv = T.Cast(accum, x1[e])
                        dyv = T.Cast(accum, dy1[e])
                        if RMS_NORM:
                            xh = xv * rstd1
                        else:
                            xh = (xv - mean1) * rstd1
                        dw_loc[e] = dw_loc[e] + dyv * xh
                        d_xhat = dyv * wv
                        dot1 = dot1 + d_xhat * xh
                        if not RMS_NORM:
                            sum0_1 = sum0_1 + d_xhat

                s_red[0, tid] = dot0
                s_red[1, tid] = dot1
                if not RMS_NORM:
                    s_red0[0, tid] = sum0_0
                    s_red0[1, tid] = sum0_1
                T.sync_threads()

                if TWO_STAGE_RED:
                    if tid < 2 * GR * 32:
                        slot = tid // 32
                        ll = tid - slot * 32
                        b_id = slot // GR
                        g_id = slot - b_id * GR
                        off = g_id * GV
                        acc_w = 0.0
                        for w_i in T.unroll(WARPS_PER_GRP):
                            acc_w = acc_w + s_red[b_id, off + w_i * 32 + ll]
                        s_w0[slot, ll] = acc_w
                        if not RMS_NORM:
                            acc_w = 0.0
                            for w_i in T.unroll(WARPS_PER_GRP):
                                acc_w = acc_w + s_red0[b_id, off + w_i * 32 + ll]
                            s_w0_0[slot, ll] = acc_w
                    T.sync_threads()
                    if tid < 2 * GR:
                        b_id = tid // GR
                        g_id = tid - b_id * GR
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(8):
                            acc0 = acc0 + s_w0[tid, k * 4 + 0]
                            acc1 = acc1 + s_w0[tid, k * 4 + 1]
                            acc2 = acc2 + s_w0[tid, k * 4 + 2]
                            acc3 = acc3 + s_w0[tid, k * 4 + 3]
                        c1_sh[b_id, g_id] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                        if not RMS_NORM:
                            acc0 = 0.0
                            acc1 = 0.0
                            acc2 = 0.0
                            acc3 = 0.0
                            for k in T.unroll(8):
                                acc0 = acc0 + s_w0_0[tid, k * 4 + 0]
                                acc1 = acc1 + s_w0_0[tid, k * 4 + 1]
                                acc2 = acc2 + s_w0_0[tid, k * 4 + 2]
                                acc3 = acc3 + s_w0_0[tid, k * 4 + 3]
                            c0_sh[b_id, g_id] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                    T.sync_threads()
                else:
                    if tid < 2 * GR:
                        b_id = tid // GR
                        g_id = tid - b_id * GR
                        off = g_id * GV
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(Q_STEPS):
                            acc0 = acc0 + s_red[b_id, off + k * 4 + 0]
                            acc1 = acc1 + s_red[b_id, off + k * 4 + 1]
                            acc2 = acc2 + s_red[b_id, off + k * 4 + 2]
                            acc3 = acc3 + s_red[b_id, off + k * 4 + 3]
                        c1_sh[b_id, g_id] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                        if not RMS_NORM:
                            acc0 = 0.0
                            acc1 = 0.0
                            acc2 = 0.0
                            acc3 = 0.0
                            for k in T.unroll(Q_STEPS):
                                acc0 = acc0 + s_red0[b_id, off + k * 4 + 0]
                                acc1 = acc1 + s_red0[b_id, off + k * 4 + 1]
                                acc2 = acc2 + s_red0[b_id, off + k * 4 + 2]
                                acc3 = acc3 + s_red0[b_id, off + k * 4 + 3]
                            c0_sh[b_id, g_id] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                    T.sync_threads()

                c1_0 = c1_sh[0, gi]
                c1_1 = c1_sh[1, gi]
                c0_0 = 0.0
                c0_1 = 0.0
                if not RMS_NORM:
                    c0_0 = c0_sh[0, gi]
                    c0_1 = c0_sh[1, gi]

                for e in T.unroll(VEC):
                    xv = T.Cast(accum, x0[e])
                    wv = T.Cast(accum, w_loc[e])
                    if GATE_BEFORE_NORM:
                        gv_v = T.Cast(accum, g0_loc[e])
                        dyv = T.Cast(accum, dy0[e])
                        sig_v = sig0[e]
                        if USE_SILU:
                            g_act = gv_v * sig_v
                            g_prime = sig_v * (1.0 + gv_v * (1.0 - sig_v))
                        else:
                            g_act = sig_v
                            g_prime = sig_v * (1.0 - sig_v)
                        if RMS_NORM:
                            xh = (xv * g_act) * rstd0
                            du_v = rstd0 * (dyv * wv - xh * c1_0)
                        else:
                            xh = (xv * g_act - mean0) * rstd0
                            du_v = rstd0 * (dyv * wv - c0_0 - xh * c1_0)
                        dx_v = du_v * g_act
                        dg_v = du_v * xv * g_prime
                        if G_IS_F32:
                            dg_loc[e] = dg_v
                        else:
                            dg_loc[e] = T.Cast(g_ts, dg_v)
                    else:
                        if RMS_NORM:
                            xh = xv * rstd0
                        else:
                            xh = (xv - mean0) * rstd0
                        if GATE_AFTER_NORM:
                            dz_v = dz0[e]
                        else:
                            dz_v = T.Cast(accum, dy0[e])
                        if RMS_NORM:
                            dx_v = rstd0 * (dz_v * wv - xh * c1_0)
                        else:
                            dx_v = rstd0 * (dz_v * wv - c0_0 - xh * c1_0)
                    dx_loc[e] = T.Cast(x_ts, dx_v)
                for e in T.vectorized(VEC):
                    DX[r0, g_idx, vc, e] = dx_loc[e]
                if GATE_BEFORE_NORM:
                    if G_SPLIT4:
                        for e in T.vectorized(4):
                            DGate[r0, g_idx, vc, e] = dg_loc[e]
                        for e in T.vectorized(4):
                            DGate[r0, g_idx, vc, 4 + e] = dg_loc[4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            DGate[r0, g_idx, vc, e] = dg_loc[e]

                for e in T.unroll(VEC):
                    xv = T.Cast(accum, x1[e])
                    wv = T.Cast(accum, w_loc[e])
                    if GATE_BEFORE_NORM:
                        gv_v = T.Cast(accum, g1_loc[e])
                        dyv = T.Cast(accum, dy1[e])
                        sig_v = sig1[e]
                        if USE_SILU:
                            g_act = gv_v * sig_v
                            g_prime = sig_v * (1.0 + gv_v * (1.0 - sig_v))
                        else:
                            g_act = sig_v
                            g_prime = sig_v * (1.0 - sig_v)
                        if RMS_NORM:
                            xh = (xv * g_act) * rstd1
                            du_v = rstd1 * (dyv * wv - xh * c1_1)
                        else:
                            xh = (xv * g_act - mean1) * rstd1
                            du_v = rstd1 * (dyv * wv - c0_1 - xh * c1_1)
                        dx_v = du_v * g_act
                        dg_v = du_v * xv * g_prime
                        if G_IS_F32:
                            dg_loc[e] = dg_v
                        else:
                            dg_loc[e] = T.Cast(g_ts, dg_v)
                    else:
                        if RMS_NORM:
                            xh = xv * rstd1
                        else:
                            xh = (xv - mean1) * rstd1
                        if GATE_AFTER_NORM:
                            dz_v = dz1[e]
                        else:
                            dz_v = T.Cast(accum, dy1[e])
                        if RMS_NORM:
                            dx_v = rstd1 * (dz_v * wv - xh * c1_1)
                        else:
                            dx_v = rstd1 * (dz_v * wv - c0_1 - xh * c1_1)
                    dx_loc[e] = T.Cast(x_ts, dx_v)
                for e in T.vectorized(VEC):
                    DX[r1, g_idx, vc, e] = dx_loc[e]
                if GATE_BEFORE_NORM:
                    if G_SPLIT4:
                        for e in T.vectorized(4):
                            DGate[r1, g_idx, vc, e] = dg_loc[e]
                        for e in T.vectorized(4):
                            DGate[r1, g_idx, vc, 4 + e] = dg_loc[4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            DGate[r1, g_idx, vc, e] = dg_loc[e]

            # CTA-uniform tail row when r_count is odd.
            for _t in T.serial(has_tail):
                r0 = r_start + pair_count * 2
                rstd0 = Rstd[r0, g_idx]
                mean0 = 0.0
                if not RMS_NORM:
                    mean0 = Mean[r0, g_idx]

                for e in T.vectorized(VEC):
                    x0[e] = X[r0, g_idx, vc, e]
                if HAS_GATE:
                    if G_SPLIT4:
                        for e in T.vectorized(4):
                            g0_loc[e] = Gate[r0, g_idx, vc, e]
                        for e in T.vectorized(4):
                            g0_loc[4 + e] = Gate[r0, g_idx, vc, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            g0_loc[e] = Gate[r0, g_idx, vc, e]
                if DY_SPLIT4:
                    for e in T.vectorized(4):
                        dy0[e] = DY[r0, g_idx, vc, e]
                    for e in T.vectorized(4):
                        dy0[4 + e] = DY[r0, g_idx, vc, 4 + e]
                else:
                    for e in T.vectorized(VEC):
                        dy0[e] = DY[r0, g_idx, vc, e]

                dot0 = 0.0
                sum0_0 = 0.0
                if GATE_BEFORE_NORM:
                    for e in T.unroll(VEC):
                        xv = T.Cast(accum, x0[e])
                        gv_v = T.Cast(accum, g0_loc[e])
                        dyv = T.Cast(accum, dy0[e])
                        wv = T.Cast(accum, w_loc[e])
                        sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                        sig0[e] = sig_v
                        if USE_SILU:
                            g_act = gv_v * sig_v
                        else:
                            g_act = sig_v
                        if RMS_NORM:
                            xh = (xv * g_act) * rstd0
                        else:
                            xh = (xv * g_act - mean0) * rstd0
                        dw_loc[e] = dw_loc[e] + dyv * xh
                        d_xhat = dyv * wv
                        dot0 = dot0 + d_xhat * xh
                        if not RMS_NORM:
                            sum0_0 = sum0_0 + d_xhat
                elif GATE_AFTER_NORM:
                    for e in T.unroll(VEC):
                        xv = T.Cast(accum, x0[e])
                        gv_v = T.Cast(accum, g0_loc[e])
                        dyv = T.Cast(accum, dy0[e])
                        wv = T.Cast(accum, w_loc[e])
                        if RMS_NORM:
                            xh = xv * rstd0
                        else:
                            xh = (xv - mean0) * rstd0
                        sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                        if USE_SILU:
                            g_act = gv_v * sig_v
                            g_prime = sig_v * (1.0 + gv_v * (1.0 - sig_v))
                        else:
                            g_act = sig_v
                            g_prime = sig_v * (1.0 - sig_v)
                        dg_v = dyv * (wv * xh) * g_prime
                        if G_IS_F32:
                            dg_loc[e] = dg_v
                        else:
                            dg_loc[e] = T.Cast(g_ts, dg_v)
                        dz_v = dyv * g_act
                        dz0[e] = dz_v
                        dw_loc[e] = dw_loc[e] + dz_v * xh
                        d_xhat = dz_v * wv
                        dot0 = dot0 + d_xhat * xh
                        if not RMS_NORM:
                            sum0_0 = sum0_0 + d_xhat
                    if G_SPLIT4:
                        for e in T.vectorized(4):
                            DGate[r0, g_idx, vc, e] = dg_loc[e]
                        for e in T.vectorized(4):
                            DGate[r0, g_idx, vc, 4 + e] = dg_loc[4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            DGate[r0, g_idx, vc, e] = dg_loc[e]
                else:
                    for e in T.unroll(VEC):
                        xv = T.Cast(accum, x0[e])
                        dyv = T.Cast(accum, dy0[e])
                        wv = T.Cast(accum, w_loc[e])
                        if RMS_NORM:
                            xh = xv * rstd0
                        else:
                            xh = (xv - mean0) * rstd0
                        dw_loc[e] = dw_loc[e] + dyv * xh
                        d_xhat = dyv * wv
                        dot0 = dot0 + d_xhat * xh
                        if not RMS_NORM:
                            sum0_0 = sum0_0 + d_xhat

                s_red[0, tid] = dot0
                if not RMS_NORM:
                    s_red0[0, tid] = sum0_0
                T.sync_threads()

                if TWO_STAGE_RED:
                    if tid < GR * 32:
                        g_id = tid // 32
                        ll = tid - g_id * 32
                        off = g_id * GV
                        acc_w = 0.0
                        for w_i in T.unroll(WARPS_PER_GRP):
                            acc_w = acc_w + s_red[0, off + w_i * 32 + ll]
                        s_w0[g_id, ll] = acc_w
                        if not RMS_NORM:
                            acc_w = 0.0
                            for w_i in T.unroll(WARPS_PER_GRP):
                                acc_w = acc_w + s_red0[0, off + w_i * 32 + ll]
                            s_w0_0[g_id, ll] = acc_w
                    T.sync_threads()
                    if tid < GR:
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(8):
                            acc0 = acc0 + s_w0[tid, k * 4 + 0]
                            acc1 = acc1 + s_w0[tid, k * 4 + 1]
                            acc2 = acc2 + s_w0[tid, k * 4 + 2]
                            acc3 = acc3 + s_w0[tid, k * 4 + 3]
                        c1_sh[0, tid] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                        if not RMS_NORM:
                            acc0 = 0.0
                            acc1 = 0.0
                            acc2 = 0.0
                            acc3 = 0.0
                            for k in T.unroll(8):
                                acc0 = acc0 + s_w0_0[tid, k * 4 + 0]
                                acc1 = acc1 + s_w0_0[tid, k * 4 + 1]
                                acc2 = acc2 + s_w0_0[tid, k * 4 + 2]
                                acc3 = acc3 + s_w0_0[tid, k * 4 + 3]
                            c0_sh[0, tid] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                    T.sync_threads()
                else:
                    if tid < GR:
                        off = tid * GV
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(Q_STEPS):
                            acc0 = acc0 + s_red[0, off + k * 4 + 0]
                            acc1 = acc1 + s_red[0, off + k * 4 + 1]
                            acc2 = acc2 + s_red[0, off + k * 4 + 2]
                            acc3 = acc3 + s_red[0, off + k * 4 + 3]
                        c1_sh[0, tid] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                        if not RMS_NORM:
                            acc0 = 0.0
                            acc1 = 0.0
                            acc2 = 0.0
                            acc3 = 0.0
                            for k in T.unroll(Q_STEPS):
                                acc0 = acc0 + s_red0[0, off + k * 4 + 0]
                                acc1 = acc1 + s_red0[0, off + k * 4 + 1]
                                acc2 = acc2 + s_red0[0, off + k * 4 + 2]
                                acc3 = acc3 + s_red0[0, off + k * 4 + 3]
                            c0_sh[0, tid] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                    T.sync_threads()

                c1_0 = c1_sh[0, gi]
                c0_0 = 0.0
                if not RMS_NORM:
                    c0_0 = c0_sh[0, gi]

                for e in T.unroll(VEC):
                    xv = T.Cast(accum, x0[e])
                    wv = T.Cast(accum, w_loc[e])
                    if GATE_BEFORE_NORM:
                        gv_v = T.Cast(accum, g0_loc[e])
                        dyv = T.Cast(accum, dy0[e])
                        sig_v = sig0[e]
                        if USE_SILU:
                            g_act = gv_v * sig_v
                            g_prime = sig_v * (1.0 + gv_v * (1.0 - sig_v))
                        else:
                            g_act = sig_v
                            g_prime = sig_v * (1.0 - sig_v)
                        if RMS_NORM:
                            xh = (xv * g_act) * rstd0
                            du_v = rstd0 * (dyv * wv - xh * c1_0)
                        else:
                            xh = (xv * g_act - mean0) * rstd0
                            du_v = rstd0 * (dyv * wv - c0_0 - xh * c1_0)
                        dx_v = du_v * g_act
                        dg_v = du_v * xv * g_prime
                        if G_IS_F32:
                            dg_loc[e] = dg_v
                        else:
                            dg_loc[e] = T.Cast(g_ts, dg_v)
                    else:
                        if RMS_NORM:
                            xh = xv * rstd0
                        else:
                            xh = (xv - mean0) * rstd0
                        if GATE_AFTER_NORM:
                            dz_v = dz0[e]
                        else:
                            dz_v = T.Cast(accum, dy0[e])
                        if RMS_NORM:
                            dx_v = rstd0 * (dz_v * wv - xh * c1_0)
                        else:
                            dx_v = rstd0 * (dz_v * wv - c0_0 - xh * c1_0)
                    dx_loc[e] = T.Cast(x_ts, dx_v)
                for e in T.vectorized(VEC):
                    DX[r0, g_idx, vc, e] = dx_loc[e]
                if GATE_BEFORE_NORM:
                    if G_SPLIT4:
                        for e in T.vectorized(4):
                            DGate[r0, g_idx, vc, e] = dg_loc[e]
                        for e in T.vectorized(4):
                            DGate[r0, g_idx, vc, 4 + e] = dg_loc[4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            DGate[r0, g_idx, vc, e] = dg_loc[e]

            # Epilogue: direct coalesced STG.E.128 to DWPartials (zero SMEM reduction!).
            if DW_SPLIT4:
                for e in T.vectorized(4):
                    DWPartials[bx, g_idx, vc, e] = dw_loc[e]
                for e in T.vectorized(4):
                    DWPartials[bx, g_idx, vc, 4 + e] = dw_loc[4 + e]
            else:
                for e in T.vectorized(VEC):
                    DWPartials[bx, g_idx, vc, e] = dw_loc[e]

    return rms_norm_gated_bwd_group_pack_pure


def build_rms_norm_gated_fwd_full_group_pure(
    *,
    ng: int,
    g: int,
    gv: int,
    vec: int,
    bv: int,
    ht: int,
    has_gate: bool,
    use_silu: bool,
    norm_before_gate: bool,
    rms_norm: bool,
    save_stats: bool,
    eps_f: float,
    x_ts: str,
    g_ts: str,
    w_ts: str,
):
    """Build 128-bit pure-``T.vectorized`` ``(NG, bx)`` full-group ``RMSNormGated`` forward (``HT in {1, 2, 3}``)."""
    accum = "float32"
    NG = int(ng)
    G_f = float(g)
    GV = int(gv)
    VEC = int(vec)
    BV = int(bv)
    HT = int(ht)
    NUM_WARPS = BV // 32
    HAS_T1 = HT >= 2
    HAS_T2 = HT >= 3
    HAS_GATE = bool(has_gate)
    USE_SILU = bool(use_silu)
    GATE_BEFORE_NORM = HAS_GATE and (not bool(norm_before_gate))
    GATE_AFTER_NORM = HAS_GATE and bool(norm_before_gate)
    RMS_NORM = bool(rms_norm)
    SAVE_STATS = bool(save_stats)
    SAVE_MEAN = SAVE_STATS and (not RMS_NORM)
    X_IS_F32 = x_ts == accum
    W_SPLIT4 = (VEC == 8) and (w_ts == accum)
    G_SPLIT4 = (VEC == 8) and (g_ts == accum)
    RPC = 4

    N = tilelang_dynamic("N", "int32")
    GATE_N = N if HAS_GATE else 1
    GATE_NG = NG if HAS_GATE else 1
    GATE_GV = GV if HAS_GATE else 1
    GATE_VEC = VEC if HAS_GATE else 1
    RSTD_N = N if SAVE_STATS else 1
    RSTD_G = NG if SAVE_STATS else 1
    MEAN_N = N if SAVE_MEAN else 1
    MEAN_G = NG if SAVE_MEAN else 1

    @T.prim_func
    def rms_norm_gated_fwd_full_group_pure(
        X: T.Tensor((N, NG, GV, VEC), x_ts),
        Gate: T.Tensor((GATE_N, GATE_NG, GATE_GV, GATE_VEC), g_ts),
        Weight: T.Tensor((NG, GV, VEC), w_ts),
        Out: T.Tensor((N, NG, GV, VEC), x_ts),
        Rstd: T.Tensor((RSTD_N, RSTD_G), accum),
        Mean: T.Tensor((MEAN_N, MEAN_G), accum),
    ):
        with T.Kernel(T.ceildiv(N, RPC) * NG, threads=BV) as pid:
            g_idx = pid % NG
            bx = pid // NG
            tid = T.get_thread_binding(0)
            v0 = tid
            v1 = BV + tid
            v2 = 2 * BV + tid

            s_red = T.alloc_shared((1, BV), accum)
            s_w0 = T.alloc_shared((1, 33), accum)
            stat_sh = T.alloc_shared((1,), accum)
            if not RMS_NORM:
                mean_sh = T.alloc_shared((1,), accum)

            w0 = T.alloc_local((VEC,), w_ts)
            if HAS_T1:
                w1 = T.alloc_local((VEC,), w_ts)
            if HAS_T2:
                w2 = T.alloc_local((VEC,), w_ts)

            if GATE_BEFORE_NORM:
                u0 = T.alloc_local((VEC,), accum)
                if HAS_T1:
                    u1 = T.alloc_local((VEC,), accum)
                if HAS_T2:
                    u2 = T.alloc_local((VEC,), accum)
                x_tmp = T.alloc_local((VEC,), x_ts)
                g_tmp = T.alloc_local((VEC,), g_ts)
            else:
                x0 = T.alloc_local((VEC,), x_ts)
                if HAS_T1:
                    x1 = T.alloc_local((VEC,), x_ts)
                if HAS_T2:
                    x2 = T.alloc_local((VEC,), x_ts)
                if GATE_AFTER_NORM:
                    g_tmp = T.alloc_local((VEC,), g_ts)
                else:
                    _g_ref = T.alloc_local((1,), g_ts)
                    _g_ref[0] = Gate[0, 0, 0, 0]
            out_loc = T.alloc_local((VEC,), x_ts)

            r0 = T.alloc_var("int32")
            sr0 = T.alloc_var("int32")
            s0 = T.alloc_var(accum)
            xv = T.alloc_var(accum)
            gv_v = T.alloc_var(accum)
            sig_v = T.alloc_var(accum)
            uv = T.alloc_var(accum)
            acc_w = T.alloc_var(accum)
            acc0 = T.alloc_var(accum)
            acc1 = T.alloc_var(accum)
            acc2 = T.alloc_var(accum)
            acc3 = T.alloc_var(accum)
            inv0 = T.alloc_var(accum)
            mean0 = T.alloc_var(accum)
            raw_v = T.alloc_var(accum)
            val_b = T.alloc_var(accum)
            val_o = T.alloc_var(accum)

            if not SAVE_STATS:
                if (g_idx == 0) & (bx == 0) & (tid == 0):
                    Rstd[0, 0] = 0.0
            if not SAVE_MEAN:
                if (g_idx == 0) & (bx == 0) & (tid == 0):
                    Mean[0, 0] = 0.0

            if v0 < GV:
                if W_SPLIT4:
                    for e in T.vectorized(4):
                        w0[e] = Weight[g_idx, v0, e]
                    for e in T.vectorized(4):
                        w0[4 + e] = Weight[g_idx, v0, 4 + e]
                else:
                    for e in T.vectorized(VEC):
                        w0[e] = Weight[g_idx, v0, e]
            if HAS_T1:
                if v1 < GV:
                    if W_SPLIT4:
                        for e in T.vectorized(4):
                            w1[e] = Weight[g_idx, v1, e]
                        for e in T.vectorized(4):
                            w1[4 + e] = Weight[g_idx, v1, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            w1[e] = Weight[g_idx, v1, e]
            if HAS_T2:
                if v2 < GV:
                    if W_SPLIT4:
                        for e in T.vectorized(4):
                            w2[e] = Weight[g_idx, v2, e]
                        for e in T.vectorized(4):
                            w2[4 + e] = Weight[g_idx, v2, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            w2[e] = Weight[g_idx, v2, e]

            for r_off in T.serial(RPC):
                r0 = bx * RPC + r_off
                sr0 = T.min(r0, N - 1)
                s0 = 0.0

                if GATE_BEFORE_NORM:
                    if v0 < GV:
                        for e in T.vectorized(VEC):
                            x_tmp[e] = X[sr0, g_idx, v0, e]
                        if G_SPLIT4:
                            for e in T.vectorized(4):
                                g_tmp[e] = Gate[sr0, g_idx, v0, e]
                            for e in T.vectorized(4):
                                g_tmp[4 + e] = Gate[sr0, g_idx, v0, 4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                g_tmp[e] = Gate[sr0, g_idx, v0, e]
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x_tmp[e])
                            gv_v = T.Cast(accum, g_tmp[e])
                            sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                            if USE_SILU:
                                uv = xv * (gv_v * sig_v)
                            else:
                                uv = xv * sig_v
                            u0[e] = uv
                            if RMS_NORM:
                                s0 = s0 + uv * uv
                            else:
                                s0 = s0 + uv
                    if HAS_T1:
                        if v1 < GV:
                            for e in T.vectorized(VEC):
                                x_tmp[e] = X[sr0, g_idx, v1, e]
                            if G_SPLIT4:
                                for e in T.vectorized(4):
                                    g_tmp[e] = Gate[sr0, g_idx, v1, e]
                                for e in T.vectorized(4):
                                    g_tmp[4 + e] = Gate[sr0, g_idx, v1, 4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    g_tmp[e] = Gate[sr0, g_idx, v1, e]
                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x_tmp[e])
                                gv_v = T.Cast(accum, g_tmp[e])
                                sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                                if USE_SILU:
                                    uv = xv * (gv_v * sig_v)
                                else:
                                    uv = xv * sig_v
                                u1[e] = uv
                                if RMS_NORM:
                                    s0 = s0 + uv * uv
                                else:
                                    s0 = s0 + uv
                    if HAS_T2:
                        if v2 < GV:
                            for e in T.vectorized(VEC):
                                x_tmp[e] = X[sr0, g_idx, v2, e]
                            if G_SPLIT4:
                                for e in T.vectorized(4):
                                    g_tmp[e] = Gate[sr0, g_idx, v2, e]
                                for e in T.vectorized(4):
                                    g_tmp[4 + e] = Gate[sr0, g_idx, v2, 4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    g_tmp[e] = Gate[sr0, g_idx, v2, e]
                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x_tmp[e])
                                gv_v = T.Cast(accum, g_tmp[e])
                                sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                                if USE_SILU:
                                    uv = xv * (gv_v * sig_v)
                                else:
                                    uv = xv * sig_v
                                u2[e] = uv
                                if RMS_NORM:
                                    s0 = s0 + uv * uv
                                else:
                                    s0 = s0 + uv
                else:
                    if v0 < GV:
                        for e in T.vectorized(VEC):
                            x0[e] = X[sr0, g_idx, v0, e]
                    if HAS_T1:
                        if v1 < GV:
                            for e in T.vectorized(VEC):
                                x1[e] = X[sr0, g_idx, v1, e]
                    if HAS_T2:
                        if v2 < GV:
                            for e in T.vectorized(VEC):
                                x2[e] = X[sr0, g_idx, v2, e]
                    if v0 < GV:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x0[e])
                            if RMS_NORM:
                                s0 = s0 + xv * xv
                            else:
                                s0 = s0 + xv
                    if HAS_T1:
                        if v1 < GV:
                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x1[e])
                                if RMS_NORM:
                                    s0 = s0 + xv * xv
                                else:
                                    s0 = s0 + xv
                    if HAS_T2:
                        if v2 < GV:
                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x2[e])
                                if RMS_NORM:
                                    s0 = s0 + xv * xv
                                else:
                                    s0 = s0 + xv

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
                    if RMS_NORM:
                        inv0 = 1.0 / T.sqrt(((acc0 + acc1) + (acc2 + acc3)) / G_f + eps_f)
                        stat_sh[0] = inv0
                        if SAVE_STATS:
                            if r0 < N:
                                Rstd[r0, g_idx] = inv0
                    else:
                        mean0 = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                        mean_sh[0] = mean0
                        if SAVE_MEAN:
                            if r0 < N:
                                Mean[r0, g_idx] = mean0
                T.sync_threads()

                if not RMS_NORM:
                    mean0 = mean_sh[0]
                    s0 = 0.0
                    if v0 < GV:
                        for e in T.unroll(VEC):
                            if GATE_BEFORE_NORM:
                                raw_v = u0[e] - mean0
                            else:
                                raw_v = T.Cast(accum, x0[e]) - mean0
                            s0 = s0 + raw_v * raw_v
                    if HAS_T1:
                        if v1 < GV:
                            for e in T.unroll(VEC):
                                if GATE_BEFORE_NORM:
                                    raw_v = u1[e] - mean0
                                else:
                                    raw_v = T.Cast(accum, x1[e]) - mean0
                                s0 = s0 + raw_v * raw_v
                    if HAS_T2:
                        if v2 < GV:
                            for e in T.unroll(VEC):
                                if GATE_BEFORE_NORM:
                                    raw_v = u2[e] - mean0
                                else:
                                    raw_v = T.Cast(accum, x2[e]) - mean0
                                s0 = s0 + raw_v * raw_v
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
                        if SAVE_STATS:
                            if r0 < N:
                                Rstd[r0, g_idx] = inv0
                    T.sync_threads()

                inv0 = stat_sh[0]
                mean0 = 0.0
                if not RMS_NORM:
                    mean0 = mean_sh[0]

                if r0 < N:
                    if v0 < GV:
                        if GATE_AFTER_NORM:
                            if G_SPLIT4:
                                for e in T.vectorized(4):
                                    g_tmp[e] = Gate[r0, g_idx, v0, e]
                                for e in T.vectorized(4):
                                    g_tmp[4 + e] = Gate[r0, g_idx, v0, 4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    g_tmp[e] = Gate[r0, g_idx, v0, e]
                        for e in T.unroll(VEC):
                            if GATE_BEFORE_NORM:
                                raw_v = u0[e]
                            else:
                                raw_v = T.Cast(accum, x0[e])
                            if not RMS_NORM:
                                raw_v = raw_v - mean0
                            val_b = T.Cast(accum, w0[e]) * (raw_v * inv0)
                            if GATE_AFTER_NORM:
                                gv_v = T.Cast(accum, g_tmp[e])
                                sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                                if USE_SILU:
                                    val_o = val_b * (gv_v * sig_v)
                                else:
                                    val_o = val_b * sig_v
                            else:
                                val_o = val_b
                            if X_IS_F32:
                                out_loc[e] = val_o
                            else:
                                out_loc[e] = T.Cast(x_ts, val_o)
                        for e in T.vectorized(VEC):
                            Out[r0, g_idx, v0, e] = out_loc[e]

                    if HAS_T1:
                        if v1 < GV:
                            if GATE_AFTER_NORM:
                                if G_SPLIT4:
                                    for e in T.vectorized(4):
                                        g_tmp[e] = Gate[r0, g_idx, v1, e]
                                    for e in T.vectorized(4):
                                        g_tmp[4 + e] = Gate[r0, g_idx, v1, 4 + e]
                                else:
                                    for e in T.vectorized(VEC):
                                        g_tmp[e] = Gate[r0, g_idx, v1, e]
                            for e in T.unroll(VEC):
                                if GATE_BEFORE_NORM:
                                    raw_v = u1[e]
                                else:
                                    raw_v = T.Cast(accum, x1[e])
                                if not RMS_NORM:
                                    raw_v = raw_v - mean0
                                val_b = T.Cast(accum, w1[e]) * (raw_v * inv0)
                                if GATE_AFTER_NORM:
                                    gv_v = T.Cast(accum, g_tmp[e])
                                    sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                                    if USE_SILU:
                                        val_o = val_b * (gv_v * sig_v)
                                    else:
                                        val_o = val_b * sig_v
                                else:
                                    val_o = val_b
                                if X_IS_F32:
                                    out_loc[e] = val_o
                                else:
                                    out_loc[e] = T.Cast(x_ts, val_o)
                            for e in T.vectorized(VEC):
                                Out[r0, g_idx, v1, e] = out_loc[e]

                    if HAS_T2:
                        if v2 < GV:
                            if GATE_AFTER_NORM:
                                if G_SPLIT4:
                                    for e in T.vectorized(4):
                                        g_tmp[e] = Gate[r0, g_idx, v2, e]
                                    for e in T.vectorized(4):
                                        g_tmp[4 + e] = Gate[r0, g_idx, v2, 4 + e]
                                else:
                                    for e in T.vectorized(VEC):
                                        g_tmp[e] = Gate[r0, g_idx, v2, e]
                            for e in T.unroll(VEC):
                                if GATE_BEFORE_NORM:
                                    raw_v = u2[e]
                                else:
                                    raw_v = T.Cast(accum, x2[e])
                                if not RMS_NORM:
                                    raw_v = raw_v - mean0
                                val_b = T.Cast(accum, w2[e]) * (raw_v * inv0)
                                if GATE_AFTER_NORM:
                                    gv_v = T.Cast(accum, g_tmp[e])
                                    sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                                    if USE_SILU:
                                        val_o = val_b * (gv_v * sig_v)
                                    else:
                                        val_o = val_b * sig_v
                                else:
                                    val_o = val_b
                                if X_IS_F32:
                                    out_loc[e] = val_o
                                else:
                                    out_loc[e] = T.Cast(x_ts, val_o)
                            for e in T.vectorized(VEC):
                                Out[r0, g_idx, v2, e] = out_loc[e]

    return rms_norm_gated_fwd_full_group_pure


def build_rms_norm_gated_bwd_full_group_pure(
    *,
    ng: int,
    g: int,
    gv: int,
    vec: int,
    bv: int,
    ht: int,
    has_gate: bool,
    use_silu: bool,
    norm_before_gate: bool,
    rms_norm: bool,
    x_ts: str,
    g_ts: str,
    w_ts: str,
    dy_ts: str,
):
    """Build 128-bit pure-``T.vectorized`` ``(NG, PB)`` full-group ``RMSNormGated`` Stage-1 backward."""
    accum = "float32"
    NG = int(ng)
    G_f = float(g)
    GV = int(gv)
    VEC = int(vec)
    BV = int(bv)
    HT = int(ht)
    NUM_WARPS = BV // 32
    HAS_T1 = HT >= 2
    HAS_T2 = HT >= 3
    HAS_GATE = bool(has_gate)
    USE_SILU = bool(use_silu)
    GATE_BEFORE_NORM = HAS_GATE and (not bool(norm_before_gate))
    GATE_AFTER_NORM = HAS_GATE and bool(norm_before_gate)
    RMS_NORM = bool(rms_norm)
    X_IS_F32 = x_ts == accum
    G_IS_F32 = g_ts == accum
    W_SPLIT4 = (VEC == 8) and (w_ts == accum)
    G_SPLIT4 = (VEC == 8) and (g_ts == accum)
    DY_SPLIT4 = (VEC == 8) and (dy_ts == accum)
    DW_SPLIT4 = VEC == 8
    CACHE_SIG = GATE_BEFORE_NORM and (HT <= 2)

    N = tilelang_dynamic("N", "int32")
    PB = tilelang_dynamic("PB", "int32")
    GATE_N = N if HAS_GATE else 1
    GATE_NG = NG if HAS_GATE else 1
    GATE_GV = GV if HAS_GATE else 1
    GATE_VEC = VEC if HAS_GATE else 1
    MEAN_N = 1 if RMS_NORM else N
    MEAN_G = 1 if RMS_NORM else NG

    @T.prim_func
    def rms_norm_gated_bwd_full_group_pure(
        X: T.Tensor((N, NG, GV, VEC), x_ts),
        Gate: T.Tensor((GATE_N, GATE_NG, GATE_GV, GATE_VEC), g_ts),
        Weight: T.Tensor((NG, GV, VEC), w_ts),
        DY: T.Tensor((N, NG, GV, VEC), dy_ts),
        Rstd: T.Tensor((N, NG), accum),
        Mean: T.Tensor((MEAN_N, MEAN_G), accum),
        DX: T.Tensor((N, NG, GV, VEC), x_ts),
        DGate: T.Tensor((GATE_N, GATE_NG, GATE_GV, GATE_VEC), g_ts),
        DWPartials: T.Tensor((PB, NG, GV, VEC), accum),
    ):
        with T.Kernel(NG, PB, threads=BV) as (g_idx, bx):
            tid = T.get_thread_binding(0)
            v0 = tid
            v1 = BV + tid
            v2 = 2 * BV + tid

            s_red = T.alloc_shared((1, BV), accum)
            s_w0 = T.alloc_shared((1, 33), accum)
            stat_sh = T.alloc_shared((1,), accum)
            if not RMS_NORM:
                s_red0 = T.alloc_shared((1, BV), accum)
                s_w0_0 = T.alloc_shared((1, 33), accum)
                stat0_sh = T.alloc_shared((1,), accum)

            w0 = T.alloc_local((VEC,), w_ts)
            dw0 = T.alloc_local((VEC,), accum)
            x0 = T.alloc_local((VEC,), x_ts)
            if HAS_T1:
                w1 = T.alloc_local((VEC,), w_ts)
                dw1 = T.alloc_local((VEC,), accum)
                x1 = T.alloc_local((VEC,), x_ts)
            if HAS_T2:
                w2 = T.alloc_local((VEC,), w_ts)
                dw2 = T.alloc_local((VEC,), accum)
                x2 = T.alloc_local((VEC,), x_ts)

            if GATE_BEFORE_NORM:
                g0_loc = T.alloc_local((VEC,), g_ts)
                dy0 = T.alloc_local((VEC,), dy_ts)
                if CACHE_SIG:
                    sig0 = T.alloc_local((VEC,), accum)
                if HAS_T1:
                    g1_loc = T.alloc_local((VEC,), g_ts)
                    dy1 = T.alloc_local((VEC,), dy_ts)
                    if CACHE_SIG:
                        sig1 = T.alloc_local((VEC,), accum)
                if HAS_T2:
                    g2_loc = T.alloc_local((VEC,), g_ts)
                    dy2 = T.alloc_local((VEC,), dy_ts)
                dg_loc = T.alloc_local((VEC,), g_ts)
            elif GATE_AFTER_NORM:
                dz0 = T.alloc_local((VEC,), accum)
                if HAS_T1:
                    dz1 = T.alloc_local((VEC,), accum)
                if HAS_T2:
                    dz2 = T.alloc_local((VEC,), accum)
                g_tmp = T.alloc_local((VEC,), g_ts)
                dy_tmp = T.alloc_local((VEC,), dy_ts)
                dg_loc = T.alloc_local((VEC,), g_ts)
            else:
                dy0 = T.alloc_local((VEC,), dy_ts)
                if HAS_T1:
                    dy1 = T.alloc_local((VEC,), dy_ts)
                if HAS_T2:
                    dy2 = T.alloc_local((VEC,), dy_ts)
                _g_ref = T.alloc_local((1,), g_ts)
                _g_ref[0] = Gate[0, 0, 0, 0]
                if (g_idx == 0) & (bx == 0) & (tid == 0):
                    DGate[0, 0, 0, 0] = _g_ref[0]
            if RMS_NORM:
                _m_ref = T.alloc_local((1,), accum)
                _m_ref[0] = Mean[0, 0]
            dx_loc = T.alloc_local((VEC,), x_ts)

            r_v = T.alloc_var("int32")
            rstd_v = T.alloc_var(accum)
            mean_v = T.alloc_var(accum)
            dot_v = T.alloc_var(accum)
            sum0_v = T.alloc_var(accum)
            xv = T.alloc_var(accum)
            gv_v = T.alloc_var(accum)
            dyv = T.alloc_var(accum)
            wv = T.alloc_var(accum)
            sig_v = T.alloc_var(accum)
            g_act = T.alloc_var(accum)
            g_prime = T.alloc_var(accum)
            xh = T.alloc_var(accum)
            dz_v = T.alloc_var(accum)
            d_xhat = T.alloc_var(accum)
            dg_v = T.alloc_var(accum)
            du_v = T.alloc_var(accum)
            dx_v = T.alloc_var(accum)
            c1_v = T.alloc_var(accum)
            c0_v = T.alloc_var(accum)
            acc_w = T.alloc_var(accum)
            acc0 = T.alloc_var(accum)
            acc1 = T.alloc_var(accum)
            acc2 = T.alloc_var(accum)
            acc3 = T.alloc_var(accum)

            for e in T.unroll(VEC):
                dw0[e] = 0.0
                if HAS_T1:
                    dw1[e] = 0.0
                if HAS_T2:
                    dw2[e] = 0.0

            if v0 < GV:
                if W_SPLIT4:
                    for e in T.vectorized(4):
                        w0[e] = Weight[g_idx, v0, e]
                    for e in T.vectorized(4):
                        w0[4 + e] = Weight[g_idx, v0, 4 + e]
                else:
                    for e in T.vectorized(VEC):
                        w0[e] = Weight[g_idx, v0, e]
            if HAS_T1:
                if v1 < GV:
                    if W_SPLIT4:
                        for e in T.vectorized(4):
                            w1[e] = Weight[g_idx, v1, e]
                        for e in T.vectorized(4):
                            w1[4 + e] = Weight[g_idx, v1, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            w1[e] = Weight[g_idx, v1, e]
            if HAS_T2:
                if v2 < GV:
                    if W_SPLIT4:
                        for e in T.vectorized(4):
                            w2[e] = Weight[g_idx, v2, e]
                        for e in T.vectorized(4):
                            w2[4 + e] = Weight[g_idx, v2, 4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            w2[e] = Weight[g_idx, v2, e]

            base_rows = N // PB
            rem_rows = N % PB
            r_start = bx * base_rows + T.min(bx, rem_rows)
            r_count = base_rows + T.if_then_else(bx < rem_rows, 1, 0)

            for step in T.serial(r_count):
                r_v = r_start + step
                rstd_v = Rstd[r_v, g_idx]
                mean_v = 0.0
                if not RMS_NORM:
                    mean_v = Mean[r_v, g_idx]
                dot_v = 0.0
                sum0_v = 0.0

                if GATE_BEFORE_NORM:
                    if v0 < GV:
                        for e in T.vectorized(VEC):
                            x0[e] = X[r_v, g_idx, v0, e]
                        if G_SPLIT4:
                            for e in T.vectorized(4):
                                g0_loc[e] = Gate[r_v, g_idx, v0, e]
                            for e in T.vectorized(4):
                                g0_loc[4 + e] = Gate[r_v, g_idx, v0, 4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                g0_loc[e] = Gate[r_v, g_idx, v0, e]
                        if DY_SPLIT4:
                            for e in T.vectorized(4):
                                dy0[e] = DY[r_v, g_idx, v0, e]
                            for e in T.vectorized(4):
                                dy0[4 + e] = DY[r_v, g_idx, v0, 4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                dy0[e] = DY[r_v, g_idx, v0, e]
                    if HAS_T1:
                        if v1 < GV:
                            for e in T.vectorized(VEC):
                                x1[e] = X[r_v, g_idx, v1, e]
                            if G_SPLIT4:
                                for e in T.vectorized(4):
                                    g1_loc[e] = Gate[r_v, g_idx, v1, e]
                                for e in T.vectorized(4):
                                    g1_loc[4 + e] = Gate[r_v, g_idx, v1, 4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    g1_loc[e] = Gate[r_v, g_idx, v1, e]
                            if DY_SPLIT4:
                                for e in T.vectorized(4):
                                    dy1[e] = DY[r_v, g_idx, v1, e]
                                for e in T.vectorized(4):
                                    dy1[4 + e] = DY[r_v, g_idx, v1, 4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    dy1[e] = DY[r_v, g_idx, v1, e]
                    if HAS_T2:
                        if v2 < GV:
                            for e in T.vectorized(VEC):
                                x2[e] = X[r_v, g_idx, v2, e]
                            if G_SPLIT4:
                                for e in T.vectorized(4):
                                    g2_loc[e] = Gate[r_v, g_idx, v2, e]
                                for e in T.vectorized(4):
                                    g2_loc[4 + e] = Gate[r_v, g_idx, v2, 4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    g2_loc[e] = Gate[r_v, g_idx, v2, e]
                            if DY_SPLIT4:
                                for e in T.vectorized(4):
                                    dy2[e] = DY[r_v, g_idx, v2, e]
                                for e in T.vectorized(4):
                                    dy2[4 + e] = DY[r_v, g_idx, v2, 4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    dy2[e] = DY[r_v, g_idx, v2, e]

                    if v0 < GV:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x0[e])
                            gv_v = T.Cast(accum, g0_loc[e])
                            dyv = T.Cast(accum, dy0[e])
                            wv = T.Cast(accum, w0[e])
                            sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                            if CACHE_SIG:
                                sig0[e] = sig_v
                            if USE_SILU:
                                g_act = gv_v * sig_v
                            else:
                                g_act = sig_v
                            if RMS_NORM:
                                xh = (xv * g_act) * rstd_v
                            else:
                                xh = (xv * g_act - mean_v) * rstd_v
                            dw0[e] = dw0[e] + dyv * xh
                            d_xhat = dyv * wv
                            dot_v = dot_v + d_xhat * xh
                            if not RMS_NORM:
                                sum0_v = sum0_v + d_xhat
                    if HAS_T1:
                        if v1 < GV:
                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x1[e])
                                gv_v = T.Cast(accum, g1_loc[e])
                                dyv = T.Cast(accum, dy1[e])
                                wv = T.Cast(accum, w1[e])
                                sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                                if CACHE_SIG:
                                    sig1[e] = sig_v
                                if USE_SILU:
                                    g_act = gv_v * sig_v
                                else:
                                    g_act = sig_v
                                if RMS_NORM:
                                    xh = (xv * g_act) * rstd_v
                                else:
                                    xh = (xv * g_act - mean_v) * rstd_v
                                dw1[e] = dw1[e] + dyv * xh
                                d_xhat = dyv * wv
                                dot_v = dot_v + d_xhat * xh
                                if not RMS_NORM:
                                    sum0_v = sum0_v + d_xhat
                    if HAS_T2:
                        if v2 < GV:
                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x2[e])
                                gv_v = T.Cast(accum, g2_loc[e])
                                dyv = T.Cast(accum, dy2[e])
                                wv = T.Cast(accum, w2[e])
                                sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                                if USE_SILU:
                                    g_act = gv_v * sig_v
                                else:
                                    g_act = sig_v
                                if RMS_NORM:
                                    xh = (xv * g_act) * rstd_v
                                else:
                                    xh = (xv * g_act - mean_v) * rstd_v
                                dw2[e] = dw2[e] + dyv * xh
                                d_xhat = dyv * wv
                                dot_v = dot_v + d_xhat * xh
                                if not RMS_NORM:
                                    sum0_v = sum0_v + d_xhat
                elif GATE_AFTER_NORM:
                    if v0 < GV:
                        for e in T.vectorized(VEC):
                            x0[e] = X[r_v, g_idx, v0, e]
                        if G_SPLIT4:
                            for e in T.vectorized(4):
                                g_tmp[e] = Gate[r_v, g_idx, v0, e]
                            for e in T.vectorized(4):
                                g_tmp[4 + e] = Gate[r_v, g_idx, v0, 4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                g_tmp[e] = Gate[r_v, g_idx, v0, e]
                        if DY_SPLIT4:
                            for e in T.vectorized(4):
                                dy_tmp[e] = DY[r_v, g_idx, v0, e]
                            for e in T.vectorized(4):
                                dy_tmp[4 + e] = DY[r_v, g_idx, v0, 4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                dy_tmp[e] = DY[r_v, g_idx, v0, e]
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x0[e])
                            gv_v = T.Cast(accum, g_tmp[e])
                            dyv = T.Cast(accum, dy_tmp[e])
                            wv = T.Cast(accum, w0[e])
                            if RMS_NORM:
                                xh = xv * rstd_v
                            else:
                                xh = (xv - mean_v) * rstd_v
                            sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                            if USE_SILU:
                                g_act = gv_v * sig_v
                                g_prime = sig_v * (1.0 + gv_v * (1.0 - sig_v))
                            else:
                                g_act = sig_v
                                g_prime = sig_v * (1.0 - sig_v)
                            dg_v = dyv * (wv * xh) * g_prime
                            if G_IS_F32:
                                dg_loc[e] = dg_v
                            else:
                                dg_loc[e] = T.Cast(g_ts, dg_v)
                            dz_v = dyv * g_act
                            dz0[e] = dz_v
                            dw0[e] = dw0[e] + dz_v * xh
                            d_xhat = dz_v * wv
                            dot_v = dot_v + d_xhat * xh
                            if not RMS_NORM:
                                sum0_v = sum0_v + d_xhat
                        if G_SPLIT4:
                            for e in T.vectorized(4):
                                DGate[r_v, g_idx, v0, e] = dg_loc[e]
                            for e in T.vectorized(4):
                                DGate[r_v, g_idx, v0, 4 + e] = dg_loc[4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                DGate[r_v, g_idx, v0, e] = dg_loc[e]
                    if HAS_T1:
                        if v1 < GV:
                            for e in T.vectorized(VEC):
                                x1[e] = X[r_v, g_idx, v1, e]
                            if G_SPLIT4:
                                for e in T.vectorized(4):
                                    g_tmp[e] = Gate[r_v, g_idx, v1, e]
                                for e in T.vectorized(4):
                                    g_tmp[4 + e] = Gate[r_v, g_idx, v1, 4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    g_tmp[e] = Gate[r_v, g_idx, v1, e]
                            if DY_SPLIT4:
                                for e in T.vectorized(4):
                                    dy_tmp[e] = DY[r_v, g_idx, v1, e]
                                for e in T.vectorized(4):
                                    dy_tmp[4 + e] = DY[r_v, g_idx, v1, 4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    dy_tmp[e] = DY[r_v, g_idx, v1, e]
                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x1[e])
                                gv_v = T.Cast(accum, g_tmp[e])
                                dyv = T.Cast(accum, dy_tmp[e])
                                wv = T.Cast(accum, w1[e])
                                if RMS_NORM:
                                    xh = xv * rstd_v
                                else:
                                    xh = (xv - mean_v) * rstd_v
                                sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                                if USE_SILU:
                                    g_act = gv_v * sig_v
                                    g_prime = sig_v * (1.0 + gv_v * (1.0 - sig_v))
                                else:
                                    g_act = sig_v
                                    g_prime = sig_v * (1.0 - sig_v)
                                dg_v = dyv * (wv * xh) * g_prime
                                if G_IS_F32:
                                    dg_loc[e] = dg_v
                                else:
                                    dg_loc[e] = T.Cast(g_ts, dg_v)
                                dz_v = dyv * g_act
                                dz1[e] = dz_v
                                dw1[e] = dw1[e] + dz_v * xh
                                d_xhat = dz_v * wv
                                dot_v = dot_v + d_xhat * xh
                                if not RMS_NORM:
                                    sum0_v = sum0_v + d_xhat
                            if G_SPLIT4:
                                for e in T.vectorized(4):
                                    DGate[r_v, g_idx, v1, e] = dg_loc[e]
                                for e in T.vectorized(4):
                                    DGate[r_v, g_idx, v1, 4 + e] = dg_loc[4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    DGate[r_v, g_idx, v1, e] = dg_loc[e]
                    if HAS_T2:
                        if v2 < GV:
                            for e in T.vectorized(VEC):
                                x2[e] = X[r_v, g_idx, v2, e]
                            if G_SPLIT4:
                                for e in T.vectorized(4):
                                    g_tmp[e] = Gate[r_v, g_idx, v2, e]
                                for e in T.vectorized(4):
                                    g_tmp[4 + e] = Gate[r_v, g_idx, v2, 4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    g_tmp[e] = Gate[r_v, g_idx, v2, e]
                            if DY_SPLIT4:
                                for e in T.vectorized(4):
                                    dy_tmp[e] = DY[r_v, g_idx, v2, e]
                                for e in T.vectorized(4):
                                    dy_tmp[4 + e] = DY[r_v, g_idx, v2, 4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    dy_tmp[e] = DY[r_v, g_idx, v2, e]
                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x2[e])
                                gv_v = T.Cast(accum, g_tmp[e])
                                dyv = T.Cast(accum, dy_tmp[e])
                                wv = T.Cast(accum, w2[e])
                                if RMS_NORM:
                                    xh = xv * rstd_v
                                else:
                                    xh = (xv - mean_v) * rstd_v
                                sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                                if USE_SILU:
                                    g_act = gv_v * sig_v
                                    g_prime = sig_v * (1.0 + gv_v * (1.0 - sig_v))
                                else:
                                    g_act = sig_v
                                    g_prime = sig_v * (1.0 - sig_v)
                                dg_v = dyv * (wv * xh) * g_prime
                                if G_IS_F32:
                                    dg_loc[e] = dg_v
                                else:
                                    dg_loc[e] = T.Cast(g_ts, dg_v)
                                dz_v = dyv * g_act
                                dz2[e] = dz_v
                                dw2[e] = dw2[e] + dz_v * xh
                                d_xhat = dz_v * wv
                                dot_v = dot_v + d_xhat * xh
                                if not RMS_NORM:
                                    sum0_v = sum0_v + d_xhat
                            if G_SPLIT4:
                                for e in T.vectorized(4):
                                    DGate[r_v, g_idx, v2, e] = dg_loc[e]
                                for e in T.vectorized(4):
                                    DGate[r_v, g_idx, v2, 4 + e] = dg_loc[4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    DGate[r_v, g_idx, v2, e] = dg_loc[e]
                else:
                    if v0 < GV:
                        for e in T.vectorized(VEC):
                            x0[e] = X[r_v, g_idx, v0, e]
                        if DY_SPLIT4:
                            for e in T.vectorized(4):
                                dy0[e] = DY[r_v, g_idx, v0, e]
                            for e in T.vectorized(4):
                                dy0[4 + e] = DY[r_v, g_idx, v0, 4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                dy0[e] = DY[r_v, g_idx, v0, e]
                    if HAS_T1:
                        if v1 < GV:
                            for e in T.vectorized(VEC):
                                x1[e] = X[r_v, g_idx, v1, e]
                            if DY_SPLIT4:
                                for e in T.vectorized(4):
                                    dy1[e] = DY[r_v, g_idx, v1, e]
                                for e in T.vectorized(4):
                                    dy1[4 + e] = DY[r_v, g_idx, v1, 4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    dy1[e] = DY[r_v, g_idx, v1, e]
                    if HAS_T2:
                        if v2 < GV:
                            for e in T.vectorized(VEC):
                                x2[e] = X[r_v, g_idx, v2, e]
                            if DY_SPLIT4:
                                for e in T.vectorized(4):
                                    dy2[e] = DY[r_v, g_idx, v2, e]
                                for e in T.vectorized(4):
                                    dy2[4 + e] = DY[r_v, g_idx, v2, 4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    dy2[e] = DY[r_v, g_idx, v2, e]
                    if v0 < GV:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x0[e])
                            dyv = T.Cast(accum, dy0[e])
                            wv = T.Cast(accum, w0[e])
                            if RMS_NORM:
                                xh = xv * rstd_v
                            else:
                                xh = (xv - mean_v) * rstd_v
                            dw0[e] = dw0[e] + dyv * xh
                            d_xhat = dyv * wv
                            dot_v = dot_v + d_xhat * xh
                            if not RMS_NORM:
                                sum0_v = sum0_v + d_xhat
                    if HAS_T1:
                        if v1 < GV:
                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x1[e])
                                dyv = T.Cast(accum, dy1[e])
                                wv = T.Cast(accum, w1[e])
                                if RMS_NORM:
                                    xh = xv * rstd_v
                                else:
                                    xh = (xv - mean_v) * rstd_v
                                dw1[e] = dw1[e] + dyv * xh
                                d_xhat = dyv * wv
                                dot_v = dot_v + d_xhat * xh
                                if not RMS_NORM:
                                    sum0_v = sum0_v + d_xhat
                    if HAS_T2:
                        if v2 < GV:
                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x2[e])
                                dyv = T.Cast(accum, dy2[e])
                                wv = T.Cast(accum, w2[e])
                                if RMS_NORM:
                                    xh = xv * rstd_v
                                else:
                                    xh = (xv - mean_v) * rstd_v
                                dw2[e] = dw2[e] + dyv * xh
                                d_xhat = dyv * wv
                                dot_v = dot_v + d_xhat * xh
                                if not RMS_NORM:
                                    sum0_v = sum0_v + d_xhat

                s_red[0, tid] = dot_v
                if not RMS_NORM:
                    s_red0[0, tid] = sum0_v
                T.sync_threads()
                if tid < 32:
                    acc_w = 0.0
                    for w_i in T.unroll(NUM_WARPS):
                        acc_w = acc_w + s_red[0, w_i * 32 + tid]
                    s_w0[0, tid] = acc_w
                    if not RMS_NORM:
                        acc_w = 0.0
                        for w_i in T.unroll(NUM_WARPS):
                            acc_w = acc_w + s_red0[0, w_i * 32 + tid]
                        s_w0_0[0, tid] = acc_w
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
                    if not RMS_NORM:
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(8):
                            acc0 = acc0 + s_w0_0[0, k * 4 + 0]
                            acc1 = acc1 + s_w0_0[0, k * 4 + 1]
                            acc2 = acc2 + s_w0_0[0, k * 4 + 2]
                            acc3 = acc3 + s_w0_0[0, k * 4 + 3]
                        stat0_sh[0] = ((acc0 + acc1) + (acc2 + acc3)) / G_f
                T.sync_threads()

                c1_v = stat_sh[0]
                c0_v = 0.0
                if not RMS_NORM:
                    c0_v = stat0_sh[0]

                if v0 < GV:
                    for e in T.unroll(VEC):
                        xv = T.Cast(accum, x0[e])
                        wv = T.Cast(accum, w0[e])
                        if GATE_BEFORE_NORM:
                            gv_v = T.Cast(accum, g0_loc[e])
                            dyv = T.Cast(accum, dy0[e])
                            if CACHE_SIG:
                                sig_v = sig0[e]
                            else:
                                sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                            if USE_SILU:
                                g_act = gv_v * sig_v
                                g_prime = sig_v * (1.0 + gv_v * (1.0 - sig_v))
                            else:
                                g_act = sig_v
                                g_prime = sig_v * (1.0 - sig_v)
                            if RMS_NORM:
                                xh = (xv * g_act) * rstd_v
                                du_v = rstd_v * (dyv * wv - xh * c1_v)
                            else:
                                xh = (xv * g_act - mean_v) * rstd_v
                                du_v = rstd_v * (dyv * wv - c0_v - xh * c1_v)
                            dx_v = du_v * g_act
                            dg_v = du_v * xv * g_prime
                            if G_IS_F32:
                                dg_loc[e] = dg_v
                            else:
                                dg_loc[e] = T.Cast(g_ts, dg_v)
                        else:
                            if RMS_NORM:
                                xh = xv * rstd_v
                            else:
                                xh = (xv - mean_v) * rstd_v
                            if GATE_AFTER_NORM:
                                dz_v = dz0[e]
                            else:
                                dz_v = T.Cast(accum, dy0[e])
                            if RMS_NORM:
                                dx_v = rstd_v * (dz_v * wv - xh * c1_v)
                            else:
                                dx_v = rstd_v * (dz_v * wv - c0_v - xh * c1_v)
                        if X_IS_F32:
                            dx_loc[e] = dx_v
                        else:
                            dx_loc[e] = T.Cast(x_ts, dx_v)
                    for e in T.vectorized(VEC):
                        DX[r_v, g_idx, v0, e] = dx_loc[e]
                    if GATE_BEFORE_NORM:
                        if G_SPLIT4:
                            for e in T.vectorized(4):
                                DGate[r_v, g_idx, v0, e] = dg_loc[e]
                            for e in T.vectorized(4):
                                DGate[r_v, g_idx, v0, 4 + e] = dg_loc[4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                DGate[r_v, g_idx, v0, e] = dg_loc[e]

                if HAS_T1:
                    if v1 < GV:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x1[e])
                            wv = T.Cast(accum, w1[e])
                            if GATE_BEFORE_NORM:
                                gv_v = T.Cast(accum, g1_loc[e])
                                dyv = T.Cast(accum, dy1[e])
                                if CACHE_SIG:
                                    sig_v = sig1[e]
                                else:
                                    sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                                if USE_SILU:
                                    g_act = gv_v * sig_v
                                    g_prime = sig_v * (1.0 + gv_v * (1.0 - sig_v))
                                else:
                                    g_act = sig_v
                                    g_prime = sig_v * (1.0 - sig_v)
                                if RMS_NORM:
                                    xh = (xv * g_act) * rstd_v
                                    du_v = rstd_v * (dyv * wv - xh * c1_v)
                                else:
                                    xh = (xv * g_act - mean_v) * rstd_v
                                    du_v = rstd_v * (dyv * wv - c0_v - xh * c1_v)
                                dx_v = du_v * g_act
                                dg_v = du_v * xv * g_prime
                                if G_IS_F32:
                                    dg_loc[e] = dg_v
                                else:
                                    dg_loc[e] = T.Cast(g_ts, dg_v)
                            else:
                                if RMS_NORM:
                                    xh = xv * rstd_v
                                else:
                                    xh = (xv - mean_v) * rstd_v
                                if GATE_AFTER_NORM:
                                    dz_v = dz1[e]
                                else:
                                    dz_v = T.Cast(accum, dy1[e])
                                if RMS_NORM:
                                    dx_v = rstd_v * (dz_v * wv - xh * c1_v)
                                else:
                                    dx_v = rstd_v * (dz_v * wv - c0_v - xh * c1_v)
                            if X_IS_F32:
                                dx_loc[e] = dx_v
                            else:
                                dx_loc[e] = T.Cast(x_ts, dx_v)
                        for e in T.vectorized(VEC):
                            DX[r_v, g_idx, v1, e] = dx_loc[e]
                        if GATE_BEFORE_NORM:
                            if G_SPLIT4:
                                for e in T.vectorized(4):
                                    DGate[r_v, g_idx, v1, e] = dg_loc[e]
                                for e in T.vectorized(4):
                                    DGate[r_v, g_idx, v1, 4 + e] = dg_loc[4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    DGate[r_v, g_idx, v1, e] = dg_loc[e]

                if HAS_T2:
                    if v2 < GV:
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x2[e])
                            wv = T.Cast(accum, w2[e])
                            if GATE_BEFORE_NORM:
                                gv_v = T.Cast(accum, g2_loc[e])
                                dyv = T.Cast(accum, dy2[e])
                                sig_v = 1.0 / (1.0 + T.exp2((0.0 - gv_v) * _LOG2E))
                                if USE_SILU:
                                    g_act = gv_v * sig_v
                                    g_prime = sig_v * (1.0 + gv_v * (1.0 - sig_v))
                                else:
                                    g_act = sig_v
                                    g_prime = sig_v * (1.0 - sig_v)
                                if RMS_NORM:
                                    xh = (xv * g_act) * rstd_v
                                    du_v = rstd_v * (dyv * wv - xh * c1_v)
                                else:
                                    xh = (xv * g_act - mean_v) * rstd_v
                                    du_v = rstd_v * (dyv * wv - c0_v - xh * c1_v)
                                dx_v = du_v * g_act
                                dg_v = du_v * xv * g_prime
                                if G_IS_F32:
                                    dg_loc[e] = dg_v
                                else:
                                    dg_loc[e] = T.Cast(g_ts, dg_v)
                            else:
                                if RMS_NORM:
                                    xh = xv * rstd_v
                                else:
                                    xh = (xv - mean_v) * rstd_v
                                if GATE_AFTER_NORM:
                                    dz_v = dz2[e]
                                else:
                                    dz_v = T.Cast(accum, dy2[e])
                                if RMS_NORM:
                                    dx_v = rstd_v * (dz_v * wv - xh * c1_v)
                                else:
                                    dx_v = rstd_v * (dz_v * wv - c0_v - xh * c1_v)
                            if X_IS_F32:
                                dx_loc[e] = dx_v
                            else:
                                dx_loc[e] = T.Cast(x_ts, dx_v)
                        for e in T.vectorized(VEC):
                            DX[r_v, g_idx, v2, e] = dx_loc[e]
                        if GATE_BEFORE_NORM:
                            if G_SPLIT4:
                                for e in T.vectorized(4):
                                    DGate[r_v, g_idx, v2, e] = dg_loc[e]
                                for e in T.vectorized(4):
                                    DGate[r_v, g_idx, v2, 4 + e] = dg_loc[4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    DGate[r_v, g_idx, v2, e] = dg_loc[e]

            if v0 < GV:
                if DW_SPLIT4:
                    for e in T.vectorized(4):
                        DWPartials[bx, g_idx, v0, e] = dw0[e]
                    for e in T.vectorized(4):
                        DWPartials[bx, g_idx, v0, 4 + e] = dw0[4 + e]
                else:
                    for e in T.vectorized(VEC):
                        DWPartials[bx, g_idx, v0, e] = dw0[e]
            if HAS_T1:
                if v1 < GV:
                    if DW_SPLIT4:
                        for e in T.vectorized(4):
                            DWPartials[bx, g_idx, v1, e] = dw1[e]
                        for e in T.vectorized(4):
                            DWPartials[bx, g_idx, v1, 4 + e] = dw1[4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            DWPartials[bx, g_idx, v1, e] = dw1[e]
            if HAS_T2:
                if v2 < GV:
                    if DW_SPLIT4:
                        for e in T.vectorized(4):
                            DWPartials[bx, g_idx, v2, e] = dw2[e]
                        for e in T.vectorized(4):
                            DWPartials[bx, g_idx, v2, 4 + e] = dw2[4 + e]
                    else:
                        for e in T.vectorized(VEC):
                            DWPartials[bx, g_idx, v2, e] = dw2[e]

    return rms_norm_gated_bwd_full_group_pure


__all__ = (
    "build_rms_norm_gated_bwd_full_group_pure",
    "build_rms_norm_gated_bwd_group_pack_pure",
    "build_rms_norm_gated_bwd_multi_row_pure",
    "build_rms_norm_gated_fwd_full_group_pure",
    "build_rms_norm_gated_fwd_group_pack_pure",
    "build_rms_norm_gated_fwd_multi_row_pure",
    "resolve_gated_pure_vec_mode",
    "resolve_gated_pure_vec_row_blocks",
)
