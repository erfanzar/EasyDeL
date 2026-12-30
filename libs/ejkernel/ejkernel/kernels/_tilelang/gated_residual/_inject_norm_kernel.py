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

"""Blackwell SM100/SM103 128-bit TileLang kernels for fused ``gated_residual_inject_rms_norm``.

Fuses ``inject_streams(hyper, sublayer, weights)`` with the immediately following
grouped ``RMSNorm`` (the intra-layer ``attn -> mlp`` boundary in Qwen4-MoE / Qwen4-Exp):

1. Forward (:func:`make_gated_residual_inject_rms_norm_fwd_prim_func`):
   - Group-inner grid ``(HC, ceildiv(N, 4))`` so all ``HC`` streams of the same
     tokens launch simultaneously: ``Sublayer`` hits L2 ``HC`` times (read once
     from HBM) and ``Hyper`` / ``UpdatedHyper`` / ``Normed`` stream contiguously
     with zero inter-group DRAM row gaps.
   - Exact parity with unfused ``inject_streams`` -> ``RMSNorm``: rounds
     ``updated = Cast(hyper + sublayer * w)`` before computing ``rstd`` and
     ``normed`` in registers.
2. Backward (:func:`make_gated_residual_inject_rms_norm_bwd_prim_func` +
   :func:`make_gated_residual_dw_reduce_prim_func`):
   - Replaces ``rms_norm_bwd`` + XLA ``d_hyper_skip + d_hyper_norm`` add +
     ``inject_bwd`` with ONE Stage-1 persistent 128-bit kernel (plus a tiny
     Stage-2 ``dw_reduce``), cutting backward HBM traffic by 40% (``30H -> 18H``).
   - Uses the exact algebraic identity
     ``sum((ds + rstd*(dn*w - xh*c1)) * y) = sum((ds + rstd*dn*w)*y) - (rstd*c1)*sum(xh*y)``
     to compute both RMSNorm ``c1`` and ``dWeights`` in ONE 3-channel reduction.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local annotations cleanly. Contains zero ``ast.IfExp``,
    zero ``T.rsqrt``, and zero runtime ``if`` wrapping ``T.sync_threads()``.
"""

try:
    import tilelang.language as T
except ModuleNotFoundError:  # pragma: no cover - tilelang is optional on CPU/TPU hosts
    T = None

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

from ._kernel import _dtype_str, _pred_vec_layout


def _select_inject_rms_norm_layout(wv: int) -> tuple[int, int]:
    """Return ``(bv, ht)`` with 100%-active full-warp tiling for production widths."""
    if wv <= 32:
        return 32, 1
    if wv <= 64:
        return 64, 1
    if wv <= 128:
        return 128, 1
    if wv <= 160:
        return 160, 1
    if wv <= 192:
        return 192, 1
    if wv <= 256:
        return 256, 1
    if wv <= 320:
        return 160, 2
    if wv <= 384:
        return 192, 2
    if wv <= 512:
        return 256, 2
    return 256, 0


def _select_inject_rms_norm_bwd_layout(wv: int, hc: int = 4) -> tuple[int, int]:
    """Return ``(bv, ht)`` for fused Stage-1 backward.

    For ``HC == 4`` (Qwen4-MoE / Qwen4-Exp), keeps ``HT == 1`` up to ``WV <= 512``
    (``H <= 4096`` in bf16/fp16, ``H <= 2048`` in fp32) with full-warp CTA sizes
    ``BV in {32, 64, 128, 160, 192, 256, 320, 384, 512}``. Keeping ``HT == 1``
    eliminates ``HT == 2`` register spills at ``H=2560/3072`` and allows all 4
    stream weight-gradient accumulators to stay 100% register-resident (zero
    ``dw_sh`` SMEM RMWs and zero global ``DWPartials`` RMWs).
    """
    if int(hc) == 4:
        if wv <= 32:
            return 32, 1
        if wv <= 64:
            return 64, 1
        if wv <= 128:
            return 128, 1
        if wv <= 160:
            return 160, 1
        if wv <= 192:
            return 192, 1
        if wv <= 256:
            return 256, 1
        if wv <= 320:
            return 320, 1
        if wv <= 384:
            return 384, 1
        if wv <= 512:
            return 512, 1
        return 256, 0
    return _select_inject_rms_norm_layout(wv)


def resolve_inject_rms_norm_bwd_blocks(num_rows: int, hidden: int, *dtypes, hc_count: int = 4) -> int:
    """Choose tail-wave-free persistent ``PB`` across 148 B300 SMs for fused Stage-1 bwd."""
    nr = int(num_rows)
    vec, wv, bv_raw = _pred_vec_layout(int(hidden), *dtypes, max_bv=256)
    if bv_raw > 0:
        bv, ht = _select_inject_rms_norm_bwd_layout(wv, int(hc_count))
        if int(hc_count) == 4 and ht == 1:
            if bv <= 128:
                ctas_per_sm = 6
            elif bv <= 256:
                ctas_per_sm = 3
            elif bv <= 384:
                ctas_per_sm = 2
            else:
                ctas_per_sm = 2 if vec <= 4 else 1
        else:
            ctas_per_sm = 4 if bv >= 160 else 6
    else:
        ctas_per_sm = 4
    return max(1, min(148 * ctas_per_sm, nr))


def make_gated_residual_inject_rms_norm_fwd_prim_func(
    *,
    hc_count: int,
    hidden: int,
    has_weight: bool,
    eps: float,
    scale_offset: float,
    fp32_scale: bool,
    x_dtype,
    y_dtype,
    w_dtype,
    nw_dtype,
    updated_dtype,
    compute_dtype,
    norm_out_dtype,
    save_rstd: bool,
):
    """Build single-launch 128-bit ``gated_residual_inject_rms_norm`` forward ``@T.prim_func``.

    Buffer contract (``out_idx=None``):
        Vectorized (``BV_RAW > 0``):
            Inputs (0..3): ``Hyper [N, HC, WV, VEC]``, ``Sublayer [N, WV, VEC]``,
                ``Weights [N, HC]``, ``NormWeight [W_HC, W_WV, W_VEC]``.
            Outputs (4..6): ``UpdatedHyper [N, HC, WV, VEC]``,
                ``Normed [N, HC, WV, VEC]``, ``Rstd [RSTD_N, RSTD_HC]``.
        Scalar (``BV_RAW == 0``):
            Inputs (0..3): ``Hyper [N, HC, H]``, ``Sublayer [N, H]``,
                ``Weights [N, HC]``, ``NormWeight [W_HC, W_H]``.
            Outputs (4..6): ``UpdatedHyper [N, HC, H]``, ``Normed [N, HC, H]``,
                ``Rstd [RSTD_N, RSTD_HC]``.
    """
    x_ts = _dtype_str(x_dtype)
    y_ts = _dtype_str(y_dtype)
    w_ts = _dtype_str(w_dtype)
    nw_ts = _dtype_str(nw_dtype)
    u_ts = _dtype_str(updated_dtype)
    comp_ts = _dtype_str(compute_dtype)
    no_ts = _dtype_str(norm_out_dtype)
    accum = "float32"

    HC = int(hc_count)
    H = int(hidden)
    H_f = float(H)
    EPS_f = float(eps)
    OFFSET_f = float(scale_offset)
    HAS_WEIGHT = bool(has_weight)
    HAS_OFFSET = OFFSET_f != 0.0
    SAVE_RSTD = bool(save_rstd)
    DIRECT_SCALE = bool(fp32_scale) or (comp_ts == accum)

    VEC, WV, BV_RAW = _pred_vec_layout(
        H,
        x_dtype,
        y_dtype,
        updated_dtype,
        norm_out_dtype,
        nw_dtype if HAS_WEIGHT else updated_dtype,
        max_bv=256,
    )
    N = tilelang_dynamic("N", "int32")
    RSTD_N = N if SAVE_RSTD else 1
    RSTD_HC = HC if SAVE_RSTD else 1

    if BV_RAW > 0:
        BV, HT = _select_inject_rms_norm_layout(WV)
        NUM_WARPS = BV // 32
        W_HC = HC if HAS_WEIGHT else 1
        W_WV = WV if HAS_WEIGHT else 1
        W_VEC = VEC if HAS_WEIGHT else 1

        if HT == 1:

            @T.prim_func
            def gated_residual_inject_rms_norm_fwd_ht1(
                Hyper: T.Tensor((N, HC, WV, VEC), x_ts),
                Sublayer: T.Tensor((N, WV, VEC), y_ts),
                Weights: T.Tensor((N, HC), w_ts),
                NormWeight: T.Tensor((W_HC, W_WV, W_VEC), nw_ts),
                UpdatedHyper: T.Tensor((N, HC, WV, VEC), u_ts),
                Normed: T.Tensor((N, HC, WV, VEC), no_ts),
                Rstd: T.Tensor((RSTD_N, RSTD_HC), accum),
            ):
                with T.Kernel(HC, T.ceildiv(N, 4), threads=BV) as (g_idx, bx):
                    tid = T.get_thread_binding(0)

                    s_red = T.alloc_shared((2, BV), accum)
                    s_w0 = T.alloc_shared((2, 33), accum)
                    stat_sh = T.alloc_shared((2,), accum)

                    x0 = T.alloc_local((VEC,), x_ts)
                    x1 = T.alloc_local((VEC,), x_ts)
                    y0 = T.alloc_local((VEC,), y_ts)
                    y1 = T.alloc_local((VEC,), y_ts)
                    u0 = T.alloc_local((VEC,), u_ts)
                    u1 = T.alloc_local((VEC,), u_ts)
                    out_loc = T.alloc_local((VEC,), no_ts)
                    if HAS_WEIGHT:
                        nw_raw = T.alloc_local((VEC,), nw_ts)
                    else:
                        _nw_ref = T.alloc_local((1,), nw_ts)
                        _nw_ref[0] = NormWeight[0, 0, 0]

                    r_base = T.alloc_var("int32")
                    r0 = T.alloc_var("int32")
                    r1 = T.alloc_var("int32")
                    sr0 = T.alloc_var("int32")
                    sr1 = T.alloc_var("int32")
                    w0_s = T.alloc_var(accum)
                    w1_s = T.alloc_var(accum)
                    s0 = T.alloc_var(accum)
                    s1 = T.alloc_var(accum)
                    hv = T.alloc_var(accum)
                    acc_w = T.alloc_var(accum)
                    acc0 = T.alloc_var(accum)
                    acc1 = T.alloc_var(accum)
                    acc2 = T.alloc_var(accum)
                    acc3 = T.alloc_var(accum)
                    inv_t = T.alloc_var(accum)
                    inv0 = T.alloc_var(accum)
                    inv1 = T.alloc_var(accum)
                    wv = T.alloc_var(accum)
                    val_out = T.alloc_var(accum)
                    offset_c = T.alloc_var(accum)

                    if not SAVE_RSTD:
                        if (g_idx == 0) & (bx == 0) & (tid == 0):
                            Rstd[0, 0] = 0.0

                    if (not DIRECT_SCALE) and HAS_OFFSET:
                        offset_c = T.Cast(accum, T.Cast(comp_ts, OFFSET_f))
                    else:
                        offset_c = OFFSET_f

                    if HAS_WEIGHT:
                        if tid < WV:
                            for e in T.vectorized(VEC):
                                nw_raw[e] = NormWeight[g_idx, tid, e]

                    for b_it in T.serial(2):
                        r_base = bx * 4 + b_it * 2
                        r0 = r_base
                        r1 = r_base + 1
                        sr0 = T.min(r0, N - 1)
                        sr1 = T.min(r1, N - 1)

                        w0_s = T.Cast(accum, Weights[sr0, g_idx])
                        w1_s = T.Cast(accum, Weights[sr1, g_idx])
                        s0 = 0.0
                        s1 = 0.0
                        if tid < WV:
                            for e in T.vectorized(VEC):
                                x0[e] = Hyper[sr0, g_idx, tid, e]
                            for e in T.vectorized(VEC):
                                y0[e] = Sublayer[sr0, tid, e]
                            for e in T.vectorized(VEC):
                                x1[e] = Hyper[sr1, g_idx, tid, e]
                            for e in T.vectorized(VEC):
                                y1[e] = Sublayer[sr1, tid, e]

                            for e in T.unroll(VEC):
                                hv = T.Cast(accum, x0[e]) + T.Cast(accum, y0[e]) * w0_s
                                u0[e] = T.Cast(u_ts, hv)
                                hv = T.Cast(accum, u0[e])
                                s0 = s0 + hv * hv

                                hv = T.Cast(accum, x1[e]) + T.Cast(accum, y1[e]) * w1_s
                                u1[e] = T.Cast(u_ts, hv)
                                hv = T.Cast(accum, u1[e])
                                s1 = s1 + hv * hv

                            if r0 < N:
                                for e in T.vectorized(VEC):
                                    UpdatedHyper[r0, g_idx, tid, e] = u0[e]
                            if r1 < N:
                                for e in T.vectorized(VEC):
                                    UpdatedHyper[r1, g_idx, tid, e] = u1[e]

                        s_red[0, tid] = s0
                        s_red[1, tid] = s1
                        T.sync_threads()

                        if BV >= 64:
                            if tid < 64:
                                rr = tid // 32
                                ll = tid - rr * 32
                                acc_w = 0.0
                                for w_i in T.unroll(NUM_WARPS):
                                    acc_w = acc_w + s_red[rr, w_i * 32 + ll]
                                s_w0[rr, ll] = acc_w
                        else:
                            s_w0[0, tid] = s_red[0, tid]
                            s_w0[1, tid] = s_red[1, tid]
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
                            inv_t = 1.0 / T.sqrt(((acc0 + acc1) + (acc2 + acc3)) / H_f + EPS_f)
                            stat_sh[tid] = inv_t
                            if SAVE_RSTD:
                                if (r_base + tid) < N:
                                    Rstd[r_base + tid, g_idx] = inv_t
                        T.sync_threads()

                        inv0 = stat_sh[0]
                        inv1 = stat_sh[1]

                        if tid < WV:
                            if r0 < N:
                                for e in T.unroll(VEC):
                                    hv = T.Cast(accum, u0[e]) * inv0
                                    if DIRECT_SCALE:
                                        if HAS_WEIGHT:
                                            wv = T.Cast(accum, nw_raw[e])
                                            if HAS_OFFSET:
                                                wv = wv + OFFSET_f
                                            val_out = wv * hv
                                        else:
                                            val_out = hv
                                    else:
                                        hv = T.Cast(accum, T.Cast(comp_ts, hv))
                                        if HAS_WEIGHT:
                                            wv = T.Cast(accum, T.Cast(comp_ts, nw_raw[e]))
                                            if HAS_OFFSET:
                                                wv = T.Cast(accum, T.Cast(comp_ts, wv + offset_c))
                                            val_out = T.Cast(accum, T.Cast(comp_ts, wv * hv))
                                        else:
                                            val_out = hv
                                    out_loc[e] = T.Cast(no_ts, val_out)
                                for e in T.vectorized(VEC):
                                    Normed[r0, g_idx, tid, e] = out_loc[e]

                            if r1 < N:
                                for e in T.unroll(VEC):
                                    hv = T.Cast(accum, u1[e]) * inv1
                                    if DIRECT_SCALE:
                                        if HAS_WEIGHT:
                                            wv = T.Cast(accum, nw_raw[e])
                                            if HAS_OFFSET:
                                                wv = wv + OFFSET_f
                                            val_out = wv * hv
                                        else:
                                            val_out = hv
                                    else:
                                        hv = T.Cast(accum, T.Cast(comp_ts, hv))
                                        if HAS_WEIGHT:
                                            wv = T.Cast(accum, T.Cast(comp_ts, nw_raw[e]))
                                            if HAS_OFFSET:
                                                wv = T.Cast(accum, T.Cast(comp_ts, wv + offset_c))
                                            val_out = T.Cast(accum, T.Cast(comp_ts, wv * hv))
                                        else:
                                            val_out = hv
                                    out_loc[e] = T.Cast(no_ts, val_out)
                                for e in T.vectorized(VEC):
                                    Normed[r1, g_idx, tid, e] = out_loc[e]

            return gated_residual_inject_rms_norm_fwd_ht1

        if HT == 2:

            @T.prim_func
            def gated_residual_inject_rms_norm_fwd_ht2(
                Hyper: T.Tensor((N, HC, WV, VEC), x_ts),
                Sublayer: T.Tensor((N, WV, VEC), y_ts),
                Weights: T.Tensor((N, HC), w_ts),
                NormWeight: T.Tensor((W_HC, W_WV, W_VEC), nw_ts),
                UpdatedHyper: T.Tensor((N, HC, WV, VEC), u_ts),
                Normed: T.Tensor((N, HC, WV, VEC), no_ts),
                Rstd: T.Tensor((RSTD_N, RSTD_HC), accum),
            ):
                with T.Kernel(HC, T.ceildiv(N, 4), threads=BV) as (g_idx, bx):
                    tid = T.get_thread_binding(0)
                    v0 = tid
                    v1 = BV + tid

                    s_red = T.alloc_shared((2, BV), accum)
                    s_w0 = T.alloc_shared((2, 33), accum)
                    stat_sh = T.alloc_shared((2,), accum)

                    x0_a = T.alloc_local((VEC,), x_ts)
                    x0_b = T.alloc_local((VEC,), x_ts)
                    y0_a = T.alloc_local((VEC,), y_ts)
                    y0_b = T.alloc_local((VEC,), y_ts)
                    u0_a = T.alloc_local((VEC,), u_ts)
                    u0_b = T.alloc_local((VEC,), u_ts)
                    u1_a = T.alloc_local((VEC,), u_ts)
                    u1_b = T.alloc_local((VEC,), u_ts)
                    out_loc = T.alloc_local((VEC,), no_ts)
                    if HAS_WEIGHT:
                        nw_a = T.alloc_local((VEC,), nw_ts)
                        nw_b = T.alloc_local((VEC,), nw_ts)
                    else:
                        _nw_ref = T.alloc_local((1,), nw_ts)
                        _nw_ref[0] = NormWeight[0, 0, 0]

                    r_base = T.alloc_var("int32")
                    r0 = T.alloc_var("int32")
                    r1 = T.alloc_var("int32")
                    sr0 = T.alloc_var("int32")
                    sr1 = T.alloc_var("int32")
                    w0_s = T.alloc_var(accum)
                    w1_s = T.alloc_var(accum)
                    s0 = T.alloc_var(accum)
                    s1 = T.alloc_var(accum)
                    hv = T.alloc_var(accum)
                    acc_w = T.alloc_var(accum)
                    acc0 = T.alloc_var(accum)
                    acc1 = T.alloc_var(accum)
                    acc2 = T.alloc_var(accum)
                    acc3 = T.alloc_var(accum)
                    inv_t = T.alloc_var(accum)
                    inv0 = T.alloc_var(accum)
                    inv1 = T.alloc_var(accum)
                    wv = T.alloc_var(accum)
                    val_out = T.alloc_var(accum)
                    offset_c = T.alloc_var(accum)

                    if not SAVE_RSTD:
                        if (g_idx == 0) & (bx == 0) & (tid == 0):
                            Rstd[0, 0] = 0.0

                    if (not DIRECT_SCALE) and HAS_OFFSET:
                        offset_c = T.Cast(accum, T.Cast(comp_ts, OFFSET_f))
                    else:
                        offset_c = OFFSET_f

                    if HAS_WEIGHT:
                        for e in T.vectorized(VEC):
                            nw_a[e] = NormWeight[g_idx, v0, e]
                        if v1 < WV:
                            for e in T.vectorized(VEC):
                                nw_b[e] = NormWeight[g_idx, v1, e]

                    for b_it in T.serial(2):
                        r_base = bx * 4 + b_it * 2
                        r0 = r_base
                        r1 = r_base + 1
                        sr0 = T.min(r0, N - 1)
                        sr1 = T.min(r1, N - 1)

                        w0_s = T.Cast(accum, Weights[sr0, g_idx])
                        w1_s = T.Cast(accum, Weights[sr1, g_idx])

                        # Row r0: 4 back-to-back 128-bit loads across both tiles.
                        for e in T.vectorized(VEC):
                            x0_a[e] = Hyper[sr0, g_idx, v0, e]
                        for e in T.vectorized(VEC):
                            y0_a[e] = Sublayer[sr0, v0, e]
                        if v1 < WV:
                            for e in T.vectorized(VEC):
                                x0_b[e] = Hyper[sr0, g_idx, v1, e]
                            for e in T.vectorized(VEC):
                                y0_b[e] = Sublayer[sr0, v1, e]

                        s0 = 0.0
                        for e in T.unroll(VEC):
                            hv = T.Cast(accum, x0_a[e]) + T.Cast(accum, y0_a[e]) * w0_s
                            u0_a[e] = T.Cast(u_ts, hv)
                            hv = T.Cast(accum, u0_a[e])
                            s0 = s0 + hv * hv
                        if v1 < WV:
                            for e in T.unroll(VEC):
                                hv = T.Cast(accum, x0_b[e]) + T.Cast(accum, y0_b[e]) * w0_s
                                u0_b[e] = T.Cast(u_ts, hv)
                                hv = T.Cast(accum, u0_b[e])
                                s0 = s0 + hv * hv
                        if r0 < N:
                            for e in T.vectorized(VEC):
                                UpdatedHyper[r0, g_idx, v0, e] = u0_a[e]
                            if v1 < WV:
                                for e in T.vectorized(VEC):
                                    UpdatedHyper[r0, g_idx, v1, e] = u0_b[e]

                        # Row r1: reuse x0_a/b, y0_a/b to keep register pressure <= 48/thr.
                        for e in T.vectorized(VEC):
                            x0_a[e] = Hyper[sr1, g_idx, v0, e]
                        for e in T.vectorized(VEC):
                            y0_a[e] = Sublayer[sr1, v0, e]
                        if v1 < WV:
                            for e in T.vectorized(VEC):
                                x0_b[e] = Hyper[sr1, g_idx, v1, e]
                            for e in T.vectorized(VEC):
                                y0_b[e] = Sublayer[sr1, v1, e]

                        s1 = 0.0
                        for e in T.unroll(VEC):
                            hv = T.Cast(accum, x0_a[e]) + T.Cast(accum, y0_a[e]) * w1_s
                            u1_a[e] = T.Cast(u_ts, hv)
                            hv = T.Cast(accum, u1_a[e])
                            s1 = s1 + hv * hv
                        if v1 < WV:
                            for e in T.unroll(VEC):
                                hv = T.Cast(accum, x0_b[e]) + T.Cast(accum, y0_b[e]) * w1_s
                                u1_b[e] = T.Cast(u_ts, hv)
                                hv = T.Cast(accum, u1_b[e])
                                s1 = s1 + hv * hv
                        if r1 < N:
                            for e in T.vectorized(VEC):
                                UpdatedHyper[r1, g_idx, v0, e] = u1_a[e]
                            if v1 < WV:
                                for e in T.vectorized(VEC):
                                    UpdatedHyper[r1, g_idx, v1, e] = u1_b[e]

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
                            inv_t = 1.0 / T.sqrt(((acc0 + acc1) + (acc2 + acc3)) / H_f + EPS_f)
                            stat_sh[tid] = inv_t
                            if SAVE_RSTD:
                                if (r_base + tid) < N:
                                    Rstd[r_base + tid, g_idx] = inv_t
                        T.sync_threads()

                        inv0 = stat_sh[0]
                        inv1 = stat_sh[1]

                        if r0 < N:
                            for e in T.unroll(VEC):
                                hv = T.Cast(accum, u0_a[e]) * inv0
                                if DIRECT_SCALE:
                                    if HAS_WEIGHT:
                                        wv = T.Cast(accum, nw_a[e])
                                        if HAS_OFFSET:
                                            wv = wv + OFFSET_f
                                        val_out = wv * hv
                                    else:
                                        val_out = hv
                                else:
                                    hv = T.Cast(accum, T.Cast(comp_ts, hv))
                                    if HAS_WEIGHT:
                                        wv = T.Cast(accum, T.Cast(comp_ts, nw_a[e]))
                                        if HAS_OFFSET:
                                            wv = T.Cast(accum, T.Cast(comp_ts, wv + offset_c))
                                        val_out = T.Cast(accum, T.Cast(comp_ts, wv * hv))
                                    else:
                                        val_out = hv
                                out_loc[e] = T.Cast(no_ts, val_out)
                            for e in T.vectorized(VEC):
                                Normed[r0, g_idx, v0, e] = out_loc[e]

                            if v1 < WV:
                                for e in T.unroll(VEC):
                                    hv = T.Cast(accum, u0_b[e]) * inv0
                                    if DIRECT_SCALE:
                                        if HAS_WEIGHT:
                                            wv = T.Cast(accum, nw_b[e])
                                            if HAS_OFFSET:
                                                wv = wv + OFFSET_f
                                            val_out = wv * hv
                                        else:
                                            val_out = hv
                                    else:
                                        hv = T.Cast(accum, T.Cast(comp_ts, hv))
                                        if HAS_WEIGHT:
                                            wv = T.Cast(accum, T.Cast(comp_ts, nw_b[e]))
                                            if HAS_OFFSET:
                                                wv = T.Cast(accum, T.Cast(comp_ts, wv + offset_c))
                                            val_out = T.Cast(accum, T.Cast(comp_ts, wv * hv))
                                        else:
                                            val_out = hv
                                    out_loc[e] = T.Cast(no_ts, val_out)
                                for e in T.vectorized(VEC):
                                    Normed[r0, g_idx, v1, e] = out_loc[e]

                        if r1 < N:
                            for e in T.unroll(VEC):
                                hv = T.Cast(accum, u1_a[e]) * inv1
                                if DIRECT_SCALE:
                                    if HAS_WEIGHT:
                                        wv = T.Cast(accum, nw_a[e])
                                        if HAS_OFFSET:
                                            wv = wv + OFFSET_f
                                        val_out = wv * hv
                                    else:
                                        val_out = hv
                                else:
                                    hv = T.Cast(accum, T.Cast(comp_ts, hv))
                                    if HAS_WEIGHT:
                                        wv = T.Cast(accum, T.Cast(comp_ts, nw_a[e]))
                                        if HAS_OFFSET:
                                            wv = T.Cast(accum, T.Cast(comp_ts, wv + offset_c))
                                        val_out = T.Cast(accum, T.Cast(comp_ts, wv * hv))
                                    else:
                                        val_out = hv
                                out_loc[e] = T.Cast(no_ts, val_out)
                            for e in T.vectorized(VEC):
                                Normed[r1, g_idx, v0, e] = out_loc[e]

                            if v1 < WV:
                                for e in T.unroll(VEC):
                                    hv = T.Cast(accum, u1_b[e]) * inv1
                                    if DIRECT_SCALE:
                                        if HAS_WEIGHT:
                                            wv = T.Cast(accum, nw_b[e])
                                            if HAS_OFFSET:
                                                wv = wv + OFFSET_f
                                            val_out = wv * hv
                                        else:
                                            val_out = hv
                                    else:
                                        hv = T.Cast(accum, T.Cast(comp_ts, hv))
                                        if HAS_WEIGHT:
                                            wv = T.Cast(accum, T.Cast(comp_ts, nw_b[e]))
                                            if HAS_OFFSET:
                                                wv = T.Cast(accum, T.Cast(comp_ts, wv + offset_c))
                                            val_out = T.Cast(accum, T.Cast(comp_ts, wv * hv))
                                        else:
                                            val_out = hv
                                    out_loc[e] = T.Cast(no_ts, val_out)
                                for e in T.vectorized(VEC):
                                    Normed[r1, g_idx, v1, e] = out_loc[e]

            return gated_residual_inject_rms_norm_fwd_ht2

        NUM_TILES = (WV + BV - 1) // BV

        @T.prim_func
        def gated_residual_inject_rms_norm_fwd_vec(
            Hyper: T.Tensor((N, HC, WV, VEC), x_ts),
            Sublayer: T.Tensor((N, WV, VEC), y_ts),
            Weights: T.Tensor((N, HC), w_ts),
            NormWeight: T.Tensor((W_HC, W_WV, W_VEC), nw_ts),
            UpdatedHyper: T.Tensor((N, HC, WV, VEC), u_ts),
            Normed: T.Tensor((N, HC, WV, VEC), no_ts),
            Rstd: T.Tensor((RSTD_N, RSTD_HC), accum),
        ):
            with T.Kernel(HC, N, threads=BV) as (g_idx, r):
                tid = T.get_thread_binding(0)
                s_red = T.alloc_shared((BV,), accum)
                s_w0 = T.alloc_shared((33,), accum)
                stat_sh = T.alloc_shared((1,), accum)
                x_loc = T.alloc_local((VEC,), x_ts)
                y_loc = T.alloc_local((VEC,), y_ts)
                u_loc = T.alloc_local((VEC,), u_ts)
                nw_loc = T.alloc_local((VEC,), nw_ts)
                out_loc = T.alloc_local((VEC,), no_ts)
                if not HAS_WEIGHT:
                    _nw_ref = T.alloc_local((1,), nw_ts)
                    _nw_ref[0] = NormWeight[0, 0, 0]

                w_s = T.alloc_var(accum)
                sq = T.alloc_var(accum)
                hv = T.alloc_var(accum)
                acc_w = T.alloc_var(accum)
                acc0 = T.alloc_var(accum)
                acc1 = T.alloc_var(accum)
                acc2 = T.alloc_var(accum)
                acc3 = T.alloc_var(accum)
                inv_v = T.alloc_var(accum)
                wv = T.alloc_var(accum)
                val_out = T.alloc_var(accum)
                offset_c = T.alloc_var(accum)

                if not SAVE_RSTD:
                    if (g_idx == 0) & (r == 0) & (tid == 0):
                        Rstd[0, 0] = 0.0
                if (not DIRECT_SCALE) and HAS_OFFSET:
                    offset_c = T.Cast(accum, T.Cast(comp_ts, OFFSET_f))
                else:
                    offset_c = OFFSET_f

                w_s = T.Cast(accum, Weights[r, g_idx])
                sq = 0.0
                for ht in T.serial(NUM_TILES):
                    vc = ht * BV + tid
                    if vc < WV:
                        for e in T.vectorized(VEC):
                            x_loc[e] = Hyper[r, g_idx, vc, e]
                        for e in T.vectorized(VEC):
                            y_loc[e] = Sublayer[r, vc, e]
                        for e in T.unroll(VEC):
                            hv = T.Cast(accum, x_loc[e]) + T.Cast(accum, y_loc[e]) * w_s
                            u_loc[e] = T.Cast(u_ts, hv)
                            hv = T.Cast(accum, u_loc[e])
                            sq = sq + hv * hv
                        for e in T.vectorized(VEC):
                            UpdatedHyper[r, g_idx, vc, e] = u_loc[e]

                s_red[tid] = sq
                T.sync_threads()
                if tid < 32:
                    acc_w = 0.0
                    for w_i in T.unroll(NUM_WARPS):
                        acc_w = acc_w + s_red[w_i * 32 + tid]
                    s_w0[tid] = acc_w
                T.sync_threads()
                if tid == 0:
                    acc0 = 0.0
                    acc1 = 0.0
                    acc2 = 0.0
                    acc3 = 0.0
                    for k in T.unroll(8):
                        acc0 = acc0 + s_w0[k * 4 + 0]
                        acc1 = acc1 + s_w0[k * 4 + 1]
                        acc2 = acc2 + s_w0[k * 4 + 2]
                        acc3 = acc3 + s_w0[k * 4 + 3]
                    inv_v = 1.0 / T.sqrt(((acc0 + acc1) + (acc2 + acc3)) / H_f + EPS_f)
                    stat_sh[0] = inv_v
                    if SAVE_RSTD:
                        Rstd[r, g_idx] = inv_v
                T.sync_threads()

                inv_v = stat_sh[0]
                for ht in T.serial(NUM_TILES):
                    vc = ht * BV + tid
                    if vc < WV:
                        for e in T.vectorized(VEC):
                            u_loc[e] = UpdatedHyper[r, g_idx, vc, e]
                        if HAS_WEIGHT:
                            for e in T.vectorized(VEC):
                                nw_loc[e] = NormWeight[g_idx, vc, e]
                        for e in T.unroll(VEC):
                            hv = T.Cast(accum, u_loc[e]) * inv_v
                            if DIRECT_SCALE:
                                if HAS_WEIGHT:
                                    wv = T.Cast(accum, nw_loc[e])
                                    if HAS_OFFSET:
                                        wv = wv + OFFSET_f
                                    val_out = wv * hv
                                else:
                                    val_out = hv
                            else:
                                hv = T.Cast(accum, T.Cast(comp_ts, hv))
                                if HAS_WEIGHT:
                                    wv = T.Cast(accum, T.Cast(comp_ts, nw_loc[e]))
                                    if HAS_OFFSET:
                                        wv = T.Cast(accum, T.Cast(comp_ts, wv + offset_c))
                                    val_out = T.Cast(accum, T.Cast(comp_ts, wv * hv))
                                else:
                                    val_out = hv
                            out_loc[e] = T.Cast(no_ts, val_out)
                        for e in T.vectorized(VEC):
                            Normed[r, g_idx, vc, e] = out_loc[e]

        return gated_residual_inject_rms_norm_fwd_vec

    BV = 128 if H >= 128 else (64 if H >= 64 else 32)
    NUM_WARPS = BV // 32
    NUM_TILES = (H + BV - 1) // BV
    W_HC = HC if HAS_WEIGHT else 1
    W_H = H if HAS_WEIGHT else 1

    @T.prim_func
    def gated_residual_inject_rms_norm_fwd_gen(
        Hyper: T.Tensor((N, HC, H), x_ts),
        Sublayer: T.Tensor((N, H), y_ts),
        Weights: T.Tensor((N, HC), w_ts),
        NormWeight: T.Tensor((W_HC, W_H), nw_ts),
        UpdatedHyper: T.Tensor((N, HC, H), u_ts),
        Normed: T.Tensor((N, HC, H), no_ts),
        Rstd: T.Tensor((RSTD_N, RSTD_HC), accum),
    ):
        with T.Kernel(HC, N, threads=BV) as (g_idx, r):
            tid = T.get_thread_binding(0)
            s_red = T.alloc_shared((BV,), accum)
            s_w0 = T.alloc_shared((33,), accum)
            stat_sh = T.alloc_shared((1,), accum)
            if not HAS_WEIGHT:
                _nw_ref = T.alloc_local((1,), nw_ts)
                _nw_ref[0] = NormWeight[0, 0]

            w_s = T.alloc_var(accum)
            sq = T.alloc_var(accum)
            hv = T.alloc_var(accum)
            u_val = T.alloc_var(u_ts)
            acc_w = T.alloc_var(accum)
            acc0 = T.alloc_var(accum)
            acc1 = T.alloc_var(accum)
            acc2 = T.alloc_var(accum)
            acc3 = T.alloc_var(accum)
            inv_v = T.alloc_var(accum)
            wv = T.alloc_var(accum)
            val_out = T.alloc_var(accum)
            offset_c = T.alloc_var(accum)

            if not SAVE_RSTD:
                if (g_idx == 0) & (r == 0) & (tid == 0):
                    Rstd[0, 0] = 0.0
            if (not DIRECT_SCALE) and HAS_OFFSET:
                offset_c = T.Cast(accum, T.Cast(comp_ts, OFFSET_f))
            else:
                offset_c = OFFSET_f

            w_s = T.Cast(accum, Weights[r, g_idx])
            sq = 0.0
            for ht in T.serial(NUM_TILES):
                col = ht * BV + tid
                if col < H:
                    hv = T.Cast(accum, Hyper[r, g_idx, col]) + T.Cast(accum, Sublayer[r, col]) * w_s
                    u_val = T.Cast(u_ts, hv)
                    UpdatedHyper[r, g_idx, col] = u_val
                    hv = T.Cast(accum, u_val)
                    sq = sq + hv * hv

            s_red[tid] = sq
            T.sync_threads()
            if tid < 32:
                acc_w = 0.0
                for w_i in T.unroll(NUM_WARPS):
                    acc_w = acc_w + s_red[w_i * 32 + tid]
                s_w0[tid] = acc_w
            T.sync_threads()
            if tid == 0:
                acc0 = 0.0
                acc1 = 0.0
                acc2 = 0.0
                acc3 = 0.0
                for k in T.unroll(8):
                    acc0 = acc0 + s_w0[k * 4 + 0]
                    acc1 = acc1 + s_w0[k * 4 + 1]
                    acc2 = acc2 + s_w0[k * 4 + 2]
                    acc3 = acc3 + s_w0[k * 4 + 3]
                inv_v = 1.0 / T.sqrt(((acc0 + acc1) + (acc2 + acc3)) / H_f + EPS_f)
                stat_sh[0] = inv_v
                if SAVE_RSTD:
                    Rstd[r, g_idx] = inv_v
            T.sync_threads()

            inv_v = stat_sh[0]
            for ht in T.serial(NUM_TILES):
                col = ht * BV + tid
                if col < H:
                    hv = T.Cast(accum, UpdatedHyper[r, g_idx, col]) * inv_v
                    if DIRECT_SCALE:
                        if HAS_WEIGHT:
                            wv = T.Cast(accum, NormWeight[g_idx, col])
                            if HAS_OFFSET:
                                wv = wv + OFFSET_f
                            val_out = wv * hv
                        else:
                            val_out = hv
                    else:
                        hv = T.Cast(accum, T.Cast(comp_ts, hv))
                        if HAS_WEIGHT:
                            wv = T.Cast(accum, T.Cast(comp_ts, NormWeight[g_idx, col]))
                            if HAS_OFFSET:
                                wv = T.Cast(accum, T.Cast(comp_ts, wv + offset_c))
                            val_out = T.Cast(accum, T.Cast(comp_ts, wv * hv))
                        else:
                            val_out = hv
                    Normed[r, g_idx, col] = T.Cast(no_ts, val_out)

    return gated_residual_inject_rms_norm_fwd_gen


def make_gated_residual_inject_rms_norm_bwd_prim_func(
    *,
    hc_count: int,
    hidden: int,
    has_weight: bool,
    scale_offset: float,
    x_dtype,
    y_dtype,
    w_dtype,
    nw_dtype,
    u_dtype,
    ds_dtype,
    dn_dtype,
):
    """Build single-launch Stage-1 128-bit ``gated_residual_inject_rms_norm`` backward ``@T.prim_func``.

    Replaces ``rms_norm_bwd`` + XLA ``d_hyper_skip + d_hyper_norm`` + ``inject_bwd``
    with ONE persistent kernel writing ``(dHyper, dSublayer, dWeights, DWPartials)``.

    Buffer contract (``out_idx=None``):
        Inputs (0..6): ``UpdatedHyper``, ``Sublayer``, ``Weights``, ``NormWeight``,
            ``Rstd``, ``dHyperSkip``, ``dNormed``.
        Outputs (7..10): ``dHyper``, ``dSublayer``, ``dWeights``, ``DWPartials``.
    """
    x_ts = _dtype_str(x_dtype)
    y_ts = _dtype_str(y_dtype)
    w_ts = _dtype_str(w_dtype)
    nw_ts = _dtype_str(nw_dtype)
    u_ts = _dtype_str(u_dtype)
    ds_ts = _dtype_str(ds_dtype)
    dn_ts = _dtype_str(dn_dtype)
    accum = "float32"

    HC = int(hc_count)
    H = int(hidden)
    H_f = float(H)
    OFFSET_f = float(scale_offset)
    HAS_WEIGHT = bool(has_weight)
    HAS_OFFSET = OFFSET_f != 0.0

    VEC, WV, BV_RAW = _pred_vec_layout(
        H,
        x_dtype,
        y_dtype,
        u_dtype,
        ds_dtype,
        dn_dtype,
        nw_dtype if HAS_WEIGHT else u_dtype,
        max_bv=256,
    )
    N = tilelang_dynamic("N", "int32")
    PB = tilelang_dynamic("PB", "int32") if HAS_WEIGHT else N
    DW_PB = PB if HAS_WEIGHT else 1

    if BV_RAW > 0:
        BV, HT = _select_inject_rms_norm_bwd_layout(WV, HC)
        NUM_WARPS = BV // 32
        W_HC = HC if HAS_WEIGHT else 1
        W_WV = WV if HAS_WEIGHT else 1
        W_VEC = VEC if HAS_WEIGHT else 1
        DW_SPLIT4 = VEC == 8

        if HC == 4 and HT == 1:

            @T.prim_func
            def gated_residual_inject_rms_norm_bwd_hc4_ht1(
                UpdatedHyper: T.Tensor((N, 4, WV, VEC), u_ts),
                Sublayer: T.Tensor((N, WV, VEC), y_ts),
                Weights: T.Tensor((N, 4), w_ts),
                NormWeight: T.Tensor((W_HC, W_WV, W_VEC), nw_ts),
                Rstd: T.Tensor((N, 4), accum),
                dHyperSkip: T.Tensor((N, 4, WV, VEC), ds_ts),
                dNormed: T.Tensor((N, 4, WV, VEC), dn_ts),
                dHyper: T.Tensor((N, 4, WV, VEC), x_ts),
                dSublayer: T.Tensor((N, WV, VEC), y_ts),
                dWeights: T.Tensor((N, 4), w_ts),
                DWPartials: T.Tensor((DW_PB, W_HC, W_WV, W_VEC), accum),
            ):
                with T.Kernel(PB, threads=BV) as (bx,):
                    tid = T.get_thread_binding(0)

                    s_red = T.alloc_shared((3, BV), accum)
                    s_w0 = T.alloc_shared((3, 33), accum)
                    stat_sh = T.alloc_shared((3,), accum)
                    if HAS_WEIGHT:
                        nw_sh = T.alloc_shared((4, VEC, BV), nw_ts)

                    y_loc = T.alloc_local((VEC,), y_ts)
                    dsub_acc = T.alloc_local((VEC,), accum)
                    dsub_out = T.alloc_local((VEC,), y_ts)
                    u_loc = T.alloc_local((VEC,), u_ts)
                    ds_loc = T.alloc_local((VEC,), ds_ts)
                    dn_loc = T.alloc_local((VEC,), dn_ts)
                    dh_out = T.alloc_local((VEC,), x_ts)
                    if HAS_WEIGHT:
                        nw_tmp = T.alloc_local((VEC,), nw_ts)
                        dw0 = T.alloc_local((VEC,), accum)
                        dw1 = T.alloc_local((VEC,), accum)
                        dw2 = T.alloc_local((VEC,), accum)
                        dw3 = T.alloc_local((VEC,), accum)
                    else:
                        _nw_ref = T.alloc_local((1,), nw_ts)
                        _nw_ref[0] = NormWeight[0, 0, 0]

                    r_v = T.alloc_var("int32")
                    rstd_v = T.alloc_var(accum)
                    winj_v = T.alloc_var(accum)
                    dot_v = T.alloc_var(accum)
                    asum_v = T.alloc_var(accum)
                    bsum_v = T.alloc_var(accum)
                    wv = T.alloc_var(accum)
                    xh = T.alloc_var(accum)
                    dnv = T.alloc_var(accum)
                    dsv = T.alloc_var(accum)
                    yv = T.alloc_var(accum)
                    acc_w = T.alloc_var(accum)
                    acc0 = T.alloc_var(accum)
                    acc1 = T.alloc_var(accum)
                    acc2 = T.alloc_var(accum)
                    acc3 = T.alloc_var(accum)
                    c1_v = T.alloc_var(accum)
                    dh_v = T.alloc_var(accum)

                    if not HAS_WEIGHT:
                        if (bx == 0) & (tid == 0):
                            DWPartials[0, 0, 0, 0] = 0.0
                    else:
                        if tid < WV:
                            for c in T.unroll(4):
                                for e in T.vectorized(VEC):
                                    nw_tmp[e] = NormWeight[c, tid, e]
                                for e in T.unroll(VEC):
                                    nw_sh[c, e, tid] = nw_tmp[e]
                        for e in T.unroll(VEC):
                            dw0[e] = 0.0
                            dw1[e] = 0.0
                            dw2[e] = 0.0
                            dw3[e] = 0.0

                    base_rows = N // PB
                    rem_rows = N % PB
                    r_start = bx * base_rows + T.min(bx, rem_rows)
                    r_count = base_rows + T.if_then_else(bx < rem_rows, 1, 0)

                    for step in T.serial(r_count):
                        r_v = r_start + step
                        if tid < WV:
                            for e in T.vectorized(VEC):
                                y_loc[e] = Sublayer[r_v, tid, e]
                            for e in T.unroll(VEC):
                                dsub_acc[e] = 0.0

                        for c in T.unroll(4):
                            rstd_v = Rstd[r_v, c]
                            winj_v = T.Cast(accum, Weights[r_v, c])
                            dot_v = 0.0
                            asum_v = 0.0
                            bsum_v = 0.0

                            if tid < WV:
                                for e in T.vectorized(VEC):
                                    u_loc[e] = UpdatedHyper[r_v, c, tid, e]
                                for e in T.vectorized(VEC):
                                    ds_loc[e] = dHyperSkip[r_v, c, tid, e]
                                for e in T.vectorized(VEC):
                                    dn_loc[e] = dNormed[r_v, c, tid, e]

                                for e in T.unroll(VEC):
                                    if HAS_WEIGHT:
                                        wv = T.Cast(accum, nw_sh[c, e, tid])
                                        if HAS_OFFSET:
                                            wv = wv + OFFSET_f
                                    else:
                                        wv = 1.0
                                    xh = T.Cast(accum, u_loc[e]) * rstd_v
                                    dnv = T.Cast(accum, dn_loc[e])
                                    dsv = T.Cast(accum, ds_loc[e])
                                    yv = T.Cast(accum, y_loc[e])
                                    if HAS_WEIGHT:
                                        if c == 0:
                                            dw0[e] = dw0[e] + dnv * xh
                                        elif c == 1:
                                            dw1[e] = dw1[e] + dnv * xh
                                        elif c == 2:
                                            dw2[e] = dw2[e] + dnv * xh
                                        else:
                                            dw3[e] = dw3[e] + dnv * xh
                                    dot_v = dot_v + (dnv * wv) * xh
                                    asum_v = asum_v + (dsv + rstd_v * dnv * wv) * yv
                                    bsum_v = bsum_v + xh * yv

                            s_red[0, tid] = dot_v
                            s_red[1, tid] = asum_v
                            s_red[2, tid] = bsum_v
                            T.sync_threads()

                            if BV >= 96:
                                if tid < 96:
                                    ch = tid // 32
                                    ll = tid - ch * 32
                                    acc_w = 0.0
                                    for w_i in T.unroll(NUM_WARPS):
                                        acc_w = acc_w + s_red[ch, w_i * 32 + ll]
                                    s_w0[ch, ll] = acc_w
                            elif BV == 64:
                                if tid < 32:
                                    s_w0[0, tid] = s_red[0, tid] + s_red[0, 32 + tid]
                                    s_w0[1, tid] = s_red[1, tid] + s_red[1, 32 + tid]
                                    s_w0[2, tid] = s_red[2, tid] + s_red[2, 32 + tid]
                            else:
                                s_w0[0, tid] = s_red[0, tid]
                                s_w0[1, tid] = s_red[1, tid]
                                s_w0[2, tid] = s_red[2, tid]
                            T.sync_threads()

                            if tid < 3:
                                acc0 = 0.0
                                acc1 = 0.0
                                acc2 = 0.0
                                acc3 = 0.0
                                for k in T.unroll(8):
                                    acc0 = acc0 + s_w0[tid, k * 4 + 0]
                                    acc1 = acc1 + s_w0[tid, k * 4 + 1]
                                    acc2 = acc2 + s_w0[tid, k * 4 + 2]
                                    acc3 = acc3 + s_w0[tid, k * 4 + 3]
                                stat_sh[tid] = (acc0 + acc1) + (acc2 + acc3)
                            T.sync_threads()

                            c1_v = stat_sh[0] / H_f
                            if tid == 0:
                                dWeights[r_v, c] = T.Cast(w_ts, stat_sh[1] - (rstd_v * c1_v) * stat_sh[2])

                            if tid < WV:
                                for e in T.unroll(VEC):
                                    if HAS_WEIGHT:
                                        wv = T.Cast(accum, nw_sh[c, e, tid])
                                        if HAS_OFFSET:
                                            wv = wv + OFFSET_f
                                    else:
                                        wv = 1.0
                                    xh = T.Cast(accum, u_loc[e]) * rstd_v
                                    dh_v = T.Cast(accum, ds_loc[e]) + rstd_v * (
                                        T.Cast(accum, dn_loc[e]) * wv - xh * c1_v
                                    )
                                    dh_out[e] = T.Cast(x_ts, dh_v)
                                    dsub_acc[e] = dsub_acc[e] + dh_v * winj_v
                                for e in T.vectorized(VEC):
                                    dHyper[r_v, c, tid, e] = dh_out[e]

                        if tid < WV:
                            for e in T.unroll(VEC):
                                dsub_out[e] = T.Cast(y_ts, dsub_acc[e])
                            for e in T.vectorized(VEC):
                                dSublayer[r_v, tid, e] = dsub_out[e]

                    if HAS_WEIGHT:
                        if tid < WV:
                            if DW_SPLIT4:
                                for e in T.vectorized(4):
                                    DWPartials[bx, 0, tid, e] = dw0[e]
                                for e in T.vectorized(4):
                                    DWPartials[bx, 0, tid, 4 + e] = dw0[4 + e]
                                for e in T.vectorized(4):
                                    DWPartials[bx, 1, tid, e] = dw1[e]
                                for e in T.vectorized(4):
                                    DWPartials[bx, 1, tid, 4 + e] = dw1[4 + e]
                                for e in T.vectorized(4):
                                    DWPartials[bx, 2, tid, e] = dw2[e]
                                for e in T.vectorized(4):
                                    DWPartials[bx, 2, tid, 4 + e] = dw2[4 + e]
                                for e in T.vectorized(4):
                                    DWPartials[bx, 3, tid, e] = dw3[e]
                                for e in T.vectorized(4):
                                    DWPartials[bx, 3, tid, 4 + e] = dw3[4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    DWPartials[bx, 0, tid, e] = dw0[e]
                                for e in T.vectorized(VEC):
                                    DWPartials[bx, 1, tid, e] = dw1[e]
                                for e in T.vectorized(VEC):
                                    DWPartials[bx, 2, tid, e] = dw2[e]
                                for e in T.vectorized(VEC):
                                    DWPartials[bx, 3, tid, e] = dw3[e]

            return gated_residual_inject_rms_norm_bwd_hc4_ht1

        if HT == 1:
            USE_DW_SMEM = HAS_WEIGHT and (HC * VEC * BV * 4 <= 45056)

            @T.prim_func
            def gated_residual_inject_rms_norm_bwd_ht1(
                UpdatedHyper: T.Tensor((N, HC, WV, VEC), u_ts),
                Sublayer: T.Tensor((N, WV, VEC), y_ts),
                Weights: T.Tensor((N, HC), w_ts),
                NormWeight: T.Tensor((W_HC, W_WV, W_VEC), nw_ts),
                Rstd: T.Tensor((N, HC), accum),
                dHyperSkip: T.Tensor((N, HC, WV, VEC), ds_ts),
                dNormed: T.Tensor((N, HC, WV, VEC), dn_ts),
                dHyper: T.Tensor((N, HC, WV, VEC), x_ts),
                dSublayer: T.Tensor((N, WV, VEC), y_ts),
                dWeights: T.Tensor((N, HC), w_ts),
                DWPartials: T.Tensor((DW_PB, W_HC, W_WV, W_VEC), accum),
            ):
                with T.Kernel(PB, threads=BV) as (bx,):
                    tid = T.get_thread_binding(0)

                    s_red = T.alloc_shared((3, BV), accum)
                    s_w0 = T.alloc_shared((3, 33), accum)
                    stat_sh = T.alloc_shared((3,), accum)
                    if USE_DW_SMEM:
                        dw_sh = T.alloc_shared((HC, VEC, BV), accum)

                    y_loc = T.alloc_local((VEC,), y_ts)
                    dsub_acc = T.alloc_local((VEC,), accum)
                    dsub_out = T.alloc_local((VEC,), y_ts)
                    u_loc = T.alloc_local((VEC,), u_ts)
                    ds_loc = T.alloc_local((VEC,), ds_ts)
                    dn_loc = T.alloc_local((VEC,), dn_ts)
                    dh_out = T.alloc_local((VEC,), x_ts)
                    if HAS_WEIGHT:
                        nw_loc = T.alloc_local((VEC,), nw_ts)
                        dw_out = T.alloc_local((VEC,), accum)
                    else:
                        _nw_ref = T.alloc_local((1,), nw_ts)
                        _nw_ref[0] = NormWeight[0, 0, 0]

                    r_v = T.alloc_var("int32")
                    rstd_v = T.alloc_var(accum)
                    winj_v = T.alloc_var(accum)
                    dot_v = T.alloc_var(accum)
                    asum_v = T.alloc_var(accum)
                    bsum_v = T.alloc_var(accum)
                    wv = T.alloc_var(accum)
                    xh = T.alloc_var(accum)
                    dnv = T.alloc_var(accum)
                    dsv = T.alloc_var(accum)
                    yv = T.alloc_var(accum)
                    acc_w = T.alloc_var(accum)
                    acc0 = T.alloc_var(accum)
                    acc1 = T.alloc_var(accum)
                    acc2 = T.alloc_var(accum)
                    acc3 = T.alloc_var(accum)
                    c1_v = T.alloc_var(accum)
                    dh_v = T.alloc_var(accum)

                    if not HAS_WEIGHT:
                        if (bx == 0) & (tid == 0):
                            DWPartials[0, 0, 0, 0] = 0.0

                    if USE_DW_SMEM:
                        for c in T.unroll(HC):
                            for e in T.unroll(VEC):
                                dw_sh[c, e, tid] = 0.0
                    elif HAS_WEIGHT:
                        if tid < WV:
                            for c in T.unroll(HC):
                                for e in T.unroll(VEC):
                                    DWPartials[bx, c, tid, e] = 0.0

                    base_rows = N // PB
                    rem_rows = N % PB
                    r_start = bx * base_rows + T.min(bx, rem_rows)
                    r_count = base_rows + T.if_then_else(bx < rem_rows, 1, 0)

                    for step in T.serial(r_count):
                        r_v = r_start + step
                        if tid < WV:
                            for e in T.vectorized(VEC):
                                y_loc[e] = Sublayer[r_v, tid, e]
                            for e in T.unroll(VEC):
                                dsub_acc[e] = 0.0

                        for c in T.unroll(HC):
                            rstd_v = Rstd[r_v, c]
                            winj_v = T.Cast(accum, Weights[r_v, c])
                            dot_v = 0.0
                            asum_v = 0.0
                            bsum_v = 0.0

                            if tid < WV:
                                for e in T.vectorized(VEC):
                                    u_loc[e] = UpdatedHyper[r_v, c, tid, e]
                                for e in T.vectorized(VEC):
                                    ds_loc[e] = dHyperSkip[r_v, c, tid, e]
                                for e in T.vectorized(VEC):
                                    dn_loc[e] = dNormed[r_v, c, tid, e]
                                if HAS_WEIGHT:
                                    for e in T.vectorized(VEC):
                                        nw_loc[e] = NormWeight[c, tid, e]

                                for e in T.unroll(VEC):
                                    if HAS_WEIGHT:
                                        wv = T.Cast(accum, nw_loc[e])
                                        if HAS_OFFSET:
                                            wv = wv + OFFSET_f
                                    else:
                                        wv = 1.0
                                    xh = T.Cast(accum, u_loc[e]) * rstd_v
                                    dnv = T.Cast(accum, dn_loc[e])
                                    dsv = T.Cast(accum, ds_loc[e])
                                    yv = T.Cast(accum, y_loc[e])
                                    if USE_DW_SMEM:
                                        dw_sh[c, e, tid] = dw_sh[c, e, tid] + dnv * xh
                                    elif HAS_WEIGHT:
                                        DWPartials[bx, c, tid, e] = DWPartials[bx, c, tid, e] + dnv * xh
                                    dot_v = dot_v + (dnv * wv) * xh
                                    asum_v = asum_v + (dsv + rstd_v * dnv * wv) * yv
                                    bsum_v = bsum_v + xh * yv

                            s_red[0, tid] = dot_v
                            s_red[1, tid] = asum_v
                            s_red[2, tid] = bsum_v
                            T.sync_threads()

                            if BV >= 96:
                                if tid < 96:
                                    ch = tid // 32
                                    ll = tid - ch * 32
                                    acc_w = 0.0
                                    for w_i in T.unroll(NUM_WARPS):
                                        acc_w = acc_w + s_red[ch, w_i * 32 + ll]
                                    s_w0[ch, ll] = acc_w
                            elif BV == 64:
                                if tid < 32:
                                    s_w0[0, tid] = s_red[0, tid] + s_red[0, 32 + tid]
                                    s_w0[1, tid] = s_red[1, tid] + s_red[1, 32 + tid]
                                    s_w0[2, tid] = s_red[2, tid] + s_red[2, 32 + tid]
                            else:
                                s_w0[0, tid] = s_red[0, tid]
                                s_w0[1, tid] = s_red[1, tid]
                                s_w0[2, tid] = s_red[2, tid]
                            T.sync_threads()

                            if tid < 3:
                                acc0 = 0.0
                                acc1 = 0.0
                                acc2 = 0.0
                                acc3 = 0.0
                                for k in T.unroll(8):
                                    acc0 = acc0 + s_w0[tid, k * 4 + 0]
                                    acc1 = acc1 + s_w0[tid, k * 4 + 1]
                                    acc2 = acc2 + s_w0[tid, k * 4 + 2]
                                    acc3 = acc3 + s_w0[tid, k * 4 + 3]
                                stat_sh[tid] = (acc0 + acc1) + (acc2 + acc3)
                            T.sync_threads()

                            c1_v = stat_sh[0] / H_f
                            if tid == 0:
                                dWeights[r_v, c] = T.Cast(w_ts, stat_sh[1] - (rstd_v * c1_v) * stat_sh[2])

                            if tid < WV:
                                for e in T.unroll(VEC):
                                    if HAS_WEIGHT:
                                        wv = T.Cast(accum, nw_loc[e])
                                        if HAS_OFFSET:
                                            wv = wv + OFFSET_f
                                    else:
                                        wv = 1.0
                                    xh = T.Cast(accum, u_loc[e]) * rstd_v
                                    dh_v = T.Cast(accum, ds_loc[e]) + rstd_v * (
                                        T.Cast(accum, dn_loc[e]) * wv - xh * c1_v
                                    )
                                    dh_out[e] = T.Cast(x_ts, dh_v)
                                    dsub_acc[e] = dsub_acc[e] + dh_v * winj_v
                                for e in T.vectorized(VEC):
                                    dHyper[r_v, c, tid, e] = dh_out[e]

                        if tid < WV:
                            for e in T.unroll(VEC):
                                dsub_out[e] = T.Cast(y_ts, dsub_acc[e])
                            for e in T.vectorized(VEC):
                                dSublayer[r_v, tid, e] = dsub_out[e]

                    if USE_DW_SMEM:
                        if tid < WV:
                            for c in T.unroll(HC):
                                for e in T.unroll(VEC):
                                    dw_out[e] = dw_sh[c, e, tid]
                                if DW_SPLIT4:
                                    for e in T.vectorized(4):
                                        DWPartials[bx, c, tid, e] = dw_out[e]
                                    for e in T.vectorized(4):
                                        DWPartials[bx, c, tid, 4 + e] = dw_out[4 + e]
                                else:
                                    for e in T.vectorized(VEC):
                                        DWPartials[bx, c, tid, e] = dw_out[e]

            return gated_residual_inject_rms_norm_bwd_ht1

        if HT == 2:
            USE_DW_SMEM = HAS_WEIGHT and (HC * 2 * VEC * BV * 4 <= 45056)

            @T.prim_func
            def gated_residual_inject_rms_norm_bwd_ht2(
                UpdatedHyper: T.Tensor((N, HC, WV, VEC), u_ts),
                Sublayer: T.Tensor((N, WV, VEC), y_ts),
                Weights: T.Tensor((N, HC), w_ts),
                NormWeight: T.Tensor((W_HC, W_WV, W_VEC), nw_ts),
                Rstd: T.Tensor((N, HC), accum),
                dHyperSkip: T.Tensor((N, HC, WV, VEC), ds_ts),
                dNormed: T.Tensor((N, HC, WV, VEC), dn_ts),
                dHyper: T.Tensor((N, HC, WV, VEC), x_ts),
                dSublayer: T.Tensor((N, WV, VEC), y_ts),
                dWeights: T.Tensor((N, HC), w_ts),
                DWPartials: T.Tensor((DW_PB, W_HC, W_WV, W_VEC), accum),
            ):
                with T.Kernel(PB, threads=BV) as (bx,):
                    tid = T.get_thread_binding(0)
                    v0 = tid
                    v1 = BV + tid

                    s_red = T.alloc_shared((3, BV), accum)
                    s_w0 = T.alloc_shared((3, 33), accum)
                    stat_sh = T.alloc_shared((3,), accum)
                    if USE_DW_SMEM:
                        dw_sh = T.alloc_shared((HC, 2, VEC, BV), accum)

                    ya = T.alloc_local((VEC,), y_ts)
                    yb = T.alloc_local((VEC,), y_ts)
                    dsub_a = T.alloc_local((VEC,), accum)
                    dsub_b = T.alloc_local((VEC,), accum)
                    dsub_out = T.alloc_local((VEC,), y_ts)
                    ua = T.alloc_local((VEC,), u_ts)
                    ub = T.alloc_local((VEC,), u_ts)
                    dsa = T.alloc_local((VEC,), ds_ts)
                    dsb = T.alloc_local((VEC,), ds_ts)
                    dna = T.alloc_local((VEC,), dn_ts)
                    dnb = T.alloc_local((VEC,), dn_ts)
                    dh_out = T.alloc_local((VEC,), x_ts)
                    if HAS_WEIGHT:
                        nwa = T.alloc_local((VEC,), nw_ts)
                        nwb = T.alloc_local((VEC,), nw_ts)
                        dw_out = T.alloc_local((VEC,), accum)
                    else:
                        _nw_ref = T.alloc_local((1,), nw_ts)
                        _nw_ref[0] = NormWeight[0, 0, 0]

                    r_v = T.alloc_var("int32")
                    rstd_v = T.alloc_var(accum)
                    winj_v = T.alloc_var(accum)
                    dot_v = T.alloc_var(accum)
                    asum_v = T.alloc_var(accum)
                    bsum_v = T.alloc_var(accum)
                    wv = T.alloc_var(accum)
                    xh = T.alloc_var(accum)
                    dnv = T.alloc_var(accum)
                    dsv = T.alloc_var(accum)
                    yv = T.alloc_var(accum)
                    acc_w = T.alloc_var(accum)
                    acc0 = T.alloc_var(accum)
                    acc1 = T.alloc_var(accum)
                    acc2 = T.alloc_var(accum)
                    acc3 = T.alloc_var(accum)
                    c1_v = T.alloc_var(accum)
                    dh_v = T.alloc_var(accum)

                    if not HAS_WEIGHT:
                        if (bx == 0) & (tid == 0):
                            DWPartials[0, 0, 0, 0] = 0.0

                    if USE_DW_SMEM:
                        for c in T.unroll(HC):
                            for e in T.unroll(VEC):
                                dw_sh[c, 0, e, tid] = 0.0
                                dw_sh[c, 1, e, tid] = 0.0
                    elif HAS_WEIGHT:
                        for c in T.unroll(HC):
                            for e in T.unroll(VEC):
                                DWPartials[bx, c, v0, e] = 0.0
                            if v1 < WV:
                                for e in T.unroll(VEC):
                                    DWPartials[bx, c, v1, e] = 0.0

                    base_rows = N // PB
                    rem_rows = N % PB
                    r_start = bx * base_rows + T.min(bx, rem_rows)
                    r_count = base_rows + T.if_then_else(bx < rem_rows, 1, 0)

                    for step in T.serial(r_count):
                        r_v = r_start + step
                        for e in T.vectorized(VEC):
                            ya[e] = Sublayer[r_v, v0, e]
                        for e in T.unroll(VEC):
                            dsub_a[e] = 0.0
                        if v1 < WV:
                            for e in T.vectorized(VEC):
                                yb[e] = Sublayer[r_v, v1, e]
                            for e in T.unroll(VEC):
                                dsub_b[e] = 0.0

                        for c in T.unroll(HC):
                            rstd_v = Rstd[r_v, c]
                            winj_v = T.Cast(accum, Weights[r_v, c])
                            dot_v = 0.0
                            asum_v = 0.0
                            bsum_v = 0.0

                            for e in T.vectorized(VEC):
                                ua[e] = UpdatedHyper[r_v, c, v0, e]
                            for e in T.vectorized(VEC):
                                dsa[e] = dHyperSkip[r_v, c, v0, e]
                            for e in T.vectorized(VEC):
                                dna[e] = dNormed[r_v, c, v0, e]
                            if HAS_WEIGHT:
                                for e in T.vectorized(VEC):
                                    nwa[e] = NormWeight[c, v0, e]
                            if v1 < WV:
                                for e in T.vectorized(VEC):
                                    ub[e] = UpdatedHyper[r_v, c, v1, e]
                                for e in T.vectorized(VEC):
                                    dsb[e] = dHyperSkip[r_v, c, v1, e]
                                for e in T.vectorized(VEC):
                                    dnb[e] = dNormed[r_v, c, v1, e]
                                if HAS_WEIGHT:
                                    for e in T.vectorized(VEC):
                                        nwb[e] = NormWeight[c, v1, e]

                            for e in T.unroll(VEC):
                                if HAS_WEIGHT:
                                    wv = T.Cast(accum, nwa[e])
                                    if HAS_OFFSET:
                                        wv = wv + OFFSET_f
                                else:
                                    wv = 1.0
                                xh = T.Cast(accum, ua[e]) * rstd_v
                                dnv = T.Cast(accum, dna[e])
                                dsv = T.Cast(accum, dsa[e])
                                yv = T.Cast(accum, ya[e])
                                if USE_DW_SMEM:
                                    dw_sh[c, 0, e, tid] = dw_sh[c, 0, e, tid] + dnv * xh
                                elif HAS_WEIGHT:
                                    DWPartials[bx, c, v0, e] = DWPartials[bx, c, v0, e] + dnv * xh
                                dot_v = dot_v + (dnv * wv) * xh
                                asum_v = asum_v + (dsv + rstd_v * dnv * wv) * yv
                                bsum_v = bsum_v + xh * yv

                            if v1 < WV:
                                for e in T.unroll(VEC):
                                    if HAS_WEIGHT:
                                        wv = T.Cast(accum, nwb[e])
                                        if HAS_OFFSET:
                                            wv = wv + OFFSET_f
                                    else:
                                        wv = 1.0
                                    xh = T.Cast(accum, ub[e]) * rstd_v
                                    dnv = T.Cast(accum, dnb[e])
                                    dsv = T.Cast(accum, dsb[e])
                                    yv = T.Cast(accum, yb[e])
                                    if USE_DW_SMEM:
                                        dw_sh[c, 1, e, tid] = dw_sh[c, 1, e, tid] + dnv * xh
                                    elif HAS_WEIGHT:
                                        DWPartials[bx, c, v1, e] = DWPartials[bx, c, v1, e] + dnv * xh
                                    dot_v = dot_v + (dnv * wv) * xh
                                    asum_v = asum_v + (dsv + rstd_v * dnv * wv) * yv
                                    bsum_v = bsum_v + xh * yv

                            s_red[0, tid] = dot_v
                            s_red[1, tid] = asum_v
                            s_red[2, tid] = bsum_v
                            T.sync_threads()

                            if tid < 96:
                                ch = tid // 32
                                ll = tid - ch * 32
                                acc_w = 0.0
                                for w_i in T.unroll(NUM_WARPS):
                                    acc_w = acc_w + s_red[ch, w_i * 32 + ll]
                                s_w0[ch, ll] = acc_w
                            T.sync_threads()

                            if tid < 3:
                                acc0 = 0.0
                                acc1 = 0.0
                                acc2 = 0.0
                                acc3 = 0.0
                                for k in T.unroll(8):
                                    acc0 = acc0 + s_w0[tid, k * 4 + 0]
                                    acc1 = acc1 + s_w0[tid, k * 4 + 1]
                                    acc2 = acc2 + s_w0[tid, k * 4 + 2]
                                    acc3 = acc3 + s_w0[tid, k * 4 + 3]
                                stat_sh[tid] = (acc0 + acc1) + (acc2 + acc3)
                            T.sync_threads()

                            c1_v = stat_sh[0] / H_f
                            if tid == 0:
                                dWeights[r_v, c] = T.Cast(w_ts, stat_sh[1] - (rstd_v * c1_v) * stat_sh[2])

                            for e in T.unroll(VEC):
                                if HAS_WEIGHT:
                                    wv = T.Cast(accum, nwa[e])
                                    if HAS_OFFSET:
                                        wv = wv + OFFSET_f
                                else:
                                    wv = 1.0
                                xh = T.Cast(accum, ua[e]) * rstd_v
                                dh_v = T.Cast(accum, dsa[e]) + rstd_v * (T.Cast(accum, dna[e]) * wv - xh * c1_v)
                                dh_out[e] = T.Cast(x_ts, dh_v)
                                dsub_a[e] = dsub_a[e] + dh_v * winj_v
                            for e in T.vectorized(VEC):
                                dHyper[r_v, c, v0, e] = dh_out[e]

                            if v1 < WV:
                                for e in T.unroll(VEC):
                                    if HAS_WEIGHT:
                                        wv = T.Cast(accum, nwb[e])
                                        if HAS_OFFSET:
                                            wv = wv + OFFSET_f
                                    else:
                                        wv = 1.0
                                    xh = T.Cast(accum, ub[e]) * rstd_v
                                    dh_v = T.Cast(accum, dsb[e]) + rstd_v * (T.Cast(accum, dnb[e]) * wv - xh * c1_v)
                                    dh_out[e] = T.Cast(x_ts, dh_v)
                                    dsub_b[e] = dsub_b[e] + dh_v * winj_v
                                for e in T.vectorized(VEC):
                                    dHyper[r_v, c, v1, e] = dh_out[e]

                        for e in T.unroll(VEC):
                            dsub_out[e] = T.Cast(y_ts, dsub_a[e])
                        for e in T.vectorized(VEC):
                            dSublayer[r_v, v0, e] = dsub_out[e]
                        if v1 < WV:
                            for e in T.unroll(VEC):
                                dsub_out[e] = T.Cast(y_ts, dsub_b[e])
                            for e in T.vectorized(VEC):
                                dSublayer[r_v, v1, e] = dsub_out[e]

                    if USE_DW_SMEM:
                        for c in T.unroll(HC):
                            for e in T.unroll(VEC):
                                dw_out[e] = dw_sh[c, 0, e, tid]
                            if DW_SPLIT4:
                                for e in T.vectorized(4):
                                    DWPartials[bx, c, v0, e] = dw_out[e]
                                for e in T.vectorized(4):
                                    DWPartials[bx, c, v0, 4 + e] = dw_out[4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    DWPartials[bx, c, v0, e] = dw_out[e]
                            if v1 < WV:
                                for e in T.unroll(VEC):
                                    dw_out[e] = dw_sh[c, 1, e, tid]
                                if DW_SPLIT4:
                                    for e in T.vectorized(4):
                                        DWPartials[bx, c, v1, e] = dw_out[e]
                                    for e in T.vectorized(4):
                                        DWPartials[bx, c, v1, 4 + e] = dw_out[4 + e]
                                else:
                                    for e in T.vectorized(VEC):
                                        DWPartials[bx, c, v1, e] = dw_out[e]

            return gated_residual_inject_rms_norm_bwd_ht2

        NUM_TILES = (WV + BV - 1) // BV

        @T.prim_func
        def gated_residual_inject_rms_norm_bwd_vec(
            UpdatedHyper: T.Tensor((N, HC, WV, VEC), u_ts),
            Sublayer: T.Tensor((N, WV, VEC), y_ts),
            Weights: T.Tensor((N, HC), w_ts),
            NormWeight: T.Tensor((W_HC, W_WV, W_VEC), nw_ts),
            Rstd: T.Tensor((N, HC), accum),
            dHyperSkip: T.Tensor((N, HC, WV, VEC), ds_ts),
            dNormed: T.Tensor((N, HC, WV, VEC), dn_ts),
            dHyper: T.Tensor((N, HC, WV, VEC), x_ts),
            dSublayer: T.Tensor((N, WV, VEC), y_ts),
            dWeights: T.Tensor((N, HC), w_ts),
            DWPartials: T.Tensor((DW_PB, W_HC, W_WV, W_VEC), accum),
        ):
            with T.Kernel(PB, threads=BV) as (bx,):
                tid = T.get_thread_binding(0)
                s_red = T.alloc_shared((3, BV), accum)
                s_w0 = T.alloc_shared((3, 33), accum)
                stat_sh = T.alloc_shared((3,), accum)
                y_loc = T.alloc_local((VEC,), y_ts)
                u_loc = T.alloc_local((VEC,), u_ts)
                ds_loc = T.alloc_local((VEC,), ds_ts)
                dn_loc = T.alloc_local((VEC,), dn_ts)
                nw_loc = T.alloc_local((VEC,), nw_ts)
                dh_out = T.alloc_local((VEC,), x_ts)
                dsub_loc = T.alloc_local((VEC,), y_ts)
                if not HAS_WEIGHT:
                    _nw_ref = T.alloc_local((1,), nw_ts)
                    _nw_ref[0] = NormWeight[0, 0, 0]

                r_v = T.alloc_var("int32")
                rstd_v = T.alloc_var(accum)
                winj_v = T.alloc_var(accum)
                dot_v = T.alloc_var(accum)
                asum_v = T.alloc_var(accum)
                bsum_v = T.alloc_var(accum)
                wv = T.alloc_var(accum)
                xh = T.alloc_var(accum)
                dnv = T.alloc_var(accum)
                dsv = T.alloc_var(accum)
                yv = T.alloc_var(accum)
                acc_w = T.alloc_var(accum)
                acc0 = T.alloc_var(accum)
                acc1 = T.alloc_var(accum)
                acc2 = T.alloc_var(accum)
                acc3 = T.alloc_var(accum)
                c1_v = T.alloc_var(accum)
                dh_v = T.alloc_var(accum)

                if not HAS_WEIGHT:
                    if (bx == 0) & (tid == 0):
                        DWPartials[0, 0, 0, 0] = 0.0
                else:
                    for c in T.unroll(HC):
                        for ht in T.serial(NUM_TILES):
                            vc = ht * BV + tid
                            if vc < WV:
                                for e in T.unroll(VEC):
                                    DWPartials[bx, c, vc, e] = 0.0

                base_rows = N // PB
                rem_rows = N % PB
                r_start = bx * base_rows + T.min(bx, rem_rows)
                r_count = base_rows + T.if_then_else(bx < rem_rows, 1, 0)

                for step in T.serial(r_count):
                    r_v = r_start + step
                    for ht in T.serial(NUM_TILES):
                        vc = ht * BV + tid
                        if vc < WV:
                            for e in T.unroll(VEC):
                                dsub_loc[e] = T.Cast(y_ts, 0.0)
                            for e in T.vectorized(VEC):
                                dSublayer[r_v, vc, e] = dsub_loc[e]

                    for c in T.unroll(HC):
                        rstd_v = Rstd[r_v, c]
                        winj_v = T.Cast(accum, Weights[r_v, c])
                        dot_v = 0.0
                        asum_v = 0.0
                        bsum_v = 0.0

                        for ht in T.serial(NUM_TILES):
                            vc = ht * BV + tid
                            if vc < WV:
                                for e in T.vectorized(VEC):
                                    y_loc[e] = Sublayer[r_v, vc, e]
                                for e in T.vectorized(VEC):
                                    u_loc[e] = UpdatedHyper[r_v, c, vc, e]
                                for e in T.vectorized(VEC):
                                    ds_loc[e] = dHyperSkip[r_v, c, vc, e]
                                for e in T.vectorized(VEC):
                                    dn_loc[e] = dNormed[r_v, c, vc, e]
                                if HAS_WEIGHT:
                                    for e in T.vectorized(VEC):
                                        nw_loc[e] = NormWeight[c, vc, e]
                                for e in T.unroll(VEC):
                                    if HAS_WEIGHT:
                                        wv = T.Cast(accum, nw_loc[e])
                                        if HAS_OFFSET:
                                            wv = wv + OFFSET_f
                                    else:
                                        wv = 1.0
                                    xh = T.Cast(accum, u_loc[e]) * rstd_v
                                    dnv = T.Cast(accum, dn_loc[e])
                                    dsv = T.Cast(accum, ds_loc[e])
                                    yv = T.Cast(accum, y_loc[e])
                                    if HAS_WEIGHT:
                                        DWPartials[bx, c, vc, e] = DWPartials[bx, c, vc, e] + dnv * xh
                                    dot_v = dot_v + (dnv * wv) * xh
                                    asum_v = asum_v + (dsv + rstd_v * dnv * wv) * yv
                                    bsum_v = bsum_v + xh * yv

                        s_red[0, tid] = dot_v
                        s_red[1, tid] = asum_v
                        s_red[2, tid] = bsum_v
                        T.sync_threads()

                        if tid < 96:
                            ch = tid // 32
                            ll = tid - ch * 32
                            acc_w = 0.0
                            for w_i in T.unroll(NUM_WARPS):
                                acc_w = acc_w + s_red[ch, w_i * 32 + ll]
                            s_w0[ch, ll] = acc_w
                        T.sync_threads()

                        if tid < 3:
                            acc0 = 0.0
                            acc1 = 0.0
                            acc2 = 0.0
                            acc3 = 0.0
                            for k in T.unroll(8):
                                acc0 = acc0 + s_w0[tid, k * 4 + 0]
                                acc1 = acc1 + s_w0[tid, k * 4 + 1]
                                acc2 = acc2 + s_w0[tid, k * 4 + 2]
                                acc3 = acc3 + s_w0[tid, k * 4 + 3]
                            stat_sh[tid] = (acc0 + acc1) + (acc2 + acc3)
                        T.sync_threads()

                        c1_v = stat_sh[0] / H_f
                        if tid == 0:
                            dWeights[r_v, c] = T.Cast(w_ts, stat_sh[1] - (rstd_v * c1_v) * stat_sh[2])

                        for ht in T.serial(NUM_TILES):
                            vc = ht * BV + tid
                            if vc < WV:
                                for e in T.vectorized(VEC):
                                    u_loc[e] = UpdatedHyper[r_v, c, vc, e]
                                for e in T.vectorized(VEC):
                                    ds_loc[e] = dHyperSkip[r_v, c, vc, e]
                                for e in T.vectorized(VEC):
                                    dn_loc[e] = dNormed[r_v, c, vc, e]
                                for e in T.vectorized(VEC):
                                    dsub_loc[e] = dSublayer[r_v, vc, e]
                                if HAS_WEIGHT:
                                    for e in T.vectorized(VEC):
                                        nw_loc[e] = NormWeight[c, vc, e]
                                for e in T.unroll(VEC):
                                    if HAS_WEIGHT:
                                        wv = T.Cast(accum, nw_loc[e])
                                        if HAS_OFFSET:
                                            wv = wv + OFFSET_f
                                    else:
                                        wv = 1.0
                                    xh = T.Cast(accum, u_loc[e]) * rstd_v
                                    dh_v = T.Cast(accum, ds_loc[e]) + rstd_v * (
                                        T.Cast(accum, dn_loc[e]) * wv - xh * c1_v
                                    )
                                    dh_out[e] = T.Cast(x_ts, dh_v)
                                    dsub_loc[e] = T.Cast(y_ts, T.Cast(accum, dsub_loc[e]) + dh_v * winj_v)
                                for e in T.vectorized(VEC):
                                    dHyper[r_v, c, vc, e] = dh_out[e]
                                for e in T.vectorized(VEC):
                                    dSublayer[r_v, vc, e] = dsub_loc[e]

        return gated_residual_inject_rms_norm_bwd_vec

    BV = 128 if H >= 128 else (64 if H >= 64 else 32)
    NUM_WARPS = BV // 32
    NUM_TILES = (H + BV - 1) // BV
    W_HC = HC if HAS_WEIGHT else 1
    W_H = H if HAS_WEIGHT else 1

    @T.prim_func
    def gated_residual_inject_rms_norm_bwd_gen(
        UpdatedHyper: T.Tensor((N, HC, H), u_ts),
        Sublayer: T.Tensor((N, H), y_ts),
        Weights: T.Tensor((N, HC), w_ts),
        NormWeight: T.Tensor((W_HC, W_H), nw_ts),
        Rstd: T.Tensor((N, HC), accum),
        dHyperSkip: T.Tensor((N, HC, H), ds_ts),
        dNormed: T.Tensor((N, HC, H), dn_ts),
        dHyper: T.Tensor((N, HC, H), x_ts),
        dSublayer: T.Tensor((N, H), y_ts),
        dWeights: T.Tensor((N, HC), w_ts),
        DWPartials: T.Tensor((DW_PB, W_HC, W_H), accum),
    ):
        with T.Kernel(PB, threads=BV) as (bx,):
            tid = T.get_thread_binding(0)
            s_red = T.alloc_shared((3, BV), accum)
            s_w0 = T.alloc_shared((3, 33), accum)
            stat_sh = T.alloc_shared((3,), accum)
            if not HAS_WEIGHT:
                _nw_ref = T.alloc_local((1,), nw_ts)
                _nw_ref[0] = NormWeight[0, 0]

            r_v = T.alloc_var("int32")
            rstd_v = T.alloc_var(accum)
            winj_v = T.alloc_var(accum)
            dot_v = T.alloc_var(accum)
            asum_v = T.alloc_var(accum)
            bsum_v = T.alloc_var(accum)
            wv = T.alloc_var(accum)
            xh = T.alloc_var(accum)
            dnv = T.alloc_var(accum)
            dsv = T.alloc_var(accum)
            yv = T.alloc_var(accum)
            acc_w = T.alloc_var(accum)
            acc0 = T.alloc_var(accum)
            acc1 = T.alloc_var(accum)
            acc2 = T.alloc_var(accum)
            acc3 = T.alloc_var(accum)
            c1_v = T.alloc_var(accum)
            dh_v = T.alloc_var(accum)

            if not HAS_WEIGHT:
                if (bx == 0) & (tid == 0):
                    DWPartials[0, 0, 0] = 0.0
            else:
                for c in T.unroll(HC):
                    for ht in T.serial(NUM_TILES):
                        col = ht * BV + tid
                        if col < H:
                            DWPartials[bx, c, col] = 0.0

            base_rows = N // PB
            rem_rows = N % PB
            r_start = bx * base_rows + T.min(bx, rem_rows)
            r_count = base_rows + T.if_then_else(bx < rem_rows, 1, 0)

            for step in T.serial(r_count):
                r_v = r_start + step
                for ht in T.serial(NUM_TILES):
                    col = ht * BV + tid
                    if col < H:
                        dSublayer[r_v, col] = T.Cast(y_ts, 0.0)

                for c in T.unroll(HC):
                    rstd_v = Rstd[r_v, c]
                    winj_v = T.Cast(accum, Weights[r_v, c])
                    dot_v = 0.0
                    asum_v = 0.0
                    bsum_v = 0.0
                    for ht in T.serial(NUM_TILES):
                        col = ht * BV + tid
                        if col < H:
                            if HAS_WEIGHT:
                                wv = T.Cast(accum, NormWeight[c, col])
                                if HAS_OFFSET:
                                    wv = wv + OFFSET_f
                            else:
                                wv = 1.0
                            xh = T.Cast(accum, UpdatedHyper[r_v, c, col]) * rstd_v
                            dnv = T.Cast(accum, dNormed[r_v, c, col])
                            dsv = T.Cast(accum, dHyperSkip[r_v, c, col])
                            yv = T.Cast(accum, Sublayer[r_v, col])
                            if HAS_WEIGHT:
                                DWPartials[bx, c, col] = DWPartials[bx, c, col] + dnv * xh
                            dot_v = dot_v + (dnv * wv) * xh
                            asum_v = asum_v + (dsv + rstd_v * dnv * wv) * yv
                            bsum_v = bsum_v + xh * yv

                    s_red[0, tid] = dot_v
                    s_red[1, tid] = asum_v
                    s_red[2, tid] = bsum_v
                    T.sync_threads()

                    if BV >= 96:
                        if tid < 96:
                            ch = tid // 32
                            ll = tid - ch * 32
                            acc_w = 0.0
                            for w_i in T.unroll(NUM_WARPS):
                                acc_w = acc_w + s_red[ch, w_i * 32 + ll]
                            s_w0[ch, ll] = acc_w
                    elif BV == 64:
                        if tid < 32:
                            s_w0[0, tid] = s_red[0, tid] + s_red[0, 32 + tid]
                            s_w0[1, tid] = s_red[1, tid] + s_red[1, 32 + tid]
                            s_w0[2, tid] = s_red[2, tid] + s_red[2, 32 + tid]
                    else:
                        s_w0[0, tid] = s_red[0, tid]
                        s_w0[1, tid] = s_red[1, tid]
                        s_w0[2, tid] = s_red[2, tid]
                    T.sync_threads()

                    if tid < 3:
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for k in T.unroll(8):
                            acc0 = acc0 + s_w0[tid, k * 4 + 0]
                            acc1 = acc1 + s_w0[tid, k * 4 + 1]
                            acc2 = acc2 + s_w0[tid, k * 4 + 2]
                            acc3 = acc3 + s_w0[tid, k * 4 + 3]
                        stat_sh[tid] = (acc0 + acc1) + (acc2 + acc3)
                    T.sync_threads()

                    c1_v = stat_sh[0] / H_f
                    if tid == 0:
                        dWeights[r_v, c] = T.Cast(w_ts, stat_sh[1] - (rstd_v * c1_v) * stat_sh[2])

                    for ht in T.serial(NUM_TILES):
                        col = ht * BV + tid
                        if col < H:
                            if HAS_WEIGHT:
                                wv = T.Cast(accum, NormWeight[c, col])
                                if HAS_OFFSET:
                                    wv = wv + OFFSET_f
                            else:
                                wv = 1.0
                            xh = T.Cast(accum, UpdatedHyper[r_v, c, col]) * rstd_v
                            dh_v = T.Cast(accum, dHyperSkip[r_v, c, col]) + rstd_v * (
                                T.Cast(accum, dNormed[r_v, c, col]) * wv - xh * c1_v
                            )
                            dHyper[r_v, c, col] = T.Cast(x_ts, dh_v)
                            dSublayer[r_v, col] = T.Cast(y_ts, T.Cast(accum, dSublayer[r_v, col]) + dh_v * winj_v)

    return gated_residual_inject_rms_norm_bwd_gen


def make_gated_residual_dw_reduce_prim_func(*, dim: int, w_dtype):
    """Build Stage-2 128-bit ``DWPartials [PB, D] -> DW [D]`` reducer ``@T.prim_func``."""
    D = int(dim)
    w_ts = _dtype_str(w_dtype)
    accum = "float32"
    PB = tilelang_dynamic("PB", "int32")

    if (D % 4) == 0 and D >= 128:
        DV = D // 4
        BV = 256 if DV >= 256 else 128

        @T.prim_func
        def gated_residual_dw_reduce_vec(
            DWPartials: T.Tensor((PB, DV, 4), accum),
            DW: T.Tensor((DV, 4), w_ts),
        ):
            with T.Kernel(T.ceildiv(DV, BV), threads=BV) as (bx,):
                tid = T.get_thread_binding(0)
                v_idx = bx * BV + tid
                acc_v = T.alloc_local((4,), accum)
                p_v = T.alloc_local((4,), accum)
                out_v = T.alloc_local((4,), w_ts)

                if v_idx < DV:
                    for e in T.unroll(4):
                        acc_v[e] = 0.0
                    for b in T.serial(PB):
                        for e in T.vectorized(4):
                            p_v[e] = DWPartials[b, v_idx, e]
                        for e in T.unroll(4):
                            acc_v[e] = acc_v[e] + p_v[e]
                    for e in T.unroll(4):
                        out_v[e] = T.Cast(w_ts, acc_v[e])
                    for e in T.vectorized(4):
                        DW[v_idx, e] = out_v[e]

        return gated_residual_dw_reduce_vec

    BV = 128 if D >= 128 else 32

    @T.prim_func
    def gated_residual_dw_reduce_gen(
        DWPartials: T.Tensor((PB, D), accum),
        DW: T.Tensor((D,), w_ts),
    ):
        with T.Kernel(T.ceildiv(D, BV), threads=BV) as (bx,):
            tid = T.get_thread_binding(0)
            col = bx * BV + tid
            acc_v = T.alloc_var(accum)
            if col < D:
                acc_v = 0.0
                for b in T.serial(PB):
                    acc_v = acc_v + DWPartials[b, col]
                DW[col] = T.Cast(w_ts, acc_v)

    return gated_residual_dw_reduce_gen


__all__ = (
    "_select_inject_rms_norm_bwd_layout",
    "_select_inject_rms_norm_layout",
    "make_gated_residual_dw_reduce_prim_func",
    "make_gated_residual_inject_rms_norm_bwd_prim_func",
    "make_gated_residual_inject_rms_norm_fwd_prim_func",
    "resolve_inject_rms_norm_bwd_blocks",
)
