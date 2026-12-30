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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL 6+ TB/s ``RMSNormGated`` forward & backward kernels.

Eliminates all four B300 HBM3e limiters across all 5 target models:

1. **Zero-barrier half-warp / 1-warp-per-group mode (``G in {128, 256, 512}``):**
   - **Nemotron 3.5** (``D=4096, NG=8, G=512, silu, norm_before_gate=False``):
     1 full warp (32 lanes, ``HT=2`` = 16 elems/lane) owns an entire group ``G=512``
     with **ZERO ``__syncthreads()`` in BOTH forward AND backward** (replacing W13's
     2 CTA barriers + 8-thread serial 64-float SMEM loop!), 128 threads = 4 groups/CTA
     in group-inner ``(NGP=2, bx)`` order, bank-conflict-free SoA ``sW``/``sDW``
     (16 KiB/CTA -> 8 CTAs/SM), and register-cached ``sig0..sig15`` (1 MUFU op/elem!).
   - **Kimi-K3 / Qwen3.5 / Qwen4-MoE / Qwen4-Exp** (``N=1.5M-2.1M, D=128, NG=1``):
     1 half-warp (16 lanes, ``4`` ``shfl.sync.bfly.b32``) owns an entire row with
     **ZERO ``__syncthreads()`` in the entire persistent row loop** (only 1 epilogue
     fold across 8 half-warps at CTA exit!).
2. **1-barrier CTA mode (``512 < G <= 4096``, ``HT=1``, ``BV = round_up_32(G // 8)``):**
   Covers **Nemotron ``D=8192, NG=8, G=1024``** (``BV=128``, 4 warps/CTA) and
   full-group ``D=2048..4096`` with double-buffered ``sWarp`` + bank-conflict-free SoA
   ``sW``/``sDW``/``sBuf`` (1 barrier/row, zero ``tanh`` recomputation).
3. **1-MUFU ``tanh.approx.f32`` sigmoid + 1-MUFU ``rsqrt.approx.f32`` +
   ``ld.global.cs.v4.b32`` / ``st.global.cs.v4.b32``:**
   Cuts MUFU ops in half vs ``ex2 + rcp`` and eliminates L2 write-allocate RFO on
   ``Out``, ``DX``, ``DGate`` while keeping ``Weight`` & ``DWPartials`` L2-hot.
4. **Full feature parity:** ``silu``/``sigmoid``, ``norm_before_gate=True/False``,
   ``rms_norm=True/False`` (mean-centered LayerNorm), ``has_gate=True/False``,
   ``bf16``/``fp16`` activations & gates, ``bf16``/``fp16``/``fp32`` weights & cotangents,
   symbolic ``N`` & ``PB`` single-cubin reuse.

Note:
    Intentionally omits ``from __future__ import annotations`` so CuTe DSL
    ``@cute.jit`` and ``@cute.kernel`` inspect live type objects at decoration
    and compilation time.
"""

import jax
import jax.numpy as jnp

from ._sm100_common import (
    _HAS_CUTLASS_SM100,
    _build_cute_rms_ffi_call,
    _cu_utils,
    _cuda_drv,
    _cute,
    _cutlass,
    _dsl_user_op,
    _dtype_kind,
    _f32_hex,
    _mlir_llvm,
    _pack_pair_ptx,
    _require_cutlass_sm100,
    _rsqrt_ieee_ptx,
    _shfl_reduce_sum_ptx,
    _sigmoid_fast_ptx,
    _unpack_pair_ptx,
)
from ._sm100_rms_norm import (
    _build_flush_dw_soa_ptx,
    _build_fold_dw_rows_ptx,
    _build_load_w_soa_ptx,
    _build_zero_dw_soa_ptx,
)


def resolve_cute_rms_gated_tiling(dim: int, n_groups: int) -> tuple[str, int, int]:
    """Return ``(mode, bv, ht)`` for 16-bit CuTe SM100 ``RMSNormGated``, or ``("none", 0, 0)``.

    - ``("warp", 128, 1)`` for ``G in {128, 256}``; ``("warp", 128, 2)`` for ``G == 512``.
    - ``("cta", bv, 1)`` for ``512 < G <= 4096`` with ``G % 8 == 0`` (``bv = round_up_32(G // 8)``).
    """
    d = int(dim)
    ng = int(n_groups)
    if ng <= 0 or (d % ng) != 0:
        return "none", 0, 0
    g = d // ng
    if g <= 0 or (g % 8) != 0 or g > 4096:
        return "none", 0, 0
    if g == 128:
        if ng != 1 and (ng % 2) != 0:
            return "none", 0, 0
        return "warp", 128, 1
    if g == 256:
        return "warp", 128, 1
    if g == 512:
        return "warp", 128, 2
    gv = g // 8
    bv = max(64, ((gv + 31) // 32) * 32)
    return "cta", bv, 1


def resolve_cute_rms_gated_bwd_blocks(num_rows: int, dim: int, n_groups: int) -> int:
    """Choose tail-wave-free 1-wave persistent ``PB`` across 148 B300 SMs for CuTe gated bwd."""
    nr = int(num_rows)
    d = int(dim)
    ng = max(1, int(n_groups))
    g = d // ng
    mode, bv, ht = resolve_cute_rms_gated_tiling(d, ng)
    if mode == "warp":
        if g == 128 and ng == 1:
            n_blks = (nr + 7) // 8
            return max(1, min(148 * 8, n_blks))
        if g in (256, 512) and ng == 1:
            n_blks = (nr + 3) // 4
            return max(1, min(148 * 6, n_blks))
        gr = 8 if (g == 128 and (ng % 8) == 0) else (4 if (ng % 4) == 0 else (2 if (ng % 2) == 0 else 1))
        ngp = max(1, ng // gr)
        ctas_per_sm = 8 if ht == 1 else 6
        target = 148 * ctas_per_sm
        return max(1, min(nr, (target + ngp - 1) // ngp))
    if bv <= 128:
        ctas_per_sm = 6
    elif bv <= 256:
        ctas_per_sm = 3
    elif bv <= 384:
        ctas_per_sm = 2
    else:
        ctas_per_sm = 2
    target = 148 * ctas_per_sm
    max_pb = max(1, min(target, (target + ng - 1) // ng))
    return max(1, min(max_pb, nr))


# -----------------------------------------------------------------------------
# PTX generators: Mode 1 (ZERO-BARRIER half-warp / 1-warp-per-group)
# -----------------------------------------------------------------------------


def _build_gated_warp_fwd_row_ptx(
    x_kind: int,
    g_kind: int,
    ht: int,
    shfl_width: int,
    bv_bytes: int,
    has_gate: bool,
    use_silu: bool,
    norm_before_gate: bool,
    rms_norm: bool,
    save_stats: bool,
    inv_g_hex: str,
    eps_hex: str,
) -> str:
    """Zero-barrier half-warp/warp ``RMSNormGated`` forward for one row (``G in {128, 256, 512}``).

    Operands:
        ``$0`` (l): ``x_ptr``
        ``$1`` (l): ``g_ptr``
        ``$2`` (l): ``o_ptr``
        ``$3`` (l): ``rstd_ptr``
        ``$4`` (l): ``mean_ptr``
        ``$5`` (r): ``s_w_thr``
        ``$6`` (r): ``valid_row``
        ``$7`` (r): ``is_leader``
    """
    gate_before = has_gate and (not norm_before_gate)
    gate_after = has_gate and norm_before_gate
    n_elems = 8 * ht

    lines = [
        "{",
        "  .reg .b32 x0, x1, x2, x3, _sa, _sb, _t0, _t1;",
        "  .reg .f32 f0, f1, gv0, gv1, th0, th1, sg0, sg1, w0, w1, _sf, s0, m0, inv;",
        "  .reg .pred pv, pl;",
    ]
    if ht == 2:
        lines.append("  .reg .b32 xb0, xb1, xb2, xb3;")
    if has_gate:
        lines.append("  .reg .b32 g0, g1, g2, g3;")
        if ht == 2:
            lines.append("  .reg .b32 gb0, gb1, gb2, gb3;")
    if x_kind == 2 or (has_gate and g_kind == 2):
        lines.append("  .reg .b16 _h0, _h1;")
    if gate_before:
        lines.append("  .reg .f32 " + ", ".join(f"u{k}" for k in range(n_elems)) + ";")

    lines.extend(
        [
            "  setp.ne.s32 pv, $6, 0;",
            "  mov.f32 s0, 0f00000000; mov.f32 m0, 0f00000000;",
            "  @pv ld.global.cs.v4.b32 {x0, x1, x2, x3}, [$0];",
        ]
    )
    if ht == 2:
        lines.append("  @pv ld.global.cs.v4.b32 {xb0, xb1, xb2, xb3}, [$0 + 512];")
    if has_gate:
        lines.append("  @pv ld.global.cs.v4.b32 {g0, g1, g2, g3}, [$1];")
        if ht == 2:
            lines.append("  @pv ld.global.cs.v4.b32 {gb0, gb1, gb2, gb3}, [$1 + 512];")

    tiles = (("x", "g"), ("xb", "gb")) if ht == 2 else (("x", "g"),)
    # Pass 1: compute u (if gate_before) + accumulate sum(u^2) (rms) or sum(u) (layernorm)
    for t_idx, (xp, gp) in enumerate(tiles):
        for w in range(4):
            e0 = t_idx * 8 + 2 * w
            e1 = e0 + 1
            for ul in _unpack_pair_ptx(f"{xp}{w}", "f0", "f1", x_kind):
                lines.append(f"  @pv {ul.strip()}")
            if gate_before:
                for ul in _unpack_pair_ptx(f"{gp}{w}", "gv0", "gv1", g_kind):
                    lines.append(f"  @pv {ul.strip()}")
                for sl in _sigmoid_fast_ptx("sg0", "gv0", "th0"):
                    lines.append(f"  @pv {sl.strip()}")
                for sl in _sigmoid_fast_ptx("sg1", "gv1", "th1"):
                    lines.append(f"  @pv {sl.strip()}")
                if use_silu:
                    lines.append("  @pv mul.rn.f32 sg0, gv0, sg0; @pv mul.rn.f32 sg1, gv1, sg1;")
                lines.append(f"  @pv mul.rn.f32 u{e0}, f0, sg0; @pv mul.rn.f32 u{e1}, f1, sg1;")
                if rms_norm:
                    lines.append(f"  @pv fma.rn.f32 s0, u{e0}, u{e0}, s0; @pv fma.rn.f32 s0, u{e1}, u{e1}, s0;")
                else:
                    lines.append(f"  @pv add.rn.f32 m0, m0, u{e0}; @pv add.rn.f32 m0, m0, u{e1};")
            else:
                if rms_norm:
                    lines.append("  @pv fma.rn.f32 s0, f0, f0, s0; @pv fma.rn.f32 s0, f1, f1, s0;")
                else:
                    lines.append("  @pv add.rn.f32 m0, m0, f0; @pv add.rn.f32 m0, m0, f1;")

    if not rms_norm:
        lines.extend(_shfl_reduce_sum_ptx("m0", width=shfl_width))
        lines.append(f"  mul.rn.f32 m0, m0, {inv_g_hex};")
        if save_stats:
            lines.extend(
                [
                    "  setp.ne.s32 pl, $7, 0; and.pred pl, pl, pv;",
                    "  @pl st.global.f32 [$4], m0;",
                ]
            )
        # Pass 2 for LayerNorm: sum((raw - m0)^2)
        for t_idx, (xp, _gp) in enumerate(tiles):
            for w in range(4):
                e0 = t_idx * 8 + 2 * w
                e1 = e0 + 1
                if gate_before:
                    lines.extend(
                        [
                            f"  @pv sub.rn.f32 f0, u{e0}, m0; @pv sub.rn.f32 f1, u{e1}, m0;",
                            "  @pv fma.rn.f32 s0, f0, f0, s0; @pv fma.rn.f32 s0, f1, f1, s0;",
                        ]
                    )
                else:
                    for ul in _unpack_pair_ptx(f"{xp}{w}", "f0", "f1", x_kind):
                        lines.append(f"  @pv {ul.strip()}")
                    lines.extend(
                        [
                            "  @pv sub.rn.f32 f0, f0, m0; @pv sub.rn.f32 f1, f1, m0;",
                            "  @pv fma.rn.f32 s0, f0, f0, s0; @pv fma.rn.f32 s0, f1, f1, s0;",
                        ]
                    )

    lines.extend(_shfl_reduce_sum_ptx("s0", width=shfl_width))
    lines.append(f"  fma.rn.f32 inv, s0, {inv_g_hex}, {eps_hex};")
    lines.extend(_rsqrt_ieee_ptx("inv", "f0", "f1"))
    if save_stats:
        lines.extend(
            [
                "  setp.ne.s32 pl, $7, 0; and.pred pl, pl, pv;",
                "  @pl st.global.f32 [$3], inv;",
            ]
        )

    # Normalize, scale by W, optional gate_after, pack & stream-store Out
    for t_idx, (xp, gp) in enumerate(tiles):
        sw_base = t_idx * 8 * bv_bytes
        for w in range(4):
            e0 = t_idx * 8 + 2 * w
            e1 = e0 + 1
            if gate_before:
                lines.append(f"  @pv mov.f32 f0, u{e0}; @pv mov.f32 f1, u{e1};")
            else:
                for ul in _unpack_pair_ptx(f"{xp}{w}", "f0", "f1", x_kind):
                    lines.append(f"  @pv {ul.strip()}")
            if not rms_norm:
                lines.append("  @pv sub.rn.f32 f0, f0, m0; @pv sub.rn.f32 f1, f1, m0;")
            off0 = sw_base + (2 * w) * bv_bytes
            off1 = sw_base + (2 * w + 1) * bv_bytes
            lines.append(
                f"  @pv ld.shared::cta.f32 w0, [$5 + {off0}];" if off0 else "  @pv ld.shared::cta.f32 w0, [$5];"
            )
            lines.append(f"  @pv ld.shared::cta.f32 w1, [$5 + {off1}];")
            lines.append("  @pv mul.rn.f32 f0, f0, inv; @pv mul.rn.f32 f1, f1, inv;")
            lines.append("  @pv mul.rn.f32 f0, f0, w0; @pv mul.rn.f32 f1, f1, w1;")
            if gate_after:
                for ul in _unpack_pair_ptx(f"{gp}{w}", "gv0", "gv1", g_kind):
                    lines.append(f"  @pv {ul.strip()}")
                for sl in _sigmoid_fast_ptx("sg0", "gv0", "th0"):
                    lines.append(f"  @pv {sl.strip()}")
                for sl in _sigmoid_fast_ptx("sg1", "gv1", "th1"):
                    lines.append(f"  @pv {sl.strip()}")
                if use_silu:
                    lines.append("  @pv mul.rn.f32 sg0, gv0, sg0; @pv mul.rn.f32 sg1, gv1, sg1;")
                lines.append("  @pv mul.rn.f32 f0, f0, sg0; @pv mul.rn.f32 f1, f1, sg1;")
            lines.append(f"  @pv {_pack_pair_ptx(f'{xp}{w}', 'f0', 'f1', x_kind).strip()}")
        o_off = t_idx * 512
        addr = "$2" if o_off == 0 else f"$2 + {o_off}"
        lines.append(f"  @pv st.global.cs.v4.b32 [{addr}], {{{xp}0, {xp}1, {xp}2, {xp}3}};")
    lines.append("}")
    return "\n".join(lines)


def _build_gated_warp_bwd_row_ptx(
    x_kind: int,
    g_kind: int,
    dy_kind: int,
    ht: int,
    shfl_width: int,
    bv_bytes: int,
    has_gate: bool,
    use_silu: bool,
    norm_before_gate: bool,
    rms_norm: bool,
    inv_g_hex: str,
) -> str:
    """Zero-barrier half-warp/warp ``RMSNormGated`` backward for one row (``G in {128, 256, 512}``).

    Caches ``sig0..sig{n-1}`` (for ``GATE_BEFORE_NORM``) or ``dz0..dz{n-1}`` (for
    ``GATE_AFTER_NORM``) in registers across the warp shuffle so ``tanh.approx.f32`` is
    evaluated ONLY ONCE per element, with ZERO ``__syncthreads()``!

    Operands:
        ``$0`` (l): ``x_ptr``
        ``$1`` (l): ``g_ptr``
        ``$2`` (l): ``dy_ptr``
        ``$3`` (l): ``dx_ptr``
        ``$4`` (l): ``dg_ptr``
        ``$5`` (f): ``rstd``
        ``$6`` (f): ``mean``
        ``$7`` (r): ``s_w_thr``
        ``$8`` (r): ``s_dw_thr``
        ``$9`` (r): ``valid_row``
    """
    gate_before = has_gate and (not norm_before_gate)
    gate_after = has_gate and norm_before_gate
    n_elems = 8 * ht
    dy_t1_off = 1024 if dy_kind == 0 else 512

    lines = [
        "{",
        "  .reg .b32 x0, x1, x2, x3, _sa, _sb, _t0, _t1;",
        "  .reg .f32 fx0, fx1, gv0, gv1, fdy0, fdy1, th0, th1, sg0, sg1, ga0, ga1, gp0, gp1;",
        "  .reg .f32 xh0, xh1, dx0, dx1, dg0, dg1, du0, du1, w0, w1, dw0, dw1, _sf, dot, sum0, c1, c0;",
        "  .reg .pred pv;",
    ]
    if ht == 2:
        lines.append("  .reg .b32 xb0, xb1, xb2, xb3;")
    if has_gate:
        lines.append("  .reg .b32 g0, g1, g2, g3;")
        if ht == 2:
            lines.append("  .reg .b32 gb0, gb1, gb2, gb3;")
    if dy_kind == 0:
        lines.append("  .reg .f32 y0, y1, y2, y3, y4, y5, y6, y7;")
        if ht == 2:
            lines.append("  .reg .f32 yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7;")
    else:
        lines.append("  .reg .b32 y0, y1, y2, y3;")
        if ht == 2:
            lines.append("  .reg .b32 yb0, yb1, yb2, yb3;")
    if x_kind == 2 or dy_kind == 2 or (has_gate and g_kind == 2):
        lines.append("  .reg .b16 _h0, _h1;")
    if gate_before:
        lines.append("  .reg .f32 " + ", ".join(f"cs{k}" for k in range(n_elems)) + ";")
    elif gate_after:
        lines.append("  .reg .f32 " + ", ".join(f"dz{k}" for k in range(n_elems)) + ";")

    lines.extend(
        [
            "  setp.ne.s32 pv, $9, 0;",
            "  mov.f32 dot, 0f00000000; mov.f32 sum0, 0f00000000;",
            "  @pv ld.global.cs.v4.b32 {x0, x1, x2, x3}, [$0];",
        ]
    )
    if has_gate:
        lines.append("  @pv ld.global.cs.v4.b32 {g0, g1, g2, g3}, [$1];")
    if dy_kind == 0:
        lines.extend(
            [
                "  @pv ld.global.cs.v4.f32 {y0, y1, y2, y3}, [$2];",
                "  @pv ld.global.cs.v4.f32 {y4, y5, y6, y7}, [$2 + 16];",
            ]
        )
    else:
        lines.append("  @pv ld.global.cs.v4.b32 {y0, y1, y2, y3}, [$2];")

    if ht == 2:
        lines.append("  @pv ld.global.cs.v4.b32 {xb0, xb1, xb2, xb3}, [$0 + 512];")
        if has_gate:
            lines.append("  @pv ld.global.cs.v4.b32 {gb0, gb1, gb2, gb3}, [$1 + 512];")
        if dy_kind == 0:
            lines.extend(
                [
                    f"  @pv ld.global.cs.v4.f32 {{yb0, yb1, yb2, yb3}}, [$2 + {dy_t1_off}];",
                    f"  @pv ld.global.cs.v4.f32 {{yb4, yb5, yb6, yb7}}, [$2 + {dy_t1_off + 16}];",
                ]
            )
        else:
            lines.append(f"  @pv ld.global.cs.v4.b32 {{yb0, yb1, yb2, yb3}}, [$2 + {dy_t1_off}];")

    tiles = (("x", "g", "y"), ("xb", "gb", "yb")) if ht == 2 else (("x", "g", "y"),)
    # Phase 1: compute dW, dot, sum0 (and DGate immediately if gate_after)
    for t_idx, (xp, gp, yp) in enumerate(tiles):
        sw_base = t_idx * 8 * bv_bytes
        for w in range(4):
            e0 = t_idx * 8 + 2 * w
            e1 = e0 + 1
            for ul in _unpack_pair_ptx(f"{xp}{w}", "fx0", "fx1", x_kind):
                lines.append(f"  @pv {ul.strip()}")
            if dy_kind == 0:
                lines.append(f"  @pv mov.f32 fdy0, {yp}{2 * w}; @pv mov.f32 fdy1, {yp}{2 * w + 1};")
            else:
                for ul in _unpack_pair_ptx(f"{yp}{w}", "fdy0", "fdy1", dy_kind):
                    lines.append(f"  @pv {ul.strip()}")
            off0 = sw_base + (2 * w) * bv_bytes
            off1 = sw_base + (2 * w + 1) * bv_bytes
            lines.extend(
                [
                    f"  @pv ld.shared::cta.f32 w0, [$7 + {off0}];" if off0 else "  @pv ld.shared::cta.f32 w0, [$7];",
                    f"  @pv ld.shared::cta.f32 w1, [$7 + {off1}];",
                    f"  @pv ld.shared::cta.f32 dw0, [$8 + {off0}];" if off0 else "  @pv ld.shared::cta.f32 dw0, [$8];",
                    f"  @pv ld.shared::cta.f32 dw1, [$8 + {off1}];",
                ]
            )

            if gate_before:
                for ul in _unpack_pair_ptx(f"{gp}{w}", "gv0", "gv1", g_kind):
                    lines.append(f"  @pv {ul.strip()}")
                for sl in _sigmoid_fast_ptx("sg0", "gv0", "th0"):
                    lines.append(f"  @pv {sl.strip()}")
                for sl in _sigmoid_fast_ptx("sg1", "gv1", "th1"):
                    lines.append(f"  @pv {sl.strip()}")
                lines.append(f"  @pv mov.f32 cs{e0}, sg0; @pv mov.f32 cs{e1}, sg1;")
                if use_silu:
                    lines.append("  @pv mul.rn.f32 ga0, gv0, sg0; @pv mul.rn.f32 ga1, gv1, sg1;")
                else:
                    lines.append("  @pv mov.f32 ga0, sg0; @pv mov.f32 ga1, sg1;")
                lines.append("  @pv mul.rn.f32 xh0, fx0, ga0; @pv mul.rn.f32 xh1, fx1, ga1;")
                if not rms_norm:
                    lines.append("  @pv sub.rn.f32 xh0, xh0, $6; @pv sub.rn.f32 xh1, xh1, $6;")
                lines.extend(
                    [
                        "  @pv mul.rn.f32 xh0, xh0, $5; @pv mul.rn.f32 xh1, xh1, $5;",
                        "  @pv fma.rn.f32 dw0, fdy0, xh0, dw0; @pv fma.rn.f32 dw1, fdy1, xh1, dw1;",
                        f"  @pv st.shared::cta.f32 [$8 + {off0}], dw0;"
                        if off0
                        else "  @pv st.shared::cta.f32 [$8], dw0;",
                        f"  @pv st.shared::cta.f32 [$8 + {off1}], dw1;",
                        "  @pv mul.rn.f32 dx0, fdy0, w0; @pv mul.rn.f32 dx1, fdy1, w1;",
                        "  @pv fma.rn.f32 dot, dx0, xh0, dot; @pv fma.rn.f32 dot, dx1, xh1, dot;",
                    ]
                )
                if not rms_norm:
                    lines.append("  @pv add.rn.f32 sum0, sum0, dx0; @pv add.rn.f32 sum0, sum0, dx1;")
            elif gate_after:
                if not rms_norm:
                    lines.append("  @pv sub.rn.f32 fx0, fx0, $6; @pv sub.rn.f32 fx1, fx1, $6;")
                lines.append("  @pv mul.rn.f32 xh0, fx0, $5; @pv mul.rn.f32 xh1, fx1, $5;")
                for ul in _unpack_pair_ptx(f"{gp}{w}", "gv0", "gv1", g_kind):
                    lines.append(f"  @pv {ul.strip()}")
                for sl in _sigmoid_fast_ptx("sg0", "gv0", "th0"):
                    lines.append(f"  @pv {sl.strip()}")
                for sl in _sigmoid_fast_ptx("sg1", "gv1", "th1"):
                    lines.append(f"  @pv {sl.strip()}")
                lines.append("  @pv sub.rn.f32 th0, 0f3F800000, sg0; @pv sub.rn.f32 th1, 0f3F800000, sg1;")
                if use_silu:
                    lines.extend(
                        [
                            "  @pv mul.rn.f32 ga0, gv0, sg0; @pv mul.rn.f32 ga1, gv1, sg1;",
                            "  @pv fma.rn.f32 gp0, gv0, th0, 0f3F800000; @pv mul.rn.f32 gp0, sg0, gp0;",
                            "  @pv fma.rn.f32 gp1, gv1, th1, 0f3F800000; @pv mul.rn.f32 gp1, sg1, gp1;",
                        ]
                    )
                else:
                    lines.extend(
                        [
                            "  @pv mov.f32 ga0, sg0; @pv mov.f32 ga1, sg1;",
                            "  @pv mul.rn.f32 gp0, sg0, th0; @pv mul.rn.f32 gp1, sg1, th1;",
                        ]
                    )
                lines.extend(
                    [
                        "  @pv mul.rn.f32 dg0, w0, xh0; @pv mul.rn.f32 dg0, dg0, fdy0; @pv mul.rn.f32 dg0, dg0, gp0;",
                        "  @pv mul.rn.f32 dg1, w1, xh1; @pv mul.rn.f32 dg1, dg1, fdy1; @pv mul.rn.f32 dg1, dg1, gp1;",
                        f"  @pv {_pack_pair_ptx(f'{gp}{w}', 'dg0', 'dg1', g_kind).strip()}",
                        f"  @pv mul.rn.f32 dz{e0}, fdy0, ga0; @pv mul.rn.f32 dz{e1}, fdy1, ga1;",
                        f"  @pv fma.rn.f32 dw0, dz{e0}, xh0, dw0; @pv fma.rn.f32 dw1, dz{e1}, xh1, dw1;",
                        f"  @pv st.shared::cta.f32 [$8 + {off0}], dw0;"
                        if off0
                        else "  @pv st.shared::cta.f32 [$8], dw0;",
                        f"  @pv st.shared::cta.f32 [$8 + {off1}], dw1;",
                        f"  @pv mul.rn.f32 dx0, dz{e0}, w0; @pv mul.rn.f32 dx1, dz{e1}, w1;",
                        "  @pv fma.rn.f32 dot, dx0, xh0, dot; @pv fma.rn.f32 dot, dx1, xh1, dot;",
                    ]
                )
                if not rms_norm:
                    lines.append("  @pv add.rn.f32 sum0, sum0, dx0; @pv add.rn.f32 sum0, sum0, dx1;")
            else:
                if not rms_norm:
                    lines.append("  @pv sub.rn.f32 fx0, fx0, $6; @pv sub.rn.f32 fx1, fx1, $6;")
                lines.extend(
                    [
                        "  @pv mul.rn.f32 xh0, fx0, $5; @pv mul.rn.f32 xh1, fx1, $5;",
                        "  @pv fma.rn.f32 dw0, fdy0, xh0, dw0; @pv fma.rn.f32 dw1, fdy1, xh1, dw1;",
                        f"  @pv st.shared::cta.f32 [$8 + {off0}], dw0;"
                        if off0
                        else "  @pv st.shared::cta.f32 [$8], dw0;",
                        f"  @pv st.shared::cta.f32 [$8 + {off1}], dw1;",
                        "  @pv mul.rn.f32 dx0, fdy0, w0; @pv mul.rn.f32 dx1, fdy1, w1;",
                        "  @pv fma.rn.f32 dot, dx0, xh0, dot; @pv fma.rn.f32 dot, dx1, xh1, dot;",
                    ]
                )
                if not rms_norm:
                    lines.append("  @pv add.rn.f32 sum0, sum0, dx0; @pv add.rn.f32 sum0, sum0, dx1;")
        if gate_after:
            dg_off = t_idx * 512
            addr = "$4" if dg_off == 0 else f"$4 + {dg_off}"
            lines.append(f"  @pv st.global.cs.v4.b32 [{addr}], {{{gp}0, {gp}1, {gp}2, {gp}3}};")

    # Zero-barrier half-warp / warp butterfly reduction
    lines.extend(_shfl_reduce_sum_ptx("dot", width=shfl_width))
    lines.append(f"  mul.rn.f32 c1, dot, {inv_g_hex};")
    if not rms_norm:
        lines.extend(_shfl_reduce_sum_ptx("sum0", width=shfl_width))
        lines.append(f"  mul.rn.f32 c0, sum0, {inv_g_hex};")

    # Phase 2: compute DX (and DGate for gate_before) & stream-store
    for t_idx, (xp, gp, yp) in enumerate(tiles):
        sw_base = t_idx * 8 * bv_bytes
        for w in range(4):
            e0 = t_idx * 8 + 2 * w
            e1 = e0 + 1
            for ul in _unpack_pair_ptx(f"{xp}{w}", "fx0", "fx1", x_kind):
                lines.append(f"  @pv {ul.strip()}")
            off0 = sw_base + (2 * w) * bv_bytes
            off1 = sw_base + (2 * w + 1) * bv_bytes
            lines.append(
                f"  @pv ld.shared::cta.f32 w0, [$7 + {off0}];" if off0 else "  @pv ld.shared::cta.f32 w0, [$7];"
            )
            lines.append(f"  @pv ld.shared::cta.f32 w1, [$7 + {off1}];")

            if gate_before:
                for ul in _unpack_pair_ptx(f"{gp}{w}", "gv0", "gv1", g_kind):
                    lines.append(f"  @pv {ul.strip()}")
                if dy_kind == 0:
                    lines.append(f"  @pv mov.f32 fdy0, {yp}{2 * w}; @pv mov.f32 fdy1, {yp}{2 * w + 1};")
                else:
                    for ul in _unpack_pair_ptx(f"{yp}{w}", "fdy0", "fdy1", dy_kind):
                        lines.append(f"  @pv {ul.strip()}")
                lines.extend(
                    [
                        f"  @pv mov.f32 sg0, cs{e0}; @pv mov.f32 sg1, cs{e1};",
                        "  @pv sub.rn.f32 th0, 0f3F800000, sg0; @pv sub.rn.f32 th1, 0f3F800000, sg1;",
                    ]
                )
                if use_silu:
                    lines.extend(
                        [
                            "  @pv mul.rn.f32 ga0, gv0, sg0; @pv mul.rn.f32 ga1, gv1, sg1;",
                            "  @pv fma.rn.f32 gp0, gv0, th0, 0f3F800000; @pv mul.rn.f32 gp0, sg0, gp0;",
                            "  @pv fma.rn.f32 gp1, gv1, th1, 0f3F800000; @pv mul.rn.f32 gp1, sg1, gp1;",
                        ]
                    )
                else:
                    lines.extend(
                        [
                            "  @pv mov.f32 ga0, sg0; @pv mov.f32 ga1, sg1;",
                            "  @pv mul.rn.f32 gp0, sg0, th0; @pv mul.rn.f32 gp1, sg1, th1;",
                        ]
                    )
                lines.append("  @pv mul.rn.f32 xh0, fx0, ga0; @pv mul.rn.f32 xh1, fx1, ga1;")
                if not rms_norm:
                    lines.append("  @pv sub.rn.f32 xh0, xh0, $6; @pv sub.rn.f32 xh1, xh1, $6;")
                lines.extend(
                    [
                        "  @pv mul.rn.f32 xh0, xh0, $5; @pv mul.rn.f32 xh1, xh1, $5;",
                        "  @pv mul.rn.f32 du0, fdy0, w0; @pv mul.rn.f32 du1, fdy1, w1;",
                    ]
                )
                if not rms_norm:
                    lines.append("  @pv sub.rn.f32 du0, du0, c0; @pv sub.rn.f32 du1, du1, c0;")
                lines.extend(
                    [
                        "  @pv neg.f32 xh0, xh0; @pv neg.f32 xh1, xh1;",
                        "  @pv fma.rn.f32 du0, xh0, c1, du0; @pv fma.rn.f32 du1, xh1, c1, du1;",
                        "  @pv mul.rn.f32 du0, du0, $5; @pv mul.rn.f32 du1, du1, $5;",
                        "  @pv mul.rn.f32 dx0, du0, ga0; @pv mul.rn.f32 dx1, du1, ga1;",
                        "  @pv mul.rn.f32 dg0, du0, fx0; @pv mul.rn.f32 dg0, dg0, gp0;",
                        "  @pv mul.rn.f32 dg1, du1, fx1; @pv mul.rn.f32 dg1, dg1, gp1;",
                        f"  @pv {_pack_pair_ptx(f'{xp}{w}', 'dx0', 'dx1', x_kind).strip()}",
                        f"  @pv {_pack_pair_ptx(f'{gp}{w}', 'dg0', 'dg1', g_kind).strip()}",
                    ]
                )
            else:
                if not rms_norm:
                    lines.append("  @pv sub.rn.f32 fx0, fx0, $6; @pv sub.rn.f32 fx1, fx1, $6;")
                lines.append("  @pv mul.rn.f32 xh0, fx0, $5; @pv mul.rn.f32 xh1, fx1, $5;")
                if gate_after:
                    lines.append(f"  @pv mul.rn.f32 dx0, dz{e0}, w0; @pv mul.rn.f32 dx1, dz{e1}, w1;")
                else:
                    if dy_kind == 0:
                        lines.append(f"  @pv mov.f32 fdy0, {yp}{2 * w}; @pv mov.f32 fdy1, {yp}{2 * w + 1};")
                    else:
                        for ul in _unpack_pair_ptx(f"{yp}{w}", "fdy0", "fdy1", dy_kind):
                            lines.append(f"  @pv {ul.strip()}")
                    lines.append("  @pv mul.rn.f32 dx0, fdy0, w0; @pv mul.rn.f32 dx1, fdy1, w1;")
                if not rms_norm:
                    lines.append("  @pv sub.rn.f32 dx0, dx0, c0; @pv sub.rn.f32 dx1, dx1, c0;")
                lines.extend(
                    [
                        "  @pv neg.f32 xh0, xh0; @pv neg.f32 xh1, xh1;",
                        "  @pv fma.rn.f32 dx0, xh0, c1, dx0; @pv fma.rn.f32 dx1, xh1, c1, dx1;",
                        "  @pv mul.rn.f32 dx0, dx0, $5; @pv mul.rn.f32 dx1, dx1, $5;",
                        f"  @pv {_pack_pair_ptx(f'{xp}{w}', 'dx0', 'dx1', x_kind).strip()}",
                    ]
                )
        dx_off = t_idx * 512
        addr_dx = "$3" if dx_off == 0 else f"$3 + {dx_off}"
        lines.append(f"  @pv st.global.cs.v4.b32 [{addr_dx}], {{{xp}0, {xp}1, {xp}2, {xp}3}};")
        if gate_before:
            addr_dg = "$4" if dx_off == 0 else f"$4 + {dx_off}"
            lines.append(f"  @pv st.global.cs.v4.b32 [{addr_dg}], {{{gp}0, {gp}1, {gp}2, {gp}3}};")
    lines.append("}")
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# PTX generators: Mode 2 (1-barrier CTA HT=1 for 512 < G <= 4096, e.g. G=1024..4096)
# -----------------------------------------------------------------------------


def _build_gated_cta_fwd_p1_ptx(
    x_kind: int,
    g_kind: int,
    bv_bytes: int,
    has_gate: bool,
    use_silu: bool,
    norm_before_gate: bool,
    rms_norm: bool,
) -> str:
    """CTA forward Phase 1 (1 row): load X (+ Gate), store into SoA ``sBuf``, warp-reduce -> ``sWarp``.

    ``sBuf`` layout per thread (stride ``bv_bytes``):
      - ``GATE_BEFORE_NORM``: 8 f32 words ``u0..u7``
      - ``GATE_AFTER_NORM``: 4 b32 words ``x0..x3`` + 4 b32 words ``g0..g3``
      - ``NO_GATE``: 4 b32 words ``x0..x3``

    Operands:
        ``$0`` (l): ``x_ptr``
        ``$1`` (l): ``g_ptr``
        ``$2`` (r): ``s_buf_thr``
        ``$3`` (r): ``s_warp_slot``
        ``$4`` (r): ``active`` (1 if tid < GV)
        ``$5`` (r): ``lane_id``
    """
    gate_before = has_gate and (not norm_before_gate)
    gate_after = has_gate and norm_before_gate
    lines = [
        "{",
        "  .reg .b32 x0, x1, x2, x3, _sa, _sb, _t0, _t1;",
        "  .reg .f32 f0, f1, gv0, gv1, th0, th1, sg0, sg1, _sf, acc;",
        "  .reg .pred pa, pl0;",
    ]
    if has_gate:
        lines.append("  .reg .b32 g0, g1, g2, g3;")
    if x_kind == 2 or (has_gate and g_kind == 2):
        lines.append("  .reg .b16 _h0, _h1;")

    lines.extend(
        [
            "  setp.ne.s32 pa, $4, 0;",
            "  mov.f32 acc, 0f00000000;",
            "  @pa ld.global.cs.v4.b32 {x0, x1, x2, x3}, [$0];",
        ]
    )
    if has_gate:
        lines.append("  @pa ld.global.cs.v4.b32 {g0, g1, g2, g3}, [$1];")

    for w in range(4):
        for ul in _unpack_pair_ptx(f"x{w}", "f0", "f1", x_kind):
            lines.append(f"  @pa {ul.strip()}")
        if gate_before:
            for ul in _unpack_pair_ptx(f"g{w}", "gv0", "gv1", g_kind):
                lines.append(f"  @pa {ul.strip()}")
            for sl in _sigmoid_fast_ptx("sg0", "gv0", "th0"):
                lines.append(f"  @pa {sl.strip()}")
            for sl in _sigmoid_fast_ptx("sg1", "gv1", "th1"):
                lines.append(f"  @pa {sl.strip()}")
            if use_silu:
                lines.append("  @pa mul.rn.f32 sg0, gv0, sg0; @pa mul.rn.f32 sg1, gv1, sg1;")
            lines.append("  @pa mul.rn.f32 f0, f0, sg0; @pa mul.rn.f32 f1, f1, sg1;")
            off0 = (2 * w) * bv_bytes
            off1 = (2 * w + 1) * bv_bytes
            lines.append(
                f"  @pa st.shared::cta.f32 [$2 + {off0}], f0;" if off0 else "  @pa st.shared::cta.f32 [$2], f0;"
            )
            lines.append(f"  @pa st.shared::cta.f32 [$2 + {off1}], f1;")
        else:
            off_x = w * bv_bytes
            lines.append(
                f"  @pa st.shared::cta.b32 [$2 + {off_x}], x{w};" if off_x else f"  @pa st.shared::cta.b32 [$2], x{w};"
            )
            if gate_after:
                off_g = (4 + w) * bv_bytes
                lines.append(f"  @pa st.shared::cta.b32 [$2 + {off_g}], g{w};")
        if rms_norm:
            lines.append("  @pa fma.rn.f32 acc, f0, f0, acc; @pa fma.rn.f32 acc, f1, f1, acc;")
        else:
            lines.append("  @pa add.rn.f32 acc, acc, f0; @pa add.rn.f32 acc, acc, f1;")

    lines.extend(_shfl_reduce_sum_ptx("acc", width=32))
    lines.extend(
        [
            "  setp.eq.s32 pl0, $5, 0;",
            "  @pl0 st.shared::cta.f32 [$3], acc;",
            "}",
        ]
    )
    return "\n".join(lines)


def _build_gated_cta_fwd_ln_var_ptx(
    x_kind: int,
    num_warps: int,
    bv_bytes: int,
    gate_before: bool,
    save_stats: bool,
    inv_g_hex: str,
) -> str:
    """CTA LayerNorm forward middle pass: broadcast mean, compute ``sum((raw - mean)^2)`` -> ``sWarpVar``.

    Operands:
        ``$0`` (l): ``mean_ptr``
        ``$1`` (r): ``s_buf_thr``
        ``$2`` (r): ``s_warp_m_base``
        ``$3`` (r): ``s_warp_v_slot``
        ``$4`` (r): ``active``
        ``$5`` (r): ``tid``
        ``$6`` (r): ``lane_id``
        ``$7`` (r): ``valid_row``
    """
    lines = [
        "{",
        "  .reg .b32 x0, _sa, _sb, _t0, _t1;",
        "  .reg .f32 f0, f1, _sf, m0, s0, tmp;",
        "  .reg .pred pa, pl0, pt0;",
    ]
    if (not gate_before) and x_kind == 2:
        lines.append("  .reg .b16 _h0, _h1;")

    lines.append("  ld.shared::cta.f32 m0, [$2];")
    for w_i in range(1, num_warps):
        lines.append(f"  ld.shared::cta.f32 tmp, [$2 + {w_i * 4}]; add.rn.f32 m0, m0, tmp;")
    lines.append(f"  mul.rn.f32 m0, m0, {inv_g_hex};")
    if save_stats:
        lines.extend(
            [
                "  setp.eq.s32 pt0, $5, 0; setp.ne.s32 pa, $7, 0; and.pred pt0, pt0, pa;",
                "  @pt0 st.global.f32 [$0], m0;",
            ]
        )
    lines.extend(["  setp.ne.s32 pa, $4, 0;", "  mov.f32 s0, 0f00000000;"])
    for w in range(4):
        if gate_before:
            off0 = (2 * w) * bv_bytes
            off1 = (2 * w + 1) * bv_bytes
            lines.append(
                f"  @pa ld.shared::cta.f32 f0, [$1 + {off0}];" if off0 else "  @pa ld.shared::cta.f32 f0, [$1];"
            )
            lines.append(f"  @pa ld.shared::cta.f32 f1, [$1 + {off1}];")
        else:
            off_x = w * bv_bytes
            lines.append(
                f"  @pa ld.shared::cta.b32 x0, [$1 + {off_x}];" if off_x else "  @pa ld.shared::cta.b32 x0, [$1];"
            )
            for ul in _unpack_pair_ptx("x0", "f0", "f1", x_kind):
                lines.append(f"  @pa {ul.strip()}")
        lines.extend(
            [
                "  @pa sub.rn.f32 f0, f0, m0; @pa sub.rn.f32 f1, f1, m0;",
                "  @pa fma.rn.f32 s0, f0, f0, s0; @pa fma.rn.f32 s0, f1, f1, s0;",
            ]
        )
    lines.extend(_shfl_reduce_sum_ptx("s0", width=32))
    lines.extend(
        [
            "  setp.eq.s32 pl0, $6, 0;",
            "  @pl0 st.shared::cta.f32 [$3], s0;",
            "}",
        ]
    )
    return "\n".join(lines)


def _build_gated_cta_fwd_p2_ptx(
    x_kind: int,
    g_kind: int,
    num_warps: int,
    bv_bytes: int,
    has_gate: bool,
    use_silu: bool,
    norm_before_gate: bool,
    rms_norm: bool,
    save_stats: bool,
    inv_g_hex: str,
    eps_hex: str,
) -> str:
    """CTA forward Phase 2: broadcast rstd (+ mean), normalize ``sBuf * sW``, optional gate_after, store ``Out``.

    Operands:
        ``$0`` (l): ``o_ptr``
        ``$1`` (l): ``rstd_ptr``
        ``$2`` (r): ``s_buf_thr``
        ``$3`` (r): ``s_w_thr``
        ``$4`` (r): ``s_warp_v_base``
        ``$5`` (r): ``s_warp_m_base``
        ``$6`` (r): ``active``
        ``$7`` (r): ``tid``
        ``$8`` (r): ``valid_row``
    """
    gate_before = has_gate and (not norm_before_gate)
    gate_after = has_gate and norm_before_gate
    lines = [
        "{",
        "  .reg .b32 o0, o1, o2, o3, g0, _t0, _t1;",
        "  .reg .f32 f0, f1, gv0, gv1, th0, th1, sg0, sg1, w0, w1, inv, m0, tmp;",
        "  .reg .pred pa, pv, pt0;",
    ]
    if x_kind == 2 or (gate_after and g_kind == 2):
        lines.append("  .reg .b16 _h0, _h1;")

    lines.append("  ld.shared::cta.f32 inv, [$4];")
    for w_i in range(1, num_warps):
        lines.append(f"  ld.shared::cta.f32 tmp, [$4 + {w_i * 4}]; add.rn.f32 inv, inv, tmp;")
    lines.append(f"  fma.rn.f32 inv, inv, {inv_g_hex}, {eps_hex};")
    lines.extend(_rsqrt_ieee_ptx("inv", "f0", "f1"))
    if not rms_norm:
        lines.append("  ld.shared::cta.f32 m0, [$5];")
        for w_i in range(1, num_warps):
            lines.append(f"  ld.shared::cta.f32 tmp, [$5 + {w_i * 4}]; add.rn.f32 m0, m0, tmp;")
        lines.append(f"  mul.rn.f32 m0, m0, {inv_g_hex};")

    lines.append("  setp.ne.s32 pv, $8, 0;")
    if save_stats:
        lines.extend(
            [
                "  setp.eq.s32 pt0, $7, 0; and.pred pt0, pt0, pv;",
                "  @pt0 st.global.f32 [$1], inv;",
            ]
        )
    lines.append("  setp.ne.s32 pa, $6, 0; and.pred pa, pa, pv;")

    for w in range(4):
        if gate_before:
            off0 = (2 * w) * bv_bytes
            off1 = (2 * w + 1) * bv_bytes
            lines.append(
                f"  @pa ld.shared::cta.f32 f0, [$2 + {off0}];" if off0 else "  @pa ld.shared::cta.f32 f0, [$2];"
            )
            lines.append(f"  @pa ld.shared::cta.f32 f1, [$2 + {off1}];")
        else:
            off_x = w * bv_bytes
            lines.append(
                f"  @pa ld.shared::cta.b32 o{w}, [$2 + {off_x}];" if off_x else f"  @pa ld.shared::cta.b32 o{w}, [$2];"
            )
            for ul in _unpack_pair_ptx(f"o{w}", "f0", "f1", x_kind):
                lines.append(f"  @pa {ul.strip()}")
        if not rms_norm:
            lines.append("  @pa sub.rn.f32 f0, f0, m0; @pa sub.rn.f32 f1, f1, m0;")
        wo0 = (2 * w) * bv_bytes
        wo1 = (2 * w + 1) * bv_bytes
        lines.append(f"  @pa ld.shared::cta.f32 w0, [$3 + {wo0}];" if wo0 else "  @pa ld.shared::cta.f32 w0, [$3];")
        lines.append(f"  @pa ld.shared::cta.f32 w1, [$3 + {wo1}];")
        lines.append("  @pa mul.rn.f32 f0, f0, inv; @pa mul.rn.f32 f1, f1, inv;")
        lines.append("  @pa mul.rn.f32 f0, f0, w0; @pa mul.rn.f32 f1, f1, w1;")
        if gate_after:
            off_g = (4 + w) * bv_bytes
            lines.append(f"  @pa ld.shared::cta.b32 g0, [$2 + {off_g}];")
            for ul in _unpack_pair_ptx("g0", "gv0", "gv1", g_kind):
                lines.append(f"  @pa {ul.strip()}")
            for sl in _sigmoid_fast_ptx("sg0", "gv0", "th0"):
                lines.append(f"  @pa {sl.strip()}")
            for sl in _sigmoid_fast_ptx("sg1", "gv1", "th1"):
                lines.append(f"  @pa {sl.strip()}")
            if use_silu:
                lines.append("  @pa mul.rn.f32 sg0, gv0, sg0; @pa mul.rn.f32 sg1, gv1, sg1;")
            lines.append("  @pa mul.rn.f32 f0, f0, sg0; @pa mul.rn.f32 f1, f1, sg1;")
        lines.append(f"  @pa {_pack_pair_ptx(f'o{w}', 'f0', 'f1', x_kind).strip()}")
    lines.append("  @pa st.global.cs.v4.b32 [$0], {o0, o1, o2, o3};")
    lines.append("}")
    return "\n".join(lines)


def _build_gated_cta_bwd_p1_ptx(
    x_kind: int,
    g_kind: int,
    dy_kind: int,
    bv_bytes: int,
    has_gate: bool,
    use_silu: bool,
    norm_before_gate: bool,
    rms_norm: bool,
) -> str:
    """CTA backward Phase 1: load X/Gate/DY, update ``sDW``, cache in ``sBuf``, warp-reduce ``dot[,sum0]``.

    ``sBuf`` SoA layout per thread (stride ``bv_bytes``):
      - ``GATE_BEFORE_NORM``: ``x[0..3]``, ``g[4..7]``, ``sig[8..15]`` (f32), ``dy[16..19 or 16..23]``
      - ``GATE_AFTER_NORM``: ``x[0..3]``, ``dz[4..11]`` (f32) (and writes ``DGate`` directly!)
      - ``NO_GATE``: ``x[0..3]``, ``dy[4..7 or 4..11]``

    Operands:
        ``$0`` (l): ``x_ptr``
        ``$1`` (l): ``g_ptr``
        ``$2`` (l): ``dy_ptr``
        ``$3`` (l): ``dg_ptr``
        ``$4`` (f): ``rstd``
        ``$5`` (f): ``mean``
        ``$6`` (r): ``s_buf_thr``
        ``$7`` (r): ``s_w_thr``
        ``$8`` (r): ``s_dw_thr``
        ``$9`` (r): ``s_warp_slot`` (slot 0 = dot, slot +64 = sum0)
        ``$10`` (r): ``active``
        ``$11`` (r): ``lane_id``
    """
    gate_before = has_gate and (not norm_before_gate)
    gate_after = has_gate and norm_before_gate
    lines = [
        "{",
        "  .reg .b32 x0, x1, x2, x3, _sa, _sb, _t0, _t1;",
        "  .reg .f32 fx0, fx1, gv0, gv1, fdy0, fdy1, th0, th1, sg0, sg1, ga0, ga1, gp0, gp1;",
        "  .reg .f32 xh0, xh1, dx0, dx1, dg0, dg1, dz0, dz1, w0, w1, dw0, dw1, _sf, dot, sum0;",
        "  .reg .pred pa, pl0;",
    ]
    if has_gate:
        lines.append("  .reg .b32 g0, g1, g2, g3;")
    if dy_kind == 0:
        lines.append("  .reg .f32 y0, y1, y2, y3, y4, y5, y6, y7;")
    else:
        lines.append("  .reg .b32 y0, y1, y2, y3;")
    if x_kind == 2 or dy_kind == 2 or (has_gate and g_kind == 2):
        lines.append("  .reg .b16 _h0, _h1;")

    lines.extend(
        [
            "  setp.ne.s32 pa, $10, 0;",
            "  mov.f32 dot, 0f00000000; mov.f32 sum0, 0f00000000;",
            "  @pa ld.global.cs.v4.b32 {x0, x1, x2, x3}, [$0];",
        ]
    )
    if has_gate:
        lines.append("  @pa ld.global.cs.v4.b32 {g0, g1, g2, g3}, [$1];")
    if dy_kind == 0:
        lines.extend(
            [
                "  @pa ld.global.cs.v4.f32 {y0, y1, y2, y3}, [$2];",
                "  @pa ld.global.cs.v4.f32 {y4, y5, y6, y7}, [$2 + 16];",
            ]
        )
    else:
        lines.append("  @pa ld.global.cs.v4.b32 {y0, y1, y2, y3}, [$2];")

    for w in range(4):
        off_x = w * bv_bytes
        lines.append(
            f"  @pa st.shared::cta.b32 [$6 + {off_x}], x{w};" if off_x else f"  @pa st.shared::cta.b32 [$6], x{w};"
        )
        for ul in _unpack_pair_ptx(f"x{w}", "fx0", "fx1", x_kind):
            lines.append(f"  @pa {ul.strip()}")
        if dy_kind == 0:
            lines.append(f"  @pa mov.f32 fdy0, y{2 * w}; @pa mov.f32 fdy1, y{2 * w + 1};")
        else:
            for ul in _unpack_pair_ptx(f"y{w}", "fdy0", "fdy1", dy_kind):
                lines.append(f"  @pa {ul.strip()}")
        wo0 = (2 * w) * bv_bytes
        wo1 = (2 * w + 1) * bv_bytes
        lines.extend(
            [
                f"  @pa ld.shared::cta.f32 w0, [$7 + {wo0}];" if wo0 else "  @pa ld.shared::cta.f32 w0, [$7];",
                f"  @pa ld.shared::cta.f32 w1, [$7 + {wo1}];",
                f"  @pa ld.shared::cta.f32 dw0, [$8 + {wo0}];" if wo0 else "  @pa ld.shared::cta.f32 dw0, [$8];",
                f"  @pa ld.shared::cta.f32 dw1, [$8 + {wo1}];",
            ]
        )

        if gate_before:
            lines.append(f"  @pa st.shared::cta.b32 [$6 + {(4 + w) * bv_bytes}], g{w};")
            if dy_kind == 0:
                lines.append(f"  @pa st.shared::cta.f32 [$6 + {(16 + 2 * w) * bv_bytes}], y{2 * w};")
                lines.append(f"  @pa st.shared::cta.f32 [$6 + {(16 + 2 * w + 1) * bv_bytes}], y{2 * w + 1};")
            else:
                lines.append(f"  @pa st.shared::cta.b32 [$6 + {(16 + w) * bv_bytes}], y{w};")
            for ul in _unpack_pair_ptx(f"g{w}", "gv0", "gv1", g_kind):
                lines.append(f"  @pa {ul.strip()}")
            for sl in _sigmoid_fast_ptx("sg0", "gv0", "th0"):
                lines.append(f"  @pa {sl.strip()}")
            for sl in _sigmoid_fast_ptx("sg1", "gv1", "th1"):
                lines.append(f"  @pa {sl.strip()}")
            lines.append(f"  @pa st.shared::cta.f32 [$6 + {(8 + 2 * w) * bv_bytes}], sg0;")
            lines.append(f"  @pa st.shared::cta.f32 [$6 + {(8 + 2 * w + 1) * bv_bytes}], sg1;")
            if use_silu:
                lines.append("  @pa mul.rn.f32 ga0, gv0, sg0; @pa mul.rn.f32 ga1, gv1, sg1;")
            else:
                lines.append("  @pa mov.f32 ga0, sg0; @pa mov.f32 ga1, sg1;")
            lines.append("  @pa mul.rn.f32 xh0, fx0, ga0; @pa mul.rn.f32 xh1, fx1, ga1;")
            if not rms_norm:
                lines.append("  @pa sub.rn.f32 xh0, xh0, $5; @pa sub.rn.f32 xh1, xh1, $5;")
            lines.extend(
                [
                    "  @pa mul.rn.f32 xh0, xh0, $4; @pa mul.rn.f32 xh1, xh1, $4;",
                    "  @pa fma.rn.f32 dw0, fdy0, xh0, dw0; @pa fma.rn.f32 dw1, fdy1, xh1, dw1;",
                    f"  @pa st.shared::cta.f32 [$8 + {wo0}], dw0;" if wo0 else "  @pa st.shared::cta.f32 [$8], dw0;",
                    f"  @pa st.shared::cta.f32 [$8 + {wo1}], dw1;",
                    "  @pa mul.rn.f32 dx0, fdy0, w0; @pa mul.rn.f32 dx1, fdy1, w1;",
                    "  @pa fma.rn.f32 dot, dx0, xh0, dot; @pa fma.rn.f32 dot, dx1, xh1, dot;",
                ]
            )
            if not rms_norm:
                lines.append("  @pa add.rn.f32 sum0, sum0, dx0; @pa add.rn.f32 sum0, sum0, dx1;")
        elif gate_after:
            if not rms_norm:
                lines.append("  @pa sub.rn.f32 fx0, fx0, $5; @pa sub.rn.f32 fx1, fx1, $5;")
            lines.append("  @pa mul.rn.f32 xh0, fx0, $4; @pa mul.rn.f32 xh1, fx1, $4;")
            for ul in _unpack_pair_ptx(f"g{w}", "gv0", "gv1", g_kind):
                lines.append(f"  @pa {ul.strip()}")
            for sl in _sigmoid_fast_ptx("sg0", "gv0", "th0"):
                lines.append(f"  @pa {sl.strip()}")
            for sl in _sigmoid_fast_ptx("sg1", "gv1", "th1"):
                lines.append(f"  @pa {sl.strip()}")
            lines.append("  @pa sub.rn.f32 th0, 0f3F800000, sg0; @pa sub.rn.f32 th1, 0f3F800000, sg1;")
            if use_silu:
                lines.extend(
                    [
                        "  @pa mul.rn.f32 ga0, gv0, sg0; @pa mul.rn.f32 ga1, gv1, sg1;",
                        "  @pa fma.rn.f32 gp0, gv0, th0, 0f3F800000; @pa mul.rn.f32 gp0, sg0, gp0;",
                        "  @pa fma.rn.f32 gp1, gv1, th1, 0f3F800000; @pa mul.rn.f32 gp1, sg1, gp1;",
                    ]
                )
            else:
                lines.extend(
                    [
                        "  @pa mov.f32 ga0, sg0; @pa mov.f32 ga1, sg1;",
                        "  @pa mul.rn.f32 gp0, sg0, th0; @pa mul.rn.f32 gp1, sg1, th1;",
                    ]
                )
            lines.extend(
                [
                    "  @pa mul.rn.f32 dg0, w0, xh0; @pa mul.rn.f32 dg0, dg0, fdy0; @pa mul.rn.f32 dg0, dg0, gp0;",
                    "  @pa mul.rn.f32 dg1, w1, xh1; @pa mul.rn.f32 dg1, dg1, fdy1; @pa mul.rn.f32 dg1, dg1, gp1;",
                    f"  @pa {_pack_pair_ptx(f'g{w}', 'dg0', 'dg1', g_kind).strip()}",
                    "  @pa mul.rn.f32 dz0, fdy0, ga0; @pa mul.rn.f32 dz1, fdy1, ga1;",
                    f"  @pa st.shared::cta.f32 [$6 + {(4 + 2 * w) * bv_bytes}], dz0;",
                    f"  @pa st.shared::cta.f32 [$6 + {(4 + 2 * w + 1) * bv_bytes}], dz1;",
                    "  @pa fma.rn.f32 dw0, dz0, xh0, dw0; @pa fma.rn.f32 dw1, dz1, xh1, dw1;",
                    f"  @pa st.shared::cta.f32 [$8 + {wo0}], dw0;" if wo0 else "  @pa st.shared::cta.f32 [$8], dw0;",
                    f"  @pa st.shared::cta.f32 [$8 + {wo1}], dw1;",
                    "  @pa mul.rn.f32 dx0, dz0, w0; @pa mul.rn.f32 dx1, dz1, w1;",
                    "  @pa fma.rn.f32 dot, dx0, xh0, dot; @pa fma.rn.f32 dot, dx1, xh1, dot;",
                ]
            )
            if not rms_norm:
                lines.append("  @pa add.rn.f32 sum0, sum0, dx0; @pa add.rn.f32 sum0, sum0, dx1;")
        else:
            if dy_kind == 0:
                lines.append(f"  @pa st.shared::cta.f32 [$6 + {(4 + 2 * w) * bv_bytes}], y{2 * w};")
                lines.append(f"  @pa st.shared::cta.f32 [$6 + {(4 + 2 * w + 1) * bv_bytes}], y{2 * w + 1};")
            else:
                lines.append(f"  @pa st.shared::cta.b32 [$6 + {(4 + w) * bv_bytes}], y{w};")
            if not rms_norm:
                lines.append("  @pa sub.rn.f32 fx0, fx0, $5; @pa sub.rn.f32 fx1, fx1, $5;")
            lines.extend(
                [
                    "  @pa mul.rn.f32 xh0, fx0, $4; @pa mul.rn.f32 xh1, fx1, $4;",
                    "  @pa fma.rn.f32 dw0, fdy0, xh0, dw0; @pa fma.rn.f32 dw1, fdy1, xh1, dw1;",
                    f"  @pa st.shared::cta.f32 [$8 + {wo0}], dw0;" if wo0 else "  @pa st.shared::cta.f32 [$8], dw0;",
                    f"  @pa st.shared::cta.f32 [$8 + {wo1}], dw1;",
                    "  @pa mul.rn.f32 dx0, fdy0, w0; @pa mul.rn.f32 dx1, fdy1, w1;",
                    "  @pa fma.rn.f32 dot, dx0, xh0, dot; @pa fma.rn.f32 dot, dx1, xh1, dot;",
                ]
            )
            if not rms_norm:
                lines.append("  @pa add.rn.f32 sum0, sum0, dx0; @pa add.rn.f32 sum0, sum0, dx1;")

    if gate_after:
        lines.append("  @pa st.global.cs.v4.b32 [$3], {g0, g1, g2, g3};")

    lines.append("  setp.eq.s32 pl0, $11, 0;")
    lines.extend(_shfl_reduce_sum_ptx("dot", width=32))
    lines.append("  @pl0 st.shared::cta.f32 [$9], dot;")
    if not rms_norm:
        lines.extend(_shfl_reduce_sum_ptx("sum0", width=32))
        lines.append("  @pl0 st.shared::cta.f32 [$9 + 64], sum0;")
    lines.append("}")
    return "\n".join(lines)


def _build_gated_cta_bwd_p2_ptx(
    x_kind: int,
    g_kind: int,
    dy_kind: int,
    num_warps: int,
    bv_bytes: int,
    has_gate: bool,
    use_silu: bool,
    norm_before_gate: bool,
    rms_norm: bool,
    inv_g_hex: str,
) -> str:
    """CTA backward Phase 2: broadcast ``c1[,c0]``, compute ``DX`` (and ``DGate`` if gate_before), store.

    Operands:
        ``$0`` (l): ``dx_ptr``
        ``$1`` (l): ``dg_ptr``
        ``$2`` (f): ``rstd``
        ``$3`` (f): ``mean``
        ``$4`` (r): ``s_buf_thr``
        ``$5`` (r): ``s_w_thr``
        ``$6`` (r): ``s_warp_base``
        ``$7`` (r): ``active``
    """
    gate_before = has_gate and (not norm_before_gate)
    gate_after = has_gate and norm_before_gate
    lines = [
        "{",
        "  .reg .b32 x0, x1, x2, x3, y0, _t0, _t1;",
        "  .reg .f32 fx0, fx1, gv0, gv1, fdy0, fdy1, th0, th1, sg0, sg1, ga0, ga1, gp0, gp1;",
        "  .reg .f32 xh0, xh1, dx0, dx1, dg0, dg1, du0, du1, w0, w1, c1, c0, tmp;",
        "  .reg .pred pa;",
    ]
    if gate_before:
        lines.append("  .reg .b32 g0, g1, g2, g3;")
    if x_kind == 2 or dy_kind == 2 or (gate_before and g_kind == 2):
        lines.append("  .reg .b16 _h0, _h1;")

    lines.append("  ld.shared::cta.f32 c1, [$6];")
    for w_i in range(1, num_warps):
        lines.append(f"  ld.shared::cta.f32 tmp, [$6 + {w_i * 4}]; add.rn.f32 c1, c1, tmp;")
    lines.append(f"  mul.rn.f32 c1, c1, {inv_g_hex};")
    if not rms_norm:
        lines.append("  ld.shared::cta.f32 c0, [$6 + 64];")
        for w_i in range(1, num_warps):
            lines.append(f"  ld.shared::cta.f32 tmp, [$6 + {64 + w_i * 4}]; add.rn.f32 c0, c0, tmp;")
        lines.append(f"  mul.rn.f32 c0, c0, {inv_g_hex};")

    lines.append("  setp.ne.s32 pa, $7, 0;")
    for w in range(4):
        off_x = w * bv_bytes
        lines.append(
            f"  @pa ld.shared::cta.b32 x{w}, [$4 + {off_x}];" if off_x else f"  @pa ld.shared::cta.b32 x{w}, [$4];"
        )
        for ul in _unpack_pair_ptx(f"x{w}", "fx0", "fx1", x_kind):
            lines.append(f"  @pa {ul.strip()}")
        wo0 = (2 * w) * bv_bytes
        wo1 = (2 * w + 1) * bv_bytes
        lines.append(f"  @pa ld.shared::cta.f32 w0, [$5 + {wo0}];" if wo0 else "  @pa ld.shared::cta.f32 w0, [$5];")
        lines.append(f"  @pa ld.shared::cta.f32 w1, [$5 + {wo1}];")

        if gate_before:
            lines.append(f"  @pa ld.shared::cta.b32 g{w}, [$4 + {(4 + w) * bv_bytes}];")
            for ul in _unpack_pair_ptx(f"g{w}", "gv0", "gv1", g_kind):
                lines.append(f"  @pa {ul.strip()}")
            lines.append(f"  @pa ld.shared::cta.f32 sg0, [$4 + {(8 + 2 * w) * bv_bytes}];")
            lines.append(f"  @pa ld.shared::cta.f32 sg1, [$4 + {(8 + 2 * w + 1) * bv_bytes}];")
            if dy_kind == 0:
                lines.append(f"  @pa ld.shared::cta.f32 fdy0, [$4 + {(16 + 2 * w) * bv_bytes}];")
                lines.append(f"  @pa ld.shared::cta.f32 fdy1, [$4 + {(16 + 2 * w + 1) * bv_bytes}];")
            else:
                lines.append(f"  @pa ld.shared::cta.b32 y0, [$4 + {(16 + w) * bv_bytes}];")
                for ul in _unpack_pair_ptx("y0", "fdy0", "fdy1", dy_kind):
                    lines.append(f"  @pa {ul.strip()}")
            lines.append("  @pa sub.rn.f32 th0, 0f3F800000, sg0; @pa sub.rn.f32 th1, 0f3F800000, sg1;")
            if use_silu:
                lines.extend(
                    [
                        "  @pa mul.rn.f32 ga0, gv0, sg0; @pa mul.rn.f32 ga1, gv1, sg1;",
                        "  @pa fma.rn.f32 gp0, gv0, th0, 0f3F800000; @pa mul.rn.f32 gp0, sg0, gp0;",
                        "  @pa fma.rn.f32 gp1, gv1, th1, 0f3F800000; @pa mul.rn.f32 gp1, sg1, gp1;",
                    ]
                )
            else:
                lines.extend(
                    [
                        "  @pa mov.f32 ga0, sg0; @pa mov.f32 ga1, sg1;",
                        "  @pa mul.rn.f32 gp0, sg0, th0; @pa mul.rn.f32 gp1, sg1, th1;",
                    ]
                )
            lines.append("  @pa mul.rn.f32 xh0, fx0, ga0; @pa mul.rn.f32 xh1, fx1, ga1;")
            if not rms_norm:
                lines.append("  @pa sub.rn.f32 xh0, xh0, $3; @pa sub.rn.f32 xh1, xh1, $3;")
            lines.extend(
                [
                    "  @pa mul.rn.f32 xh0, xh0, $2; @pa mul.rn.f32 xh1, xh1, $2;",
                    "  @pa mul.rn.f32 du0, fdy0, w0; @pa mul.rn.f32 du1, fdy1, w1;",
                ]
            )
            if not rms_norm:
                lines.append("  @pa sub.rn.f32 du0, du0, c0; @pa sub.rn.f32 du1, du1, c0;")
            lines.extend(
                [
                    "  @pa neg.f32 xh0, xh0; @pa neg.f32 xh1, xh1;",
                    "  @pa fma.rn.f32 du0, xh0, c1, du0; @pa fma.rn.f32 du1, xh1, c1, du1;",
                    "  @pa mul.rn.f32 du0, du0, $2; @pa mul.rn.f32 du1, du1, $2;",
                    "  @pa mul.rn.f32 dx0, du0, ga0; @pa mul.rn.f32 dx1, du1, ga1;",
                    "  @pa mul.rn.f32 dg0, du0, fx0; @pa mul.rn.f32 dg0, dg0, gp0;",
                    "  @pa mul.rn.f32 dg1, du1, fx1; @pa mul.rn.f32 dg1, dg1, gp1;",
                    f"  @pa {_pack_pair_ptx(f'x{w}', 'dx0', 'dx1', x_kind).strip()}",
                    f"  @pa {_pack_pair_ptx(f'g{w}', 'dg0', 'dg1', g_kind).strip()}",
                ]
            )
        else:
            if not rms_norm:
                lines.append("  @pa sub.rn.f32 fx0, fx0, $3; @pa sub.rn.f32 fx1, fx1, $3;")
            lines.append("  @pa mul.rn.f32 xh0, fx0, $2; @pa mul.rn.f32 xh1, fx1, $2;")
            if gate_after:
                lines.append(f"  @pa ld.shared::cta.f32 fdy0, [$4 + {(4 + 2 * w) * bv_bytes}];")
                lines.append(f"  @pa ld.shared::cta.f32 fdy1, [$4 + {(4 + 2 * w + 1) * bv_bytes}];")
            else:
                if dy_kind == 0:
                    lines.append(f"  @pa ld.shared::cta.f32 fdy0, [$4 + {(4 + 2 * w) * bv_bytes}];")
                    lines.append(f"  @pa ld.shared::cta.f32 fdy1, [$4 + {(4 + 2 * w + 1) * bv_bytes}];")
                else:
                    lines.append(f"  @pa ld.shared::cta.b32 y0, [$4 + {(4 + w) * bv_bytes}];")
                    for ul in _unpack_pair_ptx("y0", "fdy0", "fdy1", dy_kind):
                        lines.append(f"  @pa {ul.strip()}")
            lines.append("  @pa mul.rn.f32 dx0, fdy0, w0; @pa mul.rn.f32 dx1, fdy1, w1;")
            if not rms_norm:
                lines.append("  @pa sub.rn.f32 dx0, dx0, c0; @pa sub.rn.f32 dx1, dx1, c0;")
            lines.extend(
                [
                    "  @pa neg.f32 xh0, xh0; @pa neg.f32 xh1, xh1;",
                    "  @pa fma.rn.f32 dx0, xh0, c1, dx0; @pa fma.rn.f32 dx1, xh1, c1, dx1;",
                    "  @pa mul.rn.f32 dx0, dx0, $2; @pa mul.rn.f32 dx1, dx1, $2;",
                    f"  @pa {_pack_pair_ptx(f'x{w}', 'dx0', 'dx1', x_kind).strip()}",
                ]
            )
    lines.append("  @pa st.global.cs.v4.b32 [$0], {x0, x1, x2, x3};")
    if gate_before:
        lines.append("  @pa st.global.cs.v4.b32 [$1], {g0, g1, g2, g3};")
    lines.append("}")
    return "\n".join(lines)


if _HAS_CUTLASS_SM100:
    _GATED_OP_CACHE = {}

    def _cached(key, builder):
        op = _GATED_OP_CACHE.get(key)
        if op is None:
            op = builder()
            _GATED_OP_CACHE[key] = op
        return op

    def _get_load_w_op(w_kind, bv_bytes):
        key = ("gw_load_w", w_kind, bv_bytes)

        def _make():
            ptx = _build_load_w_soa_ptx(w_kind, False, 0.0, True, 0, bv_bytes)

            @_dsl_user_op
            def _op(g_w: _cutlass.Int64, s_w: _cutlass.Uint32, *, loc=None, ip=None):
                _mlir_llvm.inline_asm(
                    None,
                    [g_w.ir_value(loc=loc, ip=ip), s_w.ir_value(loc=loc, ip=ip)],
                    ptx,
                    "l,r,~{memory}",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )

            return _op

        return _cached(key, _make)

    def _get_zero_dw_op(ht, bv_bytes):
        key = ("gw_zero_dw", ht, bv_bytes)

        def _make():
            ptx = _build_zero_dw_soa_ptx(ht, bv_bytes)

            @_dsl_user_op
            def _op(s_dw: _cutlass.Uint32, *, loc=None, ip=None):
                _mlir_llvm.inline_asm(
                    None,
                    [s_dw.ir_value(loc=loc, ip=ip)],
                    ptx,
                    "r,~{memory}",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )

            return _op

        return _cached(key, _make)

    def _get_flush_dw_op(bv_bytes):
        key = ("gw_flush_dw", bv_bytes)

        def _make():
            ptx = _build_flush_dw_soa_ptx(bv_bytes)

            @_dsl_user_op
            def _op(s_dw: _cutlass.Uint32, g_dw: _cutlass.Int64, *, loc=None, ip=None):
                _mlir_llvm.inline_asm(
                    None,
                    [s_dw.ir_value(loc=loc, ip=ip), g_dw.ir_value(loc=loc, ip=ip)],
                    ptx,
                    "r,l,~{memory}",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )

            return _op

        return _cached(key, _make)

    def _get_fold_dw_op(wr, gv_lanes, bv_bytes):
        key = ("gw_fold_dw", wr, gv_lanes, bv_bytes)

        def _make():
            ptx = _build_fold_dw_rows_ptx(wr, gv_lanes, bv_bytes)

            @_dsl_user_op
            def _op(s_dw: _cutlass.Uint32, g_dw: _cutlass.Int64, *, loc=None, ip=None):
                _mlir_llvm.inline_asm(
                    None,
                    [s_dw.ir_value(loc=loc, ip=ip), g_dw.ir_value(loc=loc, ip=ip)],
                    ptx,
                    "r,l,~{memory}",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )

            return _op

        return _cached(key, _make)

    def _get_warp_fwd_op(
        x_kind,
        g_kind,
        ht,
        shfl_width,
        bv_bytes,
        has_gate,
        use_silu,
        norm_before_gate,
        rms_norm,
        save_stats,
        inv_g_hex,
        eps_hex,
    ):
        key = (
            "gw_warp_fwd",
            x_kind,
            g_kind,
            ht,
            shfl_width,
            bv_bytes,
            has_gate,
            use_silu,
            norm_before_gate,
            rms_norm,
            save_stats,
            inv_g_hex,
            eps_hex,
        )

        def _make():
            ptx = _build_gated_warp_fwd_row_ptx(
                x_kind,
                g_kind,
                ht,
                shfl_width,
                bv_bytes,
                has_gate,
                use_silu,
                norm_before_gate,
                rms_norm,
                save_stats,
                inv_g_hex,
                eps_hex,
            )

            @_dsl_user_op
            def _op(
                x_ptr: _cutlass.Int64,
                g_ptr: _cutlass.Int64,
                o_ptr: _cutlass.Int64,
                rstd_ptr: _cutlass.Int64,
                mean_ptr: _cutlass.Int64,
                s_w_thr: _cutlass.Uint32,
                valid_row: _cutlass.Int32,
                is_leader: _cutlass.Int32,
                *,
                loc=None,
                ip=None,
            ):
                _mlir_llvm.inline_asm(
                    None,
                    [
                        x_ptr.ir_value(loc=loc, ip=ip),
                        g_ptr.ir_value(loc=loc, ip=ip),
                        o_ptr.ir_value(loc=loc, ip=ip),
                        rstd_ptr.ir_value(loc=loc, ip=ip),
                        mean_ptr.ir_value(loc=loc, ip=ip),
                        s_w_thr.ir_value(loc=loc, ip=ip),
                        valid_row.ir_value(loc=loc, ip=ip),
                        is_leader.ir_value(loc=loc, ip=ip),
                    ],
                    ptx,
                    "l,l,l,l,l,r,r,r,~{memory}",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )

            return _op

        return _cached(key, _make)

    def _get_warp_bwd_op(
        x_kind, g_kind, dy_kind, ht, shfl_width, bv_bytes, has_gate, use_silu, norm_before_gate, rms_norm, inv_g_hex
    ):
        key = (
            "gw_warp_bwd",
            x_kind,
            g_kind,
            dy_kind,
            ht,
            shfl_width,
            bv_bytes,
            has_gate,
            use_silu,
            norm_before_gate,
            rms_norm,
            inv_g_hex,
        )

        def _make():
            ptx = _build_gated_warp_bwd_row_ptx(
                x_kind,
                g_kind,
                dy_kind,
                ht,
                shfl_width,
                bv_bytes,
                has_gate,
                use_silu,
                norm_before_gate,
                rms_norm,
                inv_g_hex,
            )

            @_dsl_user_op
            def _op(
                x_ptr: _cutlass.Int64,
                g_ptr: _cutlass.Int64,
                dy_ptr: _cutlass.Int64,
                dx_ptr: _cutlass.Int64,
                dg_ptr: _cutlass.Int64,
                rstd_val: _cutlass.Float32,
                mean_val: _cutlass.Float32,
                s_w_thr: _cutlass.Uint32,
                s_dw_thr: _cutlass.Uint32,
                valid_row: _cutlass.Int32,
                *,
                loc=None,
                ip=None,
            ):
                _mlir_llvm.inline_asm(
                    None,
                    [
                        x_ptr.ir_value(loc=loc, ip=ip),
                        g_ptr.ir_value(loc=loc, ip=ip),
                        dy_ptr.ir_value(loc=loc, ip=ip),
                        dx_ptr.ir_value(loc=loc, ip=ip),
                        dg_ptr.ir_value(loc=loc, ip=ip),
                        rstd_val.ir_value(loc=loc, ip=ip),
                        mean_val.ir_value(loc=loc, ip=ip),
                        s_w_thr.ir_value(loc=loc, ip=ip),
                        s_dw_thr.ir_value(loc=loc, ip=ip),
                        valid_row.ir_value(loc=loc, ip=ip),
                    ],
                    ptx,
                    "l,l,l,l,l,f,f,r,r,r,~{memory}",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )

            return _op

        return _cached(key, _make)

    def _get_cta_fwd_p1_op(x_kind, g_kind, bv_bytes, has_gate, use_silu, norm_before_gate, rms_norm):
        key = ("gw_cta_fp1", x_kind, g_kind, bv_bytes, has_gate, use_silu, norm_before_gate, rms_norm)

        def _make():
            ptx = _build_gated_cta_fwd_p1_ptx(x_kind, g_kind, bv_bytes, has_gate, use_silu, norm_before_gate, rms_norm)

            @_dsl_user_op
            def _op(
                x_ptr: _cutlass.Int64,
                g_ptr: _cutlass.Int64,
                s_buf_thr: _cutlass.Uint32,
                s_warp_slot: _cutlass.Uint32,
                active: _cutlass.Int32,
                lane_id: _cutlass.Int32,
                *,
                loc=None,
                ip=None,
            ):
                _mlir_llvm.inline_asm(
                    None,
                    [
                        x_ptr.ir_value(loc=loc, ip=ip),
                        g_ptr.ir_value(loc=loc, ip=ip),
                        s_buf_thr.ir_value(loc=loc, ip=ip),
                        s_warp_slot.ir_value(loc=loc, ip=ip),
                        active.ir_value(loc=loc, ip=ip),
                        lane_id.ir_value(loc=loc, ip=ip),
                    ],
                    ptx,
                    "l,l,r,r,r,r,~{memory}",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )

            return _op

        return _cached(key, _make)

    def _get_cta_fwd_ln_var_op(x_kind, num_warps, bv_bytes, gate_before, save_stats, inv_g_hex):
        key = ("gw_cta_flnv", x_kind, num_warps, bv_bytes, gate_before, save_stats, inv_g_hex)

        def _make():
            ptx = _build_gated_cta_fwd_ln_var_ptx(x_kind, num_warps, bv_bytes, gate_before, save_stats, inv_g_hex)

            @_dsl_user_op
            def _op(
                mean_ptr: _cutlass.Int64,
                s_buf_thr: _cutlass.Uint32,
                s_warp_m_base: _cutlass.Uint32,
                s_warp_v_slot: _cutlass.Uint32,
                active: _cutlass.Int32,
                tid: _cutlass.Int32,
                lane_id: _cutlass.Int32,
                valid_row: _cutlass.Int32,
                *,
                loc=None,
                ip=None,
            ):
                _mlir_llvm.inline_asm(
                    None,
                    [
                        mean_ptr.ir_value(loc=loc, ip=ip),
                        s_buf_thr.ir_value(loc=loc, ip=ip),
                        s_warp_m_base.ir_value(loc=loc, ip=ip),
                        s_warp_v_slot.ir_value(loc=loc, ip=ip),
                        active.ir_value(loc=loc, ip=ip),
                        tid.ir_value(loc=loc, ip=ip),
                        lane_id.ir_value(loc=loc, ip=ip),
                        valid_row.ir_value(loc=loc, ip=ip),
                    ],
                    ptx,
                    "l,r,r,r,r,r,r,r,~{memory}",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )

            return _op

        return _cached(key, _make)

    def _get_cta_fwd_p2_op(
        x_kind,
        g_kind,
        num_warps,
        bv_bytes,
        has_gate,
        use_silu,
        norm_before_gate,
        rms_norm,
        save_stats,
        inv_g_hex,
        eps_hex,
    ):
        key = (
            "gw_cta_fp2",
            x_kind,
            g_kind,
            num_warps,
            bv_bytes,
            has_gate,
            use_silu,
            norm_before_gate,
            rms_norm,
            save_stats,
            inv_g_hex,
            eps_hex,
        )

        def _make():
            ptx = _build_gated_cta_fwd_p2_ptx(
                x_kind,
                g_kind,
                num_warps,
                bv_bytes,
                has_gate,
                use_silu,
                norm_before_gate,
                rms_norm,
                save_stats,
                inv_g_hex,
                eps_hex,
            )

            @_dsl_user_op
            def _op(
                o_ptr: _cutlass.Int64,
                rstd_ptr: _cutlass.Int64,
                s_buf_thr: _cutlass.Uint32,
                s_w_thr: _cutlass.Uint32,
                s_warp_v_base: _cutlass.Uint32,
                s_warp_m_base: _cutlass.Uint32,
                active: _cutlass.Int32,
                tid: _cutlass.Int32,
                valid_row: _cutlass.Int32,
                *,
                loc=None,
                ip=None,
            ):
                _mlir_llvm.inline_asm(
                    None,
                    [
                        o_ptr.ir_value(loc=loc, ip=ip),
                        rstd_ptr.ir_value(loc=loc, ip=ip),
                        s_buf_thr.ir_value(loc=loc, ip=ip),
                        s_w_thr.ir_value(loc=loc, ip=ip),
                        s_warp_v_base.ir_value(loc=loc, ip=ip),
                        s_warp_m_base.ir_value(loc=loc, ip=ip),
                        active.ir_value(loc=loc, ip=ip),
                        tid.ir_value(loc=loc, ip=ip),
                        valid_row.ir_value(loc=loc, ip=ip),
                    ],
                    ptx,
                    "l,l,r,r,r,r,r,r,r,~{memory}",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )

            return _op

        return _cached(key, _make)

    def _get_cta_bwd_p1_op(x_kind, g_kind, dy_kind, bv_bytes, has_gate, use_silu, norm_before_gate, rms_norm):
        key = ("gw_cta_bp1", x_kind, g_kind, dy_kind, bv_bytes, has_gate, use_silu, norm_before_gate, rms_norm)

        def _make():
            ptx = _build_gated_cta_bwd_p1_ptx(
                x_kind, g_kind, dy_kind, bv_bytes, has_gate, use_silu, norm_before_gate, rms_norm
            )

            @_dsl_user_op
            def _op(
                x_ptr: _cutlass.Int64,
                g_ptr: _cutlass.Int64,
                dy_ptr: _cutlass.Int64,
                dg_ptr: _cutlass.Int64,
                rstd_val: _cutlass.Float32,
                mean_val: _cutlass.Float32,
                s_buf_thr: _cutlass.Uint32,
                s_w_thr: _cutlass.Uint32,
                s_dw_thr: _cutlass.Uint32,
                s_warp_slot: _cutlass.Uint32,
                active: _cutlass.Int32,
                lane_id: _cutlass.Int32,
                *,
                loc=None,
                ip=None,
            ):
                _mlir_llvm.inline_asm(
                    None,
                    [
                        x_ptr.ir_value(loc=loc, ip=ip),
                        g_ptr.ir_value(loc=loc, ip=ip),
                        dy_ptr.ir_value(loc=loc, ip=ip),
                        dg_ptr.ir_value(loc=loc, ip=ip),
                        rstd_val.ir_value(loc=loc, ip=ip),
                        mean_val.ir_value(loc=loc, ip=ip),
                        s_buf_thr.ir_value(loc=loc, ip=ip),
                        s_w_thr.ir_value(loc=loc, ip=ip),
                        s_dw_thr.ir_value(loc=loc, ip=ip),
                        s_warp_slot.ir_value(loc=loc, ip=ip),
                        active.ir_value(loc=loc, ip=ip),
                        lane_id.ir_value(loc=loc, ip=ip),
                    ],
                    ptx,
                    "l,l,l,l,f,f,r,r,r,r,r,r,~{memory}",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )

            return _op

        return _cached(key, _make)

    def _get_cta_bwd_p2_op(
        x_kind, g_kind, dy_kind, num_warps, bv_bytes, has_gate, use_silu, norm_before_gate, rms_norm, inv_g_hex
    ):
        key = (
            "gw_cta_bp2",
            x_kind,
            g_kind,
            dy_kind,
            num_warps,
            bv_bytes,
            has_gate,
            use_silu,
            norm_before_gate,
            rms_norm,
            inv_g_hex,
        )

        def _make():
            ptx = _build_gated_cta_bwd_p2_ptx(
                x_kind, g_kind, dy_kind, num_warps, bv_bytes, has_gate, use_silu, norm_before_gate, rms_norm, inv_g_hex
            )

            @_dsl_user_op
            def _op(
                dx_ptr: _cutlass.Int64,
                dg_ptr: _cutlass.Int64,
                rstd_val: _cutlass.Float32,
                mean_val: _cutlass.Float32,
                s_buf_thr: _cutlass.Uint32,
                s_w_thr: _cutlass.Uint32,
                s_warp_base: _cutlass.Uint32,
                active: _cutlass.Int32,
                *,
                loc=None,
                ip=None,
            ):
                _mlir_llvm.inline_asm(
                    None,
                    [
                        dx_ptr.ir_value(loc=loc, ip=ip),
                        dg_ptr.ir_value(loc=loc, ip=ip),
                        rstd_val.ir_value(loc=loc, ip=ip),
                        mean_val.ir_value(loc=loc, ip=ip),
                        s_buf_thr.ir_value(loc=loc, ip=ip),
                        s_w_thr.ir_value(loc=loc, ip=ip),
                        s_warp_base.ir_value(loc=loc, ip=ip),
                        active.ir_value(loc=loc, ip=ip),
                    ],
                    ptx,
                    "l,l,f,f,r,r,r,r,~{memory}",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )

            return _op

        return _cached(key, _make)

    class CuteRmsNormGatedFwdKernel:
        """Blackwell SM100 0-barrier (warp) & 1-barrier (CTA) ``RMSNormGated`` forward kernel."""

        def __init__(
            self,
            *,
            dim: int,
            n_groups: int,
            has_gate: bool,
            use_silu: bool,
            norm_before_gate: bool,
            rms_norm: bool,
            save_stats: bool,
            eps: float,
            x_dtype_kind: int,
            g_dtype_kind: int,
            w_dtype_kind: int,
        ):
            self.dim = int(dim)
            self.ng = int(n_groups)
            self.g = self.dim // self.ng
            self.gv = self.g // 8
            self.has_gate = bool(has_gate)
            self.use_silu = bool(use_silu)
            self.norm_before_gate = bool(norm_before_gate)
            self.rms_norm = bool(rms_norm)
            self.save_stats = bool(save_stats)
            self.save_mean = self.save_stats and (not self.rms_norm)
            self.eps_f = float(eps)
            self.x_kind = int(x_dtype_kind)
            self.g_kind = int(g_dtype_kind)
            self.w_kind = int(w_dtype_kind)

            mode, bv, ht = resolve_cute_rms_gated_tiling(self.dim, self.ng)
            if mode == "none":
                raise ValueError(f"CuteRmsNormGatedFwdKernel unsupported dim={self.dim}, ng={self.ng}.")
            self.mode = mode
            self.bv = bv
            self.ht = ht
            self.num_warps = bv // 32
            self.bv_bytes = bv * 4
            self.row_bytes = self.dim * 2
            self.w_elem_bytes = 4 if self.w_kind == 0 else 2
            self.w_vec_bytes = 8 * self.w_elem_bytes
            self.inv_g_hex = _f32_hex(1.0 / float(self.g))
            self.eps_hex = _f32_hex(self.eps_f)

            if self.mode == "warp":
                self.shfl_width = 16 if self.g == 128 else 32
                self.lanes_per_grp = self.shfl_width
                self.slots_per_cta = self.bv // self.lanes_per_grp
                self.multi_row = self.ng == 1
                if self.multi_row:
                    self.wr = self.slots_per_cta
                    self.gr = 1
                    self.ngp = 1
                    self.rpc_iters = 4
                    self.rows_per_cta = self.wr * self.rpc_iters
                else:
                    gr = self.slots_per_cta
                    while gr > 1 and (self.ng % gr) != 0:
                        gr //= 2
                    self.gr = gr
                    self.ngp = self.ng // self.gr
                    self.bv = self.gr * self.lanes_per_grp
                    self.bv_bytes = self.bv * 4
                    self.wr = 1
                    self.rpc_iters = 4
                    self.rows_per_cta = self.rpc_iters
            else:
                self.rpc_iters = 4
                self.rows_per_cta = self.rpc_iters
                self.gate_before = self.has_gate and (not self.norm_before_gate)
                self.gate_after = self.has_gate and self.norm_before_gate
                self.buf_words = 8 if (self.gate_before or self.gate_after) else 4
            self.grid_g_mult = self.ngp if self.mode == "warp" else self.ng

        @_cute.kernel
        def kernel(
            self,
            mX: _cute.Tensor,
            mGate: _cute.Tensor,
            mWeight: _cute.Tensor,
            mOut: _cute.Tensor,
            mRstd: _cute.Tensor,
            mMean: _cute.Tensor,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, _ = _cute.arch.block_idx()
            n_rows = _cutlass.Int32(mX.shape[0])

            if _cutlass.const_expr(not self.save_stats):
                if (bidx == _cutlass.Int32(0)) & (tidx == _cutlass.Int32(0)):
                    mRstd[0, 0] = _cutlass.Float32(0.0)
            if _cutlass.const_expr(not self.save_mean):
                if (bidx == _cutlass.Int32(0)) & (tidx == _cutlass.Int32(0)):
                    mMean[0, 0] = _cutlass.Float32(0.0)

            smem = _cu_utils.SmemAllocator()
            x_base_i64 = _cutlass.Int64(mX.iterator.toint())
            g_base_i64 = _cutlass.Int64(mGate.iterator.toint())
            w_base_i64 = _cutlass.Int64(mWeight.iterator.toint())
            o_base_i64 = _cutlass.Int64(mOut.iterator.toint())
            rstd_base_i64 = _cutlass.Int64(mRstd.iterator.toint())
            mean_base_i64 = _cutlass.Int64(mMean.iterator.toint())

            if _cutlass.const_expr(self.mode == "warp"):
                slot = tidx // _cutlass.Int32(self.lanes_per_grp)
                lane_g = tidx - slot * _cutlass.Int32(self.lanes_per_grp)
                is_leader = _cutlass.Int32(0)
                if lane_g == _cutlass.Int32(0):
                    is_leader = _cutlass.Int32(1)

                sW = smem.allocate_tensor(
                    _cutlass.Float32, _cute.make_layout((self.ht * 8 * self.bv,)), byte_alignment=128
                )
                sW_thr = _cutlass.Uint32(sW.iterator.toint()) + _cutlass.Uint32(tidx << _cutlass.Int32(2))

                if _cutlass.const_expr(self.multi_row):
                    g_idx = _cutlass.Int32(0)
                    bx = bidx
                else:
                    gp = bidx % _cutlass.Int32(self.ngp)
                    bx = bidx // _cutlass.Int32(self.ngp)
                    g_idx = gp * _cutlass.Int32(self.gr) + slot

                load_w = _get_load_w_op(self.w_kind, self.bv_bytes)
                gw0 = w_base_i64 + (
                    _cutlass.Int64(g_idx) * _cutlass.Int64(self.g) + _cutlass.Int64(lane_g) * _cutlass.Int64(8)
                ) * _cutlass.Int64(self.w_elem_bytes)
                load_w(gw0, sW_thr)
                if _cutlass.const_expr(self.ht == 2):
                    load_w(gw0 + _cutlass.Int64(32 * self.w_vec_bytes), sW_thr + _cutlass.Uint32(8 * self.bv_bytes))

                warp_fwd = _get_warp_fwd_op(
                    self.x_kind,
                    self.g_kind,
                    self.ht,
                    self.shfl_width,
                    self.bv_bytes,
                    self.has_gate,
                    self.use_silu,
                    self.norm_before_gate,
                    self.rms_norm,
                    self.save_stats,
                    self.inv_g_hex,
                    self.eps_hex,
                )
                col_off = (
                    _cutlass.Int64(g_idx) * _cutlass.Int64(self.g) + _cutlass.Int64(lane_g) * _cutlass.Int64(8)
                ) * _cutlass.Int64(2)
                rstride = _cutlass.Int64(self.row_bytes)
                for it in _cutlass.range_constexpr(self.rpc_iters):
                    if _cutlass.const_expr(self.multi_row):
                        r_v = (bx * _cutlass.Int32(self.rpc_iters) + _cutlass.Int32(it)) * _cutlass.Int32(self.wr) + slot
                    else:
                        r_v = bx * _cutlass.Int32(self.rpc_iters) + _cutlass.Int32(it)
                    valid = _cutlass.Int32(0)
                    sr = n_rows - _cutlass.Int32(1)
                    if r_v < n_rows:
                        valid = _cutlass.Int32(1)
                        sr = r_v
                    row_off = _cutlass.Int64(sr) * rstride + col_off
                    stat_off = (_cutlass.Int64(sr) * _cutlass.Int64(self.ng) + _cutlass.Int64(g_idx)) * _cutlass.Int64(4)
                    warp_fwd(
                        x_base_i64 + row_off,
                        g_base_i64 + row_off,
                        o_base_i64 + row_off,
                        rstd_base_i64 + stat_off,
                        mean_base_i64 + stat_off,
                        sW_thr,
                        valid,
                        is_leader,
                    )
            else:
                g_idx = bidx % _cutlass.Int32(self.ng)
                bx = bidx // _cutlass.Int32(self.ng)
                warp_id = tidx >> _cutlass.Int32(5)
                lane_id = tidx & _cutlass.Int32(31)

                sW = smem.allocate_tensor(_cutlass.Float32, _cute.make_layout((8 * self.bv,)), byte_alignment=128)
                sBuf = smem.allocate_tensor(
                    _cutlass.Uint32, _cute.make_layout((self.buf_words * self.bv,)), byte_alignment=128
                )
                # Double-buffered sWarp: [ping=0..1, slot=0(var) or 1(mean), warp=0..15]
                sWarp = smem.allocate_tensor(_cutlass.Float32, _cute.make_layout((2 * 2 * 16,)), byte_alignment=128)
                sW_thr = _cutlass.Uint32(sW.iterator.toint()) + _cutlass.Uint32(tidx << _cutlass.Int32(2))
                sBuf_thr = _cutlass.Uint32(sBuf.iterator.toint()) + _cutlass.Uint32(tidx << _cutlass.Int32(2))
                sWarp_base = _cutlass.Uint32(sWarp.iterator.toint())

                active = _cutlass.Int32(0)
                load_w = _get_load_w_op(self.w_kind, self.bv_bytes)
                gw0 = w_base_i64 + (
                    _cutlass.Int64(g_idx) * _cutlass.Int64(self.g) + _cutlass.Int64(tidx) * _cutlass.Int64(8)
                ) * _cutlass.Int64(self.w_elem_bytes)
                if tidx < _cutlass.Int32(self.gv):
                    active = _cutlass.Int32(1)
                    load_w(gw0, sW_thr)

                p1_op = _get_cta_fwd_p1_op(
                    self.x_kind,
                    self.g_kind,
                    self.bv_bytes,
                    self.has_gate,
                    self.use_silu,
                    self.norm_before_gate,
                    self.rms_norm,
                )
                p2_op = _get_cta_fwd_p2_op(
                    self.x_kind,
                    self.g_kind,
                    self.num_warps,
                    self.bv_bytes,
                    self.has_gate,
                    self.use_silu,
                    self.norm_before_gate,
                    self.rms_norm,
                    self.save_stats,
                    self.inv_g_hex,
                    self.eps_hex,
                )
                if _cutlass.const_expr(not self.rms_norm):
                    ln_var_op = _get_cta_fwd_ln_var_op(
                        self.x_kind, self.num_warps, self.bv_bytes, self.gate_before, self.save_stats, self.inv_g_hex
                    )

                col_off = (
                    _cutlass.Int64(g_idx) * _cutlass.Int64(self.g) + _cutlass.Int64(tidx) * _cutlass.Int64(8)
                ) * _cutlass.Int64(2)
                rstride = _cutlass.Int64(self.row_bytes)
                for it in _cutlass.range_constexpr(self.rpc_iters):
                    r_v = bx * _cutlass.Int32(self.rpc_iters) + _cutlass.Int32(it)
                    valid = _cutlass.Int32(0)
                    sr = n_rows - _cutlass.Int32(1)
                    if r_v < n_rows:
                        valid = _cutlass.Int32(1)
                        sr = r_v
                    row_off = _cutlass.Int64(sr) * rstride + col_off
                    stat_off = (_cutlass.Int64(sr) * _cutlass.Int64(self.ng) + _cutlass.Int64(g_idx)) * _cutlass.Int64(4)
                    ping = it & 1
                    sw_v_base = sWarp_base + _cutlass.Uint32(ping * 128)
                    sw_m_base = sw_v_base + _cutlass.Uint32(64)
                    sw_v_slot = sw_v_base + _cutlass.Uint32(warp_id << _cutlass.Int32(2))
                    sw_m_slot = sw_m_base + _cutlass.Uint32(warp_id << _cutlass.Int32(2))

                    if _cutlass.const_expr(self.rms_norm):
                        p1_op(x_base_i64 + row_off, g_base_i64 + row_off, sBuf_thr, sw_v_slot, active, lane_id)
                        _cute.arch.sync_threads()
                        p2_op(
                            o_base_i64 + row_off,
                            rstd_base_i64 + stat_off,
                            sBuf_thr,
                            sW_thr,
                            sw_v_base,
                            sw_m_base,
                            active,
                            tidx,
                            valid,
                        )
                    else:
                        p1_op(x_base_i64 + row_off, g_base_i64 + row_off, sBuf_thr, sw_m_slot, active, lane_id)
                        _cute.arch.sync_threads()
                        ln_var_op(
                            mean_base_i64 + stat_off,
                            sBuf_thr,
                            sw_m_base,
                            sw_v_slot,
                            active,
                            tidx,
                            lane_id,
                            valid,
                        )
                        _cute.arch.sync_threads()
                        p2_op(
                            o_base_i64 + row_off,
                            rstd_base_i64 + stat_off,
                            sBuf_thr,
                            sW_thr,
                            sw_v_base,
                            sw_m_base,
                            active,
                            tidx,
                            valid,
                        )

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mX: _cute.Tensor,
            mGate: _cute.Tensor,
            mWeight: _cute.Tensor,
            mOut: _cute.Tensor,
            mRstd: _cute.Tensor,
            mMean: _cute.Tensor,
        ):
            n_rows = _cutlass.Int32(mX.shape[0])
            rpc = _cutlass.Int32(self.rows_per_cta)
            row_blks = (n_rows + rpc - _cutlass.Int32(1)) // rpc
            grid_x = row_blks * _cutlass.Int32(self.grid_g_mult)
            self.kernel(mX, mGate, mWeight, mOut, mRstd, mMean).launch(
                grid=(grid_x, 1, 1),
                block=(self.bv, 1, 1),
                stream=stream,
            )

    class CuteRmsNormGatedBwdKernel:
        """Blackwell SM100 0-barrier (warp) & 1-barrier (CTA) ``RMSNormGated`` Stage-1 backward kernel."""

        def __init__(
            self,
            *,
            dim: int,
            n_groups: int,
            has_gate: bool,
            use_silu: bool,
            norm_before_gate: bool,
            rms_norm: bool,
            x_dtype_kind: int,
            g_dtype_kind: int,
            w_dtype_kind: int,
            dy_dtype_kind: int,
        ):
            self.dim = int(dim)
            self.ng = int(n_groups)
            self.g = self.dim // self.ng
            self.gv = self.g // 8
            self.has_gate = bool(has_gate)
            self.use_silu = bool(use_silu)
            self.norm_before_gate = bool(norm_before_gate)
            self.rms_norm = bool(rms_norm)
            self.x_kind = int(x_dtype_kind)
            self.g_kind = int(g_dtype_kind)
            self.w_kind = int(w_dtype_kind)
            self.dy_kind = int(dy_dtype_kind)

            mode, bv, ht = resolve_cute_rms_gated_tiling(self.dim, self.ng)
            if mode == "none":
                raise ValueError(f"CuteRmsNormGatedBwdKernel unsupported dim={self.dim}, ng={self.ng}.")
            self.mode = mode
            self.bv = bv
            self.ht = ht
            self.num_warps = bv // 32
            self.bv_bytes = bv * 4
            self.x_row_bytes = self.dim * 2
            self.dy_elem_bytes = 4 if self.dy_kind == 0 else 2
            self.dy_row_bytes = self.dim * self.dy_elem_bytes
            self.w_elem_bytes = 4 if self.w_kind == 0 else 2
            self.w_vec_bytes = 8 * self.w_elem_bytes
            self.dw_row_bytes = self.dim * 4
            self.inv_g_hex = _f32_hex(1.0 / float(self.g))

            if self.mode == "warp":
                self.shfl_width = 16 if self.g == 128 else 32
                self.lanes_per_grp = self.shfl_width
                self.slots_per_cta = self.bv // self.lanes_per_grp
                self.multi_row = self.ng == 1
                if self.multi_row:
                    self.wr = self.slots_per_cta
                    self.gr = 1
                    self.ngp = 1
                else:
                    gr = self.slots_per_cta
                    while gr > 1 and (self.ng % gr) != 0:
                        gr //= 2
                    self.gr = gr
                    self.ngp = self.ng // self.gr
                    self.bv = self.gr * self.lanes_per_grp
                    self.bv_bytes = self.bv * 4
                    self.wr = 1
            else:
                gate_before = self.has_gate and (not self.norm_before_gate)
                gate_after = self.has_gate and self.norm_before_gate
                dy_words = 8 if self.dy_kind == 0 else 4
                if gate_before:
                    self.buf_words = 16 + dy_words
                elif gate_after:
                    self.buf_words = 12
                else:
                    self.buf_words = 4 + dy_words
            self.grid_g_mult = self.ngp if self.mode == "warp" else self.ng

        @_cute.kernel
        def kernel(
            self,
            mX: _cute.Tensor,
            mGate: _cute.Tensor,
            mWeight: _cute.Tensor,
            mDY: _cute.Tensor,
            mRstd: _cute.Tensor,
            mMean: _cute.Tensor,
            mDX: _cute.Tensor,
            mDGate: _cute.Tensor,
            mDWPartials: _cute.Tensor,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, _ = _cute.arch.block_idx()
            n_rows = _cutlass.Int32(mX.shape[0])
            pb_i32 = _cutlass.Int32(mDWPartials.shape[0])

            if _cutlass.const_expr(not self.has_gate):
                if (bidx == _cutlass.Int32(0)) & (tidx == _cutlass.Int32(0)):
                    mDGate[0, 0] = mGate[0, 0]

            smem = _cu_utils.SmemAllocator()
            x_base_i64 = _cutlass.Int64(mX.iterator.toint())
            g_base_i64 = _cutlass.Int64(mGate.iterator.toint())
            w_base_i64 = _cutlass.Int64(mWeight.iterator.toint())
            dy_base_i64 = _cutlass.Int64(mDY.iterator.toint())
            dx_base_i64 = _cutlass.Int64(mDX.iterator.toint())
            dg_base_i64 = _cutlass.Int64(mDGate.iterator.toint())
            dw_base_i64 = _cutlass.Int64(mDWPartials.iterator.toint())
            zero_f = _cutlass.Float32(0.0)

            if _cutlass.const_expr(self.mode == "warp"):
                slot = tidx // _cutlass.Int32(self.lanes_per_grp)
                lane_g = tidx - slot * _cutlass.Int32(self.lanes_per_grp)

                sW = smem.allocate_tensor(
                    _cutlass.Float32, _cute.make_layout((self.ht * 8 * self.bv,)), byte_alignment=128
                )
                sDW = smem.allocate_tensor(
                    _cutlass.Float32, _cute.make_layout((self.ht * 8 * self.bv,)), byte_alignment=128
                )
                sW_thr = _cutlass.Uint32(sW.iterator.toint()) + _cutlass.Uint32(tidx << _cutlass.Int32(2))
                sDW_thr = _cutlass.Uint32(sDW.iterator.toint()) + _cutlass.Uint32(tidx << _cutlass.Int32(2))
                _get_zero_dw_op(self.ht, self.bv_bytes)(sDW_thr)

                if _cutlass.const_expr(self.multi_row):
                    g_idx = _cutlass.Int32(0)
                    bx = bidx
                else:
                    gp = bidx % _cutlass.Int32(self.ngp)
                    bx = bidx // _cutlass.Int32(self.ngp)
                    g_idx = gp * _cutlass.Int32(self.gr) + slot

                load_w = _get_load_w_op(self.w_kind, self.bv_bytes)
                gw0 = w_base_i64 + (
                    _cutlass.Int64(g_idx) * _cutlass.Int64(self.g) + _cutlass.Int64(lane_g) * _cutlass.Int64(8)
                ) * _cutlass.Int64(self.w_elem_bytes)
                load_w(gw0, sW_thr)
                if _cutlass.const_expr(self.ht == 2):
                    load_w(gw0 + _cutlass.Int64(32 * self.w_vec_bytes), sW_thr + _cutlass.Uint32(8 * self.bv_bytes))

                warp_bwd = _get_warp_bwd_op(
                    self.x_kind,
                    self.g_kind,
                    self.dy_kind,
                    self.ht,
                    self.shfl_width,
                    self.bv_bytes,
                    self.has_gate,
                    self.use_silu,
                    self.norm_before_gate,
                    self.rms_norm,
                    self.inv_g_hex,
                )
                g_col_elem = _cutlass.Int64(g_idx) * _cutlass.Int64(self.g) + _cutlass.Int64(lane_g) * _cutlass.Int64(8)
                x_col_off = g_col_elem * _cutlass.Int64(2)
                dy_col_off = g_col_elem * _cutlass.Int64(self.dy_elem_bytes)
                x_rstride = _cutlass.Int64(self.x_row_bytes)
                dy_rstride = _cutlass.Int64(self.dy_row_bytes)

                if _cutlass.const_expr(self.multi_row):
                    n_blks = (n_rows + _cutlass.Int32(self.wr - 1)) // _cutlass.Int32(self.wr)
                    base_b = n_blks // pb_i32
                    rem_b = n_blks - base_b * pb_i32
                    bx_min_rem = rem_b
                    b_extra = _cutlass.Int32(0)
                    if bx < rem_b:
                        bx_min_rem = bx
                        b_extra = _cutlass.Int32(1)
                    b_start = bx * base_b + bx_min_rem
                    b_cnt = base_b + b_extra
                    step = _cutlass.Int32(0)
                    r_v = _cutlass.Int32(0)
                    valid = _cutlass.Int32(0)
                    sr = _cutlass.Int32(0)
                    rstd_v = zero_f
                    mean_v = zero_f
                    sr_i64 = _cutlass.Int64(0)
                    x_off = _cutlass.Int64(0)
                    dy_off = _cutlass.Int64(0)
                    while step < b_cnt:
                        r_v = (b_start + step) * _cutlass.Int32(self.wr) + slot
                        valid = _cutlass.Int32(0)
                        sr = n_rows - _cutlass.Int32(1)
                        if r_v < n_rows:
                            valid = _cutlass.Int32(1)
                            sr = r_v
                        rstd_v = mRstd[sr, g_idx]
                        mean_v = zero_f
                        if _cutlass.const_expr(not self.rms_norm):
                            mean_v = mMean[sr, g_idx]
                        sr_i64 = _cutlass.Int64(sr)
                        x_off = sr_i64 * x_rstride + x_col_off
                        dy_off = sr_i64 * dy_rstride + dy_col_off
                        warp_bwd(
                            x_base_i64 + x_off,
                            g_base_i64 + x_off,
                            dy_base_i64 + dy_off,
                            dx_base_i64 + x_off,
                            dg_base_i64 + x_off,
                            rstd_v,
                            mean_v,
                            sW_thr,
                            sDW_thr,
                            valid,
                        )
                        step = step + _cutlass.Int32(1)
                    _cute.arch.sync_threads()
                    fold_op = _get_fold_dw_op(self.wr, self.lanes_per_grp, self.bv_bytes)
                    gdw0 = (
                        dw_base_i64
                        + _cutlass.Int64(bx) * _cutlass.Int64(self.dw_row_bytes)
                        + _cutlass.Int64(tidx) * _cutlass.Int64(32)
                    )
                    if tidx < _cutlass.Int32(self.lanes_per_grp):
                        fold_op(sDW_thr, gdw0)
                        if _cutlass.const_expr(self.ht == 2):
                            fold_op(sDW_thr + _cutlass.Uint32(8 * self.bv_bytes), gdw0 + _cutlass.Int64(32 * 32))
                else:
                    base_r = n_rows // pb_i32
                    rem_r = n_rows - base_r * pb_i32
                    bx_min_rem = rem_r
                    r_extra = _cutlass.Int32(0)
                    if bx < rem_r:
                        bx_min_rem = bx
                        r_extra = _cutlass.Int32(1)
                    r_start = bx * base_r + bx_min_rem
                    r_cnt = base_r + r_extra
                    step = _cutlass.Int32(0)
                    r_v = _cutlass.Int32(0)
                    rstd_v = zero_f
                    mean_v = zero_f
                    rv_i64 = _cutlass.Int64(0)
                    x_off = _cutlass.Int64(0)
                    dy_off = _cutlass.Int64(0)
                    while step < r_cnt:
                        r_v = r_start + step
                        rstd_v = mRstd[r_v, g_idx]
                        mean_v = zero_f
                        if _cutlass.const_expr(not self.rms_norm):
                            mean_v = mMean[r_v, g_idx]
                        rv_i64 = _cutlass.Int64(r_v)
                        x_off = rv_i64 * x_rstride + x_col_off
                        dy_off = rv_i64 * dy_rstride + dy_col_off
                        warp_bwd(
                            x_base_i64 + x_off,
                            g_base_i64 + x_off,
                            dy_base_i64 + dy_off,
                            dx_base_i64 + x_off,
                            dg_base_i64 + x_off,
                            rstd_v,
                            mean_v,
                            sW_thr,
                            sDW_thr,
                            _cutlass.Int32(1),
                        )
                        step = step + _cutlass.Int32(1)
                    flush_op = _get_flush_dw_op(self.bv_bytes)
                    gdw0 = (
                        dw_base_i64
                        + _cutlass.Int64(bx) * _cutlass.Int64(self.dw_row_bytes)
                        + g_col_elem * _cutlass.Int64(4)
                    )
                    flush_op(sDW_thr, gdw0)
                    if _cutlass.const_expr(self.ht == 2):
                        flush_op(sDW_thr + _cutlass.Uint32(8 * self.bv_bytes), gdw0 + _cutlass.Int64(32 * 32))
            else:
                g_idx = bidx % _cutlass.Int32(self.ng)
                bx = bidx // _cutlass.Int32(self.ng)
                warp_id = tidx >> _cutlass.Int32(5)
                lane_id = tidx & _cutlass.Int32(31)

                sW = smem.allocate_tensor(_cutlass.Float32, _cute.make_layout((8 * self.bv,)), byte_alignment=128)
                sDW = smem.allocate_tensor(_cutlass.Float32, _cute.make_layout((8 * self.bv,)), byte_alignment=128)
                sBuf = smem.allocate_tensor(
                    _cutlass.Uint32, _cute.make_layout((self.buf_words * self.bv,)), byte_alignment=128
                )
                sWarp = smem.allocate_tensor(_cutlass.Float32, _cute.make_layout((2 * 2 * 16,)), byte_alignment=128)
                sW_thr = _cutlass.Uint32(sW.iterator.toint()) + _cutlass.Uint32(tidx << _cutlass.Int32(2))
                sDW_thr = _cutlass.Uint32(sDW.iterator.toint()) + _cutlass.Uint32(tidx << _cutlass.Int32(2))
                sBuf_thr = _cutlass.Uint32(sBuf.iterator.toint()) + _cutlass.Uint32(tidx << _cutlass.Int32(2))
                sWarp_base = _cutlass.Uint32(sWarp.iterator.toint())
                _get_zero_dw_op(1, self.bv_bytes)(sDW_thr)

                active = _cutlass.Int32(0)
                load_w = _get_load_w_op(self.w_kind, self.bv_bytes)
                gw0 = w_base_i64 + (
                    _cutlass.Int64(g_idx) * _cutlass.Int64(self.g) + _cutlass.Int64(tidx) * _cutlass.Int64(8)
                ) * _cutlass.Int64(self.w_elem_bytes)
                if tidx < _cutlass.Int32(self.gv):
                    active = _cutlass.Int32(1)
                    load_w(gw0, sW_thr)

                p1_op = _get_cta_bwd_p1_op(
                    self.x_kind,
                    self.g_kind,
                    self.dy_kind,
                    self.bv_bytes,
                    self.has_gate,
                    self.use_silu,
                    self.norm_before_gate,
                    self.rms_norm,
                )
                p2_op = _get_cta_bwd_p2_op(
                    self.x_kind,
                    self.g_kind,
                    self.dy_kind,
                    self.num_warps,
                    self.bv_bytes,
                    self.has_gate,
                    self.use_silu,
                    self.norm_before_gate,
                    self.rms_norm,
                    self.inv_g_hex,
                )
                g_col_elem = _cutlass.Int64(g_idx) * _cutlass.Int64(self.g) + _cutlass.Int64(tidx) * _cutlass.Int64(8)
                x_col_off = g_col_elem * _cutlass.Int64(2)
                dy_col_off = g_col_elem * _cutlass.Int64(self.dy_elem_bytes)
                x_rstride = _cutlass.Int64(self.x_row_bytes)
                dy_rstride = _cutlass.Int64(self.dy_row_bytes)

                base_r = n_rows // pb_i32
                rem_r = n_rows - base_r * pb_i32
                bx_min_rem = rem_r
                r_extra = _cutlass.Int32(0)
                if bx < rem_r:
                    bx_min_rem = bx
                    r_extra = _cutlass.Int32(1)
                r_start = bx * base_r + bx_min_rem
                r_cnt = base_r + r_extra
                step = _cutlass.Int32(0)
                r_v = _cutlass.Int32(0)
                rstd_v = zero_f
                mean_v = zero_f
                ping = _cutlass.Int32(0)
                sw_ping = _cutlass.Uint32(0)
                sw_slot = _cutlass.Uint32(0)
                rv_i64 = _cutlass.Int64(0)
                x_off = _cutlass.Int64(0)
                dy_off = _cutlass.Int64(0)
                while step < r_cnt:
                    r_v = r_start + step
                    rstd_v = mRstd[r_v, g_idx]
                    mean_v = zero_f
                    if _cutlass.const_expr(not self.rms_norm):
                        mean_v = mMean[r_v, g_idx]
                    ping = step & _cutlass.Int32(1)
                    sw_ping = sWarp_base + _cutlass.Uint32(ping << _cutlass.Int32(7))
                    sw_slot = sw_ping + _cutlass.Uint32(warp_id << _cutlass.Int32(2))
                    rv_i64 = _cutlass.Int64(r_v)
                    x_off = rv_i64 * x_rstride + x_col_off
                    dy_off = rv_i64 * dy_rstride + dy_col_off
                    p1_op(
                        x_base_i64 + x_off,
                        g_base_i64 + x_off,
                        dy_base_i64 + dy_off,
                        dg_base_i64 + x_off,
                        rstd_v,
                        mean_v,
                        sBuf_thr,
                        sW_thr,
                        sDW_thr,
                        sw_slot,
                        active,
                        lane_id,
                    )
                    _cute.arch.sync_threads()
                    p2_op(
                        dx_base_i64 + x_off,
                        dg_base_i64 + x_off,
                        rstd_v,
                        mean_v,
                        sBuf_thr,
                        sW_thr,
                        sw_ping,
                        active,
                    )
                    step = step + _cutlass.Int32(1)

                flush_op = _get_flush_dw_op(self.bv_bytes)
                gdw0 = (
                    dw_base_i64 + _cutlass.Int64(bx) * _cutlass.Int64(self.dw_row_bytes) + g_col_elem * _cutlass.Int64(4)
                )
                if tidx < _cutlass.Int32(self.gv):
                    flush_op(sDW_thr, gdw0)

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mX: _cute.Tensor,
            mGate: _cute.Tensor,
            mWeight: _cute.Tensor,
            mDY: _cute.Tensor,
            mRstd: _cute.Tensor,
            mMean: _cute.Tensor,
            mDX: _cute.Tensor,
            mDGate: _cute.Tensor,
            mDWPartials: _cute.Tensor,
        ):
            pb = _cutlass.Int32(mDWPartials.shape[0])
            grid_x = pb * _cutlass.Int32(self.grid_g_mult)
            self.kernel(mX, mGate, mWeight, mDY, mRstd, mMean, mDX, mDGate, mDWPartials).launch(
                grid=(grid_x, 1, 1),
                block=(self.bv, 1, 1),
                stream=stream,
            )

else:  # pragma: no cover

    class CuteRmsNormGatedFwdKernel:
        def __init__(self, *args, **kwargs):
            _require_cutlass_sm100()

    class CuteRmsNormGatedBwdKernel:
        def __init__(self, *args, **kwargs):
            _require_cutlass_sm100()


def get_cute_rms_norm_gated_fwd_ffi(
    *,
    num_rows: int,
    dim: int,
    n_groups: int,
    has_gate: bool,
    eps: float,
    activation: str,
    norm_before_gate: bool,
    rms_norm: bool,
    x_dtype,
    gate_dtype,
    w_dtype,
    save_stats: bool,
):
    """Return cached symbolic-``N`` CuTe SM100 ``RMSNormGated`` forward FFI callable."""
    _require_cutlass_sm100()
    n = int(num_rows)
    d = int(dim)
    ng = int(n_groups)
    x_dt = jnp.dtype(x_dtype)
    g_dt = jnp.dtype(gate_dtype)
    w_dt = jnp.dtype(w_dtype)
    xk, gk, wk = _dtype_kind(x_dt), _dtype_kind(g_dt), _dtype_kind(w_dt)
    use_silu = str(activation) == "silu"
    save_mean = bool(save_stats) and (not bool(rms_norm))
    kernel_obj = CuteRmsNormGatedFwdKernel(
        dim=d,
        n_groups=ng,
        has_gate=bool(has_gate),
        use_silu=use_silu,
        norm_before_gate=bool(norm_before_gate),
        rms_norm=bool(rms_norm),
        save_stats=bool(save_stats),
        eps=float(eps),
        x_dtype_kind=xk,
        g_dtype_kind=gk,
        w_dtype_kind=wk,
    )
    in_specs = (
        jax.ShapeDtypeStruct((n, d), x_dt),
        jax.ShapeDtypeStruct((n, d) if has_gate else (1, 1), g_dt),
        jax.ShapeDtypeStruct((d,), w_dt),
    )
    out_specs = (
        jax.ShapeDtypeStruct((n, d), x_dt),
        jax.ShapeDtypeStruct((n, ng) if save_stats else (1, 1), jnp.float32),
        jax.ShapeDtypeStruct((n, ng) if save_mean else (1, 1), jnp.float32),
    )
    tag = (
        f"rmsg_fwd_d{d}_ng{ng}_hg{int(has_gate)}_si{int(use_silu)}_nbg{int(norm_before_gate)}_"
        f"rm{int(rms_norm)}_ss{int(save_stats)}_e{_f32_hex(eps)}_k{xk}{gk}{wk}"
    )
    return _build_cute_rms_ffi_call(
        kernel_obj,
        in_specs=in_specs,
        out_specs=out_specs,
        in_sym_tags=("N", "N" if has_gate else None, None),
        out_sym_tags=("N", "N" if save_stats else None, "N" if save_mean else None),
        tag=tag,
    )


def get_cute_rms_norm_gated_bwd_ffi(
    *,
    num_rows: int,
    num_blocks: int,
    dim: int,
    n_groups: int,
    has_gate: bool,
    activation: str,
    norm_before_gate: bool,
    rms_norm: bool,
    x_dtype,
    gate_dtype,
    w_dtype,
    dy_dtype,
):
    """Return cached symbolic-``(N, PB)`` CuTe SM100 ``RMSNormGated`` Stage-1 backward FFI callable."""
    _require_cutlass_sm100()
    n = int(num_rows)
    pb = int(num_blocks)
    d = int(dim)
    ng = int(n_groups)
    x_dt = jnp.dtype(x_dtype)
    g_dt = jnp.dtype(gate_dtype)
    w_dt = jnp.dtype(w_dtype)
    dy_dt = jnp.dtype(dy_dtype)
    xk, gk, wk, dyk = _dtype_kind(x_dt), _dtype_kind(g_dt), _dtype_kind(w_dt), _dtype_kind(dy_dt)
    use_silu = str(activation) == "silu"
    has_mean = not bool(rms_norm)
    kernel_obj = CuteRmsNormGatedBwdKernel(
        dim=d,
        n_groups=ng,
        has_gate=bool(has_gate),
        use_silu=use_silu,
        norm_before_gate=bool(norm_before_gate),
        rms_norm=bool(rms_norm),
        x_dtype_kind=xk,
        g_dtype_kind=gk,
        w_dtype_kind=wk,
        dy_dtype_kind=dyk,
    )
    in_specs = (
        jax.ShapeDtypeStruct((n, d), x_dt),
        jax.ShapeDtypeStruct((n, d) if has_gate else (1, 1), g_dt),
        jax.ShapeDtypeStruct((d,), w_dt),
        jax.ShapeDtypeStruct((n, d), dy_dt),
        jax.ShapeDtypeStruct((n, ng), jnp.float32),
        jax.ShapeDtypeStruct((n, ng) if has_mean else (1, 1), jnp.float32),
    )
    out_specs = (
        jax.ShapeDtypeStruct((n, d), x_dt),
        jax.ShapeDtypeStruct((n, d) if has_gate else (1, 1), g_dt),
        jax.ShapeDtypeStruct((pb, d), jnp.float32),
    )
    tag = (
        f"rmsg_bwd_d{d}_ng{ng}_hg{int(has_gate)}_si{int(use_silu)}_nbg{int(norm_before_gate)}_"
        f"rm{int(rms_norm)}_k{xk}{gk}{wk}{dyk}"
    )
    return _build_cute_rms_ffi_call(
        kernel_obj,
        in_specs=in_specs,
        out_specs=out_specs,
        in_sym_tags=("N", "N" if has_gate else None, None, "N", "N", "N" if has_mean else None),
        out_sym_tags=("N", "N" if has_gate else None, "PB"),
        tag=tag,
    )
