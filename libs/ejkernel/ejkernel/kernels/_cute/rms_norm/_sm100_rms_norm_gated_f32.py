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

"""Blackwell SM100/SM103 0-barrier register-resident ``FP32 D=128 NG=1`` ``RMSNormGated`` kernels.

Targets **Kimi-K3** (20 KDA layers) where ``kda_chunk`` emits ``float32`` head
activations ``(B, S, 32, 128)`` paired with ``bfloat16`` ``output_gate`` and
``activation="sigmoid"``, ``norm_before_gate=True``, ``rms_norm=True``:

- Previously fell back to legacy 1-warp (32-thread) ``rms_norm_gated_{fwd,bwd}_vec_reg``
  (``55.55 ms/2mb`` in 8x B300 CUPTI trace ``38653``).
- This kernel maps **1 full warp (32 lanes) per row** (4 warps = 128 threads/CTA
  = exact 4-SMSP balance), 4 FP32 elements/lane = **128-bit ``ld/st.global.cs.v4.f32``**,
  64-bit ``ld/st.global.cs.v2.b32`` for 16-bit gates, **0 CTA barriers** in fwd and
  in the entire persistent bwd loop (5-inst ``shfl.sync.bfly.b32``), **0 bytes SMEM**
  in fwd, and **100% register-resident ``w0..w3`` & ``dw0..dw3``** across all ~440 rows
  in bwd (only 2 KiB SMEM touched once at epilogue).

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

_NEG_LOG2E_HEX = _f32_hex(-1.4426950408889634)
_CLAMP_HI_HEX = _f32_hex(126.0)
_CLAMP_LO_HEX = _f32_hex(-126.0)
_INV_128_HEX = _f32_hex(1.0 / 128.0)


def resolve_cute_rms_gated_f32_128_bwd_blocks(num_rows: int) -> int:
    """Choose 1-wave persistent ``PB`` across 148 B300 SMs (4 rows/CTA, 8 CTAs/SM -> PB <= 1184)."""
    nr = int(num_rows)
    n_blks = (nr + 3) // 4
    return max(1, min(148 * 8, n_blks))


def _sigmoid_ptx(dst_sig: str, src_g: str, tmp: str, *, fast: bool) -> list[str]:
    """Emit fast 1-MUFU tanh sigmoid for 16-bit gates, or <3e-7 IEEE-safe ex2+rcp for fp32 gates."""
    if fast:
        return _sigmoid_fast_ptx(dst_sig, src_g, tmp)
    return [
        f"  mul.rn.f32 {tmp}, {src_g}, {_NEG_LOG2E_HEX};",
        f"  min.f32 {tmp}, {tmp}, {_CLAMP_HI_HEX};",
        f"  max.f32 {tmp}, {tmp}, {_CLAMP_LO_HEX};",
        f"  ex2.approx.f32 {tmp}, {tmp};",
        f"  add.rn.f32 {tmp}, {tmp}, 0f3F800000;",
        f"  rcp.rn.f32 {dst_sig}, {tmp};",
    ]


def _load_vec4_f32_or_16_ptx(ptr_expr: str, dst_pfx: str, kind: int, pred: str = "") -> list[str]:
    """Load 4 elements (fp32 v4.f32 or bf16/fp16 v2.b32 unpacked) into ``{dst_pfx}0..3``."""
    p = f"{pred} " if pred else ""
    if kind == 0:
        return [f"  {p}ld.global.cs.v4.f32 {{{dst_pfx}0, {dst_pfx}1, {dst_pfx}2, {dst_pfx}3}}, [{ptr_expr}];"]
    lines = [f"  {p}ld.global.cs.v2.b32 {{_p0, _p1}}, [{ptr_expr}];"]
    for i in range(2):
        for ul in _unpack_pair_ptx(f"_p{i}", f"{dst_pfx}{2 * i}", f"{dst_pfx}{2 * i + 1}", kind):
            lines.append(f"  {p}{ul.strip()}")
    return lines


def _load_w4_nc_ptx(ptr_expr: str, dst_pfx: str, kind: int) -> list[str]:
    """Load 4 weight elements once via ``ld.global.nc`` into ``{dst_pfx}0..3`` (f32)."""
    if kind == 0:
        return [f"  ld.global.nc.v4.f32 {{{dst_pfx}0, {dst_pfx}1, {dst_pfx}2, {dst_pfx}3}}, [{ptr_expr}];"]
    lines = [f"  ld.global.nc.v2.b32 {{_p0, _p1}}, [{ptr_expr}];"]
    for i in range(2):
        lines.extend(_unpack_pair_ptx(f"_p{i}", f"{dst_pfx}{2 * i}", f"{dst_pfx}{2 * i + 1}", kind))
    return lines


def _store_vec4_f32_or_16_ptx(ptr_expr: str, src_pfx: str, kind: int, pred: str = "") -> list[str]:
    """Store 4 f32 values ``{src_pfx}0..3`` as fp32 ``v4.f32`` or packed bf16/fp16 ``v2.b32``."""
    p = f"{pred} " if pred else ""
    if kind == 0:
        return [f"  {p}st.global.cs.v4.f32 [{ptr_expr}], {{{src_pfx}0, {src_pfx}1, {src_pfx}2, {src_pfx}3}};"]
    return [
        f"  {p}{_pack_pair_ptx('_p0', f'{src_pfx}0', f'{src_pfx}1', kind).strip()}",
        f"  {p}{_pack_pair_ptx('_p1', f'{src_pfx}2', f'{src_pfx}3', kind).strip()}",
        f"  {p}st.global.cs.v2.b32 [{ptr_expr}], {{_p0, _p1}};",
    ]


def _build_f32_warp128_fwd_ptx(
    *,
    g_kind: int,
    w_kind: int,
    has_gate: bool,
    use_silu: bool,
    norm_before_gate: bool,
    rms_norm: bool,
    save_stats: bool,
    eps_hex: str,
    rows_per_warp: int,
) -> str:
    """Zero-barrier, zero-SMEM, register-resident ``FP32 D=128 NG=1`` forward PTX (``rows_per_warp`` rows).

    Operands:
        ``$0`` (l): ``x_base_ptr`` = ``&X[0, lane*4]``
        ``$1`` (l): ``g_base_ptr`` = ``&Gate[0, lane*4]``
        ``$2`` (l): ``o_base_ptr`` = ``&Out[0, lane*4]``
        ``$3`` (l): ``w_ptr`` = ``&Weight[lane*4]``
        ``$4`` (l): ``rstd_base_ptr`` = ``&Rstd[0, 0]``
        ``$5`` (l): ``mean_base_ptr`` = ``&Mean[0, 0]``
        ``$6`` (r): ``r_start`` = first row for this warp (``(bx * rows_per_warp) * 4 + warp_id``)
        ``$7`` (r): ``n_rows``
        ``$8`` (r): ``lane_id``
    """
    gate_before = has_gate and (not norm_before_gate)
    gate_after = has_gate and norm_before_gate
    fast_sig = g_kind in (1, 2)
    g_row_bytes = 512 if g_kind == 0 else 256
    uid = f"f{g_kind}_{w_kind}_{int(has_gate)}{int(use_silu)}{int(norm_before_gate)}{int(rms_norm)}{int(save_stats)}"

    lines = [
        "{",
        "  .reg .u64 px, pg, po, r64;",
        "  .reg .s32 r_cur, it;",
        "  .reg .b32 _p0, _p1, _sa, _sb, _t0, _t1;",
        "  .reg .f32 w0, w1, w2, w3, x0, x1, x2, x3, g0, g1, g2, g3;",
        "  .reg .f32 f0, f1, _sf, s0, inv, m0, sg, ga;",
        "  .reg .pred pv, pl, p_loop;",
    ]
    if w_kind == 2 or (has_gate and g_kind == 2):
        lines.append("  .reg .b16 _h0, _h1;")

    lines.extend(_load_w4_nc_ptx("$3", "w", w_kind))
    lines.extend(
        [
            "  setp.eq.s32 pl, $8, 0;",
            "  mov.s32 r_cur, $6;",
            "  mov.s32 it, 0;",
            f"L_fwd_{uid}:",
            f"  setp.lt.s32 p_loop, it, {rows_per_warp};",
            f"  @!p_loop bra L_fdone_{uid};",
            "  setp.lt.s32 pv, r_cur, $7;",
            f"  @!pv bra L_fdone_{uid};",
            "  cvt.u64.s32 r64, r_cur;",
            "  mad.lo.u64 px, r64, 512, $0;",
            "  mad.lo.u64 po, r64, 512, $2;",
            "  ld.global.cs.v4.f32 {x0, x1, x2, x3}, [px];",
        ]
    )
    if has_gate:
        lines.append(f"  mad.lo.u64 pg, r64, {g_row_bytes}, $1;")
        lines.extend(_load_vec4_f32_or_16_ptx("pg", "g", g_kind))

    if gate_before:
        for k in range(4):
            lines.extend(_sigmoid_ptx("sg", f"g{k}", "f0", fast=fast_sig))
            if use_silu:
                lines.append(f"  mul.rn.f32 ga, g{k}, sg;")
                lines.append(f"  mul.rn.f32 x{k}, x{k}, ga;")
            else:
                lines.append(f"  mul.rn.f32 x{k}, x{k}, sg;")

    if not rms_norm:
        lines.extend(
            [
                "  add.rn.f32 m0, x0, x1;",
                "  add.rn.f32 f0, x2, x3;",
                "  add.rn.f32 m0, m0, f0;",
            ]
        )
        lines.extend(_shfl_reduce_sum_ptx("m0", width=32))
        lines.append(f"  mul.rn.f32 m0, m0, {_INV_128_HEX};")
        if save_stats:
            lines.extend(
                [
                    "  @pl mad.lo.u64 pg, r64, 4, $5;",
                    "  @pl st.global.f32 [pg], m0;",
                ]
            )
        for k in range(4):
            lines.append(f"  sub.rn.f32 x{k}, x{k}, m0;")

    lines.extend(
        [
            "  mul.rn.f32 s0, x0, x0;",
            "  fma.rn.f32 s0, x1, x1, s0;",
            "  fma.rn.f32 s0, x2, x2, s0;",
            "  fma.rn.f32 s0, x3, x3, s0;",
        ]
    )
    lines.extend(_shfl_reduce_sum_ptx("s0", width=32))
    lines.append(f"  fma.rn.f32 inv, s0, {_INV_128_HEX}, {eps_hex};")
    lines.extend(_rsqrt_ieee_ptx("inv", "f0", "f1"))
    if save_stats:
        lines.extend(
            [
                "  @pl mad.lo.u64 pg, r64, 4, $4;",
                "  @pl st.global.f32 [pg], inv;",
            ]
        )

    for k in range(4):
        lines.append(f"  mul.rn.f32 x{k}, x{k}, inv;")
        lines.append(f"  mul.rn.f32 x{k}, x{k}, w{k};")
        if gate_after:
            lines.extend(_sigmoid_ptx("sg", f"g{k}", "f0", fast=fast_sig))
            if use_silu:
                lines.append(f"  mul.rn.f32 ga, g{k}, sg;")
                lines.append(f"  mul.rn.f32 x{k}, x{k}, ga;")
            else:
                lines.append(f"  mul.rn.f32 x{k}, x{k}, sg;")

    lines.extend(
        [
            "  st.global.cs.v4.f32 [po], {x0, x1, x2, x3};",
            "  add.s32 r_cur, r_cur, 4;",
            "  add.s32 it, it, 1;",
            f"  bra L_fwd_{uid};",
            f"L_fdone_{uid}:",
            "}",
        ]
    )
    return "\n".join(lines)


def _build_f32_warp128_bwd_ptx(
    *,
    g_kind: int,
    w_kind: int,
    dy_kind: int,
    has_gate: bool,
    use_silu: bool,
    norm_before_gate: bool,
    rms_norm: bool,
) -> str:
    """Zero-barrier-in-loop, register-resident ``FP32 D=128 NG=1`` persistent backward PTX.

    Holds ``w0..w3`` and ``dw0..dw3`` 100% in registers across all ``b_cnt`` rows
    (zero SMEM inside loop!), then folds 4 warps into ``DWPartials[bx, :]`` once
    at epilogue using 2 KiB SMEM + 1 single ``bar.sync 0``.

    Operands:
        ``$0`` (l): ``x_base_ptr`` = ``&X[0, lane*4]``
        ``$1`` (l): ``g_base_ptr`` = ``&Gate[0, lane*4]``
        ``$2`` (l): ``dy_base_ptr`` = ``&DY[0, lane*4]``
        ``$3`` (l): ``dx_base_ptr`` = ``&DX[0, lane*4]``
        ``$4`` (l): ``dg_base_ptr`` = ``&DGate[0, lane*4]``
        ``$5`` (l): ``w_ptr`` = ``&Weight[lane*4]``
        ``$6`` (l): ``rstd_base_ptr`` = ``&Rstd[0, 0]``
        ``$7`` (l): ``mean_base_ptr`` = ``&Mean[0, 0]``
        ``$8`` (l): ``dw_out_ptr`` = ``&DWPartials[bx, lane*4]``
        ``$9`` (r): ``s_dw_warp_ptr`` = ``&sDW[warp_id, lane_id, 0]``
        ``$10`` (r): ``s_dw_base_lane`` = ``&sDW[0, lane_id, 0]``
        ``$11`` (r): ``r_start`` = ``b_start * 4 + warp_id``
        ``$12`` (r): ``b_cnt`` = uniform block count for this CTA
        ``$13`` (r): ``n_rows``
        ``$14`` (r): ``warp_id``
    """
    gate_before = has_gate and (not norm_before_gate)
    gate_after = has_gate and norm_before_gate
    fast_sig = g_kind in (1, 2)
    g_row_bytes = 512 if g_kind == 0 else 256
    dy_row_bytes = 512 if dy_kind == 0 else 256
    uid = f"b{g_kind}_{w_kind}_{dy_kind}_{int(has_gate)}{int(use_silu)}{int(norm_before_gate)}{int(rms_norm)}"

    lines = [
        "{",
        "  .reg .u64 px, pg, pdy, pdx, pdg, pr, r64;",
        "  .reg .s32 r_cur, step;",
        "  .reg .b32 _p0, _p1, _sa, _sb, _t0, _t1;",
        "  .reg .f32 w0, w1, w2, w3, dw0, dw1, dw2, dw3;",
        "  .reg .f32 x0, x1, x2, x3, dy0, dy1, dy2, dy3, xh0, xh1, xh2, xh3, dxh0, dxh1, dxh2, dxh3;",
        "  .reg .f32 rstd, mean_v, dot, c1, c0, _sf, f0, sg, oms, ga, gp, du;",
        "  .reg .pred pv, p_loop, pw0;",
    ]
    if has_gate:
        lines.append("  .reg .f32 g0, g1, g2, g3, dg0, dg1, dg2, dg3;")
    if gate_before:
        lines.append("  .reg .f32 ga0, ga1, ga2, ga3, gp0, gp1, gp2, gp3;")
    if w_kind == 2 or dy_kind == 2 or (has_gate and g_kind == 2):
        lines.append("  .reg .b16 _h0, _h1;")

    lines.extend(_load_w4_nc_ptx("$5", "w", w_kind))
    lines.extend(
        [
            "  mov.f32 dw0, 0f00000000;",
            "  mov.f32 dw1, 0f00000000;",
            "  mov.f32 dw2, 0f00000000;",
            "  mov.f32 dw3, 0f00000000;",
            "  mov.s32 r_cur, $11;",
            "  mov.s32 step, 0;",
            f"L_bwd_{uid}:",
            "  setp.lt.s32 p_loop, step, $12;",
            f"  @!p_loop bra L_bepi_{uid};",
            "  setp.lt.s32 pv, r_cur, $13;",
            f"  @!pv bra L_bnext_{uid};",
            "  cvt.u64.s32 r64, r_cur;",
            "  mad.lo.u64 px, r64, 512, $0;",
            f"  mad.lo.u64 pdy, r64, {dy_row_bytes}, $2;",
            "  mad.lo.u64 pdx, r64, 512, $3;",
            "  mad.lo.u64 pr, r64, 4, $6;",
            "  ld.global.nc.f32 rstd, [pr];",
        ]
    )
    if not rms_norm:
        lines.extend(
            [
                "  mad.lo.u64 pr, r64, 4, $7;",
                "  ld.global.nc.f32 mean_v, [pr];",
            ]
        )
    lines.append("  ld.global.cs.v4.f32 {x0, x1, x2, x3}, [px];")
    lines.extend(_load_vec4_f32_or_16_ptx("pdy", "dy", dy_kind))
    if has_gate:
        lines.append(f"  mad.lo.u64 pg, r64, {g_row_bytes}, $1;")
        lines.append(f"  mad.lo.u64 pdg, r64, {g_row_bytes}, $4;")
        lines.extend(_load_vec4_f32_or_16_ptx("pg", "g", g_kind))

    lines.append("  mov.f32 dot, 0f00000000;")
    if not rms_norm:
        lines.append("  mov.f32 c0, 0f00000000;")

    if gate_before:
        for k in range(4):
            lines.extend(_sigmoid_ptx("sg", f"g{k}", "f0", fast=fast_sig))
            lines.append("  sub.rn.f32 oms, 0f3F800000, sg;")
            if use_silu:
                lines.extend(
                    [
                        f"  mul.rn.f32 ga{k}, g{k}, sg;",
                        f"  fma.rn.f32 gp{k}, g{k}, oms, 0f3F800000;",
                        f"  mul.rn.f32 gp{k}, sg, gp{k};",
                    ]
                )
            else:
                lines.extend(
                    [
                        f"  mov.f32 ga{k}, sg;",
                        f"  mul.rn.f32 gp{k}, sg, oms;",
                    ]
                )
            lines.append(f"  mul.rn.f32 f0, x{k}, ga{k};")
            if not rms_norm:
                lines.append("  sub.rn.f32 f0, f0, mean_v;")
            lines.extend(
                [
                    f"  mul.rn.f32 xh{k}, f0, rstd;",
                    f"  fma.rn.f32 dw{k}, dy{k}, xh{k}, dw{k};",
                    f"  mul.rn.f32 dxh{k}, dy{k}, w{k};",
                    f"  fma.rn.f32 dot, dxh{k}, xh{k}, dot;",
                ]
            )
            if not rms_norm:
                lines.append(f"  add.rn.f32 c0, c0, dxh{k};")
    else:
        for k in range(4):
            if not rms_norm:
                lines.append(f"  sub.rn.f32 f0, x{k}, mean_v;")
                lines.append(f"  mul.rn.f32 xh{k}, f0, rstd;")
            else:
                lines.append(f"  mul.rn.f32 xh{k}, x{k}, rstd;")
            if gate_after:
                lines.extend(_sigmoid_ptx("sg", f"g{k}", "f0", fast=fast_sig))
                lines.append("  sub.rn.f32 oms, 0f3F800000, sg;")
                if use_silu:
                    lines.extend(
                        [
                            f"  mul.rn.f32 ga, g{k}, sg;",
                            f"  fma.rn.f32 gp, g{k}, oms, 0f3F800000;",
                            "  mul.rn.f32 gp, sg, gp;",
                        ]
                    )
                else:
                    lines.extend(
                        [
                            "  mov.f32 ga, sg;",
                            "  mul.rn.f32 gp, sg, oms;",
                        ]
                    )
                lines.extend(
                    [
                        f"  mul.rn.f32 f0, w{k}, xh{k};",
                        f"  mul.rn.f32 f0, dy{k}, f0;",
                        f"  mul.rn.f32 dg{k}, f0, gp;",
                        f"  mul.rn.f32 dy{k}, dy{k}, ga;",
                    ]
                )
            lines.extend(
                [
                    f"  fma.rn.f32 dw{k}, dy{k}, xh{k}, dw{k};",
                    f"  mul.rn.f32 dxh{k}, dy{k}, w{k};",
                    f"  fma.rn.f32 dot, dxh{k}, xh{k}, dot;",
                ]
            )
            if not rms_norm:
                lines.append(f"  add.rn.f32 c0, c0, dxh{k};")
        if gate_after:
            lines.extend(_store_vec4_f32_or_16_ptx("pdg", "dg", g_kind))

    lines.extend(_shfl_reduce_sum_ptx("dot", width=32))
    lines.append(f"  mul.rn.f32 c1, dot, {_INV_128_HEX};")
    if not rms_norm:
        lines.extend(_shfl_reduce_sum_ptx("c0", width=32))
        lines.append(f"  mul.rn.f32 c0, c0, {_INV_128_HEX};")

    for k in range(4):
        lines.append(f"  neg.f32 f0, xh{k};")
        lines.append(f"  fma.rn.f32 du, f0, c1, dxh{k};")
        if not rms_norm:
            lines.append("  sub.rn.f32 du, du, c0;")
        lines.append("  mul.rn.f32 du, du, rstd;")
        if gate_before:
            lines.extend(
                [
                    f"  mul.rn.f32 f0, du, x{k};",
                    f"  mul.rn.f32 dg{k}, f0, gp{k};",
                    f"  mul.rn.f32 x{k}, du, ga{k};",
                ]
            )
        else:
            lines.append(f"  mov.f32 x{k}, du;")

    lines.append("  st.global.cs.v4.f32 [pdx], {x0, x1, x2, x3};")
    if gate_before:
        lines.extend(_store_vec4_f32_or_16_ptx("pdg", "dg", g_kind))

    lines.extend(
        [
            f"L_bnext_{uid}:",
            "  add.s32 r_cur, r_cur, 4;",
            "  add.s32 step, step, 1;",
            f"  bra L_bwd_{uid};",
            f"L_bepi_{uid}:",
            "  st.shared::cta.v4.f32 [$9], {dw0, dw1, dw2, dw3};",
            "  bar.sync 0;",
            "  setp.eq.s32 pw0, $14, 0;",
            f"  @!pw0 bra L_bdone_{uid};",
            "  ld.shared::cta.v4.f32 {x0, x1, x2, x3}, [$10 + 512];",
            "  add.rn.f32 dw0, dw0, x0; add.rn.f32 dw1, dw1, x1; add.rn.f32 dw2, dw2, x2; add.rn.f32 dw3, dw3, x3;",
            "  ld.shared::cta.v4.f32 {x0, x1, x2, x3}, [$10 + 1024];",
            "  add.rn.f32 dw0, dw0, x0; add.rn.f32 dw1, dw1, x1; add.rn.f32 dw2, dw2, x2; add.rn.f32 dw3, dw3, x3;",
            "  ld.shared::cta.v4.f32 {x0, x1, x2, x3}, [$10 + 1536];",
            "  add.rn.f32 dw0, dw0, x0; add.rn.f32 dw1, dw1, x1; add.rn.f32 dw2, dw2, x2; add.rn.f32 dw3, dw3, x3;",
            "  st.global.v4.f32 [$8], {dw0, dw1, dw2, dw3};",
            f"L_bdone_{uid}:",
            "}",
        ]
    )
    return "\n".join(lines)


if _HAS_CUTLASS_SM100:
    _F32_OP_CACHE = {}

    def _get_f32_fwd_op(g_kind, w_kind, has_gate, use_silu, norm_before_gate, rms_norm, save_stats, eps_hex, rpw):
        key = ("f32_128_fwd", g_kind, w_kind, has_gate, use_silu, norm_before_gate, rms_norm, save_stats, eps_hex, rpw)
        op = _F32_OP_CACHE.get(key)
        if op is not None:
            return op
        ptx = _build_f32_warp128_fwd_ptx(
            g_kind=g_kind,
            w_kind=w_kind,
            has_gate=has_gate,
            use_silu=use_silu,
            norm_before_gate=norm_before_gate,
            rms_norm=rms_norm,
            save_stats=save_stats,
            eps_hex=eps_hex,
            rows_per_warp=rpw,
        )

        @_dsl_user_op
        def _op(
            x_base: _cutlass.Int64,
            g_base: _cutlass.Int64,
            o_base: _cutlass.Int64,
            w_ptr: _cutlass.Int64,
            rstd_base: _cutlass.Int64,
            mean_base: _cutlass.Int64,
            r_start: _cutlass.Int32,
            n_rows: _cutlass.Int32,
            lane_id: _cutlass.Int32,
            *,
            loc=None,
            ip=None,
        ):
            _mlir_llvm.inline_asm(
                None,
                [
                    x_base.ir_value(loc=loc, ip=ip),
                    g_base.ir_value(loc=loc, ip=ip),
                    o_base.ir_value(loc=loc, ip=ip),
                    w_ptr.ir_value(loc=loc, ip=ip),
                    rstd_base.ir_value(loc=loc, ip=ip),
                    mean_base.ir_value(loc=loc, ip=ip),
                    r_start.ir_value(loc=loc, ip=ip),
                    n_rows.ir_value(loc=loc, ip=ip),
                    lane_id.ir_value(loc=loc, ip=ip),
                ],
                ptx,
                "l,l,l,l,l,l,r,r,r,~{memory}",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )

        _F32_OP_CACHE[key] = _op
        return _op

    def _get_f32_bwd_op(g_kind, w_kind, dy_kind, has_gate, use_silu, norm_before_gate, rms_norm):
        key = ("f32_128_bwd", g_kind, w_kind, dy_kind, has_gate, use_silu, norm_before_gate, rms_norm)
        op = _F32_OP_CACHE.get(key)
        if op is not None:
            return op
        ptx = _build_f32_warp128_bwd_ptx(
            g_kind=g_kind,
            w_kind=w_kind,
            dy_kind=dy_kind,
            has_gate=has_gate,
            use_silu=use_silu,
            norm_before_gate=norm_before_gate,
            rms_norm=rms_norm,
        )

        @_dsl_user_op
        def _op(
            x_base: _cutlass.Int64,
            g_base: _cutlass.Int64,
            dy_base: _cutlass.Int64,
            dx_base: _cutlass.Int64,
            dg_base: _cutlass.Int64,
            w_ptr: _cutlass.Int64,
            rstd_base: _cutlass.Int64,
            mean_base: _cutlass.Int64,
            dw_out_ptr: _cutlass.Int64,
            s_dw_warp: _cutlass.Uint32,
            s_dw_lane0: _cutlass.Uint32,
            r_start: _cutlass.Int32,
            b_cnt: _cutlass.Int32,
            n_rows: _cutlass.Int32,
            warp_id: _cutlass.Int32,
            *,
            loc=None,
            ip=None,
        ):
            _mlir_llvm.inline_asm(
                None,
                [
                    x_base.ir_value(loc=loc, ip=ip),
                    g_base.ir_value(loc=loc, ip=ip),
                    dy_base.ir_value(loc=loc, ip=ip),
                    dx_base.ir_value(loc=loc, ip=ip),
                    dg_base.ir_value(loc=loc, ip=ip),
                    w_ptr.ir_value(loc=loc, ip=ip),
                    rstd_base.ir_value(loc=loc, ip=ip),
                    mean_base.ir_value(loc=loc, ip=ip),
                    dw_out_ptr.ir_value(loc=loc, ip=ip),
                    s_dw_warp.ir_value(loc=loc, ip=ip),
                    s_dw_lane0.ir_value(loc=loc, ip=ip),
                    r_start.ir_value(loc=loc, ip=ip),
                    b_cnt.ir_value(loc=loc, ip=ip),
                    n_rows.ir_value(loc=loc, ip=ip),
                    warp_id.ir_value(loc=loc, ip=ip),
                ],
                ptx,
                "l,l,l,l,l,l,l,l,l,r,r,r,r,r,r,~{memory}",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )

        _F32_OP_CACHE[key] = _op
        return _op

    class CuteRmsNormGatedF32Warp128FwdKernel:
        """0-barrier, 0-SMEM, 4-warp/CTA ``FP32 D=128 NG=1`` ``RMSNormGated`` forward kernel."""

        def __init__(
            self,
            *,
            has_gate: bool,
            use_silu: bool,
            norm_before_gate: bool,
            rms_norm: bool,
            save_stats: bool,
            eps: float,
            g_dtype_kind: int,
            w_dtype_kind: int,
        ):
            self.has_gate = bool(has_gate)
            self.use_silu = bool(use_silu)
            self.norm_before_gate = bool(norm_before_gate)
            self.rms_norm = bool(rms_norm)
            self.save_stats = bool(save_stats)
            self.save_mean = self.save_stats and (not self.rms_norm)
            self.eps_hex = _f32_hex(float(eps))
            self.g_kind = int(g_dtype_kind)
            self.w_kind = int(w_dtype_kind)
            self.g_elem_bytes = 4 if self.g_kind == 0 else 2
            self.w_elem_bytes = 4 if self.w_kind == 0 else 2
            self.rows_per_warp = 4
            self.rows_per_cta = 4 * self.rows_per_warp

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

            warp_id = tidx >> _cutlass.Int32(5)
            lane_id = tidx & _cutlass.Int32(31)
            lane_i64 = _cutlass.Int64(lane_id)

            x_base = _cutlass.Int64(mX.iterator.toint()) + (lane_i64 << _cutlass.Int64(4))
            g_base = _cutlass.Int64(mGate.iterator.toint()) + lane_i64 * _cutlass.Int64(4 * self.g_elem_bytes)
            o_base = _cutlass.Int64(mOut.iterator.toint()) + (lane_i64 << _cutlass.Int64(4))
            w_ptr = _cutlass.Int64(mWeight.iterator.toint()) + lane_i64 * _cutlass.Int64(4 * self.w_elem_bytes)
            rstd_base = _cutlass.Int64(mRstd.iterator.toint())
            mean_base = _cutlass.Int64(mMean.iterator.toint())
            r_start = bidx * _cutlass.Int32(self.rows_per_cta) + warp_id

            fwd_op = _get_f32_fwd_op(
                self.g_kind,
                self.w_kind,
                self.has_gate,
                self.use_silu,
                self.norm_before_gate,
                self.rms_norm,
                self.save_stats,
                self.eps_hex,
                self.rows_per_warp,
            )
            fwd_op(x_base, g_base, o_base, w_ptr, rstd_base, mean_base, r_start, n_rows, lane_id)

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
            grid_x = (n_rows + rpc - _cutlass.Int32(1)) // rpc
            self.kernel(mX, mGate, mWeight, mOut, mRstd, mMean).launch(
                grid=(grid_x, 1, 1),
                block=(128, 1, 1),
                stream=stream,
            )

    class CuteRmsNormGatedF32Warp128BwdKernel:
        """0-barrier-in-loop, register-resident ``FP32 D=128 NG=1`` ``RMSNormGated`` Stage-1 bwd kernel."""

        def __init__(
            self,
            *,
            has_gate: bool,
            use_silu: bool,
            norm_before_gate: bool,
            rms_norm: bool,
            g_dtype_kind: int,
            w_dtype_kind: int,
            dy_dtype_kind: int,
        ):
            self.has_gate = bool(has_gate)
            self.use_silu = bool(use_silu)
            self.norm_before_gate = bool(norm_before_gate)
            self.rms_norm = bool(rms_norm)
            self.g_kind = int(g_dtype_kind)
            self.w_kind = int(w_dtype_kind)
            self.dy_kind = int(dy_dtype_kind)
            self.g_elem_bytes = 4 if self.g_kind == 0 else 2
            self.w_elem_bytes = 4 if self.w_kind == 0 else 2
            self.dy_elem_bytes = 4 if self.dy_kind == 0 else 2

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

            warp_id = tidx >> _cutlass.Int32(5)
            lane_id = tidx & _cutlass.Int32(31)
            lane_i64 = _cutlass.Int64(lane_id)

            smem = _cu_utils.SmemAllocator()
            sDW = smem.allocate_tensor(_cutlass.Float32, _cute.make_layout((4 * 32 * 4,)), byte_alignment=128)
            sDW_base = _cutlass.Uint32(sDW.iterator.toint())
            sDW_lane0 = sDW_base + _cutlass.Uint32(lane_id << _cutlass.Int32(4))
            sDW_warp = sDW_lane0 + _cutlass.Uint32(warp_id << _cutlass.Int32(9))

            n_blks = (n_rows + _cutlass.Int32(3)) >> _cutlass.Int32(2)
            base_b = n_blks // pb_i32
            rem_b = n_blks - base_b * pb_i32
            bx_min_rem = rem_b
            b_extra = _cutlass.Int32(0)
            if bidx < rem_b:
                bx_min_rem = bidx
                b_extra = _cutlass.Int32(1)
            b_start = bidx * base_b + bx_min_rem
            b_cnt = base_b + b_extra
            r_start = (b_start << _cutlass.Int32(2)) + warp_id

            x_base = _cutlass.Int64(mX.iterator.toint()) + (lane_i64 << _cutlass.Int64(4))
            g_base = _cutlass.Int64(mGate.iterator.toint()) + lane_i64 * _cutlass.Int64(4 * self.g_elem_bytes)
            dy_base = _cutlass.Int64(mDY.iterator.toint()) + lane_i64 * _cutlass.Int64(4 * self.dy_elem_bytes)
            dx_base = _cutlass.Int64(mDX.iterator.toint()) + (lane_i64 << _cutlass.Int64(4))
            dg_base = _cutlass.Int64(mDGate.iterator.toint()) + lane_i64 * _cutlass.Int64(4 * self.g_elem_bytes)
            w_ptr = _cutlass.Int64(mWeight.iterator.toint()) + lane_i64 * _cutlass.Int64(4 * self.w_elem_bytes)
            rstd_base = _cutlass.Int64(mRstd.iterator.toint())
            mean_base = _cutlass.Int64(mMean.iterator.toint())
            dw_out_ptr = (
                _cutlass.Int64(mDWPartials.iterator.toint())
                + _cutlass.Int64(bidx) * _cutlass.Int64(512)
                + (lane_i64 << _cutlass.Int64(4))
            )

            bwd_op = _get_f32_bwd_op(
                self.g_kind,
                self.w_kind,
                self.dy_kind,
                self.has_gate,
                self.use_silu,
                self.norm_before_gate,
                self.rms_norm,
            )
            bwd_op(
                x_base,
                g_base,
                dy_base,
                dx_base,
                dg_base,
                w_ptr,
                rstd_base,
                mean_base,
                dw_out_ptr,
                sDW_warp,
                sDW_lane0,
                r_start,
                b_cnt,
                n_rows,
                warp_id,
            )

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
            self.kernel(mX, mGate, mWeight, mDY, mRstd, mMean, mDX, mDGate, mDWPartials).launch(
                grid=(pb, 1, 1),
                block=(128, 1, 1),
                stream=stream,
            )

else:  # pragma: no cover

    class CuteRmsNormGatedF32Warp128FwdKernel:
        def __init__(self, *args, **kwargs):
            _require_cutlass_sm100()

    class CuteRmsNormGatedF32Warp128BwdKernel:
        def __init__(self, *args, **kwargs):
            _require_cutlass_sm100()


def get_cute_rms_norm_gated_f32_128_fwd_ffi(
    *,
    num_rows: int,
    has_gate: bool,
    eps: float,
    activation: str,
    norm_before_gate: bool,
    rms_norm: bool,
    gate_dtype,
    w_dtype,
    save_stats: bool,
):
    """Return cached symbolic-``N`` CuTe SM100 ``FP32 D=128 NG=1`` ``RMSNormGated`` forward FFI."""
    _require_cutlass_sm100()
    n = int(num_rows)
    g_dt = jnp.dtype(gate_dtype)
    w_dt = jnp.dtype(w_dtype)
    gk, wk = _dtype_kind(g_dt), _dtype_kind(w_dt)
    use_silu = str(activation) == "silu"
    save_mean = bool(save_stats) and (not bool(rms_norm))
    kernel_obj = CuteRmsNormGatedF32Warp128FwdKernel(
        has_gate=bool(has_gate),
        use_silu=use_silu,
        norm_before_gate=bool(norm_before_gate),
        rms_norm=bool(rms_norm),
        save_stats=bool(save_stats),
        eps=float(eps),
        g_dtype_kind=gk,
        w_dtype_kind=wk,
    )
    in_specs = (
        jax.ShapeDtypeStruct((n, 128), jnp.float32),
        jax.ShapeDtypeStruct((n, 128) if has_gate else (1, 1), g_dt),
        jax.ShapeDtypeStruct((128,), w_dt),
    )
    out_specs = (
        jax.ShapeDtypeStruct((n, 128), jnp.float32),
        jax.ShapeDtypeStruct((n, 1) if save_stats else (1, 1), jnp.float32),
        jax.ShapeDtypeStruct((n, 1) if save_mean else (1, 1), jnp.float32),
    )
    tag = (
        f"rmsg_f32_128_fwd_hg{int(has_gate)}_si{int(use_silu)}_nbg{int(norm_before_gate)}_"
        f"rm{int(rms_norm)}_ss{int(save_stats)}_e{_f32_hex(eps)}_k{gk}{wk}"
    )
    return _build_cute_rms_ffi_call(
        kernel_obj,
        in_specs=in_specs,
        out_specs=out_specs,
        in_sym_tags=("N", "N" if has_gate else None, None),
        out_sym_tags=("N", "N" if save_stats else None, "N" if save_mean else None),
        tag=tag,
    )


def get_cute_rms_norm_gated_f32_128_bwd_ffi(
    *,
    num_rows: int,
    num_blocks: int,
    has_gate: bool,
    activation: str,
    norm_before_gate: bool,
    rms_norm: bool,
    gate_dtype,
    w_dtype,
    dy_dtype,
):
    """Return cached symbolic-``(N, PB)`` CuTe SM100 ``FP32 D=128 NG=1`` ``RMSNormGated`` bwd FFI."""
    _require_cutlass_sm100()
    n = int(num_rows)
    pb = int(num_blocks)
    g_dt = jnp.dtype(gate_dtype)
    w_dt = jnp.dtype(w_dtype)
    dy_dt = jnp.dtype(dy_dtype)
    gk, wk, dyk = _dtype_kind(g_dt), _dtype_kind(w_dt), _dtype_kind(dy_dt)
    use_silu = str(activation) == "silu"
    has_mean = not bool(rms_norm)
    kernel_obj = CuteRmsNormGatedF32Warp128BwdKernel(
        has_gate=bool(has_gate),
        use_silu=use_silu,
        norm_before_gate=bool(norm_before_gate),
        rms_norm=bool(rms_norm),
        g_dtype_kind=gk,
        w_dtype_kind=wk,
        dy_dtype_kind=dyk,
    )
    in_specs = (
        jax.ShapeDtypeStruct((n, 128), jnp.float32),
        jax.ShapeDtypeStruct((n, 128) if has_gate else (1, 1), g_dt),
        jax.ShapeDtypeStruct((128,), w_dt),
        jax.ShapeDtypeStruct((n, 128), dy_dt),
        jax.ShapeDtypeStruct((n, 1), jnp.float32),
        jax.ShapeDtypeStruct((n, 1) if has_mean else (1, 1), jnp.float32),
    )
    out_specs = (
        jax.ShapeDtypeStruct((n, 128), jnp.float32),
        jax.ShapeDtypeStruct((n, 128) if has_gate else (1, 1), g_dt),
        jax.ShapeDtypeStruct((pb, 128), jnp.float32),
    )
    tag = (
        f"rmsg_f32_128_bwd_hg{int(has_gate)}_si{int(use_silu)}_nbg{int(norm_before_gate)}_"
        f"rm{int(rms_norm)}_k{gk}{wk}{dyk}"
    )
    return _build_cute_rms_ffi_call(
        kernel_obj,
        in_specs=in_specs,
        out_specs=out_specs,
        in_sym_tags=("N", "N" if has_gate else None, None, "N", "N", "N" if has_mean else None),
        out_sym_tags=("N", "N" if has_gate else None, "PB"),
        tag=tag,
    )
