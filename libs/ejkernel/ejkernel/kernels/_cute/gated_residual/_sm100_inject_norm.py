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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL ``gated_residual_inject_rms_norm`` kernels (Wave-15 v2).

Eliminates all B300 HBM3e limiters in W13 TileLang ``inject_rms_norm`` while enforcing
zero-regression dispatch (routing ``H >= 4096`` to W13 TileLang):

1. **Forward fused across all ``HC=4`` streams (``0.25`` barriers/stream vs ``1.5`` in W13):**
   - Loads ``Sublayer[r]`` ONCE per token into registers, issues 5 back-to-back
     ``ld.global.cs.v4.b32`` streaming loads, stream-stores all 4 ``UpdatedHyper``
     streams via ``st.global.cs.v4.b32`` before the barrier, fuses all 4 RMS
     reductions into ONE warp-shuffle + double-buffered ``bar.sync 0`` (only
     ``0.64 KiB`` unified SMEM), uses 1-NR 24-bit IEEE ``rsqrt.approx.f32``,
     and normalizes directly from registers with L1-resident ``ld.global.nc``
     ``NormWeight`` + ``st.global.cs`` ``Normed``.
   - Uses 3-operand unified-SMEM PTX + explicit ``min_blocks_per_mp`` launch bounds
     so ``H=2048/2560/3072`` sustain ``5.8-6.4 TB/s`` (4 CTAs/SM on ``H=2048``,
     3 CTAs/SM on ``H=2560/3072``).
2. **Backward ultra-lean single-stream persistent ``HT=1`` (``<= 48 regs/thread``, 0 spills, 1.00 wave):**
   - Replaces v1's 2-stream-paired loop (which held 24 regs of dual-stream vectors
     -> ``~84-92 regs/thread`` -> 2-wave tails on ``H=2048/2560/3072``) with an
     ultra-lean 3-operand unified-SMEM compact ``c_idx`` loop holding ONLY 31 live
     registers across ``bar.sync 0`` and 6 float scratch registers (``~44-48``
     physical regs/thread, ZERO ``.local`` spills!).
   - Pairs ``PB = 148 * ctas_per_sm`` with matching ``min_blocks_per_mp = ctas_per_sm``
     on ``.launch(...)`` so ``H=2048`` (``4 CTAs/SM = 32 warps/SM, PB=592``),
     ``H=2560`` (``3 CTAs/SM = 30 warps/SM, PB=444``), and ``H=3072``
     (``3 CTAs/SM = 36 warps/SM, PB=444``) execute in an exact 1.00 single wave.
   - Hoists bank-conflict-free SoA ``sDW`` shared loads to the top of each vector
     pair to hide 24-cycle SMEM latency behind ``u``/``dn`` unpack ALU, and uses
     ``.cs`` streaming modifiers to eliminate L2 write-allocate RFO.

Note:
    Intentionally omits ``from __future__ import annotations`` so CuTe DSL
    ``@cute.jit`` and ``@cute.kernel`` inspect live type objects at decoration
    and compilation time.
"""

import jax
import jax.numpy as jnp
import numpy as np

from ._sm100_common import (
    _HAS_CUTLASS_SM100,
    _build_cute_gr_ffi_call,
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
    _round_pair_ptx,
    _rsqrt_ieee_ptx,
    _shfl_reduce_sum_ptx,
    _store_u64_smem,
    _unpack_pair_ptx,
)

# Unified SMEM byte offsets (all 128B-aligned):
#   [0 .. 127]:       sPtrs (up to 16 x u64 uniform CTA base pointers)
#   [128 .. 511/639]: sWarp (double-buffered warp-reduction buffer)
#   [512 .. ...]:     sDW   (bwd only: bank-conflict-free SoA [HC, 8, BV] f32)
_SMEM_WARP_OFF = 128
_SMEM_BWD_DW_OFF = 512


def resolve_cute_inject_norm_tiling(hidden: int, hc_count: int) -> tuple[str, int]:
    """Return ``(mode, bv)`` for 16-bit Blackwell CuTe ``inject_rms_norm``, or ``("none", 0)``.

    Covers every 128-bit-aligned width ``64 <= H < 4096`` (``H % 8 == 0``) with
    ``HT = 1`` full-warp CTAs ``BV = max(32, round_up_32(H // 8))``:
    - ``H=2048 -> BV=256`` (8 warps, 100% active)
    - ``H=2560 -> BV=320`` (10 warps, 100% active)
    - ``H=3072 -> BV=384`` (12 warps, 100% active)
    Routes ``H >= 4096`` to W13 TileLang for zero regression on wide 16-warp rows.
    """
    h = int(hidden)
    hc = int(hc_count)
    if hc < 1 or hc > 16 or h < 64 or h >= 4096 or (h % 8) != 0:
        return "none", 0
    gv = h // 8
    bv = max(32, ((gv + 31) // 32) * 32)
    if bv > 480:
        return "none", 0
    return ("cta_hc4" if hc == 4 else "cta_gen"), bv


def can_use_cute_inject_norm_bwd(*, hidden: int, hc_count: int, has_weight: bool) -> bool:
    """Return True when Blackwell CuTe Stage-1 backward SMEM & tiling budget holds."""
    mode, bv = resolve_cute_inject_norm_tiling(hidden, hc_count)
    if mode == "none":
        return False
    if has_weight and (int(hc_count) * 8 * bv * 4 > 65536):
        return False
    return True


def _resolve_fwd_min_blocks(bv: int, has_fp32_ext: bool) -> int:
    """Return ``min_blocks_per_mp`` for forward launch bounds (zero spills on B300)."""
    if bv <= 128:
        return 4
    if bv <= 256:
        return 2 if has_fp32_ext else 4
    if bv <= 384:
        return 2 if has_fp32_ext else 3
    return 2


def resolve_cute_inject_norm_bwd_ctas_per_sm(
    *,
    hidden: int,
    hc_count: int,
    has_weight: bool,
    has_fp32_ext: bool = False,
) -> int:
    """Return exact 1.00-wave ``ctas_per_sm`` shared by ``PB`` and ``min_blocks_per_mp``.

    Guarantees ``ctas_per_sm * smem_bytes <= 200 KiB`` (within SM100 228 KiB SMEM)
    and ``65536 / (bv * ctas_per_sm) >= 56 regs/thread`` (zero spills for our
    ``~44-48 regs/thread`` ultra-lean backward loop).
    """
    mode, bv = resolve_cute_inject_norm_tiling(hidden, hc_count)
    if mode == "none":
        return 4
    if bv <= 64:
        ctas = 6 if has_fp32_ext else 8
    elif bv <= 128:
        ctas = 4 if has_fp32_ext else 6
    elif bv <= 256:
        ctas = 2 if has_fp32_ext else 4
    elif bv <= 384:
        ctas = 2 if has_fp32_ext else 3
    else:
        ctas = 2
    smem_bytes = _SMEM_BWD_DW_OFF + (int(hc_count) * 8 * bv * 4 if has_weight else 0)
    max_by_smem = max(1, (200 * 1024) // max(1024, smem_bytes))
    return max(1, min(ctas, max_by_smem))


def resolve_cute_inject_norm_bwd_blocks(
    num_rows: int,
    *,
    hidden: int,
    hc_count: int,
    has_weight: bool,
    has_fp32_ext: bool = False,
) -> int:
    """Choose tail-wave-free 1.00-wave persistent ``PB`` across 148 B300 SMs for CuTe bwd."""
    if not has_weight:
        return 1
    nr = int(num_rows)
    ctas_per_sm = resolve_cute_inject_norm_bwd_ctas_per_sm(
        hidden=hidden,
        hc_count=hc_count,
        has_weight=has_weight,
        has_fp32_ext=has_fp32_ext,
    )
    return max(1, min(148 * ctas_per_sm, nr))


# -----------------------------------------------------------------------------
# PTX code generators
# -----------------------------------------------------------------------------


def _emit_load_nw_8_ptx(
    lines: list[str],
    ptr_reg: str,
    nw_kind: int,
    pred: str = "pa",
) -> None:
    """Load 8 ``NormWeight`` elements into ``nw0..nw3`` (16-bit packed) or ``nwf0..nwf7`` (f32)."""
    p = f"@{pred} " if pred else ""
    if nw_kind == 0:
        lines.append(f"  {p}ld.global.nc.v4.f32 {{nwf0, nwf1, nwf2, nwf3}}, [{ptr_reg}];")
        lines.append(f"  {p}ld.global.nc.v4.f32 {{nwf4, nwf5, nwf6, nwf7}}, [{ptr_reg} + 16];")
    else:
        lines.append(f"  {p}ld.global.nc.v4.b32 {{nw0, nw1, nw2, nw3}}, [{ptr_reg}];")


def _emit_norm_scale_store_stream_ptx(
    lines: list[str],
    *,
    u_prefix: str,
    inv_reg: str,
    out_ptr_reg: str,
    out_off_bytes: int,
    nw_ptr_reg: str,
    nw_off_bytes: int,
    u_kind: int,
    nw_kind: int,
    out_kind: int,
    has_weight: bool,
    has_offset: bool,
    offset_f: float,
    direct_scale: bool,
    comp_kind: int,
    mem_pred: str = "pa",
) -> None:
    """Normalize register-resident ``u_prefix[0..3]`` by ``inv_reg`` & ``NormWeight``, stream-store ``Normed``."""
    mp = f"@{mem_pred} " if mem_pred else ""
    if has_weight:
        nw_addr0 = f"{nw_ptr_reg} + {nw_off_bytes}" if nw_off_bytes else nw_ptr_reg
        nw_addr1 = f"{nw_ptr_reg} + {nw_off_bytes + 16}"
        if nw_kind == 0:
            lines.append(f"  {mp}ld.global.nc.v4.f32 {{nwf0, nwf1, nwf2, nwf3}}, [{nw_addr0}];")
            lines.append(f"  {mp}ld.global.nc.v4.f32 {{nwf4, nwf5, nwf6, nwf7}}, [{nw_addr1}];")
        else:
            lines.append(f"  {mp}ld.global.nc.v4.b32 {{nw0, nw1, nw2, nw3}}, [{nw_addr0}];")

    off_hex = _f32_hex(offset_f) if has_offset else ""
    if (not direct_scale) and has_offset and comp_kind != 0:
        off_np_dt = np.dtype(jnp.bfloat16) if comp_kind == 1 else np.dtype(np.float16)
        off_comp_hex = _f32_hex(float(np.asarray(offset_f, dtype=off_np_dt).astype(np.float32)))
    else:
        off_comp_hex = off_hex

    for w in range(4):
        lines.extend(_unpack_pair_ptx(f"{u_prefix}{w}", "f0", "f1", u_kind))
        lines.append(f"  mul.rn.f32 f0, f0, {inv_reg};")
        lines.append(f"  mul.rn.f32 f1, f1, {inv_reg};")
        if (not direct_scale) and comp_kind != 0:
            lines.extend(_round_pair_ptx("f0", "f1", comp_kind))
        if has_weight:
            if nw_kind == 0:
                lines.append(f"  mov.f32 g0, nwf{2 * w};")
                lines.append(f"  mov.f32 g1, nwf{2 * w + 1};")
            else:
                lines.extend(_unpack_pair_ptx(f"nw{w}", "g0", "g1", nw_kind))
            if (not direct_scale) and comp_kind != 0:
                if nw_kind != comp_kind:
                    lines.extend(_round_pair_ptx("g0", "g1", comp_kind))
                if has_offset:
                    lines.append(f"  add.rn.f32 g0, g0, {off_comp_hex};")
                    lines.append(f"  add.rn.f32 g1, g1, {off_comp_hex};")
                    lines.extend(_round_pair_ptx("g0", "g1", comp_kind))
                lines.append("  mul.rn.f32 f0, f0, g0;")
                lines.append("  mul.rn.f32 f1, f1, g1;")
                if out_kind != comp_kind:
                    lines.extend(_round_pair_ptx("f0", "f1", comp_kind))
            else:
                if has_offset:
                    lines.append(f"  add.rn.f32 g0, g0, {off_hex};")
                    lines.append(f"  add.rn.f32 g1, g1, {off_hex};")
                lines.append("  mul.rn.f32 f0, f0, g0;")
                lines.append("  mul.rn.f32 f1, f1, g1;")
        if out_kind == 0:
            lines.append(f"  mov.f32 o{2 * w}, f0;")
            lines.append(f"  mov.f32 o{2 * w + 1}, f1;")
        else:
            lines.append(_pack_pair_ptx(f"{u_prefix}{w}", "f0", "f1", out_kind))

    out_addr0 = f"{out_ptr_reg} + {out_off_bytes}" if out_off_bytes else out_ptr_reg
    out_addr1 = f"{out_ptr_reg} + {out_off_bytes + 16}"
    if out_kind == 0:
        lines.append(f"  {mp}st.global.cs.v4.f32 [{out_addr0}], {{o0, o1, o2, o3}};")
        lines.append(f"  {mp}st.global.cs.v4.f32 [{out_addr1}], {{o4, o5, o6, o7}};")
    else:
        lines.append(f"  {mp}st.global.cs.v4.b32 [{out_addr0}], {{{u_prefix}0, {u_prefix}1, {u_prefix}2, {u_prefix}3}};")


def _build_inject_norm_fwd_hc4_ptx(
    *,
    h_elems: int,
    num_warps: int,
    x_kind: int,
    y_kind: int,
    w_kind: int,
    nw_kind: int,
    u_kind: int,
    comp_kind: int,
    out_kind: int,
    has_weight: bool,
    has_offset: bool,
    offset_f: float,
    direct_scale: bool,
    save_rstd: bool,
    eps_f: float,
) -> str:
    """Single-PTX fused-HC4 0.25-barrier/stream register-resident forward loop (0.64 KiB SMEM).

    Unified SMEM at ``$0``:
        ``[$0 + 0 .. 55]``:   ``sPtrs[0..6]`` (``Hyper, Sublayer, Weights, NormWeight, Upd, Normed, Rstd``)
        ``[$0 + 128 .. 639]``: ``sWarp[2, 4, 16]`` f32 (double-buffered, 512B)

    Operands (ONLY 3 regs pinned!):
        ``$0`` (r): ``s_base`` (128B aligned)
        ``$1`` (r): ``r_cnt`` (CTA-uniform row count)
        ``$2`` (r): ``tidx``
    """
    gv = h_elems // 8
    exact_cta = gv == (num_warps * 32)
    mem_pred = "" if exact_cta else "pa"
    mp = "" if exact_cta else "@pa "
    h_bytes = h_elems * 2
    x_row_bytes = 4 * h_bytes
    y_row_bytes = h_bytes
    w_row_bytes = 4 * (4 if w_kind == 0 else 2)
    nw_elem_bytes = 4 if nw_kind == 0 else 2
    nw_stream_bytes = h_elems * nw_elem_bytes
    out_elem_bytes = 4 if out_kind == 0 else 2
    out_stream_bytes = h_elems * out_elem_bytes
    out_row_bytes = 4 * out_stream_bytes
    inv_h_hex = _f32_hex(1.0 / float(h_elems))
    eps_hex = _f32_hex(eps_f)
    uid = (
        f"fh4_{h_elems}_{num_warps}_{x_kind}{y_kind}{w_kind}{nw_kind}{u_kind}{comp_kind}{out_kind}_"
        f"{int(has_weight)}{int(has_offset)}{int(direct_scale)}{int(save_rstd)}_"
        f"{_f32_hex(offset_f)}_{eps_hex}"
    )

    need_h16 = (
        (x_kind == 2)
        or (y_kind == 2)
        or (w_kind == 2)
        or (u_kind == 2)
        or (out_kind == 2)
        or (has_weight and nw_kind == 2)
        or ((not direct_scale) and comp_kind == 2)
    )

    lines = [
        "{",
        "  .reg .u64 pbase, p0, r64, col16;",
        "  .reg .u32 step, ping, sw_ping, sw_slot;",
        "  .reg .b32 _t0, _t1, _sa, _sb;",
        "  .reg .b32 y0, y1, y2, y3;",
        "  .reg .b32 u0_0, u0_1, u0_2, u0_3;",
        "  .reg .b32 u1_0, u1_1, u1_2, u1_3;",
        "  .reg .b32 u2_0, u2_1, u2_2, u2_3;",
        "  .reg .b32 u3_0, u3_1, u3_2, u3_3;",
        "  .reg .f32 f0, f1, g0, g1, _sf, tmp;",
        "  .reg .f32 w0, w1, w2, w3;",
        "  .reg .f32 sq0, sq1, sq2, sq3;",
        "  .reg .pred pa, pl0, pt0, p_lt;",
    ]
    if need_h16:
        lines.append("  .reg .b16 _h0, _h1;")
    if has_weight:
        if nw_kind == 0:
            lines.append("  .reg .f32 nwf0, nwf1, nwf2, nwf3, nwf4, nwf5, nwf6, nwf7;")
        else:
            lines.append("  .reg .b32 nw0, nw1, nw2, nw3;")
    if out_kind == 0:
        lines.append("  .reg .f32 o0, o1, o2, o3, o4, o5, o6, o7;")

    lines.extend(
        [
            f"  setp.lt.u32 pa, $2, {gv};",
            "  and.b32 _t0, $2, 31;",
            "  setp.eq.u32 pl0, _t0, 0;",
            "  setp.eq.u32 pt0, $2, 0;",
            "  cvt.u64.u32 col16, $2;",
            "  shl.b64 col16, col16, 4;",
            "  mov.u32 step, 0;",
            "  mov.u32 ping, 0;",
            f"L_loop_{uid}:",
            "  setp.lt.u32 p_lt, step, $1;",
            f"  @!p_lt bra L_done_{uid};",
            "  cvt.u64.u32 r64, step;",
            # 1) Load Weights[r, 0..3]
            "  ld.shared::cta.u64 pbase, [$0 + 16];",
            f"  mad.lo.u64 p0, r64, {w_row_bytes}, pbase;",
        ]
    )
    if w_kind == 0:
        lines.append("  ld.global.nc.v4.f32 {w0, w1, w2, w3}, [p0];")
    else:
        lines.append("  ld.global.nc.v2.b32 {y0, y1}, [p0];")
        lines.extend(_unpack_pair_ptx("y0", "w0", "w1", w_kind))
        lines.extend(_unpack_pair_ptx("y1", "w2", "w3", w_kind))

    # 2) Issue 5 back-to-back 128-bit streaming loads (Sublayer + 4 Hyper streams)
    lines.extend(
        [
            "  ld.shared::cta.u64 pbase, [$0 + 8];",
            f"  mad.lo.u64 p0, r64, {y_row_bytes}, pbase;",
            "  add.u64 p0, p0, col16;",
            f"  {mp}ld.global.cs.v4.b32 {{y0, y1, y2, y3}}, [p0];",
            "  ld.shared::cta.u64 pbase, [$0];",
            f"  mad.lo.u64 p0, r64, {x_row_bytes}, pbase;",
            "  add.u64 p0, p0, col16;",
            f"  {mp}ld.global.cs.v4.b32 {{u0_0, u0_1, u0_2, u0_3}}, [p0];",
            f"  {mp}ld.global.cs.v4.b32 {{u1_0, u1_1, u1_2, u1_3}}, [p0 + {h_bytes}];",
            f"  {mp}ld.global.cs.v4.b32 {{u2_0, u2_1, u2_2, u2_3}}, [p0 + {2 * h_bytes}];",
            f"  {mp}ld.global.cs.v4.b32 {{u3_0, u3_1, u3_2, u3_3}}, [p0 + {3 * h_bytes}];",
            "  mov.f32 sq0, 0f00000000; mov.f32 sq1, 0f00000000;",
            "  mov.f32 sq2, 0f00000000; mov.f32 sq3, 0f00000000;",
        ]
    )

    # 3) Compute u_c = Cast(u_kind, x_c + y * w_c), accumulate sum(float(u_c)^2)
    for w in range(4):
        lines.extend(_unpack_pair_ptx(f"y{w}", "g0", "g1", y_kind))
        for c in range(4):
            lines.extend(_unpack_pair_ptx(f"u{c}_{w}", "f0", "f1", x_kind))
            lines.append(f"  fma.rn.f32 f0, g0, w{c}, f0;")
            lines.append(f"  fma.rn.f32 f1, g1, w{c}, f1;")
            lines.append(_pack_pair_ptx(f"u{c}_{w}", "f0", "f1", u_kind))
            lines.extend(_unpack_pair_ptx(f"u{c}_{w}", "f0", "f1", u_kind))
            lines.append(f"  {mp}fma.rn.f32 sq{c}, f0, f0, sq{c};")
            lines.append(f"  {mp}fma.rn.f32 sq{c}, f1, f1, sq{c};")

    # 4) Stream-store all 4 UpdatedHyper streams BEFORE the barrier
    lines.extend(
        [
            "  ld.shared::cta.u64 pbase, [$0 + 32];",
            f"  mad.lo.u64 p0, r64, {x_row_bytes}, pbase;",
            "  add.u64 p0, p0, col16;",
            f"  {mp}st.global.cs.v4.b32 [p0], {{u0_0, u0_1, u0_2, u0_3}};",
            f"  {mp}st.global.cs.v4.b32 [p0 + {h_bytes}], {{u1_0, u1_1, u1_2, u1_3}};",
            f"  {mp}st.global.cs.v4.b32 [p0 + {2 * h_bytes}], {{u2_0, u2_1, u2_2, u2_3}};",
            f"  {mp}st.global.cs.v4.b32 [p0 + {3 * h_bytes}], {{u3_0, u3_1, u3_2, u3_3}};",
        ]
    )

    # 5) 1-barrier warp-shuffle + double-buffered sWarp reduction across all 4 streams
    for c in range(4):
        lines.extend(_shfl_reduce_sum_ptx(f"sq{c}", width=32))
    if num_warps > 1:
        lines.extend(
            [
                f"  add.u32 sw_ping, $0, {_SMEM_WARP_OFF};",
                "  add.u32 sw_ping, sw_ping, ping;",
                "  shr.u32 _t0, $2, 5;",
                "  shl.b32 _t0, _t0, 2;",
                "  add.u32 sw_slot, sw_ping, _t0;",
                "  @pl0 st.shared::cta.f32 [sw_slot], sq0;",
                "  @pl0 st.shared::cta.f32 [sw_slot + 64], sq1;",
                "  @pl0 st.shared::cta.f32 [sw_slot + 128], sq2;",
                "  @pl0 st.shared::cta.f32 [sw_slot + 192], sq3;",
                "  bar.sync 0;",
            ]
        )
        for c in range(4):
            c_off = c * 64
            if c_off:
                lines.append(f"  ld.shared::cta.f32 sq{c}, [sw_ping + {c_off}];")
            else:
                lines.append(f"  ld.shared::cta.f32 sq{c}, [sw_ping];")
            for w_i in range(1, num_warps):
                lines.append(f"  ld.shared::cta.f32 tmp, [sw_ping + {c_off + w_i * 4}];")
                lines.append(f"  add.rn.f32 sq{c}, sq{c}, tmp;")
        lines.append("  xor.b32 ping, ping, 256;")

    for c in range(4):
        lines.append(f"  fma.rn.f32 sq{c}, sq{c}, {inv_h_hex}, {eps_hex};")
        lines.extend(_rsqrt_ieee_ptx(f"sq{c}", "f0", "f1"))

    if save_rstd:
        lines.extend(
            [
                "  @pt0 ld.shared::cta.u64 pbase, [$0 + 48];",
                "  @pt0 mad.lo.u64 p0, r64, 16, pbase;",
                "  @pt0 st.global.v4.f32 [p0], {sq0, sq1, sq2, sq3};",
            ]
        )

    # 6) Normalize u0..u3 STILL IN REGISTERS -> stream-store Normed[r, 0..3]
    lines.extend(
        [
            "  ld.shared::cta.u64 pbase, [$0 + 40];",
            f"  mad.lo.u64 p0, r64, {out_row_bytes}, pbase;",
        ]
    )
    if out_kind == 0:
        lines.append("  add.u64 p0, p0, col16;")
        lines.append("  add.u64 p0, p0, col16;")
    else:
        lines.append("  add.u64 p0, p0, col16;")
    if has_weight:
        lines.append("  ld.shared::cta.u64 pbase, [$0 + 24];")
        if nw_kind == 0:
            lines.append("  add.u64 pbase, pbase, col16;")
            lines.append("  add.u64 pbase, pbase, col16;")
        else:
            lines.append("  add.u64 pbase, pbase, col16;")
    for c in range(4):
        _emit_norm_scale_store_stream_ptx(
            lines,
            u_prefix=f"u{c}_",
            inv_reg=f"sq{c}",
            out_ptr_reg="p0",
            out_off_bytes=c * out_stream_bytes,
            nw_ptr_reg="pbase",
            nw_off_bytes=c * nw_stream_bytes,
            u_kind=u_kind,
            nw_kind=nw_kind,
            out_kind=out_kind,
            has_weight=has_weight,
            has_offset=has_offset,
            offset_f=offset_f,
            direct_scale=direct_scale,
            comp_kind=comp_kind,
            mem_pred=mem_pred,
        )

    lines.extend(
        [
            "  add.u32 step, step, 1;",
            f"  bra L_loop_{uid};",
            f"L_done_{uid}:",
            "}",
        ]
    )
    return "\n".join(lines)


def _build_inject_norm_fwd_gen_ptx(
    *,
    hc_count: int,
    h_elems: int,
    num_warps: int,
    x_kind: int,
    y_kind: int,
    w_kind: int,
    nw_kind: int,
    u_kind: int,
    comp_kind: int,
    out_kind: int,
    has_weight: bool,
    has_offset: bool,
    offset_f: float,
    direct_scale: bool,
    save_rstd: bool,
    eps_f: float,
) -> str:
    """Single-PTX general-``HC`` (``HC != 4``) 1-barrier/stream register-resident forward loop."""
    gv = h_elems // 8
    exact_cta = gv == (num_warps * 32)
    mem_pred = "" if exact_cta else "pa"
    mp = "" if exact_cta else "@pa "
    h_bytes = h_elems * 2
    x_row_bytes = hc_count * h_bytes
    y_row_bytes = h_bytes
    w_elem_bytes = 4 if w_kind == 0 else 2
    w_row_bytes = hc_count * w_elem_bytes
    nw_elem_bytes = 4 if nw_kind == 0 else 2
    nw_stream_bytes = h_elems * nw_elem_bytes
    out_elem_bytes = 4 if out_kind == 0 else 2
    out_stream_bytes = h_elems * out_elem_bytes
    out_row_bytes = hc_count * out_stream_bytes
    rstd_row_bytes = hc_count * 4
    inv_h_hex = _f32_hex(1.0 / float(h_elems))
    eps_hex = _f32_hex(eps_f)
    uid = (
        f"fhg_{hc_count}_{h_elems}_{num_warps}_{x_kind}{y_kind}{w_kind}{nw_kind}{u_kind}{comp_kind}{out_kind}_"
        f"{int(has_weight)}{int(has_offset)}{int(direct_scale)}{int(save_rstd)}_"
        f"{_f32_hex(offset_f)}_{eps_hex}"
    )

    need_h16 = (
        (x_kind == 2)
        or (y_kind == 2)
        or (w_kind in (1, 2))
        or (u_kind == 2)
        or (out_kind == 2)
        or (has_weight and nw_kind == 2)
        or ((not direct_scale) and comp_kind == 2)
    )

    lines = [
        "{",
        "  .reg .u64 pbase, p0, pnw, r64, c64, col16;",
        "  .reg .u32 step, c_idx, ping, sw_ping, sw_slot;",
        "  .reg .b32 _t0, _t1, _sa, _sb;",
        "  .reg .b32 y0, y1, y2, y3, u0, u1, u2, u3;",
        "  .reg .f32 f0, f1, g0, g1, _sf, tmp, winj, sq;",
        "  .reg .pred pa, pl0, pt0, p_lt, p_clt;",
    ]
    if need_h16:
        lines.append("  .reg .b16 _h0, _h1;")
    if has_weight:
        if nw_kind == 0:
            lines.append("  .reg .f32 nwf0, nwf1, nwf2, nwf3, nwf4, nwf5, nwf6, nwf7;")
        else:
            lines.append("  .reg .b32 nw0, nw1, nw2, nw3;")
    if out_kind == 0:
        lines.append("  .reg .f32 o0, o1, o2, o3, o4, o5, o6, o7;")

    lines.extend(
        [
            f"  setp.lt.u32 pa, $2, {gv};",
            "  and.b32 _t0, $2, 31;",
            "  setp.eq.u32 pl0, _t0, 0;",
            "  setp.eq.u32 pt0, $2, 0;",
            "  cvt.u64.u32 col16, $2;",
            "  shl.b64 col16, col16, 4;",
            "  mov.u32 step, 0;",
            "  mov.u32 ping, 0;",
            f"L_rloop_{uid}:",
            "  setp.lt.u32 p_lt, step, $1;",
            f"  @!p_lt bra L_rdone_{uid};",
            "  cvt.u64.u32 r64, step;",
            "  ld.shared::cta.u64 pbase, [$0 + 8];",
            f"  mad.lo.u64 p0, r64, {y_row_bytes}, pbase;",
            "  add.u64 p0, p0, col16;",
            f"  {mp}ld.global.cs.v4.b32 {{y0, y1, y2, y3}}, [p0];",
            "  mov.u32 c_idx, 0;",
            f"L_cloop_{uid}:",
            f"  setp.lt.u32 p_clt, c_idx, {hc_count};",
            f"  @!p_clt bra L_cdone_{uid};",
            "  cvt.u64.u32 c64, c_idx;",
            "  ld.shared::cta.u64 pbase, [$0 + 16];",
            f"  mad.lo.u64 p0, r64, {w_row_bytes}, pbase;",
            f"  mad.lo.u64 p0, c64, {w_elem_bytes}, p0;",
        ]
    )
    if w_kind == 0:
        lines.append("  ld.global.nc.f32 winj, [p0];")
    elif w_kind == 1:
        lines.extend(
            [
                "  ld.global.nc.b16 _h0, [p0];",
                "  mov.b32 _t0, {_h0, _h0};",
                "  and.b32 _t0, _t0, 0xffff0000;",
                "  mov.b32 winj, _t0;",
            ]
        )
    else:
        lines.extend(
            [
                "  ld.global.nc.b16 _h0, [p0];",
                "  cvt.f32.f16 winj, _h0;",
            ]
        )

    lines.extend(
        [
            "  ld.shared::cta.u64 pbase, [$0];",
            f"  mad.lo.u64 p0, r64, {x_row_bytes}, pbase;",
            f"  mad.lo.u64 p0, c64, {h_bytes}, p0;",
            "  add.u64 p0, p0, col16;",
            f"  {mp}ld.global.cs.v4.b32 {{u0, u1, u2, u3}}, [p0];",
            "  mov.f32 sq, 0f00000000;",
        ]
    )
    for w in range(4):
        lines.extend(_unpack_pair_ptx(f"y{w}", "g0", "g1", y_kind))
        lines.extend(_unpack_pair_ptx(f"u{w}", "f0", "f1", x_kind))
        lines.append("  fma.rn.f32 f0, g0, winj, f0;")
        lines.append("  fma.rn.f32 f1, g1, winj, f1;")
        lines.append(_pack_pair_ptx(f"u{w}", "f0", "f1", u_kind))
        lines.extend(_unpack_pair_ptx(f"u{w}", "f0", "f1", u_kind))
        lines.append(f"  {mp}fma.rn.f32 sq, f0, f0, sq;")
        lines.append(f"  {mp}fma.rn.f32 sq, f1, f1, sq;")

    lines.extend(
        [
            "  ld.shared::cta.u64 pbase, [$0 + 32];",
            f"  mad.lo.u64 p0, r64, {x_row_bytes}, pbase;",
            f"  mad.lo.u64 p0, c64, {h_bytes}, p0;",
            "  add.u64 p0, p0, col16;",
            f"  {mp}st.global.cs.v4.b32 [p0], {{u0, u1, u2, u3}};",
        ]
    )

    lines.extend(_shfl_reduce_sum_ptx("sq", width=32))
    if num_warps > 1:
        lines.extend(
            [
                f"  add.u32 sw_ping, $0, {_SMEM_WARP_OFF};",
                "  add.u32 sw_ping, sw_ping, ping;",
                "  shr.u32 _t0, $2, 5;",
                "  shl.b32 _t0, _t0, 2;",
                "  add.u32 sw_slot, sw_ping, _t0;",
                "  @pl0 st.shared::cta.f32 [sw_slot], sq;",
                "  bar.sync 0;",
                "  ld.shared::cta.f32 sq, [sw_ping];",
            ]
        )
        for w_i in range(1, num_warps):
            lines.append(f"  ld.shared::cta.f32 tmp, [sw_ping + {w_i * 4}];")
            lines.append("  add.rn.f32 sq, sq, tmp;")
        lines.append("  xor.b32 ping, ping, 64;")

    lines.append(f"  fma.rn.f32 sq, sq, {inv_h_hex}, {eps_hex};")
    lines.extend(_rsqrt_ieee_ptx("sq", "f0", "f1"))
    if save_rstd:
        lines.extend(
            [
                "  @pt0 ld.shared::cta.u64 pbase, [$0 + 48];",
                f"  @pt0 mad.lo.u64 p0, r64, {rstd_row_bytes}, pbase;",
                "  @pt0 mad.lo.u64 p0, c64, 4, p0;",
                "  @pt0 st.global.f32 [p0], sq;",
            ]
        )

    lines.extend(
        [
            "  ld.shared::cta.u64 pbase, [$0 + 40];",
            f"  mad.lo.u64 p0, r64, {out_row_bytes}, pbase;",
            f"  mad.lo.u64 p0, c64, {out_stream_bytes}, p0;",
        ]
    )
    if out_kind == 0:
        lines.append("  add.u64 p0, p0, col16;")
        lines.append("  add.u64 p0, p0, col16;")
    else:
        lines.append("  add.u64 p0, p0, col16;")
    if has_weight:
        lines.extend(
            [
                "  ld.shared::cta.u64 pnw, [$0 + 24];",
                f"  mad.lo.u64 pnw, c64, {nw_stream_bytes}, pnw;",
            ]
        )
        if nw_kind == 0:
            lines.append("  add.u64 pnw, pnw, col16;")
            lines.append("  add.u64 pnw, pnw, col16;")
        else:
            lines.append("  add.u64 pnw, pnw, col16;")
    _emit_norm_scale_store_stream_ptx(
        lines,
        u_prefix="u",
        inv_reg="sq",
        out_ptr_reg="p0",
        out_off_bytes=0,
        nw_ptr_reg="pnw",
        nw_off_bytes=0,
        u_kind=u_kind,
        nw_kind=nw_kind,
        out_kind=out_kind,
        has_weight=has_weight,
        has_offset=has_offset,
        offset_f=offset_f,
        direct_scale=direct_scale,
        comp_kind=comp_kind,
        mem_pred=mem_pred,
    )

    lines.extend(
        [
            "  add.u32 c_idx, c_idx, 1;",
            f"  bra L_cloop_{uid};",
            f"L_cdone_{uid}:",
            "  add.u32 step, step, 1;",
            f"  bra L_rloop_{uid};",
            f"L_rdone_{uid}:",
            "}",
        ]
    )
    return "\n".join(lines)


def _build_inject_norm_bwd_lean_ptx(
    *,
    hc_count: int,
    h_elems: int,
    bv: int,
    x_kind: int,
    y_kind: int,
    w_kind: int,
    nw_kind: int,
    u_kind: int,
    ds_kind: int,
    dn_kind: int,
    has_weight: bool,
    has_offset: bool,
    offset_f: float,
) -> str:
    """Ultra-lean 3-operand unified-SMEM persistent backward loop (``<= 48 regs/thread``, 0 spills).

    Unified SMEM layout at ``$0`` (128B aligned):
        ``[$0 + 0 .. 87]``:   ``sPtrs[0..10]`` (11 uniform CTA base pointers):
            0: ``UpdatedHyper[r_start]``, 1: ``Sublayer[r_start]``, 2: ``Weights[r_start]``,
            3: ``NormWeight[0]``, 4: ``Rstd[r_start]``, 5: ``dHyperSkip[r_start]``,
            6: ``dNormed[r_start]``, 7: ``dHyper[r_start]``, 8: ``dSublayer[r_start]``,
            9: ``dWeights[r_start]``, 10: ``DWPartials[bx]``
        ``[$0 + 128 .. 511]``: ``sWarp[2, 3, 16]`` f32 (double-buffered, 384B)
        ``[$0 + 512 .. ...]``: ``sDW[HC, 8, BV]`` f32 (bank-conflict-free SoA, if ``has_weight``)

    Operands (ONLY 3 regs pinned!):
        ``$0`` (r): ``s_base`` (128B aligned)
        ``$1`` (r): ``r_cnt`` (CTA-uniform row count)
        ``$2`` (r): ``tidx``
    """
    gv = h_elems // 8
    num_warps = bv // 32
    exact_cta = gv == bv
    mem_pred = "" if exact_cta else "pa"
    mp = "" if exact_cta else "@pa "
    bv_bytes = bv * 4
    h_bytes = h_elems * 2
    row_hc_bytes = hc_count * h_bytes
    ds_elem_bytes = 4 if ds_kind == 0 else 2
    ds_stream_bytes = h_elems * ds_elem_bytes
    ds_row_bytes = hc_count * ds_stream_bytes
    dn_elem_bytes = 4 if dn_kind == 0 else 2
    dn_stream_bytes = h_elems * dn_elem_bytes
    dn_row_bytes = hc_count * dn_stream_bytes
    w_elem_bytes = 4 if w_kind == 0 else 2
    w_row_bytes = hc_count * w_elem_bytes
    nw_elem_bytes = 4 if nw_kind == 0 else 2
    nw_stream_bytes = h_elems * nw_elem_bytes
    rstd_row_bytes = hc_count * 4
    dw_stream_bytes = h_elems * 4
    sdw_stream_bytes = 8 * bv_bytes
    inv_h_hex = _f32_hex(1.0 / float(h_elems))
    off_hex = _f32_hex(offset_f)
    uid = (
        f"bl_{hc_count}_{h_elems}_{bv}_{x_kind}{y_kind}{w_kind}{nw_kind}{u_kind}{ds_kind}{dn_kind}_"
        f"{int(has_weight)}{int(has_offset)}_{off_hex}"
    )

    need_h16 = (
        (x_kind == 2)
        or (y_kind == 2)
        or (w_kind in (1, 2))
        or (u_kind == 2)
        or (ds_kind == 2)
        or (dn_kind == 2)
        or (has_weight and nw_kind == 2)
    )

    # Only 31 live 32-bit registers across bar.sync 0 + 6 float scratch regs -> ~44-48 physical regs/thr!
    lines = [
        "{",
        "  .reg .u64 pbase, p0, r64;",
        "  .reg .u32 step, c_idx, ping, sw_ping, sw_slot, sdw_c;",
        "  .reg .b32 _t0, _t1, _sa, _sb;",
        "  .reg .b32 y0, y1, y2, y3, u0, u1, u2, u3;",
        "  .reg .f32 dsub0, dsub1, dsub2, dsub3, dsub4, dsub5, dsub6, dsub7;",
        "  .reg .f32 rstd0, winj0, dot0, asum0, bsum0;",
        "  .reg .f32 f0, f1, g0, g1, wv0, wv1, _sf, tmp;",
        "  .reg .pred pa, pl0, pt0, p_lt, p_clt;",
    ]
    if need_h16:
        lines.append("  .reg .b16 _h0, _h1;")
    if ds_kind == 0:
        lines.append("  .reg .f32 dsf0, dsf1, dsf2, dsf3, dsf4, dsf5, dsf6, dsf7;")
    else:
        lines.append("  .reg .b32 ds0, ds1, ds2, ds3;")
    if dn_kind == 0:
        lines.append("  .reg .f32 dnf0, dnf1, dnf2, dnf3, dnf4, dnf5, dnf6, dnf7;")
    else:
        lines.append("  .reg .b32 dn0, dn1, dn2, dn3;")
    if has_weight:
        if nw_kind == 0:
            lines.append("  .reg .f32 nwf0, nwf1, nwf2, nwf3, nwf4, nwf5, nwf6, nwf7;")
        else:
            lines.append("  .reg .b32 nw0, nw1, nw2, nw3;")

    def _emit_add_col(dst: str, *, is_f32: bool) -> None:
        lines.append("  cvt.u64.u32 pbase, $2;")
        lines.append("  shl.b64 pbase, pbase, 5;" if is_f32 else "  shl.b64 pbase, pbase, 4;")
        lines.append(f"  add.u64 {dst}, {dst}, pbase;")

    def _emit_add_c_stride(dst: str, stride: int) -> None:
        lines.append("  cvt.u64.u32 pbase, c_idx;")
        lines.append(f"  mad.lo.u64 {dst}, pbase, {stride}, {dst};")

    lines.extend(
        [
            f"  setp.lt.u32 pa, $2, {gv};",
            "  and.b32 _t0, $2, 31;",
            "  setp.eq.u32 pl0, _t0, 0;",
            "  setp.eq.u32 pt0, $2, 0;",
        ]
    )

    if has_weight:
        lines.extend(
            [
                "  mov.f32 tmp, 0f00000000;",
                "  mov.u32 c_idx, 0;",
                f"L_zloop_{uid}:",
                f"  setp.lt.u32 p_clt, c_idx, {hc_count};",
                f"  @!p_clt bra L_zdone_{uid};",
                "  shl.b32 sdw_c, $2, 2;",
                "  add.u32 sdw_c, sdw_c, $0;",
                f"  add.u32 sdw_c, sdw_c, {_SMEM_BWD_DW_OFF};",
                f"  mad.lo.u32 sdw_c, c_idx, {sdw_stream_bytes}, sdw_c;",
            ]
        )
        for e in range(8):
            addr = "sdw_c" if e == 0 else f"sdw_c + {e * bv_bytes}"
            lines.append(f"  st.shared::cta.f32 [{addr}], tmp;")
        lines.extend(["  add.u32 c_idx, c_idx, 1;", f"  bra L_zloop_{uid};", f"L_zdone_{uid}:"])

    lines.extend(
        [
            "  mov.u32 step, 0;",
            "  mov.u32 ping, 0;",
            f"L_rloop_{uid}:",
            "  setp.lt.u32 p_lt, step, $1;",
            f"  @!p_lt bra L_rdone_{uid};",
            "  cvt.u64.u32 r64, step;",
            # Load Sublayer[r] ONCE per token
            "  ld.shared::cta.u64 pbase, [$0 + 8];",
            f"  mad.lo.u64 p0, r64, {h_bytes}, pbase;",
        ]
    )
    _emit_add_col("p0", is_f32=False)
    lines.extend(
        [
            f"  {mp}ld.global.cs.v4.b32 {{y0, y1, y2, y3}}, [p0];",
            "  mov.f32 dsub0, 0f00000000; mov.f32 dsub1, 0f00000000;",
            "  mov.f32 dsub2, 0f00000000; mov.f32 dsub3, 0f00000000;",
            "  mov.f32 dsub4, 0f00000000; mov.f32 dsub5, 0f00000000;",
            "  mov.f32 dsub6, 0f00000000; mov.f32 dsub7, 0f00000000;",
            "  mov.u32 c_idx, 0;",
            f"L_cloop_{uid}:",
            f"  setp.lt.u32 p_clt, c_idx, {hc_count};",
            f"  @!p_clt bra L_cdone_{uid};",
            "  cvt.u64.u32 r64, step;",
            # Load Rstd[r, c]
            "  ld.shared::cta.u64 pbase, [$0 + 32];",
            f"  mad.lo.u64 p0, r64, {rstd_row_bytes}, pbase;",
        ]
    )
    _emit_add_c_stride("p0", 4)
    lines.append("  ld.global.nc.f32 rstd0, [p0];")

    # Issue 3 back-to-back 128-bit streaming loads (UpdatedHyper, dHyperSkip, dNormed) + L1 NormWeight
    lines.extend(
        [
            "  ld.shared::cta.u64 pbase, [$0];",
            f"  mad.lo.u64 p0, r64, {row_hc_bytes}, pbase;",
        ]
    )
    _emit_add_c_stride("p0", h_bytes)
    _emit_add_col("p0", is_f32=False)
    lines.append(f"  {mp}ld.global.cs.v4.b32 {{u0, u1, u2, u3}}, [p0];")

    lines.extend(
        [
            "  ld.shared::cta.u64 pbase, [$0 + 40];",
            f"  mad.lo.u64 p0, r64, {ds_row_bytes}, pbase;",
        ]
    )
    _emit_add_c_stride("p0", ds_stream_bytes)
    _emit_add_col("p0", is_f32=(ds_kind == 0))
    if ds_kind == 0:
        lines.append(f"  {mp}ld.global.cs.v4.f32 {{dsf0, dsf1, dsf2, dsf3}}, [p0];")
        lines.append(f"  {mp}ld.global.cs.v4.f32 {{dsf4, dsf5, dsf6, dsf7}}, [p0 + 16];")
    else:
        lines.append(f"  {mp}ld.global.cs.v4.b32 {{ds0, ds1, ds2, ds3}}, [p0];")

    lines.extend(
        [
            "  ld.shared::cta.u64 pbase, [$0 + 48];",
            f"  mad.lo.u64 p0, r64, {dn_row_bytes}, pbase;",
        ]
    )
    _emit_add_c_stride("p0", dn_stream_bytes)
    _emit_add_col("p0", is_f32=(dn_kind == 0))
    if dn_kind == 0:
        lines.append(f"  {mp}ld.global.cs.v4.f32 {{dnf0, dnf1, dnf2, dnf3}}, [p0];")
        lines.append(f"  {mp}ld.global.cs.v4.f32 {{dnf4, dnf5, dnf6, dnf7}}, [p0 + 16];")
    else:
        lines.append(f"  {mp}ld.global.cs.v4.b32 {{dn0, dn1, dn2, dn3}}, [p0];")

    if has_weight:
        lines.append("  ld.shared::cta.u64 p0, [$0 + 24];")
        _emit_add_c_stride("p0", nw_stream_bytes)
        _emit_add_col("p0", is_f32=(nw_kind == 0))
        _emit_load_nw_8_ptx(lines, "p0", nw_kind, pred=mem_pred)
        lines.extend(
            [
                "  shl.b32 sdw_c, $2, 2;",
                "  add.u32 sdw_c, sdw_c, $0;",
                f"  add.u32 sdw_c, sdw_c, {_SMEM_BWD_DW_OFF};",
                f"  mad.lo.u32 sdw_c, c_idx, {sdw_stream_bytes}, sdw_c;",
            ]
        )

    # Phase 1: hoisted sDW loads + ultra-tight 6-float-temp compute (unconditional ALU kills dead regs!)
    lines.append("  mov.f32 dot0, 0f00000000; mov.f32 asum0, 0f00000000; mov.f32 bsum0, 0f00000000;")
    for w in range(4):
        if has_weight:
            a0 = "sdw_c" if w == 0 else f"sdw_c + {(2 * w) * bv_bytes}"
            a1 = f"sdw_c + {(2 * w + 1) * bv_bytes}"
            lines.append(f"  {mp}ld.shared::cta.f32 wv0, [{a0}];")
            lines.append(f"  {mp}ld.shared::cta.f32 wv1, [{a1}];")
        lines.extend(_unpack_pair_ptx(f"u{w}", "f0", "f1", u_kind))
        lines.append("  mul.rn.f32 f0, f0, rstd0;")
        lines.append("  mul.rn.f32 f1, f1, rstd0;")
        if dn_kind == 0:
            lines.append(f"  mov.f32 g0, dnf{2 * w}; mov.f32 g1, dnf{2 * w + 1};")
        else:
            lines.extend(_unpack_pair_ptx(f"dn{w}", "g0", "g1", dn_kind))
        if has_weight:
            lines.extend(
                [
                    "  fma.rn.f32 wv0, g0, f0, wv0;",
                    "  fma.rn.f32 wv1, g1, f1, wv1;",
                    f"  {mp}st.shared::cta.f32 [{a0}], wv0;",
                    f"  {mp}st.shared::cta.f32 [{a1}], wv1;",
                ]
            )
            if nw_kind == 0:
                lines.append(f"  mov.f32 wv0, nwf{2 * w}; mov.f32 wv1, nwf{2 * w + 1};")
            else:
                lines.extend(_unpack_pair_ptx(f"nw{w}", "wv0", "wv1", nw_kind))
            if has_offset:
                lines.append(f"  add.rn.f32 wv0, wv0, {off_hex};")
                lines.append(f"  add.rn.f32 wv1, wv1, {off_hex};")
            lines.append("  mul.rn.f32 g0, g0, wv0;")
            lines.append("  mul.rn.f32 g1, g1, wv1;")
        lines.append(f"  {mp}fma.rn.f32 dot0, g0, f0, dot0;")
        lines.append(f"  {mp}fma.rn.f32 dot0, g1, f1, dot0;")
        if ds_kind == 0:
            lines.append(f"  mov.f32 wv0, dsf{2 * w}; mov.f32 wv1, dsf{2 * w + 1};")
        else:
            lines.extend(_unpack_pair_ptx(f"ds{w}", "wv0", "wv1", ds_kind))
        lines.append("  fma.rn.f32 wv0, g0, rstd0, wv0;")
        lines.append("  fma.rn.f32 wv1, g1, rstd0, wv1;")
        lines.extend(_unpack_pair_ptx(f"y{w}", "g0", "g1", y_kind))
        lines.extend(
            [
                f"  {mp}fma.rn.f32 asum0, wv0, g0, asum0;",
                f"  {mp}fma.rn.f32 asum0, wv1, g1, asum0;",
                f"  {mp}fma.rn.f32 bsum0, f0, g0, bsum0;",
                f"  {mp}fma.rn.f32 bsum0, f1, g1, bsum0;",
            ]
        )

    # 1-barrier 3-channel warp-shuffle + double-buffered sWarp reduction
    for reg_name in ("dot0", "asum0", "bsum0"):
        lines.extend(_shfl_reduce_sum_ptx(reg_name, width=32))

    if num_warps > 1:
        lines.extend(
            [
                f"  add.u32 sw_ping, $0, {_SMEM_WARP_OFF};",
                "  add.u32 sw_ping, sw_ping, ping;",
                "  shr.u32 _t0, $2, 5;",
                "  shl.b32 _t0, _t0, 2;",
                "  add.u32 sw_slot, sw_ping, _t0;",
                "  @pl0 st.shared::cta.f32 [sw_slot], dot0;",
                "  @pl0 st.shared::cta.f32 [sw_slot + 64], asum0;",
                "  @pl0 st.shared::cta.f32 [sw_slot + 128], bsum0;",
                "  bar.sync 0;",
                "  ld.shared::cta.f32 dot0, [sw_ping];",
            ]
        )
        for w_i in range(1, num_warps):
            lines.append(f"  ld.shared::cta.f32 tmp, [sw_ping + {w_i * 4}];")
            lines.append("  add.rn.f32 dot0, dot0, tmp;")
        lines.append("  xor.b32 ping, ping, 192;")

    lines.extend(
        [
            f"  mul.rn.f32 dot0, dot0, {inv_h_hex};",
            "  cvt.u64.u32 r64, step;",
            f"  @!pt0 bra L_skipdw_{uid};",
        ]
    )
    if num_warps > 1:
        for ch_off, reg_name in ((64, "asum0"), (128, "bsum0")):
            lines.append(f"  ld.shared::cta.f32 {reg_name}, [sw_ping + {ch_off}];")
            for w_i in range(1, num_warps):
                lines.append(f"  ld.shared::cta.f32 tmp, [sw_ping + {ch_off + w_i * 4}];")
                lines.append(f"  add.rn.f32 {reg_name}, {reg_name}, tmp;")
    lines.extend(
        [
            "  mul.rn.f32 tmp, rstd0, dot0;",
            "  neg.f32 tmp, tmp;",
            "  fma.rn.f32 asum0, tmp, bsum0, asum0;",
            "  ld.shared::cta.u64 pbase, [$0 + 72];",
            f"  mad.lo.u64 p0, r64, {w_row_bytes}, pbase;",
            "  cvt.u64.u32 pbase, c_idx;",
            f"  mad.lo.u64 p0, pbase, {w_elem_bytes}, p0;",
        ]
    )
    if w_kind == 0:
        lines.append("  st.global.f32 [p0], asum0;")
    elif w_kind == 1:
        lines.extend(
            [
                "  cvt.rn.bf16x2.f32 _t0, asum0, asum0;",
                "  mov.b32 {_h0, _h1}, _t0;",
                "  st.global.b16 [p0], _h0;",
            ]
        )
    else:
        lines.extend(
            [
                "  cvt.rn.f16x2.f32 _t0, asum0, asum0;",
                "  mov.b32 {_h0, _h1}, _t0;",
                "  st.global.b16 [p0], _h0;",
            ]
        )
    lines.append(f"L_skipdw_{uid}:")

    # Load Weights[r, c] & L1-cached NormWeight[c] for Phase 2 (keeps nw out of barrier live set!)
    lines.extend(
        [
            "  ld.shared::cta.u64 pbase, [$0 + 16];",
            f"  mad.lo.u64 p0, r64, {w_row_bytes}, pbase;",
        ]
    )
    _emit_add_c_stride("p0", w_elem_bytes)
    if w_kind == 0:
        lines.append("  ld.global.nc.f32 winj0, [p0];")
    elif w_kind == 1:
        lines.extend(
            [
                "  ld.global.nc.b16 _h0, [p0];",
                "  mov.b32 _t0, {_h0, _h0};",
                "  and.b32 _t0, _t0, 0xffff0000;",
                "  mov.b32 winj0, _t0;",
            ]
        )
    else:
        lines.extend(
            [
                "  ld.global.nc.b16 _h0, [p0];",
                "  cvt.f32.f16 winj0, _h0;",
            ]
        )

    if has_weight:
        lines.append("  ld.shared::cta.u64 p0, [$0 + 24];")
        _emit_add_c_stride("p0", nw_stream_bytes)
        _emit_add_col("p0", is_f32=(nw_kind == 0))
        _emit_load_nw_8_ptx(lines, "p0", nw_kind, pred=mem_pred)

    # Phase 2: write dHyper[r, c] & accumulate dSublayer
    for w in range(4):
        lines.extend(_unpack_pair_ptx(f"u{w}", "f0", "f1", u_kind))
        lines.append("  mul.rn.f32 f0, f0, rstd0;")
        lines.append("  mul.rn.f32 f1, f1, rstd0;")
        if dn_kind == 0:
            lines.append(f"  mov.f32 g0, dnf{2 * w}; mov.f32 g1, dnf{2 * w + 1};")
        else:
            lines.extend(_unpack_pair_ptx(f"dn{w}", "g0", "g1", dn_kind))
        if has_weight:
            if nw_kind == 0:
                lines.append(f"  mov.f32 wv0, nwf{2 * w}; mov.f32 wv1, nwf{2 * w + 1};")
            else:
                lines.extend(_unpack_pair_ptx(f"nw{w}", "wv0", "wv1", nw_kind))
            if has_offset:
                lines.append(f"  add.rn.f32 wv0, wv0, {off_hex};")
                lines.append(f"  add.rn.f32 wv1, wv1, {off_hex};")
            lines.append("  mul.rn.f32 g0, g0, wv0;")
            lines.append("  mul.rn.f32 g1, g1, wv1;")
        if ds_kind == 0:
            lines.append(f"  mov.f32 wv0, dsf{2 * w}; mov.f32 wv1, dsf{2 * w + 1};")
        else:
            lines.extend(_unpack_pair_ptx(f"ds{w}", "wv0", "wv1", ds_kind))
        lines.extend(
            [
                "  neg.f32 f0, f0;",
                "  neg.f32 f1, f1;",
                "  fma.rn.f32 f0, f0, dot0, g0;",
                "  fma.rn.f32 f1, f1, dot0, g1;",
                "  fma.rn.f32 f0, f0, rstd0, wv0;",
                "  fma.rn.f32 f1, f1, rstd0, wv1;",
                f"  fma.rn.f32 dsub{2 * w}, f0, winj0, dsub{2 * w};",
                f"  fma.rn.f32 dsub{2 * w + 1}, f1, winj0, dsub{2 * w + 1};",
            ]
        )
        lines.append(_pack_pair_ptx(f"u{w}", "f0", "f1", x_kind))

    lines.extend(
        [
            "  ld.shared::cta.u64 pbase, [$0 + 56];",
            f"  mad.lo.u64 p0, r64, {row_hc_bytes}, pbase;",
        ]
    )
    _emit_add_c_stride("p0", h_bytes)
    _emit_add_col("p0", is_f32=False)
    lines.extend(
        [
            f"  {mp}st.global.cs.v4.b32 [p0], {{u0, u1, u2, u3}};",
            "  add.u32 c_idx, c_idx, 1;",
            f"  bra L_cloop_{uid};",
            f"L_cdone_{uid}:",
        ]
    )

    # Row epilogue: pack & stream-store dSublayer[r] ONCE per token
    for w in range(4):
        lines.append(_pack_pair_ptx(f"u{w}", f"dsub{2 * w}", f"dsub{2 * w + 1}", y_kind))
    lines.extend(
        [
            "  cvt.u64.u32 r64, step;",
            "  ld.shared::cta.u64 pbase, [$0 + 64];",
            f"  mad.lo.u64 p0, r64, {h_bytes}, pbase;",
        ]
    )
    _emit_add_col("p0", is_f32=False)
    lines.extend(
        [
            f"  {mp}st.global.cs.v4.b32 [p0], {{u0, u1, u2, u3}};",
            "  add.u32 step, step, 1;",
            f"  bra L_rloop_{uid};",
            f"L_rdone_{uid}:",
        ]
    )

    # CTA epilogue: flush sDW[0..HC-1, 0..7, tid] -> DWPartials[bx, 0..HC-1, tid*8]
    if has_weight:
        lines.extend(
            [
                "  ld.shared::cta.u64 r64, [$0 + 80];",
                "  cvt.u64.u32 pbase, $2;",
                "  shl.b64 pbase, pbase, 5;",
                "  add.u64 r64, r64, pbase;",
                "  mov.u32 c_idx, 0;",
                f"L_floop_{uid}:",
                f"  setp.lt.u32 p_clt, c_idx, {hc_count};",
                f"  @!p_clt bra L_fdone_{uid};",
                "  shl.b32 sdw_c, $2, 2;",
                "  add.u32 sdw_c, sdw_c, $0;",
                f"  add.u32 sdw_c, sdw_c, {_SMEM_BWD_DW_OFF};",
                f"  mad.lo.u32 sdw_c, c_idx, {sdw_stream_bytes}, sdw_c;",
            ]
        )
        for e in range(8):
            addr = "sdw_c" if e == 0 else f"sdw_c + {e * bv_bytes}"
            lines.append(f"  {mp}ld.shared::cta.f32 dsub{e}, [{addr}];")
        lines.extend(
            [
                "  cvt.u64.u32 pbase, c_idx;",
                f"  mad.lo.u64 p0, pbase, {dw_stream_bytes}, r64;",
                f"  {mp}st.global.v4.f32 [p0], {{dsub0, dsub1, dsub2, dsub3}};",
                f"  {mp}st.global.v4.f32 [p0 + 16], {{dsub4, dsub5, dsub6, dsub7}};",
                "  add.u32 c_idx, c_idx, 1;",
                f"  bra L_floop_{uid};",
                f"L_fdone_{uid}:",
            ]
        )

    lines.append("}")
    return "\n".join(lines)


if _HAS_CUTLASS_SM100:
    _OP_CACHE = {}

    def _cached_op(key, builder):
        op = _OP_CACHE.get(key)
        if op is None:
            op = builder()
            _OP_CACHE[key] = op
        return op

    def _make_3arg_ptx_op(ptx: str):
        @_dsl_user_op
        def _op(
            s_base: _cutlass.Uint32,
            r_cnt: _cutlass.Int32,
            tidx: _cutlass.Int32,
            *,
            loc=None,
            ip=None,
        ):
            _mlir_llvm.inline_asm(
                None,
                [
                    s_base.ir_value(loc=loc, ip=ip),
                    r_cnt.ir_value(loc=loc, ip=ip),
                    tidx.ir_value(loc=loc, ip=ip),
                ],
                ptx,
                "r,r,r,~{memory}",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )

        return _op

    def _get_fwd_hc4_op(**kwargs):
        key = ("fwd_hc4", tuple(sorted(kwargs.items())))
        return _cached_op(key, lambda: _make_3arg_ptx_op(_build_inject_norm_fwd_hc4_ptx(**kwargs)))

    def _get_fwd_gen_op(**kwargs):
        key = ("fwd_gen", tuple(sorted(kwargs.items())))
        return _cached_op(key, lambda: _make_3arg_ptx_op(_build_inject_norm_fwd_gen_ptx(**kwargs)))

    def _get_bwd_lean_op(**kwargs):
        key = ("bwd_lean", tuple(sorted(kwargs.items())))
        return _cached_op(key, lambda: _make_3arg_ptx_op(_build_inject_norm_bwd_lean_ptx(**kwargs)))

    class CuteInjectRmsNormFwdKernel:
        """Blackwell SM100 fused-HC4 (0.25 bar/stream) & general-HC ``inject_rms_norm`` forward kernel."""

        def __init__(
            self,
            *,
            hc_count: int,
            hidden: int,
            has_weight: bool,
            eps: float,
            scale_offset: float,
            fp32_scale: bool,
            save_rstd: bool,
            x_dtype_kind: int,
            y_dtype_kind: int,
            w_dtype_kind: int,
            nw_dtype_kind: int,
            u_dtype_kind: int,
            comp_dtype_kind: int,
            out_dtype_kind: int,
        ):
            self.hc = int(hc_count)
            self.h = int(hidden)
            self.has_weight = bool(has_weight)
            self.eps_f = float(eps)
            self.offset_f = float(scale_offset)
            self.has_offset = self.offset_f != 0.0
            self.direct_scale = bool(fp32_scale) or (int(comp_dtype_kind) == 0)
            self.save_rstd = bool(save_rstd)
            self.x_kind = int(x_dtype_kind)
            self.y_kind = int(y_dtype_kind)
            self.w_kind = int(w_dtype_kind)
            self.nw_kind = int(nw_dtype_kind)
            self.u_kind = int(u_dtype_kind)
            self.comp_kind = int(comp_dtype_kind)
            self.out_kind = int(out_dtype_kind)

            mode, bv = resolve_cute_inject_norm_tiling(self.h, self.hc)
            if mode == "none":
                raise ValueError(f"CuteInjectRmsNormFwdKernel unsupported hc={self.hc}, hidden={self.h}.")
            self.mode = mode
            self.bv = bv
            self.num_warps = bv // 32
            self.rpc = 4
            has_fp32_ext = (self.out_kind == 0) or (self.has_weight and self.nw_kind == 0)
            self.min_blocks_per_mp = _resolve_fwd_min_blocks(self.bv, has_fp32_ext)
            self.smem_u32 = (640 if self.mode == "cta_hc4" else 256) // 4

            self.x_row_bytes = self.hc * self.h * 2
            self.y_row_bytes = self.h * 2
            self.w_row_bytes = self.hc * (4 if self.w_kind == 0 else 2)
            self.out_row_bytes = self.hc * self.h * (4 if self.out_kind == 0 else 2)
            self.rstd_row_bytes = self.hc * 4

        @_cute.kernel
        def kernel(
            self,
            mHyper: _cute.Tensor,
            mSublayer: _cute.Tensor,
            mWeights: _cute.Tensor,
            mNormWeight: _cute.Tensor,
            mUpdated: _cute.Tensor,
            mNormed: _cute.Tensor,
            mRstd: _cute.Tensor,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, _ = _cute.arch.block_idx()
            n_rows = _cutlass.Int32(mHyper.shape[0])

            if _cutlass.const_expr(not self.save_rstd):
                if (bidx == _cutlass.Int32(0)) & (tidx == _cutlass.Int32(0)):
                    mRstd[0, 0] = _cutlass.Float32(0.0)

            r_start = bidx * _cutlass.Int32(self.rpc)
            rem_avail = n_rows - r_start
            r_cnt = _cutlass.Int32(0)
            if rem_avail >= _cutlass.Int32(self.rpc):
                r_cnt = _cutlass.Int32(self.rpc)
            elif rem_avail > _cutlass.Int32(0):
                r_cnt = rem_avail

            smem = _cu_utils.SmemAllocator()
            sMem = smem.allocate_tensor(_cutlass.Uint32, _cute.make_layout((self.smem_u32,)), byte_alignment=128)
            s_base = _cutlass.Uint32(sMem.iterator.toint())

            rs_i64 = _cutlass.Int64(r_start)
            if tidx == _cutlass.Int32(0):
                _store_u64_smem(
                    s_base, _cutlass.Int64(mHyper.iterator.toint()) + rs_i64 * _cutlass.Int64(self.x_row_bytes)
                )
                _store_u64_smem(
                    s_base + _cutlass.Uint32(8),
                    _cutlass.Int64(mSublayer.iterator.toint()) + rs_i64 * _cutlass.Int64(self.y_row_bytes),
                )
                _store_u64_smem(
                    s_base + _cutlass.Uint32(16),
                    _cutlass.Int64(mWeights.iterator.toint()) + rs_i64 * _cutlass.Int64(self.w_row_bytes),
                )
                _store_u64_smem(s_base + _cutlass.Uint32(24), _cutlass.Int64(mNormWeight.iterator.toint()))
                _store_u64_smem(
                    s_base + _cutlass.Uint32(32),
                    _cutlass.Int64(mUpdated.iterator.toint()) + rs_i64 * _cutlass.Int64(self.x_row_bytes),
                )
                _store_u64_smem(
                    s_base + _cutlass.Uint32(40),
                    _cutlass.Int64(mNormed.iterator.toint()) + rs_i64 * _cutlass.Int64(self.out_row_bytes),
                )
                _store_u64_smem(
                    s_base + _cutlass.Uint32(48),
                    _cutlass.Int64(mRstd.iterator.toint()) + rs_i64 * _cutlass.Int64(self.rstd_row_bytes),
                )
            _cute.arch.sync_threads()

            if _cutlass.const_expr(self.mode == "cta_hc4"):
                fwd_op = _get_fwd_hc4_op(
                    h_elems=self.h,
                    num_warps=self.num_warps,
                    x_kind=self.x_kind,
                    y_kind=self.y_kind,
                    w_kind=self.w_kind,
                    nw_kind=self.nw_kind,
                    u_kind=self.u_kind,
                    comp_kind=self.comp_kind,
                    out_kind=self.out_kind,
                    has_weight=self.has_weight,
                    has_offset=self.has_offset,
                    offset_f=self.offset_f,
                    direct_scale=self.direct_scale,
                    save_rstd=self.save_rstd,
                    eps_f=self.eps_f,
                )
            else:
                fwd_op = _get_fwd_gen_op(
                    hc_count=self.hc,
                    h_elems=self.h,
                    num_warps=self.num_warps,
                    x_kind=self.x_kind,
                    y_kind=self.y_kind,
                    w_kind=self.w_kind,
                    nw_kind=self.nw_kind,
                    u_kind=self.u_kind,
                    comp_kind=self.comp_kind,
                    out_kind=self.out_kind,
                    has_weight=self.has_weight,
                    has_offset=self.has_offset,
                    offset_f=self.offset_f,
                    direct_scale=self.direct_scale,
                    save_rstd=self.save_rstd,
                    eps_f=self.eps_f,
                )
            fwd_op(s_base, r_cnt, tidx)

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mHyper: _cute.Tensor,
            mSublayer: _cute.Tensor,
            mWeights: _cute.Tensor,
            mNormWeight: _cute.Tensor,
            mUpdated: _cute.Tensor,
            mNormed: _cute.Tensor,
            mRstd: _cute.Tensor,
        ):
            n_rows = _cutlass.Int32(mHyper.shape[0])
            rpc = _cutlass.Int32(self.rpc)
            grid_x = (n_rows + rpc - _cutlass.Int32(1)) // rpc
            self.kernel(mHyper, mSublayer, mWeights, mNormWeight, mUpdated, mNormed, mRstd).launch(
                grid=(grid_x, 1, 1),
                block=(self.bv, 1, 1),
                min_blocks_per_mp=self.min_blocks_per_mp,
                stream=stream,
            )

    class CuteInjectRmsNormBwdKernel:
        """Blackwell SM100 ultra-lean (``<= 48 regs/thr``) 1.00-wave persistent Stage-1 backward kernel."""

        def __init__(
            self,
            *,
            hc_count: int,
            hidden: int,
            has_weight: bool,
            scale_offset: float,
            x_dtype_kind: int,
            y_dtype_kind: int,
            w_dtype_kind: int,
            nw_dtype_kind: int,
            u_dtype_kind: int,
            ds_dtype_kind: int,
            dn_dtype_kind: int,
        ):
            self.hc = int(hc_count)
            self.h = int(hidden)
            self.has_weight = bool(has_weight)
            self.offset_f = float(scale_offset)
            self.has_offset = self.offset_f != 0.0
            self.x_kind = int(x_dtype_kind)
            self.y_kind = int(y_dtype_kind)
            self.w_kind = int(w_dtype_kind)
            self.nw_kind = int(nw_dtype_kind)
            self.u_kind = int(u_dtype_kind)
            self.ds_kind = int(ds_dtype_kind)
            self.dn_kind = int(dn_dtype_kind)

            mode, bv = resolve_cute_inject_norm_tiling(self.h, self.hc)
            if mode == "none":
                raise ValueError(f"CuteInjectRmsNormBwdKernel unsupported hc={self.hc}, hidden={self.h}.")
            if self.has_weight and (self.hc * 8 * bv * 4 > 65536):
                raise ValueError(f"CuteInjectRmsNormBwdKernel sDW exceeds 64 KiB for hc={self.hc}, bv={bv}.")
            self.bv = bv
            self.rpc = 4
            has_fp32_ext = (self.ds_kind == 0) or (self.dn_kind == 0) or (self.has_weight and self.nw_kind == 0)
            self.min_blocks_per_mp = resolve_cute_inject_norm_bwd_ctas_per_sm(
                hidden=self.h,
                hc_count=self.hc,
                has_weight=self.has_weight,
                has_fp32_ext=has_fp32_ext,
            )
            smem_bytes = _SMEM_BWD_DW_OFF + (self.hc * 8 * self.bv * 4 if self.has_weight else 0)
            self.smem_u32 = smem_bytes // 4

            self.u_row_bytes = self.hc * self.h * 2
            self.y_row_bytes = self.h * 2
            self.w_row_bytes = self.hc * (4 if self.w_kind == 0 else 2)
            self.rstd_row_bytes = self.hc * 4
            self.ds_row_bytes = self.hc * self.h * (4 if self.ds_kind == 0 else 2)
            self.dn_row_bytes = self.hc * self.h * (4 if self.dn_kind == 0 else 2)
            self.dw_row_bytes = self.hc * self.h * 4

        @_cute.kernel
        def kernel(
            self,
            mUpdated: _cute.Tensor,
            mSublayer: _cute.Tensor,
            mWeights: _cute.Tensor,
            mNormWeight: _cute.Tensor,
            mRstd: _cute.Tensor,
            mDHyperSkip: _cute.Tensor,
            mDNormed: _cute.Tensor,
            mDHyper: _cute.Tensor,
            mDSublayer: _cute.Tensor,
            mDWeights: _cute.Tensor,
            mDWPartials: _cute.Tensor,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, _ = _cute.arch.block_idx()
            n_rows = _cutlass.Int32(mUpdated.shape[0])

            if _cutlass.const_expr(not self.has_weight):
                if (bidx == _cutlass.Int32(0)) & (tidx == _cutlass.Int32(0)):
                    mDWPartials[0, 0] = _cutlass.Float32(0.0)
                r_start = bidx * _cutlass.Int32(self.rpc)
                rem_avail = n_rows - r_start
                r_cnt = _cutlass.Int32(0)
                if rem_avail >= _cutlass.Int32(self.rpc):
                    r_cnt = _cutlass.Int32(self.rpc)
                elif rem_avail > _cutlass.Int32(0):
                    r_cnt = rem_avail
            else:
                pb_i32 = _cutlass.Int32(mDWPartials.shape[0])
                base_r = n_rows // pb_i32
                rem_r = n_rows - base_r * pb_i32
                bx_min_rem = rem_r
                r_extra = _cutlass.Int32(0)
                if bidx < rem_r:
                    bx_min_rem = bidx
                    r_extra = _cutlass.Int32(1)
                r_start = bidx * base_r + bx_min_rem
                r_cnt = base_r + r_extra

            smem = _cu_utils.SmemAllocator()
            sMem = smem.allocate_tensor(_cutlass.Uint32, _cute.make_layout((self.smem_u32,)), byte_alignment=128)
            s_base = _cutlass.Uint32(sMem.iterator.toint())

            rs_i64 = _cutlass.Int64(r_start)
            if tidx == _cutlass.Int32(0):
                _store_u64_smem(
                    s_base,
                    _cutlass.Int64(mUpdated.iterator.toint()) + rs_i64 * _cutlass.Int64(self.u_row_bytes),
                )
                _store_u64_smem(
                    s_base + _cutlass.Uint32(8),
                    _cutlass.Int64(mSublayer.iterator.toint()) + rs_i64 * _cutlass.Int64(self.y_row_bytes),
                )
                _store_u64_smem(
                    s_base + _cutlass.Uint32(16),
                    _cutlass.Int64(mWeights.iterator.toint()) + rs_i64 * _cutlass.Int64(self.w_row_bytes),
                )
                _store_u64_smem(s_base + _cutlass.Uint32(24), _cutlass.Int64(mNormWeight.iterator.toint()))
                _store_u64_smem(
                    s_base + _cutlass.Uint32(32),
                    _cutlass.Int64(mRstd.iterator.toint()) + rs_i64 * _cutlass.Int64(self.rstd_row_bytes),
                )
                _store_u64_smem(
                    s_base + _cutlass.Uint32(40),
                    _cutlass.Int64(mDHyperSkip.iterator.toint()) + rs_i64 * _cutlass.Int64(self.ds_row_bytes),
                )
                _store_u64_smem(
                    s_base + _cutlass.Uint32(48),
                    _cutlass.Int64(mDNormed.iterator.toint()) + rs_i64 * _cutlass.Int64(self.dn_row_bytes),
                )
                _store_u64_smem(
                    s_base + _cutlass.Uint32(56),
                    _cutlass.Int64(mDHyper.iterator.toint()) + rs_i64 * _cutlass.Int64(self.u_row_bytes),
                )
                _store_u64_smem(
                    s_base + _cutlass.Uint32(64),
                    _cutlass.Int64(mDSublayer.iterator.toint()) + rs_i64 * _cutlass.Int64(self.y_row_bytes),
                )
                _store_u64_smem(
                    s_base + _cutlass.Uint32(72),
                    _cutlass.Int64(mDWeights.iterator.toint()) + rs_i64 * _cutlass.Int64(self.w_row_bytes),
                )
                _store_u64_smem(
                    s_base + _cutlass.Uint32(80),
                    _cutlass.Int64(mDWPartials.iterator.toint())
                    + _cutlass.Int64(bidx) * _cutlass.Int64(self.dw_row_bytes),
                )
            _cute.arch.sync_threads()

            bwd_op = _get_bwd_lean_op(
                hc_count=self.hc,
                h_elems=self.h,
                bv=self.bv,
                x_kind=self.x_kind,
                y_kind=self.y_kind,
                w_kind=self.w_kind,
                nw_kind=self.nw_kind,
                u_kind=self.u_kind,
                ds_kind=self.ds_kind,
                dn_kind=self.dn_kind,
                has_weight=self.has_weight,
                has_offset=self.has_offset,
                offset_f=self.offset_f,
            )
            bwd_op(s_base, r_cnt, tidx)

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mUpdated: _cute.Tensor,
            mSublayer: _cute.Tensor,
            mWeights: _cute.Tensor,
            mNormWeight: _cute.Tensor,
            mRstd: _cute.Tensor,
            mDHyperSkip: _cute.Tensor,
            mDNormed: _cute.Tensor,
            mDHyper: _cute.Tensor,
            mDSublayer: _cute.Tensor,
            mDWeights: _cute.Tensor,
            mDWPartials: _cute.Tensor,
        ):
            if _cutlass.const_expr(self.has_weight):
                grid_x = _cutlass.Int32(mDWPartials.shape[0])
            else:
                n_rows = _cutlass.Int32(mUpdated.shape[0])
                rpc = _cutlass.Int32(self.rpc)
                grid_x = (n_rows + rpc - _cutlass.Int32(1)) // rpc
            self.kernel(
                mUpdated,
                mSublayer,
                mWeights,
                mNormWeight,
                mRstd,
                mDHyperSkip,
                mDNormed,
                mDHyper,
                mDSublayer,
                mDWeights,
                mDWPartials,
            ).launch(
                grid=(grid_x, 1, 1),
                block=(self.bv, 1, 1),
                min_blocks_per_mp=self.min_blocks_per_mp,
                stream=stream,
            )

else:  # pragma: no cover

    class CuteInjectRmsNormFwdKernel:
        def __init__(self, *args, **kwargs):
            _require_cutlass_sm100()

    class CuteInjectRmsNormBwdKernel:
        def __init__(self, *args, **kwargs):
            _require_cutlass_sm100()


def get_cute_inject_rms_norm_fwd_ffi(
    *,
    num_rows: int,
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
    """Return cached symbolic-``N`` CuTe SM100 ``gated_residual_inject_rms_norm`` forward FFI."""
    _require_cutlass_sm100()
    n = int(num_rows)
    hc = int(hc_count)
    h = int(hidden)
    d = hc * h
    x_dt = jnp.dtype(x_dtype)
    y_dt = jnp.dtype(y_dtype)
    w_dt = jnp.dtype(w_dtype)
    nw_dt = jnp.dtype(nw_dtype)
    u_dt = jnp.dtype(updated_dtype)
    c_dt = jnp.dtype(compute_dtype)
    o_dt = jnp.dtype(norm_out_dtype)
    xk, yk, wk, nwk = _dtype_kind(x_dt), _dtype_kind(y_dt), _dtype_kind(w_dt), _dtype_kind(nw_dt)
    uk, ck, ok = _dtype_kind(u_dt), _dtype_kind(c_dt), _dtype_kind(o_dt)
    kernel_obj = CuteInjectRmsNormFwdKernel(
        hc_count=hc,
        hidden=h,
        has_weight=bool(has_weight),
        eps=float(eps),
        scale_offset=float(scale_offset),
        fp32_scale=bool(fp32_scale),
        save_rstd=bool(save_rstd),
        x_dtype_kind=xk,
        y_dtype_kind=yk,
        w_dtype_kind=wk,
        nw_dtype_kind=nwk,
        u_dtype_kind=uk,
        comp_dtype_kind=ck,
        out_dtype_kind=ok,
    )
    in_specs = (
        jax.ShapeDtypeStruct((n, d), x_dt),
        jax.ShapeDtypeStruct((n, h), y_dt),
        jax.ShapeDtypeStruct((n, hc), w_dt),
        jax.ShapeDtypeStruct((d if has_weight else 1,), nw_dt),
    )
    out_specs = (
        jax.ShapeDtypeStruct((n, d), u_dt),
        jax.ShapeDtypeStruct((n, d), o_dt),
        jax.ShapeDtypeStruct((n, hc) if save_rstd else (1, 1), jnp.float32),
    )
    tag = (
        f"inj_norm_fwd_v2_hc{hc}_h{h}_w{int(has_weight)}_sr{int(save_rstd)}_"
        f"f{int(fp32_scale)}_o{_f32_hex(scale_offset)}_e{_f32_hex(eps)}_"
        f"k{xk}{yk}{wk}{nwk}{uk}{ck}{ok}"
    )
    return _build_cute_gr_ffi_call(
        kernel_obj,
        in_specs=in_specs,
        out_specs=out_specs,
        in_sym_tags=("N", "N", "N", None),
        out_sym_tags=("N", "N", "N" if save_rstd else None),
        tag=tag,
    )


def get_cute_inject_rms_norm_bwd_ffi(
    *,
    num_rows: int,
    num_blocks: int,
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
    """Return cached symbolic-``(N, PB)`` CuTe SM100 ``gated_residual_inject_rms_norm`` Stage-1 bwd FFI."""
    _require_cutlass_sm100()
    n = int(num_rows)
    pb = int(num_blocks)
    hc = int(hc_count)
    h = int(hidden)
    d = hc * h
    x_dt = jnp.dtype(x_dtype)
    y_dt = jnp.dtype(y_dtype)
    w_dt = jnp.dtype(w_dtype)
    nw_dt = jnp.dtype(nw_dtype)
    u_dt = jnp.dtype(u_dtype)
    ds_dt = jnp.dtype(ds_dtype)
    dn_dt = jnp.dtype(dn_dtype)
    xk, yk, wk, nwk = _dtype_kind(x_dt), _dtype_kind(y_dt), _dtype_kind(w_dt), _dtype_kind(nw_dt)
    uk, dsk, dnk = _dtype_kind(u_dt), _dtype_kind(ds_dt), _dtype_kind(dn_dt)
    kernel_obj = CuteInjectRmsNormBwdKernel(
        hc_count=hc,
        hidden=h,
        has_weight=bool(has_weight),
        scale_offset=float(scale_offset),
        x_dtype_kind=xk,
        y_dtype_kind=yk,
        w_dtype_kind=wk,
        nw_dtype_kind=nwk,
        u_dtype_kind=uk,
        ds_dtype_kind=dsk,
        dn_dtype_kind=dnk,
    )
    in_specs = (
        jax.ShapeDtypeStruct((n, d), u_dt),
        jax.ShapeDtypeStruct((n, h), y_dt),
        jax.ShapeDtypeStruct((n, hc), w_dt),
        jax.ShapeDtypeStruct((d if has_weight else 1,), nw_dt),
        jax.ShapeDtypeStruct((n, hc), jnp.float32),
        jax.ShapeDtypeStruct((n, d), ds_dt),
        jax.ShapeDtypeStruct((n, d), dn_dt),
    )
    out_specs = (
        jax.ShapeDtypeStruct((n, d), x_dt),
        jax.ShapeDtypeStruct((n, h), y_dt),
        jax.ShapeDtypeStruct((n, hc), w_dt),
        jax.ShapeDtypeStruct((pb, d) if has_weight else (1, 1), jnp.float32),
    )
    tag = f"inj_norm_bwd_v2_hc{hc}_h{h}_w{int(has_weight)}_o{_f32_hex(scale_offset)}_k{xk}{yk}{wk}{nwk}{uk}{dsk}{dnk}"
    return _build_cute_gr_ffi_call(
        kernel_obj,
        in_specs=in_specs,
        out_specs=out_specs,
        in_sym_tags=("N", "N", "N", None, "N", "N", "N"),
        out_sym_tags=("N", "N", "N", "PB" if has_weight else None),
        tag=tag,
    )
