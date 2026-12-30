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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL 6+ TB/s ``RMSNorm`` forward & backward kernels.

Eliminates all four B300 HBM3e limiters in TileLang ``rms_norm_{fwd,bwd}_vec_pure_ht{1,2,3,4}``:

1. **``HT = 1`` up to ``G = 4096`` & ``HT = 2`` up to ``G = 8192`` (ZERO ``HT=3``/``HT=4`` register spills!):**
   Covers Nemotron 3.5 (``G=2688, BV=352, HT=1``), Qwen4-Exp (``G=2560, BV=320, HT=1`` &
   ``G=3072, BV=384, HT=1``), Qwen4-MoE & Qwen3.5 (``G=2048, BV=256, HT=1``), Kimi-K3
   (``G=2304, BV=288, HT=1``), and ``G=4096/5120/6144/8192`` at ~36-44 regs/thread
   (69-94% occupancy vs 18-25% in TileLang ``ht3``).
2. **6x-12x fewer CTA barriers via warp-shuffle + double-buffered ``sWarp``:**
   Replaces TileLang's 3-barrier SMEM tree (``s_red -> sync -> s_w0 -> sync -> tid==0
   serial 32-float loop -> sync``) with warp ``shfl.sync.bfly.b32`` + 1 single
   ``sync_threads()`` + hardware-broadcast SMEM reads:
   - Forward ``HT=1`` (4-row batch): **0.25 barriers/row** (12x fewer!).
   - Backward ``HT=1`` (2-row pair): **0.50 barriers/row** (6x fewer!).
   - Small ``G in {128, 256, 512}``: **0 barriers/row** (pure half-warp/warp shuffle!).
3. **Cache-streaming 128-bit HBM transfers (``ld.global.cs.v4.b32`` / ``st.global.cs.v4.b32``):**
   Streams ``X, DY, Out, DX`` without L2 write-allocate RFO while keeping ``Weight``
   (``ld.global.nc``) and ``DWPartials`` (``st.global.v4.f32``) hot in L2 cache.
4. **1-MUFU ``rsqrt.approx.f32`` + 1-cycle ``bf16x2`` bit-unpack + group-inner 1D grid:**
   Compiles once per ``(D, G, flags, dtypes)`` with symbolic ``N`` and ``PB``.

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
    _build_cute_rms_ffi_call,
    _cu_utils,
    _cuda_drv,
    _cute,
    _cutlass,
    _dsl_user_op,
    _dtype_kind,
    _f32_hex,
    _mlir_llvm,
    _require_cutlass_sm100,
    _round_pair_ptx,
    _rsqrt_ieee_ptx,
    _shfl_reduce_sum_ptx,
    _unpack_pair_ptx,
)


def resolve_cute_rms_tiling(group_size: int, n_groups: int = 1) -> tuple[str, int, int]:
    """Return ``(mode, bv, ht)`` for 16-bit CuTe SM100 RMSNorm, or ``("none", 0, 0)``.

    - ``("warp", 128, 1)`` for ``G in {128, 256}`` (requiring ``ng == 1`` or even ``ng`` for ``G==128``);
      ``("warp", 128, 2)`` for ``G == 512``.
    - ``("cta", bv, 1)`` for ``512 < G <= 4096`` with ``G % 8 == 0`` (``bv = round_up_32(G // 8)``).
    - ``("cta", bv, 2)`` for ``4096 < G <= 8192`` with ``G % 8 == 0``.
    """
    g = int(group_size)
    ng = int(n_groups)
    if g <= 0 or (g % 8) != 0 or g > 8192:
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
    if gv <= 512:
        bv = max(64, ((gv + 31) // 32) * 32)
        return "cta", bv, 1
    gv_half = (gv + 1) // 2
    bv = max(128, ((gv_half + 31) // 32) * 32)
    return "cta", bv, 2


def resolve_cute_rms_bwd_blocks(num_rows: int, dim: int, group_size: int) -> int:
    """Choose tail-wave-free 1-wave persistent ``PB`` across 148 B300 SMs for CuTe RMSNorm bwd."""
    nr = int(num_rows)
    d = int(dim)
    g = int(group_size)
    ng = max(1, d // g)
    mode, bv, ht = resolve_cute_rms_tiling(g, ng)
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
    if ht == 1:
        if bv <= 128:
            ctas_per_sm = 6
        elif bv <= 256:
            ctas_per_sm = 4
        elif bv <= 320:
            ctas_per_sm = 3
        else:
            ctas_per_sm = 2
    else:
        ctas_per_sm = 2
    target = 148 * ctas_per_sm
    max_pb = max(1, min(target, (target + ng - 1) // ng))
    return max(1, min(max_pb, nr))


# -----------------------------------------------------------------------------
# PTX code generators (100% bank-conflict-free SoA SMEM + warp-shuffle)
# -----------------------------------------------------------------------------


def _build_load_w_soa_ptx(
    w_kind: int,
    has_offset: bool,
    offset_f: float,
    direct_scale: bool,
    comp_kind: int,
    bv_bytes: int,
) -> str:
    """Load 8 weights for one thread via ``ld.global.nc`` into SoA ``sW[0..7, tid]`` (f32)."""
    lines = ["{", "  .reg .f32 w0, w1, w2, w3, w4, w5, w6, w7;"]
    if w_kind in (1, 2) or (not direct_scale and comp_kind in (1, 2)):
        lines.append("  .reg .b32 _p0, _p1, _p2, _p3, _t0, _t1;")
    if w_kind == 2 or (not direct_scale and comp_kind == 2):
        lines.append("  .reg .b16 _h0, _h1;")

    if w_kind == 0:
        lines.extend(
            [
                "  ld.global.nc.v4.f32 {w0, w1, w2, w3}, [$0];",
                "  ld.global.nc.v4.f32 {w4, w5, w6, w7}, [$0 + 16];",
            ]
        )
    else:
        lines.append("  ld.global.nc.v4.b32 {_p0, _p1, _p2, _p3}, [$0];")
        for i in range(4):
            lines.extend(_unpack_pair_ptx(f"_p{i}", f"w{2 * i}", f"w{2 * i + 1}", w_kind))

    if (not direct_scale) and comp_kind != 0:
        for i in range(4):
            lines.extend(_round_pair_ptx(f"w{2 * i}", f"w{2 * i + 1}", comp_kind))
        if has_offset:
            # Round offset to comp_kind on host via pure NumPy/ml_dtypes (tracer-safe inside jax.jit)
            off_np_dt = np.dtype(jnp.bfloat16) if comp_kind == 1 else np.dtype(np.float16)
            off_hex = _f32_hex(float(np.asarray(offset_f, dtype=off_np_dt).astype(np.float32)))
            for k in range(8):
                lines.append(f"  add.rn.f32 w{k}, w{k}, {off_hex};")
            for i in range(4):
                lines.extend(_round_pair_ptx(f"w{2 * i}", f"w{2 * i + 1}", comp_kind))
    elif has_offset:
        off_hex = _f32_hex(offset_f)
        for k in range(8):
            lines.append(f"  add.rn.f32 w{k}, w{k}, {off_hex};")

    for k in range(8):
        off = k * bv_bytes
        addr = "$1" if off == 0 else f"$1 + {off}"
        lines.append(f"  st.shared::cta.f32 [{addr}], w{k};")
    lines.append("}")
    return "\n".join(lines)


def _build_zero_dw_soa_ptx(ht: int, bv_bytes: int) -> str:
    """Zero ``8 * ht`` SoA floats in ``sDW`` for one thread."""
    lines = ["{", "  .reg .f32 z;", "  mov.f32 z, 0f00000000;"]
    for k in range(8 * ht):
        off = k * bv_bytes
        addr = "$0" if off == 0 else f"$0 + {off}"
        lines.append(f"  st.shared::cta.f32 [{addr}], z;")
    lines.append("}")
    return "\n".join(lines)


def _build_flush_dw_soa_ptx(bv_bytes: int) -> str:
    """Flush 8 SoA floats from ``sDW[0..7, tid]`` to global ``DWPartials`` via ``2 x st.global.v4.f32``."""
    lines = ["{", "  .reg .f32 d0, d1, d2, d3, d4, d5, d6, d7;"]
    for k in range(8):
        off = k * bv_bytes
        addr = "$0" if off == 0 else f"$0 + {off}"
        lines.append(f"  ld.shared::cta.f32 d{k}, [{addr}];")
    lines.extend(
        [
            "  st.global.v4.f32 [$1], {d0, d1, d2, d3};",
            "  st.global.v4.f32 [$1 + 16], {d4, d5, d6, d7};",
            "}",
        ]
    )
    return "\n".join(lines)


def _build_rms_fwd_load_batch_ptx(
    x_kind: int,
    n_rows_batch: int,
    ht: int,
    bv_bytes: int,
    tile_stride_bytes: int,
) -> str:
    """Load ``n_rows_batch`` rows of ``X`` into SoA ``sX``, reduce ``sum(x^2)`` per warp -> ``sWarp``."""
    lines = [
        "{",
        "  .reg .u64 p0, p1, p2, p3, r64;",
        "  .reg .s32 nm1, sr;",
        "  .reg .b32 _sa, _sb, _t0, _t1;",
        "  .reg .f32 _sf, f0, f1;",
        "  .reg .pred pa0, pa1, pl0;",
    ]
    if x_kind == 2:
        lines.append("  .reg .b16 _h0, _h1;")
    for r in range(n_rows_batch):
        lines.append(f"  .reg .b32 x{r}_0, x{r}_1, x{r}_2, x{r}_3;")
        lines.append(f"  .reg .f32 s{r};")
    for r in range(n_rows_batch):
        lines.append(f"  mov.f32 s{r}, 0f00000000;")

    lines.extend(
        [
            "  sub.s32 nm1, $3, 1;",
            "  and.b32 _t0, $6, 1; setp.ne.b32 pa0, _t0, 0;",
        ]
    )
    if ht == 2:
        lines.append("  and.b32 _t1, $6, 2; setp.ne.b32 pa1, _t1, 0;")
    for r in range(n_rows_batch):
        lines.extend(
            [
                f"  add.s32 sr, $2, {r}; min.s32 sr, sr, nm1;",
                "  cvt.u64.s32 r64, sr;",
                f"  mad.lo.u64 p{r}, r64, $1, $0;",
            ]
        )

    # Tile 0: issue all n_rows_batch 128-bit streaming loads back-to-back!
    for r in range(n_rows_batch):
        lines.append(f"  @pa0 ld.global.cs.v4.b32 {{x{r}_0, x{r}_1, x{r}_2, x{r}_3}}, [p{r}];")
    for r in range(n_rows_batch):
        for w in range(4):
            off = (r * 4 + w) * bv_bytes
            addr = "$4" if off == 0 else f"$4 + {off}"
            lines.append(f"  @pa0 st.shared::cta.b32 [{addr}], x{r}_{w};")
            if x_kind == 1:
                lines.extend(
                    [
                        f"  @pa0 shl.b32 _t0, x{r}_{w}, 16; @pa0 mov.b32 f0, _t0;",
                        f"  @pa0 fma.rn.f32 s{r}, f0, f0, s{r};",
                        f"  @pa0 and.b32 _t1, x{r}_{w}, 0xffff0000; @pa0 mov.b32 f1, _t1;",
                        f"  @pa0 fma.rn.f32 s{r}, f1, f1, s{r};",
                    ]
                )
            else:
                lines.extend(
                    [
                        f"  @pa0 mov.b32 {{_h0, _h1}}, x{r}_{w};",
                        "  @pa0 cvt.f32.f16 f0, _h0; @pa0 cvt.f32.f16 f1, _h1;",
                        f"  @pa0 fma.rn.f32 s{r}, f0, f0, s{r}; @pa0 fma.rn.f32 s{r}, f1, f1, s{r};",
                    ]
                )

    if ht == 2:
        sx_t1_base = n_rows_batch * 4 * bv_bytes
        for r in range(n_rows_batch):
            lines.append(f"  @pa1 ld.global.cs.v4.b32 {{x{r}_0, x{r}_1, x{r}_2, x{r}_3}}, [p{r} + {tile_stride_bytes}];")
        for r in range(n_rows_batch):
            for w in range(4):
                off = sx_t1_base + (r * 4 + w) * bv_bytes
                lines.append(f"  @pa1 st.shared::cta.b32 [$4 + {off}], x{r}_{w};")
                if x_kind == 1:
                    lines.extend(
                        [
                            f"  @pa1 shl.b32 _t0, x{r}_{w}, 16; @pa1 mov.b32 f0, _t0;",
                            f"  @pa1 fma.rn.f32 s{r}, f0, f0, s{r};",
                            f"  @pa1 and.b32 _t1, x{r}_{w}, 0xffff0000; @pa1 mov.b32 f1, _t1;",
                            f"  @pa1 fma.rn.f32 s{r}, f1, f1, s{r};",
                        ]
                    )
                else:
                    lines.extend(
                        [
                            f"  @pa1 mov.b32 {{_h0, _h1}}, x{r}_{w};",
                            "  @pa1 cvt.f32.f16 f0, _h0; @pa1 cvt.f32.f16 f1, _h1;",
                            f"  @pa1 fma.rn.f32 s{r}, f0, f0, s{r}; @pa1 fma.rn.f32 s{r}, f1, f1, s{r};",
                        ]
                    )

    # Full-warp butterfly reduction across all 32 lanes (100% converged) -> lane 0 writes sWarp.
    lines.append("  setp.eq.s32 pl0, $7, 0;")
    for r in range(n_rows_batch):
        lines.extend(_shfl_reduce_sum_ptx(f"s{r}", width=32))
        w_off = r * 64  # 16 floats * 4B per row slot in sWarp
        addr = "$5" if w_off == 0 else f"$5 + {w_off}"
        lines.append(f"  @pl0 st.shared::cta.f32 [{addr}], s{r};")
    lines.append("}")
    return "\n".join(lines)


def _build_rms_fwd_store_batch_ptx(
    x_kind: int,
    out_kind: int,
    n_rows_batch: int,
    ht: int,
    num_warps: int,
    bv_bytes: int,
    out_tile_stride_bytes: int,
    has_weight: bool,
    direct_scale: bool,
    comp_kind: int,
    save_rstd: bool,
    inv_g_hex: str,
    eps_hex: str,
) -> str:
    """Broadcast-reduce ``sWarp``, compute ``rsqrt.approx.f32``, normalize ``sX * sW``, store ``Out``."""
    lines = [
        "{",
        "  .reg .u64 p_o, p_r, r64;",
        "  .reg .s32 r_cur;",
        "  .reg .b32 x0, x1, x2, x3, _t0, _t1;",
        "  .reg .f32 f0, f1, tmp;",
        "  .reg .pred pa0, pa1, pr, pt0;",
    ]
    if x_kind == 2 or out_kind == 2 or (not direct_scale and comp_kind == 2):
        lines.append("  .reg .b16 _h0, _h1;")
    if has_weight:
        lines.append("  .reg .f32 w0, w1, w2, w3, w4, w5, w6, w7;")
    if out_kind == 0:
        lines.append("  .reg .f32 o0, o1, o2, o3, o4, o5, o6, o7;")
    for r in range(n_rows_batch):
        lines.append(f"  .reg .f32 inv{r};")

    # Broadcast sum over NUM_WARPS from sWarp (zero bank conflicts — uniform addr across warp!).
    for r in range(n_rows_batch):
        r_off = r * 64
        lines.append(f"  ld.shared::cta.f32 inv{r}, [$8 + {r_off}];" if r_off else f"  ld.shared::cta.f32 inv{r}, [$8];")
        for w_i in range(1, num_warps):
            lines.append(f"  ld.shared::cta.f32 tmp, [$8 + {r_off + w_i * 4}];")
            lines.append(f"  add.rn.f32 inv{r}, inv{r}, tmp;")
        lines.append(f"  fma.rn.f32 inv{r}, inv{r}, {inv_g_hex}, {eps_hex};")
        lines.extend(_rsqrt_ieee_ptx(f"inv{r}", "f0", "f1"))

    if save_rstd:
        lines.append("  setp.eq.s32 pt0, $10, 0;")
        for r in range(n_rows_batch):
            lines.extend(
                [
                    f"  add.s32 r_cur, $4, {r};",
                    "  setp.lt.s32 pr, r_cur, $5; and.pred pr, pr, pt0;",
                    "  @pr cvt.u64.s32 r64, r_cur;",
                    "  @pr mad.lo.u64 p_r, r64, $3, $2;",
                    f"  @pr st.global.f32 [p_r], inv{r};",
                ]
            )

    lines.append("  and.b32 _t0, $9, 1; setp.ne.b32 pa0, _t0, 0;")
    if ht == 2:
        lines.append("  and.b32 _t1, $9, 2; setp.ne.b32 pa1, _t1, 0;")

    def _emit_tile(t_idx: int, pred_reg: str):
        sw_base_off = t_idx * 8 * bv_bytes
        sx_base_off = t_idx * n_rows_batch * 4 * bv_bytes
        out_add = t_idx * out_tile_stride_bytes
        if has_weight:
            for k in range(8):
                off = sw_base_off + k * bv_bytes
                addr = "$7" if off == 0 else f"$7 + {off}"
                lines.append(f"  @{pred_reg} ld.shared::cta.f32 w{k}, [{addr}];")
        for r in range(n_rows_batch):
            lines.extend(
                [
                    f"  add.s32 r_cur, $4, {r};",
                    f"  setp.lt.s32 pr, r_cur, $5; and.pred pr, pr, {pred_reg};",
                    "  @pr cvt.u64.s32 r64, r_cur;",
                    "  @pr mad.lo.u64 p_o, r64, $1, $0;",
                ]
            )
            if out_add:
                lines.append(f"  @pr add.u64 p_o, p_o, {out_add};")
            for w in range(4):
                off = sx_base_off + (r * 4 + w) * bv_bytes
                addr = "$6" if off == 0 else f"$6 + {off}"
                lines.append(f"  @pr ld.shared::cta.b32 x{w}, [{addr}];")
            for w in range(4):
                if x_kind == 1:
                    lines.extend(
                        [
                            f"  @pr shl.b32 _t0, x{w}, 16; @pr mov.b32 f0, _t0;",
                            f"  @pr and.b32 _t1, x{w}, 0xffff0000; @pr mov.b32 f1, _t1;",
                        ]
                    )
                else:
                    lines.extend(
                        [
                            f"  @pr mov.b32 {{_h0, _h1}}, x{w};",
                            "  @pr cvt.f32.f16 f0, _h0; @pr cvt.f32.f16 f1, _h1;",
                        ]
                    )
                lines.append(f"  @pr mul.rn.f32 f0, f0, inv{r}; @pr mul.rn.f32 f1, f1, inv{r};")
                if (not direct_scale) and comp_kind != 0:
                    for rl in _round_pair_ptx("f0", "f1", comp_kind):
                        lines.append(f"  @pr {rl.strip()}")
                if has_weight:
                    lines.append(f"  @pr mul.rn.f32 f0, f0, w{2 * w}; @pr mul.rn.f32 f1, f1, w{2 * w + 1};")
                    if (not direct_scale) and comp_kind != 0:
                        for rl in _round_pair_ptx("f0", "f1", comp_kind):
                            lines.append(f"  @pr {rl.strip()}")
                if out_kind == 0:
                    lines.append(f"  @pr mov.f32 o{2 * w}, f0; @pr mov.f32 o{2 * w + 1}, f1;")
                elif out_kind == 1:
                    lines.append(f"  @pr cvt.rn.bf16x2.f32 x{w}, f1, f0;")
                else:
                    lines.append(f"  @pr cvt.rn.f16x2.f32 x{w}, f1, f0;")
            if out_kind == 0:
                lines.extend(
                    [
                        "  @pr st.global.cs.v4.f32 [p_o], {o0, o1, o2, o3};",
                        "  @pr st.global.cs.v4.f32 [p_o + 16], {o4, o5, o6, o7};",
                    ]
                )
            else:
                lines.append("  @pr st.global.cs.v4.b32 [p_o], {x0, x1, x2, x3};")

    _emit_tile(0, "pa0")
    if ht == 2:
        _emit_tile(1, "pa1")
    lines.append("}")
    return "\n".join(lines)


def _build_rms_bwd_ht1_fused_loop_ptx(
    x_kind: int,
    w_kind: int,
    dy_kind: int,
    gv: int,
    bv: int,
    num_warps: int,
    x_row_bytes: int,
    dy_row_bytes: int,
    rstd_row_bytes: int,
    has_weight: bool,
    has_offset: bool,
    offset_f: float,
    inv_g_hex: str,
) -> str:
    """Single-PTX ultra-low-register persistent ``HT=1`` CTA ``RMSNorm`` backward loop (128 B SMEM).

    Uses a 1-row loop with packed 16-bit weights (``wp0..wp3``) and 35 live regs
    across ``bar.sync 0`` (``<= 56`` regs/thread total vs ``~96`` regs in the
    paired-row loop), unlocking 2-4 resident CTAs/SM (704-1024 active threads/SM)
    with zero tail waves across ``G in {2048, 2304, 2560, 2688, 3072, 4096}``.

    Operands:
        ``$0`` (l): ``x_ptr`` = ``&X[r_start, g_idx, tid*8]``
        ``$1`` (l): ``dy_ptr`` = ``&DY[r_start, g_idx, tid*8]``
        ``$2`` (l): ``dx_ptr`` = ``&DX[r_start, g_idx, tid*8]``
        ``$3`` (l): ``rstd_ptr`` = ``&Rstd[r_start, g_idx]``
        ``$4`` (l): ``w_ptr`` = ``&Weight[g_idx, tid*8]``
        ``$5`` (l): ``dw_ptr`` = ``&DWPartials[bx, g_idx, tid*8]``
        ``$6`` (r): ``s_warp_base``
        ``$7`` (r): ``tidx``
        ``$8`` (r): ``r_cnt`` (uniform across CTA)
    """
    exact = int(gv) == int(bv)
    packed_w = has_weight and (w_kind in (1, 2))
    p = "" if exact else "@pa "
    off_hex = _f32_hex(offset_f) if (has_weight and has_offset) else ""
    uid = f"r1_{x_kind}_{w_kind}_{dy_kind}_{gv}_{num_warps}_{x_row_bytes}_{int(has_weight)}_{int(has_offset)}"
    lines = [
        "{",
        "  .reg .u64 px, pdy, pdx, pr;",
        "  .reg .u32 rem, ping, sw_ping, sw_slot, warp_off;",
        "  .reg .b32 x0, x1, x2, x3, _sa, _sb, _t0, _t1;",
        "  .reg .f32 fx0, fx1, fdy0, fdy1, xh0, xh1, rstd0, dot0, _sf, tmp;",
        "  .reg .pred pl0, p_gt0;" if exact else "  .reg .pred pa, pl0, p_gt0;",
    ]
    if dy_kind == 0:
        lines.append("  .reg .f32 y0, y1, y2, y3, y4, y5, y6, y7;")
    else:
        lines.append("  .reg .b32 y0, y1, y2, y3;")
    if x_kind == 2 or dy_kind == 2 or (has_weight and w_kind == 2):
        lines.append("  .reg .b16 _h0, _h1;")
    if has_weight:
        lines.append("  .reg .f32 dw0, dw1, dw2, dw3, dw4, dw5, dw6, dw7;")
        if packed_w:
            lines.append("  .reg .b32 wp0, wp1, wp2, wp3;")
            lines.append("  .reg .f32 fw0, fw1;")
        else:
            lines.append("  .reg .f32 w0, w1, w2, w3, w4, w5, w6, w7;")

    if not exact:
        lines.append(f"  setp.lt.s32 pa, $7, {int(gv)};")
    lines.extend(
        [
            "  and.b32 _t0, $7, 31;",
            "  setp.eq.b32 pl0, _t0, 0;",
            "  shr.u32 warp_off, $7, 5;",
            "  shl.b32 warp_off, warp_off, 2;",
            "  mov.u64 px, $0;",
            "  mov.u64 pdy, $1;",
            "  mov.u64 pdx, $2;",
            "  mov.u64 pr, $3;",
            "  mov.u32 rem, $8;",
            "  mov.u32 ping, 0;",
        ]
    )

    if has_weight:
        if packed_w:
            lines.append(f"  {p}ld.global.nc.v4.b32 {{wp0, wp1, wp2, wp3}}, [$4];")
        else:
            lines.extend(
                [
                    f"  {p}ld.global.nc.v4.f32 {{w0, w1, w2, w3}}, [$4];",
                    f"  {p}ld.global.nc.v4.f32 {{w4, w5, w6, w7}}, [$4 + 16];",
                ]
            )
            if has_offset:
                for k in range(8):
                    lines.append(f"  {p}add.rn.f32 w{k}, w{k}, {off_hex};")
        for k in range(8):
            lines.append(f"  mov.f32 dw{k}, 0f00000000;")

    def _emit_scale_dy(w_idx: int):
        if not has_weight:
            return
        if packed_w:
            for ul in _unpack_pair_ptx(f"wp{w_idx}", "fw0", "fw1", w_kind):
                lines.append(f"  {p}{ul.strip()}")
            if has_offset:
                lines.append(f"  {p}add.rn.f32 fw0, fw0, {off_hex};")
                lines.append(f"  {p}add.rn.f32 fw1, fw1, {off_hex};")
            lines.append(f"  {p}mul.rn.f32 fdy0, fdy0, fw0;")
            lines.append(f"  {p}mul.rn.f32 fdy1, fdy1, fw1;")
        else:
            lines.append(f"  {p}mul.rn.f32 fdy0, fdy0, w{2 * w_idx};")
            lines.append(f"  {p}mul.rn.f32 fdy1, fdy1, w{2 * w_idx + 1};")

    lines.extend(
        [
            f"L_row_{uid}:",
            "  setp.gt.u32 p_gt0, rem, 0;",
            f"  @!p_gt0 bra L_done_{uid};",
            "  ld.global.nc.f32 rstd0, [pr];",
            f"  {p}ld.global.cs.v4.b32 {{x0, x1, x2, x3}}, [px];",
        ]
    )
    if dy_kind == 0:
        lines.extend(
            [
                f"  {p}ld.global.cs.v4.f32 {{y0, y1, y2, y3}}, [pdy];",
                f"  {p}ld.global.cs.v4.f32 {{y4, y5, y6, y7}}, [pdy + 16];",
            ]
        )
    else:
        lines.append(f"  {p}ld.global.cs.v4.b32 {{y0, y1, y2, y3}}, [pdy];")
    lines.append("  mov.f32 dot0, 0f00000000;")

    # Phase 1: accumulate dW and per-thread dot(dy * w, x_hat)
    for w in range(4):
        for ul in _unpack_pair_ptx(f"x{w}", "fx0", "fx1", x_kind):
            lines.append(f"  {p}{ul.strip()}")
        if dy_kind == 0:
            lines.append(f"  {p}mov.f32 fdy0, y{2 * w};")
            lines.append(f"  {p}mov.f32 fdy1, y{2 * w + 1};")
        else:
            for ul in _unpack_pair_ptx(f"y{w}", "fdy0", "fdy1", dy_kind):
                lines.append(f"  {p}{ul.strip()}")
        lines.append(f"  {p}mul.rn.f32 xh0, fx0, rstd0;")
        lines.append(f"  {p}mul.rn.f32 xh1, fx1, rstd0;")
        if has_weight:
            lines.append(f"  {p}fma.rn.f32 dw{2 * w}, fdy0, xh0, dw{2 * w};")
            lines.append(f"  {p}fma.rn.f32 dw{2 * w + 1}, fdy1, xh1, dw{2 * w + 1};")
            _emit_scale_dy(w)
        lines.append(f"  {p}fma.rn.f32 dot0, fdy0, xh0, dot0;")
        lines.append(f"  {p}fma.rn.f32 dot0, fdy1, xh1, dot0;")

    # Converged warp-shuffle + 1-barrier double-buffered sWarp broadcast
    lines.extend(_shfl_reduce_sum_ptx("dot0", width=32))
    lines.extend(
        [
            "  add.u32 sw_ping, $6, ping;",
            "  add.u32 sw_slot, sw_ping, warp_off;",
            "  @pl0 st.shared::cta.f32 [sw_slot], dot0;",
            "  bar.sync 0;",
            "  ld.shared::cta.f32 dot0, [sw_ping];",
        ]
    )
    for w_i in range(1, num_warps):
        lines.append(f"  ld.shared::cta.f32 tmp, [sw_ping + {w_i * 4}];")
        lines.append("  add.rn.f32 dot0, dot0, tmp;")
    lines.append(f"  mul.rn.f32 dot0, dot0, {inv_g_hex};")

    # Phase 2: compute DX directly in registers and stream-store
    for w in range(4):
        for ul in _unpack_pair_ptx(f"x{w}", "fx0", "fx1", x_kind):
            lines.append(f"  {p}{ul.strip()}")
        if dy_kind == 0:
            lines.append(f"  {p}mov.f32 fdy0, y{2 * w};")
            lines.append(f"  {p}mov.f32 fdy1, y{2 * w + 1};")
        else:
            for ul in _unpack_pair_ptx(f"y{w}", "fdy0", "fdy1", dy_kind):
                lines.append(f"  {p}{ul.strip()}")
        lines.append(f"  {p}mul.rn.f32 xh0, fx0, rstd0;")
        lines.append(f"  {p}mul.rn.f32 xh1, fx1, rstd0;")
        _emit_scale_dy(w)
        lines.extend(
            [
                f"  {p}neg.f32 xh0, xh0;",
                f"  {p}neg.f32 xh1, xh1;",
                f"  {p}fma.rn.f32 fx0, xh0, dot0, fdy0;",
                f"  {p}fma.rn.f32 fx1, xh1, dot0, fdy1;",
                f"  {p}mul.rn.f32 fx0, fx0, rstd0;",
                f"  {p}mul.rn.f32 fx1, fx1, rstd0;",
            ]
        )
        if x_kind == 1:
            lines.append(f"  {p}cvt.rn.bf16x2.f32 x{w}, fx1, fx0;")
        else:
            lines.append(f"  {p}cvt.rn.f16x2.f32 x{w}, fx1, fx0;")
    lines.extend(
        [
            f"  {p}st.global.cs.v4.b32 [pdx], {{x0, x1, x2, x3}};",
            f"  add.u64 px, px, {x_row_bytes};",
            f"  add.u64 pdy, pdy, {dy_row_bytes};",
            f"  add.u64 pdx, pdx, {x_row_bytes};",
            f"  add.u64 pr, pr, {rstd_row_bytes};",
            "  xor.b32 ping, ping, 64;",
            "  sub.u32 rem, rem, 1;",
            f"  bra L_row_{uid};",
            f"L_done_{uid}:",
        ]
    )
    if has_weight:
        lines.extend(
            [
                f"  {p}st.global.v4.f32 [$5], {{dw0, dw1, dw2, dw3}};",
                f"  {p}st.global.v4.f32 [$5 + 16], {{dw4, dw5, dw6, dw7}};",
            ]
        )
    lines.append("}")
    return "\n".join(lines)


def _build_rms_bwd_phase1_ptx(
    x_kind: int,
    dy_kind: int,
    n_rows_step: int,
    ht: int,
    bv_bytes: int,
    x_tile_stride: int,
    dy_tile_stride: int,
    has_weight: bool,
) -> str:
    """Load ``X, DY`` into SoA ``sXY``, accumulate ``sDW``, warp-reduce ``dot`` -> ``sWarp``.

    Operands:
        ``$0`` (l): ``x_base_ptr`` = ``&X[r0, g_idx, v0, 0]``
        ``$1`` (l): ``dy_base_ptr`` = ``&DY[r0, g_idx, v0, 0]``
        ``$2`` (l): ``x_row_stride``
        ``$3`` (l): ``dy_row_stride``
        ``$4`` (f): ``rstd0``
        ``$5`` (f): ``rstd1`` (unused when ``n_rows_step == 1``)
        ``$6`` (r): ``s_xy_thr``
        ``$7`` (r): ``s_w_thr``
        ``$8`` (r): ``s_dw_thr``
        ``$9`` (r): ``s_warp_slot``
        ``$10`` (r): ``active_mask``
        ``$11`` (r): ``lane_id``
    """
    dy_words = 8 if dy_kind == 0 else 4
    row_words = 4 + dy_words
    lines = [
        "{",
        "  .reg .u64 px, pdy;",
        "  .reg .b32 x0, x1, x2, x3, _sa, _sb, _t0, _t1;",
        "  .reg .f32 fx0, fx1, fdy0, fdy1, xh0, xh1, _sf;",
        "  .reg .pred pa0, pa1, pl0;",
    ]
    if x_kind == 2 or dy_kind == 2:
        lines.append("  .reg .b16 _h0, _h1;")
    if dy_kind == 0:
        lines.append("  .reg .f32 y0, y1, y2, y3, y4, y5, y6, y7;")
    else:
        lines.append("  .reg .b32 y0, y1, y2, y3;")
    if has_weight:
        lines.append("  .reg .f32 w0, w1, w2, w3, w4, w5, w6, w7;")
        lines.append("  .reg .f32 dw0, dw1, dw2, dw3, dw4, dw5, dw6, dw7;")
    for r in range(n_rows_step):
        lines.append(f"  .reg .f32 dot{r};")
    for r in range(n_rows_step):
        lines.append(f"  mov.f32 dot{r}, 0f00000000;")

    lines.append("  and.b32 _t0, $10, 1; setp.ne.b32 pa0, _t0, 0;")
    if ht == 2:
        lines.append("  and.b32 _t1, $10, 2; setp.ne.b32 pa1, _t1, 0;")

    def _emit_tile(t_idx: int, pred_reg: str):
        sw_base = t_idx * 8 * bv_bytes
        sxy_tile_base = t_idx * n_rows_step * row_words * bv_bytes
        x_t_off = t_idx * x_tile_stride
        dy_t_off = t_idx * dy_tile_stride
        if has_weight:
            for k in range(8):
                off = sw_base + k * bv_bytes
                addr_w = "$7" if off == 0 else f"$7 + {off}"
                addr_d = "$8" if off == 0 else f"$8 + {off}"
                lines.append(f"  @{pred_reg} ld.shared::cta.f32 w{k}, [{addr_w}];")
                lines.append(f"  @{pred_reg} ld.shared::cta.f32 dw{k}, [{addr_d}];")

        for r in range(n_rows_step):
            rstd_op = "$4" if r == 0 else "$5"
            if r == 0:
                lines.append(
                    f"  @{pred_reg} add.u64 px, $0, {x_t_off};" if x_t_off else f"  @{pred_reg} mov.u64 px, $0;"
                )
                lines.append(
                    f"  @{pred_reg} add.u64 pdy, $1, {dy_t_off};" if dy_t_off else f"  @{pred_reg} mov.u64 pdy, $1;"
                )
            else:
                lines.append(f"  @{pred_reg} add.u64 px, $0, $2;")
                lines.append(f"  @{pred_reg} add.u64 pdy, $1, $3;")
                if x_t_off:
                    lines.append(f"  @{pred_reg} add.u64 px, px, {x_t_off};")
                if dy_t_off:
                    lines.append(f"  @{pred_reg} add.u64 pdy, pdy, {dy_t_off};")

            lines.append(f"  @{pred_reg} ld.global.cs.v4.b32 {{x0, x1, x2, x3}}, [px];")
            if dy_kind == 0:
                lines.extend(
                    [
                        f"  @{pred_reg} ld.global.cs.v4.f32 {{y0, y1, y2, y3}}, [pdy];",
                        f"  @{pred_reg} ld.global.cs.v4.f32 {{y4, y5, y6, y7}}, [pdy + 16];",
                    ]
                )
            else:
                lines.append(f"  @{pred_reg} ld.global.cs.v4.b32 {{y0, y1, y2, y3}}, [pdy];")

            r_base_off = sxy_tile_base + r * row_words * bv_bytes
            for w in range(4):
                off_x = r_base_off + w * bv_bytes
                lines.append(
                    f"  @{pred_reg} st.shared::cta.b32 [$6 + {off_x}], x{w};"
                    if off_x
                    else f"  @{pred_reg} st.shared::cta.b32 [$6], x{w};"
                )
            if dy_kind == 0:
                for k in range(8):
                    off_y = r_base_off + (4 + k) * bv_bytes
                    lines.append(f"  @{pred_reg} st.shared::cta.f32 [$6 + {off_y}], y{k};")
            else:
                for w in range(4):
                    off_y = r_base_off + (4 + w) * bv_bytes
                    lines.append(f"  @{pred_reg} st.shared::cta.b32 [$6 + {off_y}], y{w};")

            for w in range(4):
                if x_kind == 1:
                    lines.extend(
                        [
                            f"  @{pred_reg} shl.b32 _t0, x{w}, 16; @{pred_reg} mov.b32 fx0, _t0;",
                            f"  @{pred_reg} and.b32 _t1, x{w}, 0xffff0000; @{pred_reg} mov.b32 fx1, _t1;",
                        ]
                    )
                else:
                    lines.extend(
                        [
                            f"  @{pred_reg} mov.b32 {{_h0, _h1}}, x{w};",
                            f"  @{pred_reg} cvt.f32.f16 fx0, _h0; @{pred_reg} cvt.f32.f16 fx1, _h1;",
                        ]
                    )
                if dy_kind == 0:
                    lines.append(f"  @{pred_reg} mov.f32 fdy0, y{2 * w}; @{pred_reg} mov.f32 fdy1, y{2 * w + 1};")
                elif dy_kind == 1:
                    lines.extend(
                        [
                            f"  @{pred_reg} shl.b32 _t0, y{w}, 16; @{pred_reg} mov.b32 fdy0, _t0;",
                            f"  @{pred_reg} and.b32 _t1, y{w}, 0xffff0000; @{pred_reg} mov.b32 fdy1, _t1;",
                        ]
                    )
                else:
                    lines.extend(
                        [
                            f"  @{pred_reg} mov.b32 {{_h0, _h1}}, y{w};",
                            f"  @{pred_reg} cvt.f32.f16 fdy0, _h0; @{pred_reg} cvt.f32.f16 fdy1, _h1;",
                        ]
                    )
                lines.append(
                    f"  @{pred_reg} mul.rn.f32 xh0, fx0, {rstd_op}; @{pred_reg} mul.rn.f32 xh1, fx1, {rstd_op};"
                )
                if has_weight:
                    lines.extend(
                        [
                            f"  @{pred_reg} fma.rn.f32 dw{2 * w}, fdy0, xh0, dw{2 * w};",
                            f"  @{pred_reg} fma.rn.f32 dw{2 * w + 1}, fdy1, xh1, dw{2 * w + 1};",
                            f"  @{pred_reg} mul.rn.f32 fdy0, fdy0, w{2 * w};",
                            f"  @{pred_reg} mul.rn.f32 fdy1, fdy1, w{2 * w + 1};",
                        ]
                    )
                lines.extend(
                    [
                        f"  @{pred_reg} fma.rn.f32 dot{r}, fdy0, xh0, dot{r};",
                        f"  @{pred_reg} fma.rn.f32 dot{r}, fdy1, xh1, dot{r};",
                    ]
                )

        if has_weight:
            for k in range(8):
                off = sw_base + k * bv_bytes
                addr_d = "$8" if off == 0 else f"$8 + {off}"
                lines.append(f"  @{pred_reg} st.shared::cta.f32 [{addr_d}], dw{k};")

    _emit_tile(0, "pa0")
    if ht == 2:
        _emit_tile(1, "pa1")

    lines.append("  setp.eq.s32 pl0, $11, 0;")
    for r in range(n_rows_step):
        lines.extend(_shfl_reduce_sum_ptx(f"dot{r}", width=32))
        w_off = r * 64
        addr = "$9" if w_off == 0 else f"$9 + {w_off}"
        lines.append(f"  @pl0 st.shared::cta.f32 [{addr}], dot{r};")
    lines.append("}")
    return "\n".join(lines)


def _build_rms_bwd_phase2_ptx(
    x_kind: int,
    dy_kind: int,
    n_rows_step: int,
    ht: int,
    num_warps: int,
    bv_bytes: int,
    x_tile_stride: int,
    has_weight: bool,
    inv_g_hex: str,
) -> str:
    """Broadcast-reduce ``sWarp``, compute ``DX`` from SMEM ``sXY/sW``, stream-store ``DX``.

    Operands:
        ``$0`` (l): ``dx_base_ptr`` = ``&DX[r0, g_idx, v0, 0]``
        ``$1`` (l): ``x_row_stride``
        ``$2`` (f): ``rstd0``
        ``$3`` (f): ``rstd1``
        ``$4`` (r): ``s_xy_thr``
        ``$5`` (r): ``s_w_thr``
        ``$6`` (r): ``s_warp_base``
        ``$7`` (r): ``active_mask``
    """
    dy_words = 8 if dy_kind == 0 else 4
    row_words = 4 + dy_words
    lines = [
        "{",
        "  .reg .u64 pdx;",
        "  .reg .b32 x0, x1, x2, x3, _t0, _t1;",
        "  .reg .f32 fx0, fx1, fdy0, fdy1, xh0, xh1, dx0, dx1, tmp;",
        "  .reg .pred pa0, pa1;",
    ]
    if x_kind == 2 or dy_kind == 2:
        lines.append("  .reg .b16 _h0, _h1;")
    if dy_kind == 0:
        lines.append("  .reg .f32 y0, y1, y2, y3, y4, y5, y6, y7;")
    else:
        lines.append("  .reg .b32 y0, y1, y2, y3;")
    if has_weight:
        lines.append("  .reg .f32 w0, w1, w2, w3, w4, w5, w6, w7;")
    for r in range(n_rows_step):
        lines.append(f"  .reg .f32 c1_{r};")

    for r in range(n_rows_step):
        r_off = r * 64
        lines.append(f"  ld.shared::cta.f32 c1_{r}, [$6 + {r_off}];" if r_off else f"  ld.shared::cta.f32 c1_{r}, [$6];")
        for w_i in range(1, num_warps):
            lines.append(f"  ld.shared::cta.f32 tmp, [$6 + {r_off + w_i * 4}];")
            lines.append(f"  add.rn.f32 c1_{r}, c1_{r}, tmp;")
        lines.append(f"  mul.rn.f32 c1_{r}, c1_{r}, {inv_g_hex};")

    lines.append("  and.b32 _t0, $7, 1; setp.ne.b32 pa0, _t0, 0;")
    if ht == 2:
        lines.append("  and.b32 _t1, $7, 2; setp.ne.b32 pa1, _t1, 0;")

    def _emit_tile(t_idx: int, pred_reg: str):
        sw_base = t_idx * 8 * bv_bytes
        sxy_tile_base = t_idx * n_rows_step * row_words * bv_bytes
        x_t_off = t_idx * x_tile_stride
        if has_weight:
            for k in range(8):
                off = sw_base + k * bv_bytes
                addr_w = "$5" if off == 0 else f"$5 + {off}"
                lines.append(f"  @{pred_reg} ld.shared::cta.f32 w{k}, [{addr_w}];")
        for r in range(n_rows_step):
            rstd_op = "$2" if r == 0 else "$3"
            r_base_off = sxy_tile_base + r * row_words * bv_bytes
            if r == 0:
                lines.append(
                    f"  @{pred_reg} add.u64 pdx, $0, {x_t_off};" if x_t_off else f"  @{pred_reg} mov.u64 pdx, $0;"
                )
            else:
                lines.append(f"  @{pred_reg} add.u64 pdx, $0, $1;")
                if x_t_off:
                    lines.append(f"  @{pred_reg} add.u64 pdx, pdx, {x_t_off};")
            for w in range(4):
                off_x = r_base_off + w * bv_bytes
                lines.append(
                    f"  @{pred_reg} ld.shared::cta.b32 x{w}, [$4 + {off_x}];"
                    if off_x
                    else f"  @{pred_reg} ld.shared::cta.b32 x{w}, [$4];"
                )
            if dy_kind == 0:
                for k in range(8):
                    off_y = r_base_off + (4 + k) * bv_bytes
                    lines.append(f"  @{pred_reg} ld.shared::cta.f32 y{k}, [$4 + {off_y}];")
            else:
                for w in range(4):
                    off_y = r_base_off + (4 + w) * bv_bytes
                    lines.append(f"  @{pred_reg} ld.shared::cta.b32 y{w}, [$4 + {off_y}];")

            for w in range(4):
                if x_kind == 1:
                    lines.extend(
                        [
                            f"  @{pred_reg} shl.b32 _t0, x{w}, 16; @{pred_reg} mov.b32 fx0, _t0;",
                            f"  @{pred_reg} and.b32 _t1, x{w}, 0xffff0000; @{pred_reg} mov.b32 fx1, _t1;",
                        ]
                    )
                else:
                    lines.extend(
                        [
                            f"  @{pred_reg} mov.b32 {{_h0, _h1}}, x{w};",
                            f"  @{pred_reg} cvt.f32.f16 fx0, _h0; @{pred_reg} cvt.f32.f16 fx1, _h1;",
                        ]
                    )
                if dy_kind == 0:
                    lines.append(f"  @{pred_reg} mov.f32 fdy0, y{2 * w}; @{pred_reg} mov.f32 fdy1, y{2 * w + 1};")
                elif dy_kind == 1:
                    lines.extend(
                        [
                            f"  @{pred_reg} shl.b32 _t0, y{w}, 16; @{pred_reg} mov.b32 fdy0, _t0;",
                            f"  @{pred_reg} and.b32 _t1, y{w}, 0xffff0000; @{pred_reg} mov.b32 fdy1, _t1;",
                        ]
                    )
                else:
                    lines.extend(
                        [
                            f"  @{pred_reg} mov.b32 {{_h0, _h1}}, y{w};",
                            f"  @{pred_reg} cvt.f32.f16 fdy0, _h0; @{pred_reg} cvt.f32.f16 fdy1, _h1;",
                        ]
                    )
                lines.append(
                    f"  @{pred_reg} mul.rn.f32 xh0, fx0, {rstd_op}; @{pred_reg} mul.rn.f32 xh1, fx1, {rstd_op};"
                )
                if has_weight:
                    lines.append(f"  @{pred_reg} mul.rn.f32 fdy0, fdy0, w{2 * w};")
                    lines.append(f"  @{pred_reg} mul.rn.f32 fdy1, fdy1, w{2 * w + 1};")
                lines.extend(
                    [
                        f"  @{pred_reg} neg.f32 xh0, xh0; @{pred_reg} neg.f32 xh1, xh1;",
                        f"  @{pred_reg} fma.rn.f32 dx0, xh0, c1_{r}, fdy0;",
                        f"  @{pred_reg} fma.rn.f32 dx1, xh1, c1_{r}, fdy1;",
                        f"  @{pred_reg} mul.rn.f32 dx0, dx0, {rstd_op};",
                        f"  @{pred_reg} mul.rn.f32 dx1, dx1, {rstd_op};",
                    ]
                )
                if x_kind == 1:
                    lines.append(f"  @{pred_reg} cvt.rn.bf16x2.f32 x{w}, dx1, dx0;")
                else:
                    lines.append(f"  @{pred_reg} cvt.rn.f16x2.f32 x{w}, dx1, dx0;")
            lines.append(f"  @{pred_reg} st.global.cs.v4.b32 [pdx], {{x0, x1, x2, x3}};")

    _emit_tile(0, "pa0")
    if ht == 2:
        _emit_tile(1, "pa1")
    lines.append("}")
    return "\n".join(lines)


def _build_rms_warp_fwd_row_ptx(
    x_kind: int,
    out_kind: int,
    ht: int,
    shfl_width: int,
    bv_bytes: int,
    has_weight: bool,
    direct_scale: bool,
    comp_kind: int,
    save_rstd: bool,
    inv_g_hex: str,
    eps_hex: str,
) -> str:
    """Zero-barrier half-warp/warp ``RMSNorm`` forward for one row (``G in {128, 256, 512}``).

    Operands:
        ``$0`` (l): ``x_ptr``
        ``$1`` (l): ``o_ptr``
        ``$2`` (l): ``rstd_ptr``
        ``$3`` (r): ``s_w_thr``
        ``$4`` (r): ``valid_row`` (0 or 1)
        ``$5`` (r): ``is_leader`` (1 if lane_in_group == 0)
    """
    lines = [
        "{",
        "  .reg .b32 x0, x1, x2, x3, _sa, _sb, _t0, _t1;",
        "  .reg .f32 f0, f1, _sf, s, inv;",
        "  .reg .pred pv, pl;",
    ]
    if ht == 2:
        lines.append("  .reg .b32 y0, y1, y2, y3;")
    if x_kind == 2 or out_kind == 2 or (not direct_scale and comp_kind == 2):
        lines.append("  .reg .b16 _h0, _h1;")
    if has_weight:
        lines.append("  .reg .f32 w0, w1;")
    if out_kind == 0:
        lines.append("  .reg .f32 o0, o1, o2, o3, o4, o5, o6, o7;")

    lines.extend(
        [
            "  setp.ne.s32 pv, $4, 0;",
            "  mov.f32 s, 0f00000000;",
            "  @pv ld.global.cs.v4.b32 {x0, x1, x2, x3}, [$0];",
        ]
    )
    if ht == 2:
        lines.append("  @pv ld.global.cs.v4.b32 {y0, y1, y2, y3}, [$0 + 512];")

    for pfx in ("x", "y") if ht == 2 else ("x",):
        for w in range(4):
            if x_kind == 1:
                lines.extend(
                    [
                        f"  @pv shl.b32 _t0, {pfx}{w}, 16; @pv mov.b32 f0, _t0; @pv fma.rn.f32 s, f0, f0, s;",
                        f"  @pv and.b32 _t1, {pfx}{w}, 0xffff0000; @pv mov.b32 f1, _t1; @pv fma.rn.f32 s, f1, f1, s;",
                    ]
                )
            else:
                lines.extend(
                    [
                        f"  @pv mov.b32 {{_h0, _h1}}, {pfx}{w};",
                        "  @pv cvt.f32.f16 f0, _h0; @pv cvt.f32.f16 f1, _h1;",
                        "  @pv fma.rn.f32 s, f0, f0, s; @pv fma.rn.f32 s, f1, f1, s;",
                    ]
                )

    lines.extend(_shfl_reduce_sum_ptx("s", width=shfl_width))
    lines.append(f"  fma.rn.f32 inv, s, {inv_g_hex}, {eps_hex};")
    lines.extend(_rsqrt_ieee_ptx("inv", "f0", "f1"))
    if save_rstd:
        lines.extend(
            [
                "  setp.ne.s32 pl, $5, 0; and.pred pl, pl, pv;",
                "  @pl st.global.f32 [$2], inv;",
            ]
        )

    for t_idx, pfx in enumerate(("x", "y") if ht == 2 else ("x",)):
        sw_base = t_idx * 8 * bv_bytes
        for w in range(4):
            if x_kind == 1:
                lines.extend(
                    [
                        f"  @pv shl.b32 _t0, {pfx}{w}, 16; @pv mov.b32 f0, _t0;",
                        f"  @pv and.b32 _t1, {pfx}{w}, 0xffff0000; @pv mov.b32 f1, _t1;",
                    ]
                )
            else:
                lines.extend(
                    [
                        f"  @pv mov.b32 {{_h0, _h1}}, {pfx}{w};",
                        "  @pv cvt.f32.f16 f0, _h0; @pv cvt.f32.f16 f1, _h1;",
                    ]
                )
            lines.append("  @pv mul.rn.f32 f0, f0, inv; @pv mul.rn.f32 f1, f1, inv;")
            if (not direct_scale) and comp_kind != 0:
                for rl in _round_pair_ptx("f0", "f1", comp_kind):
                    lines.append(f"  @pv {rl.strip()}")
            if has_weight:
                off0 = sw_base + (2 * w) * bv_bytes
                off1 = sw_base + (2 * w + 1) * bv_bytes
                lines.append(
                    f"  @pv ld.shared::cta.f32 w0, [$3 + {off0}];" if off0 else "  @pv ld.shared::cta.f32 w0, [$3];"
                )
                lines.append(f"  @pv ld.shared::cta.f32 w1, [$3 + {off1}];")
                lines.append("  @pv mul.rn.f32 f0, f0, w0; @pv mul.rn.f32 f1, f1, w1;")
                if (not direct_scale) and comp_kind != 0:
                    for rl in _round_pair_ptx("f0", "f1", comp_kind):
                        lines.append(f"  @pv {rl.strip()}")
            if out_kind == 0:
                lines.append(f"  @pv mov.f32 o{2 * w}, f0; @pv mov.f32 o{2 * w + 1}, f1;")
            elif out_kind == 1:
                lines.append(f"  @pv cvt.rn.bf16x2.f32 {pfx}{w}, f1, f0;")
            else:
                lines.append(f"  @pv cvt.rn.f16x2.f32 {pfx}{w}, f1, f0;")
        o_off = t_idx * (1024 if out_kind == 0 else 512)
        if out_kind == 0:
            addr0 = "$1" if o_off == 0 else f"$1 + {o_off}"
            addr1 = f"$1 + {o_off + 16}"
            lines.extend(
                [
                    f"  @pv st.global.cs.v4.f32 [{addr0}], {{o0, o1, o2, o3}};",
                    f"  @pv st.global.cs.v4.f32 [{addr1}], {{o4, o5, o6, o7}};",
                ]
            )
        else:
            addr = "$1" if o_off == 0 else f"$1 + {o_off}"
            lines.append(f"  @pv st.global.cs.v4.b32 [{addr}], {{{pfx}0, {pfx}1, {pfx}2, {pfx}3}};")
    lines.append("}")
    return "\n".join(lines)


def _build_rms_warp_bwd_row_ptx(
    x_kind: int,
    dy_kind: int,
    ht: int,
    shfl_width: int,
    bv_bytes: int,
    has_weight: bool,
    inv_g_hex: str,
) -> str:
    """Zero-barrier half-warp/warp ``RMSNorm`` backward for one row (``G in {128, 256, 512}``).

    Operands:
        ``$0`` (l): ``x_ptr``
        ``$1`` (l): ``dy_ptr``
        ``$2`` (l): ``dx_ptr``
        ``$3`` (f): ``rstd``
        ``$4`` (r): ``s_w_thr``
        ``$5`` (r): ``s_dw_thr``
        ``$6`` (r): ``valid_row``
    """
    dy_t1_off = 1024 if dy_kind == 0 else 512
    lines = [
        "{",
        "  .reg .b32 x0, x1, x2, x3, _sa, _sb, _t0, _t1;",
        "  .reg .f32 fx0, fx1, fdy0, fdy1, xh0, xh1, dx0, dx1, _sf, dot, c1;",
        "  .reg .pred pv;",
    ]
    if ht == 2:
        lines.append("  .reg .b32 xb0, xb1, xb2, xb3;")
    if dy_kind == 0:
        lines.append("  .reg .f32 y0, y1, y2, y3, y4, y5, y6, y7;")
        if ht == 2:
            lines.append("  .reg .f32 yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7;")
    else:
        lines.append("  .reg .b32 y0, y1, y2, y3;")
        if ht == 2:
            lines.append("  .reg .b32 yb0, yb1, yb2, yb3;")
    if x_kind == 2 or dy_kind == 2:
        lines.append("  .reg .b16 _h0, _h1;")
    if has_weight:
        lines.append("  .reg .f32 w0, w1, dw0, dw1;")

    lines.extend(
        [
            "  setp.ne.s32 pv, $6, 0;",
            "  mov.f32 dot, 0f00000000;",
            "  @pv ld.global.cs.v4.b32 {x0, x1, x2, x3}, [$0];",
        ]
    )
    if dy_kind == 0:
        lines.extend(
            [
                "  @pv ld.global.cs.v4.f32 {y0, y1, y2, y3}, [$1];",
                "  @pv ld.global.cs.v4.f32 {y4, y5, y6, y7}, [$1 + 16];",
            ]
        )
    else:
        lines.append("  @pv ld.global.cs.v4.b32 {y0, y1, y2, y3}, [$1];")
    if ht == 2:
        lines.append("  @pv ld.global.cs.v4.b32 {xb0, xb1, xb2, xb3}, [$0 + 512];")
        if dy_kind == 0:
            lines.extend(
                [
                    f"  @pv ld.global.cs.v4.f32 {{yb0, yb1, yb2, yb3}}, [$1 + {dy_t1_off}];",
                    f"  @pv ld.global.cs.v4.f32 {{yb4, yb5, yb6, yb7}}, [$1 + {dy_t1_off + 16}];",
                ]
            )
        else:
            lines.append(f"  @pv ld.global.cs.v4.b32 {{yb0, yb1, yb2, yb3}}, [$1 + {dy_t1_off}];")

    tiles = (("x", "y"), ("xb", "yb")) if ht == 2 else (("x", "y"),)
    for t_idx, (xp, yp) in enumerate(tiles):
        sw_base = t_idx * 8 * bv_bytes
        for w in range(4):
            if x_kind == 1:
                lines.extend(
                    [
                        f"  @pv shl.b32 _t0, {xp}{w}, 16; @pv mov.b32 fx0, _t0;",
                        f"  @pv and.b32 _t1, {xp}{w}, 0xffff0000; @pv mov.b32 fx1, _t1;",
                    ]
                )
            else:
                lines.extend(
                    [
                        f"  @pv mov.b32 {{_h0, _h1}}, {xp}{w};",
                        "  @pv cvt.f32.f16 fx0, _h0; @pv cvt.f32.f16 fx1, _h1;",
                    ]
                )
            if dy_kind == 0:
                lines.append(f"  @pv mov.f32 fdy0, {yp}{2 * w}; @pv mov.f32 fdy1, {yp}{2 * w + 1};")
            elif dy_kind == 1:
                lines.extend(
                    [
                        f"  @pv shl.b32 _t0, {yp}{w}, 16; @pv mov.b32 fdy0, _t0;",
                        f"  @pv and.b32 _t1, {yp}{w}, 0xffff0000; @pv mov.b32 fdy1, _t1;",
                    ]
                )
            else:
                lines.extend(
                    [
                        f"  @pv mov.b32 {{_h0, _h1}}, {yp}{w};",
                        "  @pv cvt.f32.f16 fdy0, _h0; @pv cvt.f32.f16 fdy1, _h1;",
                    ]
                )
            lines.append("  @pv mul.rn.f32 xh0, fx0, $3; @pv mul.rn.f32 xh1, fx1, $3;")
            if has_weight:
                off0 = sw_base + (2 * w) * bv_bytes
                off1 = sw_base + (2 * w + 1) * bv_bytes
                lines.extend(
                    [
                        f"  @pv ld.shared::cta.f32 w0, [$4 + {off0}];" if off0 else "  @pv ld.shared::cta.f32 w0, [$4];",
                        f"  @pv ld.shared::cta.f32 w1, [$4 + {off1}];",
                        f"  @pv ld.shared::cta.f32 dw0, [$5 + {off0}];"
                        if off0
                        else "  @pv ld.shared::cta.f32 dw0, [$5];",
                        f"  @pv ld.shared::cta.f32 dw1, [$5 + {off1}];",
                        "  @pv fma.rn.f32 dw0, fdy0, xh0, dw0; @pv fma.rn.f32 dw1, fdy1, xh1, dw1;",
                        f"  @pv st.shared::cta.f32 [$5 + {off0}], dw0;"
                        if off0
                        else "  @pv st.shared::cta.f32 [$5], dw0;",
                        f"  @pv st.shared::cta.f32 [$5 + {off1}], dw1;",
                        "  @pv mul.rn.f32 fdy0, fdy0, w0; @pv mul.rn.f32 fdy1, fdy1, w1;",
                    ]
                )
            lines.append("  @pv fma.rn.f32 dot, fdy0, xh0, dot; @pv fma.rn.f32 dot, fdy1, xh1, dot;")

    lines.extend(_shfl_reduce_sum_ptx("dot", width=shfl_width))
    lines.append(f"  mul.rn.f32 c1, dot, {inv_g_hex};")

    for t_idx, (xp, yp) in enumerate(tiles):
        sw_base = t_idx * 8 * bv_bytes
        for w in range(4):
            if x_kind == 1:
                lines.extend(
                    [
                        f"  @pv shl.b32 _t0, {xp}{w}, 16; @pv mov.b32 fx0, _t0;",
                        f"  @pv and.b32 _t1, {xp}{w}, 0xffff0000; @pv mov.b32 fx1, _t1;",
                    ]
                )
            else:
                lines.extend(
                    [
                        f"  @pv mov.b32 {{_h0, _h1}}, {xp}{w};",
                        "  @pv cvt.f32.f16 fx0, _h0; @pv cvt.f32.f16 fx1, _h1;",
                    ]
                )
            if dy_kind == 0:
                lines.append(f"  @pv mov.f32 fdy0, {yp}{2 * w}; @pv mov.f32 fdy1, {yp}{2 * w + 1};")
            elif dy_kind == 1:
                lines.extend(
                    [
                        f"  @pv shl.b32 _t0, {yp}{w}, 16; @pv mov.b32 fdy0, _t0;",
                        f"  @pv and.b32 _t1, {yp}{w}, 0xffff0000; @pv mov.b32 fdy1, _t1;",
                    ]
                )
            else:
                lines.extend(
                    [
                        f"  @pv mov.b32 {{_h0, _h1}}, {yp}{w};",
                        "  @pv cvt.f32.f16 fdy0, _h0; @pv cvt.f32.f16 fdy1, _h1;",
                    ]
                )
            lines.append("  @pv mul.rn.f32 xh0, fx0, $3; @pv mul.rn.f32 xh1, fx1, $3;")
            if has_weight:
                off0 = sw_base + (2 * w) * bv_bytes
                off1 = sw_base + (2 * w + 1) * bv_bytes
                lines.append(
                    f"  @pv ld.shared::cta.f32 w0, [$4 + {off0}];" if off0 else "  @pv ld.shared::cta.f32 w0, [$4];"
                )
                lines.append(f"  @pv ld.shared::cta.f32 w1, [$4 + {off1}];")
                lines.append("  @pv mul.rn.f32 fdy0, fdy0, w0; @pv mul.rn.f32 fdy1, fdy1, w1;")
            lines.extend(
                [
                    "  @pv neg.f32 xh0, xh0; @pv neg.f32 xh1, xh1;",
                    "  @pv fma.rn.f32 dx0, xh0, c1, fdy0; @pv fma.rn.f32 dx1, xh1, c1, fdy1;",
                    "  @pv mul.rn.f32 dx0, dx0, $3; @pv mul.rn.f32 dx1, dx1, $3;",
                ]
            )
            if x_kind == 1:
                lines.append(f"  @pv cvt.rn.bf16x2.f32 {xp}{w}, dx1, dx0;")
            else:
                lines.append(f"  @pv cvt.rn.f16x2.f32 {xp}{w}, dx1, dx0;")
        dx_off = t_idx * 512
        addr = "$2" if dx_off == 0 else f"$2 + {dx_off}"
        lines.append(f"  @pv st.global.cs.v4.b32 [{addr}], {{{xp}0, {xp}1, {xp}2, {xp}3}};")
    lines.append("}")
    return "\n".join(lines)


def _build_fold_dw_rows_ptx(wr: int, gv_lanes: int, bv_bytes: int) -> str:
    """Fold ``wr`` row copies of ``sDW[0..7, r*gv_lanes + vc]`` into ``DWPartials`` via ``2 x st.global.v4.f32``."""
    lines = ["{", "  .reg .f32 d0, d1, d2, d3, d4, d5, d6, d7, tmp;"]
    for k in range(8):
        off = k * bv_bytes
        lines.append(f"  ld.shared::cta.f32 d{k}, [$0 + {off}];" if off else f"  ld.shared::cta.f32 d{k}, [$0];")
        for r in range(1, wr):
            r_off = off + r * gv_lanes * 4
            lines.append(f"  ld.shared::cta.f32 tmp, [$0 + {r_off}]; add.rn.f32 d{k}, d{k}, tmp;")
    lines.extend(
        [
            "  st.global.v4.f32 [$1], {d0, d1, d2, d3};",
            "  st.global.v4.f32 [$1 + 16], {d4, d5, d6, d7};",
            "}",
        ]
    )
    return "\n".join(lines)


if _HAS_CUTLASS_SM100:
    _OP_CACHE = {}

    def _cached_op(key, fn_builder):
        op = _OP_CACHE.get(key)
        if op is None:
            op = fn_builder()
            _OP_CACHE[key] = op
        return op

    def _get_load_w_op(w_kind, has_offset, offset_f, direct_scale, comp_kind, bv_bytes):
        key = ("load_w", w_kind, has_offset, round(float(offset_f), 8), direct_scale, comp_kind, bv_bytes)

        def _make():
            ptx = _build_load_w_soa_ptx(w_kind, has_offset, offset_f, direct_scale, comp_kind, bv_bytes)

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

        return _cached_op(key, _make)

    def _get_zero_dw_op(ht, bv_bytes):
        key = ("zero_dw", ht, bv_bytes)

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

        return _cached_op(key, _make)

    def _get_flush_dw_op(bv_bytes):
        key = ("flush_dw", bv_bytes)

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

        return _cached_op(key, _make)

    def _get_fold_dw_op(wr, gv_lanes, bv_bytes):
        key = ("fold_dw", wr, gv_lanes, bv_bytes)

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

        return _cached_op(key, _make)

    def _get_fwd_load_op(x_kind, n_rows_batch, ht, bv_bytes, tile_stride_bytes):
        key = ("fwd_load", x_kind, n_rows_batch, ht, bv_bytes, tile_stride_bytes)

        def _make():
            ptx = _build_rms_fwd_load_batch_ptx(x_kind, n_rows_batch, ht, bv_bytes, tile_stride_bytes)

            @_dsl_user_op
            def _op(
                x_base: _cutlass.Int64,
                row_stride: _cutlass.Int64,
                r_base: _cutlass.Int32,
                n_rows: _cutlass.Int32,
                s_x_thr: _cutlass.Uint32,
                s_warp_slot: _cutlass.Uint32,
                active_mask: _cutlass.Int32,
                lane_id: _cutlass.Int32,
                *,
                loc=None,
                ip=None,
            ):
                _mlir_llvm.inline_asm(
                    None,
                    [
                        x_base.ir_value(loc=loc, ip=ip),
                        row_stride.ir_value(loc=loc, ip=ip),
                        r_base.ir_value(loc=loc, ip=ip),
                        n_rows.ir_value(loc=loc, ip=ip),
                        s_x_thr.ir_value(loc=loc, ip=ip),
                        s_warp_slot.ir_value(loc=loc, ip=ip),
                        active_mask.ir_value(loc=loc, ip=ip),
                        lane_id.ir_value(loc=loc, ip=ip),
                    ],
                    ptx,
                    "l,l,r,r,r,r,r,r,~{memory}",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )

            return _op

        return _cached_op(key, _make)

    def _get_fwd_store_op(
        x_kind,
        out_kind,
        n_rows_batch,
        ht,
        num_warps,
        bv_bytes,
        out_tile_stride,
        has_weight,
        direct_scale,
        comp_kind,
        save_rstd,
        inv_g_hex,
        eps_hex,
    ):
        key = (
            "fwd_store",
            x_kind,
            out_kind,
            n_rows_batch,
            ht,
            num_warps,
            bv_bytes,
            out_tile_stride,
            has_weight,
            direct_scale,
            comp_kind,
            save_rstd,
            inv_g_hex,
            eps_hex,
        )

        def _make():
            ptx = _build_rms_fwd_store_batch_ptx(
                x_kind,
                out_kind,
                n_rows_batch,
                ht,
                num_warps,
                bv_bytes,
                out_tile_stride,
                has_weight,
                direct_scale,
                comp_kind,
                save_rstd,
                inv_g_hex,
                eps_hex,
            )

            @_dsl_user_op
            def _op(
                o_base: _cutlass.Int64,
                o_stride: _cutlass.Int64,
                rstd_base: _cutlass.Int64,
                rstd_stride: _cutlass.Int64,
                r_base: _cutlass.Int32,
                n_rows: _cutlass.Int32,
                s_x_thr: _cutlass.Uint32,
                s_w_thr: _cutlass.Uint32,
                s_warp_base: _cutlass.Uint32,
                active_mask: _cutlass.Int32,
                tid: _cutlass.Int32,
                *,
                loc=None,
                ip=None,
            ):
                _mlir_llvm.inline_asm(
                    None,
                    [
                        o_base.ir_value(loc=loc, ip=ip),
                        o_stride.ir_value(loc=loc, ip=ip),
                        rstd_base.ir_value(loc=loc, ip=ip),
                        rstd_stride.ir_value(loc=loc, ip=ip),
                        r_base.ir_value(loc=loc, ip=ip),
                        n_rows.ir_value(loc=loc, ip=ip),
                        s_x_thr.ir_value(loc=loc, ip=ip),
                        s_w_thr.ir_value(loc=loc, ip=ip),
                        s_warp_base.ir_value(loc=loc, ip=ip),
                        active_mask.ir_value(loc=loc, ip=ip),
                        tid.ir_value(loc=loc, ip=ip),
                    ],
                    ptx,
                    "l,l,l,l,r,r,r,r,r,r,r,~{memory}",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )

            return _op

        return _cached_op(key, _make)

    def _get_bwd_phase1_op(x_kind, dy_kind, n_rows_step, ht, bv_bytes, x_tile_stride, dy_tile_stride, has_weight):
        key = ("bwd_p1", x_kind, dy_kind, n_rows_step, ht, bv_bytes, x_tile_stride, dy_tile_stride, has_weight)

        def _make():
            ptx = _build_rms_bwd_phase1_ptx(
                x_kind, dy_kind, n_rows_step, ht, bv_bytes, x_tile_stride, dy_tile_stride, has_weight
            )

            @_dsl_user_op
            def _op(
                x_ptr: _cutlass.Int64,
                dy_ptr: _cutlass.Int64,
                x_stride: _cutlass.Int64,
                dy_stride: _cutlass.Int64,
                rstd0: _cutlass.Float32,
                rstd1: _cutlass.Float32,
                s_xy_thr: _cutlass.Uint32,
                s_w_thr: _cutlass.Uint32,
                s_dw_thr: _cutlass.Uint32,
                s_warp_slot: _cutlass.Uint32,
                active_mask: _cutlass.Int32,
                lane_id: _cutlass.Int32,
                *,
                loc=None,
                ip=None,
            ):
                _mlir_llvm.inline_asm(
                    None,
                    [
                        x_ptr.ir_value(loc=loc, ip=ip),
                        dy_ptr.ir_value(loc=loc, ip=ip),
                        x_stride.ir_value(loc=loc, ip=ip),
                        dy_stride.ir_value(loc=loc, ip=ip),
                        rstd0.ir_value(loc=loc, ip=ip),
                        rstd1.ir_value(loc=loc, ip=ip),
                        s_xy_thr.ir_value(loc=loc, ip=ip),
                        s_w_thr.ir_value(loc=loc, ip=ip),
                        s_dw_thr.ir_value(loc=loc, ip=ip),
                        s_warp_slot.ir_value(loc=loc, ip=ip),
                        active_mask.ir_value(loc=loc, ip=ip),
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

        return _cached_op(key, _make)

    def _get_bwd_ht1_fused_op(
        x_kind,
        w_kind,
        dy_kind,
        gv,
        bv,
        num_warps,
        x_row_bytes,
        dy_row_bytes,
        rstd_row_bytes,
        has_weight,
        has_offset,
        offset_f,
        inv_g_hex,
    ):
        key = (
            "bwd_ht1_fused_r1",
            x_kind,
            w_kind,
            dy_kind,
            gv,
            bv,
            num_warps,
            x_row_bytes,
            dy_row_bytes,
            rstd_row_bytes,
            has_weight,
            has_offset,
            _f32_hex(offset_f),
            inv_g_hex,
        )

        def _make():
            ptx = _build_rms_bwd_ht1_fused_loop_ptx(
                x_kind,
                w_kind,
                dy_kind,
                gv,
                bv,
                num_warps,
                x_row_bytes,
                dy_row_bytes,
                rstd_row_bytes,
                has_weight,
                has_offset,
                offset_f,
                inv_g_hex,
            )

            @_dsl_user_op
            def _op(
                x_ptr: _cutlass.Int64,
                dy_ptr: _cutlass.Int64,
                dx_ptr: _cutlass.Int64,
                rstd_ptr: _cutlass.Int64,
                w_ptr: _cutlass.Int64,
                dw_ptr: _cutlass.Int64,
                s_warp_base: _cutlass.Uint32,
                tid: _cutlass.Int32,
                r_cnt: _cutlass.Int32,
                *,
                loc=None,
                ip=None,
            ):
                _mlir_llvm.inline_asm(
                    None,
                    [
                        x_ptr.ir_value(loc=loc, ip=ip),
                        dy_ptr.ir_value(loc=loc, ip=ip),
                        dx_ptr.ir_value(loc=loc, ip=ip),
                        rstd_ptr.ir_value(loc=loc, ip=ip),
                        w_ptr.ir_value(loc=loc, ip=ip),
                        dw_ptr.ir_value(loc=loc, ip=ip),
                        s_warp_base.ir_value(loc=loc, ip=ip),
                        tid.ir_value(loc=loc, ip=ip),
                        r_cnt.ir_value(loc=loc, ip=ip),
                    ],
                    ptx,
                    "l,l,l,l,l,l,r,r,r,~{memory}",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )

            return _op

        return _cached_op(key, _make)

    def _get_bwd_phase2_op(x_kind, dy_kind, n_rows_step, ht, num_warps, bv_bytes, x_tile_stride, has_weight, inv_g_hex):
        key = ("bwd_p2", x_kind, dy_kind, n_rows_step, ht, num_warps, bv_bytes, x_tile_stride, has_weight, inv_g_hex)

        def _make():
            ptx = _build_rms_bwd_phase2_ptx(
                x_kind, dy_kind, n_rows_step, ht, num_warps, bv_bytes, x_tile_stride, has_weight, inv_g_hex
            )

            @_dsl_user_op
            def _op(
                dx_ptr: _cutlass.Int64,
                x_stride: _cutlass.Int64,
                rstd0: _cutlass.Float32,
                rstd1: _cutlass.Float32,
                s_xy_thr: _cutlass.Uint32,
                s_w_thr: _cutlass.Uint32,
                s_warp_base: _cutlass.Uint32,
                active_mask: _cutlass.Int32,
                *,
                loc=None,
                ip=None,
            ):
                _mlir_llvm.inline_asm(
                    None,
                    [
                        dx_ptr.ir_value(loc=loc, ip=ip),
                        x_stride.ir_value(loc=loc, ip=ip),
                        rstd0.ir_value(loc=loc, ip=ip),
                        rstd1.ir_value(loc=loc, ip=ip),
                        s_xy_thr.ir_value(loc=loc, ip=ip),
                        s_w_thr.ir_value(loc=loc, ip=ip),
                        s_warp_base.ir_value(loc=loc, ip=ip),
                        active_mask.ir_value(loc=loc, ip=ip),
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

        return _cached_op(key, _make)

    def _get_warp_fwd_op(
        x_kind, out_kind, ht, shfl_width, bv_bytes, has_weight, direct_scale, comp_kind, save_rstd, inv_g_hex, eps_hex
    ):
        key = (
            "warp_fwd",
            x_kind,
            out_kind,
            ht,
            shfl_width,
            bv_bytes,
            has_weight,
            direct_scale,
            comp_kind,
            save_rstd,
            inv_g_hex,
            eps_hex,
        )

        def _make():
            ptx = _build_rms_warp_fwd_row_ptx(
                x_kind,
                out_kind,
                ht,
                shfl_width,
                bv_bytes,
                has_weight,
                direct_scale,
                comp_kind,
                save_rstd,
                inv_g_hex,
                eps_hex,
            )

            @_dsl_user_op
            def _op(
                x_ptr: _cutlass.Int64,
                o_ptr: _cutlass.Int64,
                rstd_ptr: _cutlass.Int64,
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
                        o_ptr.ir_value(loc=loc, ip=ip),
                        rstd_ptr.ir_value(loc=loc, ip=ip),
                        s_w_thr.ir_value(loc=loc, ip=ip),
                        valid_row.ir_value(loc=loc, ip=ip),
                        is_leader.ir_value(loc=loc, ip=ip),
                    ],
                    ptx,
                    "l,l,l,r,r,r,~{memory}",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )

            return _op

        return _cached_op(key, _make)

    def _get_warp_bwd_op(x_kind, dy_kind, ht, shfl_width, bv_bytes, has_weight, inv_g_hex):
        key = ("warp_bwd", x_kind, dy_kind, ht, shfl_width, bv_bytes, has_weight, inv_g_hex)

        def _make():
            ptx = _build_rms_warp_bwd_row_ptx(x_kind, dy_kind, ht, shfl_width, bv_bytes, has_weight, inv_g_hex)

            @_dsl_user_op
            def _op(
                x_ptr: _cutlass.Int64,
                dy_ptr: _cutlass.Int64,
                dx_ptr: _cutlass.Int64,
                rstd_val: _cutlass.Float32,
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
                        dy_ptr.ir_value(loc=loc, ip=ip),
                        dx_ptr.ir_value(loc=loc, ip=ip),
                        rstd_val.ir_value(loc=loc, ip=ip),
                        s_w_thr.ir_value(loc=loc, ip=ip),
                        s_dw_thr.ir_value(loc=loc, ip=ip),
                        valid_row.ir_value(loc=loc, ip=ip),
                    ],
                    ptx,
                    "l,l,l,f,r,r,r,~{memory}",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )

            return _op

        return _cached_op(key, _make)

    class CuteRmsNormFwdKernel:
        """Blackwell SM100 0-barrier (warp) & 1-barrier (CTA HT=1/2) ``RMSNorm`` forward kernel."""

        def __init__(
            self,
            *,
            dim: int,
            group_size: int,
            has_weight: bool,
            eps: float,
            scale_offset: float,
            fp32_scale: bool,
            save_rstd: bool,
            x_dtype_kind: int,
            w_dtype_kind: int,
            comp_dtype_kind: int,
            out_dtype_kind: int,
        ):
            self.dim = int(dim)
            self.g = int(group_size)
            self.ng = self.dim // self.g
            self.gv = self.g // 8
            self.has_weight = bool(has_weight)
            self.eps_f = float(eps)
            self.offset_f = float(scale_offset)
            self.has_offset = self.offset_f != 0.0
            self.direct_scale = bool(fp32_scale) or (int(comp_dtype_kind) == 0)
            self.save_rstd = bool(save_rstd)
            self.x_kind = int(x_dtype_kind)
            self.w_kind = int(w_dtype_kind)
            self.comp_kind = int(comp_dtype_kind)
            self.out_kind = int(out_dtype_kind)

            mode, bv, ht = resolve_cute_rms_tiling(self.g, self.ng)
            if mode == "none":
                raise ValueError(f"CuteRmsNormFwdKernel unsupported group_size={self.g}.")
            self.mode = mode
            self.bv = bv
            self.ht = ht
            self.num_warps = bv // 32
            self.bv_bytes = bv * 4
            self.x_row_bytes = self.dim * 2
            self.out_elem_bytes = 4 if self.out_kind == 0 else 2
            self.out_row_bytes = self.dim * self.out_elem_bytes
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
                self.n_rows_batch = 4 if self.ht == 1 else 2
                self.n_batches = 2
                self.rows_per_cta = self.n_rows_batch * self.n_batches
                self.tile_stride_bytes = self.bv * 16
                self.out_tile_stride_bytes = self.bv * 8 * self.out_elem_bytes
            self.grid_g_mult = self.ngp if self.mode == "warp" else self.ng

        @_cute.kernel
        def kernel(
            self,
            mX: _cute.Tensor,
            mWeight: _cute.Tensor,
            mOut: _cute.Tensor,
            mRstd: _cute.Tensor,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, _ = _cute.arch.block_idx()
            n_rows = _cutlass.Int32(mX.shape[0])

            if _cutlass.const_expr(not self.save_rstd):
                if (bidx == _cutlass.Int32(0)) & (tidx == _cutlass.Int32(0)):
                    mRstd[0, 0] = _cutlass.Float32(0.0)

            smem = _cu_utils.SmemAllocator()
            x_base_i64 = _cutlass.Int64(mX.iterator.toint())
            w_base_i64 = _cutlass.Int64(mWeight.iterator.toint())
            o_base_i64 = _cutlass.Int64(mOut.iterator.toint())
            rstd_base_i64 = _cutlass.Int64(mRstd.iterator.toint())

            if _cutlass.const_expr(self.mode == "warp"):
                slot = tidx // _cutlass.Int32(self.lanes_per_grp)
                lane_g = tidx - slot * _cutlass.Int32(self.lanes_per_grp)
                is_leader = _cutlass.Int32(0)
                if lane_g == _cutlass.Int32(0):
                    is_leader = _cutlass.Int32(1)

                if _cutlass.const_expr(self.has_weight):
                    sW = smem.allocate_tensor(
                        _cutlass.Float32, _cute.make_layout((self.ht * 8 * self.bv,)), byte_alignment=128
                    )
                    sW_thr = _cutlass.Uint32(sW.iterator.toint()) + _cutlass.Uint32(tidx << _cutlass.Int32(2))
                else:
                    sW_thr = _cutlass.Uint32(0)

                if _cutlass.const_expr(self.multi_row):
                    g_idx = _cutlass.Int32(0)
                    bx = bidx
                else:
                    gp = bidx % _cutlass.Int32(self.ngp)
                    bx = bidx // _cutlass.Int32(self.ngp)
                    g_idx = gp * _cutlass.Int32(self.gr) + slot

                if _cutlass.const_expr(self.has_weight):
                    load_w = _get_load_w_op(
                        self.w_kind, self.has_offset, self.offset_f, self.direct_scale, self.comp_kind, self.bv_bytes
                    )
                    gw0 = w_base_i64 + (
                        _cutlass.Int64(g_idx) * _cutlass.Int64(self.g) + _cutlass.Int64(lane_g) * _cutlass.Int64(8)
                    ) * _cutlass.Int64(self.w_elem_bytes)
                    load_w(gw0, sW_thr)
                    if _cutlass.const_expr(self.ht == 2):
                        gw1 = gw0 + _cutlass.Int64(32 * self.w_vec_bytes)
                        load_w(gw1, sW_thr + _cutlass.Uint32(8 * self.bv_bytes))

                warp_fwd = _get_warp_fwd_op(
                    self.x_kind,
                    self.out_kind,
                    self.ht,
                    self.shfl_width,
                    self.bv_bytes,
                    self.has_weight,
                    self.direct_scale,
                    self.comp_kind,
                    self.save_rstd,
                    self.inv_g_hex,
                    self.eps_hex,
                )
                g_col_elem = _cutlass.Int64(g_idx) * _cutlass.Int64(self.g) + _cutlass.Int64(lane_g) * _cutlass.Int64(8)
                x_col_off = g_col_elem * _cutlass.Int64(2)
                o_col_off = g_col_elem * _cutlass.Int64(self.out_elem_bytes)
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
                    xp = x_base_i64 + _cutlass.Int64(sr) * _cutlass.Int64(self.x_row_bytes) + x_col_off
                    op = o_base_i64 + _cutlass.Int64(sr) * _cutlass.Int64(self.out_row_bytes) + o_col_off
                    rp = rstd_base_i64 + (
                        _cutlass.Int64(sr) * _cutlass.Int64(self.ng) + _cutlass.Int64(g_idx)
                    ) * _cutlass.Int64(4)
                    warp_fwd(xp, op, rp, sW_thr, valid, is_leader)
            else:
                # CTA mode (HT=1 or HT=2): 1-barrier double-buffered sWarp + bank-conflict-free SoA SMEM
                g_idx = bidx % _cutlass.Int32(self.ng)
                bx = bidx // _cutlass.Int32(self.ng)
                warp_id = tidx >> _cutlass.Int32(5)
                lane_id = tidx & _cutlass.Int32(31)

                sX = smem.allocate_tensor(
                    _cutlass.Uint32,
                    _cute.make_layout((self.ht * self.n_rows_batch * 4 * self.bv,)),
                    byte_alignment=128,
                )
                sWarp = smem.allocate_tensor(
                    _cutlass.Float32,
                    _cute.make_layout((2 * self.n_rows_batch * 16,)),
                    byte_alignment=128,
                )
                sX_thr = _cutlass.Uint32(sX.iterator.toint()) + _cutlass.Uint32(tidx << _cutlass.Int32(2))
                sWarp_base = _cutlass.Uint32(sWarp.iterator.toint())
                if _cutlass.const_expr(self.has_weight):
                    sW = smem.allocate_tensor(
                        _cutlass.Float32, _cute.make_layout((self.ht * 8 * self.bv,)), byte_alignment=128
                    )
                    sW_thr = _cutlass.Uint32(sW.iterator.toint()) + _cutlass.Uint32(tidx << _cutlass.Int32(2))
                else:
                    sW_thr = _cutlass.Uint32(0)

                active_mask = _cutlass.Int32(0)
                if tidx < _cutlass.Int32(self.gv):
                    active_mask = _cutlass.Int32(1)
                if _cutlass.const_expr(self.ht == 2):
                    if (tidx + _cutlass.Int32(self.bv)) < _cutlass.Int32(self.gv):
                        active_mask = active_mask + _cutlass.Int32(2)

                if _cutlass.const_expr(self.has_weight):
                    load_w = _get_load_w_op(
                        self.w_kind, self.has_offset, self.offset_f, self.direct_scale, self.comp_kind, self.bv_bytes
                    )
                    gw0 = w_base_i64 + (
                        _cutlass.Int64(g_idx) * _cutlass.Int64(self.g) + _cutlass.Int64(tidx) * _cutlass.Int64(8)
                    ) * _cutlass.Int64(self.w_elem_bytes)
                    if tidx < _cutlass.Int32(self.gv):
                        load_w(gw0, sW_thr)
                    if _cutlass.const_expr(self.ht == 2):
                        gw1 = gw0 + _cutlass.Int64(self.bv * self.w_vec_bytes)
                        if (tidx + _cutlass.Int32(self.bv)) < _cutlass.Int32(self.gv):
                            load_w(gw1, sW_thr + _cutlass.Uint32(8 * self.bv_bytes))

                g_col_elem = _cutlass.Int64(g_idx) * _cutlass.Int64(self.g) + _cutlass.Int64(tidx) * _cutlass.Int64(8)
                x_g_base = x_base_i64 + g_col_elem * _cutlass.Int64(2)
                o_g_base = o_base_i64 + g_col_elem * _cutlass.Int64(self.out_elem_bytes)
                rstd_g_base = rstd_base_i64 + _cutlass.Int64(g_idx) * _cutlass.Int64(4)
                x_rstride = _cutlass.Int64(self.x_row_bytes)
                o_rstride = _cutlass.Int64(self.out_row_bytes)
                rstd_rstride = _cutlass.Int64(self.ng * 4)

                load_op = _get_fwd_load_op(
                    self.x_kind, self.n_rows_batch, self.ht, self.bv_bytes, self.tile_stride_bytes
                )
                store_op = _get_fwd_store_op(
                    self.x_kind,
                    self.out_kind,
                    self.n_rows_batch,
                    self.ht,
                    self.num_warps,
                    self.bv_bytes,
                    self.out_tile_stride_bytes,
                    self.has_weight,
                    self.direct_scale,
                    self.comp_kind,
                    self.save_rstd,
                    self.inv_g_hex,
                    self.eps_hex,
                )
                ping_stride = self.n_rows_batch * 64
                for b_it in _cutlass.range_constexpr(self.n_batches):
                    r_base = bx * _cutlass.Int32(self.rows_per_cta) + _cutlass.Int32(b_it * self.n_rows_batch)
                    sw_ping = sWarp_base + _cutlass.Uint32(b_it * ping_stride)
                    sw_slot = sw_ping + _cutlass.Uint32(warp_id << _cutlass.Int32(2))
                    load_op(x_g_base, x_rstride, r_base, n_rows, sX_thr, sw_slot, active_mask, lane_id)
                    _cute.arch.sync_threads()
                    store_op(
                        o_g_base,
                        o_rstride,
                        rstd_g_base,
                        rstd_rstride,
                        r_base,
                        n_rows,
                        sX_thr,
                        sW_thr,
                        sw_ping,
                        active_mask,
                        tidx,
                    )

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mX: _cute.Tensor,
            mWeight: _cute.Tensor,
            mOut: _cute.Tensor,
            mRstd: _cute.Tensor,
        ):
            n_rows = _cutlass.Int32(mX.shape[0])
            rpc = _cutlass.Int32(self.rows_per_cta)
            row_blks = (n_rows + rpc - _cutlass.Int32(1)) // rpc
            grid_x = row_blks * _cutlass.Int32(self.grid_g_mult)
            self.kernel(mX, mWeight, mOut, mRstd).launch(
                grid=(grid_x, 1, 1),
                block=(self.bv, 1, 1),
                stream=stream,
            )

    class CuteRmsNormBwdKernel:
        """Blackwell SM100 0-barrier (warp) & 1-barrier (CTA HT=1/2) ``RMSNorm`` Stage-1 backward kernel."""

        def __init__(
            self,
            *,
            dim: int,
            group_size: int,
            has_weight: bool,
            scale_offset: float,
            x_dtype_kind: int,
            w_dtype_kind: int,
            dy_dtype_kind: int,
        ):
            self.dim = int(dim)
            self.g = int(group_size)
            self.ng = self.dim // self.g
            self.gv = self.g // 8
            self.has_weight = bool(has_weight)
            self.offset_f = float(scale_offset)
            self.has_offset = self.offset_f != 0.0
            self.x_kind = int(x_dtype_kind)
            self.w_kind = int(w_dtype_kind)
            self.dy_kind = int(dy_dtype_kind)

            mode, bv, ht = resolve_cute_rms_tiling(self.g, self.ng)
            if mode == "none":
                raise ValueError(f"CuteRmsNormBwdKernel unsupported group_size={self.g}.")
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
                self.pair_rows = self.ht == 1
                self.n_rows_step = 2 if self.pair_rows else 1
                self.dy_words = 8 if self.dy_kind == 0 else 4
                self.row_words = 4 + self.dy_words
                self.x_tile_stride = self.bv * 16
                self.dy_tile_stride = self.bv * 8 * self.dy_elem_bytes
            self.grid_g_mult = self.ngp if self.mode == "warp" else self.ng

        @_cute.kernel
        def kernel(
            self,
            mX: _cute.Tensor,
            mWeight: _cute.Tensor,
            mDY: _cute.Tensor,
            mRstd: _cute.Tensor,
            mDX: _cute.Tensor,
            mDWPartials: _cute.Tensor,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, _ = _cute.arch.block_idx()
            n_rows = _cutlass.Int32(mX.shape[0])
            pb_i32 = _cutlass.Int32(mDWPartials.shape[0])

            if _cutlass.const_expr(not self.has_weight):
                if (bidx == _cutlass.Int32(0)) & (tidx == _cutlass.Int32(0)):
                    mDWPartials[0, 0] = _cutlass.Float32(0.0)

            smem = _cu_utils.SmemAllocator()
            x_base_i64 = _cutlass.Int64(mX.iterator.toint())
            w_base_i64 = _cutlass.Int64(mWeight.iterator.toint())
            dy_base_i64 = _cutlass.Int64(mDY.iterator.toint())
            dx_base_i64 = _cutlass.Int64(mDX.iterator.toint())
            dw_base_i64 = _cutlass.Int64(mDWPartials.iterator.toint())

            if _cutlass.const_expr(self.mode == "warp"):
                slot = tidx // _cutlass.Int32(self.lanes_per_grp)
                lane_g = tidx - slot * _cutlass.Int32(self.lanes_per_grp)

                if _cutlass.const_expr(self.has_weight):
                    sW = smem.allocate_tensor(
                        _cutlass.Float32, _cute.make_layout((self.ht * 8 * self.bv,)), byte_alignment=128
                    )
                    sDW = smem.allocate_tensor(
                        _cutlass.Float32, _cute.make_layout((self.ht * 8 * self.bv,)), byte_alignment=128
                    )
                    sW_thr = _cutlass.Uint32(sW.iterator.toint()) + _cutlass.Uint32(tidx << _cutlass.Int32(2))
                    sDW_thr = _cutlass.Uint32(sDW.iterator.toint()) + _cutlass.Uint32(tidx << _cutlass.Int32(2))
                    _get_zero_dw_op(self.ht, self.bv_bytes)(sDW_thr)
                else:
                    sW_thr = _cutlass.Uint32(0)
                    sDW_thr = _cutlass.Uint32(0)

                if _cutlass.const_expr(self.multi_row):
                    g_idx = _cutlass.Int32(0)
                    bx = bidx
                else:
                    gp = bidx % _cutlass.Int32(self.ngp)
                    bx = bidx // _cutlass.Int32(self.ngp)
                    g_idx = gp * _cutlass.Int32(self.gr) + slot

                if _cutlass.const_expr(self.has_weight):
                    load_w = _get_load_w_op(self.w_kind, self.has_offset, self.offset_f, True, 0, self.bv_bytes)
                    gw0 = w_base_i64 + (
                        _cutlass.Int64(g_idx) * _cutlass.Int64(self.g) + _cutlass.Int64(lane_g) * _cutlass.Int64(8)
                    ) * _cutlass.Int64(self.w_elem_bytes)
                    load_w(gw0, sW_thr)
                    if _cutlass.const_expr(self.ht == 2):
                        load_w(gw0 + _cutlass.Int64(32 * self.w_vec_bytes), sW_thr + _cutlass.Uint32(8 * self.bv_bytes))

                warp_bwd = _get_warp_bwd_op(
                    self.x_kind, self.dy_kind, self.ht, self.shfl_width, self.bv_bytes, self.has_weight, self.inv_g_hex
                )
                g_col_elem = _cutlass.Int64(g_idx) * _cutlass.Int64(self.g) + _cutlass.Int64(lane_g) * _cutlass.Int64(8)
                x_col_off = g_col_elem * _cutlass.Int64(2)
                dy_col_off = g_col_elem * _cutlass.Int64(self.dy_elem_bytes)

                if _cutlass.const_expr(self.has_weight and self.multi_row):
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
                    rstd_v = _cutlass.Float32(0.0)
                    xp = _cutlass.Int64(0)
                    dyp = _cutlass.Int64(0)
                    dxp = _cutlass.Int64(0)
                    while step < b_cnt:
                        r_v = (b_start + step) * _cutlass.Int32(self.wr) + slot
                        valid = _cutlass.Int32(0)
                        sr = n_rows - _cutlass.Int32(1)
                        if r_v < n_rows:
                            valid = _cutlass.Int32(1)
                            sr = r_v
                        rstd_v = mRstd[sr, g_idx]
                        xp = x_base_i64 + _cutlass.Int64(sr) * _cutlass.Int64(self.x_row_bytes) + x_col_off
                        dyp = dy_base_i64 + _cutlass.Int64(sr) * _cutlass.Int64(self.dy_row_bytes) + dy_col_off
                        dxp = dx_base_i64 + _cutlass.Int64(sr) * _cutlass.Int64(self.x_row_bytes) + x_col_off
                        warp_bwd(xp, dyp, dxp, rstd_v, sW_thr, sDW_thr, valid)
                        step = step + _cutlass.Int32(1)
                    # Epilogue: fold wr row copies of sDW -> DWPartials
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
                            fold_op(
                                sDW_thr + _cutlass.Uint32(8 * self.bv_bytes),
                                gdw0 + _cutlass.Int64(32 * 32),
                            )
                elif _cutlass.const_expr(self.has_weight):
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
                    rstd_v = _cutlass.Float32(0.0)
                    xp = _cutlass.Int64(0)
                    dyp = _cutlass.Int64(0)
                    dxp = _cutlass.Int64(0)
                    while step < r_cnt:
                        r_v = r_start + step
                        rstd_v = mRstd[r_v, g_idx]
                        xp = x_base_i64 + _cutlass.Int64(r_v) * _cutlass.Int64(self.x_row_bytes) + x_col_off
                        dyp = dy_base_i64 + _cutlass.Int64(r_v) * _cutlass.Int64(self.dy_row_bytes) + dy_col_off
                        dxp = dx_base_i64 + _cutlass.Int64(r_v) * _cutlass.Int64(self.x_row_bytes) + x_col_off
                        warp_bwd(xp, dyp, dxp, rstd_v, sW_thr, sDW_thr, _cutlass.Int32(1))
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
                    # Weightless DX-only warp path (4 rows per CTA)
                    for it in _cutlass.range_constexpr(4):
                        if _cutlass.const_expr(self.multi_row):
                            r_v = (bx * _cutlass.Int32(4) + _cutlass.Int32(it)) * _cutlass.Int32(self.wr) + slot
                        else:
                            r_v = bx * _cutlass.Int32(4) + _cutlass.Int32(it)
                        valid = _cutlass.Int32(0)
                        sr = n_rows - _cutlass.Int32(1)
                        if r_v < n_rows:
                            valid = _cutlass.Int32(1)
                            sr = r_v
                        rstd_v = mRstd[sr, g_idx]
                        xp = x_base_i64 + _cutlass.Int64(sr) * _cutlass.Int64(self.x_row_bytes) + x_col_off
                        dyp = dy_base_i64 + _cutlass.Int64(sr) * _cutlass.Int64(self.dy_row_bytes) + dy_col_off
                        dxp = dx_base_i64 + _cutlass.Int64(sr) * _cutlass.Int64(self.x_row_bytes) + x_col_off
                        warp_bwd(xp, dyp, dxp, rstd_v, sW_thr, sDW_thr, valid)
            else:
                # CTA mode: HT=1 uses 0.25 KiB SMEM register-resident fused persistent PTX loop
                # (zero sXY/sW/sDW SMEM traffic!); HT=2 uses 1-barrier SoA SMEM loop.
                g_idx = bidx % _cutlass.Int32(self.ng)
                bx = bidx // _cutlass.Int32(self.ng)
                warp_id = tidx >> _cutlass.Int32(5)
                lane_id = tidx & _cutlass.Int32(31)

                g_col_elem = _cutlass.Int64(g_idx) * _cutlass.Int64(self.g) + _cutlass.Int64(tidx) * _cutlass.Int64(8)
                x_col_off = g_col_elem * _cutlass.Int64(2)
                dy_col_off = g_col_elem * _cutlass.Int64(self.dy_elem_bytes)
                x_rstride = _cutlass.Int64(self.x_row_bytes)
                dy_rstride = _cutlass.Int64(self.dy_row_bytes)
                zero_f = _cutlass.Float32(0.0)

                if _cutlass.const_expr(self.has_weight):
                    base_r = n_rows // pb_i32
                    rem_r = n_rows - base_r * pb_i32
                    bx_min_rem = rem_r
                    r_extra = _cutlass.Int32(0)
                    if bx < rem_r:
                        bx_min_rem = bx
                        r_extra = _cutlass.Int32(1)
                    r_start = bx * base_r + bx_min_rem
                    r_cnt = base_r + r_extra
                else:
                    r_start = bx * _cutlass.Int32(2)
                    rem_avail = n_rows - r_start
                    r_cnt = _cutlass.Int32(0)
                    if rem_avail >= _cutlass.Int32(2):
                        r_cnt = _cutlass.Int32(2)
                    elif rem_avail > _cutlass.Int32(0):
                        r_cnt = rem_avail

                if _cutlass.const_expr(self.ht == 1):
                    sWarp = smem.allocate_tensor(
                        _cutlass.Float32,
                        _cute.make_layout((2 * 16,)),
                        byte_alignment=128,
                    )
                    sWarp_base = _cutlass.Uint32(sWarp.iterator.toint())
                    rs_i64 = _cutlass.Int64(r_start)
                    xp0 = x_base_i64 + rs_i64 * x_rstride + x_col_off
                    dyp0 = dy_base_i64 + rs_i64 * dy_rstride + dy_col_off
                    dxp0 = dx_base_i64 + rs_i64 * x_rstride + x_col_off
                    rstd_base_i64 = _cutlass.Int64(mRstd.iterator.toint())
                    rstd_rstride = self.ng * 4
                    rp0 = (
                        rstd_base_i64 + rs_i64 * _cutlass.Int64(rstd_rstride) + _cutlass.Int64(g_idx) * _cutlass.Int64(4)
                    )
                    gw0 = w_base_i64 + g_col_elem * _cutlass.Int64(self.w_elem_bytes)
                    gdw0 = (
                        dw_base_i64
                        + _cutlass.Int64(bx) * _cutlass.Int64(self.dw_row_bytes)
                        + g_col_elem * _cutlass.Int64(4)
                    )
                    fused_op = _get_bwd_ht1_fused_op(
                        self.x_kind,
                        self.w_kind,
                        self.dy_kind,
                        self.gv,
                        self.bv,
                        self.num_warps,
                        self.x_row_bytes,
                        self.dy_row_bytes,
                        rstd_rstride,
                        self.has_weight,
                        self.has_offset,
                        self.offset_f,
                        self.inv_g_hex,
                    )
                    fused_op(
                        xp0,
                        dyp0,
                        dxp0,
                        rp0,
                        gw0,
                        gdw0,
                        sWarp_base,
                        tidx,
                        r_cnt,
                    )
                else:
                    sXY = smem.allocate_tensor(
                        _cutlass.Uint32,
                        _cute.make_layout((self.ht * self.n_rows_step * self.row_words * self.bv,)),
                        byte_alignment=128,
                    )
                    sWarp = smem.allocate_tensor(
                        _cutlass.Float32,
                        _cute.make_layout((2 * self.n_rows_step * 16,)),
                        byte_alignment=128,
                    )
                    sXY_thr = _cutlass.Uint32(sXY.iterator.toint()) + _cutlass.Uint32(tidx << _cutlass.Int32(2))
                    sWarp_base = _cutlass.Uint32(sWarp.iterator.toint())

                    if _cutlass.const_expr(self.has_weight):
                        sW = smem.allocate_tensor(
                            _cutlass.Float32, _cute.make_layout((self.ht * 8 * self.bv,)), byte_alignment=128
                        )
                        sDW = smem.allocate_tensor(
                            _cutlass.Float32, _cute.make_layout((self.ht * 8 * self.bv,)), byte_alignment=128
                        )
                        sW_thr = _cutlass.Uint32(sW.iterator.toint()) + _cutlass.Uint32(tidx << _cutlass.Int32(2))
                        sDW_thr = _cutlass.Uint32(sDW.iterator.toint()) + _cutlass.Uint32(tidx << _cutlass.Int32(2))
                        _get_zero_dw_op(self.ht, self.bv_bytes)(sDW_thr)
                    else:
                        sW_thr = _cutlass.Uint32(0)
                        sDW_thr = _cutlass.Uint32(0)

                    active_mask = _cutlass.Int32(0)
                    if tidx < _cutlass.Int32(self.gv):
                        active_mask = _cutlass.Int32(1)
                    if (tidx + _cutlass.Int32(self.bv)) < _cutlass.Int32(self.gv):
                        active_mask = active_mask + _cutlass.Int32(2)

                    if _cutlass.const_expr(self.has_weight):
                        load_w = _get_load_w_op(self.w_kind, self.has_offset, self.offset_f, True, 0, self.bv_bytes)
                        gw0 = w_base_i64 + (
                            _cutlass.Int64(g_idx) * _cutlass.Int64(self.g) + _cutlass.Int64(tidx) * _cutlass.Int64(8)
                        ) * _cutlass.Int64(self.w_elem_bytes)
                        if tidx < _cutlass.Int32(self.gv):
                            load_w(gw0, sW_thr)
                        if (tidx + _cutlass.Int32(self.bv)) < _cutlass.Int32(self.gv):
                            load_w(
                                gw0 + _cutlass.Int64(self.bv * self.w_vec_bytes),
                                sW_thr + _cutlass.Uint32(8 * self.bv_bytes),
                            )

                    p1_single = _get_bwd_phase1_op(
                        self.x_kind,
                        self.dy_kind,
                        1,
                        self.ht,
                        self.bv_bytes,
                        self.x_tile_stride,
                        self.dy_tile_stride,
                        self.has_weight,
                    )
                    p2_single = _get_bwd_phase2_op(
                        self.x_kind,
                        self.dy_kind,
                        1,
                        self.ht,
                        self.num_warps,
                        self.bv_bytes,
                        self.x_tile_stride,
                        self.has_weight,
                        self.inv_g_hex,
                    )
                    step = _cutlass.Int32(0)
                    r0 = _cutlass.Int32(0)
                    rstd0 = zero_f
                    ping = _cutlass.Int32(0)
                    sw_ping = _cutlass.Uint32(0)
                    sw_slot = _cutlass.Uint32(0)
                    r0_i64 = _cutlass.Int64(0)
                    xp = _cutlass.Int64(0)
                    dyp = _cutlass.Int64(0)
                    dxp = _cutlass.Int64(0)
                    while step < r_cnt:
                        r0 = r_start + step
                        rstd0 = mRstd[r0, g_idx]
                        ping = step & _cutlass.Int32(1)
                        sw_ping = sWarp_base + _cutlass.Uint32(ping << _cutlass.Int32(6))
                        sw_slot = sw_ping + _cutlass.Uint32(warp_id << _cutlass.Int32(2))
                        r0_i64 = _cutlass.Int64(r0)
                        xp = x_base_i64 + r0_i64 * x_rstride + x_col_off
                        dyp = dy_base_i64 + r0_i64 * dy_rstride + dy_col_off
                        dxp = dx_base_i64 + r0_i64 * x_rstride + x_col_off
                        p1_single(
                            xp,
                            dyp,
                            x_rstride,
                            dy_rstride,
                            rstd0,
                            zero_f,
                            sXY_thr,
                            sW_thr,
                            sDW_thr,
                            sw_slot,
                            active_mask,
                            lane_id,
                        )
                        _cute.arch.sync_threads()
                        p2_single(dxp, x_rstride, rstd0, zero_f, sXY_thr, sW_thr, sw_ping, active_mask)
                        step = step + _cutlass.Int32(1)

                    if _cutlass.const_expr(self.has_weight):
                        flush_op = _get_flush_dw_op(self.bv_bytes)
                        gdw0 = (
                            dw_base_i64
                            + _cutlass.Int64(bx) * _cutlass.Int64(self.dw_row_bytes)
                            + g_col_elem * _cutlass.Int64(4)
                        )
                        if tidx < _cutlass.Int32(self.gv):
                            flush_op(sDW_thr, gdw0)
                        if (tidx + _cutlass.Int32(self.bv)) < _cutlass.Int32(self.gv):
                            flush_op(sDW_thr + _cutlass.Uint32(8 * self.bv_bytes), gdw0 + _cutlass.Int64(self.bv * 32))

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mX: _cute.Tensor,
            mWeight: _cute.Tensor,
            mDY: _cute.Tensor,
            mRstd: _cute.Tensor,
            mDX: _cute.Tensor,
            mDWPartials: _cute.Tensor,
        ):
            if _cutlass.const_expr(self.has_weight):
                pb = _cutlass.Int32(mDWPartials.shape[0])
                grid_x = pb * _cutlass.Int32(self.grid_g_mult)
            else:
                n_rows = _cutlass.Int32(mX.shape[0])
                if _cutlass.const_expr(self.mode == "warp"):
                    rpc = _cutlass.Int32(4 * self.wr)
                    grid_x = ((n_rows + rpc - _cutlass.Int32(1)) // rpc) * _cutlass.Int32(self.ngp)
                else:
                    grid_x = ((n_rows + _cutlass.Int32(1)) // _cutlass.Int32(2)) * _cutlass.Int32(self.ng)
            self.kernel(mX, mWeight, mDY, mRstd, mDX, mDWPartials).launch(
                grid=(grid_x, 1, 1),
                block=(self.bv, 1, 1),
                stream=stream,
            )

else:  # pragma: no cover

    class CuteRmsNormFwdKernel:
        def __init__(self, *args, **kwargs):
            _require_cutlass_sm100()

    class CuteRmsNormBwdKernel:
        def __init__(self, *args, **kwargs):
            _require_cutlass_sm100()


def get_cute_rms_norm_fwd_ffi(
    *,
    num_rows: int,
    dim: int,
    group_size: int,
    has_weight: bool,
    eps: float,
    scale_offset: float,
    fp32_scale: bool,
    x_dtype,
    w_dtype,
    compute_dtype,
    out_dtype,
    save_rstd: bool,
):
    """Return cached symbolic-``N`` CuTe SM100 ``RMSNorm`` forward FFI callable."""
    _require_cutlass_sm100()
    n = int(num_rows)
    d = int(dim)
    g = int(group_size)
    ng = d // g
    x_dt = jnp.dtype(x_dtype)
    w_dt = jnp.dtype(w_dtype)
    c_dt = jnp.dtype(compute_dtype)
    o_dt = jnp.dtype(out_dtype)
    xk, wk, ck, ok = _dtype_kind(x_dt), _dtype_kind(w_dt), _dtype_kind(c_dt), _dtype_kind(o_dt)
    kernel_obj = CuteRmsNormFwdKernel(
        dim=d,
        group_size=g,
        has_weight=bool(has_weight),
        eps=float(eps),
        scale_offset=float(scale_offset),
        fp32_scale=bool(fp32_scale),
        save_rstd=bool(save_rstd),
        x_dtype_kind=xk,
        w_dtype_kind=wk,
        comp_dtype_kind=ck,
        out_dtype_kind=ok,
    )
    in_specs = (
        jax.ShapeDtypeStruct((n, d), x_dt),
        jax.ShapeDtypeStruct((d if has_weight else 1,), w_dt),
    )
    out_specs = (
        jax.ShapeDtypeStruct((n, d), o_dt),
        jax.ShapeDtypeStruct((n, ng) if save_rstd else (1, 1), jnp.float32),
    )
    tag = (
        f"rms_fwd_d{d}_g{g}_w{int(has_weight)}_sr{int(save_rstd)}_"
        f"f{int(fp32_scale)}_o{_f32_hex(scale_offset)}_e{_f32_hex(eps)}_"
        f"k{xk}{wk}{ck}{ok}"
    )
    return _build_cute_rms_ffi_call(
        kernel_obj,
        in_specs=in_specs,
        out_specs=out_specs,
        in_sym_tags=("N", None),
        out_sym_tags=("N", "N" if save_rstd else None),
        tag=tag,
    )


def get_cute_rms_norm_bwd_ffi(
    *,
    num_rows: int,
    num_blocks: int,
    dim: int,
    group_size: int,
    has_weight: bool,
    scale_offset: float,
    x_dtype,
    w_dtype,
    dy_dtype,
):
    """Return cached symbolic-``(N, PB)`` CuTe SM100 ``RMSNorm`` Stage-1 backward FFI callable."""
    _require_cutlass_sm100()
    n = int(num_rows)
    pb = int(num_blocks)
    d = int(dim)
    g = int(group_size)
    ng = d // g
    x_dt = jnp.dtype(x_dtype)
    w_dt = jnp.dtype(w_dtype)
    dy_dt = jnp.dtype(dy_dtype)
    xk, wk, dyk = _dtype_kind(x_dt), _dtype_kind(w_dt), _dtype_kind(dy_dt)
    kernel_obj = CuteRmsNormBwdKernel(
        dim=d,
        group_size=g,
        has_weight=bool(has_weight),
        scale_offset=float(scale_offset),
        x_dtype_kind=xk,
        w_dtype_kind=wk,
        dy_dtype_kind=dyk,
    )
    in_specs = (
        jax.ShapeDtypeStruct((n, d), x_dt),
        jax.ShapeDtypeStruct((d if has_weight else 1,), w_dt),
        jax.ShapeDtypeStruct((n, d), dy_dt),
        jax.ShapeDtypeStruct((n, ng), jnp.float32),
    )
    out_specs = (
        jax.ShapeDtypeStruct((n, d), x_dt),
        jax.ShapeDtypeStruct((pb, d) if has_weight else (1, 1), jnp.float32),
    )
    tag = f"rms_bwd_d{d}_g{g}_w{int(has_weight)}_o{_f32_hex(scale_offset)}_k{xk}{wk}{dyk}"
    return _build_cute_rms_ffi_call(
        kernel_obj,
        in_specs=in_specs,
        out_specs=out_specs,
        in_sym_tags=("N", None, "N", "N"),
        out_sym_tags=("N", "PB" if has_weight else None),
        tag=tag,
    )
