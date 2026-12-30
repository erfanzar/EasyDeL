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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL Stage-2 ``DWPartials[PB, D] -> DW[D]`` reducer.

Replaces multi-wave TileLang ``dw_reduce_vec`` with a single-wave coalesced
``ld.global.v4.f32`` reducer:
- Small ``D <= 256`` (e.g. ``D=128`` GDN/KDA head norm): 16 warps (512 threads)
  split ``PB`` across one 512-byte-coalesced CTA, reducing ``PB=1184`` in <4 us.
- Large ``D > 256`` (``D=512..16384``): 4 warps (128 threads) per 128-float CTA
  (4..128 CTAs -> guaranteed 1.00 wave on 148 B300 SMs), 4x-unrolled
  ``ld.global.v4.f32`` L2 streaming + 1-barrier 4-warp SMEM reduction.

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
    _mlir_llvm,
    _require_cutlass_sm100,
)


def _build_dw_reduce_accum_ptx(num_warps: int, row_bytes: int) -> str:
    """Build coalesced ``ld.global.v4.f32`` loop accumulating ``DWPartials[p, col4]`` into SMEM.

    Operands:
        ``$0`` (l): ``base_ptr`` = ``&DWPartials[warp_id, col4*4]``
        ``$1`` (r): ``s_dst_u32`` = ``&sPart[warp_id, lane, 0]`` (16B aligned)
        ``$2`` (r): ``p_count`` = number of rows owned by this warp
    """
    stride1 = num_warps * row_bytes
    stride2 = 2 * stride1
    stride3 = 3 * stride1
    stride4 = 4 * stride1
    return (
        "{\n"
        "  .reg .u64 p0, p1, p2, p3;\n"
        "  .reg .u32 rem;\n"
        "  .reg .f32 a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3, e0, e1, e2, e3;\n"
        "  .reg .pred p_ge4, p_gt0;\n"
        "  mov.f32 a0, 0f00000000; mov.f32 a1, 0f00000000; mov.f32 a2, 0f00000000; mov.f32 a3, 0f00000000;\n"
        "  mov.u64 p0, $0;\n"
        "  mov.u32 rem, $2;\n"
        f"L_dw4_loop_{num_warps}_{row_bytes}:\n"
        "  setp.ge.u32 p_ge4, rem, 4;\n"
        f"  @!p_ge4 bra L_dw1_loop_{num_warps}_{row_bytes};\n"
        f"  add.u64 p1, p0, {stride1};\n"
        f"  add.u64 p2, p0, {stride2};\n"
        f"  add.u64 p3, p0, {stride3};\n"
        "  ld.global.v4.f32 {b0, b1, b2, b3}, [p0];\n"
        "  ld.global.v4.f32 {c0, c1, c2, c3}, [p1];\n"
        "  ld.global.v4.f32 {d0, d1, d2, d3}, [p2];\n"
        "  ld.global.v4.f32 {e0, e1, e2, e3}, [p3];\n"
        "  add.rn.f32 b0, b0, c0; add.rn.f32 b1, b1, c1; add.rn.f32 b2, b2, c2; add.rn.f32 b3, b3, c3;\n"
        "  add.rn.f32 d0, d0, e0; add.rn.f32 d1, d1, e1; add.rn.f32 d2, d2, e2; add.rn.f32 d3, d3, e3;\n"
        "  add.rn.f32 b0, b0, d0; add.rn.f32 b1, b1, d1; add.rn.f32 b2, b2, d2; add.rn.f32 b3, b3, d3;\n"
        "  add.rn.f32 a0, a0, b0; add.rn.f32 a1, a1, b1; add.rn.f32 a2, a2, b2; add.rn.f32 a3, a3, b3;\n"
        f"  add.u64 p0, p0, {stride4};\n"
        "  sub.u32 rem, rem, 4;\n"
        f"  bra L_dw4_loop_{num_warps}_{row_bytes};\n"
        f"L_dw1_loop_{num_warps}_{row_bytes}:\n"
        "  setp.gt.u32 p_gt0, rem, 0;\n"
        f"  @!p_gt0 bra L_dw_done_{num_warps}_{row_bytes};\n"
        "  ld.global.v4.f32 {b0, b1, b2, b3}, [p0];\n"
        "  add.rn.f32 a0, a0, b0; add.rn.f32 a1, a1, b1; add.rn.f32 a2, a2, b2; add.rn.f32 a3, a3, b3;\n"
        f"  add.u64 p0, p0, {stride1};\n"
        "  sub.u32 rem, rem, 1;\n"
        f"  bra L_dw1_loop_{num_warps}_{row_bytes};\n"
        f"L_dw_done_{num_warps}_{row_bytes}:\n"
        "  st.shared::cta.v4.f32 [$1], {a0, a1, a2, a3};\n"
        "}"
    )


def _build_dw_reduce_store_ptx(num_warps: int, w_kind: int) -> str:
    """Build warp-0 reduction of ``sPart[0..num_warps-1, lane, 0..3]`` and coalesced store to ``DW``.

    Operands:
        ``$0`` (r): ``s_lane_base_u32`` = ``&sPart[0, lane, 0]``
        ``$1`` (l): ``g_out_i64`` = ``&DW[col4 * 4]``
    """
    warp_stride_bytes = 32 * 16  # 32 lanes * 16 bytes
    lines = [
        "{",
        "  .reg .f32 a0, a1, a2, a3, b0, b1, b2, b3;",
    ]
    if w_kind in (1, 2):
        lines.append("  .reg .b32 p0, p1;")
    lines.append("  ld.shared::cta.v4.f32 {a0, a1, a2, a3}, [$0];")
    for w_i in range(1, num_warps):
        off = w_i * warp_stride_bytes
        lines.extend(
            [
                f"  ld.shared::cta.v4.f32 {{b0, b1, b2, b3}}, [$0 + {off}];",
                "  add.rn.f32 a0, a0, b0; add.rn.f32 a1, a1, b1; add.rn.f32 a2, a2, b2; add.rn.f32 a3, a3, b3;",
            ]
        )
    if w_kind == 0:
        lines.append("  st.global.v4.f32 [$1], {a0, a1, a2, a3};")
    elif w_kind == 1:
        lines.extend(
            [
                "  cvt.rn.bf16x2.f32 p0, a1, a0;",
                "  cvt.rn.bf16x2.f32 p1, a3, a2;",
                "  st.global.v2.b32 [$1], {p0, p1};",
            ]
        )
    else:
        lines.extend(
            [
                "  cvt.rn.f16x2.f32 p0, a1, a0;",
                "  cvt.rn.f16x2.f32 p1, a3, a2;",
                "  st.global.v2.b32 [$1], {p0, p1};",
            ]
        )
    lines.append("}")
    return "\n".join(lines)


if _HAS_CUTLASS_SM100:
    _DW_ACCUM_OP_CACHE = {}
    _DW_STORE_OP_CACHE = {}

    def _get_dw_accum_op(num_warps: int, row_bytes: int):
        key = (int(num_warps), int(row_bytes))
        op = _DW_ACCUM_OP_CACHE.get(key)
        if op is not None:
            return op
        ptx_body = _build_dw_reduce_accum_ptx(key[0], key[1])

        @_dsl_user_op
        def _op(
            base_ptr: _cutlass.Int64,
            s_dst_u32: _cutlass.Uint32,
            p_count: _cutlass.Uint32,
            *,
            loc=None,
            ip=None,
        ):
            _mlir_llvm.inline_asm(
                None,
                [
                    base_ptr.ir_value(loc=loc, ip=ip),
                    s_dst_u32.ir_value(loc=loc, ip=ip),
                    p_count.ir_value(loc=loc, ip=ip),
                ],
                ptx_body,
                "l,r,r,~{memory}",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )

        _DW_ACCUM_OP_CACHE[key] = _op
        return _op

    def _get_dw_store_op(num_warps: int, w_kind: int):
        key = (int(num_warps), int(w_kind))
        op = _DW_STORE_OP_CACHE.get(key)
        if op is not None:
            return op
        ptx_body = _build_dw_reduce_store_ptx(key[0], key[1])

        @_dsl_user_op
        def _op(
            s_lane_base: _cutlass.Uint32,
            g_out_i64: _cutlass.Int64,
            *,
            loc=None,
            ip=None,
        ):
            _mlir_llvm.inline_asm(
                None,
                [
                    s_lane_base.ir_value(loc=loc, ip=ip),
                    g_out_i64.ir_value(loc=loc, ip=ip),
                ],
                ptx_body,
                "r,l,~{memory}",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )

        _DW_STORE_OP_CACHE[key] = _op
        return _op

    class CuteDwReduceKernel:
        """Single-wave coalesced ``ld.global.v4.f32`` Stage-2 ``DWPartials[PB, D] -> DW[D]`` reducer."""

        def __init__(self, *, dim: int, w_dtype_kind: int):
            self.dim = int(dim)
            self.w_dtype_kind = int(w_dtype_kind)  # 0=f32, 1=bf16, 2=fp16
            if self.dim <= 0 or (self.dim % 4) != 0:
                raise ValueError(f"CuteDwReduceKernel requires D % 4 == 0, got {self.dim}.")
            if self.w_dtype_kind not in (0, 1, 2):
                raise ValueError(f"CuteDwReduceKernel unsupported w_dtype_kind={self.w_dtype_kind}.")
            self.d4 = self.dim // 4
            self.num_warps = 16 if self.dim <= 256 else 4
            self.num_threads = self.num_warps * 32
            self.grid_x = (self.d4 + 31) // 32
            self.exact_cta = (self.d4 % 32) == 0
            self.row_bytes = self.dim * 4
            self.out_v4_bytes = 16 if self.w_dtype_kind == 0 else 8

        @_cute.kernel
        def kernel(
            self,
            mDWPartials: _cute.Tensor,
            mDW: _cute.Tensor,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, _ = _cute.arch.block_idx()

            pb_i32 = _cutlass.Int32(mDWPartials.shape[0])
            warp_id = tidx >> _cutlass.Int32(5)
            lane_id = tidx & _cutlass.Int32(31)
            col4 = (bidx << _cutlass.Int32(5)) + lane_id

            smem = _cu_utils.SmemAllocator()
            sPart = smem.allocate_tensor(
                _cutlass.Float32,
                _cute.make_layout((self.num_warps * 32 * 4,)),
                byte_alignment=128,
            )
            sPart_base = _cutlass.Uint32(sPart.iterator.toint())
            s_dst = sPart_base + _cutlass.Uint32(((warp_id << _cutlass.Int32(5)) + lane_id) << _cutlass.Int32(4))

            p_cnt = _cutlass.Int32(0)
            if warp_id < pb_i32:
                p_cnt = ((pb_i32 - _cutlass.Int32(1) - warp_id) // _cutlass.Int32(self.num_warps)) + _cutlass.Int32(1)

            accum_op = _get_dw_accum_op(self.num_warps, self.row_bytes)
            store_op = _get_dw_store_op(self.num_warps, self.w_dtype_kind)
            p_base = (
                _cutlass.Int64(mDWPartials.iterator.toint())
                + _cutlass.Int64(warp_id) * _cutlass.Int64(self.row_bytes)
                + (_cutlass.Int64(col4) << _cutlass.Int64(4))
            )

            if _cutlass.const_expr(self.exact_cta):
                accum_op(p_base, s_dst, _cutlass.Uint32(p_cnt))
            else:
                if col4 < _cutlass.Int32(self.d4):
                    accum_op(p_base, s_dst, _cutlass.Uint32(p_cnt))

            _cute.arch.sync_threads()

            s_lane = sPart_base + _cutlass.Uint32(lane_id << _cutlass.Int32(4))
            g_out = _cutlass.Int64(mDW.iterator.toint()) + _cutlass.Int64(col4) * _cutlass.Int64(self.out_v4_bytes)
            if _cutlass.const_expr(self.exact_cta):
                if warp_id == _cutlass.Int32(0):
                    store_op(s_lane, g_out)
            else:
                if (warp_id == _cutlass.Int32(0)) & (col4 < _cutlass.Int32(self.d4)):
                    store_op(s_lane, g_out)

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mDWPartials: _cute.Tensor,
            mDW: _cute.Tensor,
        ):
            self.kernel(mDWPartials, mDW).launch(
                grid=(self.grid_x, 1, 1),
                block=(self.num_threads, 1, 1),
                stream=stream,
            )

else:  # pragma: no cover

    class CuteDwReduceKernel:
        def __init__(self, *args, **kwargs):
            _require_cutlass_sm100()


def get_cute_dw_reduce_ffi(*, num_blocks: int, dim: int, w_dtype):
    """Return cached symbolic-``PB`` CuTe SM100 Stage-2 ``DWPartials[PB, D] -> DW[D]`` reducer FFI."""
    _require_cutlass_sm100()
    pb = int(num_blocks)
    d = int(dim)
    w_dt = jnp.dtype(w_dtype)
    w_kind = _dtype_kind(w_dt)
    kernel_obj = CuteDwReduceKernel(dim=d, w_dtype_kind=w_kind)
    in_specs = (jax.ShapeDtypeStruct((pb, d), jnp.float32),)
    out_specs = (jax.ShapeDtypeStruct((d,), w_dt),)
    return _build_cute_rms_ffi_call(
        kernel_obj,
        in_specs=in_specs,
        out_specs=out_specs,
        in_sym_tags=("PB",),
        out_sym_tags=(None,),
        tag=f"dw_reduce_d{d}_w{w_kind}",
    )
