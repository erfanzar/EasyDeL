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

"""Blackwell SM100+ CUTLASS CuTe DSL fused MoE down-projection backward kernel.

Fuses the MoE down-projection backward ``dlhs`` GEMM and elementwise router-weight
reduction/scaling block into a single 2-CTA ``tcgen05`` persistent kernel pass:

    u        = g_sorted @ W_d^T        (kept in TMEM FP32; never written to HBM)
    dw_sorted[m] = sum_i(u[m, i] * h[m, i])   (FP32, coalesced L2 red.global.add.f32)
    dh[m, i]     = bf16(w_sorted[m] * u[m, i])
    h_scaled[m,i]= bf16(w_sorted[m] * h[m, i])

All ``[M, I]`` epilogue reads/writes use 100% coalesced 128-bit streaming
transactions (``ld.global.cs.v4.b32`` / ``st.global.cs.v4.b32``) + TMA S2G
stores for ``dh``, overlapped with the next ``tcgen05`` MMA while preserving
``ab_stages=6`` (225 KiB SMEM) and Warp-7 concurrent tail-row zeroing for EP=8
unassigned slots.

Note:
    Intentionally omits ``from __future__ import annotations`` so CuTe DSL
    ``@cute.struct``, ``@cute.jit``, and ``@cute.kernel`` inspect live type
    objects at decoration and compilation time.
"""

import jax
import jax.numpy as jnp

from ._cute_impl_fwd import _select_fwd_tile
from ._cute_kernels import (
    _HAS_CUTLASS_SM100,
    _alloc_smem_tensor,
    _build_cute_gmm_ffi_call,
    _get_persistent_num_sms,
    _make_mma_op_bf16,
    _make_sw128_k_layout,
    _next_pow2,
    _permute_tensor,
    _require_cutlass_sm100,
)

if _HAS_CUTLASS_SM100:
    from ._cute_kernels import (
        _MAJOR_MODE,
        _MAKE_TMA_A,
        _MAKE_TMA_B,
        _PIPE_TMA_UMMA_HAS_MCAST_SIG,
        _REG_DEC,
        _REG_INC,
        _atomic_add_u32,
        _cpasync,
        _cu_pipe,
        _cu_utils,
        _cuda_drv,
        _cute,
        _cutlass,
        _dsl_user_op,
        _fence_mbar_init_cluster,
        _ld_shared_s32,
        _lds128_stg128,
        _make_static_mbar_wait,
        _mbar_arrive_1cta,
        _mbar_arrive_cta0,
        _mbar_init_cnt,
        _mlir_ir,
        _mlir_llvm,
        _sched_bcast_1cta,
        _sched_bcast_2cta,
        _sched_bcast_4cta,
        _sm100_utils,
        _stg128_zero,
        _tcgen05,
    )


def _build_ldg128_x1_sts_scale_stg_ptx_body() -> str:
    """Build 128-bit single-row PTX: load ``h`` -> store raw ``h`` to SMEM + store ``bf16(h * w)`` to GMEM.

    Operands:
        ``$0`` (l): ``h`` GMEM byte address (16-byte aligned, 8x bf16).
        ``$1`` (r): SMEM byte address in ``sC[epi_stg]`` (16-byte aligned, swizzled).
        ``$2`` (l): ``h_scaled`` GMEM byte address (16-byte aligned, 8x bf16).
        ``$3`` (f): scalar FP32 router weight ``w``.
    """
    lines = [
        "{",
        "  .reg .b32 h0, h1, h2, h3, t0, t1, o0, o1, o2, o3;",
        "  .reg .f32 f0, f1;",
        "  ld.global.cs.v4.b32 {h0, h1, h2, h3}, [$0];",
        "  st.shared::cta.v4.b32 [$1], {h0, h1, h2, h3};",
    ]
    for i in range(4):
        lines.extend(
            [
                f"  shl.b32 t0, h{i}, 16; mov.b32 f0, t0; mul.rn.f32 f0, f0, $3;",
                f"  and.b32 t1, h{i}, 0xffff0000; mov.b32 f1, t1; mul.rn.f32 f1, f1, $3;",
                f"  cvt.rn.bf16x2.f32 o{i}, f1, f0;",
            ]
        )
    lines.extend(
        [
            "  st.global.cs.v4.b32 [$2], {o0, o1, o2, o3};",
            "}",
        ]
    )
    return "\n".join(lines)


def _build_ldg128_x4_sts_scale_stg_ptx_body() -> str:
    """Build 4-row batched 128-bit PTX issuing 4 back-to-back ``ld.global.cs.v4.b32`` for 4x HBM MLP.

    Operands:
        ``$0`` (l): row-0 ``h`` GMEM byte address.
        ``$1`` (l): row-0 ``h_scaled`` GMEM byte address.
        ``$2`` (l): 16-row byte stride (``16 * n_cols * 2``).
        ``$3`` (r): row-0 SMEM byte address in ``sC[epi_stg]`` (step +2048 B per +16 rows).
        ``$4..$7`` (f): scalar FP32 weights ``w0..w3`` for the 4 rows.
    """
    lines = [
        "{",
        "  .reg .u64 ha1, ha2, ha3, hsa;",
        "  .reg .b32 a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3;",
        "  .reg .b32 t0, t1, o0, o1, o2, o3;",
        "  .reg .u32 sa;",
        "  .reg .f32 f0, f1;",
        "  add.u64 ha1, $0, $2;",
        "  add.u64 ha2, ha1, $2;",
        "  add.u64 ha3, ha2, $2;",
        "  ld.global.cs.v4.b32 {a0, a1, a2, a3}, [$0];",
        "  ld.global.cs.v4.b32 {b0, b1, b2, b3}, [ha1];",
        "  ld.global.cs.v4.b32 {c0, c1, c2, c3}, [ha2];",
        "  ld.global.cs.v4.b32 {d0, d1, d2, d3}, [ha3];",
        "  mov.u32 sa, $3;",
        "  mov.u64 hsa, $1;",
    ]
    prefixes = ("a", "b", "c", "d")
    for row_i, p in enumerate(prefixes):
        w_op = f"${4 + row_i}"
        if row_i > 0:
            lines.append("  add.u32 sa, sa, 2048;")
            lines.append("  add.u64 hsa, hsa, $2;")
        lines.append(f"  st.shared::cta.v4.b32 [sa], {{{p}0, {p}1, {p}2, {p}3}};")
        for j in range(4):
            lines.extend(
                [
                    f"  shl.b32 t0, {p}{j}, 16; mov.b32 f0, t0; mul.rn.f32 f0, f0, {w_op};",
                    f"  and.b32 t1, {p}{j}, 0xffff0000; mov.b32 f1, t1; mul.rn.f32 f1, f1, {w_op};",
                    f"  cvt.rn.bf16x2.f32 o{j}, f1, f0;",
                ]
            )
        lines.append("  st.global.cs.v4.b32 [hsa], {o0, o1, o2, o3};")
    lines.append("}")
    return "\n".join(lines)


def _build_fused_down_bwd_8_ptx_body(*, relu2_bwd: bool = False) -> str:
    """Build 8-wide PTX: read ``h`` from SMEM, accumulate ``dot += u * h``, overwrite SMEM with ``dh``.

    When ``relu2_bwd=True``, fuses ``relu2`` backward into ``dh`` using ``h``
    already loaded in registers (``dh = bf16(u * (2.0 * w_row) * sqrt(max(h, 0.0)))``)
    at zero extra HBM traffic.

    Operands:
        ``$0`` (=f): updated FP32 dot-product accumulator.
        ``$1`` (r): SMEM byte address (reads 8x bf16 ``h``, overwrites with 8x bf16 ``dh``).
        ``$2`` (f): incoming FP32 dot-product accumulator.
        ``$3`` (f): scalar FP32 router weight ``w_row``.
        ``$4..$11`` (f): 8x FP32 TMEM accumulator values ``u0..u7``.
    """
    lines = [
        "{",
        "  .reg .b32 h0, h1, h2, h3, t0, t1, o0, o1, o2, o3;",
        ("  .reg .f32 fh0, fh1, d0, d1, acc, w2, r0, r1;" if relu2_bwd else "  .reg .f32 fh0, fh1, d0, d1, acc;"),
        "  mov.f32 acc, $2;",
        "  ld.shared::cta.v4.b32 {h0, h1, h2, h3}, [$1];",
    ]
    if relu2_bwd:
        lines.append("  mul.rn.f32 w2, $3, 0f40000000;")
    for i in range(4):
        u_lo = 4 + 2 * i
        u_hi = 5 + 2 * i
        lines.extend(
            [
                f"  shl.b32 t0, h{i}, 16; mov.b32 fh0, t0;",
                f"  and.b32 t1, h{i}, 0xffff0000; mov.b32 fh1, t1;",
                f"  fma.rn.f32 acc, ${u_lo}, fh0, acc;",
                f"  fma.rn.f32 acc, ${u_hi}, fh1, acc;",
            ]
        )
        if relu2_bwd:
            lines.extend(
                [
                    "  max.f32 r0, fh0, 0f00000000;",
                    "  sqrt.approx.ftz.f32 r0, r0;",
                    f"  mul.rn.f32 d0, ${u_lo}, w2;",
                    "  mul.rn.f32 d0, d0, r0;",
                    "  max.f32 r1, fh1, 0f00000000;",
                    "  sqrt.approx.ftz.f32 r1, r1;",
                    f"  mul.rn.f32 d1, ${u_hi}, w2;",
                    "  mul.rn.f32 d1, d1, r1;",
                    f"  cvt.rn.bf16x2.f32 o{i}, d1, d0;",
                ]
            )
        else:
            lines.extend(
                [
                    f"  mul.rn.f32 d0, ${u_lo}, $3;",
                    f"  mul.rn.f32 d1, ${u_hi}, $3;",
                    f"  cvt.rn.bf16x2.f32 o{i}, d1, d0;",
                ]
            )
    lines.extend(
        [
            "  st.shared::cta.v4.b32 [$1], {o0, o1, o2, o3};",
            "  mov.f32 $0, acc;",
            "}",
        ]
    )
    return "\n".join(lines)


def _normalize_dh_act_bwd(dh_act_bwd: str | None) -> tuple[str | None, int]:
    """Validate and canonicalize optional fused activation backward applied to ``dh``."""
    if dh_act_bwd is None:
        return None, 0
    name = str(dh_act_bwd).strip().lower()
    if name == "relu2":
        return "relu2", 1
    raise ValueError(f"Unsupported dh_act_bwd={dh_act_bwd!r}; expected None or 'relu2'.")


def _select_down_bwd_fused_reg_reconfig(k: int, n: int) -> bool:
    """Return True when WG0=232/WG1=64 register reconfiguration wins on Blackwell SM100+.

    Measured on B300: ``rc=1`` saves ``-11.4 ms/23L`` on wide Nemotron 3.5
    (``K=2688, N=1856``) while ``rc=0`` stays slightly faster for ``N <= 1024``.
    """
    return int(n) >= 1536 and int(k) >= 2048


if _HAS_CUTLASS_SM100:
    _PTX_LDG128_X1_STS_SCALE_STG = _build_ldg128_x1_sts_scale_stg_ptx_body()
    _PTX_LDG128_X4_STS_SCALE_STG = _build_ldg128_x4_sts_scale_stg_ptx_body()
    _PTX_FUSED_DOWN_BWD_8 = _build_fused_down_bwd_8_ptx_body(relu2_bwd=False)
    _PTX_FUSED_DOWN_BWD_8_RELU2 = _build_fused_down_bwd_8_ptx_body(relu2_bwd=True)

    _mbar_wait_dbwd_se = _make_static_mbar_wait("dbwd_se")
    _mbar_wait_dbwd_w4 = _make_static_mbar_wait("dbwd_w4")
    _mbar_wait_dbwd_w5 = _make_static_mbar_wait("dbwd_w5")
    _mbar_wait_dbwd_wg0 = _make_static_mbar_wait("dbwd_wg0")

    @_dsl_user_op
    def _ldg128_x1_sts_scale_stg(
        h_addr_i64: _cutlass.Int64,
        s_addr_u32: _cutlass.Uint32,
        hs_addr_i64: _cutlass.Int64,
        w_f32: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                h_addr_i64.ir_value(loc=loc, ip=ip),
                s_addr_u32.ir_value(loc=loc, ip=ip),
                hs_addr_i64.ir_value(loc=loc, ip=ip),
                w_f32.ir_value(loc=loc, ip=ip),
            ],
            _PTX_LDG128_X1_STS_SCALE_STG,
            "l,r,l,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _ldg128_x4_sts_scale_stg(
        h_addr0_i64: _cutlass.Int64,
        hs_addr0_i64: _cutlass.Int64,
        row16_stride_i64: _cutlass.Int64,
        s_addr0_u32: _cutlass.Uint32,
        w0: _cutlass.Float32,
        w1: _cutlass.Float32,
        w2: _cutlass.Float32,
        w3: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                h_addr0_i64.ir_value(loc=loc, ip=ip),
                hs_addr0_i64.ir_value(loc=loc, ip=ip),
                row16_stride_i64.ir_value(loc=loc, ip=ip),
                s_addr0_u32.ir_value(loc=loc, ip=ip),
                w0.ir_value(loc=loc, ip=ip),
                w1.ir_value(loc=loc, ip=ip),
                w2.ir_value(loc=loc, ip=ip),
                w3.ir_value(loc=loc, ip=ip),
            ],
            _PTX_LDG128_X4_STS_SCALE_STG,
            "l,l,l,r,f,f,f,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _fused_down_bwd_8(
        addr_u32: _cutlass.Uint32,
        dot_in: _cutlass.Float32,
        w_row: _cutlass.Float32,
        u0: _cutlass.Float32,
        u1: _cutlass.Float32,
        u2: _cutlass.Float32,
        u3: _cutlass.Float32,
        u4: _cutlass.Float32,
        u5: _cutlass.Float32,
        u6: _cutlass.Float32,
        u7: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [
                addr_u32.ir_value(loc=loc, ip=ip),
                dot_in.ir_value(loc=loc, ip=ip),
                w_row.ir_value(loc=loc, ip=ip),
                u0.ir_value(loc=loc, ip=ip),
                u1.ir_value(loc=loc, ip=ip),
                u2.ir_value(loc=loc, ip=ip),
                u3.ir_value(loc=loc, ip=ip),
                u4.ir_value(loc=loc, ip=ip),
                u5.ir_value(loc=loc, ip=ip),
                u6.ir_value(loc=loc, ip=ip),
                u7.ir_value(loc=loc, ip=ip),
            ],
            _PTX_FUSED_DOWN_BWD_8,
            "=f,r,f,f,f,f,f,f,f,f,f,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _fused_down_bwd_8_relu2(
        addr_u32: _cutlass.Uint32,
        dot_in: _cutlass.Float32,
        w_row: _cutlass.Float32,
        u0: _cutlass.Float32,
        u1: _cutlass.Float32,
        u2: _cutlass.Float32,
        u3: _cutlass.Float32,
        u4: _cutlass.Float32,
        u5: _cutlass.Float32,
        u6: _cutlass.Float32,
        u7: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ) -> _cutlass.Float32:
        f32_ty = _mlir_ir.F32Type.get()
        res = _mlir_llvm.inline_asm(
            f32_ty,
            [
                addr_u32.ir_value(loc=loc, ip=ip),
                dot_in.ir_value(loc=loc, ip=ip),
                w_row.ir_value(loc=loc, ip=ip),
                u0.ir_value(loc=loc, ip=ip),
                u1.ir_value(loc=loc, ip=ip),
                u2.ir_value(loc=loc, ip=ip),
                u3.ir_value(loc=loc, ip=ip),
                u4.ir_value(loc=loc, ip=ip),
                u5.ir_value(loc=loc, ip=ip),
                u6.ir_value(loc=loc, ip=ip),
                u7.ir_value(loc=loc, ip=ip),
            ],
            _PTX_FUSED_DOWN_BWD_8_RELU2,
            "=f,r,f,f,f,f,f,f,f,f,f,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Float32(getattr(res, "res", res))

    @_dsl_user_op
    def _red_global_add_f32(g_addr_i64: _cutlass.Int64, val_f32: _cutlass.Float32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [g_addr_i64.ir_value(loc=loc, ip=ip), val_f32.ir_value(loc=loc, ip=ip)],
            "red.relaxed.gpu.global.add.f32 [$0], $1;",
            "l,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    class CuteGmmDownBwdFusedKernel:
        """Warp-specialized persistent Blackwell SM100+ fused MoE down-projection backward kernel."""

        def __init__(
            self,
            *,
            transpose_rhs=True,
            use_2cta=True,
            cluster_n=1,
            bm_tile=256,
            bn_tile=256,
            bk=64,
            ab_stages=6,
            acc_stages=2,
            panel_m=8,
            dynamic_sched=True,
            use_reg_reconfig=False,
            dh_act_bwd=None,
            num_sms=148,
        ):
            self.is_two_cta = bool(use_2cta)
            self.cluster_n = int(cluster_n)
            if self.cluster_n not in (1, 2):
                raise ValueError(f"cluster_n must be 1 or 2, got {self.cluster_n}.")
            if self.cluster_n > 1 and not self.is_two_cta:
                raise ValueError("cluster_n > 1 requires use_2cta=True.")
            self.dynamic_sched = bool(dynamic_sched)
            self.use_reg_reconfig = bool(use_reg_reconfig)
            _, self.dh_act_bwd_mode = _normalize_dh_act_bwd(dh_act_bwd)
            self.transpose_rhs = bool(transpose_rhs)
            self.cta_group = _tcgen05.CtaGroup.TWO if self.is_two_cta else _tcgen05.CtaGroup.ONE
            self.cluster_m = 2 if self.is_two_cta else 1
            self.cluster_size = self.cluster_m * self.cluster_n
            self.num_clusters = max(1, int(num_sms) // self.cluster_size)
            self.grid_ctas = self.num_clusters * self.cluster_size

            self.bm_tile = int(bm_tile)
            self.bm_cta = 128
            self.bn_tile = int(bn_tile)
            self.bk = int(bk)
            self.num_ab_stages = int(ab_stages)
            self.num_acc_stages = int(acc_stages)
            self.panel_m = int(panel_m)
            self.sched_stages = 8
            self.epi_n = 64
            self.epi_stages = 2
            self.num_epi_sub = self.bn_tile // self.epi_n
            self.tmem_cols_used = self.bn_tile * self.num_acc_stages
            self.tmem_alloc_cols = _next_pow2(self.tmem_cols_used)
            if self.tmem_alloc_cols > 512:
                raise ValueError(f"tmem_alloc_cols={self.tmem_alloc_cols} exceeds SM100 512-column TMEM limit.")
            self.epi_threads_cluster = 256 if self.is_two_cta else 128
            self.ab_tx_bytes = (self.bm_tile * self.bk + self.bn_tile * self.bk) * 2
            self.empty_cnt_host = (5 * self.cluster_n) if self.is_two_cta else 3
            self.a_major = _MAJOR_MODE.K
            self.b_major = _MAJOR_MODE.K if self.transpose_rhs else _MAJOR_MODE.MN
            self.reg_wg0 = 232
            self.reg_wg1 = 64

            ab_mbar_cnt = self.num_ab_stages * 2
            acc_mbar_cnt = self.num_acc_stages * 2
            sched_stages = self.sched_stages

            @_cute.struct
            class _DownBwdSharedStorage:
                ab_mbar: _cute.struct.MemRange[_cutlass.Int64, ab_mbar_cnt]
                acc_mbar: _cute.struct.MemRange[_cutlass.Int64, acc_mbar_cnt]
                sched_full_mbar: _cute.struct.MemRange[_cutlass.Int64, sched_stages]
                sched_empty_mbar: _cute.struct.MemRange[_cutlass.Int64, sched_stages]
                s_work: _cute.struct.MemRange[_cutlass.Int32, sched_stages]
                tmem_dealloc_mbar: _cutlass.Int64
                tmem_holding_buf: _cutlass.Int32

            self.shared_storage = _DownBwdSharedStorage

        @_cute.kernel
        def zero_dw_kernel(self, mDW: _cute.Tensor, m_rows: _cutlass.Int32):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, _ = _cute.arch.block_idx()
            total_threads = _cutlass.Int32(self.grid_ctas * 256)
            tid = bidx * _cutlass.Int32(256) + tidx
            zero_f32 = _cutlass.Float32(0.0)
            num_iters = _cutlass.Int32(0)
            if tid < m_rows:
                num_iters = (m_rows - tid + total_threads - _cutlass.Int32(1)) // total_threads
            for it in _cutlass.range(0, num_iters):
                mDW[tid + it * total_threads] = zero_f32

        @_cute.kernel
        def schedule_kernel(
            self,
            mGroupSizes: _cute.Tensor,
            mTileGroup: _cute.Tensor,
            mTileRowStart: _cute.Tensor,
            mTileRowCount: _cute.Tensor,
            mWorkPack: _cute.Tensor,
            mMeta: _cute.Tensor,
            m_rows: _cutlass.Int32,
            num_n_tiles: _cutlass.Int32,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            num_e = mGroupSizes.shape[0]
            num_e_i32 = _cutlass.Int32(num_e)
            bm_i32 = _cutlass.Int32(self.bm_tile)
            bm_m1 = _cutlass.Int32(self.bm_tile - 1)
            panel_m_i32 = _cutlass.Int32(self.panel_m)
            panel_work = panel_m_i32 * num_n_tiles
            bm_is_pow2 = (self.bm_tile & (self.bm_tile - 1)) == 0
            bm_shift = self.bm_tile.bit_length() - 1
            panel_is_pow2 = (self.panel_m & (self.panel_m - 1)) == 0
            panel_shift = self.panel_m.bit_length() - 1

            if _cutlass.const_expr(isinstance(num_e, int) and num_e <= 1024):
                bs_steps = (num_e - 1).bit_length()
                num_chunks = _cutlass.Int32(1)
            else:
                bs_steps = 10
                num_chunks = (num_e_i32 + _cutlass.Int32(1023)) >> _cutlass.Int32(10)

            smem = _cu_utils.SmemAllocator()
            s_g_eff = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((1024,)), byte_alignment=16)
            s_row_start = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((1024,)), byte_alignment=16)
            s_tile_start = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((1028,)), byte_alignment=16)
            s_scan_a = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((256,)), byte_alignment=16)
            s_scan_b = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((256,)), byte_alignment=16)

            row_cursor = _cutlass.Int32(0)
            tile_cursor = _cutlass.Int32(0)

            t4 = tidx << _cutlass.Int32(2)
            for chunk_idx in _cutlass.range(0, num_chunks):
                base_e = chunk_idx << _cutlass.Int32(10)
                chunk_e = num_e_i32 - base_e
                if chunk_e > _cutlass.Int32(1024):
                    chunk_e = _cutlass.Int32(1024)
                rem_m = m_rows - row_cursor

                for k_ld in _cutlass.range_constexpr(4):
                    loc_i = _cutlass.Int32(k_ld * 256) + tidx
                    val_g = _cutlass.Int32(0)
                    if loc_i < chunk_e:
                        val_g = mGroupSizes[base_e + loc_i]
                        if val_g < _cutlass.Int32(0):
                            val_g = _cutlass.Int32(0)
                        if val_g > rem_m:
                            val_g = rem_m
                    s_g_eff[loc_i] = val_g
                _cute.arch.sync_threads()

                v0 = s_g_eff[t4]
                v1 = s_g_eff[t4 + _cutlass.Int32(1)]
                v2 = s_g_eff[t4 + _cutlass.Int32(2)]
                v3 = s_g_eff[t4 + _cutlass.Int32(3)]
                p1 = v0
                r1 = rem_m - p1
                c1 = v1
                if c1 > r1:
                    c1 = r1
                p2 = p1 + c1
                r2 = rem_m - p2
                c2 = v2
                if c2 > r2:
                    c2 = r2
                p3 = p2 + c2
                r3 = rem_m - p3
                c3 = v3
                if c3 > r3:
                    c3 = r3
                t_sum = p3 + c3
                s_scan_a[tidx] = t_sum
                _cute.arch.sync_threads()

                for bit in _cutlass.range_constexpr(8):
                    offset = 1 << bit
                    if _cutlass.const_expr((bit & 1) == 0):
                        val = s_scan_a[tidx]
                        if tidx >= _cutlass.Int32(offset):
                            other = s_scan_a[tidx - _cutlass.Int32(offset)]
                            room = rem_m - other
                            if val > room:
                                val = room
                            val = other + val
                        s_scan_b[tidx] = val
                    else:
                        val = s_scan_b[tidx]
                        if tidx >= _cutlass.Int32(offset):
                            other = s_scan_b[tidx - _cutlass.Int32(offset)]
                            room = rem_m - other
                            if val > room:
                                val = room
                            val = other + val
                        s_scan_a[tidx] = val
                    _cute.arch.sync_threads()

                chunk_rows = s_scan_a[255]
                blk_base = _cutlass.Int32(0)
                if tidx > _cutlass.Int32(0):
                    blk_base = s_scan_a[tidx - _cutlass.Int32(1)]
                s0 = blk_base
                rm0 = rem_m - blk_base
                d1 = p1
                if d1 > rm0:
                    d1 = rm0
                s1 = blk_base + d1
                d2 = p2
                if d2 > rm0:
                    d2 = rm0
                s2 = blk_base + d2
                d3 = p3
                if d3 > rm0:
                    d3 = rm0
                s3 = blk_base + d3
                d4 = t_sum
                if d4 > rm0:
                    d4 = rm0
                s4 = blk_base + d4

                g0 = s1 - s0
                g1 = s2 - s1
                g2 = s3 - s2
                g3 = s4 - s3
                s_row_start[t4] = row_cursor + s0
                s_row_start[t4 + _cutlass.Int32(1)] = row_cursor + s1
                s_row_start[t4 + _cutlass.Int32(2)] = row_cursor + s2
                s_row_start[t4 + _cutlass.Int32(3)] = row_cursor + s3
                s_g_eff[t4] = g0
                s_g_eff[t4 + _cutlass.Int32(1)] = g1
                s_g_eff[t4 + _cutlass.Int32(2)] = g2
                s_g_eff[t4 + _cutlass.Int32(3)] = g3

                if _cutlass.const_expr(bm_is_pow2):
                    n0 = (g0 + bm_m1) >> _cutlass.Int32(bm_shift)
                    n1 = (g1 + bm_m1) >> _cutlass.Int32(bm_shift)
                    n2 = (g2 + bm_m1) >> _cutlass.Int32(bm_shift)
                    n3 = (g3 + bm_m1) >> _cutlass.Int32(bm_shift)
                else:
                    n0 = (g0 + bm_m1) // bm_i32
                    n1 = (g1 + bm_m1) // bm_i32
                    n2 = (g2 + bm_m1) // bm_i32
                    n3 = (g3 + bm_m1) // bm_i32

                _cute.arch.sync_threads()
                s_scan_a[tidx] = n0 + n1 + n2 + n3
                _cute.arch.sync_threads()

                for bit in _cutlass.range_constexpr(8):
                    offset = 1 << bit
                    if _cutlass.const_expr((bit & 1) == 0):
                        val_t = s_scan_a[tidx]
                        if tidx >= _cutlass.Int32(offset):
                            val_t = s_scan_a[tidx - _cutlass.Int32(offset)] + val_t
                        s_scan_b[tidx] = val_t
                    else:
                        val_t = s_scan_b[tidx]
                        if tidx >= _cutlass.Int32(offset):
                            val_t = s_scan_b[tidx - _cutlass.Int32(offset)] + val_t
                        s_scan_a[tidx] = val_t
                    _cute.arch.sync_threads()

                chunk_tiles = s_scan_a[255]
                mt_base = _cutlass.Int32(0)
                if tidx > _cutlass.Int32(0):
                    mt_base = s_scan_a[tidx - _cutlass.Int32(1)]
                s_tile_start[t4] = mt_base
                s_tile_start[t4 + _cutlass.Int32(1)] = mt_base + n0
                s_tile_start[t4 + _cutlass.Int32(2)] = mt_base + n0 + n1
                s_tile_start[t4 + _cutlass.Int32(3)] = mt_base + n0 + n1 + n2
                if tidx == _cutlass.Int32(255):
                    s_tile_start[1024] = chunk_tiles
                _cute.arch.sync_threads()

                t_iters = (chunk_tiles + _cutlass.Int32(255)) >> _cutlass.Int32(8)
                for it in _cutlass.range(0, t_iters):
                    t = (it << _cutlass.Int32(8)) + tidx
                    if t < chunk_tiles:
                        lo = _cutlass.Int32(0)
                        hi = chunk_e - _cutlass.Int32(1)
                        if _cutlass.const_expr(bs_steps > 0):
                            for _bs in _cutlass.range_constexpr(bs_steps):
                                mid = (lo + hi) >> _cutlass.Int32(1)
                                if s_tile_start[mid + _cutlass.Int32(1)] <= t:
                                    lo = mid + _cutlass.Int32(1)
                                else:
                                    hi = mid
                        loc_e = lo
                        e_tile_start = s_tile_start[loc_e]
                        n_mt = s_tile_start[loc_e + _cutlass.Int32(1)] - e_tile_start
                        g_eff = s_g_eff[loc_e]
                        mt = t - e_tile_start
                        if _cutlass.const_expr(bm_is_pow2):
                            off = mt << _cutlass.Int32(bm_shift)
                        else:
                            off = mt * bm_i32
                        cnt = g_eff - off
                        if cnt > bm_i32:
                            cnt = bm_i32
                        t_global = tile_cursor + t
                        mTileGroup[t_global] = base_e + loc_e
                        mTileRowStart[t_global] = s_row_start[loc_e] + off
                        mTileRowCount[t_global] = cnt

                        if _cutlass.const_expr(panel_is_pow2):
                            p_idx = mt >> _cutlass.Int32(panel_shift)
                            p_start = p_idx << _cutlass.Int32(panel_shift)
                        else:
                            p_idx = mt // panel_m_i32
                            p_start = p_idx * panel_m_i32
                        p_m = n_mt - p_start
                        if p_m > panel_m_i32:
                            p_m = panel_m_i32
                        mt_in_panel = mt - p_start
                        w_base = (tile_cursor + e_tile_start) * num_n_tiles + p_idx * panel_work + mt_in_panel
                        t_shifted = t_global << _cutlass.Int32(12)
                        odd_panel = p_idx & _cutlass.Int32(1)
                        n_last = num_n_tiles - _cutlass.Int32(1)
                        for nt in _cutlass.range(0, num_n_tiles):
                            nt_pos = nt
                            if odd_panel != _cutlass.Int32(0):
                                nt_pos = n_last - nt
                            mWorkPack[w_base + nt_pos * p_m] = t_shifted | nt

                row_cursor = row_cursor + chunk_rows
                tile_cursor = tile_cursor + chunk_tiles
                _cute.arch.sync_threads()

            if tidx == _cutlass.Int32(0):
                mMeta[0] = tile_cursor
                mMeta[1] = row_cursor
                mMeta[2] = _cutlass.Int32(0)
                mMeta[3] = tile_cursor * num_n_tiles

        @_cute.kernel
        def persistent_kernel(
            self,
            tiled_mma_zero: _cute.TiledMma,
            tiled_mma_acc: _cute.TiledMma,
            tma_atom_a: _cute.CopyAtom,
            tma_tensor_a: _cute.Tensor,
            tma_atom_b: _cute.CopyAtom,
            tma_tensor_b: _cute.Tensor,
            tma_c_st: _cute.CopyAtom,
            gC_tma: _cute.Tensor,
            mH: _cute.Tensor,
            mW: _cute.Tensor,
            mDH: _cute.Tensor,
            mHScaled: _cute.Tensor,
            mDW: _cute.Tensor,
            mTileGroup: _cute.Tensor,
            mTileRowStart: _cute.Tensor,
            mTileRowCount: _cute.Tensor,
            mWorkPack: _cute.Tensor,
            mMeta: _cute.Tensor,
            sA_layout_staged: _cute.ComposedLayout,
            sB_layout_staged: _cute.ComposedLayout,
            sC_layout_staged: _cute.ComposedLayout,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, bidy, _ = _cute.arch.block_idx()
            warp_idx = _cute.arch.make_warp_uniform(_cute.arch.warp_idx())
            lane_id = tidx & _cutlass.Int32(31)

            cta_layout_vmnk = _cute.make_layout((self.cluster_m, 1, self.cluster_n, 1))
            if _cutlass.const_expr(self.is_two_cta):
                cta_rank = _cute.arch.make_warp_uniform(_cute.arch.block_idx_in_cluster())
                if _cutlass.const_expr(self.cluster_n > 1):
                    cta_coord_vmnk = cta_layout_vmnk.get_flat_coord(cta_rank)
                    v_rank = cta_coord_vmnk[0]
                    n_rank = cta_coord_vmnk[2]
                    is_leader_cta = v_rank == _cutlass.Int32(0)
                    is_cluster_leader = cta_rank == _cutlass.Int32(0)
                    cluster_id = bidx // _cutlass.Int32(2)
                    linear_cta_id = bidx * _cutlass.Int32(self.cluster_n) + bidy
                else:
                    v_rank = cta_rank
                    n_rank = _cutlass.Int32(0)
                    is_leader_cta = cta_rank == _cutlass.Int32(0)
                    is_cluster_leader = is_leader_cta
                    cluster_id = bidx // _cutlass.Int32(2)
                    linear_cta_id = bidx
            else:
                cta_rank = _cutlass.Int32(0)
                v_rank = _cutlass.Int32(0)
                n_rank = _cutlass.Int32(0)
                is_leader_cta = True
                is_cluster_leader = True
                cluster_id = bidx
                linear_cta_id = bidx

            m_rows = mDH.shape[0]
            n_cols = mDH.shape[1]
            k_cols = tma_tensor_a.shape[1]
            num_k_tiles = (k_cols + _cutlass.Int32(self.bk - 1)) // _cutlass.Int32(self.bk)
            num_n_tiles_tot = (n_cols + _cutlass.Int32(self.bn_tile - 1)) // _cutlass.Int32(self.bn_tile)
            total_work = mMeta[3]
            num_clusters_i32 = _cutlass.Int32(self.num_clusters)
            num_local_tiles = _cutlass.Int32(0)
            if cluster_id < total_work:
                num_local_tiles = (total_work - cluster_id + num_clusters_i32 - _cutlass.Int32(1)) // num_clusters_i32

            smem = _cu_utils.SmemAllocator()
            sA = _alloc_smem_tensor(smem, _cutlass.BFloat16, sA_layout_staged, byte_alignment=1024)
            sB = _alloc_smem_tensor(smem, _cutlass.BFloat16, sB_layout_staged, byte_alignment=1024)
            sC = _alloc_smem_tensor(smem, _cutlass.BFloat16, sC_layout_staged, byte_alignment=1024)
            sW = smem.allocate_tensor(_cutlass.Float32, _cute.make_layout((128,)), byte_alignment=16)
            storage = smem.allocate(self.shared_storage)

            pipe_ab_kwargs = {
                "barrier_storage": storage.ab_mbar.data_ptr(),
                "num_stages": self.num_ab_stages,
                "producer_group": _cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                "consumer_group": _cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, self.cluster_n),
                "tx_count": self.ab_tx_bytes,
                "cta_layout_vmnk": cta_layout_vmnk,
            }
            if _cutlass.const_expr(self.cluster_n > 1 and _PIPE_TMA_UMMA_HAS_MCAST_SIG):
                pipe_ab_kwargs["enable_multicast_signaling"] = True
            pipe_ab = _cu_pipe.PipelineTmaUmma.create(**pipe_ab_kwargs)
            pipe_acc = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.acc_mbar.data_ptr(),
                num_stages=self.num_acc_stages,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, self.epi_threads_cluster),
                cta_layout_vmnk=cta_layout_vmnk,
            )

            tmem_bar = _cu_pipe.NamedBarrier(barrier_id=1, num_threads=256)
            epi_bar = _cu_pipe.NamedBarrier(barrier_id=2, num_threads=128)
            if _cutlass.const_expr(self.dynamic_sched):
                w4_bar = _cu_pipe.NamedBarrier(barrier_id=3, num_threads=32)
                w5_bar = _cu_pipe.NamedBarrier(barrier_id=4, num_threads=32)
                sched_full_u32 = _cutlass.Uint32(storage.sched_full_mbar.data_ptr().toint())
                sched_empty_u32 = _cutlass.Uint32(storage.sched_empty_mbar.data_ptr().toint())
                swork_base_u32 = _cutlass.Uint32(storage.s_work.data_ptr().toint())
                if tidx == _cutlass.Int32(0):
                    empty_cnt_u32 = _cutlass.Uint32(self.empty_cnt_host)
                    for s_i in _cutlass.range_constexpr(self.sched_stages):
                        _mbar_init_cnt(sched_full_u32 + _cutlass.Uint32(s_i * 8), _cutlass.Uint32(1))
                        if is_cluster_leader:
                            _mbar_init_cnt(sched_empty_u32 + _cutlass.Uint32(s_i * 8), empty_cnt_u32)
                    if _cutlass.const_expr(self.is_two_cta):
                        _fence_mbar_init_cluster()

            if _cutlass.const_expr(self.is_two_cta):
                tmem = _cu_utils.TmemAllocator(
                    storage.tmem_holding_buf.ptr,
                    barrier_for_retrieve=tmem_bar,
                    allocator_warp_id=5,
                    is_two_cta=True,
                    two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
                )
                _cute.arch.cluster_arrive_relaxed()
                _cute.arch.cluster_wait()
            else:
                tmem = _cu_utils.TmemAllocator(
                    storage.tmem_holding_buf.ptr,
                    barrier_for_retrieve=tmem_bar,
                    allocator_warp_id=5,
                    is_two_cta=False,
                )
                _cute.arch.sync_threads()

            tmem.allocate(self.tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_base = tmem.retrieve_ptr(_cutlass.Float32)

            tiled_mma_zero.set(_tcgen05.Field.ACCUMULATE, False)
            tiled_mma_acc.set(_tcgen05.Field.ACCUMULATE, True)
            acc_shape_staged = _cute.append(
                tiled_mma_zero.partition_shape_C((self.bm_tile, self.bn_tile)), self.num_acc_stages
            )
            tCt_acc_staged = _cute.make_tensor(tmem_base, tiled_mma_zero.make_fragment_C(acc_shape_staged).layout)

            if warp_idx >= 4:
                if _cutlass.const_expr(self.use_reg_reconfig and _REG_DEC is not None):
                    _REG_DEC(self.reg_wg1)

                if warp_idx == 4:
                    ab_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.num_ab_stages)
                    thr_mma = tiled_mma_zero.get_slice(v_rank)
                    sA_grp = _cute.group_modes(sA, 0, 3)
                    sB_grp = _cute.group_modes(sB, 0, 3)
                    if _cutlass.const_expr(self.cluster_n > 1):
                        a_mcast_mask = _cpasync.create_tma_multicast_mask(cta_layout_vmnk, cta_coord_vmnk, mcast_mode=2)

                    if _cutlass.const_expr(self.dynamic_sched):
                        step_d = _cutlass.Int32(0)
                        active_d = _cutlass.Int32(1)
                        while active_d != _cutlass.Int32(0):
                            slot_d = step_d & _cutlass.Int32(7)
                            phase_d = (step_d >> _cutlass.Int32(3)) & _cutlass.Int32(1)
                            _mbar_wait_dbwd_w4(sched_full_u32 + _cutlass.Uint32(slot_d * 8), _cutlass.Uint32(phase_d))
                            work_idx = _ld_shared_s32(swork_base_u32 + _cutlass.Uint32(slot_d * 4))
                            w4_bar.arrive_and_wait()
                            if lane_id == _cutlass.Int32(0):
                                if _cutlass.const_expr(self.is_two_cta):
                                    _mbar_arrive_cta0(sched_empty_u32 + _cutlass.Uint32(slot_d * 8))
                                else:
                                    _mbar_arrive_1cta(sched_empty_u32 + _cutlass.Uint32(slot_d * 8))
                            step_d = step_d + _cutlass.Int32(1)

                            if work_idx >= total_work:
                                active_d = _cutlass.Int32(0)
                            else:
                                packed = mWorkPack[work_idx]
                                m_tile = packed >> _cutlass.Int32(12)
                                n_work = packed & _cutlass.Int32(4095)
                                if _cutlass.const_expr(self.cluster_n > 1):
                                    n_tile = n_work * _cutlass.Int32(self.cluster_n) + n_rank
                                    if n_tile >= num_n_tiles_tot:
                                        n_tile = num_n_tiles_tot - _cutlass.Int32(1)
                                else:
                                    n_tile = n_work
                                expert_e = mTileGroup[m_tile]
                                row_start = mTileRowStart[m_tile]

                                gA_shifted = _cute.domain_offset((row_start, 0), tma_tensor_a)
                                gA_mk = _cute.local_tile(gA_shifted, (self.bm_tile, self.bk), (0, None))
                                tCgA = thr_mma.partition_A(gA_mk)
                                if _cutlass.const_expr(self.cluster_n > 1):
                                    tAsA, tAgA = _cpasync.tma_partition(
                                        tma_atom_a,
                                        n_rank,
                                        _cute.make_layout(self.cluster_n),
                                        sA_grp,
                                        _cute.group_modes(tCgA, 0, 3),
                                    )
                                else:
                                    tAsA, tAgA = _cpasync.tma_partition(
                                        tma_atom_a, 0, _cute.make_layout(1), sA_grp, _cute.group_modes(tCgA, 0, 3)
                                    )
                                gB_e = tma_tensor_b[None, None, expert_e]
                                gB_nk = _cute.local_tile(gB_e, (self.bn_tile, self.bk), (n_tile, None))
                                tCgB = thr_mma.partition_B(gB_nk)
                                tBsB, tBgB = _cpasync.tma_partition(
                                    tma_atom_b, 0, _cute.make_layout(1), sB_grp, _cute.group_modes(tCgB, 0, 3)
                                )
                                for k_tile in _cutlass.range(0, num_k_tiles):
                                    pipe_ab.producer_acquire(ab_prod)
                                    tma_bar = pipe_ab.producer_get_barrier(ab_prod)
                                    ab_idx = ab_prod.index
                                    if _cutlass.const_expr(self.cluster_n > 1):
                                        _cute.copy(
                                            tma_atom_a,
                                            tAgA[None, k_tile],
                                            tAsA[None, ab_idx],
                                            tma_bar_ptr=tma_bar,
                                            mcast_mask=a_mcast_mask,
                                        )
                                    else:
                                        _cute.copy(
                                            tma_atom_a, tAgA[None, k_tile], tAsA[None, ab_idx], tma_bar_ptr=tma_bar
                                        )
                                    _cute.copy(tma_atom_b, tBgB[None, k_tile], tBsB[None, ab_idx], tma_bar_ptr=tma_bar)
                                    ab_prod.advance()
                    else:
                        for step in _cutlass.range(0, num_local_tiles):
                            work_idx = cluster_id + step * num_clusters_i32
                            packed = mWorkPack[work_idx]
                            m_tile = packed >> _cutlass.Int32(12)
                            n_work = packed & _cutlass.Int32(4095)
                            if _cutlass.const_expr(self.cluster_n > 1):
                                n_tile = n_work * _cutlass.Int32(self.cluster_n) + n_rank
                                if n_tile >= num_n_tiles_tot:
                                    n_tile = num_n_tiles_tot - _cutlass.Int32(1)
                            else:
                                n_tile = n_work
                            expert_e = mTileGroup[m_tile]
                            row_start = mTileRowStart[m_tile]

                            gA_shifted = _cute.domain_offset((row_start, 0), tma_tensor_a)
                            gA_mk = _cute.local_tile(gA_shifted, (self.bm_tile, self.bk), (0, None))
                            tCgA = thr_mma.partition_A(gA_mk)
                            if _cutlass.const_expr(self.cluster_n > 1):
                                tAsA, tAgA = _cpasync.tma_partition(
                                    tma_atom_a,
                                    n_rank,
                                    _cute.make_layout(self.cluster_n),
                                    sA_grp,
                                    _cute.group_modes(tCgA, 0, 3),
                                )
                            else:
                                tAsA, tAgA = _cpasync.tma_partition(
                                    tma_atom_a, 0, _cute.make_layout(1), sA_grp, _cute.group_modes(tCgA, 0, 3)
                                )
                            gB_e = tma_tensor_b[None, None, expert_e]
                            gB_nk = _cute.local_tile(gB_e, (self.bn_tile, self.bk), (n_tile, None))
                            tCgB = thr_mma.partition_B(gB_nk)
                            tBsB, tBgB = _cpasync.tma_partition(
                                tma_atom_b, 0, _cute.make_layout(1), sB_grp, _cute.group_modes(tCgB, 0, 3)
                            )
                            for k_tile in _cutlass.range(0, num_k_tiles):
                                pipe_ab.producer_acquire(ab_prod)
                                tma_bar = pipe_ab.producer_get_barrier(ab_prod)
                                ab_idx = ab_prod.index
                                if _cutlass.const_expr(self.cluster_n > 1):
                                    _cute.copy(
                                        tma_atom_a,
                                        tAgA[None, k_tile],
                                        tAsA[None, ab_idx],
                                        tma_bar_ptr=tma_bar,
                                        mcast_mask=a_mcast_mask,
                                    )
                                else:
                                    _cute.copy(tma_atom_a, tAgA[None, k_tile], tAsA[None, ab_idx], tma_bar_ptr=tma_bar)
                                _cute.copy(tma_atom_b, tBgB[None, k_tile], tBsB[None, ab_idx], tma_bar_ptr=tma_bar)
                                ab_prod.advance()

                elif warp_idx == 5:
                    if is_leader_cta:
                        ab_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_ab_stages)
                        acc_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.num_acc_stages)
                        tCrA = tiled_mma_zero.make_fragment_A(sA)
                        tCrB = tiled_mma_zero.make_fragment_B(sB)
                        num_k_blocks = _cute.size(tCrA, mode=[2])

                        if _cutlass.const_expr(self.dynamic_sched):
                            step_m = _cutlass.Int32(0)
                            active_m = _cutlass.Int32(1)
                            while active_m != _cutlass.Int32(0):
                                slot_m = step_m & _cutlass.Int32(7)
                                phase_m = (step_m >> _cutlass.Int32(3)) & _cutlass.Int32(1)
                                _mbar_wait_dbwd_w5(
                                    sched_full_u32 + _cutlass.Uint32(slot_m * 8), _cutlass.Uint32(phase_m)
                                )
                                work_idx_m = _ld_shared_s32(swork_base_u32 + _cutlass.Uint32(slot_m * 4))
                                w5_bar.arrive_and_wait()
                                if lane_id == _cutlass.Int32(0):
                                    if _cutlass.const_expr(self.is_two_cta):
                                        _mbar_arrive_cta0(sched_empty_u32 + _cutlass.Uint32(slot_m * 8))
                                    else:
                                        _mbar_arrive_1cta(sched_empty_u32 + _cutlass.Uint32(slot_m * 8))
                                step_m = step_m + _cutlass.Int32(1)

                                if work_idx_m >= total_work:
                                    active_m = _cutlass.Int32(0)
                                else:
                                    pipe_acc.producer_acquire(acc_prod)
                                    tCt_acc = tCt_acc_staged[None, None, None, acc_prod.index]
                                    if num_k_tiles > _cutlass.Int32(0):
                                        pipe_ab.consumer_wait(ab_cons)
                                        ab_idx_0 = ab_cons.index
                                        tCrA_s0 = tCrA[None, None, None, ab_idx_0]
                                        tCrB_s0 = tCrB[None, None, None, ab_idx_0]
                                        _cute.gemm(
                                            tiled_mma_zero,
                                            tCt_acc,
                                            tCrA_s0[None, None, 0],
                                            tCrB_s0[None, None, 0],
                                            tCt_acc,
                                        )
                                        for k_i in _cutlass.range_constexpr(1, num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_acc,
                                                tCt_acc,
                                                tCrA_s0[None, None, k_i],
                                                tCrB_s0[None, None, k_i],
                                                tCt_acc,
                                            )
                                        pipe_ab.consumer_release(ab_cons)
                                        ab_cons.advance()
                                    for _k_tile in _cutlass.range(1, num_k_tiles):
                                        pipe_ab.consumer_wait(ab_cons)
                                        ab_idx_l = ab_cons.index
                                        tCrA_sl = tCrA[None, None, None, ab_idx_l]
                                        tCrB_sl = tCrB[None, None, None, ab_idx_l]
                                        for k_i in _cutlass.range_constexpr(num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_acc,
                                                tCt_acc,
                                                tCrA_sl[None, None, k_i],
                                                tCrB_sl[None, None, k_i],
                                                tCt_acc,
                                            )
                                        pipe_ab.consumer_release(ab_cons)
                                        ab_cons.advance()
                                    pipe_acc.producer_commit(acc_prod)
                                    acc_prod.advance()
                        else:
                            for _step in _cutlass.range(0, num_local_tiles):
                                pipe_acc.producer_acquire(acc_prod)
                                tCt_acc = tCt_acc_staged[None, None, None, acc_prod.index]
                                if num_k_tiles > _cutlass.Int32(0):
                                    pipe_ab.consumer_wait(ab_cons)
                                    ab_idx_0 = ab_cons.index
                                    tCrA_s0 = tCrA[None, None, None, ab_idx_0]
                                    tCrB_s0 = tCrB[None, None, None, ab_idx_0]
                                    _cute.gemm(
                                        tiled_mma_zero,
                                        tCt_acc,
                                        tCrA_s0[None, None, 0],
                                        tCrB_s0[None, None, 0],
                                        tCt_acc,
                                    )
                                    for k_i in _cutlass.range_constexpr(1, num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_acc,
                                            tCt_acc,
                                            tCrA_s0[None, None, k_i],
                                            tCrB_s0[None, None, k_i],
                                            tCt_acc,
                                        )
                                    pipe_ab.consumer_release(ab_cons)
                                    ab_cons.advance()
                                for _k_tile in _cutlass.range(1, num_k_tiles):
                                    pipe_ab.consumer_wait(ab_cons)
                                    ab_idx_l = ab_cons.index
                                    tCrA_sl = tCrA[None, None, None, ab_idx_l]
                                    tCrB_sl = tCrB[None, None, None, ab_idx_l]
                                    for k_i in _cutlass.range_constexpr(num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_acc,
                                            tCt_acc,
                                            tCrA_sl[None, None, k_i],
                                            tCrB_sl[None, None, k_i],
                                            tCt_acc,
                                        )
                                    pipe_ab.consumer_release(ab_cons)
                                    ab_cons.advance()
                                pipe_acc.producer_commit(acc_prod)
                                acc_prod.advance()

                elif warp_idx == 6:
                    if _cutlass.const_expr(self.dynamic_sched):
                        if is_cluster_leader & (lane_id == _cutlass.Int32(0)):
                            work_ctr_addr = _cutlass.Int64(mMeta.iterator.toint()) + _cutlass.Int64(8)
                            s_step = _cutlass.Int32(0)
                            s_active = _cutlass.Int32(1)
                            while s_active != _cutlass.Int32(0):
                                s_slot = s_step & _cutlass.Int32(7)
                                if s_step >= _cutlass.Int32(8):
                                    e_phase = ((s_step - _cutlass.Int32(8)) >> _cutlass.Int32(3)) & _cutlass.Int32(1)
                                    _mbar_wait_dbwd_se(
                                        sched_empty_u32 + _cutlass.Uint32(s_slot * 8), _cutlass.Uint32(e_phase)
                                    )
                                w_next = _atomic_add_u32(work_ctr_addr)
                                if _cutlass.const_expr(self.cluster_n == 2):
                                    _sched_bcast_4cta(
                                        swork_base_u32 + _cutlass.Uint32(s_slot * 4),
                                        sched_full_u32 + _cutlass.Uint32(s_slot * 8),
                                        w_next,
                                    )
                                elif _cutlass.const_expr(self.is_two_cta):
                                    _sched_bcast_2cta(
                                        swork_base_u32 + _cutlass.Uint32(s_slot * 4),
                                        sched_full_u32 + _cutlass.Uint32(s_slot * 8),
                                        w_next,
                                    )
                                else:
                                    _sched_bcast_1cta(
                                        swork_base_u32 + _cutlass.Uint32(s_slot * 4),
                                        sched_full_u32 + _cutlass.Uint32(s_slot * 8),
                                        w_next,
                                    )
                                s_step = s_step + _cutlass.Int32(1)
                                if w_next >= total_work:
                                    s_active = _cutlass.Int32(0)

                elif warp_idx == 7:
                    # Concurrent 128-bit streaming tail-row zeroing for BOTH mDH and mHScaled.
                    # mDW tail rows are already zeroed by zero_dw_kernel.
                    total_assigned_7 = mMeta[1]
                    if (total_assigned_7 > _cutlass.Int32(0)) & (total_assigned_7 < m_rows):
                        tail_rows_7 = m_rows - total_assigned_7
                        grid_ctas_7 = _cutlass.Int32(self.grid_ctas)
                        num_tail_7 = _cutlass.Int32(0)
                        if linear_cta_id < tail_rows_7:
                            num_tail_7 = (tail_rows_7 - linear_cta_id + grid_ctas_7 - _cutlass.Int32(1)) // grid_ctas_7
                        mDH_base_7 = _cutlass.Int64(mDH.iterator.toint())
                        mHS_base_7 = _cutlass.Int64(mHScaled.iterator.toint())
                        n_cols_7_i64 = _cutlass.Int64(n_cols)
                        if _cutlass.const_expr(isinstance(n_cols, int) and (n_cols % 8) == 0):
                            n_vec8_7 = _cutlass.Int32(n_cols // 8)
                            n_vsteps_7 = (n_vec8_7 + _cutlass.Int32(31)) >> _cutlass.Int32(5)
                            for r_step_7 in _cutlass.range(0, num_tail_7):
                                g_r_7 = total_assigned_7 + linear_cta_id + r_step_7 * grid_ctas_7
                                row_byte_off_7 = (_cutlass.Int64(g_r_7) * n_cols_7_i64) * _cutlass.Int64(2)
                                dh_row_7 = mDH_base_7 + row_byte_off_7
                                hs_row_7 = mHS_base_7 + row_byte_off_7
                                for v_step_7 in _cutlass.range(0, n_vsteps_7):
                                    v_idx_7 = (v_step_7 << _cutlass.Int32(5)) + lane_id
                                    if v_idx_7 < n_vec8_7:
                                        v_bo_7 = _cutlass.Int64(v_idx_7) << _cutlass.Int64(4)
                                        _stg128_zero(dh_row_7 + v_bo_7)
                                        _stg128_zero(hs_row_7 + v_bo_7)
                        else:
                            zero_bf16_7 = _cutlass.BFloat16(0.0)
                            num_c_steps_7 = (n_cols + _cutlass.Int32(31)) >> _cutlass.Int32(5)
                            for r_step_7 in _cutlass.range(0, num_tail_7):
                                g_r_7 = total_assigned_7 + linear_cta_id + r_step_7 * grid_ctas_7
                                for c_step_7 in _cutlass.range(0, num_c_steps_7):
                                    g_c_7 = (c_step_7 << _cutlass.Int32(5)) + lane_id
                                    if g_c_7 < n_cols:
                                        mDH[g_r_7, g_c_7] = zero_bf16_7
                                        mHScaled[g_r_7, g_c_7] = zero_bf16_7

            else:
                if _cutlass.const_expr(self.use_reg_reconfig and _REG_INC is not None):
                    _REG_INC(self.reg_wg0)

                tidx_epi = tidx
                acc_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_acc_stages)
                tCt_sample_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                tCt_sub0 = _cute.local_tile(tCt_sample_2d, (self.bm_cta, self.epi_n), (0, 0))
                copy_atom_t2r = _cute.make_copy_atom(
                    _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x32, pack=_tcgen05.Pack.NONE),
                    _cutlass.Float32,
                )
                tiled_t2r = _tcgen05.make_tmem_copy(copy_atom_t2r, tCt_sub0)
                thr_t2r = tiled_t2r.get_slice(tidx_epi)

                c_sub = _cute.make_identity_tensor((self.bm_cta, self.epi_n))
                tDc = thr_t2r.partition_D(c_sub)
                row_loc = tDc[0][0]
                tDr_f32 = _cute.make_rmem_tensor(tDc.shape, _cutlass.Float32)

                sC_base_u32 = _cutlass.Uint32(sC.iterator.toint())
                sC_row_base_0 = sC_base_u32 + _cutlass.Uint32(row_loc) * _cutlass.Uint32(128)
                sC_sw_bits = (sC_row_base_0 >> _cutlass.Uint32(7)) & _cutlass.Uint32(7)

                r_local = tidx_epi >> _cutlass.Int32(3)
                c8_vec = tidx_epi & _cutlass.Int32(7)
                c8_vec_u32 = _cutlass.Uint32(c8_vec)
                sw_c8_co = c8_vec_u32 ^ (_cutlass.Uint32(r_local) & _cutlass.Uint32(7))
                sC_co_off0 = _cutlass.Uint32(r_local) * _cutlass.Uint32(128) + sw_c8_co * _cutlass.Uint32(16)
                c8_col_off = c8_vec * _cutlass.Int32(8)

                mDH_base_i64 = _cutlass.Int64(mDH.iterator.toint())
                mHS_base_i64 = _cutlass.Int64(mHScaled.iterator.toint())
                mH_base_i64 = _cutlass.Int64(mH.iterator.toint())
                mDW_base_i64 = _cutlass.Int64(mDW.iterator.toint())
                n_cols_i64 = _cutlass.Int64(n_cols)
                row16_stride_i64 = n_cols_i64 * _cutlass.Int64(32)
                row64_stride_i64 = n_cols_i64 * _cutlass.Int64(128)
                epi_stg = _cutlass.Int32(0)

                if _cutlass.const_expr(self.dynamic_sched):
                    step_e = _cutlass.Int32(0)
                    active_e = _cutlass.Int32(1)
                    while active_e != _cutlass.Int32(0):
                        slot_e = step_e & _cutlass.Int32(7)
                        phase_e = (step_e >> _cutlass.Int32(3)) & _cutlass.Int32(1)
                        _mbar_wait_dbwd_wg0(sched_full_u32 + _cutlass.Uint32(slot_e * 8), _cutlass.Uint32(phase_e))
                        work_idx_e = _ld_shared_s32(swork_base_u32 + _cutlass.Uint32(slot_e * 4))
                        epi_bar.arrive_and_wait()
                        if tidx_epi == _cutlass.Int32(0):
                            if _cutlass.const_expr(self.is_two_cta):
                                _mbar_arrive_cta0(sched_empty_u32 + _cutlass.Uint32(slot_e * 8))
                            else:
                                _mbar_arrive_1cta(sched_empty_u32 + _cutlass.Uint32(slot_e * 8))
                        step_e = step_e + _cutlass.Int32(1)

                        if work_idx_e >= total_work:
                            active_e = _cutlass.Int32(0)
                        else:
                            packed = mWorkPack[work_idx_e]
                            m_tile = packed >> _cutlass.Int32(12)
                            n_work = packed & _cutlass.Int32(4095)
                            if _cutlass.const_expr(self.cluster_n > 1):
                                n_tile = n_work * _cutlass.Int32(self.cluster_n) + n_rank
                            else:
                                n_tile = n_work
                            row_start = mTileRowStart[m_tile]
                            tile_cnt = mTileRowCount[m_tile]
                            my_row = row_start + v_rank * _cutlass.Int32(self.bm_cta)
                            my_cnt = tile_cnt - v_rank * _cutlass.Int32(self.bm_cta)
                            if my_cnt < _cutlass.Int32(0):
                                my_cnt = _cutlass.Int32(0)
                            if my_cnt > _cutlass.Int32(self.bm_cta):
                                my_cnt = _cutlass.Int32(self.bm_cta)

                            pipe_acc.consumer_wait(acc_cons)
                            n_base = n_tile * _cutlass.Int32(self.bn_tile)
                            if (my_cnt == _cutlass.Int32(0)) | (n_base >= n_cols):
                                pipe_acc.consumer_release(acc_cons)
                                acc_cons.advance()
                            else:
                                w_ld = _cutlass.Float32(0.0)
                                if tidx_epi < my_cnt:
                                    w_ld = mW[my_row + tidx_epi]
                                sW[tidx_epi] = w_ld
                                epi_bar.arrive_and_wait()
                                w_row = sW[row_loc]
                                w_co0 = sW[r_local]
                                w_co1 = sW[r_local + _cutlass.Int32(16)]
                                w_co2 = sW[r_local + _cutlass.Int32(32)]
                                w_co3 = sW[r_local + _cutlass.Int32(48)]
                                w_co4 = sW[r_local + _cutlass.Int32(64)]
                                w_co5 = sW[r_local + _cutlass.Int32(80)]
                                w_co6 = sW[r_local + _cutlass.Int32(96)]
                                w_co7 = sW[r_local + _cutlass.Int32(112)]
                                row_dot = _cutlass.Float32(0.0)

                                tCt_cur_2d = tCt_acc_staged[None, None, None, acc_cons.index][(None, None), 0, 0]
                                last_sub_col0 = n_base + _cutlass.Int32((self.num_epi_sub - 1) * self.epi_n)
                                for sub in _cutlass.range_constexpr(self.num_epi_sub):
                                    col0 = n_base + _cutlass.Int32(sub * self.epi_n)
                                    if col0 < n_cols:
                                        tDt_sub = thr_t2r.partition_S(
                                            _cute.local_tile(tCt_cur_2d, (self.bm_cta, self.epi_n), (0, sub))
                                        )
                                        _cute.copy(tiled_t2r, tDt_sub, tDr_f32)
                                        _cute.arch.fence_view_async_tmem_load()
                                        if _cutlass.const_expr(sub == self.num_epi_sub - 1):
                                            pipe_acc.consumer_release(acc_cons)
                                            acc_cons.advance()

                                        if warp_idx == 0:
                                            _cute.arch.cp_async_bulk_wait_group(1, read=True)
                                        epi_bar.arrive_and_wait()

                                        stg_off_u32 = _cutlass.Uint32(epi_stg) * _cutlass.Uint32(16384)
                                        sC_stg_base = sC_base_u32 + stg_off_u32
                                        g_col = col0 + c8_col_off
                                        g_col_i64 = _cutlass.Int64(g_col)

                                        # Step 1: Coalesced load h -> sC[epi_stg] + write h_scaled -> mHScaled.
                                        if (my_cnt == _cutlass.Int32(self.bm_cta)) & (
                                            col0 + _cutlass.Int32(self.epi_n) <= n_cols
                                        ):
                                            bo0 = (
                                                _cutlass.Int64(my_row + r_local) * n_cols_i64 + g_col_i64
                                            ) * _cutlass.Int64(2)
                                            sa0 = sC_stg_base + sC_co_off0
                                            _ldg128_x4_sts_scale_stg(
                                                mH_base_i64 + bo0,
                                                mHS_base_i64 + bo0,
                                                row16_stride_i64,
                                                sa0,
                                                w_co0,
                                                w_co1,
                                                w_co2,
                                                w_co3,
                                            )
                                            bo4 = bo0 + row64_stride_i64
                                            _ldg128_x4_sts_scale_stg(
                                                mH_base_i64 + bo4,
                                                mHS_base_i64 + bo4,
                                                row16_stride_i64,
                                                sa0 + _cutlass.Uint32(8192),
                                                w_co4,
                                                w_co5,
                                                w_co6,
                                                w_co7,
                                            )
                                        else:
                                            if g_col < n_cols:
                                                for rb in _cutlass.range_constexpr(8):
                                                    r = _cutlass.Int32(rb * 16) + r_local
                                                    if r < my_cnt:
                                                        bo = (
                                                            _cutlass.Int64(my_row + r) * n_cols_i64 + g_col_i64
                                                        ) * _cutlass.Int64(2)
                                                        sa = sC_stg_base + sC_co_off0 + _cutlass.Uint32(rb * 2048)
                                                        _ldg128_x1_sts_scale_stg(
                                                            mH_base_i64 + bo,
                                                            sa,
                                                            mHS_base_i64 + bo,
                                                            sW[r],
                                                        )

                                        epi_bar.arrive_and_wait()

                                        # Step 2: Per-row dot(u, h) + overwrite sC[epi_stg] in-place with dh.
                                        sC_stg_row_base = sC_row_base_0 + stg_off_u32
                                        if row_loc < my_cnt:
                                            for c8 in _cutlass.range_constexpr(8):
                                                addr = sC_stg_row_base + (
                                                    (_cutlass.Uint32(c8) ^ sC_sw_bits) * _cutlass.Uint32(16)
                                                )
                                                b = c8 * 8
                                                if _cutlass.const_expr(self.dh_act_bwd_mode == 1):
                                                    row_dot = _fused_down_bwd_8_relu2(
                                                        addr,
                                                        row_dot,
                                                        w_row,
                                                        tDr_f32[b + 0],
                                                        tDr_f32[b + 1],
                                                        tDr_f32[b + 2],
                                                        tDr_f32[b + 3],
                                                        tDr_f32[b + 4],
                                                        tDr_f32[b + 5],
                                                        tDr_f32[b + 6],
                                                        tDr_f32[b + 7],
                                                    )
                                                else:
                                                    row_dot = _fused_down_bwd_8(
                                                        addr,
                                                        row_dot,
                                                        w_row,
                                                        tDr_f32[b + 0],
                                                        tDr_f32[b + 1],
                                                        tDr_f32[b + 2],
                                                        tDr_f32[b + 3],
                                                        tDr_f32[b + 4],
                                                        tDr_f32[b + 5],
                                                        tDr_f32[b + 6],
                                                        tDr_f32[b + 7],
                                                    )

                                        _cute.arch.fence_view_async_shared()
                                        epi_bar.arrive_and_wait()

                                        # Step 3: Store dh from sC[epi_stg] to mDH (TMA S2G or coalesced fallback).
                                        if (my_cnt == _cutlass.Int32(self.bm_cta)) & (
                                            col0 + _cutlass.Int32(self.epi_n) <= n_cols
                                        ):
                                            if warp_idx == 0:
                                                col_sub = col0 // _cutlass.Int32(self.epi_n)
                                                gC_shifted = _cute.domain_offset((my_row, 0), gC_tma)
                                                gC_tile = _cute.local_tile(
                                                    gC_shifted, (self.bm_cta, self.epi_n), (0, col_sub)
                                                )
                                                sC_cur = sC[None, None, epi_stg]
                                                tCsC, tCgC = _cpasync.tma_partition(
                                                    tma_c_st,
                                                    0,
                                                    _cute.make_layout(1),
                                                    _cute.group_modes(sC_cur, 0, 2),
                                                    _cute.group_modes(gC_tile, 0, 2),
                                                )
                                                _cute.copy(tma_c_st, tCsC, tCgC)
                                                _cute.arch.cp_async_bulk_commit_group()
                                            epi_stg = epi_stg ^ _cutlass.Int32(1)
                                        else:
                                            if g_col < n_cols:
                                                for rb in _cutlass.range_constexpr(8):
                                                    r = _cutlass.Int32(rb * 16) + r_local
                                                    if r < my_cnt:
                                                        s_addr = sC_stg_base + sC_co_off0 + _cutlass.Uint32(rb * 2048)
                                                        g_addr = mDH_base_i64 + (
                                                            _cutlass.Int64(my_row + r) * n_cols_i64 + g_col_i64
                                                        ) * _cutlass.Int64(2)
                                                        _lds128_stg128(s_addr, g_addr)
                                            epi_bar.arrive_and_wait()

                                if last_sub_col0 >= n_cols:
                                    pipe_acc.consumer_release(acc_cons)
                                    acc_cons.advance()

                                if (n_base < n_cols) & (row_loc < my_cnt):
                                    _red_global_add_f32(
                                        mDW_base_i64 + _cutlass.Int64(my_row + row_loc) * _cutlass.Int64(4),
                                        row_dot,
                                    )
                else:
                    for step in _cutlass.range(0, num_local_tiles):
                        work_idx = cluster_id + step * num_clusters_i32
                        packed = mWorkPack[work_idx]
                        m_tile = packed >> _cutlass.Int32(12)
                        n_work = packed & _cutlass.Int32(4095)
                        if _cutlass.const_expr(self.cluster_n > 1):
                            n_tile = n_work * _cutlass.Int32(self.cluster_n) + n_rank
                        else:
                            n_tile = n_work
                        row_start = mTileRowStart[m_tile]
                        tile_cnt = mTileRowCount[m_tile]
                        my_row = row_start + v_rank * _cutlass.Int32(self.bm_cta)
                        my_cnt = tile_cnt - v_rank * _cutlass.Int32(self.bm_cta)
                        if my_cnt < _cutlass.Int32(0):
                            my_cnt = _cutlass.Int32(0)
                        if my_cnt > _cutlass.Int32(self.bm_cta):
                            my_cnt = _cutlass.Int32(self.bm_cta)

                        pipe_acc.consumer_wait(acc_cons)
                        n_base = n_tile * _cutlass.Int32(self.bn_tile)
                        if (my_cnt == _cutlass.Int32(0)) | (n_base >= n_cols):
                            pipe_acc.consumer_release(acc_cons)
                            acc_cons.advance()
                        else:
                            w_ld = _cutlass.Float32(0.0)
                            if tidx_epi < my_cnt:
                                w_ld = mW[my_row + tidx_epi]
                            sW[tidx_epi] = w_ld
                            epi_bar.arrive_and_wait()
                            w_row = sW[row_loc]
                            w_co0 = sW[r_local]
                            w_co1 = sW[r_local + _cutlass.Int32(16)]
                            w_co2 = sW[r_local + _cutlass.Int32(32)]
                            w_co3 = sW[r_local + _cutlass.Int32(48)]
                            w_co4 = sW[r_local + _cutlass.Int32(64)]
                            w_co5 = sW[r_local + _cutlass.Int32(80)]
                            w_co6 = sW[r_local + _cutlass.Int32(96)]
                            w_co7 = sW[r_local + _cutlass.Int32(112)]
                            row_dot = _cutlass.Float32(0.0)

                            tCt_cur_2d = tCt_acc_staged[None, None, None, acc_cons.index][(None, None), 0, 0]
                            last_sub_col0 = n_base + _cutlass.Int32((self.num_epi_sub - 1) * self.epi_n)
                            for sub in _cutlass.range_constexpr(self.num_epi_sub):
                                col0 = n_base + _cutlass.Int32(sub * self.epi_n)
                                if col0 < n_cols:
                                    tDt_sub = thr_t2r.partition_S(
                                        _cute.local_tile(tCt_cur_2d, (self.bm_cta, self.epi_n), (0, sub))
                                    )
                                    _cute.copy(tiled_t2r, tDt_sub, tDr_f32)
                                    _cute.arch.fence_view_async_tmem_load()
                                    if _cutlass.const_expr(sub == self.num_epi_sub - 1):
                                        pipe_acc.consumer_release(acc_cons)
                                        acc_cons.advance()

                                    if warp_idx == 0:
                                        _cute.arch.cp_async_bulk_wait_group(1, read=True)
                                    epi_bar.arrive_and_wait()

                                    stg_off_u32 = _cutlass.Uint32(epi_stg) * _cutlass.Uint32(16384)
                                    sC_stg_base = sC_base_u32 + stg_off_u32
                                    g_col = col0 + c8_col_off
                                    g_col_i64 = _cutlass.Int64(g_col)

                                    if (my_cnt == _cutlass.Int32(self.bm_cta)) & (
                                        col0 + _cutlass.Int32(self.epi_n) <= n_cols
                                    ):
                                        bo0 = (
                                            _cutlass.Int64(my_row + r_local) * n_cols_i64 + g_col_i64
                                        ) * _cutlass.Int64(2)
                                        sa0 = sC_stg_base + sC_co_off0
                                        _ldg128_x4_sts_scale_stg(
                                            mH_base_i64 + bo0,
                                            mHS_base_i64 + bo0,
                                            row16_stride_i64,
                                            sa0,
                                            w_co0,
                                            w_co1,
                                            w_co2,
                                            w_co3,
                                        )
                                        bo4 = bo0 + row64_stride_i64
                                        _ldg128_x4_sts_scale_stg(
                                            mH_base_i64 + bo4,
                                            mHS_base_i64 + bo4,
                                            row16_stride_i64,
                                            sa0 + _cutlass.Uint32(8192),
                                            w_co4,
                                            w_co5,
                                            w_co6,
                                            w_co7,
                                        )
                                    else:
                                        if g_col < n_cols:
                                            for rb in _cutlass.range_constexpr(8):
                                                r = _cutlass.Int32(rb * 16) + r_local
                                                if r < my_cnt:
                                                    bo = (
                                                        _cutlass.Int64(my_row + r) * n_cols_i64 + g_col_i64
                                                    ) * _cutlass.Int64(2)
                                                    sa = sC_stg_base + sC_co_off0 + _cutlass.Uint32(rb * 2048)
                                                    _ldg128_x1_sts_scale_stg(
                                                        mH_base_i64 + bo,
                                                        sa,
                                                        mHS_base_i64 + bo,
                                                        sW[r],
                                                    )

                                    epi_bar.arrive_and_wait()

                                    sC_stg_row_base = sC_row_base_0 + stg_off_u32
                                    if row_loc < my_cnt:
                                        for c8 in _cutlass.range_constexpr(8):
                                            addr = sC_stg_row_base + (
                                                (_cutlass.Uint32(c8) ^ sC_sw_bits) * _cutlass.Uint32(16)
                                            )
                                            b = c8 * 8
                                            if _cutlass.const_expr(self.dh_act_bwd_mode == 1):
                                                row_dot = _fused_down_bwd_8_relu2(
                                                    addr,
                                                    row_dot,
                                                    w_row,
                                                    tDr_f32[b + 0],
                                                    tDr_f32[b + 1],
                                                    tDr_f32[b + 2],
                                                    tDr_f32[b + 3],
                                                    tDr_f32[b + 4],
                                                    tDr_f32[b + 5],
                                                    tDr_f32[b + 6],
                                                    tDr_f32[b + 7],
                                                )
                                            else:
                                                row_dot = _fused_down_bwd_8(
                                                    addr,
                                                    row_dot,
                                                    w_row,
                                                    tDr_f32[b + 0],
                                                    tDr_f32[b + 1],
                                                    tDr_f32[b + 2],
                                                    tDr_f32[b + 3],
                                                    tDr_f32[b + 4],
                                                    tDr_f32[b + 5],
                                                    tDr_f32[b + 6],
                                                    tDr_f32[b + 7],
                                                )

                                    _cute.arch.fence_view_async_shared()
                                    epi_bar.arrive_and_wait()

                                    if (my_cnt == _cutlass.Int32(self.bm_cta)) & (
                                        col0 + _cutlass.Int32(self.epi_n) <= n_cols
                                    ):
                                        if warp_idx == 0:
                                            col_sub = col0 // _cutlass.Int32(self.epi_n)
                                            gC_shifted = _cute.domain_offset((my_row, 0), gC_tma)
                                            gC_tile = _cute.local_tile(
                                                gC_shifted, (self.bm_cta, self.epi_n), (0, col_sub)
                                            )
                                            sC_cur = sC[None, None, epi_stg]
                                            tCsC, tCgC = _cpasync.tma_partition(
                                                tma_c_st,
                                                0,
                                                _cute.make_layout(1),
                                                _cute.group_modes(sC_cur, 0, 2),
                                                _cute.group_modes(gC_tile, 0, 2),
                                            )
                                            _cute.copy(tma_c_st, tCsC, tCgC)
                                            _cute.arch.cp_async_bulk_commit_group()
                                        epi_stg = epi_stg ^ _cutlass.Int32(1)
                                    else:
                                        if g_col < n_cols:
                                            for rb in _cutlass.range_constexpr(8):
                                                r = _cutlass.Int32(rb * 16) + r_local
                                                if r < my_cnt:
                                                    s_addr = sC_stg_base + sC_co_off0 + _cutlass.Uint32(rb * 2048)
                                                    g_addr = mDH_base_i64 + (
                                                        _cutlass.Int64(my_row + r) * n_cols_i64 + g_col_i64
                                                    ) * _cutlass.Int64(2)
                                                    _lds128_stg128(s_addr, g_addr)
                                        epi_bar.arrive_and_wait()

                            if last_sub_col0 >= n_cols:
                                pipe_acc.consumer_release(acc_cons)
                                acc_cons.advance()

                            if (n_base < n_cols) & (row_loc < my_cnt):
                                _red_global_add_f32(
                                    mDW_base_i64 + _cutlass.Int64(my_row + row_loc) * _cutlass.Int64(4),
                                    row_dot,
                                )

                if warp_idx == 0:
                    _cute.arch.cp_async_bulk_wait_group(0, read=True)
                epi_bar.arrive_and_wait()

                # All-empty group_sizes edge case: zero both mDH and mHScaled with 128-bit streaming stores.
                # (mDW was already zeroed by zero_dw_kernel.)
                total_assigned = mMeta[1]
                if (total_assigned == _cutlass.Int32(0)) & (m_rows > _cutlass.Int32(0)):
                    grid_ctas_i32 = _cutlass.Int32(self.grid_ctas)
                    num_tail_rows = _cutlass.Int32(0)
                    if linear_cta_id < m_rows:
                        num_tail_rows = (m_rows - linear_cta_id + grid_ctas_i32 - _cutlass.Int32(1)) // grid_ctas_i32
                    if _cutlass.const_expr(isinstance(n_cols, int) and (n_cols % 8) == 0):
                        n_vec8 = _cutlass.Int32(n_cols // 8)
                        n_vsteps = (n_vec8 + _cutlass.Int32(127)) >> _cutlass.Int32(7)
                        for r_step in _cutlass.range(0, num_tail_rows):
                            g_r = linear_cta_id + r_step * grid_ctas_i32
                            row_byte_off = (_cutlass.Int64(g_r) * n_cols_i64) * _cutlass.Int64(2)
                            dh_row = mDH_base_i64 + row_byte_off
                            hs_row = mHS_base_i64 + row_byte_off
                            for v_step in _cutlass.range(0, n_vsteps):
                                v_idx = (v_step << _cutlass.Int32(7)) + tidx_epi
                                if v_idx < n_vec8:
                                    v_bo = _cutlass.Int64(v_idx) << _cutlass.Int64(4)
                                    _stg128_zero(dh_row + v_bo)
                                    _stg128_zero(hs_row + v_bo)
                    else:
                        zero_bf16 = _cutlass.BFloat16(0.0)
                        num_c_steps = (n_cols + _cutlass.Int32(127)) >> _cutlass.Int32(7)
                        for r_step in _cutlass.range(0, num_tail_rows):
                            g_r = linear_cta_id + r_step * grid_ctas_i32
                            for c_step in _cutlass.range(0, num_c_steps):
                                g_c = (c_step << _cutlass.Int32(7)) + tidx_epi
                                if g_c < n_cols:
                                    mDH[g_r, g_c] = zero_bf16
                                    mHScaled[g_r, g_c] = zero_bf16

            if _cutlass.const_expr(self.is_two_cta):
                _cute.arch.cluster_arrive_relaxed()
                _cute.arch.cluster_wait()
            else:
                _cute.arch.sync_threads()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_base)

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mA: _cute.Tensor,
            mB: _cute.Tensor,
            mGroupSizes: _cute.Tensor,
            mH: _cute.Tensor,
            mW: _cute.Tensor,
            mTileGroup: _cute.Tensor,
            mTileRowStart: _cute.Tensor,
            mTileRowCount: _cute.Tensor,
            mWorkPack: _cute.Tensor,
            mMeta: _cute.Tensor,
            mDH: _cute.Tensor,
            mHScaled: _cute.Tensor,
            mDW: _cute.Tensor,
        ):
            tiled_mma_zero = _make_mma_op_bf16(
                (self.bm_tile, self.bn_tile), self.cta_group, _tcgen05.OperandSource.SMEM, self.a_major, self.b_major
            )
            tiled_mma_acc = _make_mma_op_bf16(
                (self.bm_tile, self.bn_tile), self.cta_group, _tcgen05.OperandSource.SMEM, self.a_major, self.b_major
            )
            if _cutlass.const_expr(self.transpose_rhs):
                mB_nke = _permute_tensor(mB, [1, 2, 0])
            else:
                mB_nke = _permute_tensor(mB, [2, 1, 0])

            mma_tiler_mnk = (self.bm_tile, self.bn_tile, self.bk)
            sA_layout_staged = _sm100_utils.make_smem_layout_a(
                tiled_mma_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_ab_stages
            )
            sB_layout_staged = _sm100_utils.make_smem_layout_b(
                tiled_mma_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_ab_stages
            )
            sA_layout_s0 = _cute.slice_(sA_layout_staged, (None, None, None, 0))
            sB_layout_s0 = _cute.slice_(sB_layout_staged, (None, None, None, 0))
            sC_layout_staged = _make_sw128_k_layout(self.bm_cta, self.epi_n, stages=self.epi_stages)
            sC_layout_s0 = _make_sw128_k_layout(self.bm_cta, self.epi_n)

            cluster_layout_vmnk = _cute.make_layout((self.cluster_m, 1, self.cluster_n, 1))
            if _cutlass.const_expr(self.cluster_n > 1):
                g2s_op_a = _cpasync.CopyBulkTensorTileG2SMulticastOp(self.cta_group)
            else:
                g2s_op_a = _cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            g2s_op_b = _cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            s2g_op = _cpasync.CopyBulkTensorTileS2GOp()
            tma_atom_a, tma_tensor_a = _MAKE_TMA_A(
                g2s_op_a, mA, sA_layout_s0, mma_tiler_mnk, tiled_mma_zero, cluster_layout_vmnk.shape
            )
            tma_atom_b, tma_tensor_b = _MAKE_TMA_B(
                g2s_op_b, mB_nke, sB_layout_s0, mma_tiler_mnk, tiled_mma_zero, cluster_layout_vmnk.shape
            )
            tma_c_st, gC_tma = _cpasync.make_tiled_tma_atom(s2g_op, mDH, sC_layout_s0, (self.bm_cta, self.epi_n))

            num_n_tiles_dyn = (mDH.shape[1] + _cutlass.Int32(self.bn_tile - 1)) // _cutlass.Int32(self.bn_tile)
            num_n_work_dyn = (num_n_tiles_dyn + _cutlass.Int32(self.cluster_n - 1)) // _cutlass.Int32(self.cluster_n)
            self.zero_dw_kernel(mDW, mA.shape[0]).launch(
                grid=(self.grid_ctas, 1, 1),
                block=(256, 1, 1),
                stream=stream,
            )
            self.schedule_kernel(
                mGroupSizes,
                mTileGroup,
                mTileRowStart,
                mTileRowCount,
                mWorkPack,
                mMeta,
                mA.shape[0],
                num_n_work_dyn,
            ).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)

            self.persistent_kernel(
                tiled_mma_zero,
                tiled_mma_acc,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_c_st,
                gC_tma,
                mH,
                mW,
                mDH,
                mHScaled,
                mDW,
                mTileGroup,
                mTileRowStart,
                mTileRowCount,
                mWorkPack,
                mMeta,
                sA_layout_staged,
                sB_layout_staged,
                sC_layout_staged,
            ).launch(
                grid=(self.num_clusters * self.cluster_m, self.cluster_n, 1),
                block=(256, 1, 1),
                cluster=(self.cluster_m, self.cluster_n, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

else:  # pragma: no cover
    CuteGmmDownBwdFusedKernel = None


@jax.named_scope("ejk_grouped_matmul_cute_down_bwd_fused")
def grouped_matmul_cute_down_bwd_fused(
    g_sorted: jax.Array,
    wd_kernel: jax.Array,
    group_sizes: jax.Array,
    h: jax.Array,
    w_sorted: jax.Array,
    *,
    transpose_rhs: bool = True,
    tiling: tuple[int, int, int] | None = None,
    cluster_n: int = 1,
    dynamic_sched: bool | None = None,
    use_reg_reconfig: bool | None = None,
    dh_act_bwd: str | None = None,
    panel_m: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Execute the fused Blackwell SM100+ MoE down-projection backward kernel.

    Computes in one persistent ``tcgen05`` pass:
        - ``u = g_sorted @ wd_kernel^T`` (or ``@ wd_kernel`` if ``transpose_rhs=False``)
        - ``dh = bf16(w_sorted[:, None] * u)`` (or
          ``bf16(w_sorted[:, None] * u * (2.0 * sqrt(max(h, 0.0))))`` when
          ``dh_act_bwd="relu2"``)
        - ``h_scaled = bf16(w_sorted[:, None] * h)``
        - ``dw_sorted = sum_i(u * h)`` in FP32

    Rows at index ``>= sum(group_sizes[:num_groups])`` (EP capacity-padding tail
    rows) are guaranteed exact zero in ``dh``, ``h_scaled``, and ``dw_sorted``.

    Args:
        g_sorted: Expert-sorted output gradients ``[m, k]`` in ``bfloat16``.
        wd_kernel: Down-projection weights ``[num_groups, n, k]`` when
            ``transpose_rhs=True`` else ``[num_groups, k, n]`` in ``bfloat16``.
        group_sizes: Per-group row counts ``[num_groups_or_shards]``.
        h: Saved expert-sorted down-projection input activations ``[m, n]`` in ``bfloat16``.
        w_sorted: Per-row router weights ``[m]`` in ``float32`` or ``bfloat16``.
        transpose_rhs: Whether ``wd_kernel`` is stored as ``[num_groups, n, k]``
            (default ``True``, matching ``down_proj`` backward ``g_sorted @ W_d^T``).
        tiling: Optional concrete ``(tm, tk, tn)`` hint.
        cluster_n: Cluster size along the N axis (``1`` default, ``2`` for 4-CTA).
        dynamic_sched: Optional override for persistent work scheduling.
        use_reg_reconfig: Optional override for ``setmaxnreg`` reconfiguration
            (default ``None``: enables ``WG0=232/WG1=64`` when ``n >= 1536`` and
            ``k >= 2048``, else ``False``).
        dh_act_bwd: Optional activation backward to fuse into ``dh`` using ``h``
            already in registers (``None`` or ``"relu2"``).
        panel_m: Optional override for M-panel swizzle height.

    Returns:
        Tuple ``(dh, h_scaled, dw_sorted)`` with shapes ``([m, n] bf16, [m, n] bf16, [m] fp32)``.
    """
    _require_cutlass_sm100()
    canonical_dh_act, _ = _normalize_dh_act_bwd(dh_act_bwd)
    m, k = int(g_sorted.shape[0]), int(g_sorted.shape[1])
    num_groups = int(wd_kernel.shape[0])
    n = int(wd_kernel.shape[1] if transpose_rhs else wd_kernel.shape[2])
    if tuple(h.shape) != (m, n):
        raise ValueError(f"Expected h shape ({m}, {n}), got {h.shape}.")
    if tuple(w_sorted.shape) != (m,):
        raise ValueError(f"Expected w_sorted shape ({m},), got {w_sorted.shape}.")

    spec = _select_fwd_tile(
        m,
        k,
        n,
        num_groups,
        tiling=tiling,
        transpose_rhs=bool(transpose_rhs),
        cluster_n=cluster_n,
    )
    eff_dyn = spec.dynamic_sched if dynamic_sched is None else bool(dynamic_sched)
    eff_panel_m = spec.panel_m if panel_m is None else max(1, int(panel_m))
    eff_reg_cfg = _select_down_bwd_fused_reg_reconfig(k, n) if use_reg_reconfig is None else bool(use_reg_reconfig)
    num_sms = _get_persistent_num_sms()
    kernel_obj = CuteGmmDownBwdFusedKernel(
        transpose_rhs=bool(transpose_rhs),
        use_2cta=spec.use_2cta,
        cluster_n=spec.cluster_n,
        bm_tile=spec.bm_tile,
        bn_tile=spec.bn_tile,
        bk=spec.bk,
        ab_stages=spec.ab_stages,
        acc_stages=spec.acc_stages,
        panel_m=eff_panel_m,
        dynamic_sched=eff_dyn,
        use_reg_reconfig=eff_reg_cfg,
        dh_act_bwd=canonical_dh_act,
        num_sms=num_sms,
    )

    num_n_tiles = (n + spec.bn_tile - 1) // spec.bn_tile
    num_n_work = (num_n_tiles + kernel_obj.cluster_n - 1) // kernel_obj.cluster_n
    max_m_tiles = max(1, ((m + spec.bm_tile - 1) // spec.bm_tile) + num_groups)
    max_total_work = max(1, max_m_tiles * num_n_work)

    a_sd = jax.ShapeDtypeStruct((m, k), jnp.bfloat16)
    b_shape = (num_groups, n, k) if transpose_rhs else (num_groups, k, n)
    b_sd = jax.ShapeDtypeStruct(b_shape, jnp.bfloat16)
    gs_sd = jax.ShapeDtypeStruct((num_groups,), jnp.int32)
    h_sd = jax.ShapeDtypeStruct((m, n), jnp.bfloat16)
    w_sd = jax.ShapeDtypeStruct((m,), jnp.float32)
    tile_sd = jax.ShapeDtypeStruct((max_m_tiles,), jnp.int32)
    work_sd = jax.ShapeDtypeStruct((max_total_work,), jnp.int32)
    meta_sd = jax.ShapeDtypeStruct((4,), jnp.int32)

    da_tag = canonical_dh_act if canonical_dh_act is not None else "none"
    tag = (
        f"downbwd_c{kernel_obj.cluster_m}x{kernel_obj.cluster_n}_bm{spec.bm_tile}_bn{spec.bn_tile}"
        f"_s{spec.ab_stages}_a{spec.acc_stages}_pm{eff_panel_m}_dyn{int(eff_dyn)}"
        f"_rc{int(eff_reg_cfg)}_da{da_tag}_tr{int(transpose_rhs)}_sm{kernel_obj.grid_ctas}"
    )
    ffi_call = _build_cute_gmm_ffi_call(
        kernel_obj,
        in_specs=(a_sd, b_sd, gs_sd, h_sd, w_sd),
        out_specs=(tile_sd, tile_sd, tile_sd, work_sd, meta_sd, h_sd, h_sd, w_sd),
        tag=tag,
    )
    gs = jnp.asarray(group_sizes, dtype=jnp.int32)[:num_groups]
    w_f32 = w_sorted if w_sorted.dtype == jnp.float32 else w_sorted.astype(jnp.float32)
    _, _, _, _, _, dh, h_scaled, dw_sorted = ffi_call(g_sorted, wd_kernel, gs, h, w_f32)
    return dh, h_scaled, dw_sorted


__all__ = (
    "CuteGmmDownBwdFusedKernel",
    "grouped_matmul_cute_down_bwd_fused",
)
