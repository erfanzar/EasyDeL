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

"""Standalone Blackwell SM100/SM103 2-CTA 5-GEMM Fused CuTe-FA4 Backward.

Implements :class:`CuteFa4BwdFused5GemmKernel`, a single-pass 5-GEMM 2-CTA
cooperative ``tcgen05.mma`` (``CtaGroup.TWO``, ``cluster=(2, 1, 1)``,
``BN_cluster=256`` [``128`` KV/CTA], ``BM_pair=256`` [``Q_0[128] + Q_1[128]``],
all 5 GEMMs at 100%-peak ``M_cluster=256``) FlashAttention-4 backward kernel
with hardware 2-D TMA FP32 reduction (:class:`CopyReduceBulkTensorTileS2GOp`)
for ``dQ_accum`` and zero-atomic direct BF16 stores for ``dK``/``dV``.

Key architectural fixes over earlier fused backward experiments:
1. **Zero ``.local`` spills in WG0/WG1 (~109 live regs << 184 cap):**
   Uses a SINGLE ``tDr[64]`` FP32 register tile (never holding ``S^T`` and
   ``dP^T`` live simultaneously), reusing ``sPT`` via 128-bit read-only
   ``LDS.128`` during ``dS = P * (dP - D)`` (plain PTXAS-pipelined ``_exp2_f32``).
   4 specialized warpgroups (512 threads, exact ``65,536`` regs/SM):
   ``WG0=184``, ``WG1=184``, ``WG2=80`` (dedicated ``dQ`` drainer/TMA reducer),
   ``WG3=64`` (Warp 12 TMA + Warp 13 2-CTA ``tcgen05`` MMA).
2. **Zero ``sdS``/``sdQ`` aliasing (decouples ``WG0/WG1/MMA`` from ``dQ`` atomics):**
   Allocates a dedicated double-buffered ``16 KiB`` ``sdQ`` (``(64, 32, 2)``
   FP32 ``K_SW128``) drained by ``WG2`` via 2-D hardware TMA
   ``CopyReduceBulkTensorTileS2GOp(ReductionKind.ADD)`` into 2-D padded
   ``(B * H_q * seq_q_pad, DK)`` FP32 ``dQ_accum``. ``sdS`` (``64 KiB``) is
   released by MMA immediately after the ``dQ`` GEMM — never stalled by ``WG2``.
3. **Zero ``sKdq`` duplicate SMEM (-32 KiB on ``D=128``, -48 KiB on MLA):**
   Streams L2-resident ``K_mn`` through the unified ``sQdO`` ring right ahead
   of ``dQ``, freeing SMEM for a deeper ``6``-buf ``sQdO`` ring on ``D=128``
   (``4``-buf on MLA ``192/128``) while staying at ``225.4 KiB <= 227 KiB``.
4. **L2-resident ``kv_head``-outer LPT grid + 64-pair Q-windowed stagger:**
   ``kv_head`` outer, ``k_tile`` inner (heaviest-first LPT for causal) with
   lockstep GQA head order (``qh = g_base + g_step``) and 64-pair (16K-token,
   ``<= 36 MB``) L2-windowed bijective stagger keeps ``Q``, ``dO``, and
   ``dQ_accum`` 100% resident in B300's 126 MB L2 cache while avoiding L2
   atomic bank collisions and keeping ``dK``/``dV`` 100% atomic-free.
5. **128-thread parallel ``WG2`` ``dQ`` drainer + early TMEM release:**
   All 128 threads of ``WG2`` stage ``sdQ[0]`` (rows 0..63) and ``sdQ[1]``
   (rows 64..127) simultaneously and commit both 2-D TMA reduces per chunk
   (halving barriers & TMA commits), releasing ``pipe_dq`` immediately after
   the final chunk's ``tcgen05.ld`` before SMEM staging or TMA drain.

Supported shapes (512 TMEM cols & 227 KiB SMEM exact):
- **Mode 1 (``DK in {64, 128}, DV in {64, 128}``):** Persistent TMEM ``dK``
  (Stage 2) + ``dV`` (Stage 3), dedicated ``S^T`` (Stage 0) and ``dP^T/dQ``
  (Stage 1) with 1-step lookahead (targets Nemotron 3.5 ``D=128``).
- **Mode 1.5 (MLA ``DK=192, DV=128``):** Persistent TMEM ``dV`` (Stage 1) +
  ``dK0`` (Stage 2) + ``dK1`` (Stage 3), unified Stage 0 time-shared by
  ``S^T / dP^T / dQ0 / dQ1`` with 1-step lookahead (targets Kimi-K3 MLA).
- Note on ``D=256`` (Qwen3.5): ``dK (256) + dV (256) = 512`` TMEM cols and
  ``sK (64K) + sV (64K) + sdS (64K) + sPT (32K) = 224 KiB`` physically exhaust
  SM100 TMEM/SMEM for single-pass 5-GEMM; Wave-11 split 2-CTA ``BwdDQ +
  BwdDKV (g_splits=1)`` remains the hardware-optimal path for ``D=256``.

Note:
    Intentionally omits ``from __future__ import annotations`` so CuTe DSL
    ``@cute.struct``, ``@cute.jit``, and ``@cute.kernel`` inspect live type
    objects at decoration and compilation time.
"""

import hashlib
import math
import os
import threading

os.environ.setdefault("CUTE_DSL_ENABLE_TVM_FFI", "1")

import jax
import jax.numpy as jnp

from ._sm100_fa4 import (
    _HAS_CUTLASS_SM100,
    _LOG2E,
    _alias_smem_tensor,
    _alloc_smem_tensor,
    _cpasync,
    _cu_pipe,
    _cu_utils,
    _cuda_drv,
    _cute,
    _cutlass,
    _dsl_user_op,
    _make_fake_tensor,
    _make_mma_op_bf16,
    _mlir_ir,
    _mlir_llvm,
    _permute_tensor,
    _register_tvm_ffi_target,
    _require_cutlass_sm100,
    _sm100_utils,
    _tcgen05,
    has_blackwell_cute_fa4_support,
)

_FUSED_BWD_CACHE_LOCK = threading.Lock()
_FUSED_BWD_COMPILED_CACHE = {}

_FUSED_SUPPORTED_DK = frozenset({64, 128, 192})
_FUSED_SUPPORTED_DV = frozenset({64, 128})


def is_cute_fa4_bwd_fused_eligible(
    *,
    head_dim_qk: int,
    head_dim_v: int,
    dtype,
) -> bool:
    """Return True when Blackwell SM100 2-CTA 5-GEMM fused backward supports this shape/dtype."""
    if not has_blackwell_cute_fa4_support():
        return False
    dk = int(head_dim_qk)
    dv = int(head_dim_v)
    return (
        jnp.dtype(dtype) == jnp.dtype(jnp.bfloat16)
        and (dk in _FUSED_SUPPORTED_DK)
        and (dv in _FUSED_SUPPORTED_DV)
        and (dk >= dv)
    )


def _build_fused_bwd_ffi_call(
    kernel_obj,
    *,
    in_specs,
    out_specs,
    tag,
    compile_options="--enable-tvm-ffi",
    input_output_aliases=None,
):
    """Compile and cache a concrete-shape CuTe 5-GEMM fused backward TVM-FFI target."""
    _require_cutlass_sm100()
    in_sd = tuple(jax.ShapeDtypeStruct(tuple(int(d) for d in s.shape), s.dtype) for s in in_specs)
    out_sd = tuple(jax.ShapeDtypeStruct(tuple(int(d) for d in s.shape), s.dtype) for s in out_specs)
    alias_map = dict(input_output_aliases or {})
    alias_key = tuple(sorted(alias_map.items()))
    cache_key = (
        tag,
        tuple((s.shape, str(s.dtype)) for s in in_sd),
        tuple((s.shape, str(s.dtype)) for s in out_sd),
        compile_options,
        alias_key,
    )

    with _FUSED_BWD_CACHE_LOCK:
        cached = _FUSED_BWD_COMPILED_CACHE.get(cache_key)

    if cached is None:
        fake_stream = _cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        in_fake = [_make_fake_tensor(s.shape, s.dtype, assumed_align=16) for s in in_sd]
        out_fake = [_make_fake_tensor(s.shape, s.dtype, assumed_align=16) for s in out_sd]
        compiled = _cute.compile(kernel_obj, fake_stream, *in_fake, *out_fake, options=compile_options)
        digest = hashlib.sha256(repr(cache_key).encode("utf-8")).hexdigest()[:24]
        target_name = f"ejkernel_cute_fa4_fused5_{tag}_{digest}"
        _register_tvm_ffi_target(target_name, compiled)
        with _FUSED_BWD_CACHE_LOCK:
            _FUSED_BWD_COMPILED_CACHE[cache_key] = (target_name, compiled)
    else:
        target_name, _ = cached

    try:
        return jax.ffi.ffi_call(
            target_name,
            result_shape_dtypes=out_sd,
            input_output_aliases=alias_map,
            vmap_method="sequential",
        )
    except TypeError:
        return jax.ffi.ffi_call(
            target_name,
            result_shape_dtypes=out_sd,
            input_output_aliases=alias_map,
        )


if _HAS_CUTLASS_SM100:
    from ._sm100_fa4 import (
        _MAJOR_MODE,
        _MAKE_TMA_A,
        _MAKE_TMA_B,
        _REG_DEC,
        _REG_INC,
        _cvt8_none_sts128,
        _exp2_f32,
        _fence_mbar_init_cluster,
        _lds128_stg128,
        _mbar_arrive_cta0_release,
        _mbar_arrive_local_release_cta,
        _mbar_init_cnt,
        _st_shared_v4_f32,
    )
    from ._sm100_fa4 import (
        _ds8_from_spt_diff_sts128 as _ds8_bf16_from_spt_diff_sts128,
    )

    _PTX_DS8_BF16_FROM_SPT_DIFF_CLUSTER = (
        "{\n"
        "  .reg .b32 p0, p1, p2, p3, u0, u1, o0, o1, o2, o3;\n"
        "  .reg .f32 fp0, fp1, t0, t1;\n"
        "  ld.shared::cta.v4.u32 {p0, p1, p2, p3}, [$0];\n"
        "  shl.b32 u0, p0, 16; and.b32 u1, p0, 0xffff0000;\n"
        "  mov.b32 fp0, u0; mov.b32 fp1, u1;\n"
        "  mul.f32 t0, fp0, $2; mul.f32 t1, fp1, $3;\n"
        "  cvt.rn.bf16x2.f32 o0, t1, t0;\n"
        "  shl.b32 u0, p1, 16; and.b32 u1, p1, 0xffff0000;\n"
        "  mov.b32 fp0, u0; mov.b32 fp1, u1;\n"
        "  mul.f32 t0, fp0, $4; mul.f32 t1, fp1, $5;\n"
        "  cvt.rn.bf16x2.f32 o1, t1, t0;\n"
        "  shl.b32 u0, p2, 16; and.b32 u1, p2, 0xffff0000;\n"
        "  mov.b32 fp0, u0; mov.b32 fp1, u1;\n"
        "  mul.f32 t0, fp0, $6; mul.f32 t1, fp1, $7;\n"
        "  cvt.rn.bf16x2.f32 o2, t1, t0;\n"
        "  shl.b32 u0, p3, 16; and.b32 u1, p3, 0xffff0000;\n"
        "  mov.b32 fp0, u0; mov.b32 fp1, u1;\n"
        "  mul.f32 t0, fp0, $8; mul.f32 t1, fp1, $9;\n"
        "  cvt.rn.bf16x2.f32 o3, t1, t0;\n"
        "  st.shared::cluster.v4.u32 [$1], {o0, o1, o2, o3};\n"
        "}"
    )

    @_dsl_user_op
    def _ds8_bf16_from_spt_diff_sts128_cluster(
        addr_p_u32: _cutlass.Uint32,
        addr_ds_cluster_u32: _cutlass.Uint32,
        df0: _cutlass.Float32,
        df1: _cutlass.Float32,
        df2: _cutlass.Float32,
        df3: _cutlass.Float32,
        df4: _cutlass.Float32,
        df5: _cutlass.Float32,
        df6: _cutlass.Float32,
        df7: _cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ):
        _mlir_llvm.inline_asm(
            None,
            [
                addr_p_u32.ir_value(loc=loc, ip=ip),
                addr_ds_cluster_u32.ir_value(loc=loc, ip=ip),
                df0.ir_value(loc=loc, ip=ip),
                df1.ir_value(loc=loc, ip=ip),
                df2.ir_value(loc=loc, ip=ip),
                df3.ir_value(loc=loc, ip=ip),
                df4.ir_value(loc=loc, ip=ip),
                df5.ir_value(loc=loc, ip=ip),
                df6.ir_value(loc=loc, ip=ip),
                df7.ir_value(loc=loc, ip=ip),
            ],
            _PTX_DS8_BF16_FROM_SPT_DIFF_CLUSTER,
            "r,r,f,f,f,f,f,f,f,f,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _mapa_shared_cluster(
        addr_u32: _cutlass.Uint32, peer_rank_u32: _cutlass.Uint32, *, loc=None, ip=None
    ) -> _cutlass.Uint32:
        i32_ty = _mlir_ir.IntegerType.get_signless(32)
        res = _mlir_llvm.inline_asm(
            i32_ty,
            [addr_u32.ir_value(loc=loc, ip=ip), peer_rank_u32.ir_value(loc=loc, ip=ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return _cutlass.Uint32(getattr(res, "res", res))

    @_dsl_user_op
    def _fence_proxy_async_cluster(*, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [],
            "fence.proxy.async.shared::cluster;",
            "~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _mbar_arrive_local_release_cluster(mbar_u32: _cutlass.Uint32, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [mbar_u32.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .b64 tok;\n  mbarrier.arrive.release.cluster.shared::cta.b64 tok, [$0];\n}",
            "r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _stg128_zero(g_addr_i64: _cutlass.Int64, *, loc=None, ip=None):
        _mlir_llvm.inline_asm(
            None,
            [g_addr_i64.ir_value(loc=loc, ip=ip)],
            "{\n  .reg .u32 z;\n  mov.u32 z, 0;\n  st.global.v4.u32 [$0], {z, z, z, z};\n}",
            "l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _make_fused5_mbar_wait(label_tag):
        lbl = f"L_ejk_f5_mw_{label_tag}"
        asm_str = (
            "{\n"
            "  .reg .pred p_done;\n"
            f"{lbl}:\n"
            "  mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p_done, [$0], $1, 10000000;\n"
            f"  @!p_done bra {lbl};\n"
            "}"
        )

        @_dsl_user_op
        def _mbar_wait_op(mbar_u32: _cutlass.Uint32, phase_u32: _cutlass.Uint32, *, loc=None, ip=None):
            _mlir_llvm.inline_asm(
                None,
                [mbar_u32.ir_value(loc=loc, ip=ip), phase_u32.ir_value(loc=loc, ip=ip)],
                asm_str,
                "r,r,~{memory}",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )

        return _mbar_wait_op

    _mw_f5_pfull0 = _make_fused5_mbar_wait("pfull0")
    _mw_f5_pfull1 = _make_fused5_mbar_wait("pfull1")
    _mw_f5_dstfull0 = _make_fused5_mbar_wait("dstfull0")
    _mw_f5_dstfull1 = _make_fused5_mbar_wait("dstfull1")
    _mw_f5_dsfull = _make_fused5_mbar_wait("dsfull")

    def _make_sdq_sw128_layout(rows, cols, stages=None):
        atom = _tcgen05.make_smem_layout_atom(_tcgen05.SmemLayoutAtomKind.K_SW128, _cutlass.Float32)
        if stages is None:
            return _cute.tile_to_shape(atom, (rows, cols), order=(0, 1))
        return _cute.tile_to_shape(atom, (rows, cols, stages), order=(0, 1, 2))

    class CuteFa4BwdFused5GemmKernel:
        """Single-pass 5-GEMM 2-CTA ``tcgen05`` SM100 FA4 backward with 2-D TMA FP32 ``dQ`` reduce."""

        def __init__(
            self,
            *,
            batch,
            num_heads,
            num_kv_heads,
            seq_len_q,
            seq_len_k,
            head_dim_qk,
            head_dim_v,
            softmax_scale,
            causal,
            causal_offset,
            is_bshd,
            lse_is_log2=True,
        ):
            self.batch = int(batch)
            self.num_heads = int(num_heads)
            self.num_kv_heads = int(num_kv_heads)
            self.gqa = self.num_heads // self.num_kv_heads
            self.seq_len_q = int(seq_len_q)
            self.seq_len_q_pad = ((self.seq_len_q + 63) // 64) * 64
            self.seq_len_k = int(seq_len_k)
            self.dk = int(head_dim_qk)
            self.dv = int(head_dim_v)
            if self.dk not in _FUSED_SUPPORTED_DK or self.dv not in _FUSED_SUPPORTED_DV or self.dk < self.dv:
                raise ValueError(
                    f"CuteFa4BwdFused5GemmKernel supports DK in (64, 128, 192), DV in (64, 128), DK >= DV; "
                    f"got DK={self.dk}, DV={self.dv}."
                )
            self.scale_f = float(softmax_scale)
            self.scale_log2e = float(softmax_scale) * _LOG2E
            self.causal = bool(causal)
            self.causal_offset = int(causal_offset)
            self.is_bshd = bool(is_bshd)
            self.lse_is_log2 = bool(lse_is_log2)

            self.is_mla = self.dk > 128  # Mode 1.5: DK=192, DV=128
            self.num_dk_halves = 2 if self.is_mla else 1
            self.stage_dv = 1 if self.is_mla else 3
            self.stage_dk0 = 2
            self.stage_dk1 = 3
            self.stage_dpt = 0 if self.is_mla else 1
            self.stage_dq = 0 if self.is_mla else 1

            self.cta_group = _tcgen05.CtaGroup.TWO
            self.cluster_m = 2
            self.bn_tile = 256  # 128 KV tokens per CTA
            self.bn_cta = 128
            self.bm_tile = 128  # 128 Q tokens per Q-half (256 per Q-pair)
            self.bk = 64

            self.num_k_qk = self.dk // self.bk
            self.num_k_v = self.dv // self.bk
            self.num_k_tiles = (self.seq_len_k + self.bn_tile - 1) // self.bn_tile
            self.num_q_pairs_total = (self.seq_len_q + 255) // 256

            # SMEM budget (<= 227 KiB = 232,448 B):
            # - D=128: sK(32)+sV(32)+sPT(32)+sdS(64)+sdQ(16)+sQdO(48, 6 bufs)+sL/sD/mbar(1.5) = 225.5 KiB
            # - D=64:  sK(16)+sV(16)+sPT(32)+sdS(64)+sdQ(16)+sQdO(80, 10 bufs)+sL/sD/mbar(1.5) = 225.5 KiB
            # - MLA:   sK(48)+sV(32)+sPT(32)+sdS(64)+sdQ(16)+sQdO(32, 4 bufs)+sL/sD/mbar(1.5) = 225.5 KiB
            fixed_kib = (self.num_k_qk + self.num_k_v) * 16 + 32 + 64 + 16
            avail_qdo_kib = 224 - fixed_kib
            self.num_qdo_bufs = max(4, avail_qdo_kib // 8)

            self.num_threads = 512
            self.tma_warp_id = 12
            self.mma_warp_id = 13
            # 512 threads: WG0(184) + WG1(184) + WG2(80) + WG3(64) = 512 * 128 = 65,536 regs exact (0 spills!)
            self.reg_wg_comp = 184
            self.reg_wg_dq = 80
            self.reg_wg_tma = 64

            self.kv_slice_tx_bytes = self.bn_tile * self.bk * 2  # 32 KiB / cluster
            self.q_slice_tx_bytes = self.bm_tile * self.bk * 2  # 16 KiB / cluster
            self.tmem_alloc_cols = 512

            kv_mbar_cnt = (self.num_k_qk + self.num_k_v) * 2
            qdo_mbar_cnt = self.num_qdo_bufs * 2

            @_cute.struct
            class _Fused5SharedStorage:
                kv_mbar: _cute.struct.MemRange[_cutlass.Int64, kv_mbar_cnt]
                qdo_mbar: _cute.struct.MemRange[_cutlass.Int64, qdo_mbar_cnt]
                st_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dpt_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dq_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dk_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dv_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                spt_done_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                ds_done_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                pt_full_mbar: _cute.struct.MemRange[_cutlass.Int64, 1]
                dst_full_mbar: _cute.struct.MemRange[_cutlass.Int64, 1]
                ds_full_mbar: _cute.struct.MemRange[_cutlass.Int64, 1]
                tmem_dealloc_mbar: _cutlass.Int64
                tmem_holding_buf: _cutlass.Int32

            self.shared_storage = _Fused5SharedStorage

        @_cute.kernel
        def kernel(
            self,
            tiled_mma_k_zero: _cute.TiledMma,
            tiled_mma_k_acc: _cute.TiledMma,
            tiled_mma_mn_zero: _cute.TiledMma,
            tiled_mma_mn_acc: _cute.TiledMma,
            tiled_mma_dq_zero: _cute.TiledMma,
            tiled_mma_dq_acc: _cute.TiledMma,
            tma_atom_k: _cute.CopyAtom,
            tma_tensor_k: _cute.Tensor,
            tma_atom_v: _cute.CopyAtom,
            tma_tensor_v: _cute.Tensor,
            tma_atom_qk: _cute.CopyAtom,
            tma_tensor_qk: _cute.Tensor,
            tma_atom_dok: _cute.CopyAtom,
            tma_tensor_dok: _cute.Tensor,
            tma_atom_domn: _cute.CopyAtom,
            tma_tensor_domn: _cute.Tensor,
            tma_atom_qmn: _cute.CopyAtom,
            tma_tensor_qmn: _cute.Tensor,
            tma_atom_kmn: _cute.CopyAtom,
            tma_tensor_kmn: _cute.Tensor,
            tma_dq_red: _cute.CopyAtom,
            gdQ_tma: _cute.Tensor,
            mL: _cute.Tensor,
            mD: _cute.Tensor,
            mdK: _cute.Tensor,
            mdV: _cute.Tensor,
            sK_layout: _cute.ComposedLayout,
            sV_layout: _cute.ComposedLayout,
            sQdOk_layout: _cute.ComposedLayout,
            sQdOmn_layout: _cute.ComposedLayout,
            sPT_layout: _cute.ComposedLayout,
            sdS_layout: _cute.ComposedLayout,
            sdQ_layout: _cute.ComposedLayout,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, bidz = _cute.arch.block_idx()
            warp_idx = _cute.arch.make_warp_uniform(_cute.arch.warp_idx())
            cta_rank = _cute.arch.make_warp_uniform(_cute.arch.block_idx_in_cluster())
            is_leader_cta = cta_rank == _cutlass.Int32(0)

            # kv_head outer, k_tile inner (LPT heaviest-first per kv_head) -> all 74 clusters share 1 L2-resident head!
            cluster_x = bidx >> _cutlass.Int32(1)
            bz = bidz
            kv_head = cluster_x // _cutlass.Int32(self.num_k_tiles)
            k_tile = cluster_x - kv_head * _cutlass.Int32(self.num_k_tiles)
            g_base = kv_head * _cutlass.Int32(self.gqa)

            k_min = k_tile * _cutlass.Int32(self.bn_tile)
            my_k_base = k_min + cta_rank * _cutlass.Int32(self.bn_cta)

            if _cutlass.const_expr(self.causal):
                q_min = k_min - _cutlass.Int32(self.causal_offset)
                if q_min < _cutlass.Int32(0):
                    q_min = _cutlass.Int32(0)
                q_pair_start = q_min >> _cutlass.Int32(8)
                if q_pair_start > _cutlass.Int32(self.num_q_pairs_total):
                    q_pair_start = _cutlass.Int32(self.num_q_pairs_total)
                num_q_pairs = _cutlass.Int32(self.num_q_pairs_total) - q_pair_start
            else:
                q_pair_start = _cutlass.Int32(0)
                num_q_pairs = _cutlass.Int32(self.num_q_pairs_total)

            total_pairs = num_q_pairs * _cutlass.Int32(self.gqa)
            # 64-pair (16K-token, <= 36 MB working set) L2-windowed bijective stagger (0% L2 thrash, 0% atomic pileup!)
            k_stagger64 = (k_tile * _cutlass.Int32(13)) & _cutlass.Int32(63)
            tail_len = num_q_pairs & _cutlass.Int32(63)
            k_stagger_tail = _cutlass.Int32(0)
            if tail_len > _cutlass.Int32(1):
                k_stagger_tail = (k_tile * _cutlass.Int32(13)) % tail_len
            k_stagger0 = k_stagger64
            if num_q_pairs < _cutlass.Int32(64):
                k_stagger0 = k_stagger_tail

            kv_bh = bz * _cutlass.Int32(self.num_kv_heads) + kv_head
            if _cutlass.const_expr(self.is_bshd and self.batch > 1):
                k_tile_tma = bz * _cutlass.Int32(self.seq_len_k // self.bn_tile) + k_tile
                k_sub_base_tma = bz * _cutlass.Int32(self.seq_len_k // self.bk) + (k_tile << _cutlass.Int32(2))
                q_tile_base_tma = bz * _cutlass.Int32(self.seq_len_q // self.bm_tile)
                q_sub_base_tma = bz * _cutlass.Int32(self.seq_len_q // self.bk)
                kv_slice_id = kv_head
            else:
                k_tile_tma = k_tile
                k_sub_base_tma = k_tile << _cutlass.Int32(2)
                q_tile_base_tma = _cutlass.Int32(0)
                q_sub_base_tma = _cutlass.Int32(0)
                if _cutlass.const_expr(self.is_bshd):
                    kv_slice_id = kv_head
                else:
                    kv_slice_id = kv_bh

            smem = _cu_utils.SmemAllocator()
            sK = _alloc_smem_tensor(smem, _cutlass.BFloat16, sK_layout, byte_alignment=1024)
            sV = _alloc_smem_tensor(smem, _cutlass.BFloat16, sV_layout, byte_alignment=1024)
            sQdOk = _alloc_smem_tensor(smem, _cutlass.BFloat16, sQdOk_layout, byte_alignment=1024)
            sQdOmn = _alias_smem_tensor(sQdOk, sQdOmn_layout)
            sPT = _alloc_smem_tensor(smem, _cutlass.BFloat16, sPT_layout, byte_alignment=1024)
            sdS = _alloc_smem_tensor(smem, _cutlass.BFloat16, sdS_layout, byte_alignment=1024)
            sdQ = _alloc_smem_tensor(smem, _cutlass.Float32, sdQ_layout, byte_alignment=1024)
            sL = smem.allocate_tensor(_cutlass.Float32, _cute.make_layout((128,)), byte_alignment=16)
            sD = smem.allocate_tensor(_cutlass.Float32, _cute.make_layout((128,)), byte_alignment=16)
            storage = smem.allocate(self.shared_storage)

            cta_layout_vmnk = _cute.make_layout((self.cluster_m, 1, 1, 1))
            pipe_kv = _cu_pipe.PipelineTmaUmma.create(
                barrier_storage=storage.kv_mbar.data_ptr(),
                num_stages=self.num_k_qk + self.num_k_v,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                tx_count=self.kv_slice_tx_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_qdo = _cu_pipe.PipelineTmaUmma.create(
                barrier_storage=storage.qdo_mbar.data_ptr(),
                num_stages=self.num_qdo_bufs,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                tx_count=self.q_slice_tx_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_st = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.st_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_dpt = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.dpt_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_dq = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.dq_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 256),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_dk = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.dk_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_dv = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.dv_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_spt_done = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.spt_done_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_ds_done = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.ds_done_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )

            tmem_bar = _cu_pipe.NamedBarrier(barrier_id=1, num_threads=self.num_threads)
            wg0_bar = _cu_pipe.NamedBarrier(barrier_id=2, num_threads=128)
            wg1_bar = _cu_pipe.NamedBarrier(barrier_id=3, num_threads=128)
            wg2_bar = _cu_pipe.NamedBarrier(barrier_id=4, num_threads=128)

            pt_full_u32 = _cutlass.Uint32(storage.pt_full_mbar.data_ptr().toint())
            dst_full_u32 = _cutlass.Uint32(storage.dst_full_mbar.data_ptr().toint())
            ds_full_u32 = _cutlass.Uint32(storage.ds_full_mbar.data_ptr().toint())

            if tidx == _cutlass.Int32(0):
                if is_leader_cta:
                    _mbar_init_cnt(pt_full_u32, _cutlass.Uint32(4))
                    _mbar_init_cnt(dst_full_u32, _cutlass.Uint32(4))
                    _mbar_init_cnt(ds_full_u32, _cutlass.Uint32(4))
                _fence_mbar_init_cluster()

            tmem = _cu_utils.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=tmem_bar,
                allocator_warp_id=self.mma_warp_id,
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            )
            _cute.arch.cluster_arrive_relaxed()
            _cute.arch.cluster_wait()

            tmem.allocate(self.tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_base = tmem.retrieve_ptr(_cutlass.Float32)

            tiled_mma_k_zero.set(_tcgen05.Field.ACCUMULATE, False)
            tiled_mma_k_acc.set(_tcgen05.Field.ACCUMULATE, True)
            tiled_mma_mn_zero.set(_tcgen05.Field.ACCUMULATE, False)
            tiled_mma_mn_acc.set(_tcgen05.Field.ACCUMULATE, True)
            tiled_mma_dq_zero.set(_tcgen05.Field.ACCUMULATE, False)
            tiled_mma_dq_acc.set(_tcgen05.Field.ACCUMULATE, True)

            acc_shape_staged = _cute.append(tiled_mma_k_zero.partition_shape_C((self.bn_tile, self.bm_tile)), 4)
            tCt_acc_staged = _cute.make_tensor(tmem_base, tiled_mma_k_zero.make_fragment_C(acc_shape_staged).layout)

            # ---- Warpgroup Dispatch ----
            if warp_idx >= _cutlass.Int32(12):
                # ---- WG3 (64 regs): Warp 12 TMA Producer, Warp 13 2-CTA tcgen05 MMA Issuer ----
                if _cutlass.const_expr(_REG_DEC is not None):
                    _REG_DEC(self.reg_wg_tma)

                if warp_idx == _cutlass.Int32(self.tma_warp_id):
                    if total_pairs > _cutlass.Int32(0):
                        tma_thr_k = tiled_mma_k_zero.get_slice(cta_rank)
                        tma_thr_mn = tiled_mma_mn_zero.get_slice(cta_rank)
                        tma_thr_dq = tiled_mma_dq_zero.get_slice(cta_rank)
                        tma_sK_grp = _cute.group_modes(sK, 0, 3)
                        tma_sV_grp = _cute.group_modes(sV, 0, 3)
                        tma_sQdOk_grp = _cute.group_modes(sQdOk, 0, 3)
                        tma_sQdOmn_grp = _cute.group_modes(sQdOmn, 0, 3)

                        # Stationary K and V loaded ONCE across all GQA heads & Q-pairs!
                        tma_kv_prod = _cu_pipe.make_pipeline_state(
                            _cu_pipe.PipelineUserType.Producer, self.num_k_qk + self.num_k_v
                        )
                        tma_gK_h = tma_tensor_k[None, None, kv_slice_id]
                        tma_gK_mk = _cute.local_tile(tma_gK_h, (self.bn_tile, self.bk), (k_tile_tma, None))
                        tma_tCgK = tma_thr_k.partition_A(tma_gK_mk)
                        tma_tAsK, tma_tAgK = _cpasync.tma_partition(
                            tma_atom_k, 0, _cute.make_layout(1), tma_sK_grp, _cute.group_modes(tma_tCgK, 0, 3)
                        )
                        for tma_kk_s in _cutlass.range_constexpr(self.num_k_qk):
                            pipe_kv.producer_acquire(tma_kv_prod)
                            tma_bar_k = pipe_kv.producer_get_barrier(tma_kv_prod)
                            _cute.copy(
                                tma_atom_k, tma_tAgK[None, tma_kk_s], tma_tAsK[None, tma_kk_s], tma_bar_ptr=tma_bar_k
                            )
                            tma_kv_prod.advance()

                        tma_gV_h = tma_tensor_v[None, None, kv_slice_id]
                        tma_gV_mk = _cute.local_tile(tma_gV_h, (self.bn_tile, self.bk), (k_tile_tma, None))
                        tma_tCgV = tma_thr_k.partition_A(tma_gV_mk)
                        tma_tAsV, tma_tAgV = _cpasync.tma_partition(
                            tma_atom_v, 0, _cute.make_layout(1), tma_sV_grp, _cute.group_modes(tma_tCgV, 0, 3)
                        )
                        for tma_kv_s in _cutlass.range_constexpr(self.num_k_v):
                            pipe_kv.producer_acquire(tma_kv_prod)
                            tma_bar_v = pipe_kv.producer_get_barrier(tma_kv_prod)
                            _cute.copy(
                                tma_atom_v, tma_tAgV[None, tma_kv_s], tma_tAsV[None, tma_kv_s], tma_bar_ptr=tma_bar_v
                            )
                            tma_kv_prod.advance()

                        # Pre-partition L2-hot K_mn slices (dh=0 [and dh=1 for MLA]) once!
                        tma_gKmn_h = tma_tensor_kmn[None, None, kv_slice_id]
                        tma_gKmn_0 = _cute.local_tile(tma_gKmn_h, (self.bm_tile, self.bk), (0, None))
                        tma_tCgKmn0 = tma_thr_dq.partition_B(tma_gKmn_0)
                        tma_tBsKmn0, tma_tBgKmn0 = _cpasync.tma_partition(
                            tma_atom_kmn, 0, _cute.make_layout(1), tma_sQdOmn_grp, _cute.group_modes(tma_tCgKmn0, 0, 3)
                        )

                        tma_qdo_prod = _cu_pipe.make_pipeline_state(
                            _cu_pipe.PipelineUserType.Producer, self.num_qdo_bufs
                        )

                        # Prologue: Q_k[0, half=0] (and dO_k[0, half=0] in Mode 1)
                        tma0_qh = g_base
                        if _cutlass.const_expr(self.is_bshd):
                            tma0_qsl = tma0_qh
                        else:
                            tma0_qsl = bz * _cutlass.Int32(self.num_heads) + tma0_qh
                        tma0_qp = q_pair_start + k_stagger0
                        tma0_qt0 = q_tile_base_tma + (tma0_qp << _cutlass.Int32(1))

                        tma0_gQk = _cute.local_tile(
                            tma_tensor_qk[None, None, tma0_qsl], (self.bm_tile, self.bk), (tma0_qt0, None)
                        )
                        tma0_tCgQk = tma_thr_k.partition_B(tma0_gQk)
                        tma0_tBsQk, tma0_tBgQk = _cpasync.tma_partition(
                            tma_atom_qk, 0, _cute.make_layout(1), tma_sQdOk_grp, _cute.group_modes(tma0_tCgQk, 0, 3)
                        )
                        for tma0_kk in _cutlass.range_constexpr(self.num_k_qk):
                            pipe_qdo.producer_acquire(tma_qdo_prod)
                            tma0_bk = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                            _cute.copy(
                                tma_atom_qk,
                                tma0_tBgQk[None, tma0_kk],
                                tma0_tBsQk[None, tma_qdo_prod.index],
                                tma_bar_ptr=tma0_bk,
                            )
                            tma_qdo_prod.advance()

                        if _cutlass.const_expr(not self.is_mla):
                            tma0_gdOk = _cute.local_tile(
                                tma_tensor_dok[None, None, tma0_qsl], (self.bm_tile, self.bk), (tma0_qt0, None)
                            )
                            tma0_tCgdOk = tma_thr_k.partition_B(tma0_gdOk)
                            tma0_tBsdOk, tma0_tBgdOk = _cpasync.tma_partition(
                                tma_atom_dok,
                                0,
                                _cute.make_layout(1),
                                tma_sQdOk_grp,
                                _cute.group_modes(tma0_tCgdOk, 0, 3),
                            )
                            for tma0_kv in _cutlass.range_constexpr(self.num_k_v):
                                pipe_qdo.producer_acquire(tma_qdo_prod)
                                tma0_bv = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                _cute.copy(
                                    tma_atom_dok,
                                    tma0_tBgdOk[None, tma0_kv],
                                    tma0_tBsdOk[None, tma_qdo_prod.index],
                                    tma_bar_ptr=tma0_bv,
                                )
                                tma_qdo_prod.advance()

                        # Steady-state TMA FIFO matching MMA consumer 1-for-1!
                        for tma_idx in _cutlass.range(0, total_pairs):
                            if _cutlass.const_expr(self.gqa == 1):
                                tma_p_step = tma_idx
                                tma_qh = g_base
                            else:
                                tma_g_step = tma_idx // num_q_pairs
                                tma_p_step = tma_idx - tma_g_step * num_q_pairs
                                tma_qh = g_base + tma_g_step
                            tma_wb = (tma_p_step >> _cutlass.Int32(6)) << _cutlass.Int32(6)
                            tma_iw = tma_p_step - tma_wb
                            tma_p_rot = _cutlass.Int32(0)
                            if num_q_pairs - tma_wb >= _cutlass.Int32(64):
                                tma_p_rot = tma_wb + ((tma_iw + k_stagger64) & _cutlass.Int32(63))
                            else:
                                tma_tr = tma_iw + k_stagger_tail
                                if tma_tr >= tail_len:
                                    tma_tr = tma_tr - tail_len
                                tma_p_rot = tma_wb + tma_tr
                            tma_qp = q_pair_start + tma_p_rot
                            tma_qt0 = q_tile_base_tma + (tma_qp << _cutlass.Int32(1))
                            tma_qt1 = tma_qt0 + _cutlass.Int32(1)
                            tma_qs0 = q_sub_base_tma + (tma_qp << _cutlass.Int32(2))
                            tma_qs1 = tma_qs0 + _cutlass.Int32(2)
                            if _cutlass.const_expr(self.is_bshd):
                                tma_qsl = tma_qh
                            else:
                                tma_qsl = bz * _cutlass.Int32(self.num_heads) + tma_qh

                            tma_gdOmn_h = tma_tensor_domn[None, None, tma_qsl]
                            tma_gdOmn_0 = _cute.local_tile(tma_gdOmn_h, (self.bm_tile, self.bk), (0, None))
                            tma_tCgdOmn0 = tma_thr_mn.partition_B(tma_gdOmn_0)
                            tma_tBsdOmn0, tma_tBgdOmn0 = _cpasync.tma_partition(
                                tma_atom_domn,
                                0,
                                _cute.make_layout(1),
                                tma_sQdOmn_grp,
                                _cute.group_modes(tma_tCgdOmn0, 0, 3),
                            )

                            tma_gQmn_h = tma_tensor_qmn[None, None, tma_qsl]
                            tma_gQmn_0 = _cute.local_tile(tma_gQmn_h, (self.bm_tile, self.bk), (0, None))
                            tma_tCgQmn0 = tma_thr_mn.partition_B(tma_gQmn_0)
                            tma_tBsQmn0, tma_tBgQmn0 = _cpasync.tma_partition(
                                tma_atom_qmn,
                                0,
                                _cute.make_layout(1),
                                tma_sQdOmn_grp,
                                _cute.group_modes(tma_tCgQmn0, 0, 3),
                            )

                            if _cutlass.const_expr(not self.is_mla):
                                # ---- Mode 1 (D <= 128) TMA FIFO ----
                                # 1. Q_k[idx, half=1] -> ST_1
                                tma_gQk1 = _cute.local_tile(
                                    tma_tensor_qk[None, None, tma_qsl], (self.bm_tile, self.bk), (tma_qt1, None)
                                )
                                tma_tCgQk1 = tma_thr_k.partition_B(tma_gQk1)
                                tma_tBsQk1, tma_tBgQk1 = _cpasync.tma_partition(
                                    tma_atom_qk,
                                    0,
                                    _cute.make_layout(1),
                                    tma_sQdOk_grp,
                                    _cute.group_modes(tma_tCgQk1, 0, 3),
                                )
                                for tma_kk1 in _cutlass.range_constexpr(self.num_k_qk):
                                    pipe_qdo.producer_acquire(tma_qdo_prod)
                                    tma_b1 = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                    _cute.copy(
                                        tma_atom_qk,
                                        tma_tBgQk1[None, tma_kk1],
                                        tma_tBsQk1[None, tma_qdo_prod.index],
                                        tma_bar_ptr=tma_b1,
                                    )
                                    tma_qdo_prod.advance()

                                # 2. dO_mn[idx, half=0] -> dV_0
                                for tma_sv0 in _cutlass.range_constexpr(2):
                                    pipe_qdo.producer_acquire(tma_qdo_prod)
                                    tma_b2 = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                    _cute.copy(
                                        tma_atom_domn,
                                        tma_tBgdOmn0[None, tma_qs0 + _cutlass.Int32(tma_sv0)],
                                        tma_tBsdOmn0[None, tma_qdo_prod.index],
                                        tma_bar_ptr=tma_b2,
                                    )
                                    tma_qdo_prod.advance()

                                # 3. dO_k[idx, half=1] -> dPT_1
                                tma_gdOk1 = _cute.local_tile(
                                    tma_tensor_dok[None, None, tma_qsl], (self.bm_tile, self.bk), (tma_qt1, None)
                                )
                                tma_tCgdOk1 = tma_thr_k.partition_B(tma_gdOk1)
                                tma_tBsdOk1, tma_tBgdOk1 = _cpasync.tma_partition(
                                    tma_atom_dok,
                                    0,
                                    _cute.make_layout(1),
                                    tma_sQdOk_grp,
                                    _cute.group_modes(tma_tCgdOk1, 0, 3),
                                )
                                for tma_kv1 in _cutlass.range_constexpr(self.num_k_v):
                                    pipe_qdo.producer_acquire(tma_qdo_prod)
                                    tma_b3 = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                    _cute.copy(
                                        tma_atom_dok,
                                        tma_tBgdOk1[None, tma_kv1],
                                        tma_tBsdOk1[None, tma_qdo_prod.index],
                                        tma_bar_ptr=tma_b3,
                                    )
                                    tma_qdo_prod.advance()

                                # 4. Q_mn[idx, half=0] -> dK_0
                                for tma_sk0 in _cutlass.range_constexpr(2):
                                    pipe_qdo.producer_acquire(tma_qdo_prod)
                                    tma_b4 = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                    _cute.copy(
                                        tma_atom_qmn,
                                        tma_tBgQmn0[None, tma_qs0 + _cutlass.Int32(tma_sk0)],
                                        tma_tBsQmn0[None, tma_qdo_prod.index],
                                        tma_bar_ptr=tma_b4,
                                    )
                                    tma_qdo_prod.advance()

                                # 5. dO_mn[idx, half=1] -> dV_1
                                for tma_sv1 in _cutlass.range_constexpr(2):
                                    pipe_qdo.producer_acquire(tma_qdo_prod)
                                    tma_b5 = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                    _cute.copy(
                                        tma_atom_domn,
                                        tma_tBgdOmn0[None, tma_qs1 + _cutlass.Int32(tma_sv1)],
                                        tma_tBsdOmn0[None, tma_qdo_prod.index],
                                        tma_bar_ptr=tma_b5,
                                    )
                                    tma_qdo_prod.advance()

                                # 6. L2-hot K_mn[k_tile] (4 slices) -> dQ
                                for tma_kdq in _cutlass.range_constexpr(4):
                                    pipe_qdo.producer_acquire(tma_qdo_prod)
                                    tma_b6 = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                    _cute.copy(
                                        tma_atom_kmn,
                                        tma_tBgKmn0[None, k_sub_base_tma + _cutlass.Int32(tma_kdq)],
                                        tma_tBsKmn0[None, tma_qdo_prod.index],
                                        tma_bar_ptr=tma_b6,
                                    )
                                    tma_qdo_prod.advance()

                                # 7. Q_mn[idx, half=1] -> dK_1
                                for tma_sk1 in _cutlass.range_constexpr(2):
                                    pipe_qdo.producer_acquire(tma_qdo_prod)
                                    tma_b7 = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                    _cute.copy(
                                        tma_atom_qmn,
                                        tma_tBgQmn0[None, tma_qs1 + _cutlass.Int32(tma_sk1)],
                                        tma_tBsQmn0[None, tma_qdo_prod.index],
                                        tma_bar_ptr=tma_b7,
                                    )
                                    tma_qdo_prod.advance()

                                # 8. Lookahead next pair: Q_k[next, 0] & dO_k[next, 0]
                                if tma_idx + _cutlass.Int32(1) < total_pairs:
                                    tman_idx = tma_idx + _cutlass.Int32(1)
                                    if _cutlass.const_expr(self.gqa == 1):
                                        tman_ps = tman_idx
                                        tman_qh = g_base
                                    else:
                                        tman_gs = tman_idx // num_q_pairs
                                        tman_ps = tman_idx - tman_gs * num_q_pairs
                                        tman_qh = g_base + tman_gs
                                    tman_wb = (tman_ps >> _cutlass.Int32(6)) << _cutlass.Int32(6)
                                    tman_iw = tman_ps - tman_wb
                                    tman_pr = _cutlass.Int32(0)
                                    if num_q_pairs - tman_wb >= _cutlass.Int32(64):
                                        tman_pr = tman_wb + ((tman_iw + k_stagger64) & _cutlass.Int32(63))
                                    else:
                                        tman_tr = tman_iw + k_stagger_tail
                                        if tman_tr >= tail_len:
                                            tman_tr = tman_tr - tail_len
                                        tman_pr = tman_wb + tman_tr
                                    tman_qt0 = q_tile_base_tma + ((q_pair_start + tman_pr) << _cutlass.Int32(1))
                                    if _cutlass.const_expr(self.is_bshd):
                                        tman_qsl = tman_qh
                                    else:
                                        tman_qsl = bz * _cutlass.Int32(self.num_heads) + tman_qh

                                    tman_gQk = _cute.local_tile(
                                        tma_tensor_qk[None, None, tman_qsl], (self.bm_tile, self.bk), (tman_qt0, None)
                                    )
                                    tman_tCgQk = tma_thr_k.partition_B(tman_gQk)
                                    tman_tBsQk, tman_tBgQk = _cpasync.tma_partition(
                                        tma_atom_qk,
                                        0,
                                        _cute.make_layout(1),
                                        tma_sQdOk_grp,
                                        _cute.group_modes(tman_tCgQk, 0, 3),
                                    )
                                    for tman_kk in _cutlass.range_constexpr(self.num_k_qk):
                                        pipe_qdo.producer_acquire(tma_qdo_prod)
                                        tman_b1 = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                        _cute.copy(
                                            tma_atom_qk,
                                            tman_tBgQk[None, tman_kk],
                                            tman_tBsQk[None, tma_qdo_prod.index],
                                            tma_bar_ptr=tman_b1,
                                        )
                                        tma_qdo_prod.advance()

                                    tman_gdOk = _cute.local_tile(
                                        tma_tensor_dok[None, None, tman_qsl], (self.bm_tile, self.bk), (tman_qt0, None)
                                    )
                                    tman_tCgdOk = tma_thr_k.partition_B(tman_gdOk)
                                    tman_tBsdOk, tman_tBgdOk = _cpasync.tma_partition(
                                        tma_atom_dok,
                                        0,
                                        _cute.make_layout(1),
                                        tma_sQdOk_grp,
                                        _cute.group_modes(tman_tCgdOk, 0, 3),
                                    )
                                    for tman_kv in _cutlass.range_constexpr(self.num_k_v):
                                        pipe_qdo.producer_acquire(tma_qdo_prod)
                                        tman_b2 = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                        _cute.copy(
                                            tma_atom_dok,
                                            tman_tBgdOk[None, tman_kv],
                                            tman_tBsdOk[None, tma_qdo_prod.index],
                                            tma_bar_ptr=tman_b2,
                                        )
                                        tma_qdo_prod.advance()
                            else:
                                # ---- Mode 1.5 (MLA DK=192, DV=128) TMA FIFO ----
                                tma_gQmn_1 = _cute.local_tile(tma_gQmn_h, (self.bm_tile, self.bk), (1, None))
                                tma_tCgQmn1 = tma_thr_mn.partition_B(tma_gQmn_1)
                                tma_tBsQmn1, tma_tBgQmn1 = _cpasync.tma_partition(
                                    tma_atom_qmn,
                                    0,
                                    _cute.make_layout(1),
                                    tma_sQdOmn_grp,
                                    _cute.group_modes(tma_tCgQmn1, 0, 3),
                                )
                                tma_gKmn_1 = _cute.local_tile(tma_gKmn_h, (self.bm_tile, self.bk), (1, None))
                                tma_tCgKmn1 = tma_thr_dq.partition_B(tma_gKmn_1)
                                tma_tBsKmn1, tma_tBgKmn1 = _cpasync.tma_partition(
                                    tma_atom_kmn,
                                    0,
                                    _cute.make_layout(1),
                                    tma_sQdOmn_grp,
                                    _cute.group_modes(tma_tCgKmn1, 0, 3),
                                )

                                # 1. dO_k[idx, half=0] -> dPT_0
                                tma_gdOk0_m = _cute.local_tile(
                                    tma_tensor_dok[None, None, tma_qsl], (self.bm_tile, self.bk), (tma_qt0, None)
                                )
                                tma_tCgdOk0_m = tma_thr_k.partition_B(tma_gdOk0_m)
                                tma_tBsdOk0_m, tma_tBgdOk0_m = _cpasync.tma_partition(
                                    tma_atom_dok,
                                    0,
                                    _cute.make_layout(1),
                                    tma_sQdOk_grp,
                                    _cute.group_modes(tma_tCgdOk0_m, 0, 3),
                                )
                                for tm_kv0 in _cutlass.range_constexpr(self.num_k_v):
                                    pipe_qdo.producer_acquire(tma_qdo_prod)
                                    tm_b1 = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                    _cute.copy(
                                        tma_atom_dok,
                                        tma_tBgdOk0_m[None, tm_kv0],
                                        tma_tBsdOk0_m[None, tma_qdo_prod.index],
                                        tma_bar_ptr=tm_b1,
                                    )
                                    tma_qdo_prod.advance()

                                # 2. dO_mn[idx, half=0] -> dV_0
                                for tm_sv0 in _cutlass.range_constexpr(2):
                                    pipe_qdo.producer_acquire(tma_qdo_prod)
                                    tm_b2 = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                    _cute.copy(
                                        tma_atom_domn,
                                        tma_tBgdOmn0[None, tma_qs0 + _cutlass.Int32(tm_sv0)],
                                        tma_tBsdOmn0[None, tma_qdo_prod.index],
                                        tma_bar_ptr=tm_b2,
                                    )
                                    tma_qdo_prod.advance()

                                # 3. Q_k[idx, half=1] -> ST_1
                                tma_gQk1_m = _cute.local_tile(
                                    tma_tensor_qk[None, None, tma_qsl], (self.bm_tile, self.bk), (tma_qt1, None)
                                )
                                tma_tCgQk1_m = tma_thr_k.partition_B(tma_gQk1_m)
                                tma_tBsQk1_m, tma_tBgQk1_m = _cpasync.tma_partition(
                                    tma_atom_qk,
                                    0,
                                    _cute.make_layout(1),
                                    tma_sQdOk_grp,
                                    _cute.group_modes(tma_tCgQk1_m, 0, 3),
                                )
                                for tm_kk1 in _cutlass.range_constexpr(self.num_k_qk):
                                    pipe_qdo.producer_acquire(tma_qdo_prod)
                                    tm_b3 = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                    _cute.copy(
                                        tma_atom_qk,
                                        tma_tBgQk1_m[None, tm_kk1],
                                        tma_tBsQk1_m[None, tma_qdo_prod.index],
                                        tma_bar_ptr=tm_b3,
                                    )
                                    tma_qdo_prod.advance()

                                # 4. Q_mn[idx, half=0, dh=0..1] -> dK0_0 + dK1_0
                                for tm_sk0a in _cutlass.range_constexpr(2):
                                    pipe_qdo.producer_acquire(tma_qdo_prod)
                                    tm_b4a = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                    _cute.copy(
                                        tma_atom_qmn,
                                        tma_tBgQmn0[None, tma_qs0 + _cutlass.Int32(tm_sk0a)],
                                        tma_tBsQmn0[None, tma_qdo_prod.index],
                                        tma_bar_ptr=tm_b4a,
                                    )
                                    tma_qdo_prod.advance()
                                for tm_sk0b in _cutlass.range_constexpr(2):
                                    pipe_qdo.producer_acquire(tma_qdo_prod)
                                    tm_b4b = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                    _cute.copy(
                                        tma_atom_qmn,
                                        tma_tBgQmn1[None, tma_qs0 + _cutlass.Int32(tm_sk0b)],
                                        tma_tBsQmn1[None, tma_qdo_prod.index],
                                        tma_bar_ptr=tm_b4b,
                                    )
                                    tma_qdo_prod.advance()

                                # 5. dO_k[idx, half=1] -> dPT_1
                                tma_gdOk1_m = _cute.local_tile(
                                    tma_tensor_dok[None, None, tma_qsl], (self.bm_tile, self.bk), (tma_qt1, None)
                                )
                                tma_tCgdOk1_m = tma_thr_k.partition_B(tma_gdOk1_m)
                                tma_tBsdOk1_m, tma_tBgdOk1_m = _cpasync.tma_partition(
                                    tma_atom_dok,
                                    0,
                                    _cute.make_layout(1),
                                    tma_sQdOk_grp,
                                    _cute.group_modes(tma_tCgdOk1_m, 0, 3),
                                )
                                for tm_kv1 in _cutlass.range_constexpr(self.num_k_v):
                                    pipe_qdo.producer_acquire(tma_qdo_prod)
                                    tm_b5 = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                    _cute.copy(
                                        tma_atom_dok,
                                        tma_tBgdOk1_m[None, tm_kv1],
                                        tma_tBsdOk1_m[None, tma_qdo_prod.index],
                                        tma_bar_ptr=tm_b5,
                                    )
                                    tma_qdo_prod.advance()

                                # 6. dO_mn[idx, half=1] -> dV_1
                                for tm_sv1 in _cutlass.range_constexpr(2):
                                    pipe_qdo.producer_acquire(tma_qdo_prod)
                                    tm_b6 = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                    _cute.copy(
                                        tma_atom_domn,
                                        tma_tBgdOmn0[None, tma_qs1 + _cutlass.Int32(tm_sv1)],
                                        tma_tBsdOmn0[None, tma_qdo_prod.index],
                                        tma_bar_ptr=tm_b6,
                                    )
                                    tma_qdo_prod.advance()

                                # 7. K_mn[dh=0] -> dQ0
                                for tm_kdq0 in _cutlass.range_constexpr(4):
                                    pipe_qdo.producer_acquire(tma_qdo_prod)
                                    tm_b7 = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                    _cute.copy(
                                        tma_atom_kmn,
                                        tma_tBgKmn0[None, k_sub_base_tma + _cutlass.Int32(tm_kdq0)],
                                        tma_tBsKmn0[None, tma_qdo_prod.index],
                                        tma_bar_ptr=tm_b7,
                                    )
                                    tma_qdo_prod.advance()

                                # 8. Q_mn[idx, half=1, dh=0] -> dK0_1
                                for tm_sk1a in _cutlass.range_constexpr(2):
                                    pipe_qdo.producer_acquire(tma_qdo_prod)
                                    tm_b8 = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                    _cute.copy(
                                        tma_atom_qmn,
                                        tma_tBgQmn0[None, tma_qs1 + _cutlass.Int32(tm_sk1a)],
                                        tma_tBsQmn0[None, tma_qdo_prod.index],
                                        tma_bar_ptr=tm_b8,
                                    )
                                    tma_qdo_prod.advance()

                                # 9. K_mn[dh=1] -> dQ1
                                for tm_kdq1 in _cutlass.range_constexpr(4):
                                    pipe_qdo.producer_acquire(tma_qdo_prod)
                                    tm_b9 = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                    _cute.copy(
                                        tma_atom_kmn,
                                        tma_tBgKmn1[None, k_sub_base_tma + _cutlass.Int32(tm_kdq1)],
                                        tma_tBsKmn1[None, tma_qdo_prod.index],
                                        tma_bar_ptr=tm_b9,
                                    )
                                    tma_qdo_prod.advance()

                                # 10. Q_mn[idx, half=1, dh=1] -> dK1_1
                                for tm_sk1b in _cutlass.range_constexpr(2):
                                    pipe_qdo.producer_acquire(tma_qdo_prod)
                                    tm_b10 = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                    _cute.copy(
                                        tma_atom_qmn,
                                        tma_tBgQmn1[None, tma_qs1 + _cutlass.Int32(tm_sk1b)],
                                        tma_tBsQmn1[None, tma_qdo_prod.index],
                                        tma_bar_ptr=tm_b10,
                                    )
                                    tma_qdo_prod.advance()

                                # 11. Lookahead Q_k[idx+1, half=0] -> ST_0[next]
                                if tma_idx + _cutlass.Int32(1) < total_pairs:
                                    tmn_idx = tma_idx + _cutlass.Int32(1)
                                    if _cutlass.const_expr(self.gqa == 1):
                                        tmn_ps = tmn_idx
                                        tmn_qh = g_base
                                    else:
                                        tmn_gs = tmn_idx // num_q_pairs
                                        tmn_ps = tmn_idx - tmn_gs * num_q_pairs
                                        tmn_qh = g_base + tmn_gs
                                    tmn_wb = (tmn_ps >> _cutlass.Int32(6)) << _cutlass.Int32(6)
                                    tmn_iw = tmn_ps - tmn_wb
                                    tmn_pr = _cutlass.Int32(0)
                                    if num_q_pairs - tmn_wb >= _cutlass.Int32(64):
                                        tmn_pr = tmn_wb + ((tmn_iw + k_stagger64) & _cutlass.Int32(63))
                                    else:
                                        tmn_tr = tmn_iw + k_stagger_tail
                                        if tmn_tr >= tail_len:
                                            tmn_tr = tmn_tr - tail_len
                                        tmn_pr = tmn_wb + tmn_tr
                                    tmn_qt0 = q_tile_base_tma + ((q_pair_start + tmn_pr) << _cutlass.Int32(1))
                                    if _cutlass.const_expr(self.is_bshd):
                                        tmn_qsl = tmn_qh
                                    else:
                                        tmn_qsl = bz * _cutlass.Int32(self.num_heads) + tmn_qh

                                    tmn_gQk = _cute.local_tile(
                                        tma_tensor_qk[None, None, tmn_qsl], (self.bm_tile, self.bk), (tmn_qt0, None)
                                    )
                                    tmn_tCgQk = tma_thr_k.partition_B(tmn_gQk)
                                    tmn_tBsQk, tmn_tBgQk = _cpasync.tma_partition(
                                        tma_atom_qk,
                                        0,
                                        _cute.make_layout(1),
                                        tma_sQdOk_grp,
                                        _cute.group_modes(tmn_tCgQk, 0, 3),
                                    )
                                    for tmn_kk in _cutlass.range_constexpr(self.num_k_qk):
                                        pipe_qdo.producer_acquire(tma_qdo_prod)
                                        tmn_b1 = pipe_qdo.producer_get_barrier(tma_qdo_prod)
                                        _cute.copy(
                                            tma_atom_qk,
                                            tmn_tBgQk[None, tmn_kk],
                                            tmn_tBsQk[None, tma_qdo_prod.index],
                                            tma_bar_ptr=tmn_b1,
                                        )
                                        tma_qdo_prod.advance()

                elif warp_idx == _cutlass.Int32(self.mma_warp_id):
                    if is_leader_cta & (total_pairs > _cutlass.Int32(0)):
                        m_kv_cons = _cu_pipe.make_pipeline_state(
                            _cu_pipe.PipelineUserType.Consumer, self.num_k_qk + self.num_k_v
                        )
                        m_qdo_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_qdo_bufs)
                        m_st_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        m_dpt_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        m_dq_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        m_dk_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        m_dv_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        m_spt_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        m_ds_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)

                        m_tCrK = tiled_mma_k_zero.make_fragment_A(sK)
                        m_tCrV = tiled_mma_k_zero.make_fragment_A(sV)
                        m_tCrQdOk = tiled_mma_k_zero.make_fragment_B(sQdOk)
                        m_tCrPT = tiled_mma_mn_zero.make_fragment_A(sPT)
                        m_tCrQdOmn = tiled_mma_mn_zero.make_fragment_B(sQdOmn)
                        m_tCrdS = tiled_mma_dq_zero.make_fragment_A(sdS)
                        m_tCrKmn = tiled_mma_dq_zero.make_fragment_B(sQdOmn)
                        m_num_kb = _cute.size(m_tCrK, mode=[2])

                        m_tCt_st = tCt_acc_staged[None, None, None, 0]
                        m_tCt_dpt = tCt_acc_staged[None, None, None, self.stage_dpt]
                        m_tCt_dq = tCt_acc_staged[None, None, None, self.stage_dq]
                        m_tCt_dk0 = tCt_acc_staged[None, None, None, self.stage_dk0]
                        m_tCt_dv = tCt_acc_staged[None, None, None, self.stage_dv]

                        for _m_kv in _cutlass.range_constexpr(self.num_k_qk + self.num_k_v):
                            pipe_kv.consumer_wait(m_kv_cons)
                            m_kv_cons.advance()

                        pipe_dk.producer_acquire(m_dk_prod)
                        pipe_dv.producer_acquire(m_dv_prod)

                        # Prologue: ST_0[0] -> Stage 0
                        pipe_st.producer_acquire(m_st_prod)
                        for m0_kk in _cutlass.range_constexpr(self.num_k_qk):
                            pipe_qdo.consumer_wait(m_qdo_cons)
                            m0_tCrK = m_tCrK[None, None, None, m0_kk]
                            m0_tCrQk = m_tCrQdOk[None, None, None, m_qdo_cons.index]
                            if _cutlass.const_expr(m0_kk == 0):
                                _cute.gemm(
                                    tiled_mma_k_zero,
                                    m_tCt_st,
                                    m0_tCrK[None, None, 0],
                                    m0_tCrQk[None, None, 0],
                                    m_tCt_st,
                                )
                                for m0_kia in _cutlass.range_constexpr(1, m_num_kb):
                                    _cute.gemm(
                                        tiled_mma_k_acc,
                                        m_tCt_st,
                                        m0_tCrK[None, None, m0_kia],
                                        m0_tCrQk[None, None, m0_kia],
                                        m_tCt_st,
                                    )
                            else:
                                for m0_kib in _cutlass.range_constexpr(m_num_kb):
                                    _cute.gemm(
                                        tiled_mma_k_acc,
                                        m_tCt_st,
                                        m0_tCrK[None, None, m0_kib],
                                        m0_tCrQk[None, None, m0_kib],
                                        m_tCt_st,
                                    )
                            pipe_qdo.consumer_release(m_qdo_cons)
                            m_qdo_cons.advance()
                        pipe_st.producer_commit(m_st_prod)
                        m_st_prod.advance()

                        # Pre-acquire pipe_dq (and pipe_dpt; plus emit dPT_0[0] in Mode 1)
                        pipe_dq.producer_acquire(m_dq_prod)
                        pipe_dpt.producer_acquire(m_dpt_prod)

                        if _cutlass.const_expr(not self.is_mla):
                            for m0_kv in _cutlass.range_constexpr(self.num_k_v):
                                pipe_qdo.consumer_wait(m_qdo_cons)
                                m0_tCrV = m_tCrV[None, None, None, m0_kv]
                                m0_tCrdOk = m_tCrQdOk[None, None, None, m_qdo_cons.index]
                                if _cutlass.const_expr(m0_kv == 0):
                                    _cute.gemm(
                                        tiled_mma_k_zero,
                                        m_tCt_dpt,
                                        m0_tCrV[None, None, 0],
                                        m0_tCrdOk[None, None, 0],
                                        m_tCt_dpt,
                                    )
                                    for m0_kja in _cutlass.range_constexpr(1, m_num_kb):
                                        _cute.gemm(
                                            tiled_mma_k_acc,
                                            m_tCt_dpt,
                                            m0_tCrV[None, None, m0_kja],
                                            m0_tCrdOk[None, None, m0_kja],
                                            m_tCt_dpt,
                                        )
                                else:
                                    for m0_kjb in _cutlass.range_constexpr(m_num_kb):
                                        _cute.gemm(
                                            tiled_mma_k_acc,
                                            m_tCt_dpt,
                                            m0_tCrV[None, None, m0_kjb],
                                            m0_tCrdOk[None, None, m0_kjb],
                                            m_tCt_dpt,
                                        )
                                pipe_qdo.consumer_release(m_qdo_cons)
                                m_qdo_cons.advance()
                            pipe_dpt.producer_commit(m_dpt_prod)
                            m_dpt_prod.advance()

                            # ---- Mode 1 (D <= 128) Steady-State MMA Loop ----
                            for m_idx in _cutlass.range(0, total_pairs):
                                # 1. ST_1[m_idx] -> Stage 0 (overlaps exp2(ST_0)!)
                                pipe_st.producer_acquire(m_st_prod)
                                for m1_kk in _cutlass.range_constexpr(self.num_k_qk):
                                    pipe_qdo.consumer_wait(m_qdo_cons)
                                    m1_tCrK = m_tCrK[None, None, None, m1_kk]
                                    m1_tCrQk = m_tCrQdOk[None, None, None, m_qdo_cons.index]
                                    if _cutlass.const_expr(m1_kk == 0):
                                        _cute.gemm(
                                            tiled_mma_k_zero,
                                            m_tCt_st,
                                            m1_tCrK[None, None, 0],
                                            m1_tCrQk[None, None, 0],
                                            m_tCt_st,
                                        )
                                        for m1_kia in _cutlass.range_constexpr(1, m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                m_tCt_st,
                                                m1_tCrK[None, None, m1_kia],
                                                m1_tCrQk[None, None, m1_kia],
                                                m_tCt_st,
                                            )
                                    else:
                                        for m1_kib in _cutlass.range_constexpr(m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                m_tCt_st,
                                                m1_tCrK[None, None, m1_kib],
                                                m1_tCrQk[None, None, m1_kib],
                                                m_tCt_st,
                                            )
                                    pipe_qdo.consumer_release(m_qdo_cons)
                                    m_qdo_cons.advance()
                                pipe_st.producer_commit(m_st_prod)
                                m_st_prod.advance()

                                # 2. dV += P_0^T @ dO_0 -> Stage 3
                                _mw_f5_pfull0(pt_full_u32, _cutlass.Uint32(0))
                                pipe_spt_done.producer_acquire(m_spt_prod)
                                for m2_qv in _cutlass.range_constexpr(2):
                                    pipe_qdo.consumer_wait(m_qdo_cons)
                                    m2_tCrP = m_tCrPT[None, None, None, m2_qv]
                                    m2_tCrdO = m_tCrQdOmn[None, None, None, m_qdo_cons.index]
                                    if (m_idx == _cutlass.Int32(0)) & _cutlass.const_expr(m2_qv == 0):
                                        _cute.gemm(
                                            tiled_mma_mn_zero,
                                            m_tCt_dv,
                                            m2_tCrP[None, None, 0],
                                            m2_tCrdO[None, None, 0],
                                            m_tCt_dv,
                                        )
                                        for m2_kia in _cutlass.range_constexpr(1, m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                m_tCt_dv,
                                                m2_tCrP[None, None, m2_kia],
                                                m2_tCrdO[None, None, m2_kia],
                                                m_tCt_dv,
                                            )
                                    else:
                                        for m2_kib in _cutlass.range_constexpr(m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                m_tCt_dv,
                                                m2_tCrP[None, None, m2_kib],
                                                m2_tCrdO[None, None, m2_kib],
                                                m_tCt_dv,
                                            )
                                    pipe_qdo.consumer_release(m_qdo_cons)
                                    m_qdo_cons.advance()
                                pipe_spt_done.producer_commit(m_spt_prod)
                                m_spt_prod.advance()

                                # 3. dPT_1[m_idx] -> Stage 1 (overlaps dS_0 -> sdS + sPT!)
                                pipe_dpt.producer_acquire(m_dpt_prod)
                                for m3_kv in _cutlass.range_constexpr(self.num_k_v):
                                    pipe_qdo.consumer_wait(m_qdo_cons)
                                    m3_tCrV = m_tCrV[None, None, None, m3_kv]
                                    m3_tCrdOk = m_tCrQdOk[None, None, None, m_qdo_cons.index]
                                    if _cutlass.const_expr(m3_kv == 0):
                                        _cute.gemm(
                                            tiled_mma_k_zero,
                                            m_tCt_dpt,
                                            m3_tCrV[None, None, 0],
                                            m3_tCrdOk[None, None, 0],
                                            m_tCt_dpt,
                                        )
                                        for m3_kia in _cutlass.range_constexpr(1, m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                m_tCt_dpt,
                                                m3_tCrV[None, None, m3_kia],
                                                m3_tCrdOk[None, None, m3_kia],
                                                m_tCt_dpt,
                                            )
                                    else:
                                        for m3_kib in _cutlass.range_constexpr(m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                m_tCt_dpt,
                                                m3_tCrV[None, None, m3_kib],
                                                m3_tCrdOk[None, None, m3_kib],
                                                m_tCt_dpt,
                                            )
                                    pipe_qdo.consumer_release(m_qdo_cons)
                                    m_qdo_cons.advance()
                                pipe_dpt.producer_commit(m_dpt_prod)
                                m_dpt_prod.advance()

                                # 4. dK += dST_0 @ Q_0 -> Stage 2 (overlaps exp2(ST_1)!)
                                _mw_f5_dstfull0(dst_full_u32, _cutlass.Uint32(0))
                                pipe_spt_done.producer_acquire(m_spt_prod)
                                for m4_qk in _cutlass.range_constexpr(2):
                                    pipe_qdo.consumer_wait(m_qdo_cons)
                                    m4_tCrD = m_tCrPT[None, None, None, m4_qk]
                                    m4_tCrQ = m_tCrQdOmn[None, None, None, m_qdo_cons.index]
                                    if (m_idx == _cutlass.Int32(0)) & _cutlass.const_expr(m4_qk == 0):
                                        _cute.gemm(
                                            tiled_mma_mn_zero,
                                            m_tCt_dk0,
                                            m4_tCrD[None, None, 0],
                                            m4_tCrQ[None, None, 0],
                                            m_tCt_dk0,
                                        )
                                        for m4_kia in _cutlass.range_constexpr(1, m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                m_tCt_dk0,
                                                m4_tCrD[None, None, m4_kia],
                                                m4_tCrQ[None, None, m4_kia],
                                                m_tCt_dk0,
                                            )
                                    else:
                                        for m4_kib in _cutlass.range_constexpr(m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                m_tCt_dk0,
                                                m4_tCrD[None, None, m4_kib],
                                                m4_tCrQ[None, None, m4_kib],
                                                m_tCt_dk0,
                                            )
                                    pipe_qdo.consumer_release(m_qdo_cons)
                                    m_qdo_cons.advance()
                                pipe_spt_done.producer_commit(m_spt_prod)
                                m_spt_prod.advance()

                                # 5. dV += P_1^T @ dO_1 -> Stage 3
                                _mw_f5_pfull1(pt_full_u32, _cutlass.Uint32(1))
                                pipe_spt_done.producer_acquire(m_spt_prod)
                                for m5_qv in _cutlass.range_constexpr(2):
                                    pipe_qdo.consumer_wait(m_qdo_cons)
                                    m5_tCrP = m_tCrPT[None, None, None, m5_qv]
                                    m5_tCrdO = m_tCrQdOmn[None, None, None, m_qdo_cons.index]
                                    for m5_ki in _cutlass.range_constexpr(m_num_kb):
                                        _cute.gemm(
                                            tiled_mma_mn_acc,
                                            m_tCt_dv,
                                            m5_tCrP[None, None, m5_ki],
                                            m5_tCrdO[None, None, m5_ki],
                                            m_tCt_dv,
                                        )
                                    pipe_qdo.consumer_release(m_qdo_cons)
                                    m_qdo_cons.advance()
                                pipe_spt_done.producer_commit(m_spt_prod)
                                m_spt_prod.advance()

                                # 6. 2-CTA dQ(256 x DK) = sdS @ K_mn -> Stage 1 (frees sdS immediately, wakes WG2!)
                                _mw_f5_dsfull(ds_full_u32, _cutlass.Uint32(m_idx & _cutlass.Int32(1)))
                                pipe_ds_done.producer_acquire(m_ds_prod)
                                pipe_dpt.producer_acquire(m_dpt_prod)  # Stage 1 free from WG0+WG1 dPT_1!
                                for m6_ks in _cutlass.range_constexpr(4):
                                    pipe_qdo.consumer_wait(m_qdo_cons)
                                    m6_tCrdS = m_tCrdS[None, None, None, m6_ks]
                                    m6_tCrK = m_tCrKmn[None, None, None, m_qdo_cons.index]
                                    if _cutlass.const_expr(m6_ks == 0):
                                        _cute.gemm(
                                            tiled_mma_dq_zero,
                                            m_tCt_dq,
                                            m6_tCrdS[None, None, 0],
                                            m6_tCrK[None, None, 0],
                                            m_tCt_dq,
                                        )
                                        for m6_kia in _cutlass.range_constexpr(1, m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_dq_acc,
                                                m_tCt_dq,
                                                m6_tCrdS[None, None, m6_kia],
                                                m6_tCrK[None, None, m6_kia],
                                                m_tCt_dq,
                                            )
                                    else:
                                        for m6_kib in _cutlass.range_constexpr(m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_dq_acc,
                                                m_tCt_dq,
                                                m6_tCrdS[None, None, m6_kib],
                                                m6_tCrK[None, None, m6_kib],
                                                m_tCt_dq,
                                            )
                                    pipe_qdo.consumer_release(m_qdo_cons)
                                    m_qdo_cons.advance()
                                pipe_ds_done.producer_commit(m_ds_prod)
                                m_ds_prod.advance()
                                pipe_dq.producer_commit(m_dq_prod)
                                m_dq_prod.advance()

                                # 7. dK += dST_1 @ Q_1 -> Stage 2 (512c overlaps WG2 draining dQ!)
                                _mw_f5_dstfull1(dst_full_u32, _cutlass.Uint32(1))
                                pipe_spt_done.producer_acquire(m_spt_prod)
                                for m7_qk in _cutlass.range_constexpr(2):
                                    pipe_qdo.consumer_wait(m_qdo_cons)
                                    m7_tCrD = m_tCrPT[None, None, None, m7_qk]
                                    m7_tCrQ = m_tCrQdOmn[None, None, None, m_qdo_cons.index]
                                    for m7_ki in _cutlass.range_constexpr(m_num_kb):
                                        _cute.gemm(
                                            tiled_mma_mn_acc,
                                            m_tCt_dk0,
                                            m7_tCrD[None, None, m7_ki],
                                            m7_tCrQ[None, None, m7_ki],
                                            m_tCt_dk0,
                                        )
                                    pipe_qdo.consumer_release(m_qdo_cons)
                                    m_qdo_cons.advance()
                                pipe_spt_done.producer_commit(m_spt_prod)
                                m_spt_prod.advance()

                                # 8. Lookahead next pair: ST_0[next] (512c) + dPT_0[next] (512c)
                                if m_idx + _cutlass.Int32(1) < total_pairs:
                                    pipe_st.producer_acquire(m_st_prod)
                                    for m8_kk in _cutlass.range_constexpr(self.num_k_qk):
                                        pipe_qdo.consumer_wait(m_qdo_cons)
                                        m8_tCrK = m_tCrK[None, None, None, m8_kk]
                                        m8_tCrQk = m_tCrQdOk[None, None, None, m_qdo_cons.index]
                                        if _cutlass.const_expr(m8_kk == 0):
                                            _cute.gemm(
                                                tiled_mma_k_zero,
                                                m_tCt_st,
                                                m8_tCrK[None, None, 0],
                                                m8_tCrQk[None, None, 0],
                                                m_tCt_st,
                                            )
                                            for m8_kia in _cutlass.range_constexpr(1, m_num_kb):
                                                _cute.gemm(
                                                    tiled_mma_k_acc,
                                                    m_tCt_st,
                                                    m8_tCrK[None, None, m8_kia],
                                                    m8_tCrQk[None, None, m8_kia],
                                                    m_tCt_st,
                                                )
                                        else:
                                            for m8_kib in _cutlass.range_constexpr(m_num_kb):
                                                _cute.gemm(
                                                    tiled_mma_k_acc,
                                                    m_tCt_st,
                                                    m8_tCrK[None, None, m8_kib],
                                                    m8_tCrQk[None, None, m8_kib],
                                                    m_tCt_st,
                                                )
                                        pipe_qdo.consumer_release(m_qdo_cons)
                                        m_qdo_cons.advance()
                                    pipe_st.producer_commit(m_st_prod)
                                    m_st_prod.advance()

                                    # WG2 already released Stage 1 during dK_1 (512c) + ST_0[next] (512c) = 1,024c!
                                    pipe_dq.producer_acquire(m_dq_prod)
                                    for m8_kv in _cutlass.range_constexpr(self.num_k_v):
                                        pipe_qdo.consumer_wait(m_qdo_cons)
                                        m8_tCrV = m_tCrV[None, None, None, m8_kv]
                                        m8_tCrdOk = m_tCrQdOk[None, None, None, m_qdo_cons.index]
                                        if _cutlass.const_expr(m8_kv == 0):
                                            _cute.gemm(
                                                tiled_mma_k_zero,
                                                m_tCt_dpt,
                                                m8_tCrV[None, None, 0],
                                                m8_tCrdOk[None, None, 0],
                                                m_tCt_dpt,
                                            )
                                            for m8_kja in _cutlass.range_constexpr(1, m_num_kb):
                                                _cute.gemm(
                                                    tiled_mma_k_acc,
                                                    m_tCt_dpt,
                                                    m8_tCrV[None, None, m8_kja],
                                                    m8_tCrdOk[None, None, m8_kja],
                                                    m_tCt_dpt,
                                                )
                                        else:
                                            for m8_kjb in _cutlass.range_constexpr(m_num_kb):
                                                _cute.gemm(
                                                    tiled_mma_k_acc,
                                                    m_tCt_dpt,
                                                    m8_tCrV[None, None, m8_kjb],
                                                    m8_tCrdOk[None, None, m8_kjb],
                                                    m_tCt_dpt,
                                                )
                                        pipe_qdo.consumer_release(m_qdo_cons)
                                        m_qdo_cons.advance()
                                    pipe_dpt.producer_commit(m_dpt_prod)
                                    m_dpt_prod.advance()
                        else:
                            # ---- Mode 1.5 (MLA DK=192, DV=128) Steady-State MMA Loop ----
                            m_tCt_dk1 = tCt_acc_staged[None, None, None, self.stage_dk1]
                            for mm_idx in _cutlass.range(0, total_pairs):
                                # 1. dPT_0 -> Stage 0 (after WG0+WG1 drains ST_0!)
                                pipe_st.producer_acquire(m_st_prod)
                                for mm1_kv in _cutlass.range_constexpr(self.num_k_v):
                                    pipe_qdo.consumer_wait(m_qdo_cons)
                                    mm1_tCrV = m_tCrV[None, None, None, mm1_kv]
                                    mm1_tCrdOk = m_tCrQdOk[None, None, None, m_qdo_cons.index]
                                    if _cutlass.const_expr(mm1_kv == 0):
                                        _cute.gemm(
                                            tiled_mma_k_zero,
                                            m_tCt_dpt,
                                            mm1_tCrV[None, None, 0],
                                            mm1_tCrdOk[None, None, 0],
                                            m_tCt_dpt,
                                        )
                                        for mm1_kia in _cutlass.range_constexpr(1, m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                m_tCt_dpt,
                                                mm1_tCrV[None, None, mm1_kia],
                                                mm1_tCrdOk[None, None, mm1_kia],
                                                m_tCt_dpt,
                                            )
                                    else:
                                        for mm1_kib in _cutlass.range_constexpr(m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                m_tCt_dpt,
                                                mm1_tCrV[None, None, mm1_kib],
                                                mm1_tCrdOk[None, None, mm1_kib],
                                                m_tCt_dpt,
                                            )
                                    pipe_qdo.consumer_release(m_qdo_cons)
                                    m_qdo_cons.advance()
                                pipe_dpt.producer_commit(m_dpt_prod)
                                m_dpt_prod.advance()

                                # 2. dV_0 -> Stage 1
                                _mw_f5_pfull0(pt_full_u32, _cutlass.Uint32(0))
                                pipe_spt_done.producer_acquire(m_spt_prod)
                                for mm2_qv in _cutlass.range_constexpr(2):
                                    pipe_qdo.consumer_wait(m_qdo_cons)
                                    mm2_tCrP = m_tCrPT[None, None, None, mm2_qv]
                                    mm2_tCrdO = m_tCrQdOmn[None, None, None, m_qdo_cons.index]
                                    if (mm_idx == _cutlass.Int32(0)) & _cutlass.const_expr(mm2_qv == 0):
                                        _cute.gemm(
                                            tiled_mma_mn_zero,
                                            m_tCt_dv,
                                            mm2_tCrP[None, None, 0],
                                            mm2_tCrdO[None, None, 0],
                                            m_tCt_dv,
                                        )
                                        for mm2_kia in _cutlass.range_constexpr(1, m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                m_tCt_dv,
                                                mm2_tCrP[None, None, mm2_kia],
                                                mm2_tCrdO[None, None, mm2_kia],
                                                m_tCt_dv,
                                            )
                                    else:
                                        for mm2_kib in _cutlass.range_constexpr(m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                m_tCt_dv,
                                                mm2_tCrP[None, None, mm2_kib],
                                                mm2_tCrdO[None, None, mm2_kib],
                                                m_tCt_dv,
                                            )
                                    pipe_qdo.consumer_release(m_qdo_cons)
                                    m_qdo_cons.advance()
                                pipe_spt_done.producer_commit(m_spt_prod)
                                m_spt_prod.advance()

                                # 3. ST_1 -> Stage 0 (after WG0+WG1 drains dPT_0!)
                                pipe_dpt.producer_acquire(m_dpt_prod)
                                for mm3_kk in _cutlass.range_constexpr(self.num_k_qk):
                                    pipe_qdo.consumer_wait(m_qdo_cons)
                                    mm3_tCrK = m_tCrK[None, None, None, mm3_kk]
                                    mm3_tCrQk = m_tCrQdOk[None, None, None, m_qdo_cons.index]
                                    if _cutlass.const_expr(mm3_kk == 0):
                                        _cute.gemm(
                                            tiled_mma_k_zero,
                                            m_tCt_st,
                                            mm3_tCrK[None, None, 0],
                                            mm3_tCrQk[None, None, 0],
                                            m_tCt_st,
                                        )
                                        for mm3_kia in _cutlass.range_constexpr(1, m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                m_tCt_st,
                                                mm3_tCrK[None, None, mm3_kia],
                                                mm3_tCrQk[None, None, mm3_kia],
                                                m_tCt_st,
                                            )
                                    else:
                                        for mm3_kib in _cutlass.range_constexpr(m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                m_tCt_st,
                                                mm3_tCrK[None, None, mm3_kib],
                                                mm3_tCrQk[None, None, mm3_kib],
                                                m_tCt_st,
                                            )
                                    pipe_qdo.consumer_release(m_qdo_cons)
                                    m_qdo_cons.advance()
                                pipe_st.producer_commit(m_st_prod)
                                m_st_prod.advance()

                                # 4. dK0_0 (Stage 2) + dK1_0 (Stage 3) (1,024c overlaps exp2(ST_1)!)
                                _mw_f5_dstfull0(dst_full_u32, _cutlass.Uint32(0))
                                pipe_spt_done.producer_acquire(m_spt_prod)
                                for mm4a_qk in _cutlass.range_constexpr(2):
                                    pipe_qdo.consumer_wait(m_qdo_cons)
                                    mm4a_tCrD = m_tCrPT[None, None, None, mm4a_qk]
                                    mm4a_tCrQ = m_tCrQdOmn[None, None, None, m_qdo_cons.index]
                                    if (mm_idx == _cutlass.Int32(0)) & _cutlass.const_expr(mm4a_qk == 0):
                                        _cute.gemm(
                                            tiled_mma_mn_zero,
                                            m_tCt_dk0,
                                            mm4a_tCrD[None, None, 0],
                                            mm4a_tCrQ[None, None, 0],
                                            m_tCt_dk0,
                                        )
                                        for mm4a_kia in _cutlass.range_constexpr(1, m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                m_tCt_dk0,
                                                mm4a_tCrD[None, None, mm4a_kia],
                                                mm4a_tCrQ[None, None, mm4a_kia],
                                                m_tCt_dk0,
                                            )
                                    else:
                                        for mm4a_kib in _cutlass.range_constexpr(m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                m_tCt_dk0,
                                                mm4a_tCrD[None, None, mm4a_kib],
                                                mm4a_tCrQ[None, None, mm4a_kib],
                                                m_tCt_dk0,
                                            )
                                    pipe_qdo.consumer_release(m_qdo_cons)
                                    m_qdo_cons.advance()
                                for mm4b_qk in _cutlass.range_constexpr(2):
                                    pipe_qdo.consumer_wait(m_qdo_cons)
                                    mm4b_tCrD = m_tCrPT[None, None, None, mm4b_qk]
                                    mm4b_tCrQ = m_tCrQdOmn[None, None, None, m_qdo_cons.index]
                                    if (mm_idx == _cutlass.Int32(0)) & _cutlass.const_expr(mm4b_qk == 0):
                                        _cute.gemm(
                                            tiled_mma_mn_zero,
                                            m_tCt_dk1,
                                            mm4b_tCrD[None, None, 0],
                                            mm4b_tCrQ[None, None, 0],
                                            m_tCt_dk1,
                                        )
                                        for mm4b_kia in _cutlass.range_constexpr(1, m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                m_tCt_dk1,
                                                mm4b_tCrD[None, None, mm4b_kia],
                                                mm4b_tCrQ[None, None, mm4b_kia],
                                                m_tCt_dk1,
                                            )
                                    else:
                                        for mm4b_kib in _cutlass.range_constexpr(m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                m_tCt_dk1,
                                                mm4b_tCrD[None, None, mm4b_kib],
                                                mm4b_tCrQ[None, None, mm4b_kib],
                                                m_tCt_dk1,
                                            )
                                    pipe_qdo.consumer_release(m_qdo_cons)
                                    m_qdo_cons.advance()
                                pipe_spt_done.producer_commit(m_spt_prod)
                                m_spt_prod.advance()

                                # 5. dPT_1 -> Stage 0 (after WG0+WG1 drains ST_1!)
                                pipe_st.producer_acquire(m_st_prod)
                                for mm5_kv in _cutlass.range_constexpr(self.num_k_v):
                                    pipe_qdo.consumer_wait(m_qdo_cons)
                                    mm5_tCrV = m_tCrV[None, None, None, mm5_kv]
                                    mm5_tCrdOk = m_tCrQdOk[None, None, None, m_qdo_cons.index]
                                    if _cutlass.const_expr(mm5_kv == 0):
                                        _cute.gemm(
                                            tiled_mma_k_zero,
                                            m_tCt_dpt,
                                            mm5_tCrV[None, None, 0],
                                            mm5_tCrdOk[None, None, 0],
                                            m_tCt_dpt,
                                        )
                                        for mm5_kia in _cutlass.range_constexpr(1, m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                m_tCt_dpt,
                                                mm5_tCrV[None, None, mm5_kia],
                                                mm5_tCrdOk[None, None, mm5_kia],
                                                m_tCt_dpt,
                                            )
                                    else:
                                        for mm5_kib in _cutlass.range_constexpr(m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                m_tCt_dpt,
                                                mm5_tCrV[None, None, mm5_kib],
                                                mm5_tCrdOk[None, None, mm5_kib],
                                                m_tCt_dpt,
                                            )
                                    pipe_qdo.consumer_release(m_qdo_cons)
                                    m_qdo_cons.advance()
                                pipe_dpt.producer_commit(m_dpt_prod)
                                m_dpt_prod.advance()

                                # 6. dV_1 -> Stage 1
                                _mw_f5_pfull1(pt_full_u32, _cutlass.Uint32(1))
                                pipe_spt_done.producer_acquire(m_spt_prod)
                                for mm6_qv in _cutlass.range_constexpr(2):
                                    pipe_qdo.consumer_wait(m_qdo_cons)
                                    mm6_tCrP = m_tCrPT[None, None, None, mm6_qv]
                                    mm6_tCrdO = m_tCrQdOmn[None, None, None, m_qdo_cons.index]
                                    for mm6_ki in _cutlass.range_constexpr(m_num_kb):
                                        _cute.gemm(
                                            tiled_mma_mn_acc,
                                            m_tCt_dv,
                                            mm6_tCrP[None, None, mm6_ki],
                                            mm6_tCrdO[None, None, mm6_ki],
                                            m_tCt_dv,
                                        )
                                    pipe_qdo.consumer_release(m_qdo_cons)
                                    m_qdo_cons.advance()
                                pipe_spt_done.producer_commit(m_spt_prod)
                                m_spt_prod.advance()

                                # 7. dQ0 (cols 0..127) -> Stage 0 (wakes WG2!)
                                _mw_f5_dsfull(ds_full_u32, _cutlass.Uint32(mm_idx & _cutlass.Int32(1)))
                                pipe_ds_done.producer_acquire(m_ds_prod)
                                pipe_dpt.producer_acquire(m_dpt_prod)  # Stage 0 free from WG0+WG1 dPT_1!
                                for mm7_ks in _cutlass.range_constexpr(4):
                                    pipe_qdo.consumer_wait(m_qdo_cons)
                                    mm7_tCrdS = m_tCrdS[None, None, None, mm7_ks]
                                    mm7_tCrK = m_tCrKmn[None, None, None, m_qdo_cons.index]
                                    if _cutlass.const_expr(mm7_ks == 0):
                                        _cute.gemm(
                                            tiled_mma_dq_zero,
                                            m_tCt_dq,
                                            mm7_tCrdS[None, None, 0],
                                            mm7_tCrK[None, None, 0],
                                            m_tCt_dq,
                                        )
                                        for mm7_kia in _cutlass.range_constexpr(1, m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_dq_acc,
                                                m_tCt_dq,
                                                mm7_tCrdS[None, None, mm7_kia],
                                                mm7_tCrK[None, None, mm7_kia],
                                                m_tCt_dq,
                                            )
                                    else:
                                        for mm7_kib in _cutlass.range_constexpr(m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_dq_acc,
                                                m_tCt_dq,
                                                mm7_tCrdS[None, None, mm7_kib],
                                                mm7_tCrK[None, None, mm7_kib],
                                                m_tCt_dq,
                                            )
                                    pipe_qdo.consumer_release(m_qdo_cons)
                                    m_qdo_cons.advance()
                                pipe_dq.producer_commit(m_dq_prod)
                                m_dq_prod.advance()

                                # 8. dK0_1 -> Stage 2 (512c overlaps WG2 draining dQ0!)
                                _mw_f5_dstfull1(dst_full_u32, _cutlass.Uint32(1))
                                pipe_spt_done.producer_acquire(m_spt_prod)
                                for mm8_qk in _cutlass.range_constexpr(2):
                                    pipe_qdo.consumer_wait(m_qdo_cons)
                                    mm8_tCrD = m_tCrPT[None, None, None, mm8_qk]
                                    mm8_tCrQ = m_tCrQdOmn[None, None, None, m_qdo_cons.index]
                                    for mm8_ki in _cutlass.range_constexpr(m_num_kb):
                                        _cute.gemm(
                                            tiled_mma_mn_acc,
                                            m_tCt_dk0,
                                            mm8_tCrD[None, None, mm8_ki],
                                            mm8_tCrQ[None, None, mm8_ki],
                                            m_tCt_dk0,
                                        )
                                    pipe_qdo.consumer_release(m_qdo_cons)
                                    m_qdo_cons.advance()

                                # 9. dQ1 (cols 128..191) -> Stage 0 (frees sdS immediately, wakes WG2!)
                                pipe_dq.producer_acquire(m_dq_prod)
                                for mm9_ks in _cutlass.range_constexpr(4):
                                    pipe_qdo.consumer_wait(m_qdo_cons)
                                    mm9_tCrdS = m_tCrdS[None, None, None, mm9_ks]
                                    mm9_tCrK = m_tCrKmn[None, None, None, m_qdo_cons.index]
                                    if _cutlass.const_expr(mm9_ks == 0):
                                        _cute.gemm(
                                            tiled_mma_dq_zero,
                                            m_tCt_dq,
                                            mm9_tCrdS[None, None, 0],
                                            mm9_tCrK[None, None, 0],
                                            m_tCt_dq,
                                        )
                                        for mm9_kia in _cutlass.range_constexpr(1, m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_dq_acc,
                                                m_tCt_dq,
                                                mm9_tCrdS[None, None, mm9_kia],
                                                mm9_tCrK[None, None, mm9_kia],
                                                m_tCt_dq,
                                            )
                                    else:
                                        for mm9_kib in _cutlass.range_constexpr(m_num_kb):
                                            _cute.gemm(
                                                tiled_mma_dq_acc,
                                                m_tCt_dq,
                                                mm9_tCrdS[None, None, mm9_kib],
                                                mm9_tCrK[None, None, mm9_kib],
                                                m_tCt_dq,
                                            )
                                    pipe_qdo.consumer_release(m_qdo_cons)
                                    m_qdo_cons.advance()
                                pipe_ds_done.producer_commit(m_ds_prod)
                                m_ds_prod.advance()
                                pipe_dq.producer_commit(m_dq_prod)
                                m_dq_prod.advance()

                                # 10. dK1_1 -> Stage 3 (512c overlaps WG2 draining dQ1!)
                                for mm10_qk in _cutlass.range_constexpr(2):
                                    pipe_qdo.consumer_wait(m_qdo_cons)
                                    mm10_tCrD = m_tCrPT[None, None, None, mm10_qk]
                                    mm10_tCrQ = m_tCrQdOmn[None, None, None, m_qdo_cons.index]
                                    for mm10_ki in _cutlass.range_constexpr(m_num_kb):
                                        _cute.gemm(
                                            tiled_mma_mn_acc,
                                            m_tCt_dk1,
                                            mm10_tCrD[None, None, mm10_ki],
                                            mm10_tCrQ[None, None, mm10_ki],
                                            m_tCt_dk1,
                                        )
                                    pipe_qdo.consumer_release(m_qdo_cons)
                                    m_qdo_cons.advance()
                                pipe_spt_done.producer_commit(m_spt_prod)
                                m_spt_prod.advance()

                                # 11. Lookahead ST_0[next] -> Stage 0 (after WG2 drains dQ1 during dK1_1!)
                                if mm_idx + _cutlass.Int32(1) < total_pairs:
                                    pipe_dq.producer_acquire(m_dq_prod)
                                    for mm11_kk in _cutlass.range_constexpr(self.num_k_qk):
                                        pipe_qdo.consumer_wait(m_qdo_cons)
                                        mm11_tCrK = m_tCrK[None, None, None, mm11_kk]
                                        mm11_tCrQk = m_tCrQdOk[None, None, None, m_qdo_cons.index]
                                        if _cutlass.const_expr(mm11_kk == 0):
                                            _cute.gemm(
                                                tiled_mma_k_zero,
                                                m_tCt_st,
                                                mm11_tCrK[None, None, 0],
                                                mm11_tCrQk[None, None, 0],
                                                m_tCt_st,
                                            )
                                            for mm11_kia in _cutlass.range_constexpr(1, m_num_kb):
                                                _cute.gemm(
                                                    tiled_mma_k_acc,
                                                    m_tCt_st,
                                                    mm11_tCrK[None, None, mm11_kia],
                                                    mm11_tCrQk[None, None, mm11_kia],
                                                    m_tCt_st,
                                                )
                                        else:
                                            for mm11_kib in _cutlass.range_constexpr(m_num_kb):
                                                _cute.gemm(
                                                    tiled_mma_k_acc,
                                                    m_tCt_st,
                                                    mm11_tCrK[None, None, mm11_kib],
                                                    mm11_tCrQk[None, None, mm11_kib],
                                                    m_tCt_st,
                                                )
                                        pipe_qdo.consumer_release(m_qdo_cons)
                                        m_qdo_cons.advance()
                                    pipe_st.producer_commit(m_st_prod)
                                    m_st_prod.advance()

                        pipe_dk.producer_commit(m_dk_prod)
                        m_dk_prod.advance()
                        pipe_dv.producer_commit(m_dv_prod)
                        m_dv_prod.advance()

            elif warp_idx >= _cutlass.Int32(8):
                # ---- WG2 (80 regs): Dedicated dQ TMEM Drainer + 2-D Hardware TMA FP32 Reducer ----
                if _cutlass.const_expr(_REG_DEC is not None):
                    _REG_DEC(self.reg_wg_dq)

                if total_pairs > _cutlass.Int32(0):
                    w2_tidx = tidx - _cutlass.Int32(256)
                    w2_dq_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)

                    w2_tCt_dq_2d = tCt_acc_staged[None, None, None, self.stage_dq][(None, None), 0, 0]
                    w2_sub32 = _cute.local_tile(w2_tCt_dq_2d, (self.bn_cta, 32), (0, 0))
                    w2_atom_t2r = _cute.make_copy_atom(
                        _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x32, pack=_tcgen05.Pack.NONE),
                        _cutlass.Float32,
                    )
                    w2_tiled_t2r = _tcgen05.make_tmem_copy(w2_atom_t2r, w2_sub32)
                    w2_thr_t2r = w2_tiled_t2r.get_slice(w2_tidx)
                    w2_c_sub32 = _cute.make_identity_tensor((self.bn_cta, 32))
                    w2_tDc = w2_thr_t2r.partition_D(w2_c_sub32)
                    w2_row = w2_tDc[0][0]
                    w2_tDr = _cute.make_rmem_tensor(w2_tDc.shape, _cutlass.Float32)

                    w2_r64 = w2_row & _cutlass.Int32(63)
                    w2_sdQ_base = _cutlass.Uint32(sdQ.iterator.toint())
                    w2_sdQ_row0 = w2_sdQ_base + _cutlass.Uint32(w2_r64) * _cutlass.Uint32(128)
                    w2_sdQ_row1 = w2_sdQ_row0 + _cutlass.Uint32(8192)
                    w2_sdQ_sw = _cutlass.Uint32(w2_r64) & _cutlass.Uint32(7)

                    w2_sq_pad = _cutlass.Int32(self.seq_len_q_pad)
                    w2_sdQ_s0 = sdQ[None, None, 0]
                    w2_sdQ_s1 = sdQ[None, None, 1]
                    w2_sdQ_s0_grp = _cute.group_modes(w2_sdQ_s0, 0, 2)
                    w2_sdQ_s1_grp = _cute.group_modes(w2_sdQ_s1, 0, 2)

                    w2_n_ch0 = 4 if self.dk >= 128 else 2

                    for w2_idx in _cutlass.range(0, total_pairs):
                        if _cutlass.const_expr(self.gqa == 1):
                            w2_ps = w2_idx
                            w2_qh = g_base
                        else:
                            w2_gs = w2_idx // num_q_pairs
                            w2_ps = w2_idx - w2_gs * num_q_pairs
                            w2_qh = g_base + w2_gs
                        w2_wb = (w2_ps >> _cutlass.Int32(6)) << _cutlass.Int32(6)
                        w2_iw = w2_ps - w2_wb
                        w2_pr = _cutlass.Int32(0)
                        if num_q_pairs - w2_wb >= _cutlass.Int32(64):
                            w2_pr = w2_wb + ((w2_iw + k_stagger64) & _cutlass.Int32(63))
                        else:
                            w2_tr = w2_iw + k_stagger_tail
                            if w2_tr >= tail_len:
                                w2_tr = w2_tr - tail_len
                            w2_pr = w2_wb + w2_tr
                        w2_qp = q_pair_start + w2_pr
                        w2_q0 = (w2_qp << _cutlass.Int32(8)) + cta_rank * _cutlass.Int32(128)
                        w2_q1 = w2_q0 + _cutlass.Int32(64)
                        w2_bh = bz * _cutlass.Int32(self.num_heads) + w2_qh
                        w2_bh_row_base = w2_bh * w2_sq_pad

                        # Half 0: dQ cols 0..127 (or 0..63 for D=64) — 128-thr parallel sdQ + early pipe_dq release!
                        pipe_dq.consumer_wait(w2_dq_cons)
                        for w2_ch0 in _cutlass.range_constexpr(w2_n_ch0):
                            w2_tDt0 = w2_thr_t2r.partition_S(
                                _cute.local_tile(w2_tCt_dq_2d, (self.bn_cta, 32), (0, w2_ch0))
                            )
                            _cute.copy(w2_tiled_t2r, w2_tDt0, w2_tDr)
                            _cute.arch.fence_view_async_tmem_load()
                            if _cutlass.const_expr(w2_ch0 == w2_n_ch0 - 1):
                                pipe_dq.consumer_release(w2_dq_cons)
                                w2_dq_cons.advance()

                            if warp_idx == _cutlass.Int32(8):
                                _cute.arch.cp_async_bulk_wait_group(0, read=True)
                            wg2_bar.arrive_and_wait()

                            if w2_row < _cutlass.Int32(64):
                                for w2_v4a in _cutlass.range_constexpr(8):
                                    w2_sa0 = w2_sdQ_row0 + ((_cutlass.Uint32(w2_v4a) ^ w2_sdQ_sw) * _cutlass.Uint32(16))
                                    w2_b4a = w2_v4a * 4
                                    _st_shared_v4_f32(
                                        w2_sa0,
                                        w2_tDr[w2_b4a + 0],
                                        w2_tDr[w2_b4a + 1],
                                        w2_tDr[w2_b4a + 2],
                                        w2_tDr[w2_b4a + 3],
                                    )
                            else:
                                for w2_v4b in _cutlass.range_constexpr(8):
                                    w2_sa1 = w2_sdQ_row1 + ((_cutlass.Uint32(w2_v4b) ^ w2_sdQ_sw) * _cutlass.Uint32(16))
                                    w2_b4b = w2_v4b * 4
                                    _st_shared_v4_f32(
                                        w2_sa1,
                                        w2_tDr[w2_b4b + 0],
                                        w2_tDr[w2_b4b + 1],
                                        w2_tDr[w2_b4b + 2],
                                        w2_tDr[w2_b4b + 3],
                                    )
                            _cute.arch.fence_view_async_shared()
                            wg2_bar.arrive_and_wait()

                            if warp_idx == _cutlass.Int32(8):
                                if w2_q0 < w2_sq_pad:
                                    w2_g0_sh = _cute.domain_offset((w2_bh_row_base + w2_q0, 0), gdQ_tma)
                                    w2_g0_tl = _cute.local_tile(w2_g0_sh, (64, 32), (0, w2_ch0))
                                    w2_tCs0, w2_tCg0 = _cpasync.tma_partition(
                                        tma_dq_red,
                                        0,
                                        _cute.make_layout(1),
                                        w2_sdQ_s0_grp,
                                        _cute.group_modes(w2_g0_tl, 0, 2),
                                    )
                                    _cute.copy(tma_dq_red, w2_tCs0, w2_tCg0)
                                    if w2_q1 < w2_sq_pad:
                                        w2_g1_sh = _cute.domain_offset((w2_bh_row_base + w2_q1, 0), gdQ_tma)
                                        w2_g1_tl = _cute.local_tile(w2_g1_sh, (64, 32), (0, w2_ch0))
                                        w2_tCs1, w2_tCg1 = _cpasync.tma_partition(
                                            tma_dq_red,
                                            0,
                                            _cute.make_layout(1),
                                            w2_sdQ_s1_grp,
                                            _cute.group_modes(w2_g1_tl, 0, 2),
                                        )
                                        _cute.copy(tma_dq_red, w2_tCs1, w2_tCg1)
                                    _cute.arch.cp_async_bulk_commit_group()

                        # Half 1 (MLA DK=192 ONLY): dQ1 cols 128..191 (2 chunks: ch = 4, 5)
                        if _cutlass.const_expr(self.is_mla):
                            pipe_dq.consumer_wait(w2_dq_cons)
                            for w2_ch1 in _cutlass.range_constexpr(2):
                                w2_tDt1 = w2_thr_t2r.partition_S(
                                    _cute.local_tile(w2_tCt_dq_2d, (self.bn_cta, 32), (0, w2_ch1))
                                )
                                _cute.copy(w2_tiled_t2r, w2_tDt1, w2_tDr)
                                _cute.arch.fence_view_async_tmem_load()
                                if _cutlass.const_expr(w2_ch1 == 1):
                                    pipe_dq.consumer_release(w2_dq_cons)
                                    w2_dq_cons.advance()

                                if warp_idx == _cutlass.Int32(8):
                                    _cute.arch.cp_async_bulk_wait_group(0, read=True)
                                wg2_bar.arrive_and_wait()

                                if w2_row < _cutlass.Int32(64):
                                    for w2_v4c in _cutlass.range_constexpr(8):
                                        w2_sa2 = w2_sdQ_row0 + (
                                            (_cutlass.Uint32(w2_v4c) ^ w2_sdQ_sw) * _cutlass.Uint32(16)
                                        )
                                        w2_b4c = w2_v4c * 4
                                        _st_shared_v4_f32(
                                            w2_sa2,
                                            w2_tDr[w2_b4c + 0],
                                            w2_tDr[w2_b4c + 1],
                                            w2_tDr[w2_b4c + 2],
                                            w2_tDr[w2_b4c + 3],
                                        )
                                else:
                                    for w2_v4d in _cutlass.range_constexpr(8):
                                        w2_sa3 = w2_sdQ_row1 + (
                                            (_cutlass.Uint32(w2_v4d) ^ w2_sdQ_sw) * _cutlass.Uint32(16)
                                        )
                                        w2_b4d = w2_v4d * 4
                                        _st_shared_v4_f32(
                                            w2_sa3,
                                            w2_tDr[w2_b4d + 0],
                                            w2_tDr[w2_b4d + 1],
                                            w2_tDr[w2_b4d + 2],
                                            w2_tDr[w2_b4d + 3],
                                        )
                                _cute.arch.fence_view_async_shared()
                                wg2_bar.arrive_and_wait()

                                if warp_idx == _cutlass.Int32(8):
                                    if w2_q0 < w2_sq_pad:
                                        w2_g2_sh = _cute.domain_offset((w2_bh_row_base + w2_q0, 0), gdQ_tma)
                                        w2_g2_tl = _cute.local_tile(w2_g2_sh, (64, 32), (0, 4 + w2_ch1))
                                        w2_tCs2, w2_tCg2 = _cpasync.tma_partition(
                                            tma_dq_red,
                                            0,
                                            _cute.make_layout(1),
                                            w2_sdQ_s0_grp,
                                            _cute.group_modes(w2_g2_tl, 0, 2),
                                        )
                                        _cute.copy(tma_dq_red, w2_tCs2, w2_tCg2)
                                        if w2_q1 < w2_sq_pad:
                                            w2_g3_sh = _cute.domain_offset((w2_bh_row_base + w2_q1, 0), gdQ_tma)
                                            w2_g3_tl = _cute.local_tile(w2_g3_sh, (64, 32), (0, 4 + w2_ch1))
                                            w2_tCs3, w2_tCg3 = _cpasync.tma_partition(
                                                tma_dq_red,
                                                0,
                                                _cute.make_layout(1),
                                                w2_sdQ_s1_grp,
                                                _cute.group_modes(w2_g3_tl, 0, 2),
                                            )
                                            _cute.copy(tma_dq_red, w2_tCs3, w2_tCg3)
                                        _cute.arch.cp_async_bulk_commit_group()

                    if warp_idx == _cutlass.Int32(8):
                        _cute.arch.cp_async_bulk_wait_group(0, read=True)
                    wg2_bar.arrive_and_wait()

            else:
                # ---- WG0 (184 regs, cols 0..63) & WG1 (184 regs, cols 64..127): SINGLE tDr[64] (~109 live regs!) ----
                if _cutlass.const_expr(_REG_INC is not None):
                    _REG_INC(self.reg_wg_comp)

                f_half_id = warp_idx >> _cutlass.Int32(2)
                f_tidx_wg = tidx - (f_half_id << _cutlass.Int32(7))
                f_st_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                f_dpt_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                f_dk_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                f_dv_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                f_spt_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                f_ds_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)

                f_tCt_sample = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                f_sub64 = _cute.local_tile(f_tCt_sample, (self.bn_cta, 64), (0, 0))
                f_atom_t2r = _cute.make_copy_atom(
                    _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x32, pack=_tcgen05.Pack.NONE),
                    _cutlass.Float32,
                )
                f_tiled_t2r = _tcgen05.make_tmem_copy(f_atom_t2r, f_sub64)
                f_thr_t2r = f_tiled_t2r.get_slice(f_tidx_wg)
                f_c_sub64 = _cute.make_identity_tensor((self.bn_cta, 64))
                f_tDc = f_thr_t2r.partition_D(f_c_sub64)
                f_row_loc = f_tDc[0][0]
                # SINGLE 64-element FP32 register buffer -> halves peak register pressure (~109 regs << 184)!
                f_tDr = _cute.make_rmem_tensor(f_tDc.shape, _cutlass.Float32)

                f_sPT_base = _cutlass.Uint32(sPT.iterator.toint())
                f_sPT_row = (
                    f_sPT_base
                    + _cutlass.Uint32(f_half_id) * _cutlass.Uint32(16384)
                    + _cutlass.Uint32(f_row_loc) * _cutlass.Uint32(128)
                )
                f_sPT_sw = (f_sPT_row >> _cutlass.Uint32(7)) & _cutlass.Uint32(7)

                # B300-proven MAJOR_MODE.MN SW128 address for sdS (local and cluster-peer!)
                f_sdS_base = _cutlass.Uint32(sdS.iterator.toint())
                f_peer_rank = _cutlass.Uint32(_cutlass.Int32(1) - cta_rank)
                f_k_slice = f_row_loc >> _cutlass.Int32(6)
                f_k_in64 = f_row_loc & _cutlass.Int32(63)
                f_sdS_off = (
                    _cutlass.Uint32(cta_rank * _cutlass.Int32(2) + f_k_slice) * _cutlass.Uint32(16384)
                    + _cutlass.Uint32(f_half_id) * _cutlass.Uint32(8192)
                    + _cutlass.Uint32(f_k_in64) * _cutlass.Uint32(128)
                )
                f_sdS_local_row = f_sdS_base + f_sdS_off
                f_sdS_peer_row = _mapa_shared_cluster(f_sdS_local_row, f_peer_rank)
                f_sdS_sw = (f_sdS_local_row >> _cutlass.Uint32(7)) & _cutlass.Uint32(7)

                f_my_k = my_k_base + f_row_loc
                f_scale_l2 = _cutlass.Float32(self.scale_log2e)
                f_log2e = _cutlass.Float32(_LOG2E)
                f_seq_q = _cutlass.Int32(self.seq_len_q)
                f_seq_k = _cutlass.Int32(self.seq_len_k)
                f_col_half_off = f_half_id * _cutlass.Int32(64)

                f_tCt_st_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                f_tCt_dpt_2d = tCt_acc_staged[None, None, None, self.stage_dpt][(None, None), 0, 0]

                for f_idx in _cutlass.range(0, total_pairs):
                    if _cutlass.const_expr(self.gqa == 1):
                        f_ps = f_idx
                        f_qh = g_base
                    else:
                        f_gs = f_idx // num_q_pairs
                        f_ps = f_idx - f_gs * num_q_pairs
                        f_qh = g_base + f_gs
                    f_wb = (f_ps >> _cutlass.Int32(6)) << _cutlass.Int32(6)
                    f_iw = f_ps - f_wb
                    f_pr = _cutlass.Int32(0)
                    if num_q_pairs - f_wb >= _cutlass.Int32(64):
                        f_pr = f_wb + ((f_iw + k_stagger64) & _cutlass.Int32(63))
                    else:
                        f_tr = f_iw + k_stagger_tail
                        if f_tr >= tail_len:
                            f_tr = f_tr - tail_len
                        f_pr = f_wb + f_tr
                    f_qp = q_pair_start + f_pr
                    f_q_base0 = f_qp << _cutlass.Int32(8)
                    f_q_base1 = f_q_base0 + _cutlass.Int32(128)
                    f_bh = bz * _cutlass.Int32(self.num_heads) + f_qh

                    # ================================================================
                    # Q_half = 0 (q_base0 .. q_base0 + 127)
                    # ================================================================
                    if f_tidx_wg < _cutlass.Int32(64):
                        f_qi0 = f_q_base0 + f_col_half_off + f_tidx_wg
                        f_nl0 = _cutlass.Float32(-1.0e30)
                        if f_qi0 < f_seq_q:
                            f_lr0 = mL[f_bh, f_qi0]
                            if f_lr0 > _cutlass.Float32(-1.0e30):
                                if _cutlass.const_expr(self.lse_is_log2):
                                    f_nl0 = _cutlass.Float32(0.0) - f_lr0
                                else:
                                    f_nl0 = _cutlass.Float32(0.0) - f_lr0 * f_log2e
                        sL[f_col_half_off + f_tidx_wg] = f_nl0
                    else:
                        f_di0 = f_tidx_wg - _cutlass.Int32(64)
                        f_qi0d = f_q_base0 + f_col_half_off + f_di0
                        f_dv0 = _cutlass.Float32(0.0)
                        if f_qi0d < f_seq_q:
                            f_dv0 = mD[f_bh, f_qi0d]
                        sD[f_col_half_off + f_di0] = f_dv0
                    if f_half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()

                    # 1. Drain ST_0 & IMMEDIATELY release pipe_st!
                    pipe_st.consumer_wait(f_st_cons)
                    f_tDt_st0 = f_thr_t2r.partition_S(_cute.local_tile(f_tCt_st_2d, (self.bn_cta, 64), (0, f_half_id)))
                    _cute.copy(f_tiled_t2r, f_tDt_st0, f_tDr)
                    _cute.arch.fence_view_async_tmem_load()
                    pipe_st.consumer_release(f_st_cons)
                    f_st_cons.advance()

                    # 2. Compute P_0 = exp2(ST_0 * scale_l2 + sL) with plain PTXAS-pipelined _exp2_f32
                    f_mask0 = _cutlass.Int32(0)
                    if (f_q_base0 + _cutlass.Int32(128) > f_seq_q) | (my_k_base + _cutlass.Int32(128) > f_seq_k):
                        f_mask0 = _cutlass.Int32(1)
                    if _cutlass.const_expr(self.causal):
                        if my_k_base + _cutlass.Int32(127) > f_q_base0 + _cutlass.Int32(self.causal_offset):
                            f_mask0 = _cutlass.Int32(1)

                    if f_mask0 == _cutlass.Int32(0):
                        for f_i0g in _cutlass.range_constexpr(8):
                            f_b0 = f_i0g * 8
                            f_tDr[f_b0 + 0] = _exp2_f32(
                                f_tDr[f_b0 + 0] * f_scale_l2 + sL[f_col_half_off + _cutlass.Int32(f_b0 + 0)]
                            )
                            f_tDr[f_b0 + 1] = _exp2_f32(
                                f_tDr[f_b0 + 1] * f_scale_l2 + sL[f_col_half_off + _cutlass.Int32(f_b0 + 1)]
                            )
                            f_tDr[f_b0 + 2] = _exp2_f32(
                                f_tDr[f_b0 + 2] * f_scale_l2 + sL[f_col_half_off + _cutlass.Int32(f_b0 + 2)]
                            )
                            f_tDr[f_b0 + 3] = _exp2_f32(
                                f_tDr[f_b0 + 3] * f_scale_l2 + sL[f_col_half_off + _cutlass.Int32(f_b0 + 3)]
                            )
                            f_tDr[f_b0 + 4] = _exp2_f32(
                                f_tDr[f_b0 + 4] * f_scale_l2 + sL[f_col_half_off + _cutlass.Int32(f_b0 + 4)]
                            )
                            f_tDr[f_b0 + 5] = _exp2_f32(
                                f_tDr[f_b0 + 5] * f_scale_l2 + sL[f_col_half_off + _cutlass.Int32(f_b0 + 5)]
                            )
                            f_tDr[f_b0 + 6] = _exp2_f32(
                                f_tDr[f_b0 + 6] * f_scale_l2 + sL[f_col_half_off + _cutlass.Int32(f_b0 + 6)]
                            )
                            f_tDr[f_b0 + 7] = _exp2_f32(
                                f_tDr[f_b0 + 7] * f_scale_l2 + sL[f_col_half_off + _cutlass.Int32(f_b0 + 7)]
                            )
                    else:
                        f_kv0 = f_my_k < f_seq_k
                        f_c0 = f_q_base0 + f_col_half_off
                        for f_i0mg in _cutlass.range_constexpr(8):
                            for f_i0mo in _cutlass.range_constexpr(8):
                                f_i0m = f_i0mg * 8 + f_i0mo
                                f_qm0 = f_c0 + _cutlass.Int32(f_i0m)
                                f_v0 = f_kv0 & (f_qm0 < f_seq_q)
                                if _cutlass.const_expr(self.causal):
                                    f_v0 = f_v0 & (f_my_k <= f_qm0 + _cutlass.Int32(self.causal_offset))
                                f_p0 = _cutlass.Float32(0.0)
                                if f_v0:
                                    f_p0 = _exp2_f32(
                                        f_tDr[f_i0m] * f_scale_l2 + sL[f_col_half_off + _cutlass.Int32(f_i0m)]
                                    )
                                f_tDr[f_i0m] = f_p0

                    # 3. Wait prev dK_1 done with sPT -> write P_0 -> sPT -> wake dV_0!
                    if f_idx >= _cutlass.Int32(1):
                        pipe_spt_done.consumer_wait(f_spt_cons)
                        pipe_spt_done.consumer_release(f_spt_cons)
                        f_spt_cons.advance()
                    for f_c8_p0 in _cutlass.range_constexpr(8):
                        f_ap0 = f_sPT_row + ((_cutlass.Uint32(f_c8_p0) ^ f_sPT_sw) * _cutlass.Uint32(16))
                        f_bp0 = f_c8_p0 * 8
                        _cvt8_none_sts128(
                            f_ap0,
                            f_tDr[f_bp0 + 0],
                            f_tDr[f_bp0 + 1],
                            f_tDr[f_bp0 + 2],
                            f_tDr[f_bp0 + 3],
                            f_tDr[f_bp0 + 4],
                            f_tDr[f_bp0 + 5],
                            f_tDr[f_bp0 + 6],
                            f_tDr[f_bp0 + 7],
                        )
                    _cute.arch.fence_view_async_shared()
                    if f_half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()
                    if f_tidx_wg == _cutlass.Int32(0):
                        if is_leader_cta:
                            _mbar_arrive_local_release_cta(pt_full_u32)
                        else:
                            _mbar_arrive_cta0_release(pt_full_u32)

                    # 4. Drain dPT_0 into SAME f_tDr[64] & release pipe_dpt IMMEDIATELY (overlaps dV_0!)
                    pipe_dpt.consumer_wait(f_dpt_cons)
                    f_tDt_dp0 = f_thr_t2r.partition_S(_cute.local_tile(f_tCt_dpt_2d, (self.bn_cta, 64), (0, f_half_id)))
                    _cute.copy(f_tiled_t2r, f_tDt_dp0, f_tDr)
                    _cute.arch.fence_view_async_tmem_load()
                    pipe_dpt.consumer_release(f_dpt_cons)
                    f_dpt_cons.advance()

                    for f_j0g in _cutlass.range_constexpr(8):
                        f_jb0 = f_j0g * 8
                        f_tDr[f_jb0 + 0] = f_tDr[f_jb0 + 0] - sD[f_col_half_off + _cutlass.Int32(f_jb0 + 0)]
                        f_tDr[f_jb0 + 1] = f_tDr[f_jb0 + 1] - sD[f_col_half_off + _cutlass.Int32(f_jb0 + 1)]
                        f_tDr[f_jb0 + 2] = f_tDr[f_jb0 + 2] - sD[f_col_half_off + _cutlass.Int32(f_jb0 + 2)]
                        f_tDr[f_jb0 + 3] = f_tDr[f_jb0 + 3] - sD[f_col_half_off + _cutlass.Int32(f_jb0 + 3)]
                        f_tDr[f_jb0 + 4] = f_tDr[f_jb0 + 4] - sD[f_col_half_off + _cutlass.Int32(f_jb0 + 4)]
                        f_tDr[f_jb0 + 5] = f_tDr[f_jb0 + 5] - sD[f_col_half_off + _cutlass.Int32(f_jb0 + 5)]
                        f_tDr[f_jb0 + 6] = f_tDr[f_jb0 + 6] - sD[f_col_half_off + _cutlass.Int32(f_jb0 + 6)]
                        f_tDr[f_jb0 + 7] = f_tDr[f_jb0 + 7] - sD[f_col_half_off + _cutlass.Int32(f_jb0 + 7)]

                    # 5. Wait prev dQ MMA done reading sdS (NEVER waits WG2!), write dS_0 -> CTA 0 sdS!
                    if f_idx >= _cutlass.Int32(1):
                        pipe_ds_done.consumer_wait(f_ds_cons)
                        pipe_ds_done.consumer_release(f_ds_cons)
                        f_ds_cons.advance()

                    if is_leader_cta:
                        for f_c8_s0l in _cutlass.range_constexpr(8):
                            f_ap0l = f_sPT_row + ((_cutlass.Uint32(f_c8_s0l) ^ f_sPT_sw) * _cutlass.Uint32(16))
                            f_as0l = f_sdS_local_row + ((_cutlass.Uint32(f_c8_s0l) ^ f_sdS_sw) * _cutlass.Uint32(16))
                            f_bs0l = f_c8_s0l * 8
                            _ds8_bf16_from_spt_diff_sts128(
                                f_ap0l,
                                f_as0l,
                                f_tDr[f_bs0l + 0],
                                f_tDr[f_bs0l + 1],
                                f_tDr[f_bs0l + 2],
                                f_tDr[f_bs0l + 3],
                                f_tDr[f_bs0l + 4],
                                f_tDr[f_bs0l + 5],
                                f_tDr[f_bs0l + 6],
                                f_tDr[f_bs0l + 7],
                            )
                    else:
                        for f_c8_s0p in _cutlass.range_constexpr(8):
                            f_ap0p = f_sPT_row + ((_cutlass.Uint32(f_c8_s0p) ^ f_sPT_sw) * _cutlass.Uint32(16))
                            f_as0p = f_sdS_peer_row + ((_cutlass.Uint32(f_c8_s0p) ^ f_sdS_sw) * _cutlass.Uint32(16))
                            f_bs0p = f_c8_s0p * 8
                            _ds8_bf16_from_spt_diff_sts128_cluster(
                                f_ap0p,
                                f_as0p,
                                f_tDr[f_bs0p + 0],
                                f_tDr[f_bs0p + 1],
                                f_tDr[f_bs0p + 2],
                                f_tDr[f_bs0p + 3],
                                f_tDr[f_bs0p + 4],
                                f_tDr[f_bs0p + 5],
                                f_tDr[f_bs0p + 6],
                                f_tDr[f_bs0p + 7],
                            )

                    # 6. Wait dV_0 done with sPT -> overwrite sPT in-place (P_0 -> dST_0) -> wake dK_0!
                    pipe_spt_done.consumer_wait(f_spt_cons)
                    pipe_spt_done.consumer_release(f_spt_cons)
                    f_spt_cons.advance()
                    for f_c8_d0 in _cutlass.range_constexpr(8):
                        f_ad0 = f_sPT_row + ((_cutlass.Uint32(f_c8_d0) ^ f_sPT_sw) * _cutlass.Uint32(16))
                        f_bd0 = f_c8_d0 * 8
                        _ds8_bf16_from_spt_diff_sts128(
                            f_ad0,
                            f_ad0,
                            f_tDr[f_bd0 + 0],
                            f_tDr[f_bd0 + 1],
                            f_tDr[f_bd0 + 2],
                            f_tDr[f_bd0 + 3],
                            f_tDr[f_bd0 + 4],
                            f_tDr[f_bd0 + 5],
                            f_tDr[f_bd0 + 6],
                            f_tDr[f_bd0 + 7],
                        )
                    _cute.arch.fence_view_async_shared()
                    if f_half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()
                    if f_tidx_wg == _cutlass.Int32(0):
                        if is_leader_cta:
                            _mbar_arrive_local_release_cta(dst_full_u32)
                        else:
                            _mbar_arrive_cta0_release(dst_full_u32)

                    # ================================================================
                    # Q_half = 1 (q_base1 .. q_base1 + 127)
                    # ================================================================
                    if f_tidx_wg < _cutlass.Int32(64):
                        f_qi1 = f_q_base1 + f_col_half_off + f_tidx_wg
                        f_nl1 = _cutlass.Float32(-1.0e30)
                        if f_qi1 < f_seq_q:
                            f_lr1 = mL[f_bh, f_qi1]
                            if f_lr1 > _cutlass.Float32(-1.0e30):
                                if _cutlass.const_expr(self.lse_is_log2):
                                    f_nl1 = _cutlass.Float32(0.0) - f_lr1
                                else:
                                    f_nl1 = _cutlass.Float32(0.0) - f_lr1 * f_log2e
                        sL[f_col_half_off + f_tidx_wg] = f_nl1
                    else:
                        f_di1 = f_tidx_wg - _cutlass.Int32(64)
                        f_qi1d = f_q_base1 + f_col_half_off + f_di1
                        f_dv1 = _cutlass.Float32(0.0)
                        if f_qi1d < f_seq_q:
                            f_dv1 = mD[f_bh, f_qi1d]
                        sD[f_col_half_off + f_di1] = f_dv1
                    if f_half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()

                    # 7. Drain ST_1 & release pipe_st IMMEDIATELY!
                    pipe_st.consumer_wait(f_st_cons)
                    f_tDt_st1 = f_thr_t2r.partition_S(_cute.local_tile(f_tCt_st_2d, (self.bn_cta, 64), (0, f_half_id)))
                    _cute.copy(f_tiled_t2r, f_tDt_st1, f_tDr)
                    _cute.arch.fence_view_async_tmem_load()
                    pipe_st.consumer_release(f_st_cons)
                    f_st_cons.advance()

                    # 8. Compute P_1 = exp2(ST_1 * scale_l2 + sL) (overlaps dK_0!)
                    f_mask1 = _cutlass.Int32(0)
                    if (f_q_base1 + _cutlass.Int32(128) > f_seq_q) | (my_k_base + _cutlass.Int32(128) > f_seq_k):
                        f_mask1 = _cutlass.Int32(1)
                    if _cutlass.const_expr(self.causal):
                        if my_k_base + _cutlass.Int32(127) > f_q_base1 + _cutlass.Int32(self.causal_offset):
                            f_mask1 = _cutlass.Int32(1)

                    if f_mask1 == _cutlass.Int32(0):
                        for f_i1g in _cutlass.range_constexpr(8):
                            f_b1 = f_i1g * 8
                            f_tDr[f_b1 + 0] = _exp2_f32(
                                f_tDr[f_b1 + 0] * f_scale_l2 + sL[f_col_half_off + _cutlass.Int32(f_b1 + 0)]
                            )
                            f_tDr[f_b1 + 1] = _exp2_f32(
                                f_tDr[f_b1 + 1] * f_scale_l2 + sL[f_col_half_off + _cutlass.Int32(f_b1 + 1)]
                            )
                            f_tDr[f_b1 + 2] = _exp2_f32(
                                f_tDr[f_b1 + 2] * f_scale_l2 + sL[f_col_half_off + _cutlass.Int32(f_b1 + 2)]
                            )
                            f_tDr[f_b1 + 3] = _exp2_f32(
                                f_tDr[f_b1 + 3] * f_scale_l2 + sL[f_col_half_off + _cutlass.Int32(f_b1 + 3)]
                            )
                            f_tDr[f_b1 + 4] = _exp2_f32(
                                f_tDr[f_b1 + 4] * f_scale_l2 + sL[f_col_half_off + _cutlass.Int32(f_b1 + 4)]
                            )
                            f_tDr[f_b1 + 5] = _exp2_f32(
                                f_tDr[f_b1 + 5] * f_scale_l2 + sL[f_col_half_off + _cutlass.Int32(f_b1 + 5)]
                            )
                            f_tDr[f_b1 + 6] = _exp2_f32(
                                f_tDr[f_b1 + 6] * f_scale_l2 + sL[f_col_half_off + _cutlass.Int32(f_b1 + 6)]
                            )
                            f_tDr[f_b1 + 7] = _exp2_f32(
                                f_tDr[f_b1 + 7] * f_scale_l2 + sL[f_col_half_off + _cutlass.Int32(f_b1 + 7)]
                            )
                    else:
                        f_kv1 = f_my_k < f_seq_k
                        f_c1 = f_q_base1 + f_col_half_off
                        for f_i1mg in _cutlass.range_constexpr(8):
                            for f_i1mo in _cutlass.range_constexpr(8):
                                f_i1m = f_i1mg * 8 + f_i1mo
                                f_qm1 = f_c1 + _cutlass.Int32(f_i1m)
                                f_v1 = f_kv1 & (f_qm1 < f_seq_q)
                                if _cutlass.const_expr(self.causal):
                                    f_v1 = f_v1 & (f_my_k <= f_qm1 + _cutlass.Int32(self.causal_offset))
                                f_p1 = _cutlass.Float32(0.0)
                                if f_v1:
                                    f_p1 = _exp2_f32(
                                        f_tDr[f_i1m] * f_scale_l2 + sL[f_col_half_off + _cutlass.Int32(f_i1m)]
                                    )
                                f_tDr[f_i1m] = f_p1

                    # 9. Wait dK_0 done with sPT -> write P_1 -> sPT -> wake dV_1!
                    pipe_spt_done.consumer_wait(f_spt_cons)
                    pipe_spt_done.consumer_release(f_spt_cons)
                    f_spt_cons.advance()
                    for f_c8_p1 in _cutlass.range_constexpr(8):
                        f_ap1 = f_sPT_row + ((_cutlass.Uint32(f_c8_p1) ^ f_sPT_sw) * _cutlass.Uint32(16))
                        f_bp1 = f_c8_p1 * 8
                        _cvt8_none_sts128(
                            f_ap1,
                            f_tDr[f_bp1 + 0],
                            f_tDr[f_bp1 + 1],
                            f_tDr[f_bp1 + 2],
                            f_tDr[f_bp1 + 3],
                            f_tDr[f_bp1 + 4],
                            f_tDr[f_bp1 + 5],
                            f_tDr[f_bp1 + 6],
                            f_tDr[f_bp1 + 7],
                        )
                    _cute.arch.fence_view_async_shared()
                    if f_half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()
                    if f_tidx_wg == _cutlass.Int32(0):
                        if is_leader_cta:
                            _mbar_arrive_local_release_cta(pt_full_u32)
                        else:
                            _mbar_arrive_cta0_release(pt_full_u32)

                    # 10. Drain dPT_1 into SAME f_tDr[64] & release pipe_dpt IMMEDIATELY (overlaps dV_1!)
                    pipe_dpt.consumer_wait(f_dpt_cons)
                    f_tDt_dp1 = f_thr_t2r.partition_S(_cute.local_tile(f_tCt_dpt_2d, (self.bn_cta, 64), (0, f_half_id)))
                    _cute.copy(f_tiled_t2r, f_tDt_dp1, f_tDr)
                    _cute.arch.fence_view_async_tmem_load()
                    pipe_dpt.consumer_release(f_dpt_cons)
                    f_dpt_cons.advance()

                    for f_j1g in _cutlass.range_constexpr(8):
                        f_jb1 = f_j1g * 8
                        f_tDr[f_jb1 + 0] = f_tDr[f_jb1 + 0] - sD[f_col_half_off + _cutlass.Int32(f_jb1 + 0)]
                        f_tDr[f_jb1 + 1] = f_tDr[f_jb1 + 1] - sD[f_col_half_off + _cutlass.Int32(f_jb1 + 1)]
                        f_tDr[f_jb1 + 2] = f_tDr[f_jb1 + 2] - sD[f_col_half_off + _cutlass.Int32(f_jb1 + 2)]
                        f_tDr[f_jb1 + 3] = f_tDr[f_jb1 + 3] - sD[f_col_half_off + _cutlass.Int32(f_jb1 + 3)]
                        f_tDr[f_jb1 + 4] = f_tDr[f_jb1 + 4] - sD[f_col_half_off + _cutlass.Int32(f_jb1 + 4)]
                        f_tDr[f_jb1 + 5] = f_tDr[f_jb1 + 5] - sD[f_col_half_off + _cutlass.Int32(f_jb1 + 5)]
                        f_tDr[f_jb1 + 6] = f_tDr[f_jb1 + 6] - sD[f_col_half_off + _cutlass.Int32(f_jb1 + 6)]
                        f_tDr[f_jb1 + 7] = f_tDr[f_jb1 + 7] - sD[f_col_half_off + _cutlass.Int32(f_jb1 + 7)]

                    # 11. Write dS_1 -> CTA 1 sdS (peer on CTA 0, local on CTA 1) -> wake 2-CTA dQ MMA!
                    if is_leader_cta:
                        for f_c8_s1p in _cutlass.range_constexpr(8):
                            f_ap1p = f_sPT_row + ((_cutlass.Uint32(f_c8_s1p) ^ f_sPT_sw) * _cutlass.Uint32(16))
                            f_as1p = f_sdS_peer_row + ((_cutlass.Uint32(f_c8_s1p) ^ f_sdS_sw) * _cutlass.Uint32(16))
                            f_bs1p = f_c8_s1p * 8
                            _ds8_bf16_from_spt_diff_sts128_cluster(
                                f_ap1p,
                                f_as1p,
                                f_tDr[f_bs1p + 0],
                                f_tDr[f_bs1p + 1],
                                f_tDr[f_bs1p + 2],
                                f_tDr[f_bs1p + 3],
                                f_tDr[f_bs1p + 4],
                                f_tDr[f_bs1p + 5],
                                f_tDr[f_bs1p + 6],
                                f_tDr[f_bs1p + 7],
                            )
                    else:
                        for f_c8_s1l in _cutlass.range_constexpr(8):
                            f_ap1l = f_sPT_row + ((_cutlass.Uint32(f_c8_s1l) ^ f_sPT_sw) * _cutlass.Uint32(16))
                            f_as1l = f_sdS_local_row + ((_cutlass.Uint32(f_c8_s1l) ^ f_sdS_sw) * _cutlass.Uint32(16))
                            f_bs1l = f_c8_s1l * 8
                            _ds8_bf16_from_spt_diff_sts128(
                                f_ap1l,
                                f_as1l,
                                f_tDr[f_bs1l + 0],
                                f_tDr[f_bs1l + 1],
                                f_tDr[f_bs1l + 2],
                                f_tDr[f_bs1l + 3],
                                f_tDr[f_bs1l + 4],
                                f_tDr[f_bs1l + 5],
                                f_tDr[f_bs1l + 6],
                                f_tDr[f_bs1l + 7],
                            )
                    _fence_proxy_async_cluster()
                    if f_half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()
                    if f_tidx_wg == _cutlass.Int32(0):
                        if is_leader_cta:
                            _mbar_arrive_local_release_cluster(ds_full_u32)
                        else:
                            _mbar_arrive_cta0_release(ds_full_u32)

                    # 12. Wait dV_1 done with sPT -> overwrite sPT in-place (P_1 -> dST_1) -> wake dK_1!
                    pipe_spt_done.consumer_wait(f_spt_cons)
                    pipe_spt_done.consumer_release(f_spt_cons)
                    f_spt_cons.advance()
                    for f_c8_d1 in _cutlass.range_constexpr(8):
                        f_ad1 = f_sPT_row + ((_cutlass.Uint32(f_c8_d1) ^ f_sPT_sw) * _cutlass.Uint32(16))
                        f_bd1 = f_c8_d1 * 8
                        _ds8_bf16_from_spt_diff_sts128(
                            f_ad1,
                            f_ad1,
                            f_tDr[f_bd1 + 0],
                            f_tDr[f_bd1 + 1],
                            f_tDr[f_bd1 + 2],
                            f_tDr[f_bd1 + 3],
                            f_tDr[f_bd1 + 4],
                            f_tDr[f_bd1 + 5],
                            f_tDr[f_bd1 + 6],
                            f_tDr[f_bd1 + 7],
                        )
                    _cute.arch.fence_view_async_shared()
                    if f_half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()
                    if f_tidx_wg == _cutlass.Int32(0):
                        if is_leader_cta:
                            _mbar_arrive_local_release_cta(dst_full_u32)
                        else:
                            _mbar_arrive_cta0_release(dst_full_u32)

                # ---- Epilogue: Zero-Atomic Coalesced 128-bit BF16 Store for dK & dV ----
                e_r_local = f_tidx_wg >> _cutlass.Int32(3)
                e_c8_vec = f_tidx_wg & _cutlass.Int32(7)
                e_c8_u32 = _cutlass.Uint32(e_c8_vec)
                e_c8_col = e_c8_vec * _cutlass.Int32(8)
                e_scale_f = _cutlass.Float32(self.scale_f)

                e_mdK_base = _cutlass.Int64(mdK.iterator.toint())
                e_mdV_base = _cutlass.Int64(mdV.iterator.toint())
                e_dk_i64 = _cutlass.Int64(self.dk)
                e_dv_i64 = _cutlass.Int64(self.dv)
                e_hkv_i64 = _cutlass.Int64(self.num_kv_heads)
                e_sk_i64 = _cutlass.Int64(self.seq_len_k)
                e_bz_sk = _cutlass.Int64(bz) * e_sk_i64
                e_kvh_i64 = _cutlass.Int64(kv_head)
                e_kvbh_sk = _cutlass.Int64(kv_bh) * e_sk_i64

                if total_pairs == _cutlass.Int32(0):
                    # Causal empty KV tile (e.g. cross-len Sk > Sq): write exact zero dK & dV!
                    if (f_half_id == _cutlass.Int32(0)) | _cutlass.const_expr(self.dk > 64):
                        e_col_kz = _cutlass.Int64(f_col_half_off + e_c8_col)
                        for e_rb_kz in _cutlass.range_constexpr(8):
                            e_rkz = _cutlass.Int32(e_rb_kz * 16) + e_r_local
                            e_gkz = my_k_base + e_rkz
                            if e_gkz < f_seq_k:
                                if _cutlass.const_expr(self.is_bshd):
                                    e_okz = ((e_bz_sk + _cutlass.Int64(e_gkz)) * e_hkv_i64 + e_kvh_i64) * e_dk_i64
                                else:
                                    e_okz = (e_kvbh_sk + _cutlass.Int64(e_gkz)) * e_dk_i64
                                _stg128_zero(e_mdK_base + (e_okz + e_col_kz) * _cutlass.Int64(2))
                    if _cutlass.const_expr(self.is_mla):
                        if f_half_id == _cutlass.Int32(0):
                            e_col_k1z = _cutlass.Int64(128) + _cutlass.Int64(e_c8_col)
                            for e_rb_k1z in _cutlass.range_constexpr(8):
                                e_rk1z = _cutlass.Int32(e_rb_k1z * 16) + e_r_local
                                e_gk1z = my_k_base + e_rk1z
                                if e_gk1z < f_seq_k:
                                    if _cutlass.const_expr(self.is_bshd):
                                        e_ok1z = ((e_bz_sk + _cutlass.Int64(e_gk1z)) * e_hkv_i64 + e_kvh_i64) * e_dk_i64
                                    else:
                                        e_ok1z = (e_kvbh_sk + _cutlass.Int64(e_gk1z)) * e_dk_i64
                                    _stg128_zero(e_mdK_base + (e_ok1z + e_col_k1z) * _cutlass.Int64(2))
                    if (f_half_id == _cutlass.Int32(0)) | _cutlass.const_expr(self.dv > 64):
                        e_col_vz = _cutlass.Int64(f_col_half_off + e_c8_col)
                        for e_rb_vz in _cutlass.range_constexpr(8):
                            e_rvz = _cutlass.Int32(e_rb_vz * 16) + e_r_local
                            e_gvz = my_k_base + e_rvz
                            if e_gvz < f_seq_k:
                                if _cutlass.const_expr(self.is_bshd):
                                    e_ovz = ((e_bz_sk + _cutlass.Int64(e_gvz)) * e_hkv_i64 + e_kvh_i64) * e_dv_i64
                                else:
                                    e_ovz = (e_kvbh_sk + _cutlass.Int64(e_gvz)) * e_dv_i64
                                _stg128_zero(e_mdV_base + (e_ovz + e_col_vz) * _cutlass.Int64(2))
                else:
                    # Wait final dK_1 and dQ MMA completion before reusing sPT as epilogue staging!
                    pipe_spt_done.consumer_wait(f_spt_cons)
                    pipe_spt_done.consumer_release(f_spt_cons)
                    f_spt_cons.advance()
                    pipe_ds_done.consumer_wait(f_ds_cons)
                    pipe_ds_done.consumer_release(f_ds_cons)
                    f_ds_cons.advance()

                    e_sE_base = f_sPT_base + _cutlass.Uint32(f_half_id) * _cutlass.Uint32(16384)

                    # 1. Drain persistent dK0 (cols 0..127 or 0..63 for D=64) scaled by softmax_scale!
                    pipe_dk.consumer_wait(f_dk_cons)
                    if (f_half_id == _cutlass.Int32(0)) | _cutlass.const_expr(self.dk > 64):
                        e_tCt_dk0 = tCt_acc_staged[None, None, None, self.stage_dk0][(None, None), 0, 0]
                        e_tDt_dk0 = f_thr_t2r.partition_S(_cute.local_tile(e_tCt_dk0, (self.bn_cta, 64), (0, f_half_id)))
                        _cute.copy(f_tiled_t2r, e_tDt_dk0, f_tDr)
                        _cute.arch.fence_view_async_tmem_load()
                        for e_c8_k0 in _cutlass.range_constexpr(8):
                            e_ak0 = f_sPT_row + ((_cutlass.Uint32(e_c8_k0) ^ f_sPT_sw) * _cutlass.Uint32(16))
                            e_bk0 = e_c8_k0 * 8
                            _cvt8_none_sts128(
                                e_ak0,
                                f_tDr[e_bk0 + 0] * e_scale_f,
                                f_tDr[e_bk0 + 1] * e_scale_f,
                                f_tDr[e_bk0 + 2] * e_scale_f,
                                f_tDr[e_bk0 + 3] * e_scale_f,
                                f_tDr[e_bk0 + 4] * e_scale_f,
                                f_tDr[e_bk0 + 5] * e_scale_f,
                                f_tDr[e_bk0 + 6] * e_scale_f,
                                f_tDr[e_bk0 + 7] * e_scale_f,
                            )
                    if f_half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()
                    if (f_half_id == _cutlass.Int32(0)) | _cutlass.const_expr(self.dk > 64):
                        e_col_k0 = _cutlass.Int64(f_col_half_off + e_c8_col)
                        for e_rb_k0 in _cutlass.range_constexpr(8):
                            e_rk0 = _cutlass.Int32(e_rb_k0 * 16) + e_r_local
                            e_gk0 = my_k_base + e_rk0
                            if e_gk0 < f_seq_k:
                                e_sw_k0 = e_c8_u32 ^ (_cutlass.Uint32(e_rk0) & _cutlass.Uint32(7))
                                e_sa_k0 = (
                                    e_sE_base
                                    + _cutlass.Uint32(e_rk0) * _cutlass.Uint32(128)
                                    + e_sw_k0 * _cutlass.Uint32(16)
                                )
                                if _cutlass.const_expr(self.is_bshd):
                                    e_ok0 = ((e_bz_sk + _cutlass.Int64(e_gk0)) * e_hkv_i64 + e_kvh_i64) * e_dk_i64
                                else:
                                    e_ok0 = (e_kvbh_sk + _cutlass.Int64(e_gk0)) * e_dk_i64
                                _lds128_stg128(e_sa_k0, e_mdK_base + (e_ok0 + e_col_k0) * _cutlass.Int64(2))
                    if f_half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()

                    # 2. Drain persistent dK1 (cols 128..191 for MLA only!)
                    if _cutlass.const_expr(self.is_mla):
                        if f_half_id == _cutlass.Int32(0):
                            e_tCt_dk1 = tCt_acc_staged[None, None, None, self.stage_dk1][(None, None), 0, 0]
                            e_tDt_dk1 = f_thr_t2r.partition_S(_cute.local_tile(e_tCt_dk1, (self.bn_cta, 64), (0, 0)))
                            _cute.copy(f_tiled_t2r, e_tDt_dk1, f_tDr)
                            _cute.arch.fence_view_async_tmem_load()
                            for e_c8_k1 in _cutlass.range_constexpr(8):
                                e_ak1 = f_sPT_row + ((_cutlass.Uint32(e_c8_k1) ^ f_sPT_sw) * _cutlass.Uint32(16))
                                e_bk1 = e_c8_k1 * 8
                                _cvt8_none_sts128(
                                    e_ak1,
                                    f_tDr[e_bk1 + 0] * e_scale_f,
                                    f_tDr[e_bk1 + 1] * e_scale_f,
                                    f_tDr[e_bk1 + 2] * e_scale_f,
                                    f_tDr[e_bk1 + 3] * e_scale_f,
                                    f_tDr[e_bk1 + 4] * e_scale_f,
                                    f_tDr[e_bk1 + 5] * e_scale_f,
                                    f_tDr[e_bk1 + 6] * e_scale_f,
                                    f_tDr[e_bk1 + 7] * e_scale_f,
                                )
                            wg0_bar.arrive_and_wait()
                            e_col_k1 = _cutlass.Int64(128) + _cutlass.Int64(e_c8_col)
                            for e_rb_k1 in _cutlass.range_constexpr(8):
                                e_rk1 = _cutlass.Int32(e_rb_k1 * 16) + e_r_local
                                e_gk1 = my_k_base + e_rk1
                                if e_gk1 < f_seq_k:
                                    e_sw_k1 = e_c8_u32 ^ (_cutlass.Uint32(e_rk1) & _cutlass.Uint32(7))
                                    e_sa_k1 = (
                                        e_sE_base
                                        + _cutlass.Uint32(e_rk1) * _cutlass.Uint32(128)
                                        + e_sw_k1 * _cutlass.Uint32(16)
                                    )
                                    if _cutlass.const_expr(self.is_bshd):
                                        e_ok1 = ((e_bz_sk + _cutlass.Int64(e_gk1)) * e_hkv_i64 + e_kvh_i64) * e_dk_i64
                                    else:
                                        e_ok1 = (e_kvbh_sk + _cutlass.Int64(e_gk1)) * e_dk_i64
                                    _lds128_stg128(e_sa_k1, e_mdK_base + (e_ok1 + e_col_k1) * _cutlass.Int64(2))
                            wg0_bar.arrive_and_wait()
                    pipe_dk.consumer_release(f_dk_cons)
                    f_dk_cons.advance()

                    # 3. Drain persistent dV (cols 0..127 or 0..63 for DV=64)
                    pipe_dv.consumer_wait(f_dv_cons)
                    if (f_half_id == _cutlass.Int32(0)) | _cutlass.const_expr(self.dv > 64):
                        e_tCt_dv = tCt_acc_staged[None, None, None, self.stage_dv][(None, None), 0, 0]
                        e_tDt_dv = f_thr_t2r.partition_S(_cute.local_tile(e_tCt_dv, (self.bn_cta, 64), (0, f_half_id)))
                        _cute.copy(f_tiled_t2r, e_tDt_dv, f_tDr)
                        _cute.arch.fence_view_async_tmem_load()
                        for e_c8_v in _cutlass.range_constexpr(8):
                            e_av = f_sPT_row + ((_cutlass.Uint32(e_c8_v) ^ f_sPT_sw) * _cutlass.Uint32(16))
                            e_bv = e_c8_v * 8
                            _cvt8_none_sts128(
                                e_av,
                                f_tDr[e_bv + 0],
                                f_tDr[e_bv + 1],
                                f_tDr[e_bv + 2],
                                f_tDr[e_bv + 3],
                                f_tDr[e_bv + 4],
                                f_tDr[e_bv + 5],
                                f_tDr[e_bv + 6],
                                f_tDr[e_bv + 7],
                            )
                    if f_half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()
                    if (f_half_id == _cutlass.Int32(0)) | _cutlass.const_expr(self.dv > 64):
                        e_col_v = _cutlass.Int64(f_col_half_off + e_c8_col)
                        for e_rb_v in _cutlass.range_constexpr(8):
                            e_rv = _cutlass.Int32(e_rb_v * 16) + e_r_local
                            e_gv = my_k_base + e_rv
                            if e_gv < f_seq_k:
                                e_sw_v = e_c8_u32 ^ (_cutlass.Uint32(e_rv) & _cutlass.Uint32(7))
                                e_sa_v = (
                                    e_sE_base
                                    + _cutlass.Uint32(e_rv) * _cutlass.Uint32(128)
                                    + e_sw_v * _cutlass.Uint32(16)
                                )
                                if _cutlass.const_expr(self.is_bshd):
                                    e_ov = ((e_bz_sk + _cutlass.Int64(e_gv)) * e_hkv_i64 + e_kvh_i64) * e_dv_i64
                                else:
                                    e_ov = (e_kvbh_sk + _cutlass.Int64(e_gv)) * e_dv_i64
                                _lds128_stg128(e_sa_v, e_mdV_base + (e_ov + e_col_v) * _cutlass.Int64(2))
                    pipe_dv.consumer_release(f_dv_cons)
                    f_dv_cons.advance()

            _cute.arch.cluster_arrive_relaxed()
            _cute.arch.cluster_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_base)

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mQ: _cute.Tensor,
            mK: _cute.Tensor,
            mV: _cute.Tensor,
            mdO: _cute.Tensor,
            mL: _cute.Tensor,
            mD: _cute.Tensor,
            _mdQ_in: _cute.Tensor,
            mdQ_out: _cute.Tensor,
            mdK: _cute.Tensor,
            mdV: _cute.Tensor,
        ):
            tiled_mma_k_zero = _make_mma_op_bf16(
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )
            tiled_mma_k_acc = _make_mma_op_bf16(
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )
            tiled_mma_mn_zero = _make_mma_op_bf16(
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.MN,
            )
            tiled_mma_mn_acc = _make_mma_op_bf16(
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.MN,
            )
            tiled_mma_dq_zero = _make_mma_op_bf16(
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.MN,
                _MAJOR_MODE.MN,
            )
            tiled_mma_dq_acc = _make_mma_op_bf16(
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.MN,
                _MAJOR_MODE.MN,
            )

            if _cutlass.const_expr(self.is_bshd):
                mK_mkh = _permute_tensor(mK, [0, 2, 1])
                mV_mkh = _permute_tensor(mV, [0, 2, 1])
                mQk_nkh = _permute_tensor(mQ, [0, 2, 1])
                mdOk_nkh = _permute_tensor(mdO, [0, 2, 1])
                mdOmn_nkh = _permute_tensor(mdO, [2, 0, 1])
                mQmn_nkh = _permute_tensor(mQ, [2, 0, 1])
                mKmn_nkh = _permute_tensor(mK, [2, 0, 1])
            else:
                mK_mkh = _permute_tensor(mK, [1, 2, 0])
                mV_mkh = _permute_tensor(mV, [1, 2, 0])
                mQk_nkh = _permute_tensor(mQ, [1, 2, 0])
                mdOk_nkh = _permute_tensor(mdO, [1, 2, 0])
                mdOmn_nkh = _permute_tensor(mdO, [2, 1, 0])
                mQmn_nkh = _permute_tensor(mQ, [2, 1, 0])
                mKmn_nkh = _permute_tensor(mK, [2, 1, 0])

            mma_tiler_mnk = (self.bn_tile, self.bm_tile, self.bk)
            sK_layout = _sm100_utils.make_smem_layout_a(
                tiled_mma_k_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_k_qk
            )
            sV_layout = _sm100_utils.make_smem_layout_a(tiled_mma_k_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_k_v)
            sQdOk_layout = _sm100_utils.make_smem_layout_b(
                tiled_mma_k_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_qdo_bufs
            )
            sQdOmn_layout = _sm100_utils.make_smem_layout_b(
                tiled_mma_mn_zero, mma_tiler_mnk, _cutlass.BFloat16, self.num_qdo_bufs
            )
            sPT_layout = _sm100_utils.make_smem_layout_a(tiled_mma_mn_zero, mma_tiler_mnk, _cutlass.BFloat16, 2)
            sdS_layout = _sm100_utils.make_smem_layout_a(tiled_mma_dq_zero, mma_tiler_mnk, _cutlass.BFloat16, 4)
            sdQ_layout = _make_sdq_sw128_layout(64, 32, stages=2)
            sdQ_s0 = _make_sdq_sw128_layout(64, 32)

            sK_s0 = _cute.slice_(sK_layout, (None, None, None, 0))
            sV_s0 = _cute.slice_(sV_layout, (None, None, None, 0))
            sQdOk_s0 = _cute.slice_(sQdOk_layout, (None, None, None, 0))
            sQdOmn_s0 = _cute.slice_(sQdOmn_layout, (None, None, None, 0))

            cluster_layout_vmnk = _cute.make_layout((self.cluster_m, 1, 1, 1))
            g2s_op = _cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            tma_atom_k, tma_tensor_k = _MAKE_TMA_A(
                g2s_op, mK_mkh, sK_s0, mma_tiler_mnk, tiled_mma_k_zero, cluster_layout_vmnk.shape
            )
            tma_atom_v, tma_tensor_v = _MAKE_TMA_A(
                g2s_op, mV_mkh, sV_s0, mma_tiler_mnk, tiled_mma_k_zero, cluster_layout_vmnk.shape
            )
            tma_atom_qk, tma_tensor_qk = _MAKE_TMA_B(
                g2s_op, mQk_nkh, sQdOk_s0, mma_tiler_mnk, tiled_mma_k_zero, cluster_layout_vmnk.shape
            )
            tma_atom_dok, tma_tensor_dok = _MAKE_TMA_B(
                g2s_op, mdOk_nkh, sQdOk_s0, mma_tiler_mnk, tiled_mma_k_zero, cluster_layout_vmnk.shape
            )
            tma_atom_domn, tma_tensor_domn = _MAKE_TMA_B(
                g2s_op, mdOmn_nkh, sQdOmn_s0, mma_tiler_mnk, tiled_mma_mn_zero, cluster_layout_vmnk.shape
            )
            tma_atom_qmn, tma_tensor_qmn = _MAKE_TMA_B(
                g2s_op, mQmn_nkh, sQdOmn_s0, mma_tiler_mnk, tiled_mma_mn_zero, cluster_layout_vmnk.shape
            )
            tma_atom_kmn, tma_tensor_kmn = _MAKE_TMA_B(
                g2s_op, mKmn_nkh, sQdOmn_s0, mma_tiler_mnk, tiled_mma_dq_zero, cluster_layout_vmnk.shape
            )

            # Hardware 2-D TMA FP32 ADD reduction (ReductionKind.ADD avoids deprecated ReductionOp bug!)
            s2g_red_op = _cpasync.CopyReduceBulkTensorTileS2GOp(_cute.ReductionKind.ADD)
            tma_dq_red, gdQ_tma = _cpasync.make_tiled_tma_atom(s2g_red_op, mdQ_out, sdQ_s0, (64, 32))

            grid_x = self.num_k_tiles * self.num_kv_heads * 2
            self.kernel(
                tiled_mma_k_zero,
                tiled_mma_k_acc,
                tiled_mma_mn_zero,
                tiled_mma_mn_acc,
                tiled_mma_dq_zero,
                tiled_mma_dq_acc,
                tma_atom_k,
                tma_tensor_k,
                tma_atom_v,
                tma_tensor_v,
                tma_atom_qk,
                tma_tensor_qk,
                tma_atom_dok,
                tma_tensor_dok,
                tma_atom_domn,
                tma_tensor_domn,
                tma_atom_qmn,
                tma_tensor_qmn,
                tma_atom_kmn,
                tma_tensor_kmn,
                tma_dq_red,
                gdQ_tma,
                mL,
                mD,
                mdK,
                mdV,
                sK_layout,
                sV_layout,
                sQdOk_layout,
                sQdOmn_layout,
                sPT_layout,
                sdS_layout,
                sdQ_layout,
            ).launch(
                grid=(grid_x, 1, self.batch),
                block=(self.num_threads, 1, 1),
                cluster=(self.cluster_m, 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

else:  # pragma: no cover
    CuteFa4BwdFused5GemmKernel = None


def get_cute_fa4_bwd_fused_ffi(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim_qk: int,
    head_dim_v: int,
    softmax_scale: float,
    causal: bool,
    causal_offset: int,
    is_bshd: bool,
    dtype,
    lse_is_log2: bool = True,
):
    """Build a cached CuTe SM100 5-GEMM fused backward TVM-FFI callable.

    Accepts ``(Q_3d, K_3d, V_3d, dO_3d, LSE_2d, Delta_2d, dQ_accum_2d_in)
    -> (dQ_accum_2d_out, dK_3d, dV_3d)`` with ``input_output_aliases={6: 0}``.
    """
    _require_cutlass_sm100()
    dt = jnp.dtype(dtype)
    if dt != jnp.dtype(jnp.bfloat16):
        raise ValueError(f"CuteFa4BwdFused5GemmKernel requires bfloat16, got {dt!r}.")

    b = int(batch)
    hq = int(num_heads)
    hkv = int(num_kv_heads)
    sq = int(seq_len_q)
    sk = int(seq_len_k)
    dk = int(head_dim_qk)
    dv = int(head_dim_v)
    sq_pad = ((sq + 63) // 64) * 64

    kernel = CuteFa4BwdFused5GemmKernel(
        batch=b,
        num_heads=hq,
        num_kv_heads=hkv,
        seq_len_q=sq,
        seq_len_k=sk,
        head_dim_qk=dk,
        head_dim_v=dv,
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        causal_offset=int(causal_offset),
        is_bshd=bool(is_bshd),
        lse_is_log2=bool(lse_is_log2),
    )

    if is_bshd:
        q_shape = (b * sq, hq, dk)
        k_shape = (b * sk, hkv, dk)
        v_shape = (b * sk, hkv, dv)
        do_shape = (b * sq, hq, dv)
    else:
        q_shape = (b * hq, sq, dk)
        k_shape = (b * hkv, sk, dk)
        v_shape = (b * hkv, sk, dv)
        do_shape = (b * hq, sq, dv)

    dq_acc_shape = (b * hq * sq_pad, dk)
    tag = (
        f"b{b}_h{hq}_{hkv}_q{sq}_k{sk}_d{dk}_{dv}"
        f"_c{int(bool(causal))}_o{int(causal_offset)}"
        f"_lay{int(bool(is_bshd))}_l2{int(bool(lse_is_log2))}"
        f"_s{round(float(softmax_scale), 8)}"
    )
    return _build_fused_bwd_ffi_call(
        kernel,
        in_specs=(
            jax.ShapeDtypeStruct(q_shape, dt),
            jax.ShapeDtypeStruct(k_shape, dt),
            jax.ShapeDtypeStruct(v_shape, dt),
            jax.ShapeDtypeStruct(do_shape, dt),
            jax.ShapeDtypeStruct((b * hq, sq), jnp.float32),
            jax.ShapeDtypeStruct((b * hq, sq), jnp.float32),
            jax.ShapeDtypeStruct(dq_acc_shape, jnp.float32),
        ),
        out_specs=(
            jax.ShapeDtypeStruct(dq_acc_shape, jnp.float32),
            jax.ShapeDtypeStruct(k_shape, dt),
            jax.ShapeDtypeStruct(v_shape, dt),
        ),
        tag=tag,
        input_output_aliases={6: 0},
    )


def sm100_fa4_bwd_fused(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    o: jax.Array,
    lse: jax.Array,
    do: jax.Array,
    *,
    softmax_scale: float | None = None,
    causal: bool = True,
    causal_offset: int | None = None,
    lse_is_log2: bool = True,
    layout: str = "bshd",
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Execute single-pass 5-GEMM 2-CTA SM100 CuTe-FA4 backward returning ``(dQ, dK, dV)``.

    Args:
        q: Queries, ``[B, Sq, Hq, DK]`` (``layout="bshd"``) or ``[B, Hq, Sq, DK]`` (``layout="bhtd"``).
        k: Keys, ``[B, Sk, Hkv, DK]`` or ``[B, Hkv, Sk, DK]``.
        v: Values, ``[B, Sk, Hkv, DV]`` or ``[B, Hkv, Sk, DV]``.
        o: Forward output with same shape/layout as ``q`` (last dim ``DV``).
        lse: Saved log-sum-exp, shape ``[B * Hq, Sq]`` or ``[B, Hq, Sq]`` (float32).
        do: Output gradient with same shape/layout as ``o``.
        softmax_scale: Logit scale; defaults to ``DK ** -0.5``.
        causal: Whether causal masking applies.
        causal_offset: Causal diagonal offset; defaults to ``Sk - Sq``.
        lse_is_log2: ``True`` for base-2 LSE (``CuteFa4FwdKernel``), ``False`` for natural-log LSE (cuDNN).
        layout: ``"bshd"`` or ``"bhtd"``.

    Returns:
        ``(dQ, dK, dV)`` in ``q.dtype`` matching the input ``layout``.
    """
    is_bshd_in = layout.lower() == "bshd"
    if is_bshd_in:
        b, sq, hq, dk = map(int, q.shape)
        _, sk, hkv, _ = map(int, k.shape)
        dv = int(v.shape[-1])
    else:
        b, hq, sq, dk = map(int, q.shape)
        _, hkv, sk, _ = map(int, k.shape)
        dv = int(v.shape[-1])

    scale = float(1.0 / math.sqrt(dk) if softmax_scale is None else softmax_scale)
    c_off = (sk - sq) if causal_offset is None else int(causal_offset)
    sq_pad = ((sq + 63) // 64) * 64

    # Compute Delta[B * Hq, Sq] in FP32
    if is_bshd_in:
        delta_3d = jnp.sum(o.astype(jnp.float32) * do.astype(jnp.float32), axis=-1)
        delta_2d = jnp.reshape(jnp.transpose(delta_3d, (0, 2, 1)), (b * hq, sq))
    else:
        delta_2d = jnp.reshape(jnp.sum(o.astype(jnp.float32) * do.astype(jnp.float32), axis=-1), (b * hq, sq))
    lse_2d = jnp.reshape(lse.astype(jnp.float32), (b * hq, sq))

    # Avoid cross-batch TMA bleed for B > 1 with unaligned Sq or Sk by routing via BHTD.
    use_bshd_kern = is_bshd_in and ((b == 1) or ((sq % 256) == 0 and (sk % 256) == 0))
    if use_bshd_kern:
        q_3d = jnp.reshape(q, (b * sq, hq, dk))
        k_3d = jnp.reshape(k, (b * sk, hkv, dk))
        v_3d = jnp.reshape(v, (b * sk, hkv, dv))
        do_3d = jnp.reshape(do, (b * sq, hq, dv))
    else:
        if is_bshd_in:
            q_3d = jnp.reshape(jnp.transpose(q, (0, 2, 1, 3)), (b * hq, sq, dk))
            k_3d = jnp.reshape(jnp.transpose(k, (0, 2, 1, 3)), (b * hkv, sk, dk))
            v_3d = jnp.reshape(jnp.transpose(v, (0, 2, 1, 3)), (b * hkv, sk, dv))
            do_3d = jnp.reshape(jnp.transpose(do, (0, 2, 1, 3)), (b * hq, sq, dv))
        else:
            q_3d = jnp.reshape(q, (b * hq, sq, dk))
            k_3d = jnp.reshape(k, (b * hkv, sk, dk))
            v_3d = jnp.reshape(v, (b * hkv, sk, dv))
            do_3d = jnp.reshape(do, (b * hq, sq, dv))

    dq_acc_init = jnp.zeros((b * hq * sq_pad, dk), dtype=jnp.float32)
    ffi = get_cute_fa4_bwd_fused_ffi(
        batch=b,
        num_heads=hq,
        num_kv_heads=hkv,
        seq_len_q=sq,
        seq_len_k=sk,
        head_dim_qk=dk,
        head_dim_v=dv,
        softmax_scale=scale,
        causal=causal,
        causal_offset=c_off,
        is_bshd=use_bshd_kern,
        dtype=q.dtype,
        lse_is_log2=lse_is_log2,
    )
    dq_acc_out, dk_3d, dv_3d = ffi(q_3d, k_3d, v_3d, do_3d, lse_2d, delta_2d, dq_acc_init)

    dq_bhtd = (jnp.reshape(dq_acc_out, (b, hq, sq_pad, dk))[:, :, :sq, :] * jnp.float32(scale)).astype(q.dtype)
    if is_bshd_in:
        dq_out = jnp.transpose(dq_bhtd, (0, 2, 1, 3))
        if use_bshd_kern:
            dk_out = jnp.reshape(dk_3d, (b, sk, hkv, dk))
            dv_out = jnp.reshape(dv_3d, (b, sk, hkv, dv))
        else:
            dk_out = jnp.transpose(jnp.reshape(dk_3d, (b, hkv, sk, dk)), (0, 2, 1, 3))
            dv_out = jnp.transpose(jnp.reshape(dv_3d, (b, hkv, sk, dv)), (0, 2, 1, 3))
    else:
        dq_out = dq_bhtd
        dk_out = jnp.reshape(dk_3d, (b, hkv, sk, dk))
        dv_out = jnp.reshape(dv_3d, (b, hkv, sk, dv))
    return dq_out, dk_out, dv_out


__all__ = (
    "CuteFa4BwdFused5GemmKernel",
    "get_cute_fa4_bwd_fused_ffi",
    "is_cute_fa4_bwd_fused_eligible",
    "sm100_fa4_bwd_fused",
)
