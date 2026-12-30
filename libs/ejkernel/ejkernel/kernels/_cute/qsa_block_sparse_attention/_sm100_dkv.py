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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL 2-CTA ``tcgen05`` QSA sparse ``bwd_dkv`` (``D=256``).

Implements :class:`CuteQsaBwdDKV256Kernel` v13, a warp-specialized 2-CTA
cooperative ``tcgen05.mma`` (``CtaGroup.TWO``, ``cluster=(2, 1, 1)``,
``BN_cluster=256`` = two adjacent ``128``-KV QSA tiles, ``BM=128`` = two
adjacent ``64``-Q QSA blocks) backward ``dK/dV`` kernel for ``D = 256``
combining FA4 Mode 2 pipelining with B300-ablation-verified QSA optimizations:
- **Single shared 32 KiB ``sP`` buffer** (``P`` overwritten in-place by packed
  ``dS`` after ``dV1``), freeing 32 KiB SMEM to double the unified ``sQdO``
  ring from 4 to **8 buffers (64 KiB, full 2-GEMM TMA lookahead)**!
- **``k_tile``-outer LPT grid** (with ``use_k_grp8`` for ``h_total >= 8``):
  launches all heaviest ``k_tile=0`` clusters and clustered sink tiles at
  ``t=0`` in Wave 0, eliminating wave-tail stragglers on both random and
  clustered workloads.
- **B300-verified zero-regression WG0+WG1 upgrades (``38718`` ablation):**
  1. Coalesced ``(B*Hq, Q)`` ``mLSE``/``mDelta`` layout (16x-24x fewer sectors).
  2. Warp-uniform 64-bit base pointers ``m2_mask_base_i64`` / ``m2_lse_gbase_i64``
     / ``m2_delta_gbase_i64`` with ``_ldg32_nc_{u32,f32}`` (drops 3-D mask &
     2-D LSE/Delta descriptors from WG0/WG1's live register set).
  3. 5-stage ``lop3 0xe4`` warp-shuffle 32x32 bit-transpose (0 warp ballots
     on standard masks; 32-iter ballot fallback preserved for segments/``kv_pos``).
  4. Pipelined read-only ``_ds2_from_spt_pack_ro`` (no ``~{memory}`` clobber),
     hoisted ``sD`` subtracts, immediate-bit ``_MASKED_EXP2_PACK2``, and WG2
     early ``pipe_dv.consumer_release`` before ``w2_acc7`` adds.
  5. Optional ``use_fa4_x32`` mode (``Ld32x32b.x32`` keeping ``m2_ds_pack`` dead
     in Step A & Step C, 2x fewer TMEM loads/fences, 50% early ``pipe_dpt``
     release) for clean A/B benchmarking toward Dense FA4 ``32.1 ms``.
- **WG2 (160 regs, 0 spills):** Dedicated ``dV0[:, 0:128]`` register
  accumulator (``pipe_dv``, early release) + coalesced FP32 epilogue.
- **WG3 (48 regs, 0 spills):** 8-stage TMA producer + zero-bubble 1-step
  lookahead leader-CTA 2-CTA ``tcgen05`` MMA issuer.

Note:
    Intentionally omits ``from __future__ import annotations`` so CuTe DSL
    ``@cute.struct``, ``@cute.jit``, and ``@cute.kernel`` inspect live type
    objects at decoration and compilation time.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np

from ._sm100_common import (
    _HAS_CUTLASS_SM100,
    _LOG2E,
    _MAJOR_MODE,
    _MAKE_TMA_A,
    _MAKE_TMA_B,
    _QSA_BM_64,
    _QSA_INV_TILE_K_128,
    _REG_DEC,
    _REG_INC,
    _alias_smem_tensor,
    _alloc_smem_tensor,
    _build_cute_qsa_ffi_call,
    _cpasync,
    _cu_pipe,
    _cu_utils,
    _cuda_drv,
    _cute,
    _cutlass,
    _make_mma_op_f16_bf16,
    _permute_tensor,
    _require_cutlass_sm100,
    _sm100_utils,
    _tcgen05,
    has_blackwell_cute_qsa_dkv_support,
)

if _HAS_CUTLASS_SM100:
    from ._sm100_common import (
        _MASKED_EXP2_PACK2_BF16,
        _MASKED_EXP2_PACK2_F16,
        _SHFL_I32,
        _bit_transpose_32x32_u32,
        _ds2_from_spt_pack_ro_bf16_f32,
        _ds2_from_spt_pack_ro_f16_f32,
        _exp2_f32,
        _fence_mbar_init_cluster,
        _fma_f32,
        _ldg32_nc_f32,
        _ldg32_nc_u32,
        _lds128_add_stg128_f32x4,
        _lds128_red_add_f32x4,
        _lds128_stg128,
        _make_qsa_mbar_wait,
        _mbar_arrive_cta0_release,
        _mbar_arrive_local_release_cta,
        _mbar_init_cnt,
        _pack2_bf16_f32,
        _pack2_f16_f32,
        _popc_u32,
        _st_shared_v4_f32,
        _stg128_zero,
        _vote_ballot_nz_u32,
        _vote_ballot_u32,
    )

    _mw_qsa_pfull = _make_qsa_mbar_wait("dkv_pfull")
    _mw_qsa_dstfull = _make_qsa_mbar_wait("dkv_dstfull")
    _mw_qsa_epi_dv2 = _make_qsa_mbar_wait("dkv_epi_dv2")
    _mw_qsa_epi_dk = _make_qsa_mbar_wait("dkv_epi_dk")

    class CuteQsaBwdDKV256Kernel:
        """2-CTA ``cta_group=2`` warp-specialized sparse QSA ``dK/dV`` kernel (v13) for ``D=256``."""

        def __init__(
            self,
            *,
            batch,
            q_len,
            kv_len,
            num_heads,
            num_kv_heads,
            idx_heads,
            has_tails,
            causal,
            has_q_pos,
            has_kv_pos,
            has_q_phys,
            has_key_valid,
            has_segments,
            softmax_scale,
            is_fp16,
            is_bshd,
            g_splits=1,
            use_fa4_x32=False,
        ):
            self.batch = int(batch)
            self.q_len = int(q_len)
            self.kv_len = int(kv_len)
            self.num_heads = int(num_heads)
            self.num_kv_heads = int(num_kv_heads)
            self.idx_heads = int(idx_heads)
            self.dk = 256
            self.dv = 256
            self.has_tails = bool(has_tails)
            self.causal = bool(causal)
            self.has_q_pos = bool(has_q_pos)
            self.has_kv_pos = bool(has_kv_pos) and self.has_q_pos
            self.need_kv_pos = self.causal and self.has_kv_pos
            self.has_q_phys = bool(has_q_phys)
            self.has_key_valid = bool(has_key_valid)
            self.has_segments = bool(has_segments)
            self.fast_causal_start = self.causal and (not self.has_q_pos) and (not self.has_q_phys)
            self.scale_f = float(softmax_scale)
            self.scale_log2e = float(softmax_scale) * _LOG2E
            self.is_fp16 = bool(is_fp16)
            self.elem_dtype = _cutlass.Float16 if self.is_fp16 else _cutlass.BFloat16
            self.is_bshd = bool(is_bshd)

            self.num_groups = math.lcm(self.idx_heads, self.num_kv_heads)
            self.q_per_group = self.num_heads // self.num_groups
            self.kv_repeat = self.num_groups // self.num_kv_heads
            self.idx_repeat = self.num_groups // self.idx_heads
            self.g_splits = int(g_splits)
            if self.q_per_group % self.g_splits != 0:
                raise ValueError(f"g_splits ({self.g_splits}) must divide q_per_group ({self.q_per_group}).")
            self.g_sub = self.q_per_group // self.g_splits
            self.h_grid = self.num_groups * self.g_splits
            self.h_total = self.batch * self.h_grid
            self.use_atomic = (self.kv_repeat > 1) or (self.g_splits > 1)

            self.cta_group = _tcgen05.CtaGroup.TWO
            self.cluster_m = 2
            self.bn_tile = 256  # M-dim of ST/dPT/dV/dK (128 KV rows per CTA = 1 QSA tile)
            self.bn_cta = 128
            self.bm_tile = 128  # N-dim of ST/dPT & K-dim of dV/dK (2 QSA 64-Q blocks)
            self.bk = 64

            self.num_k_qk = 4
            self.num_k_v = 4
            self.num_dk_halves = 2
            self.num_dv_halves = 2

            self.num_threads = 512
            self.tma_warp_id = 12
            self.mma_warp_id = 13
            # 512 thr = 4 WGs of 128 thr; symmetric WG0+WG1: 152 + 152 + 160 + 48 = 512 regs (65,536/SM, 0 spills!)
            self.reg_wg0 = 152
            self.reg_wg1 = 152
            self.reg_wg2 = 160
            self.reg_wg_tma = 48

            # SMEM: sK(64)+sV(64)+sQdO(64, 8b)+sP(32)+sActiveQp(1)+sL(0.5)+sD(0.5)+aux(0.45) = 226.45 KiB <= 227 KiB
            self.num_qdo_bufs = 8
            self.tiles_128 = (self.kv_len + _QSA_INV_TILE_K_128 - 1) // _QSA_INV_TILE_K_128
            self.num_qb = (self.q_len + _QSA_BM_64 - 1) // _QSA_BM_64
            self.num_k_tiles = (self.kv_len + self.bn_tile - 1) // self.bn_tile
            self.num_qp_total = (self.q_len + self.bm_tile - 1) // self.bm_tile
            if self.num_qp_total > 512:
                raise ValueError(f"CuteQsaBwdDKV256Kernel supports num_qp_total <= 512, got {self.num_qp_total}.")
            # k_tile-outer LPT launches ALL heaviest k_tile=0 clusters (incl. clustered sinks!) at t=0 in Wave 0!
            self.use_fa4_x32 = bool(use_fa4_x32)
            self.use_k_grp8 = (self.h_total >= 8) and (self.num_k_tiles >= 16) and ((self.num_k_tiles % 8) == 0)

            self.kv_slice_tx_bytes = self.bn_tile * self.bk * 2  # 32 KiB / cluster
            self.q_slice_tx_bytes = self.bm_tile * self.bk * 2  # 16 KiB / cluster
            self.tmem_alloc_cols = 512

            kv_mbar_cnt = (self.num_k_qk + self.num_k_v) * 2
            qdo_mbar_cnt = self.num_qdo_bufs * 2

            @_cute.struct
            class _QsaBwdDKV256SharedStorage:
                kv_mbar: _cute.struct.MemRange[_cutlass.Int64, kv_mbar_cnt]
                qdok_mbar: _cute.struct.MemRange[_cutlass.Int64, qdo_mbar_cnt]
                st_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dpt_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dv_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dv1_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dk_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                ptdst_done_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                sdst_done_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                pt_full_mbar: _cute.struct.MemRange[_cutlass.Int64, 1]
                dst_full_mbar: _cute.struct.MemRange[_cutlass.Int64, 1]
                epi_mbar0: _cute.struct.MemRange[_cutlass.Int64, 1]
                epi_mbar1: _cute.struct.MemRange[_cutlass.Int64, 1]
                tmem_dealloc_mbar: _cutlass.Int64
                tmem_holding_buf: _cutlass.Int32

            self.shared_storage = _QsaBwdDKV256SharedStorage

        @_cute.kernel
        def kernel(
            self,
            tiled_mma_k_zero: _cute.TiledMma,
            tiled_mma_k_acc: _cute.TiledMma,
            tiled_mma_mn_zero: _cute.TiledMma,
            tiled_mma_mn_acc: _cute.TiledMma,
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
            mLSE: _cute.Tensor,
            mDelta: _cute.Tensor,
            mMaskLo: _cute.Tensor,
            mMaskHi: _cute.Tensor,
            mBlockHasMask: _cute.Tensor,
            mQPos: _cute.Tensor,
            mKVPos: _cute.Tensor,
            mKeyValid: _cute.Tensor,
            mQSeg: _cute.Tensor,
            mKVSeg: _cute.Tensor,
            mdK_out: _cute.Tensor,
            mdV_out: _cute.Tensor,
            sK_layout: _cute.ComposedLayout,
            sV_layout: _cute.ComposedLayout,
            sQdOk_layout: _cute.ComposedLayout,
            sQdOmn_layout: _cute.ComposedLayout,
            sPT_layout: _cute.ComposedLayout,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, _ = _cute.arch.block_idx()
            warp_idx = _cute.arch.make_warp_uniform(_cute.arch.warp_idx())
            cta_rank = _cute.arch.make_warp_uniform(_cute.arch.block_idx_in_cluster())
            is_leader_cta = cta_rank == _cutlass.Int32(0)

            # LPT k_tile-outer grid (with use_k_grp8 L2 reuse): launches all heavy k_tile=0 clusters in Wave 0!
            cluster_x = bidx >> _cutlass.Int32(1)
            if _cutlass.const_expr(self.use_k_grp8):
                grp_block = cluster_x // _cutlass.Int32(self.h_total * 8)
                grp_rem = cluster_x - grp_block * _cutlass.Int32(self.h_total * 8)
                bh_idx = grp_rem >> _cutlass.Int32(3)
                k_tile = (grp_block << _cutlass.Int32(3)) + (grp_rem & _cutlass.Int32(7))
            else:
                k_tile = cluster_x // _cutlass.Int32(self.h_total)
                bh_idx = cluster_x - k_tile * _cutlass.Int32(self.h_total)

            if _cutlass.const_expr(self.batch == 1):
                bz = _cutlass.Int32(0)
                h_idx = bh_idx
            else:
                bz = bh_idx // _cutlass.Int32(self.h_grid)
                h_idx = bh_idx - bz * _cutlass.Int32(self.h_grid)

            if _cutlass.const_expr(self.g_splits == 1):
                grp = h_idx
                g_base = grp * _cutlass.Int32(self.q_per_group)
            else:
                grp = h_idx // _cutlass.Int32(self.g_splits)
                gs_id = h_idx - grp * _cutlass.Int32(self.g_splits)
                g_base = grp * _cutlass.Int32(self.q_per_group) + gs_id * _cutlass.Int32(self.g_sub)

            if _cutlass.const_expr(self.kv_repeat == 1):
                kv_head = grp
            else:
                kv_head = grp // _cutlass.Int32(self.kv_repeat)
            if _cutlass.const_expr(self.idx_repeat == 1):
                idx_head = grp
            else:
                idx_head = grp // _cutlass.Int32(self.idx_repeat)

            bi = bz * _cutlass.Int32(self.idx_heads) + idx_head
            k_cluster_base = k_tile * _cutlass.Int32(self.bn_tile)
            kx0 = k_tile << _cutlass.Int32(1)
            kx1 = kx0 + _cutlass.Int32(1)
            my_kx = kx0 + cta_rank
            tiles_i32 = _cutlass.Int32(self.tiles_128)
            num_qb_i32 = _cutlass.Int32(self.num_qb)
            my_kx_safe = my_kx
            if my_kx_safe >= tiles_i32:
                my_kx_safe = kx0
            my_k_base = k_cluster_base + cta_rank * _cutlass.Int32(self.bn_cta)

            if _cutlass.const_expr(self.fast_causal_start):
                qp_start = k_cluster_base // _cutlass.Int32(self.bm_tile)
                if qp_start > _cutlass.Int32(self.num_qp_total):
                    qp_start = _cutlass.Int32(self.num_qp_total)
                num_qp_run = _cutlass.Int32(self.num_qp_total) - qp_start
            else:
                qp_start = _cutlass.Int32(0)
                num_qp_run = _cutlass.Int32(self.num_qp_total)

            kv_bh = bz * _cutlass.Int32(self.num_kv_heads) + kv_head

            if _cutlass.const_expr(self.is_bshd and self.batch > 1):
                k_tile_tma = bz * _cutlass.Int32(self.kv_len // self.bn_tile) + k_tile
                q_tile_base_tma = bz * _cutlass.Int32(self.q_len // self.bm_tile)
                q_sub_base_tma = bz * _cutlass.Int32(self.q_len // self.bk)
                kv_slice_id = kv_head
            else:
                k_tile_tma = k_tile
                q_tile_base_tma = _cutlass.Int32(0)
                q_sub_base_tma = _cutlass.Int32(0)
                if _cutlass.const_expr(self.is_bshd):
                    kv_slice_id = kv_head
                else:
                    kv_slice_id = kv_bh

            smem = _cu_utils.SmemAllocator()
            sK = _alloc_smem_tensor(smem, self.elem_dtype, sK_layout, byte_alignment=1024)
            sV = _alloc_smem_tensor(smem, self.elem_dtype, sV_layout, byte_alignment=1024)
            sQdOk = _alloc_smem_tensor(smem, self.elem_dtype, sQdOk_layout, byte_alignment=1024)
            sQdOmn = _alias_smem_tensor(sQdOk, sQdOmn_layout)
            sPT = _alloc_smem_tensor(smem, self.elem_dtype, sPT_layout, byte_alignment=1024)
            sActiveQp = smem.allocate_tensor(_cutlass.Int16, _cute.make_layout((512,)), byte_alignment=16)
            sL = smem.allocate_tensor(_cutlass.Float32, _cute.make_layout((128,)), byte_alignment=16)
            sD = smem.allocate_tensor(_cutlass.Float32, _cute.make_layout((128,)), byte_alignment=16)
            sLseOk = smem.allocate_tensor(_cutlass.Uint32, _cute.make_layout((4,)), byte_alignment=16)
            sNumActive = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((1,)), byte_alignment=16)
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
            pipe_qdok = _cu_pipe.PipelineTmaUmma.create(
                barrier_storage=storage.qdok_mbar.data_ptr(),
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
            pipe_dv = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.dv_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 256),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_dv1 = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.dv1_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_dk = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.dk_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_ptdst_done = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.ptdst_done_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_sdst_done = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.sdst_done_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )

            tmem_bar = _cu_pipe.NamedBarrier(barrier_id=1, num_threads=self.num_threads)
            wg0_bar = _cu_pipe.NamedBarrier(barrier_id=2, num_threads=128)
            wg1_bar = _cu_pipe.NamedBarrier(barrier_id=3, num_threads=128)
            wg2_bar = _cu_pipe.NamedBarrier(barrier_id=4, num_threads=128)
            wg3_bar = _cu_pipe.NamedBarrier(barrier_id=5, num_threads=128)

            pt_full_u32 = _cutlass.Uint32(storage.pt_full_mbar.data_ptr().toint())
            dst_full_u32 = _cutlass.Uint32(storage.dst_full_mbar.data_ptr().toint())
            epi0_u32 = _cutlass.Uint32(storage.epi_mbar0.data_ptr().toint())
            epi1_u32 = _cutlass.Uint32(storage.epi_mbar1.data_ptr().toint())

            if tidx == _cutlass.Int32(0):
                if is_leader_cta:
                    _mbar_init_cnt(pt_full_u32, _cutlass.Uint32(4))
                    _mbar_init_cnt(dst_full_u32, _cutlass.Uint32(4))
                _mbar_init_cnt(epi0_u32, _cutlass.Uint32(2))
                _mbar_init_cnt(epi1_u32, _cutlass.Uint32(1))
                _fence_mbar_init_cluster()

            tmem = _cu_utils.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=tmem_bar,
                allocator_warp_id=self.mma_warp_id,
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            )

            # ---- Prologue: WG3 compacts active descending Q-pairs into sActiveQp[512] via warp-ballot ----
            if tidx >= _cutlass.Int32(384):
                p_t3 = tidx - _cutlass.Int32(384)
                for p_it in _cutlass.range_constexpr(4):
                    p_qs = _cutlass.Int32(p_it * 128) + p_t3
                    if p_qs < num_qp_run:
                        p_qp = _cutlass.Int32(self.num_qp_total - 1) - p_qs
                        p_qb0 = p_qp << _cutlass.Int32(1)
                        p_qb1 = p_qb0 + _cutlass.Int32(1)
                        p_act = _cutlass.Int32(0)
                        if mBlockHasMask[bi, kx0, p_qb0] != _cutlass.Int32(0):
                            p_act = _cutlass.Int32(1)
                        if p_qb1 < num_qb_i32:
                            if mBlockHasMask[bi, kx0, p_qb1] != _cutlass.Int32(0):
                                p_act = _cutlass.Int32(1)
                        if kx1 < tiles_i32:
                            if mBlockHasMask[bi, kx1, p_qb0] != _cutlass.Int32(0):
                                p_act = _cutlass.Int32(1)
                            if p_qb1 < num_qb_i32:
                                if mBlockHasMask[bi, kx1, p_qb1] != _cutlass.Int32(0):
                                    p_act = _cutlass.Int32(1)
                        sActiveQp[p_qs] = _cutlass.Int16(p_act)
                wg3_bar.arrive_and_wait()
                if p_t3 < _cutlass.Int32(32):
                    p_cnt = _cutlass.Int32(0)
                    p_pre_mask = (_cutlass.Uint32(1) << _cutlass.Uint32(p_t3)) - _cutlass.Uint32(1)
                    p_base = _cutlass.Int32(0)
                    while p_base < num_qp_run:
                        p_qs_c = p_base + p_t3
                        p_v = _cutlass.Int32(0)
                        if p_qs_c < num_qp_run:
                            if sActiveQp[p_qs_c] != _cutlass.Int16(0):
                                p_v = _cutlass.Int32(1)
                        p_bm = _vote_ballot_u32(p_v)
                        p_pre = _popc_u32(p_bm & p_pre_mask)
                        if p_v != _cutlass.Int32(0):
                            p_qp_w = _cutlass.Int32(self.num_qp_total - 1) - p_qs_c
                            sActiveQp[p_cnt + p_pre] = _cutlass.Int16(p_qp_w)
                        p_cnt = p_cnt + _popc_u32(p_bm)
                        p_base = p_base + _cutlass.Int32(32)
                    if p_t3 == _cutlass.Int32(0):
                        sNumActive[0] = p_cnt

            tmem_bar.arrive_and_wait()
            _cute.arch.cluster_arrive_relaxed()
            _cute.arch.cluster_wait()

            tmem.allocate(self.tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_base = tmem.retrieve_ptr(_cutlass.Float32)

            num_active_qp = sNumActive[0]
            total_iters = num_active_qp * _cutlass.Int32(self.g_sub)

            tiled_mma_k_zero.set(_tcgen05.Field.ACCUMULATE, False)
            tiled_mma_k_acc.set(_tcgen05.Field.ACCUMULATE, True)
            tiled_mma_mn_zero.set(_tcgen05.Field.ACCUMULATE, False)
            tiled_mma_mn_acc.set(_tcgen05.Field.ACCUMULATE, True)

            acc_shape_staged = _cute.append(tiled_mma_k_zero.partition_shape_C((self.bn_tile, self.bm_tile)), 4)
            tCt_acc_staged = _cute.make_tensor(tmem_base, tiled_mma_k_zero.make_fragment_C(acc_shape_staged).layout)

            if warp_idx >= _cutlass.Int32(self.tma_warp_id):
                if _cutlass.const_expr(_REG_DEC is not None):
                    _REG_DEC(self.reg_wg_tma)

                if warp_idx == _cutlass.Int32(self.tma_warp_id):
                    if total_iters > _cutlass.Int32(0):
                        tma_thr_k = tiled_mma_k_zero.get_slice(cta_rank)
                        tma_thr_mn = tiled_mma_mn_zero.get_slice(cta_rank)
                        tma_sK_grp = _cute.group_modes(sK, 0, 3)
                        tma_sV_grp = _cute.group_modes(sV, 0, 3)
                        tma_sQdOk_grp = _cute.group_modes(sQdOk, 0, 3)
                        tma_sQdOmn_grp = _cute.group_modes(sQdOmn, 0, 3)

                        # Load stationary K and V ONCE across all G heads & active Q-pairs.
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
                                tma_atom_k,
                                tma_tAgK[None, tma_kk_s],
                                tma_tAsK[None, tma_kk_s],
                                tma_bar_ptr=tma_bar_k,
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
                                tma_atom_v,
                                tma_tAgV[None, tma_kv_s],
                                tma_tAsV[None, tma_kv_s],
                                tma_bar_ptr=tma_bar_v,
                            )
                            tma_kv_prod.advance()

                        tma_qdok_prod = _cu_pipe.make_pipeline_state(
                            _cu_pipe.PipelineUserType.Producer, self.num_qdo_bufs
                        )

                        # FA4-v11 Mode 2 zero-bubble 1-step lookahead FIFO (zero integer division):
                        # Prologue: Q_k[0], dO_k[0]
                        # Loop (qp, g): dO_mn[cur], [if next: Q_k[next]], Q_mn[cur], [if next: dO_k[next]]
                        tma_qp0 = _cutlass.Int32(sActiveQp[0])
                        tma_qt0_tma = q_tile_base_tma + tma_qp0
                        if _cutlass.const_expr(self.is_bshd):
                            tma_q_sl0 = g_base
                        else:
                            tma_q_sl0 = bz * _cutlass.Int32(self.num_heads) + g_base

                        tma_gQk0 = _cute.local_tile(
                            tma_tensor_qk[None, None, tma_q_sl0], (self.bm_tile, self.bk), (tma_qt0_tma, None)
                        )
                        tma_tCgQk0 = tma_thr_k.partition_B(tma_gQk0)
                        tma_tBsQk0, tma_tBgQk0 = _cpasync.tma_partition(
                            tma_atom_qk, 0, _cute.make_layout(1), tma_sQdOk_grp, _cute.group_modes(tma_tCgQk0, 0, 3)
                        )
                        for tma_kk0 in _cutlass.range_constexpr(self.num_k_qk):
                            pipe_qdok.producer_acquire(tma_qdok_prod)
                            tma_bar_qk0 = pipe_qdok.producer_get_barrier(tma_qdok_prod)
                            _cute.copy(
                                tma_atom_qk,
                                tma_tBgQk0[None, tma_kk0],
                                tma_tBsQk0[None, tma_qdok_prod.index],
                                tma_bar_ptr=tma_bar_qk0,
                            )
                            tma_qdok_prod.advance()

                        tma_gdOk0 = _cute.local_tile(
                            tma_tensor_dok[None, None, tma_q_sl0], (self.bm_tile, self.bk), (tma_qt0_tma, None)
                        )
                        tma_tCgdOk0 = tma_thr_k.partition_B(tma_gdOk0)
                        tma_tBsdOk0, tma_tBgdOk0 = _cpasync.tma_partition(
                            tma_atom_dok, 0, _cute.make_layout(1), tma_sQdOk_grp, _cute.group_modes(tma_tCgdOk0, 0, 3)
                        )
                        for tma_kv0 in _cutlass.range_constexpr(self.num_k_v):
                            pipe_qdok.producer_acquire(tma_qdok_prod)
                            tma_bar_dok0 = pipe_qdok.producer_get_barrier(tma_qdok_prod)
                            _cute.copy(
                                tma_atom_dok,
                                tma_tBgdOk0[None, tma_kv0],
                                tma_tBsdOk0[None, tma_qdok_prod.index],
                                tma_bar_ptr=tma_bar_dok0,
                            )
                            tma_qdok_prod.advance()

                        for tma_q_step in _cutlass.range(0, num_active_qp):
                            tma_qp = _cutlass.Int32(sActiveQp[tma_q_step])
                            tma_q_sub0 = q_sub_base_tma + (tma_qp << _cutlass.Int32(1))
                            for tma_g_loc in _cutlass.range(0, self.g_sub):
                                tma_by = g_base + tma_g_loc
                                if _cutlass.const_expr(self.is_bshd):
                                    tma_q_sl = tma_by
                                else:
                                    tma_q_sl = bz * _cutlass.Int32(self.num_heads) + tma_by

                                tma_has_next = _cutlass.Int32(0)
                                tma_qt1_tma = q_tile_base_tma + tma_qp
                                tma_by1 = tma_by + _cutlass.Int32(1)
                                if tma_g_loc + _cutlass.Int32(1) < _cutlass.Int32(self.g_sub):
                                    tma_has_next = _cutlass.Int32(1)
                                elif tma_q_step + _cutlass.Int32(1) < num_active_qp:
                                    tma_has_next = _cutlass.Int32(1)
                                    tma_qt1_tma = q_tile_base_tma + _cutlass.Int32(
                                        sActiveQp[tma_q_step + _cutlass.Int32(1)]
                                    )
                                    tma_by1 = g_base
                                if _cutlass.const_expr(self.is_bshd):
                                    tma_q_sl1 = tma_by1
                                else:
                                    tma_q_sl1 = bz * _cutlass.Int32(self.num_heads) + tma_by1

                                # 1. dO_mn[cur] for dV0 + dV1
                                tma_gdOmn_h = tma_tensor_domn[None, None, tma_q_sl]
                                for tma_vh in _cutlass.range_constexpr(self.num_dv_halves):
                                    tma_gdOmn_vh = _cute.local_tile(tma_gdOmn_h, (self.bm_tile, self.bk), (tma_vh, None))
                                    tma_tCgdOmn = tma_thr_mn.partition_B(tma_gdOmn_vh)
                                    tma_tBsdOmn, tma_tBgdOmn = _cpasync.tma_partition(
                                        tma_atom_domn,
                                        0,
                                        _cute.make_layout(1),
                                        tma_sQdOmn_grp,
                                        _cute.group_modes(tma_tCgdOmn, 0, 3),
                                    )
                                    for tma_qs0 in _cutlass.range_constexpr(2):
                                        pipe_qdok.producer_acquire(tma_qdok_prod)
                                        tma_bar_domn = pipe_qdok.producer_get_barrier(tma_qdok_prod)
                                        _cute.copy(
                                            tma_atom_domn,
                                            tma_tBgdOmn[None, tma_q_sub0 + _cutlass.Int32(tma_qs0)],
                                            tma_tBsdOmn[None, tma_qdok_prod.index],
                                            tma_bar_ptr=tma_bar_domn,
                                        )
                                        tma_qdok_prod.advance()

                                # 2. Lookahead Q_k[next] for ST[next]
                                if tma_has_next != _cutlass.Int32(0):
                                    tma_gQk1 = _cute.local_tile(
                                        tma_tensor_qk[None, None, tma_q_sl1],
                                        (self.bm_tile, self.bk),
                                        (tma_qt1_tma, None),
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
                                        pipe_qdok.producer_acquire(tma_qdok_prod)
                                        tma_bar_qk1 = pipe_qdok.producer_get_barrier(tma_qdok_prod)
                                        _cute.copy(
                                            tma_atom_qk,
                                            tma_tBgQk1[None, tma_kk1],
                                            tma_tBsQk1[None, tma_qdok_prod.index],
                                            tma_bar_ptr=tma_bar_qk1,
                                        )
                                        tma_qdok_prod.advance()

                                # 3. Q_mn[cur] for dK0 + dK1
                                tma_gQmn_h = tma_tensor_qmn[None, None, tma_q_sl]
                                for tma_dh in _cutlass.range_constexpr(self.num_dk_halves):
                                    tma_gQmn_dh = _cute.local_tile(tma_gQmn_h, (self.bm_tile, self.bk), (tma_dh, None))
                                    tma_tCgQmn = tma_thr_mn.partition_B(tma_gQmn_dh)
                                    tma_tBsQmn, tma_tBgQmn = _cpasync.tma_partition(
                                        tma_atom_qmn,
                                        0,
                                        _cute.make_layout(1),
                                        tma_sQdOmn_grp,
                                        _cute.group_modes(tma_tCgQmn, 0, 3),
                                    )
                                    for tma_qs1 in _cutlass.range_constexpr(2):
                                        pipe_qdok.producer_acquire(tma_qdok_prod)
                                        tma_bar_qmn = pipe_qdok.producer_get_barrier(tma_qdok_prod)
                                        _cute.copy(
                                            tma_atom_qmn,
                                            tma_tBgQmn[None, tma_q_sub0 + _cutlass.Int32(tma_qs1)],
                                            tma_tBsQmn[None, tma_qdok_prod.index],
                                            tma_bar_ptr=tma_bar_qmn,
                                        )
                                        tma_qdok_prod.advance()

                                # 4. Lookahead dO_k[next] for dPT[next]
                                if tma_has_next != _cutlass.Int32(0):
                                    tma_gdOk1 = _cute.local_tile(
                                        tma_tensor_dok[None, None, tma_q_sl1],
                                        (self.bm_tile, self.bk),
                                        (tma_qt1_tma, None),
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
                                        pipe_qdok.producer_acquire(tma_qdok_prod)
                                        tma_bar_dok1 = pipe_qdok.producer_get_barrier(tma_qdok_prod)
                                        _cute.copy(
                                            tma_atom_dok,
                                            tma_tBgdOk1[None, tma_kv1],
                                            tma_tBsdOk1[None, tma_qdok_prod.index],
                                            tma_bar_ptr=tma_bar_dok1,
                                        )
                                        tma_qdok_prod.advance()

                elif warp_idx == _cutlass.Int32(self.mma_warp_id):
                    if is_leader_cta & (total_iters > _cutlass.Int32(0)):
                        mma_kv_cons = _cu_pipe.make_pipeline_state(
                            _cu_pipe.PipelineUserType.Consumer, self.num_k_qk + self.num_k_v
                        )
                        mma_qdok_cons = _cu_pipe.make_pipeline_state(
                            _cu_pipe.PipelineUserType.Consumer, self.num_qdo_bufs
                        )
                        mma_st_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        mma_dpt_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        mma_dv_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        mma_dv1_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        mma_dk_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        mma_ptdst_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        mma_sdst_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)

                        mma_tCrK = tiled_mma_k_zero.make_fragment_A(sK)
                        mma_tCrV = tiled_mma_k_zero.make_fragment_A(sV)
                        mma_tCrQdOk = tiled_mma_k_zero.make_fragment_B(sQdOk)
                        mma_tCrPT = tiled_mma_mn_zero.make_fragment_A(sPT)
                        mma_tCrdST = mma_tCrPT
                        mma_tCrQdOmn = tiled_mma_mn_zero.make_fragment_B(sQdOmn)
                        mma_num_k_blocks = _cute.size(mma_tCrK, mode=[2])

                        mma_tCt_st = tCt_acc_staged[None, None, None, 0]
                        mma_tCt_dpt = tCt_acc_staged[None, None, None, 1]

                        for _mma_s in _cutlass.range_constexpr(self.num_k_qk + self.num_k_v):
                            pipe_kv.consumer_wait(mma_kv_cons)
                            mma_kv_cons.advance()

                        pipe_dk.producer_acquire(mma_dk_prod)
                        pipe_dv.producer_acquire(mma_dv_prod)
                        pipe_dv1.producer_acquire(mma_dv1_prod)

                        # Prologue: ST[0] -> Stage 0, dPT[0] -> Stage 1
                        pipe_st.producer_acquire(mma_st_prod)
                        for mma_kk0 in _cutlass.range_constexpr(self.num_k_qk):
                            pipe_qdok.consumer_wait(mma_qdok_cons)
                            mma_tCrK_0 = mma_tCrK[None, None, None, mma_kk0]
                            mma_tCrQk_0 = mma_tCrQdOk[None, None, None, mma_qdok_cons.index]
                            if _cutlass.const_expr(mma_kk0 == 0):
                                _cute.gemm(
                                    tiled_mma_k_zero,
                                    mma_tCt_st,
                                    mma_tCrK_0[None, None, 0],
                                    mma_tCrQk_0[None, None, 0],
                                    mma_tCt_st,
                                )
                                for mma_ki0a in _cutlass.range_constexpr(1, mma_num_k_blocks):
                                    _cute.gemm(
                                        tiled_mma_k_acc,
                                        mma_tCt_st,
                                        mma_tCrK_0[None, None, mma_ki0a],
                                        mma_tCrQk_0[None, None, mma_ki0a],
                                        mma_tCt_st,
                                    )
                            else:
                                for mma_ki0b in _cutlass.range_constexpr(mma_num_k_blocks):
                                    _cute.gemm(
                                        tiled_mma_k_acc,
                                        mma_tCt_st,
                                        mma_tCrK_0[None, None, mma_ki0b],
                                        mma_tCrQk_0[None, None, mma_ki0b],
                                        mma_tCt_st,
                                    )
                            pipe_qdok.consumer_release(mma_qdok_cons)
                            mma_qdok_cons.advance()
                        pipe_st.producer_commit(mma_st_prod)
                        mma_st_prod.advance()

                        pipe_dpt.producer_acquire(mma_dpt_prod)
                        for mma_kv0 in _cutlass.range_constexpr(self.num_k_v):
                            pipe_qdok.consumer_wait(mma_qdok_cons)
                            mma_tCrV_0 = mma_tCrV[None, None, None, mma_kv0]
                            mma_tCrdOk_0 = mma_tCrQdOk[None, None, None, mma_qdok_cons.index]
                            if _cutlass.const_expr(mma_kv0 == 0):
                                _cute.gemm(
                                    tiled_mma_k_zero,
                                    mma_tCt_dpt,
                                    mma_tCrV_0[None, None, 0],
                                    mma_tCrdOk_0[None, None, 0],
                                    mma_tCt_dpt,
                                )
                                for mma_ki0c in _cutlass.range_constexpr(1, mma_num_k_blocks):
                                    _cute.gemm(
                                        tiled_mma_k_acc,
                                        mma_tCt_dpt,
                                        mma_tCrV_0[None, None, mma_ki0c],
                                        mma_tCrdOk_0[None, None, mma_ki0c],
                                        mma_tCt_dpt,
                                    )
                            else:
                                for mma_ki0d in _cutlass.range_constexpr(mma_num_k_blocks):
                                    _cute.gemm(
                                        tiled_mma_k_acc,
                                        mma_tCt_dpt,
                                        mma_tCrV_0[None, None, mma_ki0d],
                                        mma_tCrdOk_0[None, None, mma_ki0d],
                                        mma_tCt_dpt,
                                    )
                            pipe_qdok.consumer_release(mma_qdok_cons)
                            mma_qdok_cons.advance()
                        pipe_dpt.producer_commit(mma_dpt_prod)
                        mma_dpt_prod.advance()

                        for mma_idx in _cutlass.range(0, total_iters):
                            _mw_qsa_pfull(pt_full_u32, _cutlass.Uint32(mma_idx & _cutlass.Int32(1)))
                            pipe_ptdst_done.producer_acquire(mma_ptdst_prod)

                            # GEMM 3a: dV0[idx] -> Stage 0, commit pipe_dv IMMEDIATELY for WG2!
                            for mma_qs_v0 in _cutlass.range_constexpr(2):
                                pipe_qdok.consumer_wait(mma_qdok_cons)
                                mma_tCrPT_v0 = mma_tCrPT[None, None, None, mma_qs_v0]
                                mma_tCrdOmn_v0 = mma_tCrQdOmn[None, None, None, mma_qdok_cons.index]
                                if _cutlass.const_expr(mma_qs_v0 == 0):
                                    _cute.gemm(
                                        tiled_mma_mn_zero,
                                        mma_tCt_st,
                                        mma_tCrPT_v0[None, None, 0],
                                        mma_tCrdOmn_v0[None, None, 0],
                                        mma_tCt_st,
                                    )
                                    for mma_ki_v0a in _cutlass.range_constexpr(1, mma_num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_mn_acc,
                                            mma_tCt_st,
                                            mma_tCrPT_v0[None, None, mma_ki_v0a],
                                            mma_tCrdOmn_v0[None, None, mma_ki_v0a],
                                            mma_tCt_st,
                                        )
                                else:
                                    for mma_ki_v0b in _cutlass.range_constexpr(mma_num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_mn_acc,
                                            mma_tCt_st,
                                            mma_tCrPT_v0[None, None, mma_ki_v0b],
                                            mma_tCrdOmn_v0[None, None, mma_ki_v0b],
                                            mma_tCt_st,
                                        )
                                pipe_qdok.consumer_release(mma_qdok_cons)
                                mma_qdok_cons.advance()
                            pipe_dv.producer_commit(mma_dv_prod)
                            mma_dv_prod.advance()

                            # Stage 1 released early by WG0+WG1 right after Ld32x32b.x32 of dPT[idx] (0c wait!)
                            pipe_dpt.producer_acquire(mma_dpt_prod)

                            # GEMM 3b: dV1[idx] -> Stage 1, commit pipe_dv1 for WG0+WG1 (drains during ST[idx+1]!)
                            for mma_qs_v1 in _cutlass.range_constexpr(2):
                                pipe_qdok.consumer_wait(mma_qdok_cons)
                                mma_tCrPT_v1 = mma_tCrPT[None, None, None, mma_qs_v1]
                                mma_tCrdOmn_v1 = mma_tCrQdOmn[None, None, None, mma_qdok_cons.index]
                                if _cutlass.const_expr(mma_qs_v1 == 0):
                                    _cute.gemm(
                                        tiled_mma_mn_zero,
                                        mma_tCt_dpt,
                                        mma_tCrPT_v1[None, None, 0],
                                        mma_tCrdOmn_v1[None, None, 0],
                                        mma_tCt_dpt,
                                    )
                                    for mma_ki_v1a in _cutlass.range_constexpr(1, mma_num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_mn_acc,
                                            mma_tCt_dpt,
                                            mma_tCrPT_v1[None, None, mma_ki_v1a],
                                            mma_tCrdOmn_v1[None, None, mma_ki_v1a],
                                            mma_tCt_dpt,
                                        )
                                else:
                                    for mma_ki_v1b in _cutlass.range_constexpr(mma_num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_mn_acc,
                                            mma_tCt_dpt,
                                            mma_tCrPT_v1[None, None, mma_ki_v1b],
                                            mma_tCrdOmn_v1[None, None, mma_ki_v1b],
                                            mma_tCt_dpt,
                                        )
                                pipe_qdok.consumer_release(mma_qdok_cons)
                                mma_qdok_cons.advance()
                            pipe_dv1.producer_commit(mma_dv1_prod)
                            mma_dv1_prod.advance()

                            # sP is now 100% FREE for WG0+WG1 to overwrite in-place with packed dS[idx] during ST[idx+1]!
                            pipe_ptdst_done.producer_commit(mma_ptdst_prod)
                            mma_ptdst_prod.advance()

                            # LOOKAHEAD GEMM 1: ST[idx+1] -> Stage 0 (WG2 drained dV0 during dV1 -> 0c wait!)
                            if mma_idx + _cutlass.Int32(1) < total_iters:
                                pipe_dv.producer_acquire(mma_dv_prod)
                                pipe_st.producer_acquire(mma_st_prod)
                                for mma_kk_n in _cutlass.range_constexpr(self.num_k_qk):
                                    pipe_qdok.consumer_wait(mma_qdok_cons)
                                    mma_tCrK_n = mma_tCrK[None, None, None, mma_kk_n]
                                    mma_tCrQk_n = mma_tCrQdOk[None, None, None, mma_qdok_cons.index]
                                    if _cutlass.const_expr(mma_kk_n == 0):
                                        _cute.gemm(
                                            tiled_mma_k_zero,
                                            mma_tCt_st,
                                            mma_tCrK_n[None, None, 0],
                                            mma_tCrQk_n[None, None, 0],
                                            mma_tCt_st,
                                        )
                                        for mma_ki_na in _cutlass.range_constexpr(1, mma_num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                mma_tCt_st,
                                                mma_tCrK_n[None, None, mma_ki_na],
                                                mma_tCrQk_n[None, None, mma_ki_na],
                                                mma_tCt_st,
                                            )
                                    else:
                                        for mma_ki_nb in _cutlass.range_constexpr(mma_num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                mma_tCt_st,
                                                mma_tCrK_n[None, None, mma_ki_nb],
                                                mma_tCrQk_n[None, None, mma_ki_nb],
                                                mma_tCt_st,
                                            )
                                    pipe_qdok.consumer_release(mma_qdok_cons)
                                    mma_qdok_cons.advance()
                                pipe_st.producer_commit(mma_st_prod)
                                mma_st_prod.advance()

                            # Step B Phase 2 finished writing dS[idx] into sP during ST[idx+1] (~1,300c ago -> 0c wait!)
                            _mw_qsa_dstfull(dst_full_u32, _cutlass.Uint32(mma_idx & _cutlass.Int32(1)))

                            # GEMM 4: dK0/dK1[idx] += dST[idx] @ Q[idx] -> persistent stages 2 & 3
                            pipe_sdst_done.producer_acquire(mma_sdst_prod)
                            for mma_dh in _cutlass.range_constexpr(self.num_dk_halves):
                                mma_tCt_dk_d = tCt_acc_staged[None, None, None, _cutlass.Int32(2 + mma_dh)]
                                for mma_qs_k in _cutlass.range_constexpr(2):
                                    pipe_qdok.consumer_wait(mma_qdok_cons)
                                    mma_tCrdST_d = mma_tCrdST[None, None, None, mma_qs_k]
                                    mma_tCrQmn_d = mma_tCrQdOmn[None, None, None, mma_qdok_cons.index]
                                    if (mma_idx == _cutlass.Int32(0)) & _cutlass.const_expr(mma_qs_k == 0):
                                        _cute.gemm(
                                            tiled_mma_mn_zero,
                                            mma_tCt_dk_d,
                                            mma_tCrdST_d[None, None, 0],
                                            mma_tCrQmn_d[None, None, 0],
                                            mma_tCt_dk_d,
                                        )
                                        for mma_ki_k0 in _cutlass.range_constexpr(1, mma_num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                mma_tCt_dk_d,
                                                mma_tCrdST_d[None, None, mma_ki_k0],
                                                mma_tCrQmn_d[None, None, mma_ki_k0],
                                                mma_tCt_dk_d,
                                            )
                                    else:
                                        for mma_ki_k1 in _cutlass.range_constexpr(mma_num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                mma_tCt_dk_d,
                                                mma_tCrdST_d[None, None, mma_ki_k1],
                                                mma_tCrQmn_d[None, None, mma_ki_k1],
                                                mma_tCt_dk_d,
                                            )
                                    pipe_qdok.consumer_release(mma_qdok_cons)
                                    mma_qdok_cons.advance()
                            pipe_sdst_done.producer_commit(mma_sdst_prod)
                            mma_sdst_prod.advance()

                            # LOOKAHEAD GEMM 2: dPT[idx+1] -> Stage 1 (pipe_dpt already acquired before dV1;
                            # WG0+WG1 finished draining dV1 ~2,600c ago -> 0c wait!)
                            if mma_idx + _cutlass.Int32(1) < total_iters:
                                pipe_dv1.producer_acquire(mma_dv1_prod)
                                for mma_kv_n in _cutlass.range_constexpr(self.num_k_v):
                                    pipe_qdok.consumer_wait(mma_qdok_cons)
                                    mma_tCrV_n = mma_tCrV[None, None, None, mma_kv_n]
                                    mma_tCrdOk_n = mma_tCrQdOk[None, None, None, mma_qdok_cons.index]
                                    if _cutlass.const_expr(mma_kv_n == 0):
                                        _cute.gemm(
                                            tiled_mma_k_zero,
                                            mma_tCt_dpt,
                                            mma_tCrV_n[None, None, 0],
                                            mma_tCrdOk_n[None, None, 0],
                                            mma_tCt_dpt,
                                        )
                                        for mma_ki_nc in _cutlass.range_constexpr(1, mma_num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                mma_tCt_dpt,
                                                mma_tCrV_n[None, None, mma_ki_nc],
                                                mma_tCrdOk_n[None, None, mma_ki_nc],
                                                mma_tCt_dpt,
                                            )
                                    else:
                                        for mma_ki_nd in _cutlass.range_constexpr(mma_num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                mma_tCt_dpt,
                                                mma_tCrV_n[None, None, mma_ki_nd],
                                                mma_tCrdOk_n[None, None, mma_ki_nd],
                                                mma_tCt_dpt,
                                            )
                                    pipe_qdok.consumer_release(mma_qdok_cons)
                                    mma_qdok_cons.advance()
                                pipe_dpt.producer_commit(mma_dpt_prod)
                                mma_dpt_prod.advance()

                        pipe_dk.producer_commit(mma_dk_prod)
                        mma_dk_prod.advance()

            elif warp_idx < _cutlass.Int32(8):
                # ---- Symmetric zero-spill WG0 (cols 0..63, dV1[128:192], dK[0:64,128:192]) &
                #      WG1 (cols 64..127, dV1[192:256], dK[64:128,192:256]) ----
                if _cutlass.const_expr(_REG_INC is not None):
                    _REG_INC(self.reg_wg0)

                m2_half_id = warp_idx >> _cutlass.Int32(2)
                m2_tidx = tidx - (m2_half_id << _cutlass.Int32(7))
                m2_col_half_off = m2_half_id * _cutlass.Int32(64)
                m2_col16_base = m2_half_id * _cutlass.Int32(4)
                m2_col32_base = m2_half_id * _cutlass.Int32(2)
                m2_lse_ok_base = m2_half_id * _cutlass.Int32(2)

                m2_st_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                m2_dpt_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                m2_ptdst_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                m2_sdst_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                m2_dv1_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                m2_dk_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)

                m2_sample = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                if _cutlass.const_expr(self.use_fa4_x32):
                    m2_sub32 = _cute.local_tile(m2_sample, (self.bn_cta, 32), (0, 0))
                    m2_atom_t2r = _cute.make_copy_atom(
                        _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x32, pack=_tcgen05.Pack.NONE),
                        _cutlass.Float32,
                    )
                    m2_tiled_t2r = _tcgen05.make_tmem_copy(m2_atom_t2r, m2_sub32)
                    m2_thr_t2r = m2_tiled_t2r.get_slice(m2_tidx)
                    m2_c_sub32 = _cute.make_identity_tensor((self.bn_cta, 32))
                    m2_tDc = m2_thr_t2r.partition_D(m2_c_sub32)
                    m2_row_loc = m2_tDc[0][0]
                    # FA4 Mode 2 layout: 64 dV1 acc + 32 tmp (96 regs in Step A/C; +32 ds_pack ONLY in Step B!)
                    m2_tDr_tmp = _cute.make_rmem_tensor(m2_tDc.shape, _cutlass.Float32)
                    m2_ds_pack = _cute.make_rmem_tensor(m2_tDc.shape, _cutlass.Float32)
                    m2_acc0 = _cute.make_rmem_tensor(m2_tDc.shape, _cutlass.Float32)
                    m2_acc1 = _cute.make_rmem_tensor(m2_tDc.shape, _cutlass.Float32)
                    m2_acc0.fill(_cutlass.Float32(0.0))
                    m2_acc1.fill(_cutlass.Float32(0.0))
                else:
                    m2_sub16 = _cute.local_tile(m2_sample, (self.bn_cta, 16), (0, 0))
                    m2_atom_t2r = _cute.make_copy_atom(
                        _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x16, pack=_tcgen05.Pack.NONE),
                        _cutlass.Float32,
                    )
                    m2_tiled_t2r = _tcgen05.make_tmem_copy(m2_atom_t2r, m2_sub16)
                    m2_thr_t2r = m2_tiled_t2r.get_slice(m2_tidx)
                    m2_c_sub16 = _cute.make_identity_tensor((self.bn_cta, 16))
                    m2_tDc = m2_thr_t2r.partition_D(m2_c_sub16)
                    m2_row_loc = m2_tDc[0][0]
                    # 64 FP32 dV1 acc (4x16) + 32 packed dS (2x16) + 16 tmp = 112 tensor regs (0 spills in 152 cap!)
                    m2_tDr_tmp = _cute.make_rmem_tensor(m2_tDc.shape, _cutlass.Float32)
                    m2_dsp0 = _cute.make_rmem_tensor(m2_tDc.shape, _cutlass.Float32)
                    m2_dsp1 = _cute.make_rmem_tensor(m2_tDc.shape, _cutlass.Float32)
                    m2_acc0 = _cute.make_rmem_tensor(m2_tDc.shape, _cutlass.Float32)
                    m2_acc1 = _cute.make_rmem_tensor(m2_tDc.shape, _cutlass.Float32)
                    m2_acc2 = _cute.make_rmem_tensor(m2_tDc.shape, _cutlass.Float32)
                    m2_acc3 = _cute.make_rmem_tensor(m2_tDc.shape, _cutlass.Float32)
                    m2_acc0.fill(_cutlass.Float32(0.0))
                    m2_acc1.fill(_cutlass.Float32(0.0))
                    m2_acc2.fill(_cutlass.Float32(0.0))
                    m2_acc3.fill(_cutlass.Float32(0.0))

                m2_sP_base = _cutlass.Uint32(sPT.iterator.toint())
                m2_sE_base = m2_sP_base + _cutlass.Uint32(m2_half_id) * _cutlass.Uint32(16384)
                m2_sP_row = m2_sE_base + _cutlass.Uint32(m2_row_loc) * _cutlass.Uint32(128)
                m2_sP_sw = (m2_sP_row >> _cutlass.Uint32(7)) & _cutlass.Uint32(7)

                m2_my_k = my_k_base + m2_row_loc
                m2_scale_l2 = _cutlass.Float32(self.scale_log2e)
                m2_seq_q = _cutlass.Int32(self.q_len)
                m2_seq_k = _cutlass.Int32(self.kv_len)
                m2_lane_id = m2_tidx & _cutlass.Int32(31)

                # Warp-uniform 64-bit base pointers (drops 3-D mask & 2-D LSE/Delta descriptors from live regs!)
                m2_use_hi_init = m2_row_loc >> _cutlass.Int32(6)
                m2_is_hi_init = (m2_row_loc >> _cutlass.Int32(5)) & _cutlass.Int32(1)
                m2_mask_row_bytes = (
                    (_cutlass.Int64(bi) * _cutlass.Int64(self.tiles_128) + _cutlass.Int64(my_kx_safe))
                    * _cutlass.Int64(self.q_len)
                    * _cutlass.Int64(8)
                ) + _cutlass.Int64(m2_is_hi_init << _cutlass.Int32(2))
                m2_mask_base_i64 = _cutlass.Int64(mMaskLo.iterator.toint()) + m2_mask_row_bytes
                if m2_use_hi_init != _cutlass.Int32(0):
                    m2_mask_base_i64 = _cutlass.Int64(mMaskHi.iterator.toint()) + m2_mask_row_bytes
                m2_lse_gbase_i64 = _cutlass.Int64(mLSE.iterator.toint()) + _cutlass.Int64(
                    bz * _cutlass.Int32(self.num_heads) + g_base
                ) * _cutlass.Int64(self.q_len * 4)
                m2_delta_gbase_i64 = _cutlass.Int64(mDelta.iterator.toint()) + _cutlass.Int64(
                    bz * _cutlass.Int32(self.num_heads) + g_base
                ) * _cutlass.Int64(self.q_len * 4)

                m2_my_k_safe = m2_my_k
                if m2_my_k_safe >= m2_seq_k:
                    m2_my_k_safe = _cutlass.Int32(0)
                m2_row_ok = m2_my_k < m2_seq_k
                if _cutlass.const_expr(self.has_key_valid):
                    m2_row_ok = m2_row_ok & (mKeyValid[bz, m2_my_k_safe] != _cutlass.Int32(0))
                m2_my_kv_seg = _cutlass.Int32(0)
                if _cutlass.const_expr(self.has_segments):
                    m2_my_kv_seg = mKVSeg[bz, m2_my_k_safe]
                    m2_row_ok = m2_row_ok & (m2_my_kv_seg >= _cutlass.Int32(0))
                m2_my_kv_pos = _cutlass.Int32(0)
                if _cutlass.const_expr(self.need_kv_pos):
                    m2_my_kv_pos = mKVPos[bz, m2_my_k_safe]

                m2_tCt_st_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                m2_tCt_dpt_2d = tCt_acc_staged[None, None, None, 1][(None, None), 0, 0]
                m2_idx = _cutlass.Int32(0)

                for m2_q_step in _cutlass.range(0, num_active_qp):
                    m2_qp = _cutlass.Int32(sActiveQp[m2_q_step])
                    m2_q_base = m2_qp * _cutlass.Int32(self.bm_tile)
                    m2_qi_lo = m2_q_base + m2_col_half_off + m2_lane_id
                    m2_qi_hi = m2_qi_lo + _cutlass.Int32(32)
                    m2_qr_lo = bz * m2_seq_q + m2_qi_lo
                    m2_qr_hi = bz * m2_seq_q + m2_qi_hi

                    # 1-time 32x32 bit-transpose per active Q-pair (amortized over g_sub heads!):
                    # Single _ldg32_nc_u32 per half + 5-stage warp-shuffle butterfly (~40c, 0 ballots!).
                    m2_raw_lo = _cutlass.Uint32(0)
                    m2_raw_hi = _cutlass.Uint32(0)
                    m2_qseg_lo = _cutlass.Int32(-1)
                    m2_qseg_hi = _cutlass.Int32(-1)
                    m2_qpos_lo = _cutlass.Int32(-1)
                    m2_qpos_hi = _cutlass.Int32(-1)
                    if (m2_qi_lo < m2_seq_q) & (my_kx < tiles_i32):
                        m2_qok_lo = _cutlass.Int32(1)
                        if _cutlass.const_expr(self.has_segments):
                            m2_qseg_lo = mQSeg[m2_qr_lo]
                            if m2_qseg_lo < _cutlass.Int32(0):
                                m2_qok_lo = _cutlass.Int32(0)
                        if _cutlass.const_expr(self.need_kv_pos):
                            m2_qpos_lo = mQPos[m2_qr_lo]
                        if m2_qok_lo != _cutlass.Int32(0):
                            m2_raw_lo = _ldg32_nc_u32(m2_mask_base_i64 + _cutlass.Int64(m2_qi_lo) * _cutlass.Int64(8))
                    if (m2_qi_hi < m2_seq_q) & (my_kx < tiles_i32):
                        m2_qok_hi = _cutlass.Int32(1)
                        if _cutlass.const_expr(self.has_segments):
                            m2_qseg_hi = mQSeg[m2_qr_hi]
                            if m2_qseg_hi < _cutlass.Int32(0):
                                m2_qok_hi = _cutlass.Int32(0)
                        if _cutlass.const_expr(self.need_kv_pos):
                            m2_qpos_hi = mQPos[m2_qr_hi]
                        if m2_qok_hi != _cutlass.Int32(0):
                            m2_raw_hi = _ldg32_nc_u32(m2_mask_base_i64 + _cutlass.Int64(m2_qi_hi) * _cutlass.Int64(8))

                    m2_qm_lo_qp = _cutlass.Uint32(0)
                    m2_qm_hi_qp = _cutlass.Uint32(0)
                    if _cutlass.const_expr((not self.has_segments) and (not self.need_kv_pos)):
                        m2_qm_lo_qp = _bit_transpose_32x32_u32(m2_raw_lo, m2_lane_id)
                        m2_qm_hi_qp = _bit_transpose_32x32_u32(m2_raw_hi, m2_lane_id)
                    else:
                        for m2_rb in _cutlass.range_constexpr(32):
                            m2_bit_m = _cutlass.Uint32(1 << m2_rb)
                            m2_bl = _cutlass.Int32(0)
                            if (m2_raw_lo & m2_bit_m) != _cutlass.Uint32(0):
                                m2_bl = _cutlass.Int32(1)
                            m2_bh = _cutlass.Int32(0)
                            if (m2_raw_hi & m2_bit_m) != _cutlass.Uint32(0):
                                m2_bh = _cutlass.Int32(1)
                            if _cutlass.const_expr(self.has_segments):
                                m2_ks_r = _SHFL_I32[m2_rb](m2_my_kv_seg)
                                if m2_qseg_lo != m2_ks_r:
                                    m2_bl = _cutlass.Int32(0)
                                if m2_qseg_hi != m2_ks_r:
                                    m2_bh = _cutlass.Int32(0)
                            if _cutlass.const_expr(self.need_kv_pos):
                                m2_kp_r = _SHFL_I32[m2_rb](m2_my_kv_pos)
                                if m2_kp_r > m2_qpos_lo:
                                    m2_bl = _cutlass.Int32(0)
                                if m2_kp_r > m2_qpos_hi:
                                    m2_bh = _cutlass.Int32(0)
                            m2_bm_l = _vote_ballot_u32(m2_bl)
                            m2_bm_h = _vote_ballot_u32(m2_bh)
                            if m2_lane_id == _cutlass.Int32(m2_rb):
                                m2_qm_lo_qp = m2_bm_l
                                m2_qm_hi_qp = m2_bm_h
                    m2_qm_lo_row = _cutlass.Uint32(0)
                    m2_qm_hi_row = _cutlass.Uint32(0)
                    if m2_row_ok:
                        m2_qm_lo_row = m2_qm_lo_qp
                        m2_qm_hi_row = m2_qm_hi_qp

                    for m2_g_loc in _cutlass.range(0, self.g_sub):
                        m2_g_byte_off = _cutlass.Int64(m2_g_loc) * _cutlass.Int64(self.q_len * 4)

                        # 100% Coalesced (B*Hq, Q) SMEM broadcast for sL, sD, sLseOk (overlaps dK[idx-1] MMA!)
                        if m2_tidx < _cutlass.Int32(64):
                            m2_qi_l = m2_q_base + m2_col_half_off + m2_tidx
                            m2_nl = _cutlass.Float32(0.0)
                            m2_lok = _cutlass.Int32(0)
                            if m2_qi_l < m2_seq_q:
                                m2_lr = _ldg32_nc_f32(
                                    m2_lse_gbase_i64 + m2_g_byte_off + _cutlass.Int64(m2_qi_l) * _cutlass.Int64(4)
                                )
                                if m2_lr > _cutlass.Float32(-1.0e29):
                                    m2_nl = _cutlass.Float32(0.0) - m2_lr
                                    m2_lok = _cutlass.Int32(1)
                            sL[m2_col_half_off + m2_tidx] = m2_nl
                            m2_lok_bm = _vote_ballot_u32(m2_lok)
                            if m2_lane_id == _cutlass.Int32(0):
                                sLseOk[m2_lse_ok_base + (m2_tidx >> _cutlass.Int32(5))] = m2_lok_bm
                        else:
                            m2_di = m2_tidx - _cutlass.Int32(64)
                            m2_qi_d = m2_q_base + m2_col_half_off + m2_di
                            m2_dv = _cutlass.Float32(0.0)
                            if m2_qi_d < m2_seq_q:
                                m2_dv = _ldg32_nc_f32(
                                    m2_delta_gbase_i64 + m2_g_byte_off + _cutlass.Int64(m2_qi_d) * _cutlass.Int64(4)
                                )
                            sD[m2_col_half_off + m2_di] = m2_dv
                        if m2_half_id == _cutlass.Int32(0):
                            wg0_bar.arrive_and_wait()
                        else:
                            wg1_bar.arrive_and_wait()
                        m2_qm_lo = m2_qm_lo_row & sLseOk[m2_lse_ok_base]
                        m2_qm_hi = m2_qm_hi_row & sLseOk[m2_lse_ok_base + _cutlass.Int32(1)]

                        if _cutlass.const_expr(self.use_fa4_x32):
                            # ---- FA4 Mode 2 .x32 Path (m2_ds_pack 100% DEAD in Step A & Step C!) ----
                            pipe_st.consumer_wait(m2_st_cons)
                            m2_any2_bits = _cutlass.Int32(0)
                            for m2_c32 in _cutlass.range_constexpr(2):
                                m2_c_off = m2_col_half_off + _cutlass.Int32(m2_c32 * 32)
                                if _cutlass.const_expr(m2_c32 == 0):
                                    m2_m32 = m2_qm_lo
                                else:
                                    m2_m32 = m2_qm_hi
                                m2_any32 = _vote_ballot_nz_u32(m2_m32)
                                if m2_any32 != _cutlass.Uint32(0):
                                    m2_any2_bits = m2_any2_bits | _cutlass.Int32(1 << m2_c32)
                                    m2_tDt_st = m2_thr_t2r.partition_S(
                                        _cute.local_tile(
                                            m2_tCt_st_2d, (self.bn_cta, 32), (0, m2_col32_base + _cutlass.Int32(m2_c32))
                                        )
                                    )
                                    _cute.copy(m2_tiled_t2r, m2_tDt_st, m2_tDr_tmp)
                                    _cute.arch.fence_view_async_tmem_load()
                                if _cutlass.const_expr(m2_c32 == 1):
                                    pipe_st.consumer_release(m2_st_cons)
                                    m2_st_cons.advance()

                                # In-place pack 32 cols -> m2_tDr_tmp[0..15] (overlaps dK[idx-1] for c32==0!)
                                if m2_any32 == _cutlass.Uint32(0):
                                    for m2_zp in _cutlass.range_constexpr(16):
                                        m2_tDr_tmp[m2_zp] = _cutlass.Float32(0.0)
                                elif _vote_ballot_nz_u32(m2_m32 ^ _cutlass.Uint32(0xFFFFFFFF)) == _cutlass.Uint32(0):
                                    for m2_pf in _cutlass.range_constexpr(16):
                                        m2_bf = m2_pf * 2
                                        m2_cbf = m2_c_off + _cutlass.Int32(m2_bf)
                                        m2_ef0 = _exp2_f32(
                                            _fma_f32(m2_tDr_tmp[m2_bf + 0], m2_scale_l2, sL[m2_cbf + _cutlass.Int32(0)])
                                        )
                                        m2_ef1 = _exp2_f32(
                                            _fma_f32(m2_tDr_tmp[m2_bf + 1], m2_scale_l2, sL[m2_cbf + _cutlass.Int32(1)])
                                        )
                                        if _cutlass.const_expr(self.is_fp16):
                                            m2_tDr_tmp[m2_pf] = _pack2_f16_f32(m2_ef0, m2_ef1)
                                        else:
                                            m2_tDr_tmp[m2_pf] = _pack2_bf16_f32(m2_ef0, m2_ef1)
                                else:
                                    m2_mlo16 = m2_m32 & _cutlass.Uint32(0xFFFF)
                                    m2_mhi16 = m2_m32 >> _cutlass.Uint32(16)
                                    for m2_ps0 in _cutlass.range_constexpr(8):
                                        m2_bs0 = m2_ps0 * 2
                                        m2_cbs0 = m2_c_off + _cutlass.Int32(m2_bs0)
                                        if _cutlass.const_expr(self.is_fp16):
                                            m2_tDr_tmp[m2_ps0] = _MASKED_EXP2_PACK2_F16[m2_ps0](
                                                m2_tDr_tmp[m2_bs0 + 0],
                                                m2_tDr_tmp[m2_bs0 + 1],
                                                m2_scale_l2,
                                                sL[m2_cbs0 + _cutlass.Int32(0)],
                                                sL[m2_cbs0 + _cutlass.Int32(1)],
                                                m2_mlo16,
                                            )
                                        else:
                                            m2_tDr_tmp[m2_ps0] = _MASKED_EXP2_PACK2_BF16[m2_ps0](
                                                m2_tDr_tmp[m2_bs0 + 0],
                                                m2_tDr_tmp[m2_bs0 + 1],
                                                m2_scale_l2,
                                                sL[m2_cbs0 + _cutlass.Int32(0)],
                                                sL[m2_cbs0 + _cutlass.Int32(1)],
                                                m2_mlo16,
                                            )
                                    for m2_ps1 in _cutlass.range_constexpr(8):
                                        m2_bs1 = 16 + m2_ps1 * 2
                                        m2_cbs1 = m2_c_off + _cutlass.Int32(m2_bs1)
                                        if _cutlass.const_expr(self.is_fp16):
                                            m2_tDr_tmp[8 + m2_ps1] = _MASKED_EXP2_PACK2_F16[m2_ps1](
                                                m2_tDr_tmp[m2_bs1 + 0],
                                                m2_tDr_tmp[m2_bs1 + 1],
                                                m2_scale_l2,
                                                sL[m2_cbs1 + _cutlass.Int32(0)],
                                                sL[m2_cbs1 + _cutlass.Int32(1)],
                                                m2_mhi16,
                                            )
                                        else:
                                            m2_tDr_tmp[8 + m2_ps1] = _MASKED_EXP2_PACK2_BF16[m2_ps1](
                                                m2_tDr_tmp[m2_bs1 + 0],
                                                m2_tDr_tmp[m2_bs1 + 1],
                                                m2_scale_l2,
                                                sL[m2_cbs1 + _cutlass.Int32(0)],
                                                sL[m2_cbs1 + _cutlass.Int32(1)],
                                                m2_mhi16,
                                            )

                                if _cutlass.const_expr(m2_c32 == 0):
                                    if m2_idx >= _cutlass.Int32(1):
                                        pipe_sdst_done.consumer_wait(m2_sdst_cons)
                                        pipe_sdst_done.consumer_release(m2_sdst_cons)
                                        m2_sdst_cons.advance()

                                for m2_wp4 in _cutlass.range_constexpr(4):
                                    m2_wpb = m2_wp4 * 4
                                    _st_shared_v4_f32(
                                        m2_sP_row
                                        + ((_cutlass.Uint32(m2_c32 * 4 + m2_wp4) ^ m2_sP_sw) * _cutlass.Uint32(16)),
                                        m2_tDr_tmp[m2_wpb + 0],
                                        m2_tDr_tmp[m2_wpb + 1],
                                        m2_tDr_tmp[m2_wpb + 2],
                                        m2_tDr_tmp[m2_wpb + 3],
                                    )
                            _cute.arch.fence_view_async_shared()
                            if m2_half_id == _cutlass.Int32(0):
                                wg0_bar.arrive_and_wait()
                            else:
                                wg1_bar.arrive_and_wait()
                            if m2_tidx == _cutlass.Int32(0):
                                if is_leader_cta:
                                    _mbar_arrive_local_release_cta(pt_full_u32)
                                else:
                                    _mbar_arrive_cta0_release(pt_full_u32)

                            # Step B Phase 1 (50% early pipe_dpt release + hoisted sD + pipelined _ds2_ro!)
                            pipe_dpt.consumer_wait(m2_dpt_cons)
                            for m2_c32b in _cutlass.range_constexpr(2):
                                m2_any32b = m2_any2_bits & _cutlass.Int32(1 << m2_c32b)
                                if m2_any32b != _cutlass.Int32(0):
                                    m2_tDt_dpt = m2_thr_t2r.partition_S(
                                        _cute.local_tile(
                                            m2_tCt_dpt_2d,
                                            (self.bn_cta, 32),
                                            (0, m2_col32_base + _cutlass.Int32(m2_c32b)),
                                        )
                                    )
                                    _cute.copy(m2_tiled_t2r, m2_tDt_dpt, m2_tDr_tmp)
                                    _cute.arch.fence_view_async_tmem_load()
                                if _cutlass.const_expr(m2_c32b == 1):
                                    pipe_dpt.consumer_release(m2_dpt_cons)
                                    m2_dpt_cons.advance()

                                if m2_any32b == _cutlass.Int32(0):
                                    for m2_pz in _cutlass.range_constexpr(16):
                                        m2_ds_pack[m2_c32b * 16 + m2_pz] = _cutlass.Float32(0.0)
                                else:
                                    m2_dbase = m2_col_half_off + _cutlass.Int32(m2_c32b * 32)
                                    for m2_sd_r in _cutlass.range_constexpr(8):
                                        m2_sb_r = m2_sd_r * 4
                                        m2_sl_r = m2_dbase + _cutlass.Int32(m2_sb_r)
                                        m2_tDr_tmp[m2_sb_r + 0] = (
                                            m2_tDr_tmp[m2_sb_r + 0] - sD[m2_sl_r + _cutlass.Int32(0)]
                                        )
                                        m2_tDr_tmp[m2_sb_r + 1] = (
                                            m2_tDr_tmp[m2_sb_r + 1] - sD[m2_sl_r + _cutlass.Int32(1)]
                                        )
                                        m2_tDr_tmp[m2_sb_r + 2] = (
                                            m2_tDr_tmp[m2_sb_r + 2] - sD[m2_sl_r + _cutlass.Int32(2)]
                                        )
                                        m2_tDr_tmp[m2_sb_r + 3] = (
                                            m2_tDr_tmp[m2_sb_r + 3] - sD[m2_sl_r + _cutlass.Int32(3)]
                                        )
                                    for m2_chb in _cutlass.range_constexpr(4):
                                        m2_c8b = m2_c32b * 4 + m2_chb
                                        m2_p_chunk = m2_sP_row + (
                                            (_cutlass.Uint32(m2_c8b) ^ m2_sP_sw) * _cutlass.Uint32(16)
                                        )
                                        m2_bb = m2_chb * 8
                                        m2_pk = m2_c8b * 4
                                        if _cutlass.const_expr(self.is_fp16):
                                            m2_ds_pack[m2_pk + 0] = _ds2_from_spt_pack_ro_f16_f32(
                                                m2_p_chunk, m2_tDr_tmp[m2_bb + 0], m2_tDr_tmp[m2_bb + 1]
                                            )
                                            m2_ds_pack[m2_pk + 1] = _ds2_from_spt_pack_ro_f16_f32(
                                                m2_p_chunk + _cutlass.Uint32(4),
                                                m2_tDr_tmp[m2_bb + 2],
                                                m2_tDr_tmp[m2_bb + 3],
                                            )
                                            m2_ds_pack[m2_pk + 2] = _ds2_from_spt_pack_ro_f16_f32(
                                                m2_p_chunk + _cutlass.Uint32(8),
                                                m2_tDr_tmp[m2_bb + 4],
                                                m2_tDr_tmp[m2_bb + 5],
                                            )
                                            m2_ds_pack[m2_pk + 3] = _ds2_from_spt_pack_ro_f16_f32(
                                                m2_p_chunk + _cutlass.Uint32(12),
                                                m2_tDr_tmp[m2_bb + 6],
                                                m2_tDr_tmp[m2_bb + 7],
                                            )
                                        else:
                                            m2_ds_pack[m2_pk + 0] = _ds2_from_spt_pack_ro_bf16_f32(
                                                m2_p_chunk, m2_tDr_tmp[m2_bb + 0], m2_tDr_tmp[m2_bb + 1]
                                            )
                                            m2_ds_pack[m2_pk + 1] = _ds2_from_spt_pack_ro_bf16_f32(
                                                m2_p_chunk + _cutlass.Uint32(4),
                                                m2_tDr_tmp[m2_bb + 2],
                                                m2_tDr_tmp[m2_bb + 3],
                                            )
                                            m2_ds_pack[m2_pk + 2] = _ds2_from_spt_pack_ro_bf16_f32(
                                                m2_p_chunk + _cutlass.Uint32(8),
                                                m2_tDr_tmp[m2_bb + 4],
                                                m2_tDr_tmp[m2_bb + 5],
                                            )
                                            m2_ds_pack[m2_pk + 3] = _ds2_from_spt_pack_ro_bf16_f32(
                                                m2_p_chunk + _cutlass.Uint32(12),
                                                m2_tDr_tmp[m2_bb + 6],
                                                m2_tDr_tmp[m2_bb + 7],
                                            )

                            # Step B Phase 2: wait sP free from dV0+dV1, overwrite sP in-place, arrive dst_full!
                            pipe_ptdst_done.consumer_wait(m2_ptdst_cons)
                            pipe_ptdst_done.consumer_release(m2_ptdst_cons)
                            m2_ptdst_cons.advance()
                            for m2_w8 in _cutlass.range_constexpr(8):
                                m2_wb = m2_w8 * 4
                                _st_shared_v4_f32(
                                    m2_sP_row + ((_cutlass.Uint32(m2_w8) ^ m2_sP_sw) * _cutlass.Uint32(16)),
                                    m2_ds_pack[m2_wb + 0],
                                    m2_ds_pack[m2_wb + 1],
                                    m2_ds_pack[m2_wb + 2],
                                    m2_ds_pack[m2_wb + 3],
                                )
                            _cute.arch.fence_view_async_shared()
                            if m2_half_id == _cutlass.Int32(0):
                                wg0_bar.arrive_and_wait()
                            else:
                                wg1_bar.arrive_and_wait()
                            if m2_tidx == _cutlass.Int32(0):
                                if is_leader_cta:
                                    _mbar_arrive_local_release_cta(dst_full_u32)
                                else:
                                    _mbar_arrive_cta0_release(dst_full_u32)

                            # Step C: drain dV1 via 2x Ld32x32b.x32 (m2_ds_pack 100% DEAD -> 96 regs!)
                            pipe_dv1.consumer_wait(m2_dv1_cons)
                            for m2_v32 in _cutlass.range_constexpr(2):
                                m2_tDt_v = m2_thr_t2r.partition_S(
                                    _cute.local_tile(
                                        m2_tCt_dpt_2d, (self.bn_cta, 32), (0, m2_col32_base + _cutlass.Int32(m2_v32))
                                    )
                                )
                                _cute.copy(m2_tiled_t2r, m2_tDt_v, m2_tDr_tmp)
                                _cute.arch.fence_view_async_tmem_load()
                                if _cutlass.const_expr(m2_v32 == 1):
                                    pipe_dv1.consumer_release(m2_dv1_cons)
                                    m2_dv1_cons.advance()
                                if _cutlass.const_expr(m2_v32 == 0):
                                    for m2_jg0 in _cutlass.range_constexpr(8):
                                        m2_jb0 = m2_jg0 * 4
                                        m2_acc0[m2_jb0 + 0] = m2_acc0[m2_jb0 + 0] + m2_tDr_tmp[m2_jb0 + 0]
                                        m2_acc0[m2_jb0 + 1] = m2_acc0[m2_jb0 + 1] + m2_tDr_tmp[m2_jb0 + 1]
                                        m2_acc0[m2_jb0 + 2] = m2_acc0[m2_jb0 + 2] + m2_tDr_tmp[m2_jb0 + 2]
                                        m2_acc0[m2_jb0 + 3] = m2_acc0[m2_jb0 + 3] + m2_tDr_tmp[m2_jb0 + 3]
                                else:
                                    for m2_jg1 in _cutlass.range_constexpr(8):
                                        m2_jb1 = m2_jg1 * 4
                                        m2_acc1[m2_jb1 + 0] = m2_acc1[m2_jb1 + 0] + m2_tDr_tmp[m2_jb1 + 0]
                                        m2_acc1[m2_jb1 + 1] = m2_acc1[m2_jb1 + 1] + m2_tDr_tmp[m2_jb1 + 1]
                                        m2_acc1[m2_jb1 + 2] = m2_acc1[m2_jb1 + 2] + m2_tDr_tmp[m2_jb1 + 2]
                                        m2_acc1[m2_jb1 + 3] = m2_acc1[m2_jb1 + 3] + m2_tDr_tmp[m2_jb1 + 3]
                        else:
                            # ---- Locked Zero-Spill v13_base .x16 Path (A1 + A3 + A4b + A5, 112 tensor regs) ----
                            pipe_st.consumer_wait(m2_st_cons)
                            m2_any_bits = _cutlass.Int32(0)

                            for m2_c16 in _cutlass.range_constexpr(4):
                                m2_c_off = m2_col_half_off + _cutlass.Int32(m2_c16 * 16)
                                if _cutlass.const_expr(m2_c16 == 0):
                                    m2_m16 = m2_qm_lo & _cutlass.Uint32(0xFFFF)
                                elif _cutlass.const_expr(m2_c16 == 1):
                                    m2_m16 = m2_qm_lo >> _cutlass.Uint32(16)
                                elif _cutlass.const_expr(m2_c16 == 2):
                                    m2_m16 = m2_qm_hi & _cutlass.Uint32(0xFFFF)
                                else:
                                    m2_m16 = m2_qm_hi >> _cutlass.Uint32(16)
                                m2_any16 = _vote_ballot_nz_u32(m2_m16)
                                if m2_any16 != _cutlass.Uint32(0):
                                    m2_any_bits = m2_any_bits | _cutlass.Int32(1 << m2_c16)
                                    m2_tDt_st = m2_thr_t2r.partition_S(
                                        _cute.local_tile(
                                            m2_tCt_st_2d, (self.bn_cta, 16), (0, m2_col16_base + _cutlass.Int32(m2_c16))
                                        )
                                    )
                                    _cute.copy(m2_tiled_t2r, m2_tDt_st, m2_tDr_tmp)
                                    _cute.arch.fence_view_async_tmem_load()
                                if _cutlass.const_expr(m2_c16 == 3):
                                    pipe_st.consumer_release(m2_st_cons)
                                    m2_st_cons.advance()

                                if m2_any16 == _cutlass.Uint32(0):
                                    for m2_zp in _cutlass.range_constexpr(8):
                                        if _cutlass.const_expr(m2_c16 < 2):
                                            m2_dsp0[m2_c16 * 8 + m2_zp] = _cutlass.Float32(0.0)
                                        else:
                                            m2_dsp1[(m2_c16 - 2) * 8 + m2_zp] = _cutlass.Float32(0.0)
                                elif _vote_ballot_nz_u32(m2_m16 ^ _cutlass.Uint32(0xFFFF)) == _cutlass.Uint32(0):
                                    for m2_pf in _cutlass.range_constexpr(8):
                                        m2_bf = m2_pf * 2
                                        m2_cbf = m2_c_off + _cutlass.Int32(m2_bf)
                                        m2_ef0 = _exp2_f32(
                                            _fma_f32(m2_tDr_tmp[m2_bf + 0], m2_scale_l2, sL[m2_cbf + _cutlass.Int32(0)])
                                        )
                                        m2_ef1 = _exp2_f32(
                                            _fma_f32(m2_tDr_tmp[m2_bf + 1], m2_scale_l2, sL[m2_cbf + _cutlass.Int32(1)])
                                        )
                                        if _cutlass.const_expr(self.is_fp16):
                                            m2_pkf = _pack2_f16_f32(m2_ef0, m2_ef1)
                                        else:
                                            m2_pkf = _pack2_bf16_f32(m2_ef0, m2_ef1)
                                        if _cutlass.const_expr(m2_c16 < 2):
                                            m2_dsp0[m2_c16 * 8 + m2_pf] = m2_pkf
                                        else:
                                            m2_dsp1[(m2_c16 - 2) * 8 + m2_pf] = m2_pkf
                                else:
                                    for m2_ps in _cutlass.range_constexpr(8):
                                        m2_bs = m2_ps * 2
                                        m2_cbs = m2_c_off + _cutlass.Int32(m2_bs)
                                        if _cutlass.const_expr(self.is_fp16):
                                            m2_pks = _MASKED_EXP2_PACK2_F16[m2_ps](
                                                m2_tDr_tmp[m2_bs + 0],
                                                m2_tDr_tmp[m2_bs + 1],
                                                m2_scale_l2,
                                                sL[m2_cbs + _cutlass.Int32(0)],
                                                sL[m2_cbs + _cutlass.Int32(1)],
                                                m2_m16,
                                            )
                                        else:
                                            m2_pks = _MASKED_EXP2_PACK2_BF16[m2_ps](
                                                m2_tDr_tmp[m2_bs + 0],
                                                m2_tDr_tmp[m2_bs + 1],
                                                m2_scale_l2,
                                                sL[m2_cbs + _cutlass.Int32(0)],
                                                sL[m2_cbs + _cutlass.Int32(1)],
                                                m2_m16,
                                            )
                                        if _cutlass.const_expr(m2_c16 < 2):
                                            m2_dsp0[m2_c16 * 8 + m2_ps] = m2_pks
                                        else:
                                            m2_dsp1[(m2_c16 - 2) * 8 + m2_ps] = m2_pks

                            # Step A Phase 2: wait sP free from dK[idx-1], burst 8x STS.128 -> sP, wake pt_full!
                            if m2_idx >= _cutlass.Int32(1):
                                pipe_sdst_done.consumer_wait(m2_sdst_cons)
                                pipe_sdst_done.consumer_release(m2_sdst_cons)
                                m2_sdst_cons.advance()
                            for m2_wp4 in _cutlass.range_constexpr(4):
                                m2_wpb = m2_wp4 * 4
                                _st_shared_v4_f32(
                                    m2_sP_row + ((_cutlass.Uint32(m2_wp4) ^ m2_sP_sw) * _cutlass.Uint32(16)),
                                    m2_dsp0[m2_wpb + 0],
                                    m2_dsp0[m2_wpb + 1],
                                    m2_dsp0[m2_wpb + 2],
                                    m2_dsp0[m2_wpb + 3],
                                )
                                _st_shared_v4_f32(
                                    m2_sP_row + ((_cutlass.Uint32(m2_wp4 + 4) ^ m2_sP_sw) * _cutlass.Uint32(16)),
                                    m2_dsp1[m2_wpb + 0],
                                    m2_dsp1[m2_wpb + 1],
                                    m2_dsp1[m2_wpb + 2],
                                    m2_dsp1[m2_wpb + 3],
                                )
                            _cute.arch.fence_view_async_shared()
                            if m2_half_id == _cutlass.Int32(0):
                                wg0_bar.arrive_and_wait()
                            else:
                                wg1_bar.arrive_and_wait()
                            if m2_tidx == _cutlass.Int32(0):
                                if is_leader_cta:
                                    _mbar_arrive_local_release_cta(pt_full_u32)
                                else:
                                    _mbar_arrive_cta0_release(pt_full_u32)

                            # Step B Phase 1: 4x Ld32x32b.x16 + hoisted sD + pipelined read-only _ds2_ro
                            pipe_dpt.consumer_wait(m2_dpt_cons)
                            for m2_c16b in _cutlass.range_constexpr(4):
                                m2_any16b = m2_any_bits & _cutlass.Int32(1 << m2_c16b)
                                if m2_any16b != _cutlass.Int32(0):
                                    m2_tDt_dpt = m2_thr_t2r.partition_S(
                                        _cute.local_tile(
                                            m2_tCt_dpt_2d,
                                            (self.bn_cta, 16),
                                            (0, m2_col16_base + _cutlass.Int32(m2_c16b)),
                                        )
                                    )
                                    _cute.copy(m2_tiled_t2r, m2_tDt_dpt, m2_tDr_tmp)
                                    _cute.arch.fence_view_async_tmem_load()
                                if _cutlass.const_expr(m2_c16b == 3):
                                    pipe_dpt.consumer_release(m2_dpt_cons)
                                    m2_dpt_cons.advance()

                                if m2_any16b == _cutlass.Int32(0):
                                    for m2_pz in _cutlass.range_constexpr(8):
                                        if _cutlass.const_expr(m2_c16b < 2):
                                            m2_dsp0[m2_c16b * 8 + m2_pz] = _cutlass.Float32(0.0)
                                        else:
                                            m2_dsp1[(m2_c16b - 2) * 8 + m2_pz] = _cutlass.Float32(0.0)
                                else:
                                    m2_dbase = m2_col_half_off + _cutlass.Int32(m2_c16b * 16)
                                    for m2_sd_r in _cutlass.range_constexpr(4):
                                        m2_sb_r = m2_sd_r * 4
                                        m2_sl_r = m2_dbase + _cutlass.Int32(m2_sb_r)
                                        m2_tDr_tmp[m2_sb_r + 0] = (
                                            m2_tDr_tmp[m2_sb_r + 0] - sD[m2_sl_r + _cutlass.Int32(0)]
                                        )
                                        m2_tDr_tmp[m2_sb_r + 1] = (
                                            m2_tDr_tmp[m2_sb_r + 1] - sD[m2_sl_r + _cutlass.Int32(1)]
                                        )
                                        m2_tDr_tmp[m2_sb_r + 2] = (
                                            m2_tDr_tmp[m2_sb_r + 2] - sD[m2_sl_r + _cutlass.Int32(2)]
                                        )
                                        m2_tDr_tmp[m2_sb_r + 3] = (
                                            m2_tDr_tmp[m2_sb_r + 3] - sD[m2_sl_r + _cutlass.Int32(3)]
                                        )
                                    for m2_h8b in _cutlass.range_constexpr(2):
                                        m2_c8b = m2_c16b * 2 + m2_h8b
                                        m2_p_chunk = m2_sP_row + (
                                            (_cutlass.Uint32(m2_c8b) ^ m2_sP_sw) * _cutlass.Uint32(16)
                                        )
                                        m2_bb = m2_h8b * 8
                                        if _cutlass.const_expr(self.is_fp16):
                                            m2_d0 = _ds2_from_spt_pack_ro_f16_f32(
                                                m2_p_chunk, m2_tDr_tmp[m2_bb + 0], m2_tDr_tmp[m2_bb + 1]
                                            )
                                            m2_d1 = _ds2_from_spt_pack_ro_f16_f32(
                                                m2_p_chunk + _cutlass.Uint32(4),
                                                m2_tDr_tmp[m2_bb + 2],
                                                m2_tDr_tmp[m2_bb + 3],
                                            )
                                            m2_d2 = _ds2_from_spt_pack_ro_f16_f32(
                                                m2_p_chunk + _cutlass.Uint32(8),
                                                m2_tDr_tmp[m2_bb + 4],
                                                m2_tDr_tmp[m2_bb + 5],
                                            )
                                            m2_d3 = _ds2_from_spt_pack_ro_f16_f32(
                                                m2_p_chunk + _cutlass.Uint32(12),
                                                m2_tDr_tmp[m2_bb + 6],
                                                m2_tDr_tmp[m2_bb + 7],
                                            )
                                        else:
                                            m2_d0 = _ds2_from_spt_pack_ro_bf16_f32(
                                                m2_p_chunk, m2_tDr_tmp[m2_bb + 0], m2_tDr_tmp[m2_bb + 1]
                                            )
                                            m2_d1 = _ds2_from_spt_pack_ro_bf16_f32(
                                                m2_p_chunk + _cutlass.Uint32(4),
                                                m2_tDr_tmp[m2_bb + 2],
                                                m2_tDr_tmp[m2_bb + 3],
                                            )
                                            m2_d2 = _ds2_from_spt_pack_ro_bf16_f32(
                                                m2_p_chunk + _cutlass.Uint32(8),
                                                m2_tDr_tmp[m2_bb + 4],
                                                m2_tDr_tmp[m2_bb + 5],
                                            )
                                            m2_d3 = _ds2_from_spt_pack_ro_bf16_f32(
                                                m2_p_chunk + _cutlass.Uint32(12),
                                                m2_tDr_tmp[m2_bb + 6],
                                                m2_tDr_tmp[m2_bb + 7],
                                            )
                                        if _cutlass.const_expr(m2_c16b < 2):
                                            m2_pk0 = m2_c16b * 8 + m2_h8b * 4
                                            m2_dsp0[m2_pk0 + 0] = m2_d0
                                            m2_dsp0[m2_pk0 + 1] = m2_d1
                                            m2_dsp0[m2_pk0 + 2] = m2_d2
                                            m2_dsp0[m2_pk0 + 3] = m2_d3
                                        else:
                                            m2_pk1 = (m2_c16b - 2) * 8 + m2_h8b * 4
                                            m2_dsp1[m2_pk1 + 0] = m2_d0
                                            m2_dsp1[m2_pk1 + 1] = m2_d1
                                            m2_dsp1[m2_pk1 + 2] = m2_d2
                                            m2_dsp1[m2_pk1 + 3] = m2_d3

                            # Step B Phase 2: wait sP free from dV0+dV1, overwrite sP in-place, arrive dst_full!
                            pipe_ptdst_done.consumer_wait(m2_ptdst_cons)
                            pipe_ptdst_done.consumer_release(m2_ptdst_cons)
                            m2_ptdst_cons.advance()
                            for m2_w4 in _cutlass.range_constexpr(4):
                                m2_wb = m2_w4 * 4
                                _st_shared_v4_f32(
                                    m2_sP_row + ((_cutlass.Uint32(m2_w4) ^ m2_sP_sw) * _cutlass.Uint32(16)),
                                    m2_dsp0[m2_wb + 0],
                                    m2_dsp0[m2_wb + 1],
                                    m2_dsp0[m2_wb + 2],
                                    m2_dsp0[m2_wb + 3],
                                )
                                _st_shared_v4_f32(
                                    m2_sP_row + ((_cutlass.Uint32(m2_w4 + 4) ^ m2_sP_sw) * _cutlass.Uint32(16)),
                                    m2_dsp1[m2_wb + 0],
                                    m2_dsp1[m2_wb + 1],
                                    m2_dsp1[m2_wb + 2],
                                    m2_dsp1[m2_wb + 3],
                                )
                            _cute.arch.fence_view_async_shared()
                            if m2_half_id == _cutlass.Int32(0):
                                wg0_bar.arrive_and_wait()
                            else:
                                wg1_bar.arrive_and_wait()
                            if m2_tidx == _cutlass.Int32(0):
                                if is_leader_cta:
                                    _mbar_arrive_local_release_cta(dst_full_u32)
                                else:
                                    _mbar_arrive_cta0_release(dst_full_u32)

                            # Step C: drain dV1 via 4x Ld32x32b.x16 & release Stage 1!
                            pipe_dv1.consumer_wait(m2_dv1_cons)
                            for m2_v16 in _cutlass.range_constexpr(4):
                                m2_tDt_v = m2_thr_t2r.partition_S(
                                    _cute.local_tile(
                                        m2_tCt_dpt_2d, (self.bn_cta, 16), (0, m2_col16_base + _cutlass.Int32(m2_v16))
                                    )
                                )
                                _cute.copy(m2_tiled_t2r, m2_tDt_v, m2_tDr_tmp)
                                _cute.arch.fence_view_async_tmem_load()
                                if _cutlass.const_expr(m2_v16 == 3):
                                    pipe_dv1.consumer_release(m2_dv1_cons)
                                    m2_dv1_cons.advance()
                                if _cutlass.const_expr(m2_v16 == 0):
                                    for m2_jg0 in _cutlass.range_constexpr(4):
                                        m2_jb0 = m2_jg0 * 4
                                        m2_acc0[m2_jb0 + 0] = m2_acc0[m2_jb0 + 0] + m2_tDr_tmp[m2_jb0 + 0]
                                        m2_acc0[m2_jb0 + 1] = m2_acc0[m2_jb0 + 1] + m2_tDr_tmp[m2_jb0 + 1]
                                        m2_acc0[m2_jb0 + 2] = m2_acc0[m2_jb0 + 2] + m2_tDr_tmp[m2_jb0 + 2]
                                        m2_acc0[m2_jb0 + 3] = m2_acc0[m2_jb0 + 3] + m2_tDr_tmp[m2_jb0 + 3]
                                elif _cutlass.const_expr(m2_v16 == 1):
                                    for m2_jg1 in _cutlass.range_constexpr(4):
                                        m2_jb1 = m2_jg1 * 4
                                        m2_acc1[m2_jb1 + 0] = m2_acc1[m2_jb1 + 0] + m2_tDr_tmp[m2_jb1 + 0]
                                        m2_acc1[m2_jb1 + 1] = m2_acc1[m2_jb1 + 1] + m2_tDr_tmp[m2_jb1 + 1]
                                        m2_acc1[m2_jb1 + 2] = m2_acc1[m2_jb1 + 2] + m2_tDr_tmp[m2_jb1 + 2]
                                        m2_acc1[m2_jb1 + 3] = m2_acc1[m2_jb1 + 3] + m2_tDr_tmp[m2_jb1 + 3]
                                elif _cutlass.const_expr(m2_v16 == 2):
                                    for m2_jg2 in _cutlass.range_constexpr(4):
                                        m2_jb2 = m2_jg2 * 4
                                        m2_acc2[m2_jb2 + 0] = m2_acc2[m2_jb2 + 0] + m2_tDr_tmp[m2_jb2 + 0]
                                        m2_acc2[m2_jb2 + 1] = m2_acc2[m2_jb2 + 1] + m2_tDr_tmp[m2_jb2 + 1]
                                        m2_acc2[m2_jb2 + 2] = m2_acc2[m2_jb2 + 2] + m2_tDr_tmp[m2_jb2 + 2]
                                        m2_acc2[m2_jb2 + 3] = m2_acc2[m2_jb2 + 3] + m2_tDr_tmp[m2_jb2 + 3]
                                else:
                                    for m2_jg3 in _cutlass.range_constexpr(4):
                                        m2_jb3 = m2_jg3 * 4
                                        m2_acc3[m2_jb3 + 0] = m2_acc3[m2_jb3 + 0] + m2_tDr_tmp[m2_jb3 + 0]
                                        m2_acc3[m2_jb3 + 1] = m2_acc3[m2_jb3 + 1] + m2_tDr_tmp[m2_jb3 + 1]
                                        m2_acc3[m2_jb3 + 2] = m2_acc3[m2_jb3 + 2] + m2_tDr_tmp[m2_jb3 + 2]
                                        m2_acc3[m2_jb3 + 3] = m2_acc3[m2_jb3 + 3] + m2_tDr_tmp[m2_jb3 + 3]
                        m2_idx = m2_idx + _cutlass.Int32(1)

                # Wait for final dK MMA to finish reading sP before reusing sP for epilogue!
                if total_iters > _cutlass.Int32(0):
                    pipe_sdst_done.consumer_wait(m2_sdst_cons)
                    pipe_sdst_done.consumer_release(m2_sdst_cons)
                    m2_sdst_cons.advance()

                # ---- Parallel Epilogue 1: WG0 dV[:, 128:192] (sP[0:16K]) || WG1 dV[:, 192:256] (sP[16:32K]) ----
                m2_r_loc = m2_tidx >> _cutlass.Int32(3)
                m2_c4_vec = m2_tidx & _cutlass.Int32(7)
                m2_c4_u32 = _cutlass.Uint32(m2_c4_vec)
                m2_c4_col = m2_c4_vec << _cutlass.Int32(2)
                m2_my_cnt = _cutlass.Int32(self.kv_len) - my_k_base
                if m2_my_cnt < _cutlass.Int32(0):
                    m2_my_cnt = _cutlass.Int32(0)
                if m2_my_cnt > _cutlass.Int32(self.bn_cta):
                    m2_my_cnt = _cutlass.Int32(self.bn_cta)

                m2_mdV_base = _cutlass.Int64(mdV_out.iterator.toint())
                m2_v_head_base = (
                    _cutlass.Int64(bz) * _cutlass.Int64(self.kv_len * self.num_kv_heads) + _cutlass.Int64(kv_head)
                ) * _cutlass.Int64(self.dv)
                m2_v_row_stride = _cutlass.Int64(self.num_kv_heads * self.dv)

                if total_iters > _cutlass.Int32(0):
                    for m2_sp_v in _cutlass.range_constexpr(2):
                        if _cutlass.const_expr(self.use_fa4_x32):
                            for m2_v8 in _cutlass.range_constexpr(8):
                                m2_b8 = m2_v8 * 4
                                m2_p8 = m2_sP_row + ((_cutlass.Uint32(m2_v8) ^ m2_sP_sw) * _cutlass.Uint32(16))
                                if _cutlass.const_expr(m2_sp_v == 0):
                                    _st_shared_v4_f32(
                                        m2_p8,
                                        m2_acc0[m2_b8 + 0],
                                        m2_acc0[m2_b8 + 1],
                                        m2_acc0[m2_b8 + 2],
                                        m2_acc0[m2_b8 + 3],
                                    )
                                else:
                                    _st_shared_v4_f32(
                                        m2_p8,
                                        m2_acc1[m2_b8 + 0],
                                        m2_acc1[m2_b8 + 1],
                                        m2_acc1[m2_b8 + 2],
                                        m2_acc1[m2_b8 + 3],
                                    )
                        else:
                            for m2_v4 in _cutlass.range_constexpr(4):
                                m2_b4 = m2_v4 * 4
                                m2_p4_lo = m2_sP_row + ((_cutlass.Uint32(m2_v4) ^ m2_sP_sw) * _cutlass.Uint32(16))
                                m2_p4_hi = m2_sP_row + ((_cutlass.Uint32(m2_v4 + 4) ^ m2_sP_sw) * _cutlass.Uint32(16))
                                if _cutlass.const_expr(m2_sp_v == 0):
                                    _st_shared_v4_f32(
                                        m2_p4_lo,
                                        m2_acc0[m2_b4 + 0],
                                        m2_acc0[m2_b4 + 1],
                                        m2_acc0[m2_b4 + 2],
                                        m2_acc0[m2_b4 + 3],
                                    )
                                    _st_shared_v4_f32(
                                        m2_p4_hi,
                                        m2_acc1[m2_b4 + 0],
                                        m2_acc1[m2_b4 + 1],
                                        m2_acc1[m2_b4 + 2],
                                        m2_acc1[m2_b4 + 3],
                                    )
                                else:
                                    _st_shared_v4_f32(
                                        m2_p4_lo,
                                        m2_acc2[m2_b4 + 0],
                                        m2_acc2[m2_b4 + 1],
                                        m2_acc2[m2_b4 + 2],
                                        m2_acc2[m2_b4 + 3],
                                    )
                                    _st_shared_v4_f32(
                                        m2_p4_hi,
                                        m2_acc3[m2_b4 + 0],
                                        m2_acc3[m2_b4 + 1],
                                        m2_acc3[m2_b4 + 2],
                                        m2_acc3[m2_b4 + 3],
                                    )
                        if m2_half_id == _cutlass.Int32(0):
                            wg0_bar.arrive_and_wait()
                        else:
                            wg1_bar.arrive_and_wait()
                        m2_gc_v = (
                            _cutlass.Int64(128 + m2_sp_v * 32)
                            + _cutlass.Int64(m2_col_half_off)
                            + _cutlass.Int64(m2_c4_col)
                        )
                        for m2_rb_v in _cutlass.range_constexpr(8):
                            m2_r_v = _cutlass.Int32(m2_rb_v * 16) + m2_r_loc
                            if m2_r_v < m2_my_cnt:
                                m2_sw_v = m2_c4_u32 ^ (_cutlass.Uint32(m2_r_v) & _cutlass.Uint32(7))
                                m2_sa_v = (
                                    m2_sE_base
                                    + _cutlass.Uint32(m2_r_v) * _cutlass.Uint32(128)
                                    + m2_sw_v * _cutlass.Uint32(16)
                                )
                                m2_ga_v = m2_mdV_base + (
                                    m2_v_head_base + _cutlass.Int64(my_k_base + m2_r_v) * m2_v_row_stride + m2_gc_v
                                ) * _cutlass.Int64(4)
                                if _cutlass.const_expr(self.use_atomic):
                                    _lds128_red_add_f32x4(m2_sa_v, m2_ga_v)
                                elif _cutlass.const_expr(self.has_tails):
                                    _lds128_add_stg128_f32x4(m2_sa_v, m2_ga_v)
                                else:
                                    _lds128_stg128(m2_sa_v, m2_ga_v)
                        if m2_half_id == _cutlass.Int32(0):
                            wg0_bar.arrive_and_wait()
                        else:
                            wg1_bar.arrive_and_wait()
                else:
                    if _cutlass.const_expr((not self.use_atomic) and (not self.has_tails)):
                        for m2_sp_vz in _cutlass.range_constexpr(2):
                            m2_gc_vz = (
                                _cutlass.Int64(128 + m2_sp_vz * 32)
                                + _cutlass.Int64(m2_col_half_off)
                                + _cutlass.Int64(m2_c4_col)
                            )
                            for m2_rb_vz in _cutlass.range_constexpr(8):
                                m2_r_vz = _cutlass.Int32(m2_rb_vz * 16) + m2_r_loc
                                if m2_r_vz < m2_my_cnt:
                                    _stg128_zero(
                                        m2_mdV_base
                                        + (
                                            m2_v_head_base
                                            + _cutlass.Int64(my_k_base + m2_r_vz) * m2_v_row_stride
                                            + m2_gc_vz
                                        )
                                        * _cutlass.Int64(4)
                                    )

                # Signal WG2 (count=2: WG0 + WG1) that sP is free for dV0 epilogue, then wait for WG2!
                if m2_tidx == _cutlass.Int32(0):
                    _mbar_arrive_local_release_cta(epi0_u32)
                _mw_qsa_epi_dk(epi1_u32, _cutlass.Uint32(0))

                # ---- Parallel Epilogue 2: WG0 dK[:, 0:64, 128:192] || WG1 dK[:, 64:128, 192:256] ----
                m2_mdK_base = _cutlass.Int64(mdK_out.iterator.toint())
                m2_k_head_base = (
                    _cutlass.Int64(bz) * _cutlass.Int64(self.kv_len * self.num_kv_heads) + _cutlass.Int64(kv_head)
                ) * _cutlass.Int64(self.dk)
                m2_k_row_stride = _cutlass.Int64(self.num_kv_heads * self.dk)
                m2_scale_f = _cutlass.Float32(self.scale_f)

                if total_iters > _cutlass.Int32(0):
                    pipe_dk.consumer_wait(m2_dk_cons)
                    for m2_dh in _cutlass.range_constexpr(self.num_dk_halves):
                        m2_tCt_dk_2d = tCt_acc_staged[None, None, None, _cutlass.Int32(2 + m2_dh)][(None, None), 0, 0]
                        for m2_k32 in _cutlass.range_constexpr(2):
                            if _cutlass.const_expr(self.use_fa4_x32):
                                m2_tDt_dk = m2_thr_t2r.partition_S(
                                    _cute.local_tile(
                                        m2_tCt_dk_2d,
                                        (self.bn_cta, 32),
                                        (0, m2_col32_base + _cutlass.Int32(m2_k32)),
                                    )
                                )
                                _cute.copy(m2_tiled_t2r, m2_tDt_dk, m2_tDr_tmp)
                                _cute.arch.fence_view_async_tmem_load()
                                for m2_kv8 in _cutlass.range_constexpr(8):
                                    m2_ka8 = m2_sP_row + ((_cutlass.Uint32(m2_kv8) ^ m2_sP_sw) * _cutlass.Uint32(16))
                                    m2_kb8 = m2_kv8 * 4
                                    _st_shared_v4_f32(
                                        m2_ka8,
                                        m2_tDr_tmp[m2_kb8 + 0] * m2_scale_f,
                                        m2_tDr_tmp[m2_kb8 + 1] * m2_scale_f,
                                        m2_tDr_tmp[m2_kb8 + 2] * m2_scale_f,
                                        m2_tDr_tmp[m2_kb8 + 3] * m2_scale_f,
                                    )
                            else:
                                for m2_q16 in _cutlass.range_constexpr(2):
                                    m2_tDt_dk = m2_thr_t2r.partition_S(
                                        _cute.local_tile(
                                            m2_tCt_dk_2d,
                                            (self.bn_cta, 16),
                                            (0, m2_col16_base + _cutlass.Int32(m2_k32 * 2 + m2_q16)),
                                        )
                                    )
                                    _cute.copy(m2_tiled_t2r, m2_tDt_dk, m2_tDr_tmp)
                                    _cute.arch.fence_view_async_tmem_load()
                                    for m2_kv4 in _cutlass.range_constexpr(4):
                                        m2_ka4 = m2_sP_row + (
                                            (_cutlass.Uint32(m2_q16 * 4 + m2_kv4) ^ m2_sP_sw) * _cutlass.Uint32(16)
                                        )
                                        m2_kb4 = m2_kv4 * 4
                                        _st_shared_v4_f32(
                                            m2_ka4,
                                            m2_tDr_tmp[m2_kb4 + 0] * m2_scale_f,
                                            m2_tDr_tmp[m2_kb4 + 1] * m2_scale_f,
                                            m2_tDr_tmp[m2_kb4 + 2] * m2_scale_f,
                                            m2_tDr_tmp[m2_kb4 + 3] * m2_scale_f,
                                        )
                            if m2_half_id == _cutlass.Int32(0):
                                wg0_bar.arrive_and_wait()
                            else:
                                wg1_bar.arrive_and_wait()
                            m2_gc_k = (
                                _cutlass.Int64(m2_dh * 128 + m2_k32 * 32)
                                + _cutlass.Int64(m2_col_half_off)
                                + _cutlass.Int64(m2_c4_col)
                            )
                            for m2_rb_k in _cutlass.range_constexpr(8):
                                m2_r_k = _cutlass.Int32(m2_rb_k * 16) + m2_r_loc
                                if m2_r_k < m2_my_cnt:
                                    m2_sw_k = m2_c4_u32 ^ (_cutlass.Uint32(m2_r_k) & _cutlass.Uint32(7))
                                    m2_sa_k = (
                                        m2_sE_base
                                        + _cutlass.Uint32(m2_r_k) * _cutlass.Uint32(128)
                                        + m2_sw_k * _cutlass.Uint32(16)
                                    )
                                    m2_ga_k = m2_mdK_base + (
                                        m2_k_head_base + _cutlass.Int64(my_k_base + m2_r_k) * m2_k_row_stride + m2_gc_k
                                    ) * _cutlass.Int64(4)
                                    if _cutlass.const_expr(self.use_atomic):
                                        _lds128_red_add_f32x4(m2_sa_k, m2_ga_k)
                                    elif _cutlass.const_expr(self.has_tails):
                                        _lds128_add_stg128_f32x4(m2_sa_k, m2_ga_k)
                                    else:
                                        _lds128_stg128(m2_sa_k, m2_ga_k)
                            if m2_half_id == _cutlass.Int32(0):
                                wg0_bar.arrive_and_wait()
                            else:
                                wg1_bar.arrive_and_wait()
                    pipe_dk.consumer_release(m2_dk_cons)
                    m2_dk_cons.advance()
                else:
                    if _cutlass.const_expr((not self.use_atomic) and (not self.has_tails)):
                        for m2_dh_z in _cutlass.range_constexpr(self.num_dk_halves):
                            for m2_k32_z in _cutlass.range_constexpr(2):
                                m2_gc_kz = (
                                    _cutlass.Int64(m2_dh_z * 128 + m2_k32_z * 32)
                                    + _cutlass.Int64(m2_col_half_off)
                                    + _cutlass.Int64(m2_c4_col)
                                )
                                for m2_rb_kz in _cutlass.range_constexpr(8):
                                    m2_r_kz = _cutlass.Int32(m2_rb_kz * 16) + m2_r_loc
                                    if m2_r_kz < m2_my_cnt:
                                        _stg128_zero(
                                            m2_mdK_base
                                            + (
                                                m2_k_head_base
                                                + _cutlass.Int64(my_k_base + m2_r_kz) * m2_k_row_stride
                                                + m2_gc_kz
                                            )
                                            * _cutlass.Int64(4)
                                        )

            else:
                # ---- WG2: Dedicated dV[:, 0:128] (Stage 0, pipe_dv) Reg Accumulator + FP32 Epilogue ----
                if _cutlass.const_expr(_REG_INC is not None):
                    _REG_INC(self.reg_wg2)

                w2_tidx = tidx - _cutlass.Int32(256)
                w2_dv_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                w2_sample = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                w2_sub16 = _cute.local_tile(w2_sample, (self.bn_cta, 16), (0, 0))
                w2_atom_t2r = _cute.make_copy_atom(
                    _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x16, pack=_tcgen05.Pack.NONE),
                    _cutlass.Float32,
                )
                w2_tiled_t2r = _tcgen05.make_tmem_copy(w2_atom_t2r, w2_sub16)
                w2_thr_t2r = w2_tiled_t2r.get_slice(w2_tidx)
                w2_c_sub16 = _cute.make_identity_tensor((self.bn_cta, 16))
                w2_tDc = w2_thr_t2r.partition_D(w2_c_sub16)
                w2_row_loc = w2_tDc[0][0]
                w2_tDr_dv = _cute.make_rmem_tensor(w2_tDc.shape, _cutlass.Float32)

                w2_acc0 = _cute.make_rmem_tensor(w2_tDc.shape, _cutlass.Float32)
                w2_acc1 = _cute.make_rmem_tensor(w2_tDc.shape, _cutlass.Float32)
                w2_acc2 = _cute.make_rmem_tensor(w2_tDc.shape, _cutlass.Float32)
                w2_acc3 = _cute.make_rmem_tensor(w2_tDc.shape, _cutlass.Float32)
                w2_acc4 = _cute.make_rmem_tensor(w2_tDc.shape, _cutlass.Float32)
                w2_acc5 = _cute.make_rmem_tensor(w2_tDc.shape, _cutlass.Float32)
                w2_acc6 = _cute.make_rmem_tensor(w2_tDc.shape, _cutlass.Float32)
                w2_acc7 = _cute.make_rmem_tensor(w2_tDc.shape, _cutlass.Float32)
                w2_acc0.fill(_cutlass.Float32(0.0))
                w2_acc1.fill(_cutlass.Float32(0.0))
                w2_acc2.fill(_cutlass.Float32(0.0))
                w2_acc3.fill(_cutlass.Float32(0.0))
                w2_acc4.fill(_cutlass.Float32(0.0))
                w2_acc5.fill(_cutlass.Float32(0.0))
                w2_acc6.fill(_cutlass.Float32(0.0))
                w2_acc7.fill(_cutlass.Float32(0.0))

                w2_tCt_dv0_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]

                for _w2_idx in _cutlass.range(0, total_iters):
                    pipe_dv.consumer_wait(w2_dv_cons)
                    for w2_v16 in _cutlass.range_constexpr(8):
                        w2_tDt_v = w2_thr_t2r.partition_S(
                            _cute.local_tile(w2_tCt_dv0_2d, (self.bn_cta, 16), (0, w2_v16))
                        )
                        _cute.copy(w2_tiled_t2r, w2_tDt_v, w2_tDr_dv)
                        _cute.arch.fence_view_async_tmem_load()
                        if _cutlass.const_expr(w2_v16 == 7):
                            pipe_dv.consumer_release(w2_dv_cons)
                            w2_dv_cons.advance()
                        if _cutlass.const_expr(w2_v16 == 0):
                            for w2_j in _cutlass.range_constexpr(16):
                                w2_acc0[w2_j] = w2_acc0[w2_j] + w2_tDr_dv[w2_j]
                        elif _cutlass.const_expr(w2_v16 == 1):
                            for w2_j in _cutlass.range_constexpr(16):
                                w2_acc1[w2_j] = w2_acc1[w2_j] + w2_tDr_dv[w2_j]
                        elif _cutlass.const_expr(w2_v16 == 2):
                            for w2_j in _cutlass.range_constexpr(16):
                                w2_acc2[w2_j] = w2_acc2[w2_j] + w2_tDr_dv[w2_j]
                        elif _cutlass.const_expr(w2_v16 == 3):
                            for w2_j in _cutlass.range_constexpr(16):
                                w2_acc3[w2_j] = w2_acc3[w2_j] + w2_tDr_dv[w2_j]
                        elif _cutlass.const_expr(w2_v16 == 4):
                            for w2_j in _cutlass.range_constexpr(16):
                                w2_acc4[w2_j] = w2_acc4[w2_j] + w2_tDr_dv[w2_j]
                        elif _cutlass.const_expr(w2_v16 == 5):
                            for w2_j in _cutlass.range_constexpr(16):
                                w2_acc5[w2_j] = w2_acc5[w2_j] + w2_tDr_dv[w2_j]
                        elif _cutlass.const_expr(w2_v16 == 6):
                            for w2_j in _cutlass.range_constexpr(16):
                                w2_acc6[w2_j] = w2_acc6[w2_j] + w2_tDr_dv[w2_j]
                        else:
                            for w2_j in _cutlass.range_constexpr(16):
                                w2_acc7[w2_j] = w2_acc7[w2_j] + w2_tDr_dv[w2_j]

                _mw_qsa_epi_dv2(epi0_u32, _cutlass.Uint32(0))

                w2_sPT_base = _cutlass.Uint32(sPT.iterator.toint())
                w2_r_loc_f = w2_tidx >> _cutlass.Int32(4)
                w2_c4_vec = w2_tidx & _cutlass.Int32(15)
                w2_c4_u32 = _cutlass.Uint32(w2_c4_vec)
                w2_c4_col = w2_c4_vec << _cutlass.Int32(2)
                w2_my_cnt = _cutlass.Int32(self.kv_len) - my_k_base
                if w2_my_cnt < _cutlass.Int32(0):
                    w2_my_cnt = _cutlass.Int32(0)
                if w2_my_cnt > _cutlass.Int32(self.bn_cta):
                    w2_my_cnt = _cutlass.Int32(self.bn_cta)

                w2_mdV_base = _cutlass.Int64(mdV_out.iterator.toint())
                w2_v_head_base = (
                    _cutlass.Int64(bz) * _cutlass.Int64(self.kv_len * self.num_kv_heads) + _cutlass.Int64(kv_head)
                ) * _cutlass.Int64(self.dv)
                w2_v_row_stride = _cutlass.Int64(self.num_kv_heads * self.dv)

                if total_iters > _cutlass.Int32(0):
                    w2_sE_row = w2_sPT_base + _cutlass.Uint32(w2_row_loc) * _cutlass.Uint32(256)
                    w2_sE_sw = _cutlass.Uint32(w2_row_loc) & _cutlass.Uint32(15)

                    # Sub-tile 0: cols 0..63 (w2_acc0..w2_acc3)
                    for w2_k4a in _cutlass.range_constexpr(4):
                        w2_ba = w2_k4a * 4
                        _st_shared_v4_f32(
                            w2_sE_row + ((_cutlass.Uint32(0 + w2_k4a) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                            w2_acc0[w2_ba + 0],
                            w2_acc0[w2_ba + 1],
                            w2_acc0[w2_ba + 2],
                            w2_acc0[w2_ba + 3],
                        )
                        _st_shared_v4_f32(
                            w2_sE_row + ((_cutlass.Uint32(4 + w2_k4a) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                            w2_acc1[w2_ba + 0],
                            w2_acc1[w2_ba + 1],
                            w2_acc1[w2_ba + 2],
                            w2_acc1[w2_ba + 3],
                        )
                        _st_shared_v4_f32(
                            w2_sE_row + ((_cutlass.Uint32(8 + w2_k4a) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                            w2_acc2[w2_ba + 0],
                            w2_acc2[w2_ba + 1],
                            w2_acc2[w2_ba + 2],
                            w2_acc2[w2_ba + 3],
                        )
                        _st_shared_v4_f32(
                            w2_sE_row + ((_cutlass.Uint32(12 + w2_k4a) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                            w2_acc3[w2_ba + 0],
                            w2_acc3[w2_ba + 1],
                            w2_acc3[w2_ba + 2],
                            w2_acc3[w2_ba + 3],
                        )
                    wg2_bar.arrive_and_wait()
                    w2_g_col0 = _cutlass.Int64(w2_c4_col)
                    for w2_rb2 in _cutlass.range_constexpr(16):
                        w2_r2 = _cutlass.Int32(w2_rb2 * 8) + w2_r_loc_f
                        if w2_r2 < w2_my_cnt:
                            w2_sw2 = w2_c4_u32 ^ (_cutlass.Uint32(w2_r2) & _cutlass.Uint32(15))
                            w2_sa2 = (
                                w2_sPT_base
                                + _cutlass.Uint32(w2_r2) * _cutlass.Uint32(256)
                                + w2_sw2 * _cutlass.Uint32(16)
                            )
                            w2_ga2 = w2_mdV_base + (
                                w2_v_head_base + _cutlass.Int64(my_k_base + w2_r2) * w2_v_row_stride + w2_g_col0
                            ) * _cutlass.Int64(4)
                            if _cutlass.const_expr(self.use_atomic):
                                _lds128_red_add_f32x4(w2_sa2, w2_ga2)
                            elif _cutlass.const_expr(self.has_tails):
                                _lds128_add_stg128_f32x4(w2_sa2, w2_ga2)
                            else:
                                _lds128_stg128(w2_sa2, w2_ga2)
                    wg2_bar.arrive_and_wait()

                    # Sub-tile 1: cols 64..127 (w2_acc4..w2_acc7)
                    for w2_k4b in _cutlass.range_constexpr(4):
                        w2_bb = w2_k4b * 4
                        _st_shared_v4_f32(
                            w2_sE_row + ((_cutlass.Uint32(0 + w2_k4b) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                            w2_acc4[w2_bb + 0],
                            w2_acc4[w2_bb + 1],
                            w2_acc4[w2_bb + 2],
                            w2_acc4[w2_bb + 3],
                        )
                        _st_shared_v4_f32(
                            w2_sE_row + ((_cutlass.Uint32(4 + w2_k4b) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                            w2_acc5[w2_bb + 0],
                            w2_acc5[w2_bb + 1],
                            w2_acc5[w2_bb + 2],
                            w2_acc5[w2_bb + 3],
                        )
                        _st_shared_v4_f32(
                            w2_sE_row + ((_cutlass.Uint32(8 + w2_k4b) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                            w2_acc6[w2_bb + 0],
                            w2_acc6[w2_bb + 1],
                            w2_acc6[w2_bb + 2],
                            w2_acc6[w2_bb + 3],
                        )
                        _st_shared_v4_f32(
                            w2_sE_row + ((_cutlass.Uint32(12 + w2_k4b) ^ w2_sE_sw) * _cutlass.Uint32(16)),
                            w2_acc7[w2_bb + 0],
                            w2_acc7[w2_bb + 1],
                            w2_acc7[w2_bb + 2],
                            w2_acc7[w2_bb + 3],
                        )
                    wg2_bar.arrive_and_wait()
                    w2_g_col1 = _cutlass.Int64(64) + w2_g_col0
                    for w2_rb3 in _cutlass.range_constexpr(16):
                        w2_r3 = _cutlass.Int32(w2_rb3 * 8) + w2_r_loc_f
                        if w2_r3 < w2_my_cnt:
                            w2_sw3 = w2_c4_u32 ^ (_cutlass.Uint32(w2_r3) & _cutlass.Uint32(15))
                            w2_sa3 = (
                                w2_sPT_base
                                + _cutlass.Uint32(w2_r3) * _cutlass.Uint32(256)
                                + w2_sw3 * _cutlass.Uint32(16)
                            )
                            w2_ga3 = w2_mdV_base + (
                                w2_v_head_base + _cutlass.Int64(my_k_base + w2_r3) * w2_v_row_stride + w2_g_col1
                            ) * _cutlass.Int64(4)
                            if _cutlass.const_expr(self.use_atomic):
                                _lds128_red_add_f32x4(w2_sa3, w2_ga3)
                            elif _cutlass.const_expr(self.has_tails):
                                _lds128_add_stg128_f32x4(w2_sa3, w2_ga3)
                            else:
                                _lds128_stg128(w2_sa3, w2_ga3)
                    wg2_bar.arrive_and_wait()
                else:
                    if _cutlass.const_expr((not self.use_atomic) and (not self.has_tails)):
                        for w2_sub_z in _cutlass.range_constexpr(2):
                            w2_g_col_z = _cutlass.Int64(w2_sub_z * 64) + _cutlass.Int64(w2_c4_col)
                            for w2_rb_z in _cutlass.range_constexpr(16):
                                w2_r_z = _cutlass.Int32(w2_rb_z * 8) + w2_r_loc_f
                                if w2_r_z < w2_my_cnt:
                                    _stg128_zero(
                                        w2_mdV_base
                                        + (
                                            w2_v_head_base
                                            + _cutlass.Int64(my_k_base + w2_r_z) * w2_v_row_stride
                                            + w2_g_col_z
                                        )
                                        * _cutlass.Int64(4)
                                    )

                if w2_tidx == _cutlass.Int32(0):
                    _mbar_arrive_local_release_cta(epi1_u32)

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
            mLSE: _cute.Tensor,
            mDelta: _cute.Tensor,
            mMaskLo: _cute.Tensor,
            mMaskHi: _cute.Tensor,
            mBlockHasMask: _cute.Tensor,
            mQPos: _cute.Tensor,
            mKVPos: _cute.Tensor,
            mKeyValid: _cute.Tensor,
            mQSeg: _cute.Tensor,
            mKVSeg: _cute.Tensor,
            _mdK_in: _cute.Tensor,
            _mdV_in: _cute.Tensor,
            mdK_out: _cute.Tensor,
            mdV_out: _cute.Tensor,
        ):
            tiled_mma_k_zero = _make_mma_op_f16_bf16(
                self.elem_dtype,
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )
            tiled_mma_k_acc = _make_mma_op_f16_bf16(
                self.elem_dtype,
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )
            tiled_mma_mn_zero = _make_mma_op_f16_bf16(
                self.elem_dtype,
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.MN,
            )
            tiled_mma_mn_acc = _make_mma_op_f16_bf16(
                self.elem_dtype,
                (self.bn_tile, self.bm_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.MN,
            )

            if _cutlass.const_expr(self.is_bshd):
                mK_mkh = _permute_tensor(mK, [0, 2, 1])
                mV_mkh = _permute_tensor(mV, [0, 2, 1])
                mQk_nkh = _permute_tensor(mQ, [0, 2, 1])
                mdOk_nkh = _permute_tensor(mdO, [0, 2, 1])
                mdOmn_nkh = _permute_tensor(mdO, [2, 0, 1])
                mQmn_nkh = _permute_tensor(mQ, [2, 0, 1])
            else:
                mK_mkh = _permute_tensor(mK, [1, 2, 0])
                mV_mkh = _permute_tensor(mV, [1, 2, 0])
                mQk_nkh = _permute_tensor(mQ, [1, 2, 0])
                mdOk_nkh = _permute_tensor(mdO, [1, 2, 0])
                mdOmn_nkh = _permute_tensor(mdO, [2, 1, 0])
                mQmn_nkh = _permute_tensor(mQ, [2, 1, 0])

            mma_tiler_mnk = (self.bn_tile, self.bm_tile, self.bk)
            sK_layout = _sm100_utils.make_smem_layout_a(tiled_mma_k_zero, mma_tiler_mnk, self.elem_dtype, self.num_k_qk)
            sV_layout = _sm100_utils.make_smem_layout_a(tiled_mma_k_zero, mma_tiler_mnk, self.elem_dtype, self.num_k_v)
            sQdOk_layout = _sm100_utils.make_smem_layout_b(
                tiled_mma_k_zero, mma_tiler_mnk, self.elem_dtype, self.num_qdo_bufs
            )
            sQdOmn_layout = _sm100_utils.make_smem_layout_b(
                tiled_mma_mn_zero, mma_tiler_mnk, self.elem_dtype, self.num_qdo_bufs
            )
            sPT_layout = _sm100_utils.make_smem_layout_a(tiled_mma_mn_zero, mma_tiler_mnk, self.elem_dtype, 2)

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

            grid_x = self.num_k_tiles * self.h_total * 2
            self.kernel(
                tiled_mma_k_zero,
                tiled_mma_k_acc,
                tiled_mma_mn_zero,
                tiled_mma_mn_acc,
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
                mLSE,
                mDelta,
                mMaskLo,
                mMaskHi,
                mBlockHasMask,
                mQPos,
                mKVPos,
                mKeyValid,
                mQSeg,
                mKVSeg,
                mdK_out,
                mdV_out,
                sK_layout,
                sV_layout,
                sQdOk_layout,
                sQdOmn_layout,
                sPT_layout,
            ).launch(
                grid=(grid_x, 1, 1),
                block=(self.num_threads, 1, 1),
                cluster=(self.cluster_m, 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

else:  # pragma: no cover
    CuteQsaBwdDKV256Kernel = None


def get_cute_qsa_bwd_dkv_d256_ffi(
    *,
    batch,
    q_len,
    kv_len,
    num_heads,
    num_kv_heads,
    idx_heads,
    has_tails,
    causal,
    has_q_pos,
    has_kv_pos,
    has_q_phys,
    has_key_valid,
    has_segments,
    softmax_scale,
    dtype,
    g_splits=1,
    use_fa4_x32=False,
):
    """Build a cached drop-in CuTe SM100 FFI callable matching TileLang's 17-input QSA ``bwd_dkv`` contract.

    The returned callable accepts the exact 17 positional tensors passed to
    ``_get_bwd_dkv_tma_d256_sm100_tmem_ffi``:
    ``(Q, K, V, dO, LSE, Delta, MaskLo, MaskHi, BlockHasMask, QPos, KVPos,
    QPhys, KeyValid, QSeg, KVSeg, dK_in, dV_in) -> (dK_out, dV_out)``.
    """
    _require_cutlass_sm100()
    dt = jnp.dtype(dtype)
    if dt == jnp.dtype(jnp.bfloat16):
        is_fp16 = False
    elif dt == jnp.dtype(jnp.float16):
        is_fp16 = True
    else:
        raise ValueError(f"CuteQsaBwdDKV256Kernel requires bf16/fp16, got {dt!r}.")

    b = int(batch)
    ql = int(q_len)
    kv = int(kv_len)
    hq = int(num_heads)
    hkv = int(num_kv_heads)
    hidx = int(idx_heads)
    gs = int(g_splits)
    r = b * ql
    b_idx = b * hidx
    tiles = (kv + _QSA_INV_TILE_K_128 - 1) // _QSA_INV_TILE_K_128
    num_qb = (ql + _QSA_BM_64 - 1) // _QSA_BM_64

    use_bhtd = (b > 1) and ((ql % 128) != 0 or (kv % 256) != 0)
    is_bshd = not use_bhtd

    has_q_pos_b = bool(has_q_pos)
    has_kv_pos_b = bool(has_kv_pos) and has_q_pos_b
    has_key_valid_b = bool(has_key_valid)
    has_segments_b = bool(has_segments)

    qpos_shape = (r,) if has_q_pos_b else (1,)
    kvpos_shape = (b, kv) if has_kv_pos_b else (1, 1)
    kval_shape = (b, kv) if has_key_valid_b else (1, 1)
    qseg_shape = (r,) if has_segments_b else (1,)
    kvseg_shape = (b, kv) if has_segments_b else (1, 1)

    if is_bshd:
        q_shape = (b * ql, hq, 256)
        k_shape = (b * kv, hkv, 256)
        v_shape = (b * kv, hkv, 256)
        do_shape = (b * ql, hq, 256)
    else:
        q_shape = (b * hq, ql, 256)
        k_shape = (b * hkv, kv, 256)
        v_shape = (b * hkv, kv, 256)
        do_shape = (b * hq, ql, 256)

    dkv_shape = (b, kv, hkv, 256)
    use_fa4_x32_b = bool(use_fa4_x32)
    kernel = CuteQsaBwdDKV256Kernel(
        batch=b,
        q_len=ql,
        kv_len=kv,
        num_heads=hq,
        num_kv_heads=hkv,
        idx_heads=hidx,
        has_tails=bool(has_tails),
        causal=bool(causal),
        has_q_pos=has_q_pos_b,
        has_kv_pos=has_kv_pos_b,
        has_q_phys=bool(has_q_phys),
        has_key_valid=has_key_valid_b,
        has_segments=has_segments_b,
        softmax_scale=float(softmax_scale),
        is_fp16=is_fp16,
        is_bshd=is_bshd,
        g_splits=gs,
        use_fa4_x32=use_fa4_x32_b,
    )
    tag = (
        f"dkv256v13_{'f16' if is_fp16 else 'bf16'}_{'bshd' if is_bshd else 'bhtd'}"
        f"_b{b}_q{ql}_k{kv}_h{hq}_{hkv}_{hidx}_gs{gs}"
        f"_t{int(bool(has_tails))}_c{int(bool(causal))}"
        f"_qp{int(has_q_pos_b)}_kp{int(has_kv_pos_b)}_ph{int(bool(has_q_phys))}"
        f"_kv{int(has_key_valid_b)}_sg{int(has_segments_b)}"
        f"_s{round(float(softmax_scale), 8)}{'_x32' if use_fa4_x32_b else ''}"
    )

    raw_ffi = _build_cute_qsa_ffi_call(
        kernel,
        in_specs=(
            jax.ShapeDtypeStruct(q_shape, dt),
            jax.ShapeDtypeStruct(k_shape, dt),
            jax.ShapeDtypeStruct(v_shape, dt),
            jax.ShapeDtypeStruct(do_shape, dt),
            jax.ShapeDtypeStruct((b * hq, ql), jnp.float32),
            jax.ShapeDtypeStruct((b * hq, ql), jnp.float32),
            jax.ShapeDtypeStruct((b_idx, tiles, ql), np.int64),
            jax.ShapeDtypeStruct((b_idx, tiles, ql), np.int64),
            jax.ShapeDtypeStruct((b_idx, tiles, num_qb), jnp.int32),
            jax.ShapeDtypeStruct(qpos_shape, jnp.int32),
            jax.ShapeDtypeStruct(kvpos_shape, jnp.int32),
            jax.ShapeDtypeStruct(kval_shape, jnp.int32),
            jax.ShapeDtypeStruct(qseg_shape, jnp.int32),
            jax.ShapeDtypeStruct(kvseg_shape, jnp.int32),
            jax.ShapeDtypeStruct(dkv_shape, jnp.float32),
            jax.ShapeDtypeStruct(dkv_shape, jnp.float32),
        ),
        out_specs=(
            jax.ShapeDtypeStruct(dkv_shape, jnp.float32),
            jax.ShapeDtypeStruct(dkv_shape, jnp.float32),
        ),
        tag=tag,
        input_output_aliases={14: 0, 15: 1},
    )

    def _call(
        q,
        k,
        v,
        do,
        lse,
        delta,
        mask_lo,
        mask_hi,
        block_has_mask,
        q_pos,
        kv_pos,
        q_phys,
        key_valid,
        q_seg,
        kv_seg,
        dk_in,
        dv_in,
    ):
        _ = q_phys
        if is_bshd:
            q_3d = jnp.reshape(q, q_shape)
            k_3d = jnp.reshape(k, k_shape)
            v_3d = jnp.reshape(v, v_shape)
            do_3d = jnp.reshape(do, do_shape)
        else:
            q_3d = jnp.reshape(jnp.transpose(q, (0, 2, 1, 3)), q_shape)
            k_3d = jnp.reshape(jnp.transpose(k, (0, 2, 1, 3)), k_shape)
            v_3d = jnp.reshape(jnp.transpose(v, (0, 2, 1, 3)), v_shape)
            do_3d = jnp.reshape(jnp.transpose(do, (0, 2, 1, 3)), do_shape)
        lse_bht = jnp.reshape(jnp.transpose(jnp.reshape(lse, (b, ql, hq)), (0, 2, 1)), (b * hq, ql))
        delta_bht = jnp.reshape(jnp.transpose(jnp.reshape(delta, (b, ql, hq)), (0, 2, 1)), (b * hq, ql))
        return raw_ffi(
            q_3d,
            k_3d,
            v_3d,
            do_3d,
            lse_bht,
            delta_bht,
            mask_lo,
            mask_hi,
            block_has_mask,
            q_pos,
            kv_pos,
            key_valid,
            q_seg,
            kv_seg,
            dk_in,
            dv_in,
        )

    return _call


def sm100_cute_qsa_bwd_dkv_d256(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    grad_output: jax.Array,
    lse_log2: jax.Array,
    delta: jax.Array,
    mask_lo: jax.Array,
    mask_hi: jax.Array,
    block_has_mask: jax.Array,
    dk_in: jax.Array,
    dv_in: jax.Array,
    *,
    softmax_scale: float,
    has_tails: bool = False,
    causal: bool = True,
    q_pos: jax.Array | None = None,
    kv_pos: jax.Array | None = None,
    q_phys: jax.Array | None = None,
    key_valid: jax.Array | None = None,
    q_seg: jax.Array | None = None,
    kv_seg: jax.Array | None = None,
    g_splits: int = 1,
    use_fa4_x32: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Execute Blackwell SM100 2-CTA ``tcgen05`` QSA sparse ``bwd_dkv`` for ``D=256``."""
    b, ql, hq, d = map(int, query.shape)
    _, kv, hkv, dv = map(int, key.shape)
    if d != 256 or dv != 256 or int(value.shape[-1]) != 256:
        raise ValueError(f"sm100_cute_qsa_bwd_dkv_d256 requires D=DV=256, got D={d}, DV={value.shape[-1]}.")
    b_idx = int(mask_lo.shape[0])
    if b_idx % b != 0:
        raise ValueError(f"mask_lo.shape[0] ({b_idx}) must be divisible by batch ({b}).")
    hidx = b_idx // b

    has_q_pos = q_pos is not None
    has_kv_pos = has_q_pos and (kv_pos is not None)
    has_q_phys = q_phys is not None
    has_key_valid = key_valid is not None
    has_segments = (q_seg is not None) and (kv_seg is not None)

    q_pos_arr = q_pos.reshape(b * ql) if has_q_pos else jnp.empty((1,), dtype=jnp.int32)
    kv_pos_arr = kv_pos if has_kv_pos else jnp.empty((1, 1), dtype=jnp.int32)
    q_phys_arr = q_phys.reshape(b * ql) if has_q_phys else jnp.empty((1,), dtype=jnp.int32)
    kval_arr = key_valid if has_key_valid else jnp.empty((1, 1), dtype=jnp.int32)
    q_seg_arr = q_seg.reshape(b * ql) if has_segments else jnp.empty((1,), dtype=jnp.int32)
    kv_seg_arr = kv_seg if has_segments else jnp.empty((1, 1), dtype=jnp.int32)

    ffi = get_cute_qsa_bwd_dkv_d256_ffi(
        batch=b,
        q_len=ql,
        kv_len=kv,
        num_heads=hq,
        num_kv_heads=hkv,
        idx_heads=hidx,
        has_tails=bool(has_tails),
        causal=bool(causal),
        has_q_pos=has_q_pos,
        has_kv_pos=has_kv_pos,
        has_q_phys=has_q_phys,
        has_key_valid=has_key_valid,
        has_segments=has_segments,
        softmax_scale=float(softmax_scale),
        dtype=query.dtype,
        g_splits=int(g_splits),
        use_fa4_x32=bool(use_fa4_x32),
    )
    return ffi(
        query,
        key,
        value,
        grad_output,
        lse_log2,
        delta,
        mask_lo,
        mask_hi,
        block_has_mask,
        q_pos_arr,
        kv_pos_arr,
        q_phys_arr,
        kval_arr,
        q_seg_arr,
        kv_seg_arr,
        dk_in,
        dv_in,
    )


__all__ = (
    "CuteQsaBwdDKV256Kernel",
    "get_cute_qsa_bwd_dkv_d256_ffi",
    "has_blackwell_cute_qsa_dkv_support",
    "sm100_cute_qsa_bwd_dkv_d256",
)
