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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL 2-CTA ``tcgen05`` QSA sparse forward (``D=256``).

Implements :class:`CuteQsaFwd256Kernel`, a warp-specialized 2-CTA cooperative
``tcgen05.mma`` (``CtaGroup.TWO``, ``cluster=(2, 1, 1)``, ``BM_cluster=256``
packed across ``G_PACK = gcd(Q_PER_GROUP, 8)`` GQA query heads, ``BN=128`` =
one QSA 128-token KV tile) forward kernel for ``D = DV = 256``.

Architecture (384 threads = 3 warpgroups, ~194 KiB SMEM, 512 TMEM cols, 0 spills):
- **GQA head packing:** Packs ``G_PACK`` consecutive query heads sharing the
  same KV and index head into each ``128``-row CTA tile (``G_PACK=8`` ->
  ``BQ_CLUSTER=32`` on Qwen4-MoE; ``G_PACK=4`` -> ``BQ_CLUSTER=64`` on
  Qwen4-Exp), achieving 0% padding waste, 4x–8x K/V TMA reuse, and exact
  32-Q / 64-Q ``BlockHasMask`` skipping via 4-bit 16-Q sub-block flags.
- **Parallel prologue:** WG0+WG1 (256 threads) cooperatively load stationary
  ``sQ`` (64 KiB) via coalesced 128-bit loads directly into ``SWIZZLE_128B``
  SMEM while WG2 (128 threads) compacts active KV tiles into ``sActiveKt[512]``.
- **WG2 (warps 8–11, 72 regs):** Async 2-CTA TMA multicast producer for
  ``K`` (4-stage ring) and ``V`` (4-stage ring) over compacted ``sActiveKt``
  tiles, plus leader-CTA 2-CTA ``tcgen05`` MMA issuer overlapping ``QK[t+1]``
  in double-buffered TMEM ``S0/S1`` with Softmax and persistent TMEM ``O0/O1``.
- **WG0 & WG1 (warps 0–7, 216 regs):** Split-half 256-thread sparse bitmask
  Softmax (WG0 cols ``0..63`` via ``MaskLo``, WG1 cols ``64..127`` via
  ``MaskHi``), predicated ``@_p ex2.approx.ftz.f32`` skipping ~88% of SFU
  evaluations, lazy ``threshold=8.0`` in-place TMEM ``O`` rescaling, and
  coalesced 128-bit ``bf16``/``fp16`` ``Out`` + base-2 ``LSE`` epilogue.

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
    _MAKE_TMA_B,
    _QSA_BM_64,
    _QSA_INV_TILE_K_128,
    _REG_DEC,
    _REG_INC,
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
)

if _HAS_CUTLASS_SM100:
    from ._sm100_common import (
        _SHFL_I32,
        _cvt8_bf16_sts128,
        _cvt8_f16_sts128,
        _exp2_f32,
        _fence_mbar_init_cluster,
        _fma_f32,
        _fmax_f32,
        _i64_hi_u32,
        _i64_lo_u32,
        _ld_shared_f32,
        _ldg128_sts128,
        _lds128_stg128,
        _log2_f32,
        _make_qsa_mbar_wait,
        _masked_exp2_cvt8_bf16_sts128,
        _masked_exp2_cvt8_f16_sts128,
        _masked_fmax8_f32,
        _mbar_arrive_cta0_release,
        _mbar_arrive_local_release_cta,
        _mbar_init_cnt,
        _popc_u32,
        _rcp_f32,
        _st_shared_f32,
        _stg128_zero,
        _sts128_zero,
        _vote_ballot_nz_u32,
        _vote_ballot_u32,
    )

    _mw_qsa_fwd_pfull = _make_qsa_mbar_wait("fwd_pfull")

    class CuteQsaFwd256Kernel:
        """2-CTA ``cta_group=2`` warp-specialized sparse QSA forward kernel for ``D=256``."""

        def __init__(
            self,
            *,
            batch,
            q_len,
            kv_len,
            num_heads,
            num_kv_heads,
            idx_heads,
            causal,
            has_q_pos,
            has_kv_pos,
            has_q_phys,
            has_key_valid,
            has_segments,
            softmax_scale,
            is_fp16,
            is_bshd_kv,
            save_lse,
        ):
            self.batch = int(batch)
            self.q_len = int(q_len)
            self.kv_len = int(kv_len)
            self.num_heads = int(num_heads)
            self.num_kv_heads = int(num_kv_heads)
            self.idx_heads = int(idx_heads)
            self.dk = 256
            self.dv = 256
            self.causal = bool(causal)
            self.has_q_pos = bool(has_q_pos)
            self.has_kv_pos = bool(has_kv_pos) and self.has_q_pos
            self.need_kv_pos = self.causal and self.has_kv_pos
            self.has_q_phys = bool(has_q_phys)
            self.has_key_valid = bool(has_key_valid)
            self.has_segments = bool(has_segments)
            self.fast_causal_skip = self.causal and (not self.has_q_pos) and (not self.has_q_phys)
            self.scale_f = float(softmax_scale)
            self.scale_log2e = float(softmax_scale) * _LOG2E
            self.is_fp16 = bool(is_fp16)
            self.elem_dtype = _cutlass.Float16 if self.is_fp16 else _cutlass.BFloat16
            self.is_bshd_kv = bool(is_bshd_kv)
            self.save_lse = bool(save_lse)

            self.num_groups = math.lcm(self.idx_heads, self.num_kv_heads)
            self.q_per_group = self.num_heads // self.num_groups
            self.kv_repeat = self.num_groups // self.num_kv_heads
            self.idx_repeat = self.num_groups // self.idx_heads

            self.g_pack = math.gcd(self.q_per_group, 8)
            self.head_subs = self.q_per_group // self.g_pack
            self.h_grid = self.num_groups * self.head_subs
            self.h_total = self.batch * self.h_grid
            self.bq_cta = 128 // self.g_pack
            self.bq_cluster = 256 // self.g_pack
            self.num_q_clusters = (self.q_len + self.bq_cluster - 1) // self.bq_cluster
            # Keep 33.5 MB K/V per (bz, kv_head) L2-resident on long sequences (S >= 4K) while
            # launching heaviest causal q_clusters first so the final wave has only light tiles.
            self.use_bh_outer = self.num_q_clusters >= 128

            self.cta_group = _tcgen05.CtaGroup.TWO
            self.cluster_m = 2
            self.bm_tile = 256
            self.bm_cta = 128
            self.bn_tile = 128
            self.bk = 64

            self.num_k_qk = 4
            self.num_v_halves = 2
            # SMEM: sQ(64) + sK(48, 6 bufs) + sV(48, 6 bufs) + sP(64, 2 stages) + aux(2.3) = 226.3 KiB <= 227 KiB
            self.num_k_bufs = 6
            self.num_v_bufs = 6
            self.num_p_stages = 2

            self.tiles_128 = (self.kv_len + _QSA_INV_TILE_K_128 - 1) // _QSA_INV_TILE_K_128
            self.num_qb = (self.q_len + _QSA_BM_64 - 1) // _QSA_BM_64
            if self.tiles_128 > 512:
                raise ValueError(f"CuteQsaFwd256Kernel supports tiles_128 <= 512, got {self.tiles_128}.")

            self.num_threads = 384
            self.tma_warp_id = 8
            self.mma_warp_id = 9
            # 384 thr (3 WGs): initial 168/thr -> 504 pool (224 + 224 + 56 = 504!)
            self.reg_wg_soft = 224
            self.reg_wg_tma = 56
            self.b_slice_tx_bytes = self.bn_tile * self.bk * 2  # 16 KiB / cluster
            self.tmem_alloc_cols = 512

            k_mbar_cnt = self.num_k_bufs * 2
            v_mbar_cnt = self.num_v_bufs * 2

            @_cute.struct
            class _QsaFwd256SharedStorage:
                k_mbar: _cute.struct.MemRange[_cutlass.Int64, k_mbar_cnt]
                v_mbar: _cute.struct.MemRange[_cutlass.Int64, v_mbar_cnt]
                s_mbar: _cute.struct.MemRange[_cutlass.Int64, 4]
                pv_mbar: _cute.struct.MemRange[_cutlass.Int64, 4]
                p_full_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                s_rm: _cute.struct.MemRange[_cutlass.Float32, 258]
                tmem_dealloc_mbar: _cutlass.Int64
                tmem_holding_buf: _cutlass.Int32

            self.shared_storage = _QsaFwd256SharedStorage

        @_cute.kernel
        def kernel(
            self,
            tiled_mma_qk_zero: _cute.TiledMma,
            tiled_mma_qk_acc: _cute.TiledMma,
            tiled_mma_pv_zero: _cute.TiledMma,
            tiled_mma_pv_acc: _cute.TiledMma,
            tma_atom_k: _cute.CopyAtom,
            tma_tensor_k: _cute.Tensor,
            tma_atom_v: _cute.CopyAtom,
            tma_tensor_v: _cute.Tensor,
            mQ: _cute.Tensor,
            mMaskLo: _cute.Tensor,
            mMaskHi: _cute.Tensor,
            mBlockHasMask: _cute.Tensor,
            mQPos: _cute.Tensor,
            mKVPos: _cute.Tensor,
            mKeyValid: _cute.Tensor,
            mQSeg: _cute.Tensor,
            mKVSeg: _cute.Tensor,
            mO: _cute.Tensor,
            mLSE: _cute.Tensor,
            sQ_layout: _cute.ComposedLayout,
            sK_layout: _cute.ComposedLayout,
            sV_layout: _cute.ComposedLayout,
            sP_layout: _cute.ComposedLayout,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, _ = _cute.arch.block_idx()
            warp_idx = _cute.arch.make_warp_uniform(_cute.arch.warp_idx())
            cta_rank = _cute.arch.make_warp_uniform(_cute.arch.block_idx_in_cluster())
            is_leader_cta = cta_rank == _cutlass.Int32(0)

            cluster_x = bidx >> _cutlass.Int32(1)
            if _cutlass.const_expr(self.use_bh_outer):
                bh_id = cluster_x // _cutlass.Int32(self.num_q_clusters)
                q_cluster_raw = cluster_x - bh_id * _cutlass.Int32(self.num_q_clusters)
            else:
                q_cluster_raw = cluster_x // _cutlass.Int32(self.h_total)
                bh_id = cluster_x - q_cluster_raw * _cutlass.Int32(self.h_total)
            if _cutlass.const_expr(self.batch == 1):
                bz = _cutlass.Int32(0)
                h_grid_id = bh_id
            else:
                bz = bh_id // _cutlass.Int32(self.h_grid)
                h_grid_id = bh_id - bz * _cutlass.Int32(self.h_grid)

            if _cutlass.const_expr(self.head_subs == 1):
                grp = h_grid_id
                g_pack_base = grp * _cutlass.Int32(self.q_per_group)
            else:
                grp = h_grid_id // _cutlass.Int32(self.head_subs)
                h_sub = h_grid_id - grp * _cutlass.Int32(self.head_subs)
                g_pack_base = grp * _cutlass.Int32(self.q_per_group) + h_sub * _cutlass.Int32(self.g_pack)

            if _cutlass.const_expr(self.kv_repeat == 1):
                kv_head = grp
            else:
                kv_head = grp // _cutlass.Int32(self.kv_repeat)
            if _cutlass.const_expr(self.idx_repeat == 1):
                idx_head = grp
            else:
                idx_head = grp // _cutlass.Int32(self.idx_repeat)

            if _cutlass.const_expr(self.causal):
                q_cluster = _cutlass.Int32(self.num_q_clusters - 1) - q_cluster_raw
            else:
                q_cluster = q_cluster_raw

            bi = bz * _cutlass.Int32(self.idx_heads) + idx_head
            q_cluster_base = q_cluster * _cutlass.Int32(self.bq_cluster)
            my_q_base = q_cluster_base + cta_rank * _cutlass.Int32(self.bq_cta)

            kv_bh = bz * _cutlass.Int32(self.num_kv_heads) + kv_head
            if _cutlass.const_expr(self.is_bshd_kv and self.batch > 1):
                k_tile_base_tma = bz * _cutlass.Int32(self.kv_len // self.bn_tile)
                v_sub_base_tma = bz * _cutlass.Int32(self.kv_len // self.bk)
                kv_slice_id = kv_head
            else:
                k_tile_base_tma = _cutlass.Int32(0)
                v_sub_base_tma = _cutlass.Int32(0)
                if _cutlass.const_expr(self.is_bshd_kv):
                    kv_slice_id = kv_head
                else:
                    kv_slice_id = kv_bh

            smem = _cu_utils.SmemAllocator()
            sQ = _alloc_smem_tensor(smem, self.elem_dtype, sQ_layout, byte_alignment=1024)
            sK = _alloc_smem_tensor(smem, self.elem_dtype, sK_layout, byte_alignment=1024)
            sV = _alloc_smem_tensor(smem, self.elem_dtype, sV_layout, byte_alignment=1024)
            sP = _alloc_smem_tensor(smem, self.elem_dtype, sP_layout, byte_alignment=1024)
            sActiveKt = smem.allocate_tensor(_cutlass.Int16, _cute.make_layout((512,)), byte_alignment=16)
            sNumActive = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((1,)), byte_alignment=16)
            storage = smem.allocate(self.shared_storage)

            cta_layout_vmnk = _cute.make_layout((self.cluster_m, 1, 1, 1))
            pipe_k = _cu_pipe.PipelineTmaUmma.create(
                barrier_storage=storage.k_mbar.data_ptr(),
                num_stages=self.num_k_bufs,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                tx_count=self.b_slice_tx_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_v = _cu_pipe.PipelineTmaUmma.create(
                barrier_storage=storage.v_mbar.data_ptr(),
                num_stages=self.num_v_bufs,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                tx_count=self.b_slice_tx_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_s = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.s_mbar.data_ptr(),
                num_stages=2,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_pv = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.pv_mbar.data_ptr(),
                num_stages=2,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )

            tmem_bar = _cu_pipe.NamedBarrier(barrier_id=1, num_threads=self.num_threads)
            bar_soft = _cu_pipe.NamedBarrier(barrier_id=2, num_threads=256)
            wg0_bar = _cu_pipe.NamedBarrier(barrier_id=3, num_threads=128)
            wg1_bar = _cu_pipe.NamedBarrier(barrier_id=4, num_threads=128)
            wg2_bar = _cu_pipe.NamedBarrier(barrier_id=5, num_threads=128)

            p_full_u32 = _cutlass.Uint32(storage.p_full_mbar.data_ptr().toint())
            s_rm_u32 = _cutlass.Uint32(storage.s_rm.data_ptr().toint())
            s_flag_base_u32 = s_rm_u32 + _cutlass.Uint32(256 * 4)

            if tidx == _cutlass.Int32(0):
                if is_leader_cta:
                    for s_i in _cutlass.range_constexpr(2):
                        _mbar_init_cnt(p_full_u32 + _cutlass.Uint32(s_i * 8), _cutlass.Uint32(2))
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

            # ---- Parallel Prologue: WG0+WG1 load stationary sQ into SW128 SMEM while WG2 compacts sActiveKt ----
            if tidx < _cutlass.Int32(256):
                q_s_base = _cutlass.Uint32(sQ.iterator.toint())
                q_m_base = _cutlass.Int64(mQ.iterator.toint())
                q_r_loc = tidx >> _cutlass.Int32(3)
                q_c8 = tidx & _cutlass.Int32(7)
                q_c8_u32 = _cutlass.Uint32(q_c8)
                q_col_in = q_c8 << _cutlass.Int32(3)
                q_ql_i32 = _cutlass.Int32(self.q_len)
                q_hq_i64 = _cutlass.Int64(self.num_heads)
                q_bz_off = _cutlass.Int64(bz) * _cutlass.Int64(self.q_len)

                for q_rb in _cutlass.range_constexpr(4):
                    q_row_s = _cutlass.Int32(q_rb * 32) + q_r_loc
                    if _cutlass.const_expr(self.g_pack == 1):
                        q_qloc = q_row_s
                        q_goff = _cutlass.Int32(0)
                    elif _cutlass.const_expr(self.g_pack == 2):
                        q_qloc = q_row_s >> _cutlass.Int32(1)
                        q_goff = q_row_s & _cutlass.Int32(1)
                    elif _cutlass.const_expr(self.g_pack == 4):
                        q_qloc = q_row_s >> _cutlass.Int32(2)
                        q_goff = q_row_s & _cutlass.Int32(3)
                    else:
                        q_qloc = q_row_s >> _cutlass.Int32(3)
                        q_goff = q_row_s & _cutlass.Int32(7)
                    q_g_idx = my_q_base + q_qloc
                    q_h_idx = g_pack_base + q_goff
                    q_sw = _cutlass.Uint32(q_row_s) & _cutlass.Uint32(7)
                    q_s_row_off = _cutlass.Uint32(q_row_s) * _cutlass.Uint32(128) + (q_c8_u32 ^ q_sw) * _cutlass.Uint32(
                        16
                    )
                    q_g_row_base = ((q_bz_off + _cutlass.Int64(q_g_idx)) * q_hq_i64 + _cutlass.Int64(q_h_idx)) * (
                        _cutlass.Int64(256)
                    )
                    for q_st in _cutlass.range_constexpr(4):
                        q_s_addr = q_s_base + _cutlass.Uint32(q_st * 16384) + q_s_row_off
                        if q_g_idx < q_ql_i32:
                            q_g_addr = q_m_base + (
                                q_g_row_base + _cutlass.Int64(q_st * 64) + _cutlass.Int64(q_col_in)
                            ) * _cutlass.Int64(2)
                            _ldg128_sts128(q_g_addr, q_s_addr)
                        else:
                            _sts128_zero(q_s_addr)
                _cute.arch.fence_view_async_shared()
            else:
                p_t2 = tidx - _cutlass.Int32(256)
                p_tiles_i32 = _cutlass.Int32(self.tiles_128)
                p_num_qb_i32 = _cutlass.Int32(self.num_qb)
                if _cutlass.const_expr(self.fast_causal_skip):
                    p_max_q = q_cluster_base + _cutlass.Int32(self.bq_cluster - 1)
                    if p_max_q >= _cutlass.Int32(self.q_len):
                        p_max_q = _cutlass.Int32(self.q_len - 1)
                    p_kt_lim = (p_max_q >> _cutlass.Int32(7)) + _cutlass.Int32(1)
                    if p_kt_lim > p_tiles_i32:
                        p_kt_lim = p_tiles_i32
                    if p_kt_lim < _cutlass.Int32(0):
                        p_kt_lim = _cutlass.Int32(0)
                else:
                    p_kt_lim = p_tiles_i32

                p_qb0 = q_cluster_base >> _cutlass.Int32(6)
                p_sub_mask = _cutlass.Int32(0xF)
                if _cutlass.const_expr(self.bq_cluster == 32):
                    if ((q_cluster_base >> _cutlass.Int32(5)) & _cutlass.Int32(1)) == _cutlass.Int32(0):
                        p_sub_mask = _cutlass.Int32(0x3)
                    else:
                        p_sub_mask = _cutlass.Int32(0xC)

                for p_it in _cutlass.range_constexpr(4):
                    p_kt = _cutlass.Int32(p_it * 128) + p_t2
                    if p_kt < p_kt_lim:
                        p_act = _cutlass.Int32(0)
                        if _cutlass.const_expr(self.bq_cluster <= 64):
                            if p_qb0 < p_num_qb_i32:
                                if (mBlockHasMask[bi, p_kt, p_qb0] & p_sub_mask) != _cutlass.Int32(0):
                                    p_act = _cutlass.Int32(1)
                        elif _cutlass.const_expr(self.bq_cluster == 128):
                            if p_qb0 < p_num_qb_i32:
                                if mBlockHasMask[bi, p_kt, p_qb0] != _cutlass.Int32(0):
                                    p_act = _cutlass.Int32(1)
                            if p_qb0 + _cutlass.Int32(1) < p_num_qb_i32:
                                if mBlockHasMask[bi, p_kt, p_qb0 + _cutlass.Int32(1)] != _cutlass.Int32(0):
                                    p_act = _cutlass.Int32(1)
                        else:
                            for p_dqb in _cutlass.range_constexpr(4):
                                p_qbx = p_qb0 + _cutlass.Int32(p_dqb)
                                if p_qbx < p_num_qb_i32:
                                    if mBlockHasMask[bi, p_kt, p_qbx] != _cutlass.Int32(0):
                                        p_act = _cutlass.Int32(1)
                        sActiveKt[p_kt] = _cutlass.Int16(p_act)
                wg2_bar.arrive_and_wait()

                if p_t2 < _cutlass.Int32(32):
                    p_cnt = _cutlass.Int32(0)
                    p_pre_mask = (_cutlass.Uint32(1) << _cutlass.Uint32(p_t2)) - _cutlass.Uint32(1)
                    p_base = _cutlass.Int32(0)
                    while p_base < p_kt_lim:
                        p_k = p_base + p_t2
                        p_v = _cutlass.Int32(0)
                        if p_k < p_kt_lim:
                            if sActiveKt[p_k] != _cutlass.Int16(0):
                                p_v = _cutlass.Int32(1)
                        p_bm = _vote_ballot_u32(p_v)
                        p_pre = _popc_u32(p_bm & p_pre_mask)
                        if p_v != _cutlass.Int32(0):
                            sActiveKt[p_cnt + p_pre] = _cutlass.Int16(p_k)
                        p_cnt = p_cnt + _popc_u32(p_bm)
                        p_base = p_base + _cutlass.Int32(32)
                    if p_t2 == _cutlass.Int32(0):
                        sNumActive[0] = p_cnt

            tmem_bar.arrive_and_wait()
            _cute.arch.cluster_arrive_relaxed()
            _cute.arch.cluster_wait()

            num_active = sNumActive[0]

            tiled_mma_qk_zero.set(_tcgen05.Field.ACCUMULATE, False)
            tiled_mma_qk_acc.set(_tcgen05.Field.ACCUMULATE, True)
            tiled_mma_pv_zero.set(_tcgen05.Field.ACCUMULATE, False)
            tiled_mma_pv_acc.set(_tcgen05.Field.ACCUMULATE, True)

            acc_shape_staged = _cute.append(tiled_mma_qk_zero.partition_shape_C((self.bm_tile, self.bn_tile)), 4)
            tCt_acc_staged = _cute.make_tensor(tmem_base, tiled_mma_qk_zero.make_fragment_C(acc_shape_staged).layout)

            # ---- Warpgroup dispatch ----
            if warp_idx >= _cutlass.Int32(8):
                if _cutlass.const_expr(_REG_DEC is not None):
                    _REG_DEC(self.reg_wg_tma)

                if warp_idx == _cutlass.Int32(self.tma_warp_id):
                    if num_active > _cutlass.Int32(0):
                        thr_mma_qk = tiled_mma_qk_zero.get_slice(cta_rank)
                        thr_mma_pv = tiled_mma_pv_zero.get_slice(cta_rank)
                        sK_grp = _cute.group_modes(sK, 0, 3)
                        sV_grp = _cute.group_modes(sV, 0, 3)

                        k_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.num_k_bufs)
                        v_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.num_v_bufs)
                        gK_h = tma_tensor_k[None, None, kv_slice_id]
                        gV_h = tma_tensor_v[None, None, kv_slice_id]

                        # Prologue: prefetch K[0] first so MMA issues S[0] immediately!
                        kt0_tma = k_tile_base_tma + _cutlass.Int32(sActiveKt[0])
                        gK_0 = _cute.local_tile(gK_h, (self.bn_tile, self.bk), (kt0_tma, None))
                        tCgK0 = thr_mma_qk.partition_B(gK_0)
                        tBsK0, tBgK0 = _cpasync.tma_partition(
                            tma_atom_k, 0, _cute.make_layout(1), sK_grp, _cute.group_modes(tCgK0, 0, 3)
                        )
                        for kk0 in _cutlass.range_constexpr(self.num_k_qk):
                            pipe_k.producer_acquire(k_prod)
                            tma_bar_k0 = pipe_k.producer_get_barrier(k_prod)
                            _cute.copy(tma_atom_k, tBgK0[None, kk0], tBsK0[None, k_prod.index], tma_bar_ptr=tma_bar_k0)
                            k_prod.advance()

                        # Steady-state: match MMA consumption order (K[idx+1] BEFORE V[idx]) so K never stalls on sV!
                        for kt_tma_idx in _cutlass.range(0, num_active):
                            if kt_tma_idx + _cutlass.Int32(1) < num_active:
                                kt_n_val = _cutlass.Int32(sActiveKt[kt_tma_idx + _cutlass.Int32(1)])
                                kt_n_tma = k_tile_base_tma + kt_n_val
                                gK_nk = _cute.local_tile(gK_h, (self.bn_tile, self.bk), (kt_n_tma, None))
                                tCgK = thr_mma_qk.partition_B(gK_nk)
                                tBsK, tBgK = _cpasync.tma_partition(
                                    tma_atom_k, 0, _cute.make_layout(1), sK_grp, _cute.group_modes(tCgK, 0, 3)
                                )
                                for kk in _cutlass.range_constexpr(self.num_k_qk):
                                    pipe_k.producer_acquire(k_prod)
                                    tma_bar_k = pipe_k.producer_get_barrier(k_prod)
                                    _cute.copy(
                                        tma_atom_k, tBgK[None, kk], tBsK[None, k_prod.index], tma_bar_ptr=tma_bar_k
                                    )
                                    k_prod.advance()

                            kt_v_val = _cutlass.Int32(sActiveKt[kt_tma_idx])
                            v_sub0 = v_sub_base_tma + (kt_v_val << _cutlass.Int32(1))
                            for vh in _cutlass.range_constexpr(self.num_v_halves):
                                gV_nk = _cute.local_tile(gV_h, (self.bn_tile, self.bk), (vh, None))
                                tCgV = thr_mma_pv.partition_B(gV_nk)
                                tBsV, tBgV = _cpasync.tma_partition(
                                    tma_atom_v, 0, _cute.make_layout(1), sV_grp, _cute.group_modes(tCgV, 0, 3)
                                )
                                for kv_sub in _cutlass.range_constexpr(2):
                                    pipe_v.producer_acquire(v_prod)
                                    tma_bar_v = pipe_v.producer_get_barrier(v_prod)
                                    _cute.copy(
                                        tma_atom_v,
                                        tBgV[None, v_sub0 + _cutlass.Int32(kv_sub)],
                                        tBsV[None, v_prod.index],
                                        tma_bar_ptr=tma_bar_v,
                                    )
                                    v_prod.advance()

                elif warp_idx == _cutlass.Int32(self.mma_warp_id):
                    if is_leader_cta & (num_active > _cutlass.Int32(0)):
                        k_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_k_bufs)
                        v_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_v_bufs)
                        s_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 2)
                        pv_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 2)

                        tCrQ = tiled_mma_qk_zero.make_fragment_A(sQ)
                        tCrK = tiled_mma_qk_zero.make_fragment_B(sK)
                        tCrP = tiled_mma_pv_zero.make_fragment_A(sP)
                        tCrV = tiled_mma_pv_zero.make_fragment_B(sV)
                        num_k_blocks = _cute.size(tCrQ, mode=[2])

                        # Prologue: S[0] = Q @ K[kt0]^T -> TMEM stage 0
                        pipe_s.producer_acquire(s_prod)
                        tCt_s0 = tCt_acc_staged[None, None, None, s_prod.index]
                        for kk_p in _cutlass.range_constexpr(self.num_k_qk):
                            pipe_k.consumer_wait(k_cons)
                            tCrQ_0 = tCrQ[None, None, None, kk_p]
                            tCrK_0 = tCrK[None, None, None, k_cons.index]
                            if _cutlass.const_expr(kk_p == 0):
                                _cute.gemm(
                                    tiled_mma_qk_zero, tCt_s0, tCrQ_0[None, None, 0], tCrK_0[None, None, 0], tCt_s0
                                )
                                for ki_p in _cutlass.range_constexpr(1, num_k_blocks):
                                    _cute.gemm(
                                        tiled_mma_qk_acc,
                                        tCt_s0,
                                        tCrQ_0[None, None, ki_p],
                                        tCrK_0[None, None, ki_p],
                                        tCt_s0,
                                    )
                            else:
                                for ki_p in _cutlass.range_constexpr(num_k_blocks):
                                    _cute.gemm(
                                        tiled_mma_qk_acc,
                                        tCt_s0,
                                        tCrQ_0[None, None, ki_p],
                                        tCrK_0[None, None, ki_p],
                                        tCt_s0,
                                    )
                            pipe_k.consumer_release(k_cons)
                            k_cons.advance()
                        pipe_s.producer_commit(s_prod)
                        s_prod.advance()

                        # Steady-state: overlap Q@K[idx+1] with Softmax(S[idx]) & persistent O += P[idx]@V[idx]
                        for kt_m in _cutlass.range(0, num_active):
                            if kt_m + _cutlass.Int32(1) < num_active:
                                pipe_s.producer_acquire(s_prod)
                                tCt_s_m = tCt_acc_staged[None, None, None, s_prod.index]
                                for kk_m in _cutlass.range_constexpr(self.num_k_qk):
                                    pipe_k.consumer_wait(k_cons)
                                    tCrQ_s = tCrQ[None, None, None, kk_m]
                                    tCrK_s = tCrK[None, None, None, k_cons.index]
                                    if _cutlass.const_expr(kk_m == 0):
                                        _cute.gemm(
                                            tiled_mma_qk_zero,
                                            tCt_s_m,
                                            tCrQ_s[None, None, 0],
                                            tCrK_s[None, None, 0],
                                            tCt_s_m,
                                        )
                                        for ki_m in _cutlass.range_constexpr(1, num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_qk_acc,
                                                tCt_s_m,
                                                tCrQ_s[None, None, ki_m],
                                                tCrK_s[None, None, ki_m],
                                                tCt_s_m,
                                            )
                                    else:
                                        for ki_m in _cutlass.range_constexpr(num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_qk_acc,
                                                tCt_s_m,
                                                tCrQ_s[None, None, ki_m],
                                                tCrK_s[None, None, ki_m],
                                                tCt_s_m,
                                            )
                                    pipe_k.consumer_release(k_cons)
                                    k_cons.advance()
                                pipe_s.producer_commit(s_prod)
                                s_prod.advance()

                            p_slot_m = kt_m & _cutlass.Int32(1)
                            p_phase_m = (kt_m >> _cutlass.Int32(1)) & _cutlass.Int32(1)
                            _mw_qsa_fwd_pfull(p_full_u32 + _cutlass.Uint32(p_slot_m * 8), _cutlass.Uint32(p_phase_m))

                            pipe_pv.producer_acquire(pv_prod)
                            p_base_slice = p_slot_m << _cutlass.Int32(1)
                            for vh_m in _cutlass.range_constexpr(self.num_v_halves):
                                tCt_o_m = tCt_acc_staged[None, None, None, _cutlass.Int32(2 + vh_m)]
                                for kv_sub_m in _cutlass.range_constexpr(2):
                                    pipe_v.consumer_wait(v_cons)
                                    tCrP_s = tCrP[None, None, None, p_base_slice + _cutlass.Int32(kv_sub_m)]
                                    tCrV_s = tCrV[None, None, None, v_cons.index]
                                    if (kt_m == _cutlass.Int32(0)) & _cutlass.const_expr(kv_sub_m == 0):
                                        _cute.gemm(
                                            tiled_mma_pv_zero,
                                            tCt_o_m,
                                            tCrP_s[None, None, 0],
                                            tCrV_s[None, None, 0],
                                            tCt_o_m,
                                        )
                                        for ki_v0 in _cutlass.range_constexpr(1, num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_pv_acc,
                                                tCt_o_m,
                                                tCrP_s[None, None, ki_v0],
                                                tCrV_s[None, None, ki_v0],
                                                tCt_o_m,
                                            )
                                    else:
                                        for ki_v1 in _cutlass.range_constexpr(num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_pv_acc,
                                                tCt_o_m,
                                                tCrP_s[None, None, ki_v1],
                                                tCrV_s[None, None, ki_v1],
                                                tCt_o_m,
                                            )
                                    pipe_v.consumer_release(v_cons)
                                    v_cons.advance()
                            pipe_pv.producer_commit(pv_prod)
                            pv_prod.advance()

            else:
                # ---- WG0 (half_id=0, cols 0..63, MaskLo) & WG1 (half_id=1, cols 64..127, MaskHi) ----
                if _cutlass.const_expr(_REG_INC is not None):
                    _REG_INC(self.reg_wg_soft)

                half_id = warp_idx >> _cutlass.Int32(2)
                tidx_wg = tidx - (half_id << _cutlass.Int32(7))
                lane_id = tidx_wg & _cutlass.Int32(31)
                s_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 2)
                pv_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 2)
                pv_consumed = _cutlass.Int32(0)

                tCt_sample_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                tCt_sub64 = _cute.local_tile(tCt_sample_2d, (self.bm_cta, 64), (0, 0))
                copy_atom_t2r = _cute.make_copy_atom(
                    _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x32, pack=_tcgen05.Pack.NONE),
                    _cutlass.Float32,
                )
                tiled_t2r = _tcgen05.make_tmem_copy(copy_atom_t2r, tCt_sub64)
                thr_t2r = tiled_t2r.get_slice(tidx_wg)
                copy_atom_r2t = _cute.make_copy_atom(
                    _tcgen05.St32x32bOp(repeat=_tcgen05.Repetition.x32),
                    _cutlass.Float32,
                )
                tiled_r2t = _tcgen05.make_tmem_copy(copy_atom_r2t, tCt_sub64)
                thr_r2t = tiled_r2t.get_slice(tidx_wg)

                c_sub64 = _cute.make_identity_tensor((self.bm_cta, 64))
                tDc = thr_t2r.partition_D(c_sub64)
                row_loc = tDc[0][0]
                tDr_s = _cute.make_rmem_tensor(tDc.shape, _cutlass.Float32)

                sP_base_u32 = _cutlass.Uint32(sP.iterator.toint())
                sP_row_base = (
                    sP_base_u32
                    + _cutlass.Uint32(half_id) * _cutlass.Uint32(16384)
                    + _cutlass.Uint32(row_loc) * _cutlass.Uint32(128)
                )
                sP_sw_bits = (sP_row_base >> _cutlass.Uint32(7)) & _cutlass.Uint32(7)

                if _cutlass.const_expr(self.g_pack == 1):
                    q_loc_r = row_loc
                    g_off_r = _cutlass.Int32(0)
                elif _cutlass.const_expr(self.g_pack == 2):
                    q_loc_r = row_loc >> _cutlass.Int32(1)
                    g_off_r = row_loc & _cutlass.Int32(1)
                elif _cutlass.const_expr(self.g_pack == 4):
                    q_loc_r = row_loc >> _cutlass.Int32(2)
                    g_off_r = row_loc & _cutlass.Int32(3)
                else:
                    q_loc_r = row_loc >> _cutlass.Int32(3)
                    g_off_r = row_loc & _cutlass.Int32(7)

                my_q = my_q_base + q_loc_r
                my_h = g_pack_base + g_off_r
                seq_q_i32 = _cutlass.Int32(self.q_len)
                seq_k_i32 = _cutlass.Int32(self.kv_len)
                my_q_ok = my_q < seq_q_i32
                my_row = bz * seq_q_i32 + my_q
                my_row_safe = my_row
                if my_q >= seq_q_i32:
                    my_row_safe = _cutlass.Int32(0)

                my_q_seg = _cutlass.Int32(0)
                if _cutlass.const_expr(self.has_segments):
                    my_q_seg = mQSeg[my_row_safe]
                my_q_pos = _cutlass.Int32(0)
                if _cutlass.const_expr(self.need_kv_pos):
                    my_q_pos = mQPos[my_row_safe]

                m_scale = _cutlass.Float32(-1.0e38)
                l_half = _cutlass.Float32(0.0)
                scale_l2 = _cutlass.Float32(self.scale_log2e)
                neg_inf = _cutlass.Float32(-1.0e38)
                col_half_off = half_id * _cutlass.Int32(64)
                other_half = _cutlass.Int32(1) - half_id
                rm_my_addr = s_rm_u32 + _cutlass.Uint32((half_id * _cutlass.Int32(128) + row_loc) * _cutlass.Int32(4))
                rm_other_addr = s_rm_u32 + _cutlass.Uint32(
                    (other_half * _cutlass.Int32(128) + row_loc) * _cutlass.Int32(4)
                )

                for kt_idx in _cutlass.range(0, num_active):
                    kt_val = _cutlass.Int32(sActiveKt[kt_idx])
                    k_base = kt_val * _cutlass.Int32(self.bn_tile)
                    col_base = k_base + col_half_off

                    # Load 64-bit tile mask directly (no cross-iteration live Int64 register pressure)
                    m_lo32 = _cutlass.Uint32(0)
                    m_hi32 = _cutlass.Uint32(0)
                    if my_q_ok:
                        m64_w = _cutlass.Int64(0)
                        if half_id == _cutlass.Int32(0):
                            m64_w = mMaskLo[bi, kt_val, my_q]
                        else:
                            m64_w = mMaskHi[bi, kt_val, my_q]
                        m_lo32 = _i64_lo_u32(m64_w)
                        m_hi32 = _i64_hi_u32(m64_w)

                    if _cutlass.const_expr(self.has_key_valid):
                        kj_vl = col_base + lane_id
                        kj_vh = kj_vl + _cutlass.Int32(32)
                        ok_vl = _cutlass.Int32(0)
                        if kj_vl < seq_k_i32:
                            if mKeyValid[bz, kj_vl] != _cutlass.Int32(0):
                                ok_vl = _cutlass.Int32(1)
                        ok_vh = _cutlass.Int32(0)
                        if kj_vh < seq_k_i32:
                            if mKeyValid[bz, kj_vh] != _cutlass.Int32(0):
                                ok_vh = _cutlass.Int32(1)
                        m_lo32 = m_lo32 & _vote_ballot_u32(ok_vl)
                        m_hi32 = m_hi32 & _vote_ballot_u32(ok_vh)

                    if _cutlass.const_expr(self.has_segments or self.need_kv_pos):
                        kj_ml = col_base + lane_id
                        kj_mh = kj_ml + _cutlass.Int32(32)
                        kvs_l = _cutlass.Int32(-1)
                        kvs_h = _cutlass.Int32(-1)
                        kvp_l = _cutlass.Int32(0x7FFFFFFF)
                        kvp_h = _cutlass.Int32(0x7FFFFFFF)
                        if kj_ml < seq_k_i32:
                            if _cutlass.const_expr(self.has_segments):
                                kvs_l = mKVSeg[bz, kj_ml]
                            if _cutlass.const_expr(self.need_kv_pos):
                                kvp_l = mKVPos[bz, kj_ml]
                        if kj_mh < seq_k_i32:
                            if _cutlass.const_expr(self.has_segments):
                                kvs_h = mKVSeg[bz, kj_mh]
                            if _cutlass.const_expr(self.need_kv_pos):
                                kvp_h = mKVPos[bz, kj_mh]
                        f_lo = _cutlass.Uint32(0)
                        f_hi = _cutlass.Uint32(0)
                        for fm_j in _cutlass.range_constexpr(32):
                            ok_fl = _cutlass.Int32(1)
                            ok_fh = _cutlass.Int32(1)
                            if _cutlass.const_expr(self.has_segments):
                                if _SHFL_I32[fm_j](kvs_l) != my_q_seg:
                                    ok_fl = _cutlass.Int32(0)
                                if _SHFL_I32[fm_j](kvs_h) != my_q_seg:
                                    ok_fh = _cutlass.Int32(0)
                            if _cutlass.const_expr(self.need_kv_pos):
                                if _SHFL_I32[fm_j](kvp_l) > my_q_pos:
                                    ok_fl = _cutlass.Int32(0)
                                if _SHFL_I32[fm_j](kvp_h) > my_q_pos:
                                    ok_fh = _cutlass.Int32(0)
                            if ok_fl != _cutlass.Int32(0):
                                f_lo = f_lo | _cutlass.Uint32(1 << fm_j)
                            if ok_fh != _cutlass.Int32(0):
                                f_hi = f_hi | _cutlass.Uint32(1 << fm_j)
                        m_lo32 = m_lo32 & f_lo
                        m_hi32 = m_hi32 & f_hi

                    # 1. Drain 64-col S_tmem & IMMEDIATELY release TMEM for QK[kt_idx+2]!
                    pipe_s.consumer_wait(s_cons)
                    tCt_s_2d = tCt_acc_staged[None, None, None, s_cons.index][(None, None), 0, 0]
                    tDt_s = thr_t2r.partition_S(_cute.local_tile(tCt_s_2d, (self.bm_cta, 64), (0, half_id)))
                    _cute.copy(tiled_t2r, tDt_s, tDr_s)
                    _cute.arch.fence_view_async_tmem_load()
                    pipe_s.consumer_release(s_cons)
                    s_cons.advance()

                    # 2. Warp-uniform masked row_max (dense 0xFFFFFFFF / fused 8-wide byte-gated / zero skip)
                    # Record lo_mode/hi_mode (0=zero, 1=sparse, 2=full) to skip redundant Step 5 warp votes!
                    rm_half = neg_inf
                    lo_mode = _cutlass.Int32(0)
                    hi_mode = _cutlass.Int32(0)
                    if _vote_ballot_nz_u32(m_lo32 | m_hi32) != _cutlass.Uint32(0):
                        m0 = neg_inf
                        m1 = neg_inf
                        m2 = neg_inf
                        m3 = neg_inf
                        if _vote_ballot_nz_u32(m_lo32 ^ _cutlass.Uint32(0xFFFFFFFF)) == _cutlass.Uint32(0):
                            lo_mode = _cutlass.Int32(2)
                            for q4_lf in _cutlass.range_constexpr(8):
                                qlf = q4_lf * 4
                                m0 = _fmax_f32(m0, tDr_s[qlf + 0])
                                m1 = _fmax_f32(m1, tDr_s[qlf + 1])
                                m2 = _fmax_f32(m2, tDr_s[qlf + 2])
                                m3 = _fmax_f32(m3, tDr_s[qlf + 3])
                        elif _vote_ballot_nz_u32(m_lo32) != _cutlass.Uint32(0):
                            lo_mode = _cutlass.Int32(1)
                            for b8_l in _cutlass.range_constexpr(4):
                                b8_mask_l = (m_lo32 >> _cutlass.Uint32(b8_l * 8)) & _cutlass.Uint32(0xFF)
                                if _vote_ballot_nz_u32(b8_mask_l) != _cutlass.Uint32(0):
                                    qlb = b8_l * 8
                                    if _cutlass.const_expr(b8_l == 0):
                                        m0 = _masked_fmax8_f32(
                                            m0,
                                            tDr_s[qlb + 0],
                                            tDr_s[qlb + 1],
                                            tDr_s[qlb + 2],
                                            tDr_s[qlb + 3],
                                            tDr_s[qlb + 4],
                                            tDr_s[qlb + 5],
                                            tDr_s[qlb + 6],
                                            tDr_s[qlb + 7],
                                            b8_mask_l,
                                        )
                                    elif _cutlass.const_expr(b8_l == 1):
                                        m1 = _masked_fmax8_f32(
                                            m1,
                                            tDr_s[qlb + 0],
                                            tDr_s[qlb + 1],
                                            tDr_s[qlb + 2],
                                            tDr_s[qlb + 3],
                                            tDr_s[qlb + 4],
                                            tDr_s[qlb + 5],
                                            tDr_s[qlb + 6],
                                            tDr_s[qlb + 7],
                                            b8_mask_l,
                                        )
                                    elif _cutlass.const_expr(b8_l == 2):
                                        m2 = _masked_fmax8_f32(
                                            m2,
                                            tDr_s[qlb + 0],
                                            tDr_s[qlb + 1],
                                            tDr_s[qlb + 2],
                                            tDr_s[qlb + 3],
                                            tDr_s[qlb + 4],
                                            tDr_s[qlb + 5],
                                            tDr_s[qlb + 6],
                                            tDr_s[qlb + 7],
                                            b8_mask_l,
                                        )
                                    else:
                                        m3 = _masked_fmax8_f32(
                                            m3,
                                            tDr_s[qlb + 0],
                                            tDr_s[qlb + 1],
                                            tDr_s[qlb + 2],
                                            tDr_s[qlb + 3],
                                            tDr_s[qlb + 4],
                                            tDr_s[qlb + 5],
                                            tDr_s[qlb + 6],
                                            tDr_s[qlb + 7],
                                            b8_mask_l,
                                        )
                        if _vote_ballot_nz_u32(m_hi32 ^ _cutlass.Uint32(0xFFFFFFFF)) == _cutlass.Uint32(0):
                            hi_mode = _cutlass.Int32(2)
                            for q4_hf in _cutlass.range_constexpr(8):
                                qhf = 32 + q4_hf * 4
                                m0 = _fmax_f32(m0, tDr_s[qhf + 0])
                                m1 = _fmax_f32(m1, tDr_s[qhf + 1])
                                m2 = _fmax_f32(m2, tDr_s[qhf + 2])
                                m3 = _fmax_f32(m3, tDr_s[qhf + 3])
                        elif _vote_ballot_nz_u32(m_hi32) != _cutlass.Uint32(0):
                            hi_mode = _cutlass.Int32(1)
                            for b8_h in _cutlass.range_constexpr(4):
                                b8_mask_h = (m_hi32 >> _cutlass.Uint32(b8_h * 8)) & _cutlass.Uint32(0xFF)
                                if _vote_ballot_nz_u32(b8_mask_h) != _cutlass.Uint32(0):
                                    qhb = 32 + b8_h * 8
                                    if _cutlass.const_expr(b8_h == 0):
                                        m0 = _masked_fmax8_f32(
                                            m0,
                                            tDr_s[qhb + 0],
                                            tDr_s[qhb + 1],
                                            tDr_s[qhb + 2],
                                            tDr_s[qhb + 3],
                                            tDr_s[qhb + 4],
                                            tDr_s[qhb + 5],
                                            tDr_s[qhb + 6],
                                            tDr_s[qhb + 7],
                                            b8_mask_h,
                                        )
                                    elif _cutlass.const_expr(b8_h == 1):
                                        m1 = _masked_fmax8_f32(
                                            m1,
                                            tDr_s[qhb + 0],
                                            tDr_s[qhb + 1],
                                            tDr_s[qhb + 2],
                                            tDr_s[qhb + 3],
                                            tDr_s[qhb + 4],
                                            tDr_s[qhb + 5],
                                            tDr_s[qhb + 6],
                                            tDr_s[qhb + 7],
                                            b8_mask_h,
                                        )
                                    elif _cutlass.const_expr(b8_h == 2):
                                        m2 = _masked_fmax8_f32(
                                            m2,
                                            tDr_s[qhb + 0],
                                            tDr_s[qhb + 1],
                                            tDr_s[qhb + 2],
                                            tDr_s[qhb + 3],
                                            tDr_s[qhb + 4],
                                            tDr_s[qhb + 5],
                                            tDr_s[qhb + 6],
                                            tDr_s[qhb + 7],
                                            b8_mask_h,
                                        )
                                    else:
                                        m3 = _masked_fmax8_f32(
                                            m3,
                                            tDr_s[qhb + 0],
                                            tDr_s[qhb + 1],
                                            tDr_s[qhb + 2],
                                            tDr_s[qhb + 3],
                                            tDr_s[qhb + 4],
                                            tDr_s[qhb + 5],
                                            tDr_s[qhb + 6],
                                            tDr_s[qhb + 7],
                                            b8_mask_h,
                                        )
                        rm_half = _fmax_f32(_fmax_f32(m0, m1), _fmax_f32(m2, m3))

                    # 3. Exchange 64-col row_max between WG0 and WG1
                    flag_addr = s_flag_base_u32 + _cutlass.Uint32((kt_idx & _cutlass.Int32(1)) * _cutlass.Int32(4))
                    _st_shared_f32(rm_my_addr, rm_half)
                    if tidx == _cutlass.Int32(0):
                        _st_shared_f32(flag_addr, _cutlass.Float32(0.0))
                    bar_soft.arrive_and_wait()
                    rm_other = _ld_shared_f32(rm_other_addr)
                    row_max = _fmax_f32(rm_half, rm_other)

                    # Exact lazy-rescale softmax (threshold=8.0 preserves full BF16/FP16 mantissa!)
                    rm_scaled = neg_inf
                    if row_max > _cutlass.Float32(-1.0e30):
                        rm_scaled = row_max * scale_l2
                    alpha_v = _cutlass.Float32(1.0)
                    my_rescale = _cutlass.Int32(0)
                    if rm_scaled > _cutlass.Float32(-1.0e30):
                        if m_scale <= _cutlass.Float32(-1.0e30):
                            m_scale = rm_scaled
                        elif rm_scaled - m_scale > _cutlass.Float32(8.0):
                            alpha_v = _exp2_f32(m_scale - rm_scaled)
                            m_scale = rm_scaled
                            my_rescale = _cutlass.Int32(1)
                    shift_v = _cutlass.Float32(0.0)
                    if m_scale > _cutlass.Float32(-1.0e30):
                        shift_v = m_scale
                    if my_rescale == _cutlass.Int32(1):
                        _st_shared_f32(flag_addr, _cutlass.Float32(1.0))

                    # 4. Ensure PV[kt_idx-2] finished reading sP[kt_idx & 1] (2 tiles ago -> 0c wait!)
                    p_slot = kt_idx & _cutlass.Int32(1)
                    if (kt_idx >= _cutlass.Int32(2)) & (pv_consumed < kt_idx - _cutlass.Int32(1)):
                        pipe_pv.consumer_wait(pv_cons)
                        pipe_pv.consumer_release(pv_cons)
                        pv_cons.advance()
                        pv_consumed = pv_consumed + _cutlass.Int32(1)

                    # 5. Warp-uniform fused exp2 -> SW128 sP[p_slot] (dense 0xFFFFFFFF / fused 8-wide / zero skip)
                    rs0 = _cutlass.Float32(0.0)
                    rs1 = _cutlass.Float32(0.0)
                    rs2 = _cutlass.Float32(0.0)
                    rs3 = _cutlass.Float32(0.0)
                    neg_shift_v = _cutlass.Float32(0.0) - shift_v
                    sP_row_cur = sP_row_base + _cutlass.Uint32(p_slot) * _cutlass.Uint32(32768)

                    if lo_mode == _cutlass.Int32(2):
                        for c8_lf in _cutlass.range_constexpr(4):
                            blf = c8_lf * 8
                            plf0 = _exp2_f32(_fma_f32(tDr_s[blf + 0], scale_l2, neg_shift_v))
                            plf1 = _exp2_f32(_fma_f32(tDr_s[blf + 1], scale_l2, neg_shift_v))
                            plf2 = _exp2_f32(_fma_f32(tDr_s[blf + 2], scale_l2, neg_shift_v))
                            plf3 = _exp2_f32(_fma_f32(tDr_s[blf + 3], scale_l2, neg_shift_v))
                            plf4 = _exp2_f32(_fma_f32(tDr_s[blf + 4], scale_l2, neg_shift_v))
                            plf5 = _exp2_f32(_fma_f32(tDr_s[blf + 5], scale_l2, neg_shift_v))
                            plf6 = _exp2_f32(_fma_f32(tDr_s[blf + 6], scale_l2, neg_shift_v))
                            plf7 = _exp2_f32(_fma_f32(tDr_s[blf + 7], scale_l2, neg_shift_v))
                            rs0 = rs0 + (plf0 + plf4)
                            rs1 = rs1 + (plf1 + plf5)
                            rs2 = rs2 + (plf2 + plf6)
                            rs3 = rs3 + (plf3 + plf7)
                            addr_plf = sP_row_cur + ((_cutlass.Uint32(c8_lf) ^ sP_sw_bits) * _cutlass.Uint32(16))
                            if _cutlass.const_expr(self.is_fp16):
                                _cvt8_f16_sts128(addr_plf, plf0, plf1, plf2, plf3, plf4, plf5, plf6, plf7)
                            else:
                                _cvt8_bf16_sts128(addr_plf, plf0, plf1, plf2, plf3, plf4, plf5, plf6, plf7)
                    elif lo_mode != _cutlass.Int32(0):
                        for c8_l in _cutlass.range_constexpr(4):
                            addr_pl = sP_row_cur + ((_cutlass.Uint32(c8_l) ^ sP_sw_bits) * _cutlass.Uint32(16))
                            e8_mask_l = (m_lo32 >> _cutlass.Uint32(c8_l * 8)) & _cutlass.Uint32(0xFF)
                            if _vote_ballot_nz_u32(e8_mask_l) == _cutlass.Uint32(0):
                                _sts128_zero(addr_pl)
                            else:
                                bl = c8_l * 8
                                if _cutlass.const_expr(self.is_fp16):
                                    if _cutlass.const_expr(c8_l == 0):
                                        rs0 = _masked_exp2_cvt8_f16_sts128(
                                            addr_pl,
                                            tDr_s[bl + 0],
                                            tDr_s[bl + 1],
                                            tDr_s[bl + 2],
                                            tDr_s[bl + 3],
                                            tDr_s[bl + 4],
                                            tDr_s[bl + 5],
                                            tDr_s[bl + 6],
                                            tDr_s[bl + 7],
                                            scale_l2,
                                            neg_shift_v,
                                            e8_mask_l,
                                            rs0,
                                        )
                                    elif _cutlass.const_expr(c8_l == 1):
                                        rs1 = _masked_exp2_cvt8_f16_sts128(
                                            addr_pl,
                                            tDr_s[bl + 0],
                                            tDr_s[bl + 1],
                                            tDr_s[bl + 2],
                                            tDr_s[bl + 3],
                                            tDr_s[bl + 4],
                                            tDr_s[bl + 5],
                                            tDr_s[bl + 6],
                                            tDr_s[bl + 7],
                                            scale_l2,
                                            neg_shift_v,
                                            e8_mask_l,
                                            rs1,
                                        )
                                    elif _cutlass.const_expr(c8_l == 2):
                                        rs2 = _masked_exp2_cvt8_f16_sts128(
                                            addr_pl,
                                            tDr_s[bl + 0],
                                            tDr_s[bl + 1],
                                            tDr_s[bl + 2],
                                            tDr_s[bl + 3],
                                            tDr_s[bl + 4],
                                            tDr_s[bl + 5],
                                            tDr_s[bl + 6],
                                            tDr_s[bl + 7],
                                            scale_l2,
                                            neg_shift_v,
                                            e8_mask_l,
                                            rs2,
                                        )
                                    else:
                                        rs3 = _masked_exp2_cvt8_f16_sts128(
                                            addr_pl,
                                            tDr_s[bl + 0],
                                            tDr_s[bl + 1],
                                            tDr_s[bl + 2],
                                            tDr_s[bl + 3],
                                            tDr_s[bl + 4],
                                            tDr_s[bl + 5],
                                            tDr_s[bl + 6],
                                            tDr_s[bl + 7],
                                            scale_l2,
                                            neg_shift_v,
                                            e8_mask_l,
                                            rs3,
                                        )
                                else:
                                    if _cutlass.const_expr(c8_l == 0):
                                        rs0 = _masked_exp2_cvt8_bf16_sts128(
                                            addr_pl,
                                            tDr_s[bl + 0],
                                            tDr_s[bl + 1],
                                            tDr_s[bl + 2],
                                            tDr_s[bl + 3],
                                            tDr_s[bl + 4],
                                            tDr_s[bl + 5],
                                            tDr_s[bl + 6],
                                            tDr_s[bl + 7],
                                            scale_l2,
                                            neg_shift_v,
                                            e8_mask_l,
                                            rs0,
                                        )
                                    elif _cutlass.const_expr(c8_l == 1):
                                        rs1 = _masked_exp2_cvt8_bf16_sts128(
                                            addr_pl,
                                            tDr_s[bl + 0],
                                            tDr_s[bl + 1],
                                            tDr_s[bl + 2],
                                            tDr_s[bl + 3],
                                            tDr_s[bl + 4],
                                            tDr_s[bl + 5],
                                            tDr_s[bl + 6],
                                            tDr_s[bl + 7],
                                            scale_l2,
                                            neg_shift_v,
                                            e8_mask_l,
                                            rs1,
                                        )
                                    elif _cutlass.const_expr(c8_l == 2):
                                        rs2 = _masked_exp2_cvt8_bf16_sts128(
                                            addr_pl,
                                            tDr_s[bl + 0],
                                            tDr_s[bl + 1],
                                            tDr_s[bl + 2],
                                            tDr_s[bl + 3],
                                            tDr_s[bl + 4],
                                            tDr_s[bl + 5],
                                            tDr_s[bl + 6],
                                            tDr_s[bl + 7],
                                            scale_l2,
                                            neg_shift_v,
                                            e8_mask_l,
                                            rs2,
                                        )
                                    else:
                                        rs3 = _masked_exp2_cvt8_bf16_sts128(
                                            addr_pl,
                                            tDr_s[bl + 0],
                                            tDr_s[bl + 1],
                                            tDr_s[bl + 2],
                                            tDr_s[bl + 3],
                                            tDr_s[bl + 4],
                                            tDr_s[bl + 5],
                                            tDr_s[bl + 6],
                                            tDr_s[bl + 7],
                                            scale_l2,
                                            neg_shift_v,
                                            e8_mask_l,
                                            rs3,
                                        )
                    else:
                        for c8_zl in _cutlass.range_constexpr(4):
                            _sts128_zero(sP_row_cur + ((_cutlass.Uint32(c8_zl) ^ sP_sw_bits) * _cutlass.Uint32(16)))

                    if hi_mode == _cutlass.Int32(2):
                        for c8_hf in _cutlass.range_constexpr(4):
                            bhf = 32 + c8_hf * 8
                            phf0 = _exp2_f32(_fma_f32(tDr_s[bhf + 0], scale_l2, neg_shift_v))
                            phf1 = _exp2_f32(_fma_f32(tDr_s[bhf + 1], scale_l2, neg_shift_v))
                            phf2 = _exp2_f32(_fma_f32(tDr_s[bhf + 2], scale_l2, neg_shift_v))
                            phf3 = _exp2_f32(_fma_f32(tDr_s[bhf + 3], scale_l2, neg_shift_v))
                            phf4 = _exp2_f32(_fma_f32(tDr_s[bhf + 4], scale_l2, neg_shift_v))
                            phf5 = _exp2_f32(_fma_f32(tDr_s[bhf + 5], scale_l2, neg_shift_v))
                            phf6 = _exp2_f32(_fma_f32(tDr_s[bhf + 6], scale_l2, neg_shift_v))
                            phf7 = _exp2_f32(_fma_f32(tDr_s[bhf + 7], scale_l2, neg_shift_v))
                            rs0 = rs0 + (phf0 + phf4)
                            rs1 = rs1 + (phf1 + phf5)
                            rs2 = rs2 + (phf2 + phf6)
                            rs3 = rs3 + (phf3 + phf7)
                            addr_phf = sP_row_cur + ((_cutlass.Uint32(4 + c8_hf) ^ sP_sw_bits) * _cutlass.Uint32(16))
                            if _cutlass.const_expr(self.is_fp16):
                                _cvt8_f16_sts128(addr_phf, phf0, phf1, phf2, phf3, phf4, phf5, phf6, phf7)
                            else:
                                _cvt8_bf16_sts128(addr_phf, phf0, phf1, phf2, phf3, phf4, phf5, phf6, phf7)
                    elif hi_mode != _cutlass.Int32(0):
                        for c8_h in _cutlass.range_constexpr(4):
                            addr_ph = sP_row_cur + ((_cutlass.Uint32(4 + c8_h) ^ sP_sw_bits) * _cutlass.Uint32(16))
                            e8_mask_h = (m_hi32 >> _cutlass.Uint32(c8_h * 8)) & _cutlass.Uint32(0xFF)
                            if _vote_ballot_nz_u32(e8_mask_h) == _cutlass.Uint32(0):
                                _sts128_zero(addr_ph)
                            else:
                                bh = 32 + c8_h * 8
                                if _cutlass.const_expr(self.is_fp16):
                                    if _cutlass.const_expr(c8_h == 0):
                                        rs0 = _masked_exp2_cvt8_f16_sts128(
                                            addr_ph,
                                            tDr_s[bh + 0],
                                            tDr_s[bh + 1],
                                            tDr_s[bh + 2],
                                            tDr_s[bh + 3],
                                            tDr_s[bh + 4],
                                            tDr_s[bh + 5],
                                            tDr_s[bh + 6],
                                            tDr_s[bh + 7],
                                            scale_l2,
                                            neg_shift_v,
                                            e8_mask_h,
                                            rs0,
                                        )
                                    elif _cutlass.const_expr(c8_h == 1):
                                        rs1 = _masked_exp2_cvt8_f16_sts128(
                                            addr_ph,
                                            tDr_s[bh + 0],
                                            tDr_s[bh + 1],
                                            tDr_s[bh + 2],
                                            tDr_s[bh + 3],
                                            tDr_s[bh + 4],
                                            tDr_s[bh + 5],
                                            tDr_s[bh + 6],
                                            tDr_s[bh + 7],
                                            scale_l2,
                                            neg_shift_v,
                                            e8_mask_h,
                                            rs1,
                                        )
                                    elif _cutlass.const_expr(c8_h == 2):
                                        rs2 = _masked_exp2_cvt8_f16_sts128(
                                            addr_ph,
                                            tDr_s[bh + 0],
                                            tDr_s[bh + 1],
                                            tDr_s[bh + 2],
                                            tDr_s[bh + 3],
                                            tDr_s[bh + 4],
                                            tDr_s[bh + 5],
                                            tDr_s[bh + 6],
                                            tDr_s[bh + 7],
                                            scale_l2,
                                            neg_shift_v,
                                            e8_mask_h,
                                            rs2,
                                        )
                                    else:
                                        rs3 = _masked_exp2_cvt8_f16_sts128(
                                            addr_ph,
                                            tDr_s[bh + 0],
                                            tDr_s[bh + 1],
                                            tDr_s[bh + 2],
                                            tDr_s[bh + 3],
                                            tDr_s[bh + 4],
                                            tDr_s[bh + 5],
                                            tDr_s[bh + 6],
                                            tDr_s[bh + 7],
                                            scale_l2,
                                            neg_shift_v,
                                            e8_mask_h,
                                            rs3,
                                        )
                                else:
                                    if _cutlass.const_expr(c8_h == 0):
                                        rs0 = _masked_exp2_cvt8_bf16_sts128(
                                            addr_ph,
                                            tDr_s[bh + 0],
                                            tDr_s[bh + 1],
                                            tDr_s[bh + 2],
                                            tDr_s[bh + 3],
                                            tDr_s[bh + 4],
                                            tDr_s[bh + 5],
                                            tDr_s[bh + 6],
                                            tDr_s[bh + 7],
                                            scale_l2,
                                            neg_shift_v,
                                            e8_mask_h,
                                            rs0,
                                        )
                                    elif _cutlass.const_expr(c8_h == 1):
                                        rs1 = _masked_exp2_cvt8_bf16_sts128(
                                            addr_ph,
                                            tDr_s[bh + 0],
                                            tDr_s[bh + 1],
                                            tDr_s[bh + 2],
                                            tDr_s[bh + 3],
                                            tDr_s[bh + 4],
                                            tDr_s[bh + 5],
                                            tDr_s[bh + 6],
                                            tDr_s[bh + 7],
                                            scale_l2,
                                            neg_shift_v,
                                            e8_mask_h,
                                            rs1,
                                        )
                                    elif _cutlass.const_expr(c8_h == 2):
                                        rs2 = _masked_exp2_cvt8_bf16_sts128(
                                            addr_ph,
                                            tDr_s[bh + 0],
                                            tDr_s[bh + 1],
                                            tDr_s[bh + 2],
                                            tDr_s[bh + 3],
                                            tDr_s[bh + 4],
                                            tDr_s[bh + 5],
                                            tDr_s[bh + 6],
                                            tDr_s[bh + 7],
                                            scale_l2,
                                            neg_shift_v,
                                            e8_mask_h,
                                            rs2,
                                        )
                                    else:
                                        rs3 = _masked_exp2_cvt8_bf16_sts128(
                                            addr_ph,
                                            tDr_s[bh + 0],
                                            tDr_s[bh + 1],
                                            tDr_s[bh + 2],
                                            tDr_s[bh + 3],
                                            tDr_s[bh + 4],
                                            tDr_s[bh + 5],
                                            tDr_s[bh + 6],
                                            tDr_s[bh + 7],
                                            scale_l2,
                                            neg_shift_v,
                                            e8_mask_h,
                                            rs3,
                                        )
                    else:
                        for c8_zh in _cutlass.range_constexpr(4):
                            _sts128_zero(sP_row_cur + ((_cutlass.Uint32(4 + c8_zh) ^ sP_sw_bits) * _cutlass.Uint32(16)))

                    l_half = l_half * alpha_v + ((rs0 + rs1) + (rs2 + rs3))
                    _cute.arch.fence_view_async_shared()
                    bar_soft.arrive_and_wait()

                    # 6. Rare in-place TMEM O rescaling when any row's max jumped > 8.0
                    any_rescale = _ld_shared_f32(flag_addr)
                    if any_rescale > _cutlass.Float32(0.5):
                        if pv_consumed < kt_idx:
                            pipe_pv.consumer_wait(pv_cons)
                            pipe_pv.consumer_release(pv_cons)
                            pv_cons.advance()
                            pv_consumed = pv_consumed + _cutlass.Int32(1)
                        tCt_o0_rs = tCt_acc_staged[None, None, None, 2][(None, None), 0, 0]
                        tDt_o0_s = thr_t2r.partition_S(_cute.local_tile(tCt_o0_rs, (self.bm_cta, 64), (0, half_id)))
                        _cute.copy(tiled_t2r, tDt_o0_s, tDr_s)
                        _cute.arch.fence_view_async_tmem_load()
                        for j_rs0 in _cutlass.range_constexpr(8):
                            b_rs0 = j_rs0 * 8
                            tDr_s[b_rs0 + 0] = tDr_s[b_rs0 + 0] * alpha_v
                            tDr_s[b_rs0 + 1] = tDr_s[b_rs0 + 1] * alpha_v
                            tDr_s[b_rs0 + 2] = tDr_s[b_rs0 + 2] * alpha_v
                            tDr_s[b_rs0 + 3] = tDr_s[b_rs0 + 3] * alpha_v
                            tDr_s[b_rs0 + 4] = tDr_s[b_rs0 + 4] * alpha_v
                            tDr_s[b_rs0 + 5] = tDr_s[b_rs0 + 5] * alpha_v
                            tDr_s[b_rs0 + 6] = tDr_s[b_rs0 + 6] * alpha_v
                            tDr_s[b_rs0 + 7] = tDr_s[b_rs0 + 7] * alpha_v
                        tDt_o0_d = thr_r2t.partition_D(_cute.local_tile(tCt_o0_rs, (self.bm_cta, 64), (0, half_id)))
                        _cute.copy(tiled_r2t, tDr_s, tDt_o0_d)
                        _cute.arch.fence_view_async_tmem_store()

                        tCt_o1_rs = tCt_acc_staged[None, None, None, 3][(None, None), 0, 0]
                        tDt_o1_s = thr_t2r.partition_S(_cute.local_tile(tCt_o1_rs, (self.bm_cta, 64), (0, half_id)))
                        _cute.copy(tiled_t2r, tDt_o1_s, tDr_s)
                        _cute.arch.fence_view_async_tmem_load()
                        for j_rs1 in _cutlass.range_constexpr(8):
                            b_rs1 = j_rs1 * 8
                            tDr_s[b_rs1 + 0] = tDr_s[b_rs1 + 0] * alpha_v
                            tDr_s[b_rs1 + 1] = tDr_s[b_rs1 + 1] * alpha_v
                            tDr_s[b_rs1 + 2] = tDr_s[b_rs1 + 2] * alpha_v
                            tDr_s[b_rs1 + 3] = tDr_s[b_rs1 + 3] * alpha_v
                            tDr_s[b_rs1 + 4] = tDr_s[b_rs1 + 4] * alpha_v
                            tDr_s[b_rs1 + 5] = tDr_s[b_rs1 + 5] * alpha_v
                            tDr_s[b_rs1 + 6] = tDr_s[b_rs1 + 6] * alpha_v
                            tDr_s[b_rs1 + 7] = tDr_s[b_rs1 + 7] * alpha_v
                        tDt_o1_d = thr_r2t.partition_D(_cute.local_tile(tCt_o1_rs, (self.bm_cta, 64), (0, half_id)))
                        _cute.copy(tiled_r2t, tDr_s, tDt_o1_d)
                        _cute.arch.fence_view_async_tmem_store()
                        bar_soft.arrive_and_wait()

                    # 7. Notify MMA (on CTA 0) that sP[p_slot] is ready
                    if tidx == _cutlass.Int32(0):
                        if is_leader_cta:
                            _mbar_arrive_local_release_cta(p_full_u32 + _cutlass.Uint32(p_slot * 8))
                        else:
                            _mbar_arrive_cta0_release(p_full_u32 + _cutlass.Uint32(p_slot * 8))

                # ---- Epilogue: combine l_half, write base-2 LSE & coalesced Out ----
                _st_shared_f32(rm_my_addr, l_half)
                bar_soft.arrive_and_wait()
                l_other = _ld_shared_f32(rm_other_addr)
                l_total = l_half + l_other

                inv_l = _cutlass.Float32(0.0)
                lse_val = _cutlass.Float32(-1.0e30)
                if m_scale > _cutlass.Float32(-1.0e30):
                    safe_l = l_total
                    if safe_l < _cutlass.Float32(1.0e-30):
                        safe_l = _cutlass.Float32(1.0e-30)
                    inv_l = _rcp_f32(safe_l)
                    lse_val = m_scale + _log2_f32(safe_l)

                if _cutlass.const_expr(self.save_lse):
                    if (half_id == _cutlass.Int32(0)) & my_q_ok:
                        mLSE[my_row, my_h] = lse_val

                if pv_consumed < num_active:
                    pipe_pv.consumer_wait(pv_cons)
                    pipe_pv.consumer_release(pv_cons)
                    pv_cons.advance()
                    pv_consumed = pv_consumed + _cutlass.Int32(1)
                if pv_consumed < num_active:
                    pipe_pv.consumer_wait(pv_cons)
                    pipe_pv.consumer_release(pv_cons)
                    pv_cons.advance()
                    pv_consumed = pv_consumed + _cutlass.Int32(1)

                r_local = tidx_wg >> _cutlass.Int32(3)
                c8_vec = tidx_wg & _cutlass.Int32(7)
                c8_vec_u32 = _cutlass.Uint32(c8_vec)
                c8_col_off = c8_vec * _cutlass.Int32(8)
                mO_base_i64 = _cutlass.Int64(mO.iterator.toint())
                bz_q_off = _cutlass.Int64(bz) * _cutlass.Int64(self.q_len)
                hq_i64 = _cutlass.Int64(self.num_heads)

                if num_active == _cutlass.Int32(0):
                    if half_id == _cutlass.Int32(0):
                        for d_sub_z in _cutlass.range_constexpr(4):
                            g_col_z = _cutlass.Int64(d_sub_z * 64) + _cutlass.Int64(c8_col_off)
                            for rb_z in _cutlass.range_constexpr(8):
                                r_z = _cutlass.Int32(rb_z * 16) + r_local
                                if _cutlass.const_expr(self.g_pack == 1):
                                    ql_z = r_z
                                    go_z = _cutlass.Int32(0)
                                elif _cutlass.const_expr(self.g_pack == 2):
                                    ql_z = r_z >> _cutlass.Int32(1)
                                    go_z = r_z & _cutlass.Int32(1)
                                elif _cutlass.const_expr(self.g_pack == 4):
                                    ql_z = r_z >> _cutlass.Int32(2)
                                    go_z = r_z & _cutlass.Int32(3)
                                else:
                                    ql_z = r_z >> _cutlass.Int32(3)
                                    go_z = r_z & _cutlass.Int32(7)
                                qg_z = my_q_base + ql_z
                                if qg_z < seq_q_i32:
                                    hg_z = g_pack_base + go_z
                                    g_addr_z = mO_base_i64 + (
                                        ((bz_q_off + _cutlass.Int64(qg_z)) * hq_i64 + _cutlass.Int64(hg_z))
                                        * _cutlass.Int64(256)
                                        + g_col_z
                                    ) * _cutlass.Int64(2)
                                    _stg128_zero(g_addr_z)
                else:
                    sE_base_h = sP_base_u32 + _cutlass.Uint32(half_id) * _cutlass.Uint32(16384)
                    # Half 0: DV cols 0..127 (WG0 writes 0..63, WG1 writes 64..127)
                    tCt_o0_2d = tCt_acc_staged[None, None, None, 2][(None, None), 0, 0]
                    tDt_o0_e = thr_t2r.partition_S(_cute.local_tile(tCt_o0_2d, (self.bm_cta, 64), (0, half_id)))
                    _cute.copy(tiled_t2r, tDt_o0_e, tDr_s)
                    _cute.arch.fence_view_async_tmem_load()
                    for c8_e0 in _cutlass.range_constexpr(8):
                        addr_e0 = sP_row_base + ((_cutlass.Uint32(c8_e0) ^ sP_sw_bits) * _cutlass.Uint32(16))
                        be0 = c8_e0 * 8
                        if _cutlass.const_expr(self.is_fp16):
                            _cvt8_f16_sts128(
                                addr_e0,
                                tDr_s[be0 + 0] * inv_l,
                                tDr_s[be0 + 1] * inv_l,
                                tDr_s[be0 + 2] * inv_l,
                                tDr_s[be0 + 3] * inv_l,
                                tDr_s[be0 + 4] * inv_l,
                                tDr_s[be0 + 5] * inv_l,
                                tDr_s[be0 + 6] * inv_l,
                                tDr_s[be0 + 7] * inv_l,
                            )
                        else:
                            _cvt8_bf16_sts128(
                                addr_e0,
                                tDr_s[be0 + 0] * inv_l,
                                tDr_s[be0 + 1] * inv_l,
                                tDr_s[be0 + 2] * inv_l,
                                tDr_s[be0 + 3] * inv_l,
                                tDr_s[be0 + 4] * inv_l,
                                tDr_s[be0 + 5] * inv_l,
                                tDr_s[be0 + 6] * inv_l,
                                tDr_s[be0 + 7] * inv_l,
                            )
                    if half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()
                    g_col_e0 = _cutlass.Int64(col_half_off) + _cutlass.Int64(c8_col_off)
                    for rb_e0 in _cutlass.range_constexpr(8):
                        r_e0 = _cutlass.Int32(rb_e0 * 16) + r_local
                        if _cutlass.const_expr(self.g_pack == 1):
                            ql_e0 = r_e0
                            go_e0 = _cutlass.Int32(0)
                        elif _cutlass.const_expr(self.g_pack == 2):
                            ql_e0 = r_e0 >> _cutlass.Int32(1)
                            go_e0 = r_e0 & _cutlass.Int32(1)
                        elif _cutlass.const_expr(self.g_pack == 4):
                            ql_e0 = r_e0 >> _cutlass.Int32(2)
                            go_e0 = r_e0 & _cutlass.Int32(3)
                        else:
                            ql_e0 = r_e0 >> _cutlass.Int32(3)
                            go_e0 = r_e0 & _cutlass.Int32(7)
                        qg_e0 = my_q_base + ql_e0
                        if qg_e0 < seq_q_i32:
                            hg_e0 = g_pack_base + go_e0
                            sw_c8_e0 = c8_vec_u32 ^ (_cutlass.Uint32(r_e0) & _cutlass.Uint32(7))
                            s_addr_e0 = (
                                sE_base_h + _cutlass.Uint32(r_e0) * _cutlass.Uint32(128) + sw_c8_e0 * _cutlass.Uint32(16)
                            )
                            g_addr_e0 = mO_base_i64 + (
                                ((bz_q_off + _cutlass.Int64(qg_e0)) * hq_i64 + _cutlass.Int64(hg_e0))
                                * _cutlass.Int64(256)
                                + g_col_e0
                            ) * _cutlass.Int64(2)
                            _lds128_stg128(s_addr_e0, g_addr_e0)
                    if half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()

                    # Half 1: DV cols 128..255
                    tCt_o1_2d = tCt_acc_staged[None, None, None, 3][(None, None), 0, 0]
                    tDt_o1_e = thr_t2r.partition_S(_cute.local_tile(tCt_o1_2d, (self.bm_cta, 64), (0, half_id)))
                    _cute.copy(tiled_t2r, tDt_o1_e, tDr_s)
                    _cute.arch.fence_view_async_tmem_load()
                    for c8_e1 in _cutlass.range_constexpr(8):
                        addr_e1 = sP_row_base + ((_cutlass.Uint32(c8_e1) ^ sP_sw_bits) * _cutlass.Uint32(16))
                        be1 = c8_e1 * 8
                        if _cutlass.const_expr(self.is_fp16):
                            _cvt8_f16_sts128(
                                addr_e1,
                                tDr_s[be1 + 0] * inv_l,
                                tDr_s[be1 + 1] * inv_l,
                                tDr_s[be1 + 2] * inv_l,
                                tDr_s[be1 + 3] * inv_l,
                                tDr_s[be1 + 4] * inv_l,
                                tDr_s[be1 + 5] * inv_l,
                                tDr_s[be1 + 6] * inv_l,
                                tDr_s[be1 + 7] * inv_l,
                            )
                        else:
                            _cvt8_bf16_sts128(
                                addr_e1,
                                tDr_s[be1 + 0] * inv_l,
                                tDr_s[be1 + 1] * inv_l,
                                tDr_s[be1 + 2] * inv_l,
                                tDr_s[be1 + 3] * inv_l,
                                tDr_s[be1 + 4] * inv_l,
                                tDr_s[be1 + 5] * inv_l,
                                tDr_s[be1 + 6] * inv_l,
                                tDr_s[be1 + 7] * inv_l,
                            )
                    if half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()
                    g_col_e1 = _cutlass.Int64(128) + g_col_e0
                    for rb_e1 in _cutlass.range_constexpr(8):
                        r_e1 = _cutlass.Int32(rb_e1 * 16) + r_local
                        if _cutlass.const_expr(self.g_pack == 1):
                            ql_e1 = r_e1
                            go_e1 = _cutlass.Int32(0)
                        elif _cutlass.const_expr(self.g_pack == 2):
                            ql_e1 = r_e1 >> _cutlass.Int32(1)
                            go_e1 = r_e1 & _cutlass.Int32(1)
                        elif _cutlass.const_expr(self.g_pack == 4):
                            ql_e1 = r_e1 >> _cutlass.Int32(2)
                            go_e1 = r_e1 & _cutlass.Int32(3)
                        else:
                            ql_e1 = r_e1 >> _cutlass.Int32(3)
                            go_e1 = r_e1 & _cutlass.Int32(7)
                        qg_e1 = my_q_base + ql_e1
                        if qg_e1 < seq_q_i32:
                            hg_e1 = g_pack_base + go_e1
                            sw_c8_e1 = c8_vec_u32 ^ (_cutlass.Uint32(r_e1) & _cutlass.Uint32(7))
                            s_addr_e1 = (
                                sE_base_h + _cutlass.Uint32(r_e1) * _cutlass.Uint32(128) + sw_c8_e1 * _cutlass.Uint32(16)
                            )
                            g_addr_e1 = mO_base_i64 + (
                                ((bz_q_off + _cutlass.Int64(qg_e1)) * hq_i64 + _cutlass.Int64(hg_e1))
                                * _cutlass.Int64(256)
                                + g_col_e1
                            ) * _cutlass.Int64(2)
                            _lds128_stg128(s_addr_e1, g_addr_e1)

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
            mMaskLo: _cute.Tensor,
            mMaskHi: _cute.Tensor,
            mBlockHasMask: _cute.Tensor,
            mQPos: _cute.Tensor,
            mKVPos: _cute.Tensor,
            mKeyValid: _cute.Tensor,
            mQSeg: _cute.Tensor,
            mKVSeg: _cute.Tensor,
            mO: _cute.Tensor,
            mLSE: _cute.Tensor,
        ):
            tiled_mma_qk_zero = _make_mma_op_f16_bf16(
                self.elem_dtype,
                (self.bm_tile, self.bn_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )
            tiled_mma_qk_acc = _make_mma_op_f16_bf16(
                self.elem_dtype,
                (self.bm_tile, self.bn_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )
            tiled_mma_pv_zero = _make_mma_op_f16_bf16(
                self.elem_dtype,
                (self.bm_tile, self.bn_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.MN,
            )
            tiled_mma_pv_acc = _make_mma_op_f16_bf16(
                self.elem_dtype,
                (self.bm_tile, self.bn_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.MN,
            )

            if _cutlass.const_expr(self.is_bshd_kv):
                mK_nkh = _permute_tensor(mK, [0, 2, 1])
                mV_nkh = _permute_tensor(mV, [2, 0, 1])
            else:
                mK_nkh = _permute_tensor(mK, [1, 2, 0])
                mV_nkh = _permute_tensor(mV, [2, 1, 0])

            mma_tiler_mnk = (self.bm_tile, self.bn_tile, self.bk)
            sQ_layout = _sm100_utils.make_smem_layout_a(tiled_mma_qk_zero, mma_tiler_mnk, self.elem_dtype, self.num_k_qk)
            sK_layout = _sm100_utils.make_smem_layout_b(
                tiled_mma_qk_zero, mma_tiler_mnk, self.elem_dtype, self.num_k_bufs
            )
            sV_layout = _sm100_utils.make_smem_layout_b(
                tiled_mma_pv_zero, mma_tiler_mnk, self.elem_dtype, self.num_v_bufs
            )
            sP_layout = _sm100_utils.make_smem_layout_a(
                tiled_mma_pv_zero, mma_tiler_mnk, self.elem_dtype, self.num_p_stages * 2
            )
            sK_s0 = _cute.slice_(sK_layout, (None, None, None, 0))
            sV_s0 = _cute.slice_(sV_layout, (None, None, None, 0))

            cluster_layout_vmnk = _cute.make_layout((self.cluster_m, 1, 1, 1))
            g2s_op = _cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            tma_atom_k, tma_tensor_k = _MAKE_TMA_B(
                g2s_op, mK_nkh, sK_s0, mma_tiler_mnk, tiled_mma_qk_zero, cluster_layout_vmnk.shape
            )
            tma_atom_v, tma_tensor_v = _MAKE_TMA_B(
                g2s_op, mV_nkh, sV_s0, mma_tiler_mnk, tiled_mma_pv_zero, cluster_layout_vmnk.shape
            )

            grid_x = self.num_q_clusters * self.h_total * 2
            self.kernel(
                tiled_mma_qk_zero,
                tiled_mma_qk_acc,
                tiled_mma_pv_zero,
                tiled_mma_pv_acc,
                tma_atom_k,
                tma_tensor_k,
                tma_atom_v,
                tma_tensor_v,
                mQ,
                mMaskLo,
                mMaskHi,
                mBlockHasMask,
                mQPos,
                mKVPos,
                mKeyValid,
                mQSeg,
                mKVSeg,
                mO,
                mLSE,
                sQ_layout,
                sK_layout,
                sV_layout,
                sP_layout,
            ).launch(
                grid=(grid_x, 1, 1),
                block=(self.num_threads, 1, 1),
                cluster=(self.cluster_m, 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

else:  # pragma: no cover
    CuteQsaFwd256Kernel = None


def get_cute_qsa_fwd_d256_ffi(
    *,
    batch,
    q_len,
    kv_len,
    num_heads,
    num_kv_heads,
    idx_heads,
    causal,
    has_q_pos,
    has_kv_pos,
    has_q_phys,
    has_key_valid,
    has_segments,
    softmax_scale,
    dtype,
    save_lse=True,
):
    """Build a cached CuTe SM100 FFI callable for QSA sparse forward ``D=256``.

    The returned callable accepts:
    ``(Q_3d, K, V, MaskLo, MaskHi, BlockHasMask, QPos, KVPos, KeyValid, QSeg, KVSeg)
    -> (Out_3d, LSE_2d)``.
    """
    _require_cutlass_sm100()
    dt = jnp.dtype(dtype)
    if dt == jnp.dtype(jnp.bfloat16):
        is_fp16 = False
    elif dt == jnp.dtype(jnp.float16):
        is_fp16 = True
    else:
        raise ValueError(f"CuteQsaFwd256Kernel requires bf16/fp16, got {dt!r}.")

    b = int(batch)
    ql = int(q_len)
    kv = int(kv_len)
    hq = int(num_heads)
    hkv = int(num_kv_heads)
    hidx = int(idx_heads)
    r = b * ql
    b_idx = b * hidx
    tiles = (kv + _QSA_INV_TILE_K_128 - 1) // _QSA_INV_TILE_K_128
    num_qb = (ql + _QSA_BM_64 - 1) // _QSA_BM_64

    use_bhtd_kv = (b > 1) and ((kv % 128) != 0)
    is_bshd_kv = not use_bhtd_kv

    has_q_pos_b = bool(has_q_pos)
    has_kv_pos_b = bool(has_kv_pos) and has_q_pos_b
    has_key_valid_b = bool(has_key_valid)
    has_segments_b = bool(has_segments)
    save_lse_b = bool(save_lse)

    qpos_shape = (r,) if has_q_pos_b else (1,)
    kvpos_shape = (b, kv) if has_kv_pos_b else (1, 1)
    kval_shape = (b, kv) if has_key_valid_b else (1, 1)
    qseg_shape = (r,) if has_segments_b else (1,)
    kvseg_shape = (b, kv) if has_segments_b else (1, 1)
    lse_shape = (r, hq) if save_lse_b else (1, 1)

    q_shape = (r, hq, 256)
    kv_shape = (b * kv, hkv, 256) if is_bshd_kv else (b * hkv, kv, 256)

    kernel = CuteQsaFwd256Kernel(
        batch=b,
        q_len=ql,
        kv_len=kv,
        num_heads=hq,
        num_kv_heads=hkv,
        idx_heads=hidx,
        causal=bool(causal),
        has_q_pos=has_q_pos_b,
        has_kv_pos=has_kv_pos_b,
        has_q_phys=bool(has_q_phys),
        has_key_valid=has_key_valid_b,
        has_segments=has_segments_b,
        softmax_scale=float(softmax_scale),
        is_fp16=is_fp16,
        is_bshd_kv=is_bshd_kv,
        save_lse=save_lse_b,
    )
    tag = (
        f"fwd256v9_{'f16' if is_fp16 else 'bf16'}_{'bshd' if is_bshd_kv else 'bhtd'}"
        f"_b{b}_q{ql}_k{kv}_h{hq}_{hkv}_{hidx}"
        f"_c{int(bool(causal))}_l{int(save_lse_b)}"
        f"_qp{int(has_q_pos_b)}_kp{int(has_kv_pos_b)}_ph{int(bool(has_q_phys))}"
        f"_kv{int(has_key_valid_b)}_sg{int(has_segments_b)}"
        f"_s{round(float(softmax_scale), 8)}"
    )

    raw_ffi = _build_cute_qsa_ffi_call(
        kernel,
        in_specs=(
            jax.ShapeDtypeStruct(q_shape, dt),
            jax.ShapeDtypeStruct(kv_shape, dt),
            jax.ShapeDtypeStruct(kv_shape, dt),
            jax.ShapeDtypeStruct((b_idx, tiles, ql), np.int64),
            jax.ShapeDtypeStruct((b_idx, tiles, ql), np.int64),
            jax.ShapeDtypeStruct((b_idx, tiles, num_qb), jnp.int32),
            jax.ShapeDtypeStruct(qpos_shape, jnp.int32),
            jax.ShapeDtypeStruct(kvpos_shape, jnp.int32),
            jax.ShapeDtypeStruct(kval_shape, jnp.int32),
            jax.ShapeDtypeStruct(qseg_shape, jnp.int32),
            jax.ShapeDtypeStruct(kvseg_shape, jnp.int32),
        ),
        out_specs=(
            jax.ShapeDtypeStruct(q_shape, dt),
            jax.ShapeDtypeStruct(lse_shape, jnp.float32),
        ),
        tag=tag,
    )

    def _call(
        q_3d,
        k,
        v,
        mask_lo,
        mask_hi,
        block_has_mask,
        q_pos,
        kv_pos,
        key_valid,
        q_seg,
        kv_seg,
    ):
        if is_bshd_kv:
            k_3d = jnp.reshape(k, kv_shape)
            v_3d = jnp.reshape(v, kv_shape)
        else:
            k_3d = jnp.reshape(jnp.transpose(k, (0, 2, 1, 3)), kv_shape)
            v_3d = jnp.reshape(jnp.transpose(v, (0, 2, 1, 3)), kv_shape)
        return raw_ffi(
            q_3d,
            k_3d,
            v_3d,
            mask_lo,
            mask_hi,
            block_has_mask,
            q_pos,
            kv_pos,
            key_valid,
            q_seg,
            kv_seg,
        )

    return _call
