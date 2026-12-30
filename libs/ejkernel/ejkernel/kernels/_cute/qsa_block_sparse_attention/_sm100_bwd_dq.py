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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL 2-CTA ``tcgen05`` QSA sparse ``bwd_dq + dSTE`` (``D=256``).

Implements :class:`CuteQsaBwdDQ256Kernel`, a warp-specialized 2-CTA cooperative
``tcgen05.mma`` (``CtaGroup.TWO``, ``cluster=(2, 1, 1)``, ``BM_cluster=256``
packed across ``G_PACK = gcd(Q_PER_GROUP, 8)`` GQA query heads, ``BN=128`` =
one QSA 128-token KV tile) backward ``dQ`` + exact FP32 ``dSTE`` kernel for
``D = DV = 256``.

Architecture (384 threads = 3 warpgroups, 225.2 KiB SMEM, 512 TMEM cols, 0 spills):
- **GQA head packing:** Identical to :class:`CuteQsaFwd256Kernel`
  (``G_PACK=8`` -> ``BQ_CLUSTER=32`` on Qwen4-MoE; ``G_PACK=4`` ->
  ``BQ_CLUSTER=64`` on Qwen4-Exp), achieving 0% padding waste, 4x–8x K/V TMA
  reuse, and exact 32-Q / 64-Q ``BlockHasMask`` skipping.
- **Parallel prologue:** WG0+WG1 (256 threads) load stationary ``sQ`` (64 KiB)
  and ``sdO`` (64 KiB) via coalesced 128-bit loads straight into ``SWIZZLE_128B``
  SMEM while WG2 (128 threads) compacts active KV tiles into ``sActiveKt[512]``.
- **WG2 (warps 8–11, 72 regs):** Async 2-CTA TMA multicast producer for
  ``K_k``, ``V_k`` (4-stage ``sKVk`` ring) and ``K_mn`` (4-stage ``sKmn`` ring)
  with 1-step lookahead overlapping ``S[t+1]`` and ``dP[t+1]`` with Softmax/dS,
  plus leader-CTA 2-CTA ``tcgen05`` MMA issuer accumulating persistent TMEM
  ``dQ0``/``dQ1``.
- **WG0 & WG1 (warps 0–7, 216 regs):** Split-half 256-thread bitmask-gated
  ``dS = P * (dP - Delta)`` with predicated ``@_p ex2.approx.ftz.f32`` skipping
  ~88% of SFU ops, followed by exact FP32 ``dSTE`` block-sum reduction via
  deadlock-free sub-warp ``shfl.sync.bfly`` overlapped 100% behind the ``dQ``
  ``tcgen05`` MMAs.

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
        _BITONIC_BFLY_1,
        _BITONIC_BFLY_2,
        _BITONIC_BFLY_4,
        _BITONIC_BFLY_8,
        _BITONIC_BFLY_16,
        _SHFL_BFLY_FULL_1,
        _SHFL_BFLY_FULL_2,
        _SHFL_BFLY_FULL_4,
        _SHFL_I32,
        _bitonic_minmax_i32,
        _cvt8_bf16_sts128,
        _cvt8_f16_sts128,
        _exp2_f32,
        _fence_mbar_init_cluster,
        _fma_f32,
        _i64_hi_i32,
        _i64_hi_u32,
        _i64_lo_i32,
        _i64_lo_u32,
        _ldg32_nc_i32,
        _ldg64_nc_i64,
        _ldg128_sts128,
        _lds128_stg128,
        _make_qsa_mbar_wait,
        _masked_ds_f32,
        _mbar_arrive_cta0_release,
        _mbar_arrive_local_release_cta,
        _mbar_init_cnt,
        _popc_u32,
        _red_add_f32,
        _select8_f32,
        _shfl_idx_i32_full,
        _st_global_f32,
        _stg64_i64,
        _stg128_zero,
        _sts128_zero,
        _vote_ballot_nz_u32,
        _vote_ballot_u32,
    )

    _mw_qsa_dq_dsfull = _make_qsa_mbar_wait("dq_dsfull")

    class CuteQsaSortBlockStartsKernel:
        """SMEM Batcher bitonic sorter packing ``BlockStarts[R, HIDX, K]`` into ascending ``(st << 10) | slot``."""

        def __init__(self, *, rows, idx_heads, k_blocks):
            self.rows = int(rows)
            self.idx_heads = int(idx_heads)
            self.k_blocks = int(k_blocks)
            if self.k_blocks < 1 or self.k_blocks > 1024:
                raise ValueError(f"CuteQsaSortBlockStartsKernel supports 1 <= k_blocks <= 1024, got {self.k_blocks}.")
            self.n_pad = 1 << max(6, (self.k_blocks - 1).bit_length())
            self.log2_n = self.n_pad.bit_length() - 1
            self.num_threads = self.n_pad // 2

        @_cute.kernel
        def kernel(self, mBlockStarts: _cute.Tensor, mSortedPack: _cute.Tensor):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, _ = _cute.arch.block_idx()
            if _cutlass.const_expr(self.idx_heads == 1):
                row = bidx
                ih = _cutlass.Int32(0)
            else:
                row = bidx // _cutlass.Int32(self.idx_heads)
                ih = bidx - row * _cutlass.Int32(self.idx_heads)

            smem = _cu_utils.SmemAllocator()
            sBuf = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((self.n_pad,)), byte_alignment=16)

            k_i32 = _cutlass.Int32(self.k_blocks)
            sentinel = _cutlass.Int32(0x7FFFFFFF)
            # 2 contiguous elements per thread -> 32-thread warp owns 64 elements in registers!
            # j_log = 5..0 (39 of 45 passes for K=512 = 87%!) run 100% in registers with 0 SMEM / 0 barriers!
            i0 = tidx << _cutlass.Int32(1)
            i1 = i0 + _cutlass.Int32(1)

            v0 = sentinel
            v1 = sentinel
            mSrt_base = _cutlass.Int64(mSortedPack.iterator.toint())
            row_off_i64 = (_cutlass.Int64(row) * _cutlass.Int64(self.idx_heads) + _cutlass.Int64(ih)) * _cutlass.Int64(
                self.k_blocks
            )
            if _cutlass.const_expr((self.k_blocks % 2) == 0):
                mBlk_base = _cutlass.Int64(mBlockStarts.iterator.toint())
                if i1 < k_i32:
                    p01 = _ldg64_nc_i64(mBlk_base + (row_off_i64 + _cutlass.Int64(i0)) * _cutlass.Int64(4))
                    st0 = _i64_lo_i32(p01)
                    st1 = _i64_hi_i32(p01)
                    if st0 >= _cutlass.Int32(0):
                        v0 = (st0 << _cutlass.Int32(10)) | i0
                    if st1 >= _cutlass.Int32(0):
                        v1 = (st1 << _cutlass.Int32(10)) | i1
            else:
                if i0 < k_i32:
                    st0 = mBlockStarts[row, ih, i0]
                    if st0 >= _cutlass.Int32(0):
                        v0 = (st0 << _cutlass.Int32(10)) | i0
                if i1 < k_i32:
                    st1 = mBlockStarts[row, ih, i1]
                    if st1 >= _cutlass.Int32(0):
                        v1 = (st1 << _cutlass.Int32(10)) | i1

            for k_log in _cutlass.range_constexpr(1, self.log2_n + 1):
                k_size = 1 << k_log
                if _cutlass.const_expr(k_log >= 7):
                    sBuf[i0] = v0
                    sBuf[i1] = v1
                    _cute.arch.sync_threads()
                    for j_log in _cutlass.range_constexpr(k_log - 1, 5, -1):
                        j_dist = 1 << j_log
                        lo = ((tidx >> _cutlass.Int32(j_log)) << _cutlass.Int32(j_log + 1)) | (
                            tidx & _cutlass.Int32(j_dist - 1)
                        )
                        hi = lo | _cutlass.Int32(j_dist)
                        a_v = sBuf[lo]
                        b_v = sBuf[hi]
                        is_asc = (lo & _cutlass.Int32(k_size)) == _cutlass.Int32(0)
                        is_desc = (lo & _cutlass.Int32(k_size)) != _cutlass.Int32(0)
                        if (is_asc & (a_v > b_v)) | (is_desc & (a_v < b_v)):
                            sBuf[lo] = b_v
                            sBuf[hi] = a_v
                        _cute.arch.sync_threads()
                    v0 = sBuf[i0]
                    v1 = sBuf[i1]

                dir_desc = _cutlass.Int32(0)
                if (i0 & _cutlass.Int32(k_size)) != _cutlass.Int32(0):
                    dir_desc = _cutlass.Int32(1)

                top_reg_j = 5 if (k_log - 1) > 5 else (k_log - 1)
                for j_reg in _cutlass.range_constexpr(top_reg_j, 0, -1):
                    xor_lane = 1 << (j_reg - 1)
                    is_hi_l = _cutlass.Int32(0)
                    if (tidx & _cutlass.Int32(xor_lane)) != _cutlass.Int32(0):
                        is_hi_l = _cutlass.Int32(1)
                    want_max = is_hi_l ^ dir_desc
                    if _cutlass.const_expr(xor_lane == 16):
                        v0 = _BITONIC_BFLY_16(v0, want_max)
                        v1 = _BITONIC_BFLY_16(v1, want_max)
                    elif _cutlass.const_expr(xor_lane == 8):
                        v0 = _BITONIC_BFLY_8(v0, want_max)
                        v1 = _BITONIC_BFLY_8(v1, want_max)
                    elif _cutlass.const_expr(xor_lane == 4):
                        v0 = _BITONIC_BFLY_4(v0, want_max)
                        v1 = _BITONIC_BFLY_4(v1, want_max)
                    elif _cutlass.const_expr(xor_lane == 2):
                        v0 = _BITONIC_BFLY_2(v0, want_max)
                        v1 = _BITONIC_BFLY_2(v1, want_max)
                    else:
                        v0 = _BITONIC_BFLY_1(v0, want_max)
                        v1 = _BITONIC_BFLY_1(v1, want_max)

                # j_log == 0: branchless intra-thread compare-swap of (v0, v1)
                nv0 = _bitonic_minmax_i32(v0, v1, dir_desc)
                nv1 = _bitonic_minmax_i32(v0, v1, _cutlass.Int32(1) - dir_desc)
                v0 = nv0
                v1 = nv1

            if _cutlass.const_expr((self.k_blocks % 2) == 0):
                if i1 < k_i32:
                    _stg64_i64(mSrt_base + (row_off_i64 + _cutlass.Int64(i0)) * _cutlass.Int64(4), v0, v1)
            else:
                if i0 < k_i32:
                    mSortedPack[row, ih, i0] = v0
                if i1 < k_i32:
                    mSortedPack[row, ih, i1] = v1

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mBlockStarts: _cute.Tensor,
            mSortedPack: _cute.Tensor,
        ):
            self.kernel(mBlockStarts, mSortedPack).launch(
                grid=(self.rows * self.idx_heads, 1, 1),
                block=(self.num_threads, 1, 1),
                stream=stream,
            )

    class CuteQsaBwdDQ256Kernel:
        """2-CTA ``cta_group=2`` warp-specialized sparse QSA ``dQ + dSTE`` kernel for ``D=256``."""

        def __init__(
            self,
            *,
            batch,
            q_len,
            kv_len,
            num_heads,
            num_kv_heads,
            idx_heads,
            k_blocks,
            block_size,
            has_ste,
            causal,
            has_q_pos,
            has_kv_pos,
            has_q_phys,
            has_key_valid,
            has_segments,
            softmax_scale,
            is_fp16,
            is_bshd_kv,
        ):
            self.batch = int(batch)
            self.q_len = int(q_len)
            self.kv_len = int(kv_len)
            self.num_heads = int(num_heads)
            self.num_kv_heads = int(num_kv_heads)
            self.idx_heads = int(idx_heads)
            self.dk = 256
            self.dv = 256
            self.k_blocks = int(k_blocks)
            self.block_size = int(block_size)
            self.has_ste = bool(has_ste) and (self.k_blocks > 0)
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
            self.use_bh_outer = self.num_q_clusters >= 128
            self.ste_direct = (self.idx_repeat == 1) and (self.head_subs == 1)

            self.cta_group = _tcgen05.CtaGroup.TWO
            self.cluster_m = 2
            self.bm_tile = 256
            self.bm_cta = 128
            self.bn_tile = 128
            self.bk = 64

            self.num_k_qk = 4
            self.num_k_v = 4
            self.num_dk_halves = 2
            # SMEM: sQ(64)+sdO(64)+sKVk(32)+sKmn(32)+sdS(32)+sActiveKt(1)+storage(0.2) = 225.2 KiB <= 227 KiB
            self.num_kv_k_bufs = 4
            self.num_k_mn_bufs = 4
            self.num_ds_stages = 1

            self.tiles_128 = (self.kv_len + _QSA_INV_TILE_K_128 - 1) // _QSA_INV_TILE_K_128
            self.num_qb = (self.q_len + _QSA_BM_64 - 1) // _QSA_BM_64
            if self.tiles_128 > 512:
                raise ValueError(f"CuteQsaBwdDQ256Kernel supports tiles_128 <= 512, got {self.tiles_128}.")

            self.num_threads = 384
            self.tma_warp_id = 8
            self.mma_warp_id = 9
            # 384 thr (3 WGs): initial 168/thr -> 504 pool (224 + 224 + 56 = 504!)
            self.reg_wg_ds = 224
            self.reg_wg_tma = 56
            self.b_slice_tx_bytes = self.bn_tile * self.bk * 2  # 16 KiB / cluster
            self.tmem_alloc_cols = 512

            kvk_mbar_cnt = self.num_kv_k_bufs * 2
            kmn_mbar_cnt = self.num_k_mn_bufs * 2

            @_cute.struct
            class _QsaBwdDQ256SharedStorage:
                kvk_mbar: _cute.struct.MemRange[_cutlass.Int64, kvk_mbar_cnt]
                kmn_mbar: _cute.struct.MemRange[_cutlass.Int64, kmn_mbar_cnt]
                s_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dp_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dq_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                ds_done_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                ds_full_mbar: _cute.struct.MemRange[_cutlass.Int64, 1]
                tmem_dealloc_mbar: _cutlass.Int64
                tmem_holding_buf: _cutlass.Int32

            self.shared_storage = _QsaBwdDQ256SharedStorage

        @_cute.kernel
        def kernel(
            self,
            tiled_mma_k_zero: _cute.TiledMma,
            tiled_mma_k_acc: _cute.TiledMma,
            tiled_mma_mn_zero: _cute.TiledMma,
            tiled_mma_mn_acc: _cute.TiledMma,
            tma_atom_kk: _cute.CopyAtom,
            tma_tensor_kk: _cute.Tensor,
            tma_atom_vk: _cute.CopyAtom,
            tma_tensor_vk: _cute.Tensor,
            tma_atom_kmn: _cute.CopyAtom,
            tma_tensor_kmn: _cute.Tensor,
            mQ: _cute.Tensor,
            mdO: _cute.Tensor,
            mLSE: _cute.Tensor,
            mDelta: _cute.Tensor,
            mMaskLo: _cute.Tensor,
            mMaskHi: _cute.Tensor,
            mBlockHasMask: _cute.Tensor,
            mSortedPack: _cute.Tensor,
            mQPos: _cute.Tensor,
            mKVPos: _cute.Tensor,
            mKeyValid: _cute.Tensor,
            mQSeg: _cute.Tensor,
            mKVSeg: _cute.Tensor,
            mdQ: _cute.Tensor,
            mdSte_out: _cute.Tensor,
            sQ_layout: _cute.ComposedLayout,
            sdO_layout: _cute.ComposedLayout,
            sKVk_layout: _cute.ComposedLayout,
            sKmn_layout: _cute.ComposedLayout,
            sdS_layout: _cute.ComposedLayout,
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
                k_sub_base_tma = bz * _cutlass.Int32(self.kv_len // self.bk)
                kv_slice_id = kv_head
            else:
                k_tile_base_tma = _cutlass.Int32(0)
                k_sub_base_tma = _cutlass.Int32(0)
                if _cutlass.const_expr(self.is_bshd_kv):
                    kv_slice_id = kv_head
                else:
                    kv_slice_id = kv_bh

            smem = _cu_utils.SmemAllocator()
            sQ = _alloc_smem_tensor(smem, self.elem_dtype, sQ_layout, byte_alignment=1024)
            sdO = _alloc_smem_tensor(smem, self.elem_dtype, sdO_layout, byte_alignment=1024)
            sKVk = _alloc_smem_tensor(smem, self.elem_dtype, sKVk_layout, byte_alignment=1024)
            sKmn = _alloc_smem_tensor(smem, self.elem_dtype, sKmn_layout, byte_alignment=1024)
            sdS = _alloc_smem_tensor(smem, self.elem_dtype, sdS_layout, byte_alignment=1024)
            sActiveKt = smem.allocate_tensor(_cutlass.Int16, _cute.make_layout((512,)), byte_alignment=16)
            sNumActive = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((1,)), byte_alignment=16)
            storage = smem.allocate(self.shared_storage)

            cta_layout_vmnk = _cute.make_layout((self.cluster_m, 1, 1, 1))
            pipe_kvk = _cu_pipe.PipelineTmaUmma.create(
                barrier_storage=storage.kvk_mbar.data_ptr(),
                num_stages=self.num_kv_k_bufs,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                tx_count=self.b_slice_tx_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_kmn = _cu_pipe.PipelineTmaUmma.create(
                barrier_storage=storage.kmn_mbar.data_ptr(),
                num_stages=self.num_k_mn_bufs,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                tx_count=self.b_slice_tx_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_s = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.s_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_dp = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.dp_mbar.data_ptr(),
                num_stages=1,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 512),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_dq = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.dq_mbar.data_ptr(),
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

            ds_full_u32 = _cutlass.Uint32(storage.ds_full_mbar.data_ptr().toint())

            if tidx == _cutlass.Int32(0):
                if is_leader_cta:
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

            # ---- Parallel Prologue: WG0+WG1 load sQ + sdO into SW128 SMEM while WG2 compacts sActiveKt ----
            if tidx < _cutlass.Int32(256):
                q_s_base = _cutlass.Uint32(sQ.iterator.toint())
                do_s_base = _cutlass.Uint32(sdO.iterator.toint())
                q_m_base = _cutlass.Int64(mQ.iterator.toint())
                do_m_base = _cutlass.Int64(mdO.iterator.toint())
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
                        q_st_off = _cutlass.Uint32(q_st * 16384) + q_s_row_off
                        q_s_addr = q_s_base + q_st_off
                        do_s_addr = do_s_base + q_st_off
                        if q_g_idx < q_ql_i32:
                            g_elem_off = (q_g_row_base + _cutlass.Int64(q_st * 64) + _cutlass.Int64(q_col_in)) * (
                                _cutlass.Int64(2)
                            )
                            _ldg128_sts128(q_m_base + g_elem_off, q_s_addr)
                            _ldg128_sts128(do_m_base + g_elem_off, do_s_addr)
                        else:
                            _sts128_zero(q_s_addr)
                            _sts128_zero(do_s_addr)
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

            tiled_mma_k_zero.set(_tcgen05.Field.ACCUMULATE, False)
            tiled_mma_k_acc.set(_tcgen05.Field.ACCUMULATE, True)
            tiled_mma_mn_zero.set(_tcgen05.Field.ACCUMULATE, False)
            tiled_mma_mn_acc.set(_tcgen05.Field.ACCUMULATE, True)

            acc_shape_staged = _cute.append(tiled_mma_k_zero.partition_shape_C((self.bm_tile, self.bn_tile)), 4)
            tCt_acc_staged = _cute.make_tensor(tmem_base, tiled_mma_k_zero.make_fragment_C(acc_shape_staged).layout)

            if warp_idx >= _cutlass.Int32(8):
                if _cutlass.const_expr(_REG_DEC is not None):
                    _REG_DEC(self.reg_wg_tma)

                if warp_idx == _cutlass.Int32(self.tma_warp_id):
                    if num_active > _cutlass.Int32(0):
                        thr_mma_k = tiled_mma_k_zero.get_slice(cta_rank)
                        thr_mma_mn = tiled_mma_mn_zero.get_slice(cta_rank)
                        sKVk_grp = _cute.group_modes(sKVk, 0, 3)
                        sKmn_grp = _cute.group_modes(sKmn, 0, 3)

                        kvk_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.num_kv_k_bufs)
                        kmn_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.num_k_mn_bufs)
                        gKk_h = tma_tensor_kk[None, None, kv_slice_id]
                        gVk_h = tma_tensor_vk[None, None, kv_slice_id]
                        gKmn_h = tma_tensor_kmn[None, None, kv_slice_id]

                        # Prologue: load K_k[kt0] and V_k[kt0]
                        kt0_tma = k_tile_base_tma + _cutlass.Int32(sActiveKt[0])
                        gKk_0 = _cute.local_tile(gKk_h, (self.bn_tile, self.bk), (kt0_tma, None))
                        tCgKk0 = thr_mma_k.partition_B(gKk_0)
                        tBsKk0, tBgKk0 = _cpasync.tma_partition(
                            tma_atom_kk, 0, _cute.make_layout(1), sKVk_grp, _cute.group_modes(tCgKk0, 0, 3)
                        )
                        for tma_kk0 in _cutlass.range_constexpr(self.num_k_qk):
                            pipe_kvk.producer_acquire(kvk_prod)
                            tma_bar_kk0 = pipe_kvk.producer_get_barrier(kvk_prod)
                            _cute.copy(
                                tma_atom_kk,
                                tBgKk0[None, tma_kk0],
                                tBsKk0[None, kvk_prod.index],
                                tma_bar_ptr=tma_bar_kk0,
                            )
                            kvk_prod.advance()

                        gVk_0 = _cute.local_tile(gVk_h, (self.bn_tile, self.bk), (kt0_tma, None))
                        tCgVk0 = thr_mma_k.partition_B(gVk_0)
                        tBsVk0, tBgVk0 = _cpasync.tma_partition(
                            tma_atom_vk, 0, _cute.make_layout(1), sKVk_grp, _cute.group_modes(tCgVk0, 0, 3)
                        )
                        for tma_kv0 in _cutlass.range_constexpr(self.num_k_v):
                            pipe_kvk.producer_acquire(kvk_prod)
                            tma_bar_vk0 = pipe_kvk.producer_get_barrier(kvk_prod)
                            _cute.copy(
                                tma_atom_vk,
                                tBgVk0[None, tma_kv0],
                                tBsVk0[None, kvk_prod.index],
                                tma_bar_ptr=tma_bar_vk0,
                            )
                            kvk_prod.advance()

                        # Steady-state: prefetch K_k[next]/V_k[next] then K_mn[cur]
                        for tma_idx in _cutlass.range(0, num_active):
                            if tma_idx + _cutlass.Int32(1) < num_active:
                                kt1_tma = k_tile_base_tma + _cutlass.Int32(sActiveKt[tma_idx + _cutlass.Int32(1)])
                                gKk_n = _cute.local_tile(gKk_h, (self.bn_tile, self.bk), (kt1_tma, None))
                                tCgKk = thr_mma_k.partition_B(gKk_n)
                                tBsKk, tBgKk = _cpasync.tma_partition(
                                    tma_atom_kk, 0, _cute.make_layout(1), sKVk_grp, _cute.group_modes(tCgKk, 0, 3)
                                )
                                for tma_kk in _cutlass.range_constexpr(self.num_k_qk):
                                    pipe_kvk.producer_acquire(kvk_prod)
                                    tma_bar_kk = pipe_kvk.producer_get_barrier(kvk_prod)
                                    _cute.copy(
                                        tma_atom_kk,
                                        tBgKk[None, tma_kk],
                                        tBsKk[None, kvk_prod.index],
                                        tma_bar_ptr=tma_bar_kk,
                                    )
                                    kvk_prod.advance()

                                gVk_n = _cute.local_tile(gVk_h, (self.bn_tile, self.bk), (kt1_tma, None))
                                tCgVk = thr_mma_k.partition_B(gVk_n)
                                tBsVk, tBgVk = _cpasync.tma_partition(
                                    tma_atom_vk, 0, _cute.make_layout(1), sKVk_grp, _cute.group_modes(tCgVk, 0, 3)
                                )
                                for tma_kv in _cutlass.range_constexpr(self.num_k_v):
                                    pipe_kvk.producer_acquire(kvk_prod)
                                    tma_bar_vk = pipe_kvk.producer_get_barrier(kvk_prod)
                                    _cute.copy(
                                        tma_atom_vk,
                                        tBgVk[None, tma_kv],
                                        tBsVk[None, kvk_prod.index],
                                        tma_bar_ptr=tma_bar_vk,
                                    )
                                    kvk_prod.advance()

                            k_sub0 = k_sub_base_tma + (_cutlass.Int32(sActiveKt[tma_idx]) << _cutlass.Int32(1))
                            for tma_dh in _cutlass.range_constexpr(self.num_dk_halves):
                                gKmn_dh = _cute.local_tile(gKmn_h, (self.bn_tile, self.bk), (tma_dh, None))
                                tCgKmn = thr_mma_mn.partition_B(gKmn_dh)
                                tBsKmn, tBgKmn = _cpasync.tma_partition(
                                    tma_atom_kmn, 0, _cute.make_layout(1), sKmn_grp, _cute.group_modes(tCgKmn, 0, 3)
                                )
                                for tma_ks in _cutlass.range_constexpr(2):
                                    pipe_kmn.producer_acquire(kmn_prod)
                                    tma_bar_kmn = pipe_kmn.producer_get_barrier(kmn_prod)
                                    _cute.copy(
                                        tma_atom_kmn,
                                        tBgKmn[None, k_sub0 + _cutlass.Int32(tma_ks)],
                                        tBsKmn[None, kmn_prod.index],
                                        tma_bar_ptr=tma_bar_kmn,
                                    )
                                    kmn_prod.advance()

                elif warp_idx == _cutlass.Int32(self.mma_warp_id):
                    if is_leader_cta & (num_active > _cutlass.Int32(0)):
                        kvk_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_kv_k_bufs)
                        kmn_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_k_mn_bufs)
                        s_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        dp_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        dq_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)
                        ds_done_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, 1)

                        tCrQ = tiled_mma_k_zero.make_fragment_A(sQ)
                        tCrdO = tiled_mma_k_zero.make_fragment_A(sdO)
                        tCrKVk = tiled_mma_k_zero.make_fragment_B(sKVk)
                        tCrdS = tiled_mma_mn_zero.make_fragment_A(sdS)
                        tCrKmn = tiled_mma_mn_zero.make_fragment_B(sKmn)
                        num_k_blocks = _cute.size(tCrQ, mode=[2])

                        tCt_s = tCt_acc_staged[None, None, None, 0]
                        tCt_dp = tCt_acc_staged[None, None, None, 1]

                        # Prologue: S[0] = Q @ K[kt0]^T, dP[0] = dO @ V[kt0]^T
                        pipe_s.producer_acquire(s_prod)
                        for kk_0 in _cutlass.range_constexpr(self.num_k_qk):
                            pipe_kvk.consumer_wait(kvk_cons)
                            tCrQ_0 = tCrQ[None, None, None, kk_0]
                            tCrKk_0 = tCrKVk[None, None, None, kvk_cons.index]
                            if _cutlass.const_expr(kk_0 == 0):
                                _cute.gemm(tiled_mma_k_zero, tCt_s, tCrQ_0[None, None, 0], tCrKk_0[None, None, 0], tCt_s)
                                for ki_0a in _cutlass.range_constexpr(1, num_k_blocks):
                                    _cute.gemm(
                                        tiled_mma_k_acc,
                                        tCt_s,
                                        tCrQ_0[None, None, ki_0a],
                                        tCrKk_0[None, None, ki_0a],
                                        tCt_s,
                                    )
                            else:
                                for ki_0b in _cutlass.range_constexpr(num_k_blocks):
                                    _cute.gemm(
                                        tiled_mma_k_acc,
                                        tCt_s,
                                        tCrQ_0[None, None, ki_0b],
                                        tCrKk_0[None, None, ki_0b],
                                        tCt_s,
                                    )
                            pipe_kvk.consumer_release(kvk_cons)
                            kvk_cons.advance()
                        pipe_s.producer_commit(s_prod)
                        s_prod.advance()

                        pipe_dp.producer_acquire(dp_prod)
                        for kv_0 in _cutlass.range_constexpr(self.num_k_v):
                            pipe_kvk.consumer_wait(kvk_cons)
                            tCrdO_0 = tCrdO[None, None, None, kv_0]
                            tCrVk_0 = tCrKVk[None, None, None, kvk_cons.index]
                            if _cutlass.const_expr(kv_0 == 0):
                                _cute.gemm(
                                    tiled_mma_k_zero, tCt_dp, tCrdO_0[None, None, 0], tCrVk_0[None, None, 0], tCt_dp
                                )
                                for ki_0c in _cutlass.range_constexpr(1, num_k_blocks):
                                    _cute.gemm(
                                        tiled_mma_k_acc,
                                        tCt_dp,
                                        tCrdO_0[None, None, ki_0c],
                                        tCrVk_0[None, None, ki_0c],
                                        tCt_dp,
                                    )
                            else:
                                for ki_0d in _cutlass.range_constexpr(num_k_blocks):
                                    _cute.gemm(
                                        tiled_mma_k_acc,
                                        tCt_dp,
                                        tCrdO_0[None, None, ki_0d],
                                        tCrVk_0[None, None, ki_0d],
                                        tCt_dp,
                                    )
                            pipe_kvk.consumer_release(kvk_cons)
                            kvk_cons.advance()
                        pipe_dp.producer_commit(dp_prod)
                        dp_prod.advance()

                        pipe_dq.producer_acquire(dq_prod)

                        for kt_m in _cutlass.range(0, num_active):
                            if kt_m + _cutlass.Int32(1) < num_active:
                                pipe_s.producer_acquire(s_prod)
                                for kk_m in _cutlass.range_constexpr(self.num_k_qk):
                                    pipe_kvk.consumer_wait(kvk_cons)
                                    tCrQ_k = tCrQ[None, None, None, kk_m]
                                    tCrKk_k = tCrKVk[None, None, None, kvk_cons.index]
                                    if _cutlass.const_expr(kk_m == 0):
                                        _cute.gemm(
                                            tiled_mma_k_zero,
                                            tCt_s,
                                            tCrQ_k[None, None, 0],
                                            tCrKk_k[None, None, 0],
                                            tCt_s,
                                        )
                                        for ki_ma in _cutlass.range_constexpr(1, num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                tCt_s,
                                                tCrQ_k[None, None, ki_ma],
                                                tCrKk_k[None, None, ki_ma],
                                                tCt_s,
                                            )
                                    else:
                                        for ki_mb in _cutlass.range_constexpr(num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                tCt_s,
                                                tCrQ_k[None, None, ki_mb],
                                                tCrKk_k[None, None, ki_mb],
                                                tCt_s,
                                            )
                                    pipe_kvk.consumer_release(kvk_cons)
                                    kvk_cons.advance()
                                pipe_s.producer_commit(s_prod)
                                s_prod.advance()

                                pipe_dp.producer_acquire(dp_prod)
                                for kv_m in _cutlass.range_constexpr(self.num_k_v):
                                    pipe_kvk.consumer_wait(kvk_cons)
                                    tCrdO_k = tCrdO[None, None, None, kv_m]
                                    tCrVk_k = tCrKVk[None, None, None, kvk_cons.index]
                                    if _cutlass.const_expr(kv_m == 0):
                                        _cute.gemm(
                                            tiled_mma_k_zero,
                                            tCt_dp,
                                            tCrdO_k[None, None, 0],
                                            tCrVk_k[None, None, 0],
                                            tCt_dp,
                                        )
                                        for ki_mc in _cutlass.range_constexpr(1, num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                tCt_dp,
                                                tCrdO_k[None, None, ki_mc],
                                                tCrVk_k[None, None, ki_mc],
                                                tCt_dp,
                                            )
                                    else:
                                        for ki_md in _cutlass.range_constexpr(num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_k_acc,
                                                tCt_dp,
                                                tCrdO_k[None, None, ki_md],
                                                tCrVk_k[None, None, ki_md],
                                                tCt_dp,
                                            )
                                    pipe_kvk.consumer_release(kvk_cons)
                                    kvk_cons.advance()
                                pipe_dp.producer_commit(dp_prod)
                                dp_prod.advance()

                            _mw_qsa_dq_dsfull(ds_full_u32, _cutlass.Uint32(kt_m & _cutlass.Int32(1)))
                            pipe_ds_done.producer_acquire(ds_done_prod)

                            for dh in _cutlass.range_constexpr(self.num_dk_halves):
                                tCt_dq = tCt_acc_staged[None, None, None, _cutlass.Int32(2 + dh)]
                                for ks in _cutlass.range_constexpr(2):
                                    pipe_kmn.consumer_wait(kmn_cons)
                                    tCrdS_mn = tCrdS[None, None, None, ks]
                                    tCrKmn_s = tCrKmn[None, None, None, kmn_cons.index]
                                    if (kt_m == _cutlass.Int32(0)) & _cutlass.const_expr(ks == 0):
                                        _cute.gemm(
                                            tiled_mma_mn_zero,
                                            tCt_dq,
                                            tCrdS_mn[None, None, 0],
                                            tCrKmn_s[None, None, 0],
                                            tCt_dq,
                                        )
                                        for ki_q0 in _cutlass.range_constexpr(1, num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                tCt_dq,
                                                tCrdS_mn[None, None, ki_q0],
                                                tCrKmn_s[None, None, ki_q0],
                                                tCt_dq,
                                            )
                                    else:
                                        for ki_q1 in _cutlass.range_constexpr(num_k_blocks):
                                            _cute.gemm(
                                                tiled_mma_mn_acc,
                                                tCt_dq,
                                                tCrdS_mn[None, None, ki_q1],
                                                tCrKmn_s[None, None, ki_q1],
                                                tCt_dq,
                                            )
                                    pipe_kmn.consumer_release(kmn_cons)
                                    kmn_cons.advance()

                            pipe_ds_done.producer_commit(ds_done_prod)
                            ds_done_prod.advance()

                        pipe_dq.producer_commit(dq_prod)
                        dq_prod.advance()

            else:
                # ---- Zero-spill WG0 (half_id=0, cols 0..63, MaskLo) & WG1 (half_id=1, cols 64..127, MaskHi) ----
                # 80 tensor regs total (32 tDr_s0 + 32 tDr_s1 + 16 tDr_tmp) << 224 cap -> 0 .local spills even w/ dSTE!
                if _cutlass.const_expr(_REG_INC is not None):
                    _REG_INC(self.reg_wg_ds)

                half_id = warp_idx >> _cutlass.Int32(2)
                tidx_wg = tidx - (half_id << _cutlass.Int32(7))
                lane_id = tidx_wg & _cutlass.Int32(31)
                col32_base = half_id * _cutlass.Int32(2)
                col16_base = half_id * _cutlass.Int32(4)
                s_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                dp_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                dq_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)
                ds_done_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, 1)

                tCt_sample_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                tCt_sub32 = _cute.local_tile(tCt_sample_2d, (self.bm_cta, 32), (0, 0))
                copy_atom_t2r_32 = _cute.make_copy_atom(
                    _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x32, pack=_tcgen05.Pack.NONE),
                    _cutlass.Float32,
                )
                tiled_t2r_32 = _tcgen05.make_tmem_copy(copy_atom_t2r_32, tCt_sub32)
                thr_t2r_32 = tiled_t2r_32.get_slice(tidx_wg)
                c_sub32 = _cute.make_identity_tensor((self.bm_cta, 32))
                tDc_32 = thr_t2r_32.partition_D(c_sub32)
                row_loc = tDc_32[0][0]
                tDr_s0 = _cute.make_rmem_tensor(tDc_32.shape, _cutlass.Float32)
                tDr_s1 = _cute.make_rmem_tensor(tDc_32.shape, _cutlass.Float32)

                tCt_sub16 = _cute.local_tile(tCt_sample_2d, (self.bm_cta, 16), (0, 0))
                copy_atom_t2r_16 = _cute.make_copy_atom(
                    _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x16, pack=_tcgen05.Pack.NONE),
                    _cutlass.Float32,
                )
                tiled_t2r_16 = _tcgen05.make_tmem_copy(copy_atom_t2r_16, tCt_sub16)
                thr_t2r_16 = tiled_t2r_16.get_slice(tidx_wg)
                c_sub16 = _cute.make_identity_tensor((self.bm_cta, 16))
                tDc_16 = thr_t2r_16.partition_D(c_sub16)
                tDr_tmp = _cute.make_rmem_tensor(tDc_16.shape, _cutlass.Float32)

                if _cutlass.const_expr(self.g_pack == 1):
                    q_loc_r = row_loc
                    g_off_r = _cutlass.Int32(0)
                    g_leader_lane = lane_id
                    sub_mask_u32 = _cutlass.Uint32(1) << _cutlass.Uint32(lane_id)
                elif _cutlass.const_expr(self.g_pack == 2):
                    q_loc_r = row_loc >> _cutlass.Int32(1)
                    g_off_r = row_loc & _cutlass.Int32(1)
                    g_leader_lane = lane_id & _cutlass.Int32(30)
                    sub_mask_u32 = _cutlass.Uint32(0x3) << _cutlass.Uint32(g_leader_lane)
                elif _cutlass.const_expr(self.g_pack == 4):
                    q_loc_r = row_loc >> _cutlass.Int32(2)
                    g_off_r = row_loc & _cutlass.Int32(3)
                    g_leader_lane = lane_id & _cutlass.Int32(28)
                    sub_mask_u32 = _cutlass.Uint32(0xF) << _cutlass.Uint32(g_leader_lane)
                else:
                    q_loc_r = row_loc >> _cutlass.Int32(3)
                    g_off_r = row_loc & _cutlass.Int32(7)
                    g_leader_lane = lane_id & _cutlass.Int32(24)
                    sub_mask_u32 = _cutlass.Uint32(0xFF) << _cutlass.Uint32(g_leader_lane)

                my_q = my_q_base + q_loc_r
                my_h = g_pack_base + g_off_r
                seq_q_i32 = _cutlass.Int32(self.q_len)
                seq_k_i32 = _cutlass.Int32(self.kv_len)
                my_q_ok = my_q < seq_q_i32
                my_row = bz * seq_q_i32 + my_q
                my_row_safe = my_row
                if my_q >= seq_q_i32:
                    my_row_safe = _cutlass.Int32(0)

                neg_l_val = _cutlass.Float32(0.0)
                d_val = _cutlass.Float32(0.0)
                row_lse_ok = _cutlass.Int32(0)
                if my_q_ok:
                    l_raw = mLSE[my_row, my_h]
                    if l_raw > _cutlass.Float32(-1.0e29):
                        neg_l_val = _cutlass.Float32(0.0) - l_raw
                        d_val = mDelta[my_row, my_h]
                        row_lse_ok = _cutlass.Int32(1)

                my_q_seg = _cutlass.Int32(0)
                if _cutlass.const_expr(self.has_segments):
                    my_q_seg = mQSeg[my_row_safe]
                my_q_pos = _cutlass.Int32(0)
                if _cutlass.const_expr(self.need_kv_pos):
                    my_q_pos = mQPos[my_row_safe]

                sdS_base_u32 = _cutlass.Uint32(sdS.iterator.toint())
                sdS_row_base = (
                    sdS_base_u32
                    + _cutlass.Uint32(half_id) * _cutlass.Uint32(16384)
                    + _cutlass.Uint32(row_loc) * _cutlass.Uint32(128)
                )
                sdS_sw_bits = (sdS_row_base >> _cutlass.Uint32(7)) & _cutlass.Uint32(7)

                scale_l2 = _cutlass.Float32(self.scale_log2e)
                col_half_off = half_id * _cutlass.Int32(64)
                k_blocks_i32 = _cutlass.Int32(self.k_blocks)
                bs_i32 = _cutlass.Int32(self.block_size)
                sentinel_i32 = _cutlass.Int32(0x7FFFFFFF)
                ste_ptr = _cutlass.Int32(0)
                mSortedPack_base_i64 = _cutlass.Int64(mSortedPack.iterator.toint())
                mdSte_base_i64 = _cutlass.Int64(mdSte_out.iterator.toint())
                ste_row_base_i64 = (
                    _cutlass.Int64(my_row) * _cutlass.Int64(self.idx_heads) + _cutlass.Int64(idx_head)
                ) * _cutlass.Int64(self.k_blocks)

                tCt_s_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                tCt_dp_2d = tCt_acc_staged[None, None, None, 1][(None, None), 0, 0]

                for kt_idx in _cutlass.range(0, num_active):
                    kt_val = _cutlass.Int32(sActiveKt[kt_idx])
                    k_base = kt_val * _cutlass.Int32(self.bn_tile)
                    col_lo = k_base + col_half_off
                    col_hi = col_lo + _cutlass.Int32(64)

                    # 1. Drain S[0..63] via 2x Ld32x32b.x32 & release pipe_s IMMEDIATELY!
                    pipe_s.consumer_wait(s_cons)
                    tDt_s0 = thr_t2r_32.partition_S(_cute.local_tile(tCt_s_2d, (self.bm_cta, 32), (0, col32_base)))
                    _cute.copy(tiled_t2r_32, tDt_s0, tDr_s0)
                    tDt_s1 = thr_t2r_32.partition_S(
                        _cute.local_tile(tCt_s_2d, (self.bm_cta, 32), (0, col32_base + _cutlass.Int32(1)))
                    )
                    _cute.copy(tiled_t2r_32, tDt_s1, tDr_s1)
                    _cute.arch.fence_view_async_tmem_load()
                    pipe_s.consumer_release(s_cons)
                    s_cons.advance()

                    # 2. Load 64-bit tile mask directly (no cross-iteration live Int64 reg)
                    m_lo32_raw = _cutlass.Uint32(0)
                    m_hi32_raw = _cutlass.Uint32(0)
                    if my_q_ok:
                        m64_w = _cutlass.Int64(0)
                        if half_id == _cutlass.Int32(0):
                            m64_w = mMaskLo[bi, kt_val, my_q]
                        else:
                            m64_w = mMaskHi[bi, kt_val, my_q]
                        m_lo32_raw = _i64_lo_u32(m64_w)
                        m_hi32_raw = _i64_hi_u32(m64_w)

                    if _cutlass.const_expr(self.has_key_valid):
                        kj_vl = col_lo + lane_id
                        kj_vh = kj_vl + _cutlass.Int32(32)
                        ok_vl = _cutlass.Int32(0)
                        if kj_vl < seq_k_i32:
                            if mKeyValid[bz, kj_vl] != _cutlass.Int32(0):
                                ok_vl = _cutlass.Int32(1)
                        ok_vh = _cutlass.Int32(0)
                        if kj_vh < seq_k_i32:
                            if mKeyValid[bz, kj_vh] != _cutlass.Int32(0):
                                ok_vh = _cutlass.Int32(1)
                        m_lo32_raw = m_lo32_raw & _vote_ballot_u32(ok_vl)
                        m_hi32_raw = m_hi32_raw & _vote_ballot_u32(ok_vh)

                    if _cutlass.const_expr(self.has_segments or self.need_kv_pos):
                        kj_ml = col_lo + lane_id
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
                        m_lo32_raw = m_lo32_raw & f_lo
                        m_hi32_raw = m_hi32_raw & f_hi

                    m_lo32 = _cutlass.Uint32(0)
                    m_hi32 = _cutlass.Uint32(0)
                    if row_lse_ok != _cutlass.Int32(0):
                        m_lo32 = m_lo32_raw
                        m_hi32 = m_hi32_raw

                    # 3. 4x zero-spill Ld32x32b.x16 dP drain (16-col zero-skip + early pipe_dp release!)
                    #    and in-place dS[0..63] into tDr_s0[0..31] + tDr_s1[0..31] (only 80 tensor regs total!)
                    pipe_dp.consumer_wait(dp_cons)
                    for c16_dp in _cutlass.range_constexpr(4):
                        if _cutlass.const_expr(c16_dp == 0):
                            m16_dp = m_lo32 & _cutlass.Uint32(0xFFFF)
                        elif _cutlass.const_expr(c16_dp == 1):
                            m16_dp = m_lo32 >> _cutlass.Uint32(16)
                        elif _cutlass.const_expr(c16_dp == 2):
                            m16_dp = m_hi32 & _cutlass.Uint32(0xFFFF)
                        else:
                            m16_dp = m_hi32 >> _cutlass.Uint32(16)
                        any16_dp = _vote_ballot_nz_u32(m16_dp)
                        if any16_dp != _cutlass.Uint32(0):
                            tDt_dp16 = thr_t2r_16.partition_S(
                                _cute.local_tile(tCt_dp_2d, (self.bm_cta, 16), (0, col16_base + _cutlass.Int32(c16_dp)))
                            )
                            _cute.copy(tiled_t2r_16, tDt_dp16, tDr_tmp)
                            _cute.arch.fence_view_async_tmem_load()
                        if _cutlass.const_expr(c16_dp == 3):
                            pipe_dp.consumer_release(dp_cons)
                            dp_cons.advance()

                        if any16_dp == _cutlass.Uint32(0):
                            for jz16 in _cutlass.range_constexpr(16):
                                if _cutlass.const_expr(c16_dp == 0):
                                    tDr_s0[jz16] = _cutlass.Float32(0.0)
                                elif _cutlass.const_expr(c16_dp == 1):
                                    tDr_s0[16 + jz16] = _cutlass.Float32(0.0)
                                elif _cutlass.const_expr(c16_dp == 2):
                                    tDr_s1[jz16] = _cutlass.Float32(0.0)
                                else:
                                    tDr_s1[16 + jz16] = _cutlass.Float32(0.0)
                        elif _vote_ballot_nz_u32(m16_dp ^ _cutlass.Uint32(0xFFFF)) == _cutlass.Uint32(0):
                            for jf16 in _cutlass.range_constexpr(16):
                                if _cutlass.const_expr(c16_dp == 0):
                                    tDr_s0[jf16] = _exp2_f32(_fma_f32(tDr_s0[jf16], scale_l2, neg_l_val)) * (
                                        tDr_tmp[jf16] - d_val
                                    )
                                elif _cutlass.const_expr(c16_dp == 1):
                                    tDr_s0[16 + jf16] = _exp2_f32(_fma_f32(tDr_s0[16 + jf16], scale_l2, neg_l_val)) * (
                                        tDr_tmp[jf16] - d_val
                                    )
                                elif _cutlass.const_expr(c16_dp == 2):
                                    tDr_s1[jf16] = _exp2_f32(_fma_f32(tDr_s1[jf16], scale_l2, neg_l_val)) * (
                                        tDr_tmp[jf16] - d_val
                                    )
                                else:
                                    tDr_s1[16 + jf16] = _exp2_f32(_fma_f32(tDr_s1[16 + jf16], scale_l2, neg_l_val)) * (
                                        tDr_tmp[jf16] - d_val
                                    )
                        else:
                            for js16 in _cutlass.range_constexpr(16):
                                bbit16 = _cutlass.Uint32(1 << js16)
                                if _cutlass.const_expr(c16_dp == 0):
                                    tDr_s0[js16] = _masked_ds_f32(
                                        tDr_s0[js16], tDr_tmp[js16], scale_l2, neg_l_val, d_val, m16_dp, bbit16
                                    )
                                elif _cutlass.const_expr(c16_dp == 1):
                                    tDr_s0[16 + js16] = _masked_ds_f32(
                                        tDr_s0[16 + js16], tDr_tmp[js16], scale_l2, neg_l_val, d_val, m16_dp, bbit16
                                    )
                                elif _cutlass.const_expr(c16_dp == 2):
                                    tDr_s1[js16] = _masked_ds_f32(
                                        tDr_s1[js16], tDr_tmp[js16], scale_l2, neg_l_val, d_val, m16_dp, bbit16
                                    )
                                else:
                                    tDr_s1[16 + js16] = _masked_ds_f32(
                                        tDr_s1[16 + js16], tDr_tmp[js16], scale_l2, neg_l_val, d_val, m16_dp, bbit16
                                    )

                    # 4. Wait prev dQ MMA done reading sdS, store sdS & wake dQ MMA!
                    if kt_idx >= _cutlass.Int32(1):
                        pipe_ds_done.consumer_wait(ds_done_cons)
                        pipe_ds_done.consumer_release(ds_done_cons)
                        ds_done_cons.advance()

                    if _vote_ballot_nz_u32(m_lo32) == _cutlass.Uint32(0):
                        for c8_zl in _cutlass.range_constexpr(4):
                            _sts128_zero(sdS_row_base + ((_cutlass.Uint32(c8_zl) ^ sdS_sw_bits) * _cutlass.Uint32(16)))
                    else:
                        for c8_sl in _cutlass.range_constexpr(4):
                            addr_dsl = sdS_row_base + ((_cutlass.Uint32(c8_sl) ^ sdS_sw_bits) * _cutlass.Uint32(16))
                            bsl = c8_sl * 8
                            if _cutlass.const_expr(self.is_fp16):
                                _cvt8_f16_sts128(
                                    addr_dsl,
                                    tDr_s0[bsl + 0],
                                    tDr_s0[bsl + 1],
                                    tDr_s0[bsl + 2],
                                    tDr_s0[bsl + 3],
                                    tDr_s0[bsl + 4],
                                    tDr_s0[bsl + 5],
                                    tDr_s0[bsl + 6],
                                    tDr_s0[bsl + 7],
                                )
                            else:
                                _cvt8_bf16_sts128(
                                    addr_dsl,
                                    tDr_s0[bsl + 0],
                                    tDr_s0[bsl + 1],
                                    tDr_s0[bsl + 2],
                                    tDr_s0[bsl + 3],
                                    tDr_s0[bsl + 4],
                                    tDr_s0[bsl + 5],
                                    tDr_s0[bsl + 6],
                                    tDr_s0[bsl + 7],
                                )

                    if _vote_ballot_nz_u32(m_hi32) == _cutlass.Uint32(0):
                        for c8_zh in _cutlass.range_constexpr(4):
                            _sts128_zero(
                                sdS_row_base + ((_cutlass.Uint32(4 + c8_zh) ^ sdS_sw_bits) * _cutlass.Uint32(16))
                            )
                    else:
                        for c8_sh in _cutlass.range_constexpr(4):
                            addr_dsh = sdS_row_base + ((_cutlass.Uint32(4 + c8_sh) ^ sdS_sw_bits) * _cutlass.Uint32(16))
                            bsh = c8_sh * 8
                            if _cutlass.const_expr(self.is_fp16):
                                _cvt8_f16_sts128(
                                    addr_dsh,
                                    tDr_s1[bsh + 0],
                                    tDr_s1[bsh + 1],
                                    tDr_s1[bsh + 2],
                                    tDr_s1[bsh + 3],
                                    tDr_s1[bsh + 4],
                                    tDr_s1[bsh + 5],
                                    tDr_s1[bsh + 6],
                                    tDr_s1[bsh + 7],
                                )
                            else:
                                _cvt8_bf16_sts128(
                                    addr_dsh,
                                    tDr_s1[bsh + 0],
                                    tDr_s1[bsh + 1],
                                    tDr_s1[bsh + 2],
                                    tDr_s1[bsh + 3],
                                    tDr_s1[bsh + 4],
                                    tDr_s1[bsh + 5],
                                    tDr_s1[bsh + 6],
                                    tDr_s1[bsh + 7],
                                )

                    _cute.arch.fence_view_async_shared()
                    if half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()
                    if tidx_wg == _cutlass.Int32(0):
                        if is_leader_cta:
                            _mbar_arrive_local_release_cta(ds_full_u32)
                        else:
                            _mbar_arrive_cta0_release(ds_full_u32)

                    # 5. Warp-uniform 0xffffffff g_pack-parallel (up to 8x) cooperative exact FP32 dSTE!
                    # - ZERO non-uniform membermask *.sync (eliminates 4-way WARPSYNC serialization!)
                    # - All g_pack lanes load, lookup, and store up to 8 consecutive slots in parallel
                    #   (8x fewer loop iterations, coalesced 32B LDG.NC and STG on clustered)!
                    if _cutlass.const_expr(self.has_ste):
                        if _vote_ballot_nz_u32(m_lo32_raw | m_hi32_raw) != _cutlass.Uint32(0):
                            # 5A. 100% warp-converged full-warp 0xffffffff head-reduction of aligned BS=4 block sums
                            if _cutlass.const_expr(self.block_size == 4):
                                if _vote_ballot_nz_u32(m_lo32_raw) != _cutlass.Uint32(0):
                                    for pb8l in _cutlass.range_constexpr(8):
                                        pb4l = pb8l * 4
                                        bs_l = (tDr_s0[pb4l + 0] + tDr_s0[pb4l + 1]) + (
                                            tDr_s0[pb4l + 2] + tDr_s0[pb4l + 3]
                                        )
                                        if _cutlass.const_expr(self.g_pack >= 8):
                                            bs_l = bs_l + _SHFL_BFLY_FULL_4(bs_l)
                                        if _cutlass.const_expr(self.g_pack >= 4):
                                            bs_l = bs_l + _SHFL_BFLY_FULL_2(bs_l)
                                        if _cutlass.const_expr(self.g_pack >= 2):
                                            bs_l = bs_l + _SHFL_BFLY_FULL_1(bs_l)
                                        tDr_tmp[pb8l] = bs_l
                                else:
                                    for pb8l in _cutlass.range_constexpr(8):
                                        tDr_tmp[pb8l] = _cutlass.Float32(0.0)
                                if _vote_ballot_nz_u32(m_hi32_raw) != _cutlass.Uint32(0):
                                    for pb8h in _cutlass.range_constexpr(8):
                                        pb4h = pb8h * 4
                                        bs_h = (tDr_s1[pb4h + 0] + tDr_s1[pb4h + 1]) + (
                                            tDr_s1[pb4h + 2] + tDr_s1[pb4h + 3]
                                        )
                                        if _cutlass.const_expr(self.g_pack >= 8):
                                            bs_h = bs_h + _SHFL_BFLY_FULL_4(bs_h)
                                        if _cutlass.const_expr(self.g_pack >= 4):
                                            bs_h = bs_h + _SHFL_BFLY_FULL_2(bs_h)
                                        if _cutlass.const_expr(self.g_pack >= 2):
                                            bs_h = bs_h + _SHFL_BFLY_FULL_1(bs_h)
                                        tDr_tmp[8 + pb8h] = bs_h
                                else:
                                    for pb8h in _cutlass.range_constexpr(8):
                                        tDr_tmp[8 + pb8h] = _cutlass.Float32(0.0)

                            # 5B. Warp-uniform while loop: g_pack lanes process g_pack slots/iter in parallel!
                            scan_p = ste_ptr
                            scan_go = _cutlass.Int32(0)
                            if my_q_ok & ((m_lo32_raw | m_hi32_raw) != _cutlass.Uint32(0)) & (scan_p < k_blocks_i32):
                                scan_go = _cutlass.Int32(1)

                            while _vote_ballot_nz_u32(_cutlass.Uint32(scan_go)) != _cutlass.Uint32(0):
                                pk_cur = sentinel_i32
                                if scan_go != _cutlass.Int32(0):
                                    idx_lane = scan_p + g_off_r
                                    if idx_lane < k_blocks_i32:
                                        pk_cur = _ldg32_nc_i32(
                                            mSortedPack_base_i64
                                            + (ste_row_base_i64 + _cutlass.Int64(idx_lane)) * _cutlass.Int64(4)
                                        )

                                st_cur = pk_cur >> _cutlass.Int32(10)
                                st_end = st_cur + bs_i32
                                is_stop_l = _cutlass.Int32(1)
                                is_past_hi_l = _cutlass.Int32(0)
                                is_unaligned_l = _cutlass.Int32(0)

                                if (scan_go != _cutlass.Int32(0)) & (pk_cur != sentinel_i32):
                                    if st_cur < col_hi:
                                        is_stop_l = _cutlass.Int32(0)
                                        if st_end <= col_hi:
                                            is_past_hi_l = _cutlass.Int32(1)
                                        if st_end > col_lo:
                                            if _cutlass.const_expr(self.block_size == 4):
                                                if (
                                                    (st_cur >= col_lo)
                                                    & (st_end <= col_hi)
                                                    & ((st_cur & _cutlass.Int32(3)) == _cutlass.Int32(0))
                                                ):
                                                    b16 = (st_cur - col_lo) >> _cutlass.Int32(2)
                                                    bsum_a = _cutlass.Float32(0.0)
                                                    if b16 < _cutlass.Int32(8):
                                                        bsum_a = _select8_f32(
                                                            b16,
                                                            tDr_tmp[0],
                                                            tDr_tmp[1],
                                                            tDr_tmp[2],
                                                            tDr_tmp[3],
                                                            tDr_tmp[4],
                                                            tDr_tmp[5],
                                                            tDr_tmp[6],
                                                            tDr_tmp[7],
                                                        )
                                                    else:
                                                        bsum_a = _select8_f32(
                                                            b16 - _cutlass.Int32(8),
                                                            tDr_tmp[8],
                                                            tDr_tmp[9],
                                                            tDr_tmp[10],
                                                            tDr_tmp[11],
                                                            tDr_tmp[12],
                                                            tDr_tmp[13],
                                                            tDr_tmp[14],
                                                            tDr_tmp[15],
                                                        )
                                                    slot_a = pk_cur & _cutlass.Int32(1023)
                                                    ste_addr_a = mdSte_base_i64 + (
                                                        ste_row_base_i64 + _cutlass.Int64(slot_a)
                                                    ) * _cutlass.Int64(4)
                                                    if _cutlass.const_expr(self.ste_direct):
                                                        _st_global_f32(ste_addr_a, bsum_a)
                                                    else:
                                                        _red_add_f32(ste_addr_a, bsum_a)
                                                else:
                                                    is_unaligned_l = _cutlass.Int32(1)
                                            else:
                                                is_unaligned_l = _cutlass.Int32(1)

                                # Rare unaligned / straddling / non-BS4 exact FP32 fallback (1-cycle skip when aligned!)
                                if _vote_ballot_nz_u32(_cutlass.Uint32(is_unaligned_l)) != _cutlass.Uint32(0):
                                    for u_off in _cutlass.range_constexpr(self.g_pack):
                                        if _cutlass.const_expr(self.g_pack == 1):
                                            act_u = is_unaligned_l
                                            pk_u = pk_cur
                                        else:
                                            act_u = _shfl_idx_i32_full(
                                                is_unaligned_l, g_leader_lane + _cutlass.Int32(u_off)
                                            )
                                            pk_u = _shfl_idx_i32_full(pk_cur, g_leader_lane + _cutlass.Int32(u_off))
                                        if _vote_ballot_nz_u32(_cutlass.Uint32(act_u)) != _cutlass.Uint32(0):
                                            bsum_u = _cutlass.Float32(0.0)
                                            if act_u != _cutlass.Int32(0):
                                                st_u = pk_u >> _cutlass.Int32(10)
                                                end_u = st_u + bs_i32
                                                for g4u in _cutlass.range_constexpr(4):
                                                    gbu = g4u * 8
                                                    klu0 = col_lo + _cutlass.Int32(gbu)
                                                    if (end_u > klu0) & (st_u < klu0 + _cutlass.Int32(8)):
                                                        for g1u in _cutlass.range_constexpr(8):
                                                            if (klu0 + _cutlass.Int32(g1u) >= st_u) & (
                                                                klu0 + _cutlass.Int32(g1u) < end_u
                                                            ):
                                                                bsum_u = bsum_u + tDr_s0[gbu + g1u]
                                                    klu1 = col_lo + _cutlass.Int32(32 + gbu)
                                                    if (end_u > klu1) & (st_u < klu1 + _cutlass.Int32(8)):
                                                        for g1u2 in _cutlass.range_constexpr(8):
                                                            if (klu1 + _cutlass.Int32(g1u2) >= st_u) & (
                                                                klu1 + _cutlass.Int32(g1u2) < end_u
                                                            ):
                                                                bsum_u = bsum_u + tDr_s1[gbu + g1u2]
                                            if _cutlass.const_expr(self.g_pack >= 8):
                                                bsum_u = bsum_u + _SHFL_BFLY_FULL_4(bsum_u)
                                            if _cutlass.const_expr(self.g_pack >= 4):
                                                bsum_u = bsum_u + _SHFL_BFLY_FULL_2(bsum_u)
                                            if _cutlass.const_expr(self.g_pack >= 2):
                                                bsum_u = bsum_u + _SHFL_BFLY_FULL_1(bsum_u)
                                            if (act_u != _cutlass.Int32(0)) & (g_off_r == _cutlass.Int32(0)):
                                                slot_u = pk_u & _cutlass.Int32(1023)
                                                ste_addr_u = mdSte_base_i64 + (
                                                    ste_row_base_i64 + _cutlass.Int64(slot_u)
                                                ) * _cutlass.Int64(4)
                                                _red_add_f32(ste_addr_u, bsum_u)

                                # Single-cycle full-warp 0xffffffff ballots advance ste_ptr & scan_p (0 WARPSYNC!)
                                bm_past_hi = _vote_ballot_u32(is_past_hi_l)
                                bm_stop = _vote_ballot_u32(is_stop_l)
                                if scan_go != _cutlass.Int32(0):
                                    n_past_hi = _popc_u32(bm_past_hi & sub_mask_u32)
                                    if n_past_hi > _cutlass.Int32(0):
                                        ste_ptr = scan_p + n_past_hi
                                    if (bm_stop & sub_mask_u32) != _cutlass.Uint32(0):
                                        scan_go = _cutlass.Int32(0)
                                    else:
                                        scan_p = scan_p + _cutlass.Int32(self.g_pack)
                                        if scan_p >= k_blocks_i32:
                                            scan_go = _cutlass.Int32(0)

                # ---- Epilogue: drain persistent dQ0/dQ1 via 2x Ld32x32b.x32, scale, store coalesced bf16/fp16 ----
                r_local = tidx_wg >> _cutlass.Int32(3)
                c8_vec = tidx_wg & _cutlass.Int32(7)
                c8_vec_u32 = _cutlass.Uint32(c8_vec)
                c8_col_off = c8_vec * _cutlass.Int32(8)
                mdQ_base_i64 = _cutlass.Int64(mdQ.iterator.toint())
                bz_q_off = _cutlass.Int64(bz) * _cutlass.Int64(self.q_len)
                hq_i64 = _cutlass.Int64(self.num_heads)
                scale_f = _cutlass.Float32(self.scale_f)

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
                                    g_addr_z = mdQ_base_i64 + (
                                        ((bz_q_off + _cutlass.Int64(qg_z)) * hq_i64 + _cutlass.Int64(hg_z))
                                        * _cutlass.Int64(256)
                                        + g_col_z
                                    ) * _cutlass.Int64(2)
                                    _stg128_zero(g_addr_z)
                else:
                    pipe_ds_done.consumer_wait(ds_done_cons)
                    pipe_ds_done.consumer_release(ds_done_cons)
                    ds_done_cons.advance()
                    pipe_dq.consumer_wait(dq_cons)

                    sE_base_h = sdS_base_u32 + _cutlass.Uint32(half_id) * _cutlass.Uint32(16384)
                    g_col_e0 = _cutlass.Int64(col_half_off) + _cutlass.Int64(c8_col_off)

                    # Half 0: dQ cols 0..127 (WG0 writes 0..63, WG1 writes 64..127)
                    tCt_dq0_2d = tCt_acc_staged[None, None, None, 2][(None, None), 0, 0]
                    tDt_dq0_e0 = thr_t2r_32.partition_S(_cute.local_tile(tCt_dq0_2d, (self.bm_cta, 32), (0, col32_base)))
                    _cute.copy(tiled_t2r_32, tDt_dq0_e0, tDr_s0)
                    tDt_dq0_e1 = thr_t2r_32.partition_S(
                        _cute.local_tile(tCt_dq0_2d, (self.bm_cta, 32), (0, col32_base + _cutlass.Int32(1)))
                    )
                    _cute.copy(tiled_t2r_32, tDt_dq0_e1, tDr_s1)
                    _cute.arch.fence_view_async_tmem_load()
                    for c8_e0 in _cutlass.range_constexpr(4):
                        be0 = c8_e0 * 8
                        addr_e0a = sdS_row_base + ((_cutlass.Uint32(c8_e0) ^ sdS_sw_bits) * _cutlass.Uint32(16))
                        addr_e0b = sdS_row_base + ((_cutlass.Uint32(4 + c8_e0) ^ sdS_sw_bits) * _cutlass.Uint32(16))
                        if _cutlass.const_expr(self.is_fp16):
                            _cvt8_f16_sts128(
                                addr_e0a,
                                tDr_s0[be0 + 0] * scale_f,
                                tDr_s0[be0 + 1] * scale_f,
                                tDr_s0[be0 + 2] * scale_f,
                                tDr_s0[be0 + 3] * scale_f,
                                tDr_s0[be0 + 4] * scale_f,
                                tDr_s0[be0 + 5] * scale_f,
                                tDr_s0[be0 + 6] * scale_f,
                                tDr_s0[be0 + 7] * scale_f,
                            )
                            _cvt8_f16_sts128(
                                addr_e0b,
                                tDr_s1[be0 + 0] * scale_f,
                                tDr_s1[be0 + 1] * scale_f,
                                tDr_s1[be0 + 2] * scale_f,
                                tDr_s1[be0 + 3] * scale_f,
                                tDr_s1[be0 + 4] * scale_f,
                                tDr_s1[be0 + 5] * scale_f,
                                tDr_s1[be0 + 6] * scale_f,
                                tDr_s1[be0 + 7] * scale_f,
                            )
                        else:
                            _cvt8_bf16_sts128(
                                addr_e0a,
                                tDr_s0[be0 + 0] * scale_f,
                                tDr_s0[be0 + 1] * scale_f,
                                tDr_s0[be0 + 2] * scale_f,
                                tDr_s0[be0 + 3] * scale_f,
                                tDr_s0[be0 + 4] * scale_f,
                                tDr_s0[be0 + 5] * scale_f,
                                tDr_s0[be0 + 6] * scale_f,
                                tDr_s0[be0 + 7] * scale_f,
                            )
                            _cvt8_bf16_sts128(
                                addr_e0b,
                                tDr_s1[be0 + 0] * scale_f,
                                tDr_s1[be0 + 1] * scale_f,
                                tDr_s1[be0 + 2] * scale_f,
                                tDr_s1[be0 + 3] * scale_f,
                                tDr_s1[be0 + 4] * scale_f,
                                tDr_s1[be0 + 5] * scale_f,
                                tDr_s1[be0 + 6] * scale_f,
                                tDr_s1[be0 + 7] * scale_f,
                            )
                    if half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()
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
                            g_addr_e0 = mdQ_base_i64 + (
                                ((bz_q_off + _cutlass.Int64(qg_e0)) * hq_i64 + _cutlass.Int64(hg_e0))
                                * _cutlass.Int64(256)
                                + g_col_e0
                            ) * _cutlass.Int64(2)
                            _lds128_stg128(s_addr_e0, g_addr_e0)
                    if half_id == _cutlass.Int32(0):
                        wg0_bar.arrive_and_wait()
                    else:
                        wg1_bar.arrive_and_wait()

                    # Half 1: dQ cols 128..255
                    tCt_dq1_2d = tCt_acc_staged[None, None, None, 3][(None, None), 0, 0]
                    tDt_dq1_e0 = thr_t2r_32.partition_S(_cute.local_tile(tCt_dq1_2d, (self.bm_cta, 32), (0, col32_base)))
                    _cute.copy(tiled_t2r_32, tDt_dq1_e0, tDr_s0)
                    tDt_dq1_e1 = thr_t2r_32.partition_S(
                        _cute.local_tile(tCt_dq1_2d, (self.bm_cta, 32), (0, col32_base + _cutlass.Int32(1)))
                    )
                    _cute.copy(tiled_t2r_32, tDt_dq1_e1, tDr_s1)
                    _cute.arch.fence_view_async_tmem_load()
                    for c8_e1 in _cutlass.range_constexpr(4):
                        be1 = c8_e1 * 8
                        addr_e1a = sdS_row_base + ((_cutlass.Uint32(c8_e1) ^ sdS_sw_bits) * _cutlass.Uint32(16))
                        addr_e1b = sdS_row_base + ((_cutlass.Uint32(4 + c8_e1) ^ sdS_sw_bits) * _cutlass.Uint32(16))
                        if _cutlass.const_expr(self.is_fp16):
                            _cvt8_f16_sts128(
                                addr_e1a,
                                tDr_s0[be1 + 0] * scale_f,
                                tDr_s0[be1 + 1] * scale_f,
                                tDr_s0[be1 + 2] * scale_f,
                                tDr_s0[be1 + 3] * scale_f,
                                tDr_s0[be1 + 4] * scale_f,
                                tDr_s0[be1 + 5] * scale_f,
                                tDr_s0[be1 + 6] * scale_f,
                                tDr_s0[be1 + 7] * scale_f,
                            )
                            _cvt8_f16_sts128(
                                addr_e1b,
                                tDr_s1[be1 + 0] * scale_f,
                                tDr_s1[be1 + 1] * scale_f,
                                tDr_s1[be1 + 2] * scale_f,
                                tDr_s1[be1 + 3] * scale_f,
                                tDr_s1[be1 + 4] * scale_f,
                                tDr_s1[be1 + 5] * scale_f,
                                tDr_s1[be1 + 6] * scale_f,
                                tDr_s1[be1 + 7] * scale_f,
                            )
                        else:
                            _cvt8_bf16_sts128(
                                addr_e1a,
                                tDr_s0[be1 + 0] * scale_f,
                                tDr_s0[be1 + 1] * scale_f,
                                tDr_s0[be1 + 2] * scale_f,
                                tDr_s0[be1 + 3] * scale_f,
                                tDr_s0[be1 + 4] * scale_f,
                                tDr_s0[be1 + 5] * scale_f,
                                tDr_s0[be1 + 6] * scale_f,
                                tDr_s0[be1 + 7] * scale_f,
                            )
                            _cvt8_bf16_sts128(
                                addr_e1b,
                                tDr_s1[be1 + 0] * scale_f,
                                tDr_s1[be1 + 1] * scale_f,
                                tDr_s1[be1 + 2] * scale_f,
                                tDr_s1[be1 + 3] * scale_f,
                                tDr_s1[be1 + 4] * scale_f,
                                tDr_s1[be1 + 5] * scale_f,
                                tDr_s1[be1 + 6] * scale_f,
                                tDr_s1[be1 + 7] * scale_f,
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
                            g_addr_e1 = mdQ_base_i64 + (
                                ((bz_q_off + _cutlass.Int64(qg_e1)) * hq_i64 + _cutlass.Int64(hg_e1))
                                * _cutlass.Int64(256)
                                + g_col_e1
                            ) * _cutlass.Int64(2)
                            _lds128_stg128(s_addr_e1, g_addr_e1)

                    pipe_dq.consumer_release(dq_cons)
                    dq_cons.advance()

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
            mSortedPack: _cute.Tensor,
            mQPos: _cute.Tensor,
            mKVPos: _cute.Tensor,
            mKeyValid: _cute.Tensor,
            mQSeg: _cute.Tensor,
            mKVSeg: _cute.Tensor,
            _mdSte_in: _cute.Tensor,
            mdQ: _cute.Tensor,
            mdSte_out: _cute.Tensor,
        ):
            tiled_mma_k_zero = _make_mma_op_f16_bf16(
                self.elem_dtype,
                (self.bm_tile, self.bn_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )
            tiled_mma_k_acc = _make_mma_op_f16_bf16(
                self.elem_dtype,
                (self.bm_tile, self.bn_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )
            tiled_mma_mn_zero = _make_mma_op_f16_bf16(
                self.elem_dtype,
                (self.bm_tile, self.bn_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.MN,
            )
            tiled_mma_mn_acc = _make_mma_op_f16_bf16(
                self.elem_dtype,
                (self.bm_tile, self.bn_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.MN,
            )

            if _cutlass.const_expr(self.is_bshd_kv):
                mKk_nkh = _permute_tensor(mK, [0, 2, 1])
                mVk_nkh = _permute_tensor(mV, [0, 2, 1])
                mKmn_nkh = _permute_tensor(mK, [2, 0, 1])
            else:
                mKk_nkh = _permute_tensor(mK, [1, 2, 0])
                mVk_nkh = _permute_tensor(mV, [1, 2, 0])
                mKmn_nkh = _permute_tensor(mK, [2, 1, 0])

            mma_tiler_mnk = (self.bm_tile, self.bn_tile, self.bk)
            sQ_layout = _sm100_utils.make_smem_layout_a(tiled_mma_k_zero, mma_tiler_mnk, self.elem_dtype, self.num_k_qk)
            sdO_layout = _sm100_utils.make_smem_layout_a(tiled_mma_k_zero, mma_tiler_mnk, self.elem_dtype, self.num_k_v)
            sKVk_layout = _sm100_utils.make_smem_layout_b(
                tiled_mma_k_zero, mma_tiler_mnk, self.elem_dtype, self.num_kv_k_bufs
            )
            sKmn_layout = _sm100_utils.make_smem_layout_b(
                tiled_mma_mn_zero, mma_tiler_mnk, self.elem_dtype, self.num_k_mn_bufs
            )
            sdS_layout = _sm100_utils.make_smem_layout_a(
                tiled_mma_mn_zero, mma_tiler_mnk, self.elem_dtype, self.num_ds_stages * 2
            )
            sKVk_s0 = _cute.slice_(sKVk_layout, (None, None, None, 0))
            sKmn_s0 = _cute.slice_(sKmn_layout, (None, None, None, 0))

            cluster_layout_vmnk = _cute.make_layout((self.cluster_m, 1, 1, 1))
            g2s_op = _cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            tma_atom_kk, tma_tensor_kk = _MAKE_TMA_B(
                g2s_op, mKk_nkh, sKVk_s0, mma_tiler_mnk, tiled_mma_k_zero, cluster_layout_vmnk.shape
            )
            tma_atom_vk, tma_tensor_vk = _MAKE_TMA_B(
                g2s_op, mVk_nkh, sKVk_s0, mma_tiler_mnk, tiled_mma_k_zero, cluster_layout_vmnk.shape
            )
            tma_atom_kmn, tma_tensor_kmn = _MAKE_TMA_B(
                g2s_op, mKmn_nkh, sKmn_s0, mma_tiler_mnk, tiled_mma_mn_zero, cluster_layout_vmnk.shape
            )

            grid_x = self.num_q_clusters * self.h_total * 2
            self.kernel(
                tiled_mma_k_zero,
                tiled_mma_k_acc,
                tiled_mma_mn_zero,
                tiled_mma_mn_acc,
                tma_atom_kk,
                tma_tensor_kk,
                tma_atom_vk,
                tma_tensor_vk,
                tma_atom_kmn,
                tma_tensor_kmn,
                mQ,
                mdO,
                mLSE,
                mDelta,
                mMaskLo,
                mMaskHi,
                mBlockHasMask,
                mSortedPack,
                mQPos,
                mKVPos,
                mKeyValid,
                mQSeg,
                mKVSeg,
                mdQ,
                mdSte_out,
                sQ_layout,
                sdO_layout,
                sKVk_layout,
                sKmn_layout,
                sdS_layout,
            ).launch(
                grid=(grid_x, 1, 1),
                block=(self.num_threads, 1, 1),
                cluster=(self.cluster_m, 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

else:  # pragma: no cover
    CuteQsaSortBlockStartsKernel = None
    CuteQsaBwdDQ256Kernel = None


def _get_cute_qsa_sort_blocks_ffi(*, rows: int, idx_heads: int, k_blocks: int):
    """Build a cached CuTe SM100 FFI callable sorting ``BlockStarts`` into ascending ``(st << 10) | slot``."""
    _require_cutlass_sm100()
    r = int(rows)
    hidx = int(idx_heads)
    kb = int(k_blocks)
    kernel = CuteQsaSortBlockStartsKernel(rows=r, idx_heads=hidx, k_blocks=kb)
    shape = (r, hidx, kb)
    return _build_cute_qsa_ffi_call(
        kernel,
        in_specs=(jax.ShapeDtypeStruct(shape, jnp.int32),),
        out_specs=(jax.ShapeDtypeStruct(shape, jnp.int32),),
        tag=f"sortblkv7_r{r}_h{hidx}_k{kb}",
    )


def get_cute_qsa_bwd_dq_d256_ffi(
    *,
    batch,
    q_len,
    kv_len,
    num_heads,
    num_kv_heads,
    idx_heads,
    k_blocks,
    block_size,
    has_ste,
    causal,
    has_q_pos,
    has_kv_pos,
    has_q_phys,
    has_key_valid,
    has_segments,
    softmax_scale,
    dtype,
):
    """Build a cached CuTe SM100 FFI callable for QSA sparse ``bwd_dq + dSTE`` (``D=256``).

    The returned callable accepts:
    ``(Q_3d, K, V, dO_3d, LSE_2d, Delta_2d, MaskLo, MaskHi, BlockHasMask, BlockStarts,
    QPos, KVPos, KeyValid, QSeg, KVSeg, dSte_in) -> (dQ_3d, dSte_out)``.
    """
    _require_cutlass_sm100()
    dt = jnp.dtype(dtype)
    if dt == jnp.dtype(jnp.bfloat16):
        is_fp16 = False
    elif dt == jnp.dtype(jnp.float16):
        is_fp16 = True
    else:
        raise ValueError(f"CuteQsaBwdDQ256Kernel requires bf16/fp16, got {dt!r}.")

    b = int(batch)
    ql = int(q_len)
    kv = int(kv_len)
    hq = int(num_heads)
    hkv = int(num_kv_heads)
    hidx = int(idx_heads)
    kb = int(k_blocks)
    bs = int(block_size)
    r = b * ql
    b_idx = b * hidx
    tiles = (kv + _QSA_INV_TILE_K_128 - 1) // _QSA_INV_TILE_K_128
    num_qb = (ql + _QSA_BM_64 - 1) // _QSA_BM_64

    use_bhtd_kv = (b > 1) and ((kv % 128) != 0)
    is_bshd_kv = not use_bhtd_kv

    has_ste_b = bool(has_ste) and (kb > 0)
    has_q_pos_b = bool(has_q_pos)
    has_kv_pos_b = bool(has_kv_pos) and has_q_pos_b
    has_key_valid_b = bool(has_key_valid)
    has_segments_b = bool(has_segments)

    qpos_shape = (r,) if has_q_pos_b else (1,)
    kvpos_shape = (b, kv) if has_kv_pos_b else (1, 1)
    kval_shape = (b, kv) if has_key_valid_b else (1, 1)
    qseg_shape = (r,) if has_segments_b else (1,)
    kvseg_shape = (b, kv) if has_segments_b else (1, 1)
    ste_shape = (r, hidx, kb) if has_ste_b else (1, 1, 1)
    blk_shape = (r, hidx, max(1, kb))

    q_shape = (r, hq, 256)
    kv_shape = (b * kv, hkv, 256) if is_bshd_kv else (b * hkv, kv, 256)

    kernel = CuteQsaBwdDQ256Kernel(
        batch=b,
        q_len=ql,
        kv_len=kv,
        num_heads=hq,
        num_kv_heads=hkv,
        idx_heads=hidx,
        k_blocks=kb,
        block_size=bs,
        has_ste=has_ste_b,
        causal=bool(causal),
        has_q_pos=has_q_pos_b,
        has_kv_pos=has_kv_pos_b,
        has_q_phys=bool(has_q_phys),
        has_key_valid=has_key_valid_b,
        has_segments=has_segments_b,
        softmax_scale=float(softmax_scale),
        is_fp16=is_fp16,
        is_bshd_kv=is_bshd_kv,
    )
    tag = (
        f"bwddq256v9_{'f16' if is_fp16 else 'bf16'}_{'bshd' if is_bshd_kv else 'bhtd'}"
        f"_b{b}_q{ql}_k{kv}_h{hq}_{hkv}_{hidx}_kb{kb}_bs{bs}"
        f"_st{int(has_ste_b)}_c{int(bool(causal))}"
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
            jax.ShapeDtypeStruct(q_shape, dt),
            jax.ShapeDtypeStruct((r, hq), jnp.float32),
            jax.ShapeDtypeStruct((r, hq), jnp.float32),
            jax.ShapeDtypeStruct((b_idx, tiles, ql), np.int64),
            jax.ShapeDtypeStruct((b_idx, tiles, ql), np.int64),
            jax.ShapeDtypeStruct((b_idx, tiles, num_qb), jnp.int32),
            jax.ShapeDtypeStruct(blk_shape, jnp.int32),
            jax.ShapeDtypeStruct(qpos_shape, jnp.int32),
            jax.ShapeDtypeStruct(kvpos_shape, jnp.int32),
            jax.ShapeDtypeStruct(kval_shape, jnp.int32),
            jax.ShapeDtypeStruct(qseg_shape, jnp.int32),
            jax.ShapeDtypeStruct(kvseg_shape, jnp.int32),
            jax.ShapeDtypeStruct(ste_shape, jnp.float32),
        ),
        out_specs=(
            jax.ShapeDtypeStruct(q_shape, dt),
            jax.ShapeDtypeStruct(ste_shape, jnp.float32),
        ),
        tag=tag,
        input_output_aliases={15: 1},
    )

    sort_ffi = _get_cute_qsa_sort_blocks_ffi(rows=r, idx_heads=hidx, k_blocks=kb) if has_ste_b else None

    def _call(
        q_3d,
        k,
        v,
        do_3d,
        lse,
        delta,
        mask_lo,
        mask_hi,
        block_has_mask,
        blk_starts_3d,
        q_pos,
        kv_pos,
        key_valid,
        q_seg,
        kv_seg,
        dste_in,
    ):
        if is_bshd_kv:
            k_3d = jnp.reshape(k, kv_shape)
            v_3d = jnp.reshape(v, kv_shape)
        else:
            k_3d = jnp.reshape(jnp.transpose(k, (0, 2, 1, 3)), kv_shape)
            v_3d = jnp.reshape(jnp.transpose(v, (0, 2, 1, 3)), kv_shape)
        sorted_pack = sort_ffi(blk_starts_3d)[0] if sort_ffi is not None else blk_starts_3d
        return raw_ffi(
            q_3d,
            k_3d,
            v_3d,
            do_3d,
            lse,
            delta,
            mask_lo,
            mask_hi,
            block_has_mask,
            sorted_pack,
            q_pos,
            kv_pos,
            key_valid,
            q_seg,
            kv_seg,
            dste_in,
        )

    return _call
