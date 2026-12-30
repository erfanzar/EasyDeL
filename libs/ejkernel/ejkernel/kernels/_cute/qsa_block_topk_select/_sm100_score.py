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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL warp-specialized ``tcgen05`` QSA block top-k scorer.

Implements :class:`CuteQsaTopkScoreKernel`, Stage 1 of the two-stage Blackwell
SM100 QSA block top-k pipeline producing bijective unsigned-ordered ``ScoreKeys``
and per-query ``QActiveEnd``:

Architecture (384 threads = 3 warpgroups, 1-CTA ``CtaGroup.ONE``, 256 TMEM cols):
- **Tile geometry:** ``BM = 128`` blocks x ``BN = 128`` packed query-heads
  (``BQ = 128 // next_pow2(H)``, so ``BQ = 32`` queries per CTA for ``H = 4``
  on both Qwen4-MoE and Qwen4-Exp) x ``BK = 64`` head-dim slices. Doubles MXU
  utilization over ``128x64`` and cuts redundant ``K`` loads in half.
- **Zero-bubble 3-WG pipeline:**
  - **WG1 (warps 4–7, 128 threads):** Coalesced 128-bit ``K`` loader with
    fused inline-PTX ``float32 -> (bf16_hi, bf16_lo)`` Ozaki split directly
    into 2-stage ``SWIZZLE_128B`` SMEM ``sK0``/``sK1``.
  - **WG2 / Warp 8:** Dedicated ``tcgen05`` MMA issuer running 3-slice Ozaki
    BF16 (for ``float32``/mixed inputs) or exact 1-slice native BF16/FP16
    into double-buffered TMEM ``ST0``/``ST1`` (256 cols).
  - **WG0 (warps 0–3, 128 threads):** In-register ``t2r`` drain (64 cols/half),
    zero-SMEM head-axis ReLU + sum (all ``H`` heads reside in adjacent thread
    registers), exact IEEE bijective ``uint32`` encoding, and 128-bit coalesced
    ``ScoreKeys`` HBM stores via an 8 KiB ``sOut`` transpose tile.
- **Causal & LPT scheduling:** Reversed query-tile grid schedules heaviest
  lower-triangle CTAs first; parallel prologue computes exact ``cta_p_end``
  skipping all strictly future causal tiles.

Note:
    Intentionally omits ``from __future__ import annotations`` so CuTe DSL
    ``@cute.struct``, ``@cute.jit``, and ``@cute.kernel`` inspect live type
    objects at decoration and compilation time.
"""

import jax
import jax.numpy as jnp

from ._sm100_common import (
    _HAS_CUTLASS_SM100,
    _MAJOR_MODE,
    _REG_DEC,
    _REG_INC,
    _alloc_smem_tensor,
    _build_cute_topk_ffi_call,
    _cu_pipe,
    _cu_utils,
    _cuda_drv,
    _cute,
    _cutlass,
    _dtype_kind,
    _make_mma_op_f16_bf16,
    _require_cutlass_sm100,
    _sm100_utils,
    _tcgen05,
)

if _HAS_CUTLASS_SM100:
    from ._sm100_common import (
        _SHFL_BFLY_I32_1,
        _SHFL_BFLY_I32_2,
        _SHFL_BFLY_I32_4,
        _SHFL_BFLY_I32_8,
        _SHFL_BFLY_I32_16,
        _encode_score_key_u32,
        _fence_mbar_init_cta,
        _ld_shared_u32,
        _ldg128_f16_split_bf16_sts128,
        _ldg128_nc_sts128,
        _ldg256_f32_split_bf16_sts128,
        _ldg_4x128_nc_sts128,
        _ldg_4x256_f32_split_bf16_sts128,
        _lds128_stg128_cs,
        _make_mbar_wait_cta,
        _mbar_arrive_local_release_cta,
        _mbar_init_cnt,
        _st_global_u32,
        _st_shared_u32,
        _sts128_zero,
    )

    _mw_topk_k_full = _make_mbar_wait_cta("score_kfull")

    class CuteQsaTopkScoreKernel:
        """1-CTA ``tcgen05`` warp-specialized QSA block top-k scorer for Blackwell SM100."""

        def __init__(
            self,
            *,
            batch,
            q_len,
            num_heads,
            head_dim,
            num_blocks,
            sm_scale,
            has_segments,
            q_dtype_kind,
            k_dtype_kind,
        ):
            self.batch = int(batch)
            self.q_len = int(q_len)
            self.num_heads = int(num_heads)
            self.head_dim = int(head_dim)
            self.num_blocks = int(num_blocks)
            self.scale_f = float(sm_scale)
            self.has_segments = bool(has_segments)
            self.q_dtype_kind = int(q_dtype_kind)  # 0=f32, 1=bf16, 2=f16
            self.k_dtype_kind = int(k_dtype_kind)

            if self.num_heads < 1 or self.num_heads > 16:
                raise ValueError(f"CuteQsaTopkScoreKernel supports 1 <= H <= 16, got {self.num_heads}.")
            if self.head_dim < 8 or self.head_dim > 256 or (self.head_dim % 8) != 0:
                raise ValueError(f"CuteQsaTopkScoreKernel requires 8 <= D <= 256 divisible by 8, got {self.head_dim}.")
            if self.num_blocks <= 0:
                raise ValueError(f"CuteQsaTopkScoreKernel requires P > 0, got {self.num_blocks}.")

            self.h_stride = 1 << (self.num_heads - 1).bit_length()
            self.h_shift = self.h_stride.bit_length() - 1
            self.h_mask = self.h_stride - 1
            self.bm_tile = 128  # M = blocks per tile
            self.bn_tile = 128  # N = packed query-heads per CTA
            self.bk = 64  # K = head-dim slice
            self.bq = self.bn_tile // self.h_stride  # 8..128 queries per CTA
            self.bq_half = self.bq // 2  # 4..64 queries per 64-col TMEM half
            self.q_flush = min(16, self.bq_half)  # 4, 8, or 16 queries per sOut flush
            self.n_flush_chunks = self.bq_half // self.q_flush
            self.num_qt = (self.q_len + self.bq - 1) // self.bq

            self.d_pad = ((self.head_dim + 63) // 64) * 64
            self.num_k_slices = self.d_pad // 64  # 1..4
            self.p_vec4 = (self.num_blocks % 4) == 0

            # Exact native 1-slice for matching bf16/fp16; 3-slice Ozaki BF16 for fp32 or mixed.
            self.exact_native = (self.q_dtype_kind == self.k_dtype_kind) and (self.q_dtype_kind in (1, 2))
            self.is_fp16_mma = self.exact_native and (self.q_dtype_kind == 2)
            self.elem_dtype = _cutlass.Float16 if self.is_fp16_mma else _cutlass.BFloat16
            self.q_slices = 1 if (self.exact_native or self.q_dtype_kind == 1) else 2
            self.k_slices = 1 if (self.exact_native or self.k_dtype_kind == 1) else 2

            self.cta_group = _tcgen05.CtaGroup.ONE
            # Adaptive SM100 warp specialization:
            # - Native bf16/fp16 (k_slices==1): 384 threads (128 K-loader, 1-buf sOut = 8 KiB) -> 104 KiB SMEM
            #   fitting 2 CTAs/SM (2.48x faster than TileLang on bf16 D=256).
            # - FP32 / mixed Ozaki (k_slices>=2): already 1 CTA/SM -> 512 threads (256 K-loader/Ozaki threads =
            #   2x ALU + 4-row batched software-pipelined loads), double-buffered sOut (halves wg0_bar),
            #   3-stage K pipeline for D<=128, and warpgroup register reallocation (WG0=168, WG3=48).
            self.wide_k_loader = self.k_slices >= 2
            self.num_k_loader_threads = 256 if self.wide_k_loader else 128
            self.k_rows_per_thr = 4 if self.wide_k_loader else 8
            self.k_row_stride_rows = 32 if self.wide_k_loader else 16
            self.num_k_stages = 3 if (self.wide_k_loader and self.num_k_slices <= 2) else 2
            self.num_s_stages = 2
            self.num_out_bufs = 2 if self.wide_k_loader else 1
            self.out_buf_bytes = self.q_flush * 128 * 4
            self.num_threads = 512 if self.wide_k_loader else 384
            self.num_warps = self.num_threads // 32
            self.mma_warp_id = 12 if self.wide_k_loader else 8
            self.use_reg_reconfig = self.wide_k_loader
            self.reg_wg_epilogue = 168
            self.reg_wg_mma = 48
            self.tmem_alloc_cols = 256  # 2 stages x 128 cols

            self.p_scan_iters = (self.num_blocks + self.num_threads - 1) // self.num_threads

            k_mbar_cnt = self.num_k_stages
            k_done_cnt = self.num_k_stages * 2

            @_cute.struct
            class _QsaTopkScoreSharedStorage:
                k_full_mbar: _cute.struct.MemRange[_cutlass.Int64, k_mbar_cnt]
                k_done_mbar: _cute.struct.MemRange[_cutlass.Int64, k_done_cnt]
                s_mbar: _cute.struct.MemRange[_cutlass.Int64, 4]
                tmem_holding_buf: _cutlass.Int32

            self.shared_storage = _QsaTopkScoreSharedStorage

        @_cute.kernel
        def kernel(
            self,
            tiled_mma_zero: _cute.TiledMma,
            tiled_mma_acc: _cute.TiledMma,
            mQ: _cute.Tensor,
            mK: _cute.Tensor,
            mComplete: _cute.Tensor,
            mBlockEnd: _cute.Tensor,
            mQIdx: _cute.Tensor,
            mQValid: _cute.Tensor,
            mBlockSeg: _cute.Tensor,
            mQSeg: _cute.Tensor,
            mScoreKeys: _cute.Tensor,
            mQActiveEnd: _cute.Tensor,
            sK_layout: _cute.ComposedLayout,
            sQ_layout: _cute.ComposedLayout,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, bidy, _ = _cute.arch.block_idx()
            warp_idx = _cute.arch.make_warp_uniform(_cute.arch.warp_idx())
            lane_id = tidx & _cutlass.Int32(31)

            bz = bidy
            qt = _cutlass.Int32(self.num_qt - 1) - bidx
            q_base = qt * _cutlass.Int32(self.bq)

            ql_i32 = _cutlass.Int32(self.q_len)
            p_i32 = _cutlass.Int32(self.num_blocks)
            h_i32 = _cutlass.Int32(self.num_heads)
            d_i32 = _cutlass.Int32(self.head_dim)

            smem = _cu_utils.SmemAllocator()
            sQ0 = _alloc_smem_tensor(smem, self.elem_dtype, sQ_layout, byte_alignment=1024)
            if _cutlass.const_expr(self.q_slices >= 2):
                sQ1 = _alloc_smem_tensor(smem, self.elem_dtype, sQ_layout, byte_alignment=1024)
            sK0 = _alloc_smem_tensor(smem, self.elem_dtype, sK_layout, byte_alignment=1024)
            if _cutlass.const_expr(self.k_slices >= 2):
                sK1 = _alloc_smem_tensor(smem, self.elem_dtype, sK_layout, byte_alignment=1024)
            sOut = smem.allocate_tensor(
                _cutlass.Uint32, _cute.make_layout((self.num_out_bufs * self.q_flush * 128,)), byte_alignment=1024
            )
            sQMeta = smem.allocate_tensor(
                _cutlass.Int32, _cute.make_layout((3, 128), stride=(128, 1)), byte_alignment=16
            )
            sWarpMax = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((16,)), byte_alignment=16)
            sMeta = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((8,)), byte_alignment=16)
            storage = smem.allocate(self.shared_storage)

            cta_layout_vmnk = _cute.make_layout((1, 1, 1, 1))
            pipe_k_done = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.k_done_mbar.data_ptr(),
                num_stages=self.num_k_stages,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, self.num_k_loader_threads),
                cta_layout_vmnk=cta_layout_vmnk,
            )
            pipe_s = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=storage.s_mbar.data_ptr(),
                num_stages=self.num_s_stages,
                producer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread),
                consumer_group=_cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, 128),
                cta_layout_vmnk=cta_layout_vmnk,
            )

            tmem_bar = _cu_pipe.NamedBarrier(barrier_id=1, num_threads=self.num_threads)
            wg0_bar = _cu_pipe.NamedBarrier(barrier_id=2, num_threads=128)
            k_full_u32 = _cutlass.Uint32(storage.k_full_mbar.data_ptr().toint())

            if tidx == _cutlass.Int32(0):
                for st_i in _cutlass.range_constexpr(self.num_k_stages):
                    _mbar_init_cnt(k_full_u32 + _cutlass.Uint32(st_i * 8), _cutlass.Uint32(self.num_k_loader_threads))
                _fence_mbar_init_cta()

            tmem = _cu_utils.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=tmem_bar,
                allocator_warp_id=self.mma_warp_id,
                is_two_cta=False,
            )
            _cute.arch.sync_threads()

            tmem.allocate(self.tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_base = tmem.retrieve_ptr(_cutlass.Float32)

            # ---- Prologue Step 1: Load Q metadata & compute max_q_idx ----
            if tidx < _cutlass.Int32(self.bq):
                q_g = q_base + tidx
                if q_g < ql_i32:
                    qv = _cutlass.Int32(1) if mQValid[bz, q_g] != _cutlass.Int32(0) else _cutlass.Int32(0)
                    sQMeta[0, tidx] = mQIdx[bz, q_g]
                    sQMeta[1, tidx] = qv
                    if _cutlass.const_expr(self.has_segments):
                        sQMeta[2, tidx] = mQSeg[bz, q_g]
                    else:
                        sQMeta[2, tidx] = _cutlass.Int32(0)
                else:
                    sQMeta[0, tidx] = _cutlass.Int32(-1)
                    sQMeta[1, tidx] = _cutlass.Int32(0)
                    sQMeta[2, tidx] = _cutlass.Int32(-1)
            _cute.arch.sync_threads()

            if tidx == _cutlass.Int32(0):
                any_q = _cutlass.Int32(0)
                max_qi = _cutlass.Int32(-0x7FFFFFFF)
                for qi_s in _cutlass.range_constexpr(self.bq):
                    if sQMeta[1, qi_s] != _cutlass.Int32(0):
                        any_q = _cutlass.Int32(1)
                        qv_idx = sQMeta[0, qi_s]
                        if qv_idx > max_qi:
                            max_qi = qv_idx
                sMeta[0] = max_qi
                sMeta[1] = any_q
                sMeta[2] = _cutlass.Int32(0)
            _cute.arch.sync_threads()

            max_q_idx = sMeta[0]
            any_q_valid = sMeta[1]

            # ---- Prologue Step 2: Parallel scan for exact cta_p_end ----
            my_mp = _cutlass.Int32(0)
            if any_q_valid != _cutlass.Int32(0):
                for s_it in _cutlass.range_constexpr(self.p_scan_iters):
                    p_g = _cutlass.Int32(s_it * self.num_threads) + tidx
                    if p_g < p_i32:
                        if (mComplete[bz, p_g] != _cutlass.Int32(0)) & (mBlockEnd[bz, p_g] <= max_q_idx):
                            cand = p_g + _cutlass.Int32(1)
                            if cand > my_mp:
                                my_mp = cand
            # Warp max reduction via butterfly shuffles.
            v_sh = _SHFL_BFLY_I32_16(my_mp)
            if v_sh > my_mp:
                my_mp = v_sh
            v_sh = _SHFL_BFLY_I32_8(my_mp)
            if v_sh > my_mp:
                my_mp = v_sh
            v_sh = _SHFL_BFLY_I32_4(my_mp)
            if v_sh > my_mp:
                my_mp = v_sh
            v_sh = _SHFL_BFLY_I32_2(my_mp)
            if v_sh > my_mp:
                my_mp = v_sh
            v_sh = _SHFL_BFLY_I32_1(my_mp)
            if v_sh > my_mp:
                my_mp = v_sh
            if lane_id == _cutlass.Int32(0):
                sWarpMax[warp_idx] = my_mp
            _cute.arch.sync_threads()

            if tidx == _cutlass.Int32(0):
                mp_all = _cutlass.Int32(0)
                for w_i in _cutlass.range_constexpr(self.num_warps):
                    wm = sWarpMax[w_i]
                    if wm > mp_all:
                        mp_all = wm
                sMeta[2] = mp_all
            _cute.arch.sync_threads()

            cta_p_end = sMeta[2]
            if tidx < _cutlass.Int32(self.bq):
                q_g = q_base + tidx
                if q_g < ql_i32:
                    if sQMeta[1, tidx] != _cutlass.Int32(0):
                        mQActiveEnd[bz, q_g] = cta_p_end
                    else:
                        mQActiveEnd[bz, q_g] = _cutlass.Int32(0)

            n_p_tiles = (cta_p_end + _cutlass.Int32(127)) >> _cutlass.Int32(7)

            # ---- Prologue Step 3: Load stationary sQ0 (and sQ1) into SWIZZLE_128B SMEM ----
            if (any_q_valid != _cutlass.Int32(0)) & (n_p_tiles > _cutlass.Int32(0)):
                if tidx < _cutlass.Int32(256):
                    q_s0_base = _cutlass.Uint32(sQ0.iterator.toint())
                    if _cutlass.const_expr(self.q_slices >= 2):
                        q_s1_base = _cutlass.Uint32(sQ1.iterator.toint())
                    q_m_base = _cutlass.Int64(mQ.iterator.toint())
                    q_r_loc = tidx >> _cutlass.Int32(3)
                    q_c8 = tidx & _cutlass.Int32(7)
                    q_c8_u32 = _cutlass.Uint32(q_c8)
                    q_col_in = q_c8 << _cutlass.Int32(3)
                    q_bz_off = _cutlass.Int64(bz) * _cutlass.Int64(self.q_len)
                    q_h_i64 = _cutlass.Int64(self.num_heads)
                    q_d_i64 = _cutlass.Int64(self.head_dim)
                    q_elem_bytes = _cutlass.Int64(4 if self.q_dtype_kind == 0 else 2)

                    for q_rb in _cutlass.range_constexpr(4):
                        q_row_s = _cutlass.Int32(q_rb * 32) + q_r_loc
                        q_qi = q_row_s >> _cutlass.Int32(self.h_shift)
                        q_h = q_row_s & _cutlass.Int32(self.h_mask)
                        q_g_idx = q_base + q_qi
                        q_row_ok = (q_g_idx < ql_i32) & (q_h < h_i32)
                        q_sw = _cutlass.Uint32(q_row_s) & _cutlass.Uint32(7)
                        q_s_row_off = _cutlass.Uint32(q_row_s) * _cutlass.Uint32(128) + (
                            q_c8_u32 ^ q_sw
                        ) * _cutlass.Uint32(16)
                        q_g_row_base = ((q_bz_off + _cutlass.Int64(q_g_idx)) * q_h_i64 + _cutlass.Int64(q_h)) * q_d_i64

                        for kk in _cutlass.range_constexpr(self.num_k_slices):
                            q_s0_addr = q_s0_base + _cutlass.Uint32(kk * 16384) + q_s_row_off
                            if _cutlass.const_expr(self.q_slices >= 2):
                                q_s1_addr = q_s1_base + _cutlass.Uint32(kk * 16384) + q_s_row_off
                            d_cur = _cutlass.Int32(kk * 64) + q_col_in
                            if q_row_ok & (d_cur < d_i32):
                                q_g_addr = q_m_base + (q_g_row_base + _cutlass.Int64(d_cur)) * q_elem_bytes
                                if _cutlass.const_expr(self.q_slices == 1):
                                    _ldg128_nc_sts128(q_g_addr, q_s0_addr)
                                elif _cutlass.const_expr(self.q_dtype_kind == 0):
                                    _ldg256_f32_split_bf16_sts128(
                                        q_g_addr, q_g_addr + _cutlass.Int64(16), q_s0_addr, q_s1_addr
                                    )
                                else:
                                    _ldg128_f16_split_bf16_sts128(q_g_addr, q_s0_addr, q_s1_addr)
                            else:
                                _sts128_zero(q_s0_addr)
                                if _cutlass.const_expr(self.q_slices >= 2):
                                    _sts128_zero(q_s1_addr)
                    _cute.arch.fence_view_async_shared()
            _cute.arch.sync_threads()

            tiled_mma_zero.set(_tcgen05.Field.ACCUMULATE, False)
            tiled_mma_acc.set(_tcgen05.Field.ACCUMULATE, True)
            acc_shape_staged = _cute.append(
                tiled_mma_zero.partition_shape_C((self.bm_tile, self.bn_tile)), self.num_s_stages
            )
            tCt_acc_staged = _cute.make_tensor(tmem_base, tiled_mma_zero.make_fragment_C(acc_shape_staged).layout)

            # ---- Main 3/4-Warpgroup Pipelined Loop ----
            if (any_q_valid != _cutlass.Int32(0)) & (n_p_tiles > _cutlass.Int32(0)):
                if warp_idx >= _cutlass.Int32(self.mma_warp_id):
                    if _cutlass.const_expr(self.use_reg_reconfig and _REG_DEC is not None):
                        _REG_DEC(self.reg_wg_mma)
                    # Dedicated tcgen05 MMA issuer warp
                    if warp_idx == _cutlass.Int32(self.mma_warp_id):
                        kd_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.num_k_stages)
                        s_prod = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.num_s_stages)

                        tCrK0 = tiled_mma_zero.make_fragment_A(sK0)
                        if _cutlass.const_expr(self.k_slices >= 2):
                            tCrK1 = tiled_mma_zero.make_fragment_A(sK1)
                        tCrQ0 = tiled_mma_zero.make_fragment_B(sQ0)
                        if _cutlass.const_expr(self.q_slices >= 2):
                            tCrQ1 = tiled_mma_zero.make_fragment_B(sQ1)
                        num_k_blocks = _cute.size(tCrK0, mode=[2])

                        st_idx = _cutlass.Int32(0)
                        st_phase = _cutlass.Int32(0)
                        for _pt in _cutlass.range(0, n_p_tiles):
                            pipe_s.producer_acquire(s_prod)
                            tCt_s = tCt_acc_staged[None, None, None, s_prod.index]

                            for kk in _cutlass.range_constexpr(self.num_k_slices):
                                _mw_topk_k_full(
                                    k_full_u32 + _cutlass.Uint32(st_idx * _cutlass.Int32(8)), _cutlass.Uint32(st_phase)
                                )
                                pipe_k_done.producer_acquire(kd_prod)

                                tCrK0_s = tCrK0[None, None, None, st_idx]
                                tCrQ0_s = tCrQ0[None, None, None, kk]
                                if _cutlass.const_expr(kk == 0):
                                    _cute.gemm(
                                        tiled_mma_zero, tCt_s, tCrK0_s[None, None, 0], tCrQ0_s[None, None, 0], tCt_s
                                    )
                                    for ki in _cutlass.range_constexpr(1, num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_acc,
                                            tCt_s,
                                            tCrK0_s[None, None, ki],
                                            tCrQ0_s[None, None, ki],
                                            tCt_s,
                                        )
                                else:
                                    for ki in _cutlass.range_constexpr(num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_acc,
                                            tCt_s,
                                            tCrK0_s[None, None, ki],
                                            tCrQ0_s[None, None, ki],
                                            tCt_s,
                                        )

                                if _cutlass.const_expr(self.k_slices >= 2):
                                    tCrK1_s = tCrK1[None, None, None, st_idx]
                                    for ki in _cutlass.range_constexpr(num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_acc,
                                            tCt_s,
                                            tCrK1_s[None, None, ki],
                                            tCrQ0_s[None, None, ki],
                                            tCt_s,
                                        )
                                if _cutlass.const_expr(self.q_slices >= 2):
                                    tCrQ1_s = tCrQ1[None, None, None, kk]
                                    for ki in _cutlass.range_constexpr(num_k_blocks):
                                        _cute.gemm(
                                            tiled_mma_acc,
                                            tCt_s,
                                            tCrK0_s[None, None, ki],
                                            tCrQ1_s[None, None, ki],
                                            tCt_s,
                                        )

                                pipe_k_done.producer_commit(kd_prod)
                                kd_prod.advance()
                                st_idx = st_idx + _cutlass.Int32(1)
                                if st_idx == _cutlass.Int32(self.num_k_stages):
                                    st_idx = _cutlass.Int32(0)
                                    st_phase = st_phase ^ _cutlass.Int32(1)

                            pipe_s.producer_commit(s_prod)
                            s_prod.advance()

                elif warp_idx >= _cutlass.Int32(4):
                    # Async K loader + BF16 Ozaki splitter (128 threads for bf16/fp16, 256 threads for fp32/mixed)
                    t1 = tidx - _cutlass.Int32(128)
                    k_r_loc = t1 >> _cutlass.Int32(3)  # 0..15 (128t) or 0..31 (256t)
                    k_c8 = t1 & _cutlass.Int32(7)  # 0..7
                    k_c8_u32 = _cutlass.Uint32(k_c8)
                    k_col_in = k_c8 << _cutlass.Int32(3)
                    k_s0_base = _cutlass.Uint32(sK0.iterator.toint())
                    if _cutlass.const_expr(self.k_slices >= 2):
                        k_s1_base = _cutlass.Uint32(sK1.iterator.toint())
                    k_m_base = _cutlass.Int64(mK.iterator.toint())
                    k_bz_off = _cutlass.Int64(bz) * _cutlass.Int64(self.num_blocks)
                    k_d_i64 = _cutlass.Int64(self.head_dim)
                    k_elem_bytes = _cutlass.Int64(4 if self.k_dtype_kind == 0 else 2)
                    k_row_g_bytes = k_d_i64 * k_elem_bytes
                    k_stride_g_bytes = _cutlass.Int64(self.k_row_stride_rows) * k_row_g_bytes
                    k_stride_s_bytes = _cutlass.Uint32(self.k_row_stride_rows * 128)
                    k_sw_base = _cutlass.Uint32(k_r_loc) & _cutlass.Uint32(7)
                    k_s_row0_off = _cutlass.Uint32(k_r_loc) * _cutlass.Uint32(128) + (
                        k_c8_u32 ^ k_sw_base
                    ) * _cutlass.Uint32(16)

                    kd_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_k_stages)
                    k_step = _cutlass.Int32(0)
                    st_idx_l = _cutlass.Int32(0)

                    for pt in _cutlass.range(0, n_p_tiles):
                        p_base = pt << _cutlass.Int32(7)
                        full_p_tile = (p_base + _cutlass.Int32(128)) <= p_i32
                        for kk in _cutlass.range_constexpr(self.num_k_slices):
                            if k_step >= _cutlass.Int32(self.num_k_stages):
                                pipe_k_done.consumer_wait(kd_cons)
                                pipe_k_done.consumer_release(kd_cons)
                                kd_cons.advance()

                            st_off_u32 = _cutlass.Uint32(st_idx_l * _cutlass.Int32(16384))
                            d_cur = _cutlass.Int32(kk * 64) + k_col_in
                            d_ok = d_cur < d_i32

                            if _cutlass.const_expr((self.k_slices == 1) or (self.k_dtype_kind == 0)):
                                if full_p_tile & d_ok:
                                    # Software-pipelined 4-row batched fast path: issues all 4 rows' loads
                                    # up front with zero per-row branches and identical SWIZZLE_128B phase!
                                    g_base_r0 = (
                                        k_m_base
                                        + (
                                            (k_bz_off + _cutlass.Int64(p_base + k_r_loc)) * k_d_i64
                                            + _cutlass.Int64(d_cur)
                                        )
                                        * k_elem_bytes
                                    )
                                    s0_r0 = k_s0_base + st_off_u32 + k_s_row0_off
                                    if _cutlass.const_expr(self.k_slices == 1):
                                        # 128 threads -> 8 rows = 2 batches of 4 rows (stride 16 rows = 2048B)
                                        _ldg_4x128_nc_sts128(g_base_r0, k_stride_g_bytes, s0_r0, k_stride_s_bytes)
                                        _ldg_4x128_nc_sts128(
                                            g_base_r0 + _cutlass.Int64(64) * k_row_g_bytes,
                                            k_stride_g_bytes,
                                            s0_r0 + _cutlass.Uint32(8192),
                                            k_stride_s_bytes,
                                        )
                                    else:
                                        # 256 threads -> 4 rows in 1 software-pipelined PTX batch (32-row stride = 4 KiB)
                                        s1_r0 = k_s1_base + st_off_u32 + k_s_row0_off
                                        _ldg_4x256_f32_split_bf16_sts128(
                                            g_base_r0, k_stride_g_bytes, s0_r0, s1_r0, k_stride_s_bytes
                                        )
                                else:
                                    for k_rb in _cutlass.range_constexpr(self.k_rows_per_thr):
                                        j_loc = _cutlass.Int32(k_rb * self.k_row_stride_rows) + k_r_loc
                                        p_g = p_base + j_loc
                                        k_sw = _cutlass.Uint32(j_loc) & _cutlass.Uint32(7)
                                        k_s_off = (
                                            st_off_u32
                                            + _cutlass.Uint32(j_loc) * _cutlass.Uint32(128)
                                            + (k_c8_u32 ^ k_sw) * _cutlass.Uint32(16)
                                        )
                                        k_s0_addr = k_s0_base + k_s_off
                                        if _cutlass.const_expr(self.k_slices >= 2):
                                            k_s1_addr = k_s1_base + k_s_off
                                        if (p_g < p_i32) & d_ok:
                                            k_g_addr = (
                                                k_m_base
                                                + ((k_bz_off + _cutlass.Int64(p_g)) * k_d_i64 + _cutlass.Int64(d_cur))
                                                * k_elem_bytes
                                            )
                                            if _cutlass.const_expr(self.k_slices == 1):
                                                _ldg128_nc_sts128(k_g_addr, k_s0_addr)
                                            else:
                                                _ldg256_f32_split_bf16_sts128(
                                                    k_g_addr, k_g_addr + _cutlass.Int64(16), k_s0_addr, k_s1_addr
                                                )
                                        else:
                                            _sts128_zero(k_s0_addr)
                                            if _cutlass.const_expr(self.k_slices >= 2):
                                                _sts128_zero(k_s1_addr)
                            else:
                                for k_rb in _cutlass.range_constexpr(self.k_rows_per_thr):
                                    j_loc = _cutlass.Int32(k_rb * self.k_row_stride_rows) + k_r_loc
                                    p_g = p_base + j_loc
                                    k_sw = _cutlass.Uint32(j_loc) & _cutlass.Uint32(7)
                                    k_s_off = (
                                        st_off_u32
                                        + _cutlass.Uint32(j_loc) * _cutlass.Uint32(128)
                                        + (k_c8_u32 ^ k_sw) * _cutlass.Uint32(16)
                                    )
                                    k_s0_addr = k_s0_base + k_s_off
                                    k_s1_addr = k_s1_base + k_s_off
                                    if (p_g < p_i32) & d_ok:
                                        k_g_addr = (
                                            k_m_base
                                            + ((k_bz_off + _cutlass.Int64(p_g)) * k_d_i64 + _cutlass.Int64(d_cur))
                                            * k_elem_bytes
                                        )
                                        _ldg128_f16_split_bf16_sts128(k_g_addr, k_s0_addr, k_s1_addr)
                                    else:
                                        _sts128_zero(k_s0_addr)
                                        _sts128_zero(k_s1_addr)

                            _cute.arch.fence_view_async_shared()
                            _mbar_arrive_local_release_cta(k_full_u32 + _cutlass.Uint32(st_idx_l * _cutlass.Int32(8)))
                            k_step = k_step + _cutlass.Int32(1)
                            st_idx_l = st_idx_l + _cutlass.Int32(1)
                            if st_idx_l == _cutlass.Int32(self.num_k_stages):
                                st_idx_l = _cutlass.Int32(0)

                else:
                    # WG0 (warps 0..3, 128 threads): In-register ReLU + H-sum + coalesced cs uint4 ScoreKeys store
                    if _cutlass.const_expr(self.use_reg_reconfig and _REG_INC is not None):
                        _REG_INC(self.reg_wg_epilogue)
                    s_cons = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_s_stages)

                    tCt_sample_2d = tCt_acc_staged[None, None, None, 0][(None, None), 0, 0]
                    tCt_sub64 = _cute.local_tile(tCt_sample_2d, (self.bm_tile, 64), (0, 0))
                    copy_atom_t2r = _cute.make_copy_atom(
                        _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x32, pack=_tcgen05.Pack.NONE),
                        _cutlass.Float32,
                    )
                    tiled_t2r = _tcgen05.make_tmem_copy(copy_atom_t2r, tCt_sub64)
                    thr_t2r = tiled_t2r.get_slice(tidx)

                    c_sub64 = _cute.make_identity_tensor((self.bm_tile, 64))
                    tDc = thr_t2r.partition_D(c_sub64)
                    row_loc = tDc[0][0]  # 0..127 = block offset j in tile
                    tDr = _cute.make_rmem_tensor(tDc.shape, _cutlass.Float32)

                    sOut_base = _cutlass.Uint32(sOut.iterator.toint())
                    mScore_base = _cutlass.Int64(mScoreKeys.iterator.toint())
                    bz_q_off = _cutlass.Int64(bz) * _cutlass.Int64(self.q_len)
                    p_i64 = _cutlass.Int64(self.num_blocks)
                    scale_f32 = _cutlass.Float32(self.scale_f)
                    zero_f32 = _cutlass.Float32(0.0)

                    fl_q_step = tidx >> _cutlass.Int32(5)  # 0..3
                    fl_c4 = tidx & _cutlass.Int32(31)  # 0..31 -> col = fl_c4 * 4
                    out_buf = _cutlass.Int32(0)

                    for pt in _cutlass.range(0, n_p_tiles):
                        p_base = pt << _cutlass.Int32(7)
                        p_g_r = p_base + row_loc
                        blk_ok = _cutlass.Int32(0)
                        blk_end = _cutlass.Int32(0x7FFFFFFF)
                        blk_seg = _cutlass.Int32(-1)
                        if p_g_r < p_i32:
                            if mComplete[bz, p_g_r] != _cutlass.Int32(0):
                                blk_ok = _cutlass.Int32(1)
                            blk_end = mBlockEnd[bz, p_g_r]
                            if _cutlass.const_expr(self.has_segments):
                                blk_seg = mBlockSeg[bz, p_g_r]

                        pipe_s.consumer_wait(s_cons)
                        tCt_s_2d = tCt_acc_staged[None, None, None, s_cons.index][(None, None), 0, 0]

                        for half_idx in _cutlass.range_constexpr(2):
                            tDt_h = thr_t2r.partition_S(_cute.local_tile(tCt_s_2d, (self.bm_tile, 64), (0, half_idx)))
                            _cute.copy(tiled_t2r, tDt_h, tDr)
                            _cute.arch.fence_view_async_tmem_load()
                            if _cutlass.const_expr(half_idx == 1):
                                pipe_s.consumer_release(s_cons)
                                s_cons.advance()

                            for c_idx in _cutlass.range_constexpr(self.n_flush_chunks):
                                sOut_cur = sOut_base
                                if _cutlass.const_expr(self.num_out_bufs == 2):
                                    sOut_cur = sOut_base + _cutlass.Uint32(out_buf) * _cutlass.Uint32(self.out_buf_bytes)
                                q_chunk_off = half_idx * self.bq_half + c_idx * self.q_flush
                                for qi_sub in _cutlass.range_constexpr(self.q_flush):
                                    qi = _cutlass.Int32(q_chunk_off + qi_sub)
                                    q_g = q_base + qi
                                    acc_v = zero_f32
                                    base_c = (c_idx * self.q_flush + qi_sub) * self.h_stride
                                    for h_i in _cutlass.range_constexpr(self.num_heads):
                                        v_h = tDr[base_c + h_i]
                                        if v_h > zero_f32:
                                            acc_v = acc_v + v_h
                                    sf_v = acc_v * scale_f32

                                    open_ok = _cutlass.Int32(0)
                                    if (blk_ok != _cutlass.Int32(0)) & (q_g < ql_i32):
                                        if (sQMeta[1, qi] != _cutlass.Int32(0)) & (blk_end <= sQMeta[0, qi]):
                                            if _cutlass.const_expr(self.has_segments):
                                                q_sg = sQMeta[2, qi]
                                                if (q_sg >= _cutlass.Int32(0)) & (blk_seg == q_sg):
                                                    open_ok = _cutlass.Int32(1)
                                            else:
                                                open_ok = _cutlass.Int32(1)
                                    ukey = _encode_score_key_u32(sf_v, open_ok)
                                    _st_shared_u32(
                                        sOut_cur + _cutlass.Uint32((qi_sub * 128) * 4) + _cutlass.Uint32(row_loc * 4),
                                        ukey,
                                    )

                                wg0_bar.arrive_and_wait()
                                if _cutlass.const_expr(self.p_vec4):
                                    p_g_v = p_base + (fl_c4 << _cutlass.Int32(2))
                                    if p_g_v < p_i32:
                                        for qb_s in _cutlass.range_constexpr(self.q_flush // 4):
                                            qi_sub_f = _cutlass.Int32(qb_s * 4) + fl_q_step
                                            q_g_f = q_base + _cutlass.Int32(q_chunk_off) + qi_sub_f
                                            if q_g_f < ql_i32:
                                                s_f_addr = (
                                                    sOut_cur
                                                    + _cutlass.Uint32(qi_sub_f * _cutlass.Int32(512))
                                                    + _cutlass.Uint32(fl_c4 << _cutlass.Int32(4))
                                                )
                                                g_f_addr = mScore_base + (
                                                    (bz_q_off + _cutlass.Int64(q_g_f)) * p_i64 + _cutlass.Int64(p_g_v)
                                                ) * _cutlass.Int64(4)
                                                _lds128_stg128_cs(s_f_addr, g_f_addr)
                                else:
                                    p_g_s = p_base + tidx
                                    if p_g_s < p_i32:
                                        for qi_sub_f in _cutlass.range_constexpr(self.q_flush):
                                            q_g_f = q_base + _cutlass.Int32(q_chunk_off + qi_sub_f)
                                            if q_g_f < ql_i32:
                                                val_u = _ld_shared_u32(
                                                    sOut_cur
                                                    + _cutlass.Uint32(qi_sub_f * 512)
                                                    + _cutlass.Uint32(tidx * 4)
                                                )
                                                g_s_addr = mScore_base + (
                                                    (bz_q_off + _cutlass.Int64(q_g_f)) * p_i64 + _cutlass.Int64(p_g_s)
                                                ) * _cutlass.Int64(4)
                                                _st_global_u32(g_s_addr, val_u)
                                if _cutlass.const_expr(self.num_out_bufs == 2):
                                    out_buf = out_buf ^ _cutlass.Int32(1)
                                else:
                                    wg0_bar.arrive_and_wait()

            _cute.arch.sync_threads()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_base)

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mQ: _cute.Tensor,
            mK: _cute.Tensor,
            mComplete: _cute.Tensor,
            mBlockEnd: _cute.Tensor,
            mQIdx: _cute.Tensor,
            mQValid: _cute.Tensor,
            mBlockSeg: _cute.Tensor,
            mQSeg: _cute.Tensor,
            mScoreKeys: _cute.Tensor,
            mQActiveEnd: _cute.Tensor,
        ):
            tiled_mma_zero = _make_mma_op_f16_bf16(
                self.elem_dtype,
                (self.bm_tile, self.bn_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )
            tiled_mma_acc = _make_mma_op_f16_bf16(
                self.elem_dtype,
                (self.bm_tile, self.bn_tile),
                self.cta_group,
                _tcgen05.OperandSource.SMEM,
                _MAJOR_MODE.K,
                _MAJOR_MODE.K,
            )

            mma_tiler_mnk = (self.bm_tile, self.bn_tile, self.bk)
            sK_layout = _sm100_utils.make_smem_layout_a(
                tiled_mma_zero, mma_tiler_mnk, self.elem_dtype, self.num_k_stages
            )
            sQ_layout = _sm100_utils.make_smem_layout_b(
                tiled_mma_zero, mma_tiler_mnk, self.elem_dtype, self.num_k_slices
            )

            self.kernel(
                tiled_mma_zero,
                tiled_mma_acc,
                mQ,
                mK,
                mComplete,
                mBlockEnd,
                mQIdx,
                mQValid,
                mBlockSeg,
                mQSeg,
                mScoreKeys,
                mQActiveEnd,
                sK_layout,
                sQ_layout,
            ).launch(
                grid=(self.num_qt, self.batch, 1),
                block=(self.num_threads, 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

else:  # pragma: no cover
    CuteQsaTopkScoreKernel = None


def get_cute_qsa_topk_score_ffi(
    *,
    batch,
    q_len,
    num_heads,
    head_dim,
    num_blocks,
    sm_scale,
    has_segments,
    q_dtype,
    k_dtype,
):
    """Build a cached CuTe SM100 FFI callable for QSA block top-k Stage-1 scoring.

    The returned callable accepts:
    ``(QRoped, BlockKeys, Complete, BlockEnd, QIdx, QValid, BlockSeg, QSeg)
    -> (ScoreKeys, QActiveEnd)``.
    """
    _require_cutlass_sm100()
    b = int(batch)
    ql = int(q_len)
    h = int(num_heads)
    d = int(head_dim)
    p = int(num_blocks)
    has_seg = bool(has_segments)
    qk = _dtype_kind(q_dtype)
    kk = _dtype_kind(k_dtype)

    bseg_shape = (b, p) if has_seg else (1, 1)
    qseg_shape = (b, ql) if has_seg else (1, 1)

    kernel = CuteQsaTopkScoreKernel(
        batch=b,
        q_len=ql,
        num_heads=h,
        head_dim=d,
        num_blocks=p,
        sm_scale=float(sm_scale),
        has_segments=has_seg,
        q_dtype_kind=qk,
        k_dtype_kind=kk,
    )
    tag = f"score_v3_b{b}_q{ql}_h{h}_d{d}_p{p}_sg{int(has_seg)}_qk{qk}_kk{kk}_s{round(float(sm_scale), 8)}"
    return _build_cute_topk_ffi_call(
        kernel,
        in_specs=(
            jax.ShapeDtypeStruct((b, ql, h, d), jnp.dtype(q_dtype)),
            jax.ShapeDtypeStruct((b, p, d), jnp.dtype(k_dtype)),
            jax.ShapeDtypeStruct((b, p), jnp.int32),
            jax.ShapeDtypeStruct((b, p), jnp.int32),
            jax.ShapeDtypeStruct((b, ql), jnp.int32),
            jax.ShapeDtypeStruct((b, ql), jnp.int32),
            jax.ShapeDtypeStruct(bseg_shape, jnp.int32),
            jax.ShapeDtypeStruct(qseg_shape, jnp.int32),
        ),
        out_specs=(
            jax.ShapeDtypeStruct((b, ql, p), jnp.int32),
            jax.ShapeDtypeStruct((b, ql), jnp.int32),
        ),
        tag=tag,
    )
