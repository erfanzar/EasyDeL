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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL exact IEEE-FP32 register-resident QSA top-k backward.

Implements :class:`CuteQsaTopkBwdKernel` for ``1 <= H <= 4`` and ``D in (128, 256)``
(covering both Qwen4-MoE ``H=4, D=256`` and Qwen4-Exp ``H=4, D=128`` in ``float32``,
``bfloat16``, and ``float16``):

Key Blackwell SM100 design:
1. **Zero SMEM traffic in the hot K-loop:** Keeps ``Q_reg[H, D/32]``,
   ``dQ_reg[H, D/32]``, and ``K_reg[D/32]`` 100% register-resident (only
   4 floats/lane for ``D=128``, 8 floats/lane for ``D=256``), completely
   eliminating MIO/SMEM pipe traffic during the ``K`` loop (only ``sIdx`` and
   ``sDS`` are read).
2. **128-bit ``red.relaxed.gpu.global.add.v4.f32`` & 128-bit coalesced ``BlockKeys``
   loads:** Each lane maps to 4 contiguous elements ``v*128 + lane*4 + 0..3``
   (4 full 128B L2 cache lines per warp, 4x fewer global load and L2 atomic
   instructions vs scalar per-dim loops).
3. **Batch-interleaved LPT grid + cyclic ``kt`` phase anti-contention:**
   Launches ``(batch, q_len)`` in reversed causal order (heaviest queries first,
   simultaneously interleaving ``b=0`` and ``b=1`` across SMs for 2x lower L2
   atomic contention on ``mb=2``) and starts each CTA at ``(row * 37) % n_tiles``
   to break lockstep ascending-index collisions on ``dBlockKeys``.
4. **Warp-uniform per-head ReLU predication + single-sync epilogue:** Skips
   inactive heads with zero warp divergence, trims trailing ``-1`` padding via
   exact ``last_k``, and flushes ``dQRoped`` via 1-sync 4-warp SMEM reduction
   with 128-bit/64-bit coalesced stores.

Note:
    Intentionally omits ``from __future__ import annotations`` so CuTe DSL
    ``@cute.jit`` and ``@cute.kernel`` inspect live type objects at decoration
    and compilation time.
"""

import jax
import jax.numpy as jnp

from ._sm100_common import (
    _HAS_CUTLASS_SM100,
    _build_cute_topk_ffi_call,
    _cu_utils,
    _cuda_drv,
    _cute,
    _cutlass,
    _dtype_kind,
    _require_cutlass_sm100,
)

if _HAS_CUTLASS_SM100:
    from ._sm100_common import (
        _SHFL_BFLY_F32_1,
        _SHFL_BFLY_F32_2,
        _SHFL_BFLY_F32_4,
        _SHFL_BFLY_F32_8,
        _SHFL_BFLY_F32_16,
        _SHFL_BFLY_I32_1,
        _SHFL_BFLY_I32_2,
        _SHFL_BFLY_I32_4,
        _SHFL_BFLY_I32_8,
        _SHFL_BFLY_I32_16,
        _lds128_sum4_cvt_bf16_stg64,
        _lds128_sum4_cvt_f16_stg64,
        _lds128_sum4_stg_f32,
        _red_global_add_v4_f32,
        _st_shared_v4_f32,
    )

    class CuteQsaTopkBwdKernel:
        """128-thread exact IEEE-FP32 register-resident QSA block top-k backward kernel for SM100."""

        def __init__(
            self,
            *,
            batch,
            q_len,
            num_heads,
            head_dim,
            num_blocks,
            k_pick,
            sm_scale,
            q_dtype_kind,
            k_dtype_kind,
        ):
            self.batch = int(batch)
            self.q_len = int(q_len)
            self.rows = self.batch * self.q_len
            self.num_heads = int(num_heads)
            self.head_dim = int(head_dim)
            self.num_blocks = int(num_blocks)
            self.k_pick = int(k_pick)
            self.scale_f = float(sm_scale)
            self.q_dtype_kind = int(q_dtype_kind)  # 0=f32, 1=bf16, 2=f16
            self.k_dtype_kind = int(k_dtype_kind)

            if self.num_heads < 1 or self.num_heads > 4:
                raise ValueError(f"CuteQsaTopkBwdKernel supports 1 <= H <= 4, got {self.num_heads}.")
            if self.head_dim not in (128, 256):
                raise ValueError(f"CuteQsaTopkBwdKernel requires D in (128, 256), got {self.head_dim}.")
            if self.num_blocks <= 0 or self.k_pick <= 0 or self.k_pick > 1024:
                raise ValueError(
                    f"CuteQsaTopkBwdKernel requires P > 0 and 0 < K <= 1024, got P={self.num_blocks}, K={self.k_pick}."
                )

            self.bk = 4  # 4 warps = 128 threads
            self.num_threads = 128
            self.r_v4 = self.head_dim // 128  # 1 (D=128) or 2 (D=256)
            self.n_v4_row = self.head_dim // 4  # 32 (D=128) or 64 (D=256)
            self.k_tiles_max = (self.k_pick + self.bk - 1) // self.bk
            self.k_pad = self.k_tiles_max * self.bk
            self.k_load_iters = (self.k_pad + self.num_threads - 1) // self.num_threads
            self.sdq_rows = self.num_heads * self.bk
            self.epi_v4_total = self.num_heads * self.n_v4_row
            self.epi_iters = (self.epi_v4_total + self.num_threads - 1) // self.num_threads
            self.q_row_bytes = self.head_dim * (4 if self.q_dtype_kind == 0 else 2)
            self.use_2d_grid = (self.batch <= 65535) and (self.q_len <= 65535)

        @_cute.kernel
        def kernel(
            self,
            mQRoped: _cute.Tensor,
            mBlockKeys: _cute.Tensor,
            mPickedIdx: _cute.Tensor,
            mDScores: _cute.Tensor,
            mDBlockKeys: _cute.Tensor,
            mDQRoped: _cute.Tensor,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, bidy, _ = _cute.arch.block_idx()

            ql_i32 = _cutlass.Int32(self.q_len)
            if _cutlass.const_expr(self.use_2d_grid):
                # Batch-interleaved LPT grid: b varies fastest so b=0 and b=1 run concurrently on SMs.
                b = bidx
                q_i = _cutlass.Int32(self.q_len - 1) - bidy
            else:
                q_rev = bidx // _cutlass.Int32(self.batch)
                b = bidx - q_rev * _cutlass.Int32(self.batch)
                q_i = _cutlass.Int32(self.q_len - 1) - q_rev
            row = b * ql_i32 + q_i

            warp_id = tidx >> _cutlass.Int32(5)
            lane_id = tidx & _cutlass.Int32(31)
            p_i32 = _cutlass.Int32(self.num_blocks)
            k_i32 = _cutlass.Int32(self.k_pick)
            scale_f32 = _cutlass.Float32(self.scale_f)
            zero_f32 = _cutlass.Float32(0.0)

            smem = _cu_utils.SmemAllocator()
            sdQ = smem.allocate_tensor(
                _cutlass.Float32, _cute.make_layout((self.sdq_rows * self.head_dim,)), byte_alignment=1024
            )
            sIdx = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((self.k_pad,)), byte_alignment=16)
            sDS = smem.allocate_tensor(_cutlass.Float32, _cute.make_layout((self.k_pad,)), byte_alignment=16)
            sWarpMax = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((4,)), byte_alignment=16)

            sdQ_base = _cutlass.Uint32(sdQ.iterator.toint())
            mDK_base = _cutlass.Int64(mDBlockKeys.iterator.toint())
            mDQ_base = _cutlass.Int64(mDQRoped.iterator.toint())

            d_bytes_f32 = _cutlass.Uint32(self.head_dim * 4)
            dq_row_base_i64 = mDQ_base + _cutlass.Int64(row) * _cutlass.Int64(self.num_heads * self.q_row_bytes)
            dk_batch_base_i64 = mDK_base + _cutlass.Int64(b) * _cutlass.Int64(self.num_blocks) * _cutlass.Int64(
                self.head_dim * 4
            )

            # ---- Prologue 1: Load Q[row, 0..H-1, :] directly into registers & zero dQ_reg ----
            Q_reg = _cute.make_rmem_tensor((self.num_heads, self.r_v4 * 4), _cutlass.Float32)
            dQ_reg = _cute.make_rmem_tensor((self.num_heads, self.r_v4 * 4), _cutlass.Float32)
            K_reg = _cute.make_rmem_tensor((self.r_v4 * 4,), _cutlass.Float32)

            lane_d4 = lane_id << _cutlass.Int32(2)
            for h_i in _cutlass.range_constexpr(self.num_heads):
                h_idx = _cutlass.Int32(h_i)
                for v_i in _cutlass.range_constexpr(self.r_v4):
                    d_base = _cutlass.Int32(v_i * 128) + lane_d4
                    for c_i in _cutlass.range_constexpr(4):
                        Q_reg[h_i, v_i * 4 + c_i] = _cutlass.Float32(mQRoped[row, h_idx, d_base + _cutlass.Int32(c_i)])
                        dQ_reg[h_i, v_i * 4 + c_i] = zero_f32

            # ---- Prologue 2: Load PickedIdx & dScores into SMEM + compute active tile count ----
            my_last_k = _cutlass.Int32(0)
            for st in _cutlass.range_constexpr(self.k_load_iters):
                k_slot = _cutlass.Int32(st * self.num_threads) + tidx
                if k_slot < _cutlass.Int32(self.k_pad):
                    if k_slot < k_i32:
                        p_id = mPickedIdx[row, k_slot]
                        ds_v = mDScores[row, k_slot]
                        if (p_id >= _cutlass.Int32(0)) & (p_id < p_i32) & (ds_v != zero_f32):
                            sIdx[k_slot] = p_id
                            sDS[k_slot] = ds_v * scale_f32
                            cand_k = k_slot + _cutlass.Int32(1)
                            if cand_k > my_last_k:
                                my_last_k = cand_k
                        else:
                            sIdx[k_slot] = _cutlass.Int32(-1)
                            sDS[k_slot] = zero_f32
                    else:
                        sIdx[k_slot] = _cutlass.Int32(-1)
                        sDS[k_slot] = zero_f32

            v_k = _SHFL_BFLY_I32_16(my_last_k)
            if v_k > my_last_k:
                my_last_k = v_k
            v_k = _SHFL_BFLY_I32_8(my_last_k)
            if v_k > my_last_k:
                my_last_k = v_k
            v_k = _SHFL_BFLY_I32_4(my_last_k)
            if v_k > my_last_k:
                my_last_k = v_k
            v_k = _SHFL_BFLY_I32_2(my_last_k)
            if v_k > my_last_k:
                my_last_k = v_k
            v_k = _SHFL_BFLY_I32_1(my_last_k)
            if v_k > my_last_k:
                my_last_k = v_k
            if lane_id == _cutlass.Int32(0):
                sWarpMax[warp_id] = my_last_k
            _cute.arch.sync_threads()

            last_k = sWarpMax[0]
            for w_i in _cutlass.range_constexpr(1, 4):
                wm = sWarpMax[w_i]
                if wm > last_k:
                    last_k = wm
            n_tiles = (last_k + _cutlass.Int32(3)) >> _cutlass.Int32(2)

            # ---- Zero-SMEM, Zero-Barrier Hot K-Loop with Cyclic Phase Anti-Contention ----
            if n_tiles > _cutlass.Int32(0):
                phase_off = (row * _cutlass.Int32(37)) % n_tiles
                lane_f4_g_dk = _cutlass.Int64(lane_id) << _cutlass.Int64(4)
                dk_row_bytes_i64 = _cutlass.Int64(self.head_dim * 4)

                for step in _cutlass.range(0, n_tiles):
                    kt = phase_off + step
                    if kt >= n_tiles:
                        kt = kt - n_tiles
                    k_slot = (kt << _cutlass.Int32(2)) + warp_id
                    p_id = sIdx[k_slot]
                    if p_id >= _cutlass.Int32(0):
                        ds_v = sDS[k_slot]

                        # 1. Vectorized GMEM -> register load of BlockKeys[b, p_id, :] (zero SMEM!).
                        for v_i in _cutlass.range_constexpr(self.r_v4):
                            d_base = _cutlass.Int32(v_i * 128) + lane_d4
                            for c_i in _cutlass.range_constexpr(4):
                                K_reg[v_i * 4 + c_i] = _cutlass.Float32(
                                    mBlockKeys[b, p_id, d_base + _cutlass.Int32(c_i)]
                                )

                        # 2. Pure-register exact IEEE-FP32 dot products against Q_reg[0..H-1].
                        s0 = zero_f32
                        s1 = zero_f32
                        s2 = zero_f32
                        s3 = zero_f32
                        for r_i in _cutlass.range_constexpr(self.r_v4 * 4):
                            kv = K_reg[r_i]
                            s0 = s0 + kv * Q_reg[0, r_i]
                            if _cutlass.const_expr(self.num_heads >= 2):
                                s1 = s1 + kv * Q_reg[1, r_i]
                            if _cutlass.const_expr(self.num_heads >= 3):
                                s2 = s2 + kv * Q_reg[2, r_i]
                            if _cutlass.const_expr(self.num_heads >= 4):
                                s3 = s3 + kv * Q_reg[3, r_i]

                        # Interleaved 5-step warp butterfly reductions across all H heads (4x ILP).
                        s0 = s0 + _SHFL_BFLY_F32_16(s0)
                        if _cutlass.const_expr(self.num_heads >= 2):
                            s1 = s1 + _SHFL_BFLY_F32_16(s1)
                        if _cutlass.const_expr(self.num_heads >= 3):
                            s2 = s2 + _SHFL_BFLY_F32_16(s2)
                        if _cutlass.const_expr(self.num_heads >= 4):
                            s3 = s3 + _SHFL_BFLY_F32_16(s3)

                        s0 = s0 + _SHFL_BFLY_F32_8(s0)
                        if _cutlass.const_expr(self.num_heads >= 2):
                            s1 = s1 + _SHFL_BFLY_F32_8(s1)
                        if _cutlass.const_expr(self.num_heads >= 3):
                            s2 = s2 + _SHFL_BFLY_F32_8(s2)
                        if _cutlass.const_expr(self.num_heads >= 4):
                            s3 = s3 + _SHFL_BFLY_F32_8(s3)

                        s0 = s0 + _SHFL_BFLY_F32_4(s0)
                        if _cutlass.const_expr(self.num_heads >= 2):
                            s1 = s1 + _SHFL_BFLY_F32_4(s1)
                        if _cutlass.const_expr(self.num_heads >= 3):
                            s2 = s2 + _SHFL_BFLY_F32_4(s2)
                        if _cutlass.const_expr(self.num_heads >= 4):
                            s3 = s3 + _SHFL_BFLY_F32_4(s3)

                        s0 = s0 + _SHFL_BFLY_F32_2(s0)
                        if _cutlass.const_expr(self.num_heads >= 2):
                            s1 = s1 + _SHFL_BFLY_F32_2(s1)
                        if _cutlass.const_expr(self.num_heads >= 3):
                            s2 = s2 + _SHFL_BFLY_F32_2(s2)
                        if _cutlass.const_expr(self.num_heads >= 4):
                            s3 = s3 + _SHFL_BFLY_F32_2(s3)

                        s0 = s0 + _SHFL_BFLY_F32_1(s0)
                        if _cutlass.const_expr(self.num_heads >= 2):
                            s1 = s1 + _SHFL_BFLY_F32_1(s1)
                        if _cutlass.const_expr(self.num_heads >= 3):
                            s2 = s2 + _SHFL_BFLY_F32_1(s2)
                        if _cutlass.const_expr(self.num_heads >= 4):
                            s3 = s3 + _SHFL_BFLY_F32_1(s3)

                        mask = _cutlass.Int32(0)
                        if s0 > zero_f32:
                            mask = mask | _cutlass.Int32(1)
                        if _cutlass.const_expr(self.num_heads >= 2):
                            if s1 > zero_f32:
                                mask = mask | _cutlass.Int32(2)
                        if _cutlass.const_expr(self.num_heads >= 3):
                            if s2 > zero_f32:
                                mask = mask | _cutlass.Int32(4)
                        if _cutlass.const_expr(self.num_heads >= 4):
                            if s3 > zero_f32:
                                mask = mask | _cutlass.Int32(8)

                        # 3. Warp-uniform predicated register dQ + direct register 128-bit red.v4.f32 dK!
                        if mask != _cutlass.Int32(0):
                            g_dk_row = dk_batch_base_i64 + _cutlass.Int64(p_id) * dk_row_bytes_i64
                            for v_i in _cutlass.range_constexpr(self.r_v4):
                                dk0 = zero_f32
                                dk1 = zero_f32
                                dk2 = zero_f32
                                dk3 = zero_f32
                                if (mask & _cutlass.Int32(1)) != _cutlass.Int32(0):
                                    dQ_reg[0, v_i * 4 + 0] = dQ_reg[0, v_i * 4 + 0] + ds_v * K_reg[v_i * 4 + 0]
                                    dQ_reg[0, v_i * 4 + 1] = dQ_reg[0, v_i * 4 + 1] + ds_v * K_reg[v_i * 4 + 1]
                                    dQ_reg[0, v_i * 4 + 2] = dQ_reg[0, v_i * 4 + 2] + ds_v * K_reg[v_i * 4 + 2]
                                    dQ_reg[0, v_i * 4 + 3] = dQ_reg[0, v_i * 4 + 3] + ds_v * K_reg[v_i * 4 + 3]
                                    dk0 = dk0 + Q_reg[0, v_i * 4 + 0]
                                    dk1 = dk1 + Q_reg[0, v_i * 4 + 1]
                                    dk2 = dk2 + Q_reg[0, v_i * 4 + 2]
                                    dk3 = dk3 + Q_reg[0, v_i * 4 + 3]
                                if _cutlass.const_expr(self.num_heads >= 2):
                                    if (mask & _cutlass.Int32(2)) != _cutlass.Int32(0):
                                        dQ_reg[1, v_i * 4 + 0] = dQ_reg[1, v_i * 4 + 0] + ds_v * K_reg[v_i * 4 + 0]
                                        dQ_reg[1, v_i * 4 + 1] = dQ_reg[1, v_i * 4 + 1] + ds_v * K_reg[v_i * 4 + 1]
                                        dQ_reg[1, v_i * 4 + 2] = dQ_reg[1, v_i * 4 + 2] + ds_v * K_reg[v_i * 4 + 2]
                                        dQ_reg[1, v_i * 4 + 3] = dQ_reg[1, v_i * 4 + 3] + ds_v * K_reg[v_i * 4 + 3]
                                        dk0 = dk0 + Q_reg[1, v_i * 4 + 0]
                                        dk1 = dk1 + Q_reg[1, v_i * 4 + 1]
                                        dk2 = dk2 + Q_reg[1, v_i * 4 + 2]
                                        dk3 = dk3 + Q_reg[1, v_i * 4 + 3]
                                if _cutlass.const_expr(self.num_heads >= 3):
                                    if (mask & _cutlass.Int32(4)) != _cutlass.Int32(0):
                                        dQ_reg[2, v_i * 4 + 0] = dQ_reg[2, v_i * 4 + 0] + ds_v * K_reg[v_i * 4 + 0]
                                        dQ_reg[2, v_i * 4 + 1] = dQ_reg[2, v_i * 4 + 1] + ds_v * K_reg[v_i * 4 + 1]
                                        dQ_reg[2, v_i * 4 + 2] = dQ_reg[2, v_i * 4 + 2] + ds_v * K_reg[v_i * 4 + 2]
                                        dQ_reg[2, v_i * 4 + 3] = dQ_reg[2, v_i * 4 + 3] + ds_v * K_reg[v_i * 4 + 3]
                                        dk0 = dk0 + Q_reg[2, v_i * 4 + 0]
                                        dk1 = dk1 + Q_reg[2, v_i * 4 + 1]
                                        dk2 = dk2 + Q_reg[2, v_i * 4 + 2]
                                        dk3 = dk3 + Q_reg[2, v_i * 4 + 3]
                                if _cutlass.const_expr(self.num_heads >= 4):
                                    if (mask & _cutlass.Int32(8)) != _cutlass.Int32(0):
                                        dQ_reg[3, v_i * 4 + 0] = dQ_reg[3, v_i * 4 + 0] + ds_v * K_reg[v_i * 4 + 0]
                                        dQ_reg[3, v_i * 4 + 1] = dQ_reg[3, v_i * 4 + 1] + ds_v * K_reg[v_i * 4 + 1]
                                        dQ_reg[3, v_i * 4 + 2] = dQ_reg[3, v_i * 4 + 2] + ds_v * K_reg[v_i * 4 + 2]
                                        dQ_reg[3, v_i * 4 + 3] = dQ_reg[3, v_i * 4 + 3] + ds_v * K_reg[v_i * 4 + 3]
                                        dk0 = dk0 + Q_reg[3, v_i * 4 + 0]
                                        dk1 = dk1 + Q_reg[3, v_i * 4 + 1]
                                        dk2 = dk2 + Q_reg[3, v_i * 4 + 2]
                                        dk3 = dk3 + Q_reg[3, v_i * 4 + 3]
                                _red_global_add_v4_f32(
                                    g_dk_row + _cutlass.Int64(v_i * 512) + lane_f4_g_dk,
                                    dk0 * ds_v,
                                    dk1 * ds_v,
                                    dk2 * ds_v,
                                    dk3 * ds_v,
                                )

            # ---- Single-Sync Epilogue: reduce across 4 warps in sdQ and write coalesced dQRoped ----
            lane_f4_s_e = _cutlass.Uint32(lane_id << _cutlass.Int32(4))
            for h_i in _cutlass.range_constexpr(self.num_heads):
                sdq_hw_base = sdQ_base + (_cutlass.Uint32(h_i * 4) + _cutlass.Uint32(warp_id)) * d_bytes_f32
                for v_i in _cutlass.range_constexpr(self.r_v4):
                    _st_shared_v4_f32(
                        sdq_hw_base + _cutlass.Uint32(v_i * 512) + lane_f4_s_e,
                        dQ_reg[h_i, v_i * 4 + 0],
                        dQ_reg[h_i, v_i * 4 + 1],
                        dQ_reg[h_i, v_i * 4 + 2],
                        dQ_reg[h_i, v_i * 4 + 3],
                    )
            _cute.arch.sync_threads()

            # All 128 threads sum 4 warps and write coalesced 128-bit/64-bit dQRoped[row, h, d].
            n_v4_i32 = _cutlass.Int32(self.n_v4_row)
            q_row_bytes_i64 = _cutlass.Int64(self.q_row_bytes)
            q_v4_g_bytes = _cutlass.Int64(16 if self.q_dtype_kind == 0 else 8)
            for e_it in _cutlass.range_constexpr(self.epi_iters):
                flat_v4 = _cutlass.Int32(e_it * self.num_threads) + tidx
                if flat_v4 < _cutlass.Int32(self.epi_v4_total):
                    h_e = flat_v4 // n_v4_i32
                    c4_e = flat_v4 - h_e * n_v4_i32
                    c4_s_off_e = _cutlass.Uint32(c4_e << _cutlass.Int32(4))
                    sdq_h_base = sdQ_base + _cutlass.Uint32(h_e * _cutlass.Int32(4)) * d_bytes_f32 + c4_s_off_e
                    g_out_e = (
                        dq_row_base_i64 + _cutlass.Int64(h_e) * q_row_bytes_i64 + _cutlass.Int64(c4_e) * q_v4_g_bytes
                    )
                    if _cutlass.const_expr(self.q_dtype_kind == 0):
                        _lds128_sum4_stg_f32(
                            sdq_h_base,
                            sdq_h_base + d_bytes_f32,
                            sdq_h_base + _cutlass.Uint32(2 * self.head_dim * 4),
                            sdq_h_base + _cutlass.Uint32(3 * self.head_dim * 4),
                            g_out_e,
                        )
                    elif _cutlass.const_expr(self.q_dtype_kind == 1):
                        _lds128_sum4_cvt_bf16_stg64(
                            sdq_h_base,
                            sdq_h_base + d_bytes_f32,
                            sdq_h_base + _cutlass.Uint32(2 * self.head_dim * 4),
                            sdq_h_base + _cutlass.Uint32(3 * self.head_dim * 4),
                            g_out_e,
                        )
                    else:
                        _lds128_sum4_cvt_f16_stg64(
                            sdq_h_base,
                            sdq_h_base + d_bytes_f32,
                            sdq_h_base + _cutlass.Uint32(2 * self.head_dim * 4),
                            sdq_h_base + _cutlass.Uint32(3 * self.head_dim * 4),
                            g_out_e,
                        )

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mQRoped: _cute.Tensor,
            mBlockKeys: _cute.Tensor,
            mPickedIdx: _cute.Tensor,
            mDScores: _cute.Tensor,
            mDBlockKeys_in: _cute.Tensor,
            mDQRoped: _cute.Tensor,
            mDBlockKeys_out: _cute.Tensor,
        ):
            grid_dims = (self.batch, self.q_len, 1) if self.use_2d_grid else (self.rows, 1, 1)
            self.kernel(
                mQRoped,
                mBlockKeys,
                mPickedIdx,
                mDScores,
                mDBlockKeys_out,
                mDQRoped,
            ).launch(
                grid=grid_dims,
                block=(self.num_threads, 1, 1),
                stream=stream,
            )

else:  # pragma: no cover
    CuteQsaTopkBwdKernel = None


def get_cute_qsa_topk_bwd_ffi(
    *,
    batch,
    q_len,
    num_heads,
    head_dim,
    num_blocks,
    k_pick,
    sm_scale,
    q_dtype,
    k_dtype,
):
    """Build a cached CuTe SM100 FFI callable for QSA block top-k backward.

    The returned callable accepts:
    ``(QRoped_3d, BlockKeys, PickedIdx_2d, dScores_2d, dBlockKeys_zero)
    -> (dQRoped_3d, dBlockKeys_f32)`` with ``input_output_aliases={4: 1}``.
    """
    _require_cutlass_sm100()
    b = int(batch)
    ql = int(q_len)
    rows = b * ql
    h = int(num_heads)
    d = int(head_dim)
    p = int(num_blocks)
    k = int(k_pick)
    qk = _dtype_kind(q_dtype)
    kk = _dtype_kind(k_dtype)

    kernel = CuteQsaTopkBwdKernel(
        batch=b,
        q_len=ql,
        num_heads=h,
        head_dim=d,
        num_blocks=p,
        k_pick=k,
        sm_scale=float(sm_scale),
        q_dtype_kind=qk,
        k_dtype_kind=kk,
    )
    tag = f"bwd_v3_b{b}_q{ql}_h{h}_d{d}_p{p}_k{k}_qk{qk}_kk{kk}_s{round(float(sm_scale), 8)}"
    return _build_cute_topk_ffi_call(
        kernel,
        in_specs=(
            jax.ShapeDtypeStruct((rows, h, d), jnp.dtype(q_dtype)),
            jax.ShapeDtypeStruct((b, p, d), jnp.dtype(k_dtype)),
            jax.ShapeDtypeStruct((rows, k), jnp.int32),
            jax.ShapeDtypeStruct((rows, k), jnp.float32),
            jax.ShapeDtypeStruct((b, p, d), jnp.float32),
        ),
        out_specs=(
            jax.ShapeDtypeStruct((rows, h, d), jnp.dtype(q_dtype)),
            jax.ShapeDtypeStruct((b, p, d), jnp.float32),
        ),
        tag=tag,
        input_output_aliases={4: 1},
    )
