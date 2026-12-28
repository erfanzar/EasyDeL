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

"""Backward pass and ``jax.custom_vjp`` plumbing for Triton grouped matmul.

Gradients:
    - ``dlhs``: Reuses the persistent/tile-scheduled active-only forward kernel
      with ``transpose_rhs = not transpose_rhs`` (tail rows past
      ``sum(active_sizes)`` naturally receive zero gradient), returning its
      clamped ``(group_starts, group_ends)`` bounds so ``drhs`` avoids a
      duplicate schedule launch.
    - ``drhs``: Dedicated Blackwell/Hopper Triton kernels computing
      ``dRHS[g] = LHS[g_rows]^T @ dY[g_rows]``:
      * **Large-M persistent kernel** (``M >= 4096``, ``avg_rows >= 64``,
        ``split_m == 1``): SM-count persistent CTAs marching in expert-grouped
        L2-swizzled wavefront order so all SMs share one expert's
        ``(LHS[g], dY[g])`` working set in L2, with hoisted ``tcgen05.alloc``,
        scalar 64-bit base pointers + 32-bit inner offsets, adaptive L2
        eviction hints when per-expert activations exceed L2 capacity, and
        streaming ``eviction_policy="evict_first"`` ``dRHS`` stores.
      * **Small-M / Split-M kernel**: parallelized over
        ``(k_tile, n_tile, g[, m_split])`` with immediate zero-write exit for
        empty experts and automatic Split-M when ``G * cdiv(K, BK) * cdiv(N, BN)``
        under-utilizes the GPU's SMs.
    - ``fuse_act``: Supports ``"relu2"`` backward with zero extra HBM
      activation storage via the exact identity ``d/dx(relu(x)^2) = 2 * sqrt(y)``
      when ``existing_out is None``, and full exact backward for ``"silu"``,
      ``"gelu"``, ``"swiglu"``, and ``"geglu"``.
    - ``dexisting_out``: ``dout.astype(existing_out.dtype)`` when provided, else
      ``None``.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
import triton
import triton.language as tl

from ....callib import cdiv, triton_call
from ._triton_impl_fwd import (
    _apply_fuse_act_jax,
    _compute_group_schedule,
    _get_num_sms,
    _get_smem_budget_bytes,
    _grouped_matmul_triton_fwd_impl,
    _has_blackwell_tma_runtime,
    _load_rhs_masked,
    _load_rhs_unmasked,
    _next_pow2,
    _normalize_fuse_act,
    _parse_fuse_act,
    _select_persistent_ctas,
    grouped_matmul_triton_fwd,
)

_GROUP_SIZE_K = 8
_DRHS_L2_BUDGET_BYTES = 96 * 1024 * 1024
_GELU_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_GELU_CUBIC_COEFF = 0.044715


def _fuse_act_bwd_from_pre_jax(pre: jax.Array, dout: jax.Array, fuse_act: str) -> jax.Array:
    """Compute FP32 pre-activation gradient ``dL/d(pre)`` for supported ``fuse_act``."""
    pre_f32 = pre.astype(jnp.float32)
    dout_f32 = dout.astype(jnp.float32)
    if fuse_act == "relu2":
        return dout_f32 * (2.0 * jnp.maximum(pre_f32, 0.0))
    if fuse_act == "silu":
        sig = jax.nn.sigmoid(pre_f32)
        return dout_f32 * sig * (1.0 + pre_f32 * (1.0 - sig))
    if fuse_act == "gelu":
        inner = _GELU_SQRT_2_OVER_PI * (pre_f32 + _GELU_CUBIC_COEFF * pre_f32 * pre_f32 * pre_f32)
        t = jnp.tanh(inner)
        sech2 = 1.0 - t * t
        d_gelu = 0.5 * (1.0 + t) + 0.5 * pre_f32 * sech2 * _GELU_SQRT_2_OVER_PI * (
            1.0 + 3.0 * _GELU_CUBIC_COEFF * pre_f32 * pre_f32
        )
        return dout_f32 * d_gelu
    if fuse_act == "swiglu":
        gate, up = jnp.split(pre_f32, 2, axis=-1)
        sig = jax.nn.sigmoid(gate)
        silu_gate = gate * sig
        d_gate = dout_f32 * up * sig * (1.0 + gate * (1.0 - sig))
        d_up = dout_f32 * silu_gate
        return jnp.concatenate([d_gate, d_up], axis=-1)
    if fuse_act == "geglu":
        gate, up = jnp.split(pre_f32, 2, axis=-1)
        inner = _GELU_SQRT_2_OVER_PI * (gate + _GELU_CUBIC_COEFF * gate * gate * gate)
        t = jnp.tanh(inner)
        sech2 = 1.0 - t * t
        gelu_gate = 0.5 * gate * (1.0 + t)
        d_gelu_gate = 0.5 * (1.0 + t) + 0.5 * gate * sech2 * _GELU_SQRT_2_OVER_PI * (
            1.0 + 3.0 * _GELU_CUBIC_COEFF * gate * gate
        )
        d_gate = dout_f32 * up * d_gelu_gate
        d_up = dout_f32 * gelu_gate
        return jnp.concatenate([d_gate, d_up], axis=-1)
    _, _, _, act_limit = _parse_fuse_act(fuse_act)
    if act_limit is not None:
        gate, up = jnp.split(pre_f32, 2, axis=-1)
        g_c = jnp.minimum(gate, act_limit)
        u_c = jnp.clip(up, -act_limit, act_limit)
        sig = jax.nn.sigmoid(g_c)
        silu_g = g_c * sig
        d_silu_g = sig * (1.0 + g_c * (1.0 - sig))
        d_gate = jnp.where(gate <= act_limit, dout_f32 * u_c * d_silu_g, 0.0)
        d_up = jnp.where((up >= -act_limit) & (up <= act_limit), dout_f32 * silu_g, 0.0)
        return jnp.concatenate([d_gate, d_up], axis=-1)
    raise ValueError(f"Unsupported fuse_act for backward: {fuse_act!r}")


def _select_drhs_tile(
    m: int,
    k: int,
    n: int,
    num_groups: int,
    dtype: jnp.dtype,
    transpose_rhs: bool = False,
) -> tuple[int, int, int, int, int]:
    """Select SMEM-safe ``(BK_OUT, BN_OUT, BM_RED, num_warps, num_stages)`` for ``drhs``."""
    itemsize = jnp.dtype(dtype).itemsize
    smem_budget = _get_smem_budget_bytes()
    min_large_ctas = 2 * _get_num_sms()
    avg_rows = m / max(num_groups, 1)

    if avg_rows >= 64.0 and k >= 128 and n >= 128 and itemsize <= 2:
        stages_large = 4 if smem_budget >= 192 * 1024 else 3
        if (
            not transpose_rhs
            and n >= 256
            and smem_budget >= 144 * 1024
            and num_groups * cdiv(k, 128) * cdiv(n, 256) >= min_large_ctas
        ):
            bk_out, bn_out, bm_red, num_warps, num_stages = 128, 256, 64, 8, stages_large
        elif (
            transpose_rhs
            and k >= 256
            and smem_budget >= 144 * 1024
            and num_groups * cdiv(k, 256) * cdiv(n, 128) >= min_large_ctas
        ):
            bk_out, bn_out, bm_red, num_warps, num_stages = 256, 128, 64, 8, stages_large
        elif smem_budget >= 192 * 1024:
            bk_out, bn_out, bm_red, num_warps, num_stages = 128, 128, 64, 8, 5
        elif smem_budget >= 128 * 1024:
            bk_out, bn_out, bm_red, num_warps, num_stages = 128, 128, 64, 8, 4
        else:
            bk_out, bn_out, bm_red, num_warps, num_stages = 128, 128, 64, 8, 3
    else:
        bk_out, bn_out, bm_red, num_warps, num_stages = 64, 64, 64, 4, 4

    bk_out = min(bk_out, max(16, _next_pow2(k)))
    bn_out = min(bn_out, max(16, _next_pow2(n)))
    bm_red = min(bm_red, max(16, _next_pow2(m)))

    while (bm_red * bk_out + bm_red * bn_out) * itemsize * num_stages > smem_budget and num_stages > 2:
        num_stages -= 1
    while (bm_red * bk_out + bm_red * bn_out) * itemsize * num_stages > smem_budget and bm_red > 32:
        bm_red //= 2
    while (bm_red * bk_out + bm_red * bn_out) * itemsize * num_stages > smem_budget and bk_out > 32:
        bk_out //= 2
    while (bm_red * bk_out + bm_red * bn_out) * itemsize * num_stages > smem_budget and bn_out > 32:
        bn_out //= 2
    if bk_out * bn_out < 16384 and num_warps > 4:
        num_warps = 4
    return bk_out, bn_out, bm_red, num_warps, num_stages


def _select_drhs_split_m(
    m: int,
    k: int,
    n: int,
    num_groups: int,
    bk_out: int,
    bn_out: int,
    bm_red: int,
    use_ieee_dot: bool,
) -> int:
    """Select Split-M factor for ``drhs`` when base CTAs under-utilize B300's 148 SMs."""
    if use_ieee_dot:
        return 1
    avg_rows = m / max(num_groups, 1)
    if avg_rows < 256.0:
        return 1
    target_ctas = 4 * _get_num_sms()
    base_ctas = cdiv(k, bk_out) * cdiv(n, bn_out) * num_groups
    if base_ctas >= target_ctas:
        return 1
    avg_m_tiles = int(avg_rows) // max(1, bm_red)
    max_splits = min(8, avg_m_tiles // 4)
    if max_splits < 2:
        return 1
    target_splits = cdiv(target_ctas, max(1, base_ctas))
    split_m = min(8, _next_pow2(target_splits))
    while split_m > max_splits:
        split_m //= 2
    return max(1, split_m)


def _can_use_drhs_tma(
    m: int,
    k: int,
    n: int,
    itemsize: int,
    bk_out: int,
    bn_out: int,
    bm_red: int,
    *,
    use_ieee_dot: bool,
) -> bool:
    """Return True when Blackwell TMA + warp-specialized persistent ``drhs`` is safe and aligned."""
    if use_ieee_dot or itemsize > 2:
        return False
    if not _has_blackwell_tma_runtime():
        return False
    if (k * itemsize) % 16 != 0 or (n * itemsize) % 16 != 0:
        return False
    if (k % 16) != 0 or (n % 16) != 0:
        return False
    if m >= (1 << 31) or k >= (1 << 31) or n >= (1 << 31):
        return False
    if bk_out > 256 or bn_out > 256 or bm_red > 256:
        return False
    return True


@triton.jit
def _grouped_matmul_drhs_tma_persistent_kernel(
    LHS,
    dY,
    GroupStarts,
    GroupEnds,
    dRHS,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    NUM_PID_K: tl.constexpr,
    NUM_PID_N: tl.constexpr,
    NUM_SMS: tl.constexpr,
    BK_OUT: tl.constexpr,
    BN_OUT: tl.constexpr,
    BM_RED: tl.constexpr,
    GROUP_SIZE_K: tl.constexpr,
    TRANSPOSE_RHS: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
):
    """Blackwell SM100/SM103 TMA + warp-specialized persistent ``drhs`` kernel.

    Constructs two 2D TMA descriptors once before the persistent loop — ``LHS[M, K]``
    and ``dY[M, N]`` — and reduces all full ``BM_RED`` tiles strictly inside
    ``[g_start, g_end)`` via ``tl.range(0, num_full_tiles,
    warp_specialize=WARP_SPECIALIZE)`` with zero masking and zero per-group
    descriptor rebuilds. Keeping a single TMEM accumulator inside the warp-
    specialized loop avoids Blackwell ``TritonGPUHoistTMEMAlloc`` conflicts;
    any partial tail tile (``g_size % BM_RED != 0``) is accumulated in-place
    by :func:`_grouped_matmul_drhs_tail_kernel`.
    """
    start_pid = tl.program_id(0)
    tiles_per_group = NUM_PID_K * NUM_PID_N
    total_tiles = G * tiles_per_group
    num_pid_in_group = GROUP_SIZE_K * NUM_PID_N

    lhs_desc = tl.make_tensor_descriptor(
        LHS,
        shape=[M, K],
        strides=[K, 1],
        block_shape=[BM_RED, BK_OUT],
    )
    dy_desc = tl.make_tensor_descriptor(
        dY,
        shape=[M, N],
        strides=[N, 1],
        block_shape=[BM_RED, BN_OUT],
    )

    local_k = tl.arange(0, BK_OUT)
    local_n = tl.arange(0, BN_OUT)

    for tile_id in tl.range(start_pid, total_tiles, NUM_SMS):
        g = tile_id // tiles_per_group
        pid = tile_id % tiles_per_group

        group_id = pid // num_pid_in_group
        first_pid_k = group_id * GROUP_SIZE_K
        group_size_k = tl.minimum(NUM_PID_K - first_pid_k, GROUP_SIZE_K)
        pid_in_group = pid % num_pid_in_group
        pid_k = first_pid_k + (pid_in_group % group_size_k)
        pid_n = pid_in_group // group_size_k

        offs_bk = pid_k * BK_OUT
        offs_bn = pid_n * BN_OUT

        g_start = tl.load(GroupStarts + g)
        g_end = tl.minimum(tl.load(GroupEnds + g), M)
        g_size = tl.maximum(g_end - g_start, 0)

        if TRANSPOSE_RHS:
            acc = tl.zeros((BN_OUT, BK_OUT), dtype=tl.float32)
        else:
            acc = tl.zeros((BK_OUT, BN_OUT), dtype=tl.float32)

        num_full_tiles = g_size // BM_RED

        for mi in tl.range(0, num_full_tiles, warp_specialize=WARP_SPECIALIZE):
            row_off = g_start + mi * BM_RED
            a_t = lhs_desc.load([row_off, offs_bk])
            b = dy_desc.load([row_off, offs_bn])
            if TRANSPOSE_RHS:
                acc = tl.dot(tl.trans(b), a_t, acc, out_dtype=tl.float32)
            else:
                acc = tl.dot(tl.trans(a_t), b, acc, out_dtype=tl.float32)

        offs_k = tl.max_contiguous(tl.multiple_of(offs_bk + local_k, BK_OUT), BK_OUT)
        offs_n = tl.max_contiguous(tl.multiple_of(offs_bn + local_n, BN_OUT), BN_OUT)
        k_mask = offs_k < K
        n_mask = offs_n < N

        drhs_base = dRHS + (g.to(tl.int64) * K) * N
        if TRANSPOSE_RHS:
            out_ptrs = drhs_base + (offs_n[:, None] * K + offs_k[None, :])
            out_mask = n_mask[:, None] & k_mask[None, :]
        else:
            out_ptrs = drhs_base + (offs_k[:, None] * N + offs_n[None, :])
            out_mask = k_mask[:, None] & n_mask[None, :]

        if EVEN_K and EVEN_N:
            tl.store(out_ptrs, acc.to(dRHS.dtype.element_ty), eviction_policy="evict_first")
        else:
            tl.store(out_ptrs, acc.to(dRHS.dtype.element_ty), mask=out_mask, eviction_policy="evict_first")


@triton.jit
def _grouped_matmul_drhs_tail_kernel(
    LHS,
    dY,
    GroupStarts,
    GroupEnds,
    dRHS,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    NUM_PID_K: tl.constexpr,
    NUM_PID_N: tl.constexpr,
    BK_OUT: tl.constexpr,
    BN_OUT: tl.constexpr,
    BM_RED: tl.constexpr,
    TRANSPOSE_RHS: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """In-place ragged tail-tile fixup (``g_size % BM_RED != 0``) for TMA ``drhs``.

    Immediately exits when a group has no partial trailing rows; otherwise
    accumulates the single ``< BM_RED`` masked tail tile into ``dRHS[g]`` in-place.
    """
    pid = tl.program_id(0)
    g = tl.program_id(1)

    g_start = tl.load(GroupStarts + g)
    g_end = tl.minimum(tl.load(GroupEnds + g), M)
    g_size = tl.maximum(g_end - g_start, 0)
    full_m_end = (g_size // BM_RED) * BM_RED
    if full_m_end >= g_size:
        return

    pid_k = pid // NUM_PID_N
    pid_n = pid % NUM_PID_N

    offs_k = tl.max_contiguous(tl.multiple_of(pid_k * BK_OUT + tl.arange(0, BK_OUT), BK_OUT), BK_OUT)
    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN_OUT + tl.arange(0, BN_OUT), BN_OUT), BN_OUT)
    k_mask = offs_k < K
    n_mask = offs_n < N

    offs_m0 = tl.arange(0, BM_RED)
    m_mask = (full_m_end + offs_m0) < g_size
    row_tail = (g_start + full_m_end).to(tl.int64)

    lhs_ptrs = (LHS + row_tail * K) + (offs_m0[:, None] * K + offs_k[None, :])
    dy_ptrs = (dY + row_tail * N) + (offs_m0[:, None] * N + offs_n[None, :])

    if EVEN_K:
        a_t = tl.load(lhs_ptrs, mask=m_mask[:, None], other=0.0)
    else:
        a_t = tl.load(lhs_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
    if EVEN_N:
        b = tl.load(dy_ptrs, mask=m_mask[:, None], other=0.0)
    else:
        b = tl.load(dy_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)

    if TRANSPOSE_RHS:
        tail = tl.dot(tl.trans(b), a_t, out_dtype=tl.float32)
    else:
        tail = tl.dot(tl.trans(a_t), b, out_dtype=tl.float32)

    drhs_base = dRHS + (g.to(tl.int64) * K) * N
    if TRANSPOSE_RHS:
        out_ptrs = drhs_base + (offs_n[:, None] * K + offs_k[None, :])
        out_mask = n_mask[:, None] & k_mask[None, :]
    else:
        out_ptrs = drhs_base + (offs_k[:, None] * N + offs_n[None, :])
        out_mask = k_mask[:, None] & n_mask[None, :]

    if EVEN_K and EVEN_N:
        cur = tl.load(out_ptrs).to(tl.float32)
        tl.store(out_ptrs, (cur + tail).to(dRHS.dtype.element_ty), eviction_policy="evict_first")
    else:
        cur = tl.load(out_ptrs, mask=out_mask, other=0.0).to(tl.float32)
        tl.store(out_ptrs, (cur + tail).to(dRHS.dtype.element_ty), mask=out_mask, eviction_policy="evict_first")


@triton.jit
def _grouped_matmul_drhs_persistent_kernel(
    LHS,
    dY,
    GroupStarts,
    GroupEnds,
    dRHS,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    NUM_PID_K: tl.constexpr,
    NUM_PID_N: tl.constexpr,
    NUM_SMS: tl.constexpr,
    BK_OUT: tl.constexpr,
    BN_OUT: tl.constexpr,
    BM_RED: tl.constexpr,
    GROUP_SIZE_K: tl.constexpr,
    TRANSPOSE_RHS: tl.constexpr,
    USE_IEEE_DOT: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    STREAM_LHS: tl.constexpr,
    STREAM_DY: tl.constexpr,
):
    """Persistent SM-count Blackwell/Hopper weight-gradient kernel ``dRHS[g] = LHS[g]^T @ dY[g]``.

    Marches all persistent CTAs in expert-grouped L2-swizzled wavefront order so
    every SM collaborates on the active expert's ``(LHS[g], dY[g])`` slice in L2,
    hoists ``tcgen05.alloc`` once per SM, avoids 2D pointer register pressure via
    scalar 64-bit base pointers + 32-bit inner offsets, and streams write-only
    ``dRHS`` stores with ``eviction_policy="evict_first"``.
    """
    start_pid = tl.program_id(0)
    tiles_per_group = NUM_PID_K * NUM_PID_N
    total_tiles = G * tiles_per_group
    num_pid_in_group = GROUP_SIZE_K * NUM_PID_N

    local_k = tl.arange(0, BK_OUT)
    local_n = tl.arange(0, BN_OUT)
    offs_m0 = tl.arange(0, BM_RED)
    offs_m0_k = offs_m0 * K
    offs_m0_n = offs_m0 * N

    for tile_id in tl.range(start_pid, total_tiles, NUM_SMS):
        g = tile_id // tiles_per_group
        pid = tile_id % tiles_per_group

        group_id = pid // num_pid_in_group
        first_pid_k = group_id * GROUP_SIZE_K
        group_size_k = tl.minimum(NUM_PID_K - first_pid_k, GROUP_SIZE_K)
        pid_in_group = pid % num_pid_in_group
        pid_k = first_pid_k + (pid_in_group % group_size_k)
        pid_n = pid_in_group // group_size_k

        offs_k = tl.max_contiguous(tl.multiple_of(pid_k * BK_OUT + local_k, BK_OUT), BK_OUT)
        offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN_OUT + local_n, BN_OUT), BN_OUT)
        k_mask = offs_k < K
        n_mask = offs_n < N

        g_start = tl.load(GroupStarts + g)
        g_end = tl.minimum(tl.load(GroupEnds + g), M)
        g_size = tl.maximum(g_end - g_start, 0)

        drhs_base = dRHS + (g.to(tl.int64) * K) * N
        lhs_base = LHS + g_start.to(tl.int64) * K
        dy_base = dY + g_start.to(tl.int64) * N

        if TRANSPOSE_RHS:
            out_ptrs = drhs_base + (offs_n[:, None] * K + offs_k[None, :])
            out_mask = n_mask[:, None] & k_mask[None, :]
            acc = tl.zeros((BN_OUT, BK_OUT), dtype=tl.float32)
        else:
            out_ptrs = drhs_base + (offs_k[:, None] * N + offs_n[None, :])
            out_mask = k_mask[:, None] & n_mask[None, :]
            acc = tl.zeros((BK_OUT, BN_OUT), dtype=tl.float32)

        num_full_tiles = g_size // BM_RED
        full_m_end = num_full_tiles * BM_RED

        for mi in range(0, num_full_tiles):
            m_step = mi.to(tl.int64)
            lhs_ptrs = (lhs_base + m_step * (BM_RED * K)) + (offs_m0_k[:, None] + offs_k[None, :])
            dy_ptrs = (dy_base + m_step * (BM_RED * N)) + (offs_m0_n[:, None] + offs_n[None, :])

            if EVEN_K:
                a_t = _load_rhs_unmasked(lhs_ptrs, STREAM_LHS)
            else:
                a_t = _load_rhs_masked(lhs_ptrs, k_mask[None, :], STREAM_LHS)

            if EVEN_N:
                b = _load_rhs_unmasked(dy_ptrs, STREAM_DY)
            else:
                b = _load_rhs_masked(dy_ptrs, n_mask[None, :], STREAM_DY)

            if TRANSPOSE_RHS:
                if USE_IEEE_DOT:
                    acc = tl.dot(tl.trans(b), a_t, acc, input_precision="ieee", out_dtype=tl.float32)
                else:
                    acc = tl.dot(tl.trans(b), a_t, acc, out_dtype=tl.float32)
            else:
                if USE_IEEE_DOT:
                    acc = tl.dot(tl.trans(a_t), b, acc, input_precision="ieee", out_dtype=tl.float32)
                else:
                    acc = tl.dot(tl.trans(a_t), b, acc, out_dtype=tl.float32)

        if full_m_end < g_size:
            m_mask = (full_m_end + offs_m0) < g_size
            m_tail_step = num_full_tiles.to(tl.int64)
            lhs_ptrs = (lhs_base + m_tail_step * (BM_RED * K)) + (offs_m0_k[:, None] + offs_k[None, :])
            dy_ptrs = (dy_base + m_tail_step * (BM_RED * N)) + (offs_m0_n[:, None] + offs_n[None, :])

            if EVEN_K:
                a_t = _load_rhs_masked(lhs_ptrs, m_mask[:, None], STREAM_LHS)
            else:
                a_t = _load_rhs_masked(lhs_ptrs, m_mask[:, None] & k_mask[None, :], STREAM_LHS)

            if EVEN_N:
                b = _load_rhs_masked(dy_ptrs, m_mask[:, None], STREAM_DY)
            else:
                b = _load_rhs_masked(dy_ptrs, m_mask[:, None] & n_mask[None, :], STREAM_DY)

            if TRANSPOSE_RHS:
                if USE_IEEE_DOT:
                    acc = tl.dot(tl.trans(b), a_t, acc, input_precision="ieee", out_dtype=tl.float32)
                else:
                    acc = tl.dot(tl.trans(b), a_t, acc, out_dtype=tl.float32)
            else:
                if USE_IEEE_DOT:
                    acc = tl.dot(tl.trans(a_t), b, acc, input_precision="ieee", out_dtype=tl.float32)
                else:
                    acc = tl.dot(tl.trans(a_t), b, acc, out_dtype=tl.float32)

        if EVEN_K and EVEN_N:
            tl.store(out_ptrs, acc.to(dRHS.dtype.element_ty), eviction_policy="evict_first")
        else:
            tl.store(out_ptrs, acc.to(dRHS.dtype.element_ty), mask=out_mask, eviction_policy="evict_first")


@triton.jit
def _grouped_matmul_drhs_kernel(
    LHS,
    dY,
    GroupStarts,
    GroupEnds,
    dRHS,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    NUM_PID_K: tl.constexpr,
    NUM_PID_N: tl.constexpr,
    BK_OUT: tl.constexpr,
    BN_OUT: tl.constexpr,
    BM_RED: tl.constexpr,
    GROUP_SIZE_K: tl.constexpr,
    SPLIT_M: tl.constexpr,
    TRANSPOSE_RHS: tl.constexpr,
    USE_IEEE_DOT: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Compute per-group weight gradients ``dRHS[g] = LHS[g_rows]^T @ dY[g_rows]``."""
    pid = tl.program_id(0)
    g = tl.program_id(1)

    num_pid_in_group = GROUP_SIZE_K * NUM_PID_N
    group_id = pid // num_pid_in_group
    first_pid_k = group_id * GROUP_SIZE_K
    group_size_k = tl.minimum(NUM_PID_K - first_pid_k, GROUP_SIZE_K)
    pid_in_group = pid % num_pid_in_group
    pid_k = first_pid_k + (pid_in_group % group_size_k)
    pid_n = pid_in_group // group_size_k

    offs_k = tl.max_contiguous(tl.multiple_of(pid_k * BK_OUT + tl.arange(0, BK_OUT), BK_OUT), BK_OUT)
    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN_OUT + tl.arange(0, BN_OUT), BN_OUT), BN_OUT)
    k_mask = offs_k < K
    n_mask = offs_n < N
    offs_k_i64 = offs_k.to(tl.int64)
    offs_n_i64 = offs_n.to(tl.int64)

    g_start = tl.load(GroupStarts + g)
    g_end = tl.minimum(tl.load(GroupEnds + g), M)
    g_size = g_end - g_start

    rhs_base = (g.to(tl.int64) * K) * N
    if TRANSPOSE_RHS:
        out_ptrs = dRHS + rhs_base + offs_n_i64[:, None] * K + offs_k_i64[None, :]
        out_mask = n_mask[:, None] & k_mask[None, :]
    else:
        out_ptrs = dRHS + rhs_base + offs_k_i64[:, None] * N + offs_n_i64[None, :]
        out_mask = k_mask[:, None] & n_mask[None, :]

    if SPLIT_M == 1:
        if g_size <= 0:
            if TRANSPOSE_RHS:
                zeros = tl.zeros((BN_OUT, BK_OUT), dtype=dRHS.dtype.element_ty)
            else:
                zeros = tl.zeros((BK_OUT, BN_OUT), dtype=dRHS.dtype.element_ty)
            if EVEN_K and EVEN_N:
                tl.store(out_ptrs, zeros)
            else:
                tl.store(out_ptrs, zeros, mask=out_mask)
            return
        m_begin = g_start
        split_len = g_size
    else:
        if g_size <= 0:
            return
        m_split = tl.program_id(2)
        total_m_tiles = (g_size + BM_RED - 1) // BM_RED
        base_t = total_m_tiles // SPLIT_M
        rem_t = total_m_tiles % SPLIT_M
        t_start = m_split * base_t + tl.minimum(m_split, rem_t)
        t_count = base_t + tl.where(m_split < rem_t, 1, 0)
        if t_count <= 0:
            return
        m_begin = g_start + t_start * BM_RED
        m_end = tl.minimum(g_start + (t_start + t_count) * BM_RED, g_end)
        split_len = m_end - m_begin

    if TRANSPOSE_RHS:
        acc = tl.zeros((BN_OUT, BK_OUT), dtype=tl.float32)
    else:
        acc = tl.zeros((BK_OUT, BN_OUT), dtype=tl.float32)

    offs_m0 = (m_begin + tl.arange(0, BM_RED)).to(tl.int64)
    lhs_ptrs = LHS + offs_m0[:, None] * K + offs_k_i64[None, :]
    dy_ptrs = dY + offs_m0[:, None] * N + offs_n_i64[None, :]

    # Full BM_RED tiles require zero row-masking inside the pipelined reduction loop.
    num_full_tiles = split_len // BM_RED
    full_m_end = num_full_tiles * BM_RED
    for _ in range(0, num_full_tiles):
        if EVEN_K:
            a_t = tl.load(lhs_ptrs)
        else:
            a_t = tl.load(lhs_ptrs, mask=k_mask[None, :], other=0.0)

        if EVEN_N:
            b = tl.load(dy_ptrs)
        else:
            b = tl.load(dy_ptrs, mask=n_mask[None, :], other=0.0)

        if TRANSPOSE_RHS:
            if USE_IEEE_DOT:
                acc = tl.dot(tl.trans(b), a_t, acc, input_precision="ieee", out_dtype=tl.float32)
            else:
                acc = tl.dot(tl.trans(b), a_t, acc, out_dtype=tl.float32)
        else:
            if USE_IEEE_DOT:
                acc = tl.dot(tl.trans(a_t), b, acc, input_precision="ieee", out_dtype=tl.float32)
            else:
                acc = tl.dot(tl.trans(a_t), b, acc, out_dtype=tl.float32)

        lhs_ptrs += BM_RED * K
        dy_ptrs += BM_RED * N

    if full_m_end < split_len:
        m_mask = (full_m_end + tl.arange(0, BM_RED)) < split_len
        if EVEN_K:
            a_t = tl.load(lhs_ptrs, mask=m_mask[:, None], other=0.0)
        else:
            a_t = tl.load(lhs_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)

        if EVEN_N:
            b = tl.load(dy_ptrs, mask=m_mask[:, None], other=0.0)
        else:
            b = tl.load(dy_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)

        if TRANSPOSE_RHS:
            if USE_IEEE_DOT:
                acc = tl.dot(tl.trans(b), a_t, acc, input_precision="ieee", out_dtype=tl.float32)
            else:
                acc = tl.dot(tl.trans(b), a_t, acc, out_dtype=tl.float32)
        else:
            if USE_IEEE_DOT:
                acc = tl.dot(tl.trans(a_t), b, acc, input_precision="ieee", out_dtype=tl.float32)
            else:
                acc = tl.dot(tl.trans(a_t), b, acc, out_dtype=tl.float32)

    if SPLIT_M > 1:
        if EVEN_K and EVEN_N:
            tl.atomic_add(out_ptrs, acc)
        else:
            tl.atomic_add(out_ptrs, acc, mask=out_mask)
    else:
        if EVEN_K and EVEN_N:
            tl.store(out_ptrs, acc.to(dRHS.dtype.element_ty), eviction_policy="evict_first")
        else:
            tl.store(out_ptrs, acc.to(dRHS.dtype.element_ty), mask=out_mask, eviction_policy="evict_first")


@jax.named_scope("ejk_grouped_matmul_drhs")
def grouped_matmul_triton_drhs(
    lhs: jax.Array,
    dout: jax.Array,
    group_sizes: jax.Array,
    *,
    num_groups: int,
    rhs_dtype: Any,
    group_offset: jax.Array | None,
    transpose_rhs: bool,
    use_ieee_dot: bool,
    group_bounds: tuple[jax.Array, jax.Array] | None = None,
) -> jax.Array:
    """Launch the Triton weight-gradient kernel for grouped matmul."""
    m, k = int(lhs.shape[0]), int(lhs.shape[1])
    n = int(dout.shape[1])
    rhs_shape = (num_groups, n, k) if transpose_rhs else (num_groups, k, n)

    bk_out, bn_out, bm_red, num_warps, num_stages = _select_drhs_tile(
        m, k, n, num_groups, lhs.dtype, transpose_rhs=bool(transpose_rhs)
    )
    split_m = _select_drhs_split_m(m, k, n, num_groups, bk_out, bn_out, bm_red, bool(use_ieee_dot))
    if group_bounds is not None:
        group_starts, group_ends = group_bounds
    else:
        group_starts, group_ends, _ = _compute_group_schedule(group_sizes, num_groups, m, 1, group_offset)

    num_pid_k = cdiv(k, bk_out)
    num_pid_n = cdiv(n, bn_out)
    total_tiles = num_groups * num_pid_k * num_pid_n
    avg_rows = m / max(num_groups, 1)
    num_sms = _get_num_sms()

    if (
        split_m == 1
        and m >= 4096
        and avg_rows >= 64.0
        and total_tiles >= 2 * num_sms
        and (k * n) < (1 << 30)
        and (bm_red * max(k, n)) < (1 << 30)
    ):
        itemsize = jnp.dtype(lhs.dtype).itemsize
        persistent_ctas = _select_persistent_ctas(bk_out, bn_out, bm_red, itemsize, num_stages, total_tiles)
        if _can_use_drhs_tma(
            m,
            k,
            n,
            itemsize,
            bk_out,
            bn_out,
            bm_red,
            use_ieee_dot=bool(use_ieee_dot),
        ):
            drhs = triton_call(
                lhs,
                dout,
                group_starts,
                group_ends,
                kernel=_grouped_matmul_drhs_tma_persistent_kernel,
                out_shape=jax.ShapeDtypeStruct(rhs_shape, jnp.dtype(rhs_dtype)),
                grid=(persistent_ctas,),
                name="ejkernel::triton::grouped_matmul_drhs_tma_persistent",
                num_warps=num_warps,
                num_stages=num_stages,
                M=m,
                K=k,
                N=n,
                G=num_groups,
                NUM_PID_K=num_pid_k,
                NUM_PID_N=num_pid_n,
                NUM_SMS=persistent_ctas,
                BK_OUT=bk_out,
                BN_OUT=bn_out,
                BM_RED=bm_red,
                GROUP_SIZE_K=_GROUP_SIZE_K,
                TRANSPOSE_RHS=bool(transpose_rhs),
                EVEN_K=(k % bk_out) == 0,
                EVEN_N=(n % bn_out) == 0,
                WARP_SPECIALIZE=True,
            )
            return triton_call(
                lhs,
                dout,
                group_starts,
                group_ends,
                drhs,
                kernel=_grouped_matmul_drhs_tail_kernel,
                out_shape=jax.ShapeDtypeStruct(rhs_shape, jnp.dtype(rhs_dtype)),
                input_output_aliases={4: 0},
                grid=(num_pid_k * num_pid_n, num_groups),
                name="ejkernel::triton::grouped_matmul_drhs_tail",
                num_warps=min(num_warps, 4),
                num_stages=2,
                M=m,
                K=k,
                N=n,
                NUM_PID_K=num_pid_k,
                NUM_PID_N=num_pid_n,
                BK_OUT=bk_out,
                BN_OUT=bn_out,
                BM_RED=bm_red,
                TRANSPOSE_RHS=bool(transpose_rhs),
                EVEN_K=(k % bk_out) == 0,
                EVEN_N=(n % bn_out) == 0,
            )

        expert_bytes = int(avg_rows) * (k + n) * itemsize
        stream_lhs = expert_bytes > _DRHS_L2_BUDGET_BYTES and k >= n
        stream_dy = expert_bytes > _DRHS_L2_BUDGET_BYTES and n > k
        return triton_call(
            lhs,
            dout,
            group_starts,
            group_ends,
            kernel=_grouped_matmul_drhs_persistent_kernel,
            out_shape=jax.ShapeDtypeStruct(rhs_shape, jnp.dtype(rhs_dtype)),
            grid=(persistent_ctas,),
            name="ejkernel::triton::grouped_matmul_drhs_persistent",
            num_warps=num_warps,
            num_stages=num_stages,
            M=m,
            K=k,
            N=n,
            G=num_groups,
            NUM_PID_K=num_pid_k,
            NUM_PID_N=num_pid_n,
            NUM_SMS=persistent_ctas,
            BK_OUT=bk_out,
            BN_OUT=bn_out,
            BM_RED=bm_red,
            GROUP_SIZE_K=_GROUP_SIZE_K,
            TRANSPOSE_RHS=bool(transpose_rhs),
            USE_IEEE_DOT=bool(use_ieee_dot),
            EVEN_K=(k % bk_out) == 0,
            EVEN_N=(n % bn_out) == 0,
            STREAM_LHS=bool(stream_lhs),
            STREAM_DY=bool(stream_dy),
        )

    out_dtype = jnp.float32 if split_m > 1 else jnp.dtype(rhs_dtype)
    drhs = triton_call(
        lhs,
        dout,
        group_starts,
        group_ends,
        kernel=_grouped_matmul_drhs_kernel,
        out_shape=jax.ShapeDtypeStruct(rhs_shape, out_dtype),
        grid=(num_pid_k * num_pid_n, num_groups, split_m),
        zeroed_outputs=(0,) if split_m > 1 else (),
        name="ejkernel::triton::grouped_matmul_drhs",
        num_warps=num_warps,
        num_stages=num_stages,
        M=m,
        K=k,
        N=n,
        G=num_groups,
        NUM_PID_K=num_pid_k,
        NUM_PID_N=num_pid_n,
        BK_OUT=bk_out,
        BN_OUT=bn_out,
        BM_RED=bm_red,
        GROUP_SIZE_K=_GROUP_SIZE_K,
        SPLIT_M=split_m,
        TRANSPOSE_RHS=bool(transpose_rhs),
        USE_IEEE_DOT=bool(use_ieee_dot),
        EVEN_K=(k % bk_out) == 0,
        EVEN_N=(n % bn_out) == 0,
    )
    if split_m > 1 and jnp.dtype(rhs_dtype) != jnp.float32:
        drhs = drhs.astype(jnp.dtype(rhs_dtype))
    return drhs


@functools.partial(jax.custom_vjp, nondiff_argnums=(5, 6, 7, 8, 9, 10))
def _grouped_matmul_triton_vjp(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    group_offset: jax.Array | None,
    existing_out: jax.Array | None,
    preferred_element_type: jnp.dtype,
    tiling: tuple[int, int, int] | None,
    transpose_rhs: bool,
    use_ieee_dot: bool,
    existing_out_dtype: jnp.dtype | None,
    fuse_act: str | None,
) -> jax.Array:
    """Differentiable Triton grouped matmul with static-only ``nondiff_argnums``."""
    _ = existing_out_dtype
    return grouped_matmul_triton_fwd(
        lhs,
        rhs,
        group_sizes,
        preferred_element_type=preferred_element_type,
        tiling=tiling,
        group_offset=group_offset,
        existing_out=existing_out,
        transpose_rhs=transpose_rhs,
        use_ieee_dot=use_ieee_dot,
        fuse_act=fuse_act,
    )


def _grouped_matmul_triton_fwd_rule(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    group_offset: jax.Array | None,
    existing_out: jax.Array | None,
    preferred_element_type: jnp.dtype,
    tiling: tuple[int, int, int] | None,
    transpose_rhs: bool,
    use_ieee_dot: bool,
    existing_out_dtype: jnp.dtype | None,
    fuse_act: str | None,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array | None, jax.Array | None]]:
    """Custom VJP forward rule; avoids retaining ``existing_out`` or ``relu2`` pre-act."""
    if fuse_act is None:
        out = grouped_matmul_triton_fwd(
            lhs,
            rhs,
            group_sizes,
            preferred_element_type=preferred_element_type,
            tiling=tiling,
            group_offset=group_offset,
            existing_out=existing_out,
            transpose_rhs=transpose_rhs,
            use_ieee_dot=use_ieee_dot,
            fuse_act=None,
        )
        return out, (lhs, rhs, group_sizes, group_offset, None)

    if fuse_act == "relu2" and existing_out_dtype is None:
        # y = relu(x)^2 >= 0 uniquely determines relu(x) = sqrt(y), so d/dx = 2*sqrt(y)
        # with zero extra pre-activation HBM allocation.
        out = grouped_matmul_triton_fwd(
            lhs,
            rhs,
            group_sizes,
            preferred_element_type=preferred_element_type,
            tiling=tiling,
            group_offset=group_offset,
            existing_out=None,
            transpose_rhs=transpose_rhs,
            use_ieee_dot=use_ieee_dot,
            fuse_act="relu2",
        )
        out = jax.ad_checkpoint.checkpoint_name(out, "moe_up_fwd")
        return out, (lhs, rhs, group_sizes, group_offset, out)

    pre = grouped_matmul_triton_fwd(
        lhs,
        rhs,
        group_sizes,
        preferred_element_type=lhs.dtype,
        tiling=tiling,
        group_offset=group_offset,
        existing_out=None,
        transpose_rhs=transpose_rhs,
        use_ieee_dot=use_ieee_dot,
        fuse_act=None,
    )
    pre = jax.ad_checkpoint.checkpoint_name(pre, "moe_up_fwd")
    out = _apply_fuse_act_jax(pre, fuse_act).astype(preferred_element_type)
    if existing_out is not None:
        out = (out.astype(jnp.float32) + existing_out.astype(preferred_element_type).astype(jnp.float32)).astype(
            preferred_element_type
        )
    return out, (lhs, rhs, group_sizes, group_offset, pre)


def _grouped_matmul_triton_bwd_rule(
    preferred_element_type: jnp.dtype,
    tiling: tuple[int, int, int] | None,
    transpose_rhs: bool,
    use_ieee_dot: bool,
    existing_out_dtype: jnp.dtype | None,
    fuse_act: str | None,
    residual: tuple[jax.Array, jax.Array, jax.Array, jax.Array | None, jax.Array | None],
    dout: jax.Array,
) -> tuple[jax.Array, jax.Array, None, None, jax.Array | None]:
    """Custom VJP backward rule computing ``(dlhs, drhs, None, None, dexisting_out)``."""
    _ = preferred_element_type, tiling
    lhs, rhs, group_sizes, group_offset, saved = residual
    if fuse_act is None:
        dout_cast = dout.astype(lhs.dtype)
    elif fuse_act == "relu2" and existing_out_dtype is None:
        assert saved is not None
        y_f32 = jnp.maximum(saved.astype(jnp.float32), 0.0)
        dout_cast = (dout.astype(jnp.float32) * (2.0 * jnp.sqrt(y_f32))).astype(lhs.dtype)
    else:
        assert saved is not None
        dout_cast = _fuse_act_bwd_from_pre_jax(saved, dout, fuse_act).astype(lhs.dtype)

    dlhs, group_starts, group_ends = _grouped_matmul_triton_fwd_impl(
        dout_cast,
        rhs,
        group_sizes,
        preferred_element_type=lhs.dtype,
        tiling=None,
        group_offset=group_offset,
        existing_out=None,
        transpose_rhs=not transpose_rhs,
        use_ieee_dot=use_ieee_dot,
        fuse_act=None,
        return_bounds=True,
    )
    drhs = grouped_matmul_triton_drhs(
        lhs,
        dout_cast,
        group_sizes,
        num_groups=int(rhs.shape[0]),
        rhs_dtype=rhs.dtype,
        group_offset=group_offset,
        transpose_rhs=transpose_rhs,
        use_ieee_dot=use_ieee_dot,
        group_bounds=(group_starts, group_ends),
    )
    dexisting_out = dout.astype(existing_out_dtype) if existing_out_dtype is not None else None
    return dlhs, drhs, None, None, dexisting_out


_grouped_matmul_triton_vjp.defvjp(_grouped_matmul_triton_fwd_rule, _grouped_matmul_triton_bwd_rule)


def grouped_matmul_triton(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    preferred_element_type: jnp.dtype,
    tiling: tuple[int, int, int] | None,
    group_offset: jax.Array | None,
    existing_out: jax.Array | None,
    transpose_rhs: bool,
    use_ieee_dot: bool,
    fuse_act: str | None = None,
) -> jax.Array:
    """Execute differentiable Triton grouped matmul via ``jax.custom_vjp``."""
    canonical_act, _, _ = _normalize_fuse_act(fuse_act)
    existing_out_dtype = jnp.dtype(existing_out.dtype) if existing_out is not None else None
    return _grouped_matmul_triton_vjp(
        lhs,
        rhs,
        jnp.asarray(group_sizes, dtype=jnp.int32),
        None if group_offset is None else jnp.asarray(group_offset, dtype=jnp.int32),
        existing_out,
        jnp.dtype(preferred_element_type),
        tiling,
        bool(transpose_rhs),
        bool(use_ieee_dot),
        existing_out_dtype,
        canonical_act,
    )


__all__ = (
    "_can_use_drhs_tma",
    "_grouped_matmul_drhs_kernel",
    "_grouped_matmul_drhs_persistent_kernel",
    "_grouped_matmul_drhs_tma_persistent_kernel",
    "_grouped_matmul_triton_vjp",
    "_select_drhs_split_m",
    "_select_drhs_tile",
    "grouped_matmul_triton",
    "grouped_matmul_triton_drhs",
)
