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

"""JAX glue, FFI caching, and ``custom_vjp`` for TileLang QSA block-gathered sparse attention."""

from __future__ import annotations

import math
import threading
from functools import partial

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import get_gpu_smem_budget_bytes, has_tilelang_ffi_support

from ._bwd_split_kernel import (
    INV_MAX_TILES,
    INV_TILE_K,
    inv_index_layout,
    make_qsa_block_sparse_bwd_dkv_prim_func,
    make_qsa_block_sparse_bwd_dq_dste_prim_func,
    make_qsa_inv_count_prim_func,
    make_qsa_inv_scan_prim_func,
    make_qsa_inv_scatter_prim_func,
)
from ._kernel import (
    _align_head_dim,
    _align_to,
    _next_pow2,
    make_qsa_block_sparse_bwd_delta_prim_func,
    make_qsa_block_sparse_bwd_fp32_prim_func,
    make_qsa_block_sparse_bwd_prim_func,
    make_qsa_block_sparse_cast_prim_func,
    make_qsa_block_sparse_fwd_fp32_prim_func,
    make_qsa_block_sparse_fwd_prim_func,
    make_qsa_block_sparse_zero_fill_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_SPARSE_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
_SPARSE_FAST_MATH_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
    "tl.enable_fast_math": True,
}


def _pass_configs_for_dtype(dtype) -> dict[str, bool]:
    """Enable fast-math SFU ``ex2.approx.ftz.f32`` for bf16/fp16; keep fp32 exact IEEE."""
    if jnp.dtype(dtype) in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16)):
        return _SPARSE_FAST_MATH_PASS_CONFIGS
    return _SPARSE_PASS_CONFIGS


_FWD_CACHE: dict[tuple, callable] = {}
_BWD_CACHE: dict[tuple, callable] = {}
_BWD_DQ_CACHE: dict[tuple, callable] = {}
_INV_COUNT_CACHE: dict[tuple, callable] = {}
_INV_SCAN_CACHE: dict[tuple, callable] = {}
_INV_SCATTER_CACHE: dict[tuple, callable] = {}
_BWD_DKV_CACHE: dict[tuple, callable] = {}
_DELTA_CACHE: dict[tuple, callable] = {}
_ZERO_FILL_CACHE: dict[tuple, callable] = {}
_CAST_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _pow2_div(x: int) -> int:
    """Largest power of two dividing positive integer ``x``."""
    v = max(1, int(x))
    return v & -v


def _max_mma_warps(m: int, n: int) -> int:
    """Maximum power-of-two warp count that evenly partitions an ``(m, n)`` MMA tile."""
    return _pow2_div(max(1, int(m) // 16)) * _pow2_div(max(1, int(n) // 16))


def _select_fwd_schedule(
    *,
    q_per_group: int,
    head_dim: int,
    value_dim: int,
    dtype,
) -> tuple[int, int, int, bool]:
    """Select SMEM-safe ``(block_h, block_n, threads, use_pingpong)`` for forward."""
    budget = get_gpu_smem_budget_bytes(hopper_blackwell=192 * 1024, ampere=152 * 1024, small_gpu=92 * 1024)
    if jnp.dtype(dtype) == jnp.dtype(jnp.float32):
        d_pad = _align_to(head_dim, 16)
        dv_pad = _align_to(value_dim, 16)
        bh = min(32, max(16, _next_pow2(q_per_group)))
        bn = 32 if max(d_pad, dv_pad) <= 128 else 16

        def _f32_fwd_smem(h_t: int, n_t: int) -> int:
            return (h_t * (d_pad + dv_pad) + n_t * (d_pad + dv_pad) + 2 * h_t * n_t) * 4 + 10 * 1024

        while _f32_fwd_smem(bh, bn) > budget and bn > 8:
            bn //= 2
        while _f32_fwd_smem(bh, bn) > budget and bh > 8:
            bh //= 2
        return bh, bn, 128, False

    d_pad = _align_head_dim(head_dim)
    dv_pad = _align_head_dim(value_dim)
    bh = min(64, max(16, _next_pow2(q_per_group)))
    bn = 64 if (max(d_pad, dv_pad) <= 256 and bh <= 32) else 32

    def _fwd_smem(h_t: int, n_t: int, pingpong: bool) -> int:
        k_stages = 2 if pingpong else 1
        return (h_t * d_pad + n_t * (k_stages * d_pad + dv_pad) + h_t * n_t) * 2 + 5 * 1024

    while _fwd_smem(bh, bn, False) > budget and bn > 16:
        bn //= 2
    while _fwd_smem(bh, bn, False) > budget and bh > 16:
        bh //= 2

    # Keep forward single-buffered (~78 KiB SMEM -> guaranteed 2 CTAs/SM on B300;
    # 2-stage K ping-pong at ~111 KiB + alignments spilled past 2-CTA/SM to 1 CTA/SM).
    use_pingpong = False

    max_warps = min(_max_mma_warps(bh, bn), _max_mma_warps(bh, dv_pad))
    desired_warps = 4 if (bn >= 64 or bh >= 32) else 2
    threads = max(32, min(desired_warps, max_warps) * 32)
    return bh, bn, threads, use_pingpong


def _select_bwd_schedule(
    *,
    q_per_group: int,
    head_dim: int,
    value_dim: int,
    has_ste: bool,
    dtype,
) -> tuple[int, int, int]:
    """Select SMEM-safe ``(block_h, block_n, threads)`` for fused backward."""
    budget = get_gpu_smem_budget_bytes(hopper_blackwell=192 * 1024, ampere=152 * 1024, small_gpu=92 * 1024)
    if jnp.dtype(dtype) == jnp.dtype(jnp.float32):
        d_pad = _align_to(head_dim, 16)
        dv_pad = _align_to(value_dim, 16)
        bh = min(16, max(16, _next_pow2(q_per_group)))
        bn = 32 if max(d_pad, dv_pad) <= 128 else 16

        def _f32_bwd_smem(h_t: int, n_t: int) -> int:
            return (h_t * (2 * d_pad + dv_pad) + n_t * (d_pad + dv_pad) + 2 * h_t * n_t) * 4 + 12 * 1024

        while _f32_bwd_smem(bh, bn) > budget and bn > 8:
            bn //= 2
        while _f32_bwd_smem(bh, bn) > budget and bh > 8:
            bh //= 2
        return bh, bn, 128

    d_pad = _align_head_dim(head_dim)
    dv_pad = _align_head_dim(value_dim)
    stage_d = max(d_pad, dv_pad)
    bh = min(32, max(16, _next_pow2(q_per_group)))
    bn = 64 if (stage_d <= 256 and bh <= 16) else 32

    def _bwd_smem(h_t: int, n_t: int) -> int:
        base = (h_t * (d_pad + dv_pad) + n_t * (d_pad + dv_pad) + 2 * h_t * n_t) * 2
        stage = n_t * stage_d * 4
        ste = (h_t * n_t * 4) if has_ste else 0
        return base + stage + ste + 10 * 1024

    while _bwd_smem(bh, bn) > budget and bn > 16:
        bn //= 2
    while _bwd_smem(bh, bn) > budget and bh > 16:
        bh //= 2

    max_warps = min(
        _max_mma_warps(bh, bn),
        _max_mma_warps(bh, d_pad),
        _max_mma_warps(bn, d_pad),
        _max_mma_warps(bn, dv_pad),
    )
    desired_warps = 4 if (bn >= 64 or bh >= 32) else 2
    threads = max(32, min(desired_warps, max_warps) * 32)
    return bh, bn, threads


def _select_bwd_dq_schedule(
    *,
    q_per_group: int,
    head_dim: int,
    value_dim: int,
    has_ste: bool,
    has_tails: bool,
) -> tuple[int, int, int]:
    """Select SMEM-safe ``(block_h, block_n, threads)`` for race-free ``bwd_dq_dste``."""
    budget = get_gpu_smem_budget_bytes(hopper_blackwell=192 * 1024, ampere=152 * 1024, small_gpu=92 * 1024)
    d_pad = _align_head_dim(head_dim)
    dv_pad = _align_head_dim(value_dim)
    bh = min(32, max(16, _next_pow2(q_per_group)))
    bn = 64 if (max(d_pad, dv_pad) <= 256 and bh <= 16) else 32

    def _dq_smem(h_t: int, n_t: int) -> int:
        base = (h_t * (d_pad + dv_pad) + n_t * (d_pad + dv_pad) + h_t * n_t) * 2
        ds_f32 = (h_t * n_t * 4) if (has_ste or has_tails) else 0
        p_f32 = (h_t * n_t * 4) if has_tails else 0
        return base + ds_f32 + p_f32 + 10 * 1024

    while _dq_smem(bh, bn) > budget and bn > 16:
        bn //= 2
    while _dq_smem(bh, bn) > budget and bh > 16:
        bh //= 2

    max_warps = min(_max_mma_warps(bh, bn), _max_mma_warps(bh, d_pad))
    desired_warps = 4 if (bn >= 64 or bh >= 32) else 2
    threads = max(32, min(desired_warps, max_warps) * 32)
    return bh, bn, threads


def _bwd_dkv_smem_bytes(*, block_m_qh: int, head_dim: int, value_dim: int) -> int:
    """Conservative SMEM footprint estimate (bytes) for 64-token ``bwd_dkv``."""
    bn_kv = INV_TILE_K
    d_pad = _align_head_dim(head_dim)
    dv_pad = _align_head_dim(value_dim)
    return (bn_kv * (d_pad + dv_pad) + block_m_qh * (d_pad + dv_pad) + 2 * block_m_qh * bn_kv) * 2 + 4 * 1024


def _select_bwd_dkv_schedule(*, head_dim: int, value_dim: int) -> tuple[int, int, bool]:
    """Select SMEM-safe ``(block_m_qh, threads, fits_smem)`` for zero-atomic KV-centric ``bwd_dkv``."""
    budget = get_gpu_smem_budget_bytes(hopper_blackwell=192 * 1024, ampere=152 * 1024, small_gpu=92 * 1024)
    bn_kv = INV_TILE_K
    d_pad = _align_head_dim(head_dim)
    dv_pad = _align_head_dim(value_dim)
    bm_qh = 64

    while _bwd_dkv_smem_bytes(block_m_qh=bm_qh, head_dim=head_dim, value_dim=value_dim) > budget and bm_qh > 16:
        bm_qh //= 2

    fits_smem = _bwd_dkv_smem_bytes(block_m_qh=bm_qh, head_dim=head_dim, value_dim=value_dim) <= budget
    max_warps = min(
        _max_mma_warps(bm_qh, bn_kv),
        _max_mma_warps(bn_kv, d_pad),
        _max_mma_warps(bn_kv, dv_pad),
    )
    desired_warps = 8 if bm_qh >= 64 else 4
    threads = max(32, min(desired_warps, max_warps) * 32)
    return bm_qh, threads, fits_smem


def _get_fwd_ffi(
    *,
    batch: int,
    q_len: int,
    kv_len: int,
    num_heads: int,
    num_kv_heads: int,
    idx_heads: int,
    head_dim: int,
    value_dim: int,
    k_blocks: int,
    block_size: int,
    tail_width: int,
    has_tails: bool,
    causal: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    has_q_phys: bool,
    has_key_valid: bool,
    has_segments: bool,
    softmax_scale: float,
    dtype,
    save_lse: bool,
):
    num_groups = math.lcm(idx_heads, num_kv_heads)
    q_per_group = num_heads // num_groups
    bh, bn, threads, use_pingpong = _select_fwd_schedule(
        q_per_group=q_per_group,
        head_dim=head_dim,
        value_dim=value_dim,
        dtype=dtype,
    )
    key = (
        batch,
        q_len,
        kv_len,
        num_heads,
        num_kv_heads,
        idx_heads,
        head_dim,
        value_dim,
        k_blocks,
        block_size,
        tail_width,
        bool(has_tails),
        bool(causal),
        bool(has_q_pos),
        bool(has_kv_pos),
        bool(has_q_phys),
        bool(has_key_valid),
        bool(has_segments),
        round(float(softmax_scale), 10),
        str(jnp.dtype(dtype)),
        bh,
        bn,
        threads,
        bool(use_pingpong),
        bool(save_lse),
    )
    with _LOCK:
        cached = _FWD_CACHE.get(key)
        if cached is not None:
            return cached
        if jnp.dtype(dtype) == jnp.dtype(jnp.float32):
            prim = make_qsa_block_sparse_fwd_fp32_prim_func(
                batch=batch,
                q_len=q_len,
                kv_len=kv_len,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                idx_heads=idx_heads,
                head_dim=head_dim,
                value_dim=value_dim,
                k_blocks=k_blocks,
                block_size=block_size,
                tail_width=tail_width,
                has_tails=has_tails,
                causal=causal,
                has_q_pos=has_q_pos,
                has_kv_pos=has_kv_pos,
                has_q_phys=has_q_phys,
                has_key_valid=has_key_valid,
                has_segments=has_segments,
                softmax_scale=softmax_scale,
                block_h=bh,
                block_n=bn,
                threads=threads,
                save_lse=save_lse,
            )
        else:
            prim = make_qsa_block_sparse_fwd_prim_func(
                batch=batch,
                q_len=q_len,
                kv_len=kv_len,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                idx_heads=idx_heads,
                head_dim=head_dim,
                value_dim=value_dim,
                k_blocks=k_blocks,
                block_size=block_size,
                tail_width=tail_width,
                has_tails=has_tails,
                causal=causal,
                has_q_pos=has_q_pos,
                has_kv_pos=has_kv_pos,
                has_q_phys=has_q_phys,
                has_key_valid=has_key_valid,
                has_segments=has_segments,
                softmax_scale=softmax_scale,
                dtype=dtype,
                block_h=bh,
                block_n=bn,
                threads=threads,
                save_lse=save_lse,
                use_pingpong=use_pingpong,
            )
        rows = batch * q_len
        lse_shape = (rows, num_heads) if save_lse else (1, 1)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((rows, num_heads, value_dim), dtype),
                jax.ShapeDtypeStruct(lse_shape, jnp.float32),
            ),
            name="ejk_tilelang_qsa_block_sparse_fwd",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_pass_configs_for_dtype(dtype),
        )
        _FWD_CACHE[key] = ffi
        return ffi


def _get_bwd_ffi(
    *,
    batch: int,
    q_len: int,
    kv_len: int,
    num_heads: int,
    num_kv_heads: int,
    idx_heads: int,
    head_dim: int,
    value_dim: int,
    k_blocks: int,
    block_size: int,
    tail_width: int,
    has_tails: bool,
    has_ste: bool,
    causal: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    has_q_phys: bool,
    has_key_valid: bool,
    has_segments: bool,
    softmax_scale: float,
    dtype,
):
    num_groups = math.lcm(idx_heads, num_kv_heads)
    q_per_group = num_heads // num_groups
    bh, bn, threads = _select_bwd_schedule(
        q_per_group=q_per_group,
        head_dim=head_dim,
        value_dim=value_dim,
        has_ste=has_ste,
        dtype=dtype,
    )
    key = (
        batch,
        q_len,
        kv_len,
        num_heads,
        num_kv_heads,
        idx_heads,
        head_dim,
        value_dim,
        k_blocks,
        block_size,
        tail_width,
        bool(has_tails),
        bool(has_ste),
        bool(causal),
        bool(has_q_pos),
        bool(has_kv_pos),
        bool(has_q_phys),
        bool(has_key_valid),
        bool(has_segments),
        round(float(softmax_scale), 10),
        str(jnp.dtype(dtype)),
        bh,
        bn,
        threads,
    )
    with _LOCK:
        cached = _BWD_CACHE.get(key)
        if cached is not None:
            return cached
        if jnp.dtype(dtype) == jnp.dtype(jnp.float32):
            prim = make_qsa_block_sparse_bwd_fp32_prim_func(
                batch=batch,
                q_len=q_len,
                kv_len=kv_len,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                idx_heads=idx_heads,
                head_dim=head_dim,
                value_dim=value_dim,
                k_blocks=k_blocks,
                block_size=block_size,
                tail_width=tail_width,
                has_tails=has_tails,
                has_ste=has_ste,
                causal=causal,
                has_q_pos=has_q_pos,
                has_kv_pos=has_kv_pos,
                has_q_phys=has_q_phys,
                has_key_valid=has_key_valid,
                has_segments=has_segments,
                softmax_scale=softmax_scale,
                block_h=bh,
                block_n=bn,
                threads=threads,
            )
        else:
            prim = make_qsa_block_sparse_bwd_prim_func(
                batch=batch,
                q_len=q_len,
                kv_len=kv_len,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                idx_heads=idx_heads,
                head_dim=head_dim,
                value_dim=value_dim,
                k_blocks=k_blocks,
                block_size=block_size,
                tail_width=tail_width,
                has_tails=has_tails,
                has_ste=has_ste,
                causal=causal,
                has_q_pos=has_q_pos,
                has_kv_pos=has_kv_pos,
                has_q_phys=has_q_phys,
                has_key_valid=has_key_valid,
                has_segments=has_segments,
                softmax_scale=softmax_scale,
                dtype=dtype,
                block_h=bh,
                block_n=bn,
                threads=threads,
            )
        rows = batch * q_len
        ste_active = bool(has_ste) and k_blocks > 0
        ste_shape = (rows, idx_heads, k_blocks) if ste_active else (1, 1, 1)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((rows, num_heads, head_dim), dtype),
                jax.ShapeDtypeStruct((batch, kv_len, num_kv_heads, head_dim), jnp.float32),
                jax.ShapeDtypeStruct((batch, kv_len, num_kv_heads, value_dim), jnp.float32),
                jax.ShapeDtypeStruct(ste_shape, jnp.float32),
            ),
            input_output_aliases={14: 1, 15: 2, 16: 3},
            name="ejk_tilelang_qsa_block_sparse_bwd",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_pass_configs_for_dtype(dtype),
        )
        _BWD_CACHE[key] = ffi
        return ffi


def _get_bwd_dq_dste_ffi(
    *,
    batch: int,
    q_len: int,
    kv_len: int,
    num_heads: int,
    num_kv_heads: int,
    idx_heads: int,
    head_dim: int,
    value_dim: int,
    k_blocks: int,
    block_size: int,
    tail_width: int,
    has_tails: bool,
    has_ste: bool,
    causal: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    has_q_phys: bool,
    has_key_valid: bool,
    has_segments: bool,
    softmax_scale: float,
    dtype,
):
    num_groups = math.lcm(idx_heads, num_kv_heads)
    q_per_group = num_heads // num_groups
    bh, bn, threads = _select_bwd_dq_schedule(
        q_per_group=q_per_group,
        head_dim=head_dim,
        value_dim=value_dim,
        has_ste=has_ste,
        has_tails=has_tails,
    )
    key = (
        batch,
        q_len,
        kv_len,
        num_heads,
        num_kv_heads,
        idx_heads,
        head_dim,
        value_dim,
        k_blocks,
        block_size,
        tail_width,
        bool(has_tails),
        bool(has_ste),
        bool(causal),
        bool(has_q_pos),
        bool(has_kv_pos),
        bool(has_q_phys),
        bool(has_key_valid),
        bool(has_segments),
        round(float(softmax_scale), 10),
        str(jnp.dtype(dtype)),
        bh,
        bn,
        threads,
    )
    with _LOCK:
        cached = _BWD_DQ_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_qsa_block_sparse_bwd_dq_dste_prim_func(
            batch=batch,
            q_len=q_len,
            kv_len=kv_len,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            idx_heads=idx_heads,
            head_dim=head_dim,
            value_dim=value_dim,
            k_blocks=k_blocks,
            block_size=block_size,
            tail_width=tail_width,
            has_tails=has_tails,
            has_ste=has_ste,
            causal=causal,
            has_q_pos=has_q_pos,
            has_kv_pos=has_kv_pos,
            has_q_phys=has_q_phys,
            has_key_valid=has_key_valid,
            has_segments=has_segments,
            softmax_scale=softmax_scale,
            dtype=dtype,
            block_h=bh,
            block_n=bn,
            threads=threads,
        )
        rows = batch * q_len
        tails_active = bool(has_tails) and int(tail_width) > 0
        ste_active = bool(has_ste) and k_blocks > 0
        dk_shape = (batch, kv_len, num_kv_heads, head_dim) if tails_active else (1, 1, 1, 1)
        dv_shape = (batch, kv_len, num_kv_heads, value_dim) if tails_active else (1, 1, 1, 1)
        ste_shape = (rows, idx_heads, k_blocks) if ste_active else (1, 1, 1)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((rows, num_heads, head_dim), dtype),
                jax.ShapeDtypeStruct(dk_shape, jnp.float32),
                jax.ShapeDtypeStruct(dv_shape, jnp.float32),
                jax.ShapeDtypeStruct(ste_shape, jnp.float32),
            ),
            input_output_aliases={14: 1, 15: 2, 16: 3},
            name="ejk_tilelang_qsa_block_sparse_bwd_dq_dste",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_pass_configs_for_dtype(dtype),
        )
        _BWD_DQ_CACHE[key] = ffi
        return ffi


def _get_inv_count_ffi(
    *,
    batch: int,
    q_len: int,
    kv_len: int,
    idx_heads: int,
    k_blocks: int,
    block_size: int,
    causal: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    has_q_phys: bool,
    has_segments: bool,
):
    tiles, num_chunks, _qc, _mp = inv_index_layout(q_len, kv_len, k_blocks, block_size)
    key = (
        batch,
        q_len,
        kv_len,
        idx_heads,
        k_blocks,
        block_size,
        bool(causal),
        bool(has_q_pos),
        bool(has_kv_pos),
        bool(has_q_phys),
        bool(has_segments),
    )
    with _LOCK:
        cached = _INV_COUNT_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_qsa_inv_count_prim_func(
            batch=batch,
            q_len=q_len,
            kv_len=kv_len,
            idx_heads=idx_heads,
            k_blocks=k_blocks,
            block_size=block_size,
            causal=causal,
            has_q_pos=has_q_pos,
            has_kv_pos=has_kv_pos,
            has_q_phys=has_q_phys,
            has_segments=has_segments,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch * idx_heads, num_chunks, tiles), jnp.int32),
            name="ejk_tilelang_qsa_inv_count",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_SPARSE_PASS_CONFIGS,
        )
        _INV_COUNT_CACHE[key] = ffi
        return ffi


def _get_inv_scan_ffi(*, batch_idx: int, num_chunks: int, tiles: int):
    key = (int(batch_idx), int(num_chunks), int(tiles))
    with _LOCK:
        cached = _INV_SCAN_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_qsa_inv_scan_prim_func(batch_idx=batch_idx, num_chunks=num_chunks, tiles=tiles)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch_idx, tiles + 1), jnp.int32),
                jax.ShapeDtypeStruct((batch_idx, num_chunks, tiles), jnp.int32),
            ),
            name="ejk_tilelang_qsa_inv_scan",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_SPARSE_PASS_CONFIGS,
        )
        _INV_SCAN_CACHE[key] = ffi
        return ffi


def _get_inv_scatter_ffi(
    *,
    batch: int,
    q_len: int,
    kv_len: int,
    idx_heads: int,
    k_blocks: int,
    block_size: int,
    causal: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    has_q_phys: bool,
    has_segments: bool,
):
    _tiles, _nc, _qc, max_pairs = inv_index_layout(q_len, kv_len, k_blocks, block_size)
    key = (
        batch,
        q_len,
        kv_len,
        idx_heads,
        k_blocks,
        block_size,
        bool(causal),
        bool(has_q_pos),
        bool(has_kv_pos),
        bool(has_q_phys),
        bool(has_segments),
    )
    with _LOCK:
        cached = _INV_SCATTER_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_qsa_inv_scatter_prim_func(
            batch=batch,
            q_len=q_len,
            kv_len=kv_len,
            idx_heads=idx_heads,
            k_blocks=k_blocks,
            block_size=block_size,
            causal=causal,
            has_q_pos=has_q_pos,
            has_kv_pos=has_kv_pos,
            has_q_phys=has_q_phys,
            has_segments=has_segments,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch * idx_heads, max_pairs), jnp.int32),
                jax.ShapeDtypeStruct((batch * idx_heads, max_pairs), jnp.int64),
            ),
            name="ejk_tilelang_qsa_inv_scatter",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_SPARSE_PASS_CONFIGS,
        )
        _INV_SCATTER_CACHE[key] = ffi
        return ffi


def _get_bwd_dkv_ffi(
    *,
    batch: int,
    q_len: int,
    kv_len: int,
    num_heads: int,
    num_kv_heads: int,
    idx_heads: int,
    head_dim: int,
    value_dim: int,
    max_pairs: int,
    has_tails: bool,
    causal: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    has_q_phys: bool,
    has_key_valid: bool,
    has_segments: bool,
    softmax_scale: float,
    dtype,
):
    bm_qh, threads, _fits = _select_bwd_dkv_schedule(head_dim=head_dim, value_dim=value_dim)
    key = (
        batch,
        q_len,
        kv_len,
        num_heads,
        num_kv_heads,
        idx_heads,
        head_dim,
        value_dim,
        max_pairs,
        bool(has_tails),
        bool(causal),
        bool(has_q_pos),
        bool(has_kv_pos),
        bool(has_q_phys),
        bool(has_key_valid),
        bool(has_segments),
        round(float(softmax_scale), 10),
        str(jnp.dtype(dtype)),
        bm_qh,
        threads,
    )
    with _LOCK:
        cached = _BWD_DKV_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_qsa_block_sparse_bwd_dkv_prim_func(
            batch=batch,
            q_len=q_len,
            kv_len=kv_len,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            idx_heads=idx_heads,
            head_dim=head_dim,
            value_dim=value_dim,
            max_pairs=max_pairs,
            has_tails=has_tails,
            causal=causal,
            has_q_pos=has_q_pos,
            has_kv_pos=has_kv_pos,
            has_q_phys=has_q_phys,
            has_key_valid=has_key_valid,
            has_segments=has_segments,
            softmax_scale=softmax_scale,
            dtype=dtype,
            block_m_qh=bm_qh,
            threads=threads,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, kv_len, num_kv_heads, head_dim), jnp.float32),
                jax.ShapeDtypeStruct((batch, kv_len, num_kv_heads, value_dim), jnp.float32),
            ),
            input_output_aliases={15: 0, 16: 1},
            name="ejk_tilelang_qsa_block_sparse_bwd_dkv",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_pass_configs_for_dtype(dtype),
        )
        _BWD_DKV_CACHE[key] = ffi
        return ffi


def _get_delta_ffi(num_rows: int, num_heads: int, value_dim: int, dtype):
    key = (num_rows, num_heads, value_dim, str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _DELTA_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_qsa_block_sparse_bwd_delta_prim_func(
            num_rows=num_rows,
            num_heads=num_heads,
            value_dim=value_dim,
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((num_rows, num_heads), jnp.float32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _DELTA_CACHE[key] = ffi
        return ffi


def _get_zero_fill_ffi(n_elems: int, anchor_dtype):
    key = (int(n_elems), str(jnp.dtype(anchor_dtype)))
    with _LOCK:
        cached = _ZERO_FILL_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_qsa_block_sparse_zero_fill_prim_func(n_elems=int(n_elems), anchor_dtype=anchor_dtype)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((int(n_elems),), jnp.float32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _ZERO_FILL_CACHE[key] = ffi
        return ffi


def _get_cast_ffi(n_elems: int, in_dtype, out_dtype):
    key = (int(n_elems), str(jnp.dtype(in_dtype)), str(jnp.dtype(out_dtype)))
    with _LOCK:
        cached = _CAST_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_qsa_block_sparse_cast_prim_func(n_elems=int(n_elems), in_dtype=in_dtype, out_dtype=out_dtype)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((int(n_elems),), out_dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CAST_CACHE[key] = ffi
        return ffi


def _zero_f32(anchor: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    n_elems = 1
    for dim in shape:
        n_elems *= int(dim)
    a1 = anchor.reshape(-1)[0:1]
    return _get_zero_fill_ffi(n_elems, a1.dtype)(a1).reshape(shape)


def _cast_flat(x: jax.Array, out_dtype) -> jax.Array:
    if jnp.dtype(x.dtype) == jnp.dtype(out_dtype):
        return x
    n_elems = 1
    for dim in x.shape:
        n_elems *= int(dim)
    return _get_cast_ffi(n_elems, x.dtype, out_dtype)(x.reshape(n_elems)).reshape(x.shape)


def _to_row_idx_layout(arr: jax.Array, batch: int, idx_heads: int, q_len: int, width: int) -> jax.Array:
    """Convert ``[B, Hidx, Q, W]`` to ``[B * Q, Hidx, W]`` (zero-copy when ``Hidx == 1``)."""
    if idx_heads == 1:
        return arr.reshape(batch * q_len, 1, width)
    return jnp.swapaxes(arr, 1, 2).reshape(batch * q_len, idx_heads, width)


def _from_row_idx_layout(arr: jax.Array, batch: int, idx_heads: int, q_len: int, width: int) -> jax.Array:
    """Convert ``[B * Q, Hidx, W]`` back to ``[B, Hidx, Q, W]`` (zero-copy when ``Hidx == 1``)."""
    if idx_heads == 1:
        return arr.reshape(batch, 1, q_len, width)
    return jnp.swapaxes(arr.reshape(batch, q_len, idx_heads, width), 1, 2)


@partial(
    jax.custom_vjp,
    nondiff_argnums=(12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24),
)
def _qsa_block_sparse_core(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    selected_block_scores: jax.Array | None,
    blk_starts_3d: jax.Array,
    tail_3d: jax.Array,
    q_pos_1d: jax.Array,
    kv_pos_2d: jax.Array,
    q_phys_1d: jax.Array,
    key_valid_2d: jax.Array,
    q_seg_1d: jax.Array,
    kv_seg_2d: jax.Array,
    k_blocks: int,
    block_size: int,
    tail_width: int,
    has_tails: bool,
    has_ste: bool,
    ste_dtype,
    causal: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    has_q_phys: bool,
    has_key_valid: bool,
    has_segments: bool,
    softmax_scale: float,
) -> jax.Array:
    _ = (selected_block_scores, has_ste, ste_dtype)
    b, q_len, hq, d = (int(x) for x in query.shape)
    _, kv_len, hkv, _ = (int(x) for x in key.shape)
    dv = int(value.shape[-1])
    idx_heads = int(blk_starts_3d.shape[1])
    fwd_ffi = _get_fwd_ffi(
        batch=b,
        q_len=q_len,
        kv_len=kv_len,
        num_heads=hq,
        num_kv_heads=hkv,
        idx_heads=idx_heads,
        head_dim=d,
        value_dim=dv,
        k_blocks=k_blocks,
        block_size=block_size,
        tail_width=tail_width,
        has_tails=has_tails,
        causal=causal,
        has_q_pos=has_q_pos,
        has_kv_pos=has_kv_pos,
        has_q_phys=has_q_phys,
        has_key_valid=has_key_valid,
        has_segments=has_segments,
        softmax_scale=softmax_scale,
        dtype=query.dtype,
        save_lse=False,
    )
    out_3d, _ = fwd_ffi(
        query.reshape(b * q_len, hq, d),
        key,
        value,
        blk_starts_3d,
        tail_3d,
        q_pos_1d,
        kv_pos_2d,
        q_phys_1d,
        key_valid_2d,
        q_seg_1d,
        kv_seg_2d,
    )
    out_3d = jax.ad_checkpoint.checkpoint_name(out_3d, "attn_fwd_out")
    return out_3d.reshape(b, q_len, hq, dv)


def _qsa_block_sparse_core_fwd(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    selected_block_scores: jax.Array | None,
    blk_starts_3d: jax.Array,
    tail_3d: jax.Array,
    q_pos_1d: jax.Array,
    kv_pos_2d: jax.Array,
    q_phys_1d: jax.Array,
    key_valid_2d: jax.Array,
    q_seg_1d: jax.Array,
    kv_seg_2d: jax.Array,
    k_blocks: int,
    block_size: int,
    tail_width: int,
    has_tails: bool,
    has_ste: bool,
    ste_dtype,
    causal: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    has_q_phys: bool,
    has_key_valid: bool,
    has_segments: bool,
    softmax_scale: float,
):
    _ = (selected_block_scores, has_ste, ste_dtype)
    b, q_len, hq, d = (int(x) for x in query.shape)
    _, kv_len, hkv, _ = (int(x) for x in key.shape)
    dv = int(value.shape[-1])
    idx_heads = int(blk_starts_3d.shape[1])
    fwd_ffi = _get_fwd_ffi(
        batch=b,
        q_len=q_len,
        kv_len=kv_len,
        num_heads=hq,
        num_kv_heads=hkv,
        idx_heads=idx_heads,
        head_dim=d,
        value_dim=dv,
        k_blocks=k_blocks,
        block_size=block_size,
        tail_width=tail_width,
        has_tails=has_tails,
        causal=causal,
        has_q_pos=has_q_pos,
        has_kv_pos=has_kv_pos,
        has_q_phys=has_q_phys,
        has_key_valid=has_key_valid,
        has_segments=has_segments,
        softmax_scale=softmax_scale,
        dtype=query.dtype,
        save_lse=True,
    )
    out_3d, lse_2d = fwd_ffi(
        query.reshape(b * q_len, hq, d),
        key,
        value,
        blk_starts_3d,
        tail_3d,
        q_pos_1d,
        kv_pos_2d,
        q_phys_1d,
        key_valid_2d,
        q_seg_1d,
        kv_seg_2d,
    )
    out_3d = jax.ad_checkpoint.checkpoint_name(out_3d, "attn_fwd_out")
    lse_2d = jax.ad_checkpoint.checkpoint_name(lse_2d, "attn_fwd_lse")
    out = out_3d.reshape(b, q_len, hq, dv)
    residuals = (
        query,
        key,
        value,
        blk_starts_3d,
        tail_3d,
        q_pos_1d,
        kv_pos_2d,
        q_phys_1d,
        key_valid_2d,
        q_seg_1d,
        kv_seg_2d,
        out_3d,
        lse_2d,
    )
    return out, residuals


def _qsa_block_sparse_core_bwd(
    k_blocks: int,
    block_size: int,
    tail_width: int,
    has_tails: bool,
    has_ste: bool,
    ste_dtype,
    causal: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    has_q_phys: bool,
    has_key_valid: bool,
    has_segments: bool,
    softmax_scale: float,
    residuals,
    do: jax.Array,
):
    (
        query,
        key,
        value,
        blk_starts_3d,
        tail_3d,
        q_pos_1d,
        kv_pos_2d,
        q_phys_1d,
        key_valid_2d,
        q_seg_1d,
        kv_seg_2d,
        out_3d,
        lse_2d,
    ) = residuals
    b, q_len, hq, d = (int(x) for x in query.shape)
    _, kv_len, hkv, _ = (int(x) for x in key.shape)
    dv = int(value.shape[-1])
    idx_heads = int(blk_starts_3d.shape[1])
    rows = b * q_len
    ste_active = bool(has_ste) and k_blocks > 0

    do_t = _cast_flat(do, query.dtype).reshape(rows, hq, dv)
    delta_2d = _get_delta_ffi(rows, hq, dv, query.dtype)(out_3d, do_t)
    q_3d = query.reshape(rows, hq, d)
    tiles = (kv_len + INV_TILE_K - 1) // INV_TILE_K
    _bm_dkv, _thr_dkv, dkv_fits_smem = _select_bwd_dkv_schedule(head_dim=d, value_dim=dv)
    use_split_bwd = (
        (jnp.dtype(query.dtype) != jnp.dtype(jnp.float32))
        and (k_blocks > 0)
        and (tiles <= INV_MAX_TILES)
        and dkv_fits_smem
    )

    if use_split_bwd:
        num_groups = math.lcm(idx_heads, hkv)
        kv_repeat = num_groups // hkv
        tails_active = bool(has_tails) and int(tail_width) > 0
        need_zero_dkv = tails_active or (kv_repeat > 1)
        dk_init = (
            _zero_f32(key, (b, kv_len, hkv, d)) if need_zero_dkv else jnp.empty((b, kv_len, hkv, d), dtype=jnp.float32)
        )
        dv_init = (
            _zero_f32(value, (b, kv_len, hkv, dv))
            if need_zero_dkv
            else jnp.empty((b, kv_len, hkv, dv), dtype=jnp.float32)
        )
        dk_dq_in = dk_init if tails_active else jnp.empty((1, 1, 1, 1), dtype=jnp.float32)
        dv_dq_in = dv_init if tails_active else jnp.empty((1, 1, 1, 1), dtype=jnp.float32)
        zero_dste = (
            _zero_f32(key, (rows, idx_heads, k_blocks)) if ste_active else jnp.empty((1, 1, 1), dtype=jnp.float32)
        )

        dq_dste_ffi = _get_bwd_dq_dste_ffi(
            batch=b,
            q_len=q_len,
            kv_len=kv_len,
            num_heads=hq,
            num_kv_heads=hkv,
            idx_heads=idx_heads,
            head_dim=d,
            value_dim=dv,
            k_blocks=k_blocks,
            block_size=block_size,
            tail_width=tail_width,
            has_tails=tails_active,
            has_ste=ste_active,
            causal=causal,
            has_q_pos=has_q_pos,
            has_kv_pos=has_kv_pos,
            has_q_phys=has_q_phys,
            has_key_valid=has_key_valid,
            has_segments=has_segments,
            softmax_scale=softmax_scale,
            dtype=query.dtype,
        )
        dq_3d, dk_tail_f32, dv_tail_f32, dste_f32 = dq_dste_ffi(
            q_3d,
            key,
            value,
            do_t,
            lse_2d,
            delta_2d,
            blk_starts_3d,
            tail_3d,
            q_pos_1d,
            kv_pos_2d,
            q_phys_1d,
            key_valid_2d,
            q_seg_1d,
            kv_seg_2d,
            dk_dq_in,
            dv_dq_in,
            zero_dste,
        )

        tiles_i, num_chunks_i, _qc, max_pairs_i = inv_index_layout(q_len, kv_len, k_blocks, block_size)
        inv_count_ffi = _get_inv_count_ffi(
            batch=b,
            q_len=q_len,
            kv_len=kv_len,
            idx_heads=idx_heads,
            k_blocks=k_blocks,
            block_size=block_size,
            causal=causal,
            has_q_pos=has_q_pos,
            has_kv_pos=has_kv_pos,
            has_q_phys=has_q_phys,
            has_segments=has_segments,
        )
        chunk_counts = inv_count_ffi(blk_starts_3d, q_pos_1d, q_phys_1d, q_seg_1d)
        inv_scan_ffi = _get_inv_scan_ffi(batch_idx=b * idx_heads, num_chunks=num_chunks_i, tiles=tiles_i)
        tile_offsets, chunk_offsets = inv_scan_ffi(chunk_counts)
        inv_scatter_ffi = _get_inv_scatter_ffi(
            batch=b,
            q_len=q_len,
            kv_len=kv_len,
            idx_heads=idx_heads,
            k_blocks=k_blocks,
            block_size=block_size,
            causal=causal,
            has_q_pos=has_q_pos,
            has_kv_pos=has_kv_pos,
            has_q_phys=has_q_phys,
            has_segments=has_segments,
        )
        inv_q_idx, inv_mask = inv_scatter_ffi(blk_starts_3d, q_pos_1d, q_phys_1d, q_seg_1d, chunk_offsets)

        dk_dkv_in = dk_tail_f32 if tails_active else dk_init
        dv_dkv_in = dv_tail_f32 if tails_active else dv_init
        bwd_dkv_ffi = _get_bwd_dkv_ffi(
            batch=b,
            q_len=q_len,
            kv_len=kv_len,
            num_heads=hq,
            num_kv_heads=hkv,
            idx_heads=idx_heads,
            head_dim=d,
            value_dim=dv,
            max_pairs=max_pairs_i,
            has_tails=tails_active,
            causal=causal,
            has_q_pos=has_q_pos,
            has_kv_pos=has_kv_pos,
            has_q_phys=has_q_phys,
            has_key_valid=has_key_valid,
            has_segments=has_segments,
            softmax_scale=softmax_scale,
            dtype=query.dtype,
        )
        dk_f32, dv_f32 = bwd_dkv_ffi(
            q_3d,
            key,
            value,
            do_t,
            lse_2d,
            delta_2d,
            tile_offsets,
            inv_q_idx,
            inv_mask,
            q_pos_1d,
            kv_pos_2d,
            q_phys_1d,
            key_valid_2d,
            q_seg_1d,
            kv_seg_2d,
            dk_dkv_in,
            dv_dkv_in,
        )
    else:
        zero_dk = _zero_f32(key, (b, kv_len, hkv, d))
        zero_dv = _zero_f32(value, (b, kv_len, hkv, dv))
        zero_dste = _zero_f32(key, (rows, idx_heads, k_blocks) if ste_active else (1, 1, 1))

        bwd_ffi = _get_bwd_ffi(
            batch=b,
            q_len=q_len,
            kv_len=kv_len,
            num_heads=hq,
            num_kv_heads=hkv,
            idx_heads=idx_heads,
            head_dim=d,
            value_dim=dv,
            k_blocks=k_blocks,
            block_size=block_size,
            tail_width=tail_width,
            has_tails=has_tails,
            has_ste=ste_active,
            causal=causal,
            has_q_pos=has_q_pos,
            has_kv_pos=has_kv_pos,
            has_q_phys=has_q_phys,
            has_key_valid=has_key_valid,
            has_segments=has_segments,
            softmax_scale=softmax_scale,
            dtype=query.dtype,
        )
        dq_3d, dk_f32, dv_f32, dste_f32 = bwd_ffi(
            q_3d,
            key,
            value,
            do_t,
            lse_2d,
            delta_2d,
            blk_starts_3d,
            tail_3d,
            q_pos_1d,
            kv_pos_2d,
            q_phys_1d,
            key_valid_2d,
            q_seg_1d,
            kv_seg_2d,
            zero_dk,
            zero_dv,
            zero_dste,
        )
    dq = dq_3d.reshape(b, q_len, hq, d)
    dk = _cast_flat(dk_f32, key.dtype)
    dv_out = _cast_flat(dv_f32, value.dtype)
    if has_ste:
        if k_blocks > 0:
            dste_4d = _from_row_idx_layout(dste_f32, b, idx_heads, q_len, k_blocks)
            dste = _cast_flat(dste_4d, ste_dtype)
        else:
            dste = jnp.empty((b, idx_heads, q_len, 0), dtype=ste_dtype)
    else:
        dste = None
    return dq, dk, dv_out, dste, None, None, None, None, None, None, None, None


_qsa_block_sparse_core.defvjp(_qsa_block_sparse_core_fwd, _qsa_block_sparse_core_bwd)


def qsa_block_sparse_attention_tilelang(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    block_starts: jax.Array,
    selected_block_scores: jax.Array | None = None,
    tail_indices: jax.Array | None = None,
    q_positions: jax.Array | None = None,
    kv_positions: jax.Array | None = None,
    q_phys_indices: jax.Array | None = None,
    key_valid: jax.Array | None = None,
    q_segment_ids: jax.Array | None = None,
    kv_segment_ids: jax.Array | None = None,
    *,
    block_size: int,
    softmax_scale: float | None = None,
    causal: bool = True,
) -> jax.Array:
    """Execute differentiable native TileLang QSA block-gathered sparse attention."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang qsa_block_sparse_attention requires both `tilelang` and `jax_tvm_ffi`.")

    b, q_len, hq, d = (int(x) for x in query.shape)
    _, kv_len, _hkv, _ = (int(x) for x in key.shape)
    dv = int(value.shape[-1])
    _, idx_heads, _, k_blocks = (int(x) for x in block_starts.shape)
    if b == 0 or q_len == 0 or kv_len == 0:
        return jnp.empty((b, q_len, hq, dv), dtype=query.dtype)

    rows = b * q_len
    scale = float(d**-0.5 if softmax_scale is None else softmax_scale)

    blk_i32 = jax.lax.stop_gradient(block_starts.astype(jnp.int32))
    if k_blocks > 0:
        blk_starts_3d = _to_row_idx_layout(blk_i32, b, idx_heads, q_len, k_blocks)
    else:
        blk_starts_3d = jnp.empty((rows, idx_heads, 1), dtype=jnp.int32)

    has_tails = (tail_indices is not None) and (int(tail_indices.shape[-1]) > 0)
    if has_tails:
        tail_width = int(tail_indices.shape[-1])
        tail_i32 = jax.lax.stop_gradient(tail_indices.astype(jnp.int32))
        tail_3d = _to_row_idx_layout(tail_i32, b, idx_heads, q_len, tail_width)
    else:
        tail_width = 0
        tail_3d = jnp.empty((1, 1, 1), dtype=jnp.int32)

    has_q_pos = q_positions is not None
    q_pos_1d = (
        jax.lax.stop_gradient(q_positions.astype(jnp.int32).reshape(rows))
        if has_q_pos
        else jnp.empty((1,), dtype=jnp.int32)
    )

    has_kv_pos = has_q_pos and (kv_positions is not None)
    kv_pos_2d = (
        jax.lax.stop_gradient(kv_positions.astype(jnp.int32)) if has_kv_pos else jnp.empty((1, 1), dtype=jnp.int32)
    )

    has_q_phys = q_phys_indices is not None
    q_phys_1d = (
        jax.lax.stop_gradient(q_phys_indices.astype(jnp.int32).reshape(rows))
        if has_q_phys
        else jnp.empty((1,), dtype=jnp.int32)
    )

    has_key_valid = key_valid is not None
    key_valid_2d = (
        jax.lax.stop_gradient(key_valid.astype(jnp.int32)) if has_key_valid else jnp.empty((1, 1), dtype=jnp.int32)
    )

    eff_kv_seg = q_segment_ids if (q_segment_ids is not None and kv_segment_ids is None) else kv_segment_ids
    has_segments = (q_segment_ids is not None) and (eff_kv_seg is not None)
    if has_segments:
        q_seg_1d = jax.lax.stop_gradient(q_segment_ids.astype(jnp.int32).reshape(rows))
        kv_seg_2d = jax.lax.stop_gradient(eff_kv_seg.astype(jnp.int32))
    else:
        q_seg_1d = jnp.empty((1,), dtype=jnp.int32)
        kv_seg_2d = jnp.empty((1, 1), dtype=jnp.int32)

    has_ste = selected_block_scores is not None
    ste_dtype = jnp.dtype(selected_block_scores.dtype) if has_ste else jnp.dtype(jnp.float32)

    return _qsa_block_sparse_core(
        query,
        key,
        value,
        selected_block_scores,
        blk_starts_3d,
        tail_3d,
        q_pos_1d,
        kv_pos_2d,
        q_phys_1d,
        key_valid_2d,
        q_seg_1d,
        kv_seg_2d,
        int(k_blocks),
        int(block_size),
        int(tail_width),
        bool(has_tails),
        bool(has_ste),
        ste_dtype,
        bool(causal),
        bool(has_q_pos),
        bool(has_kv_pos),
        bool(has_q_phys),
        bool(has_key_valid),
        bool(has_segments),
        scale,
    )


__all__ = (
    "_select_bwd_schedule",
    "_select_fwd_schedule",
    "qsa_block_sparse_attention_tilelang",
)
