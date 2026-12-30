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

"""JAX glue, FFI caching, and ``custom_vjp`` for TileLang QSA block top-k selection."""

from __future__ import annotations

import math
import threading
from functools import partial

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import (
    get_gpu_compute_capability,
    get_gpu_smem_budget_bytes,
    has_tilelang_ffi_support,
)

from ._kernel import (
    TOPK_GRP_P,
    TOPK_MAX_GROUPS,
    _align_head_dim,
    _align_to,
    _dtype_str,
    make_qsa_block_topk_bwd_dk_prim_func,
    make_qsa_block_topk_bwd_dq_prim_func,
    make_qsa_block_topk_bwd_warp_fp32_prim_func,
    make_qsa_block_topk_cast_prim_func,
    make_qsa_block_topk_inv_count_prim_func,
    make_qsa_block_topk_inv_scan_prim_func,
    make_qsa_block_topk_inv_scatter_prim_func,
    make_qsa_block_topk_radix_select_prim_func,
    make_qsa_block_topk_score_sm100_tmem_prim_func,
    make_qsa_block_topk_select_bwd_prim_func,
    make_qsa_block_topk_select_fwd_prim_func,
    make_qsa_block_topk_zero_fill_prim_func,
    topk_bwd_inv_layout,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_TOPK_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
_TOPK_FAST_MATH_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
    "tl.enable_fast_math": True,
}
_SM100_TMEM_PASS_CONFIGS: dict[str, bool] = {}
_SM100_TMEM_FAST_MATH_PASS_CONFIGS: dict[str, bool] = {"tl.enable_fast_math": True}

_FWD_CACHE: dict[tuple, callable] = {}
_FWD_SCORE_SM100_CACHE: dict[tuple, callable] = {}
_FWD_RADIX_CACHE: dict[tuple, callable] = {}
_BWD_CACHE: dict[tuple, callable] = {}
_BWD_WARP_FP32_CACHE: dict[tuple, callable] = {}
_BWD_DQ_CACHE: dict[tuple, callable] = {}
_BWD_INV_COUNT_CACHE: dict[tuple, callable] = {}
_BWD_INV_SCAN_CACHE: dict[tuple, callable] = {}
_BWD_INV_SCATTER_CACHE: dict[tuple, callable] = {}
_BWD_DK_CACHE: dict[tuple, callable] = {}
_ZERO_FILL_CACHE: dict[tuple, callable] = {}
_CAST_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _is_sm100_tmem_gpu() -> bool:
    """Return True on datacenter Blackwell SM100/SM103 GPUs supporting TMEM + ``tcgen05``."""
    cc = get_gpu_compute_capability()
    return cc is not None and 100 <= cc < 120


def _sm100_pass_configs_for_dtypes(q_dtype, k_dtype) -> dict[str, bool]:
    low = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
    if jnp.dtype(q_dtype) in low and jnp.dtype(k_dtype) in low:
        return _SM100_TMEM_FAST_MATH_PASS_CONFIGS
    return _SM100_TMEM_PASS_CONFIGS


def _pass_configs_for_dtypes(q_dtype, k_dtype) -> dict[str, bool]:
    """Enable fast-math SFU ops for bf16/fp16 while keeping float32 exact IEEE."""
    low = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
    if jnp.dtype(q_dtype) in low and jnp.dtype(k_dtype) in low:
        return _TOPK_FAST_MATH_PASS_CONFIGS
    return _TOPK_PASS_CONFIGS


def _pow2_div(x: int) -> int:
    v = max(1, int(x))
    return v & -v


def _max_mma_warps(m: int, n: int) -> int:
    return _pow2_div(max(1, int(m) // 16)) * _pow2_div(max(1, int(n) // 16))


def _select_fwd_schedule(
    *,
    num_heads: int,
    head_dim: int,
    k_pick: int,
    q_dtype,
    k_dtype,
) -> tuple[int, int, int, int]:
    """Select SMEM-safe ``(block_q, p_chunk, block_p, k_extra)`` for deferred-flush top-k."""
    q_ts = _dtype_str(q_dtype)
    k_ts = _dtype_str(k_dtype)
    n_d_slices = 1 if head_dim <= 128 else 2
    d_tile = _align_to(head_dim, 16) if n_d_slices == 1 else 128
    d_aligned = (head_dim == d_tile) if n_d_slices == 1 else (head_dim == 256)
    exact_native = (q_ts == k_ts) and (q_ts in ("bfloat16", "float16")) and ((q_ts != "float16") or d_aligned)
    q_slices = 1 if (exact_native or q_ts == "bfloat16") else 2
    k_slices = 1 if (exact_native or k_ts == "bfloat16") else 2
    bp = 64
    k_pad = max(32, _align_to(k_pick, 32))

    def _smem_bytes(bq: int, p_chunk: int, k_extra: int) -> int:
        bm_q = max(32, _align_to(bq * num_heads, 32))
        k_buf = _align_to(k_pad + max(0, k_extra), 32)
        merge_cap = max(256, _align_to(k_buf + p_chunk, 256))
        q_bytes = q_slices * n_d_slices * bm_q * d_tile * 2
        k_bytes = k_slices * bp * d_tile * 2
        s_bytes = bm_q * bp * 4
        state_bytes = bq * (2 * k_buf + p_chunk) * 4
        surv_bytes = 2 * p_chunk * 4
        merge_bytes = 2 * merge_cap * 4
        radix_and_meta = 24 * 1024 + 3 * p_chunk * 4
        return q_bytes + k_bytes + s_bytes + state_bytes + surv_bytes + merge_bytes + radix_and_meta

    budget = get_gpu_smem_budget_bytes(hopper_blackwell=196 * 1024, ampere=156 * 1024, small_gpu=92 * 1024)
    bq = 8 if (k_pick <= 512 and num_heads <= 8) else (4 if k_pick <= 1024 else 2)
    p_chunk = 512 if k_pick <= 512 else 256
    k_extra = min(512, k_pad) if k_pick <= 512 else min(256, k_pad)
    while _smem_bytes(bq, p_chunk, k_extra) > budget and k_extra > 0:
        k_extra = k_extra // 2 if k_extra >= 128 else 0
    while _smem_bytes(bq, p_chunk, k_extra) > budget and bq > 1:
        bq //= 2
    while _smem_bytes(bq, p_chunk, k_extra) > budget and p_chunk > 128:
        p_chunk //= 2
    return bq, p_chunk, bp, k_extra


def _bwd_slice_counts(*, head_dim: int, q_dtype, k_dtype) -> tuple[int, int, int]:
    """Return Ozaki BF16/native slice counts ``(q_slices, k_slices, w_slices)`` for split bwd."""
    q_ts = _dtype_str(q_dtype)
    k_ts = _dtype_str(k_dtype)
    d_pad = _align_head_dim(head_dim)
    d_aligned = int(head_dim) == d_pad
    exact_native = (q_ts == k_ts) and (q_ts in ("bfloat16", "float16")) and ((q_ts != "float16") or d_aligned)
    q_slices = 1 if (exact_native or q_ts == "bfloat16") else (2 if q_ts == "float16" else 3)
    k_slices = 1 if (exact_native or k_ts == "bfloat16") else (2 if k_ts == "float16" else 3)
    w_slices = 1 if (exact_native and q_ts == "bfloat16") else 2
    return q_slices, k_slices, w_slices


def _select_bwd_dq_schedule(*, head_dim: int, q_dtype, k_dtype) -> tuple[int, int, bool]:
    """Select SMEM-safe ``(block_k, threads, fits_smem)`` for Tensor-Core ``bwd_dq``."""
    budget = get_gpu_smem_budget_bytes(hopper_blackwell=196 * 1024, ampere=156 * 1024, small_gpu=92 * 1024)
    target_2cta = min(budget, 112 * 1024)
    d_pad = _align_head_dim(head_dim)
    q_slices, k_slices, w_slices = _bwd_slice_counts(head_dim=head_dim, q_dtype=q_dtype, k_dtype=k_dtype)

    def _dq_smem(bk_t: int) -> int:
        return (q_slices * 16 * d_pad + k_slices * bk_t * d_pad + w_slices * 16 * bk_t) * 2 + 2048

    bk = 64
    while _dq_smem(bk) > target_2cta and bk > 16:
        bk //= 2
    fits = _dq_smem(bk) <= budget
    max_warps = min(_max_mma_warps(16, bk), _max_mma_warps(16, d_pad))
    threads = max(32, min(4, max_warps) * 32)
    return bk, threads, fits


def _select_bwd_dk_schedule(*, head_dim: int, q_dtype, k_dtype) -> tuple[int, int, bool]:
    """Select SMEM-safe ``(block_m_qh, threads, fits_smem)`` for zero-atomic Tensor-Core ``bwd_dk``."""
    budget = get_gpu_smem_budget_bytes(hopper_blackwell=196 * 1024, ampere=156 * 1024, small_gpu=92 * 1024)
    target_2cta = min(budget, 112 * 1024)
    d_pad = _align_head_dim(head_dim)
    q_slices, k_slices, w_slices = _bwd_slice_counts(head_dim=head_dim, q_dtype=q_dtype, k_dtype=k_dtype)
    bm_qh = 64

    def _dk_smem(m_t: int) -> int:
        return (k_slices * TOPK_GRP_P * d_pad + q_slices * m_t * d_pad + w_slices * m_t * TOPK_GRP_P) * 2 + 3 * 1024

    while _dk_smem(bm_qh) > target_2cta and bm_qh > 16:
        bm_qh //= 2
    fits = _dk_smem(bm_qh) <= budget
    max_warps = min(_max_mma_warps(bm_qh, TOPK_GRP_P), _max_mma_warps(TOPK_GRP_P, d_pad))
    threads = max(32, min(4, max_warps) * 32)
    return bm_qh, threads, fits


def _get_fwd_ffi(
    *,
    batch: int,
    q_len: int,
    num_heads: int,
    head_dim: int,
    num_blocks: int,
    k_pick: int,
    sm_scale: float,
    has_segments: bool,
    q_dtype,
    k_dtype,
):
    bq, p_chunk, bp, k_extra = _select_fwd_schedule(
        num_heads=num_heads,
        head_dim=head_dim,
        k_pick=k_pick,
        q_dtype=q_dtype,
        k_dtype=k_dtype,
    )
    key = (
        batch,
        q_len,
        num_heads,
        head_dim,
        num_blocks,
        k_pick,
        round(float(sm_scale), 10),
        bool(has_segments),
        str(jnp.dtype(q_dtype)),
        str(jnp.dtype(k_dtype)),
        bq,
        p_chunk,
        bp,
        k_extra,
    )
    with _LOCK:
        cached = _FWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_qsa_block_topk_select_fwd_prim_func(
            batch=batch,
            q_len=q_len,
            num_heads=num_heads,
            head_dim=head_dim,
            num_blocks=num_blocks,
            k_pick=k_pick,
            sm_scale=sm_scale,
            has_segments=has_segments,
            q_dtype=q_dtype,
            k_dtype=k_dtype,
            block_q=bq,
            p_chunk=p_chunk,
            block_p=bp,
            k_extra=k_extra,
            threads=256,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, q_len, k_pick), jnp.int32),
                jax.ShapeDtypeStruct((batch, q_len, k_pick), jnp.float32),
            ),
            name="ejk_tilelang_qsa_block_topk_select_fwd",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_pass_configs_for_dtypes(q_dtype, k_dtype),
        )
        _FWD_CACHE[key] = ffi
        return ffi


def _get_bwd_dq_ffi(
    *,
    batch: int,
    q_len: int,
    num_heads: int,
    head_dim: int,
    num_blocks: int,
    k_pick: int,
    sm_scale: float,
    q_dtype,
    k_dtype,
):
    bk, threads, _fits = _select_bwd_dq_schedule(head_dim=head_dim, q_dtype=q_dtype, k_dtype=k_dtype)
    key = (
        batch,
        q_len,
        num_heads,
        head_dim,
        num_blocks,
        k_pick,
        round(float(sm_scale), 10),
        str(jnp.dtype(q_dtype)),
        str(jnp.dtype(k_dtype)),
        bk,
        threads,
    )
    with _LOCK:
        cached = _BWD_DQ_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_qsa_block_topk_bwd_dq_prim_func(
            batch=batch,
            q_len=q_len,
            num_heads=num_heads,
            head_dim=head_dim,
            num_blocks=num_blocks,
            k_pick=k_pick,
            sm_scale=sm_scale,
            q_dtype=q_dtype,
            k_dtype=k_dtype,
            block_k=bk,
            threads=threads,
        )
        rows = batch * q_len
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((rows, num_heads, head_dim), q_dtype),
            name="ejk_tilelang_qsa_block_topk_bwd_dq",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_pass_configs_for_dtypes(q_dtype, k_dtype),
        )
        _BWD_DQ_CACHE[key] = ffi
        return ffi


def _get_bwd_inv_count_ffi(*, batch: int, q_len: int, num_blocks: int, k_pick: int):
    groups, num_chunks, _qc, _me = topk_bwd_inv_layout(q_len, num_blocks, k_pick)
    key = (batch, q_len, num_blocks, k_pick)
    with _LOCK:
        cached = _BWD_INV_COUNT_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_qsa_block_topk_inv_count_prim_func(
            batch=batch,
            q_len=q_len,
            num_blocks=num_blocks,
            k_pick=k_pick,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, num_chunks, groups), jnp.int32),
            name="ejk_tilelang_qsa_block_topk_inv_count",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_TOPK_PASS_CONFIGS,
        )
        _BWD_INV_COUNT_CACHE[key] = ffi
        return ffi


def _get_bwd_inv_scan_ffi(*, batch: int, num_chunks: int, groups: int):
    key = (int(batch), int(num_chunks), int(groups))
    with _LOCK:
        cached = _BWD_INV_SCAN_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_qsa_block_topk_inv_scan_prim_func(batch=batch, num_chunks=num_chunks, groups=groups)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, groups + 1), jnp.int32),
                jax.ShapeDtypeStruct((batch, num_chunks, groups), jnp.int32),
            ),
            name="ejk_tilelang_qsa_block_topk_inv_scan",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_TOPK_PASS_CONFIGS,
        )
        _BWD_INV_SCAN_CACHE[key] = ffi
        return ffi


def _get_bwd_inv_scatter_ffi(*, batch: int, q_len: int, num_blocks: int, k_pick: int, sm_scale: float):
    _groups, _nc, _qc, max_entries = topk_bwd_inv_layout(q_len, num_blocks, k_pick)
    key = (batch, q_len, num_blocks, k_pick, round(float(sm_scale), 10))
    with _LOCK:
        cached = _BWD_INV_SCATTER_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_qsa_block_topk_inv_scatter_prim_func(
            batch=batch,
            q_len=q_len,
            num_blocks=num_blocks,
            k_pick=k_pick,
            sm_scale=sm_scale,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, max_entries), jnp.int32),
                jax.ShapeDtypeStruct((batch, max_entries), jnp.float32),
            ),
            name="ejk_tilelang_qsa_block_topk_inv_scatter",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_TOPK_PASS_CONFIGS,
        )
        _BWD_INV_SCATTER_CACHE[key] = ffi
        return ffi


def _get_bwd_dk_ffi(
    *,
    batch: int,
    q_len: int,
    num_heads: int,
    head_dim: int,
    num_blocks: int,
    max_entries: int,
    q_dtype,
    k_dtype,
):
    bm_qh, threads, _fits = _select_bwd_dk_schedule(head_dim=head_dim, q_dtype=q_dtype, k_dtype=k_dtype)
    key = (
        batch,
        q_len,
        num_heads,
        head_dim,
        num_blocks,
        max_entries,
        str(jnp.dtype(q_dtype)),
        str(jnp.dtype(k_dtype)),
        bm_qh,
        threads,
    )
    with _LOCK:
        cached = _BWD_DK_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_qsa_block_topk_bwd_dk_prim_func(
            batch=batch,
            q_len=q_len,
            num_heads=num_heads,
            head_dim=head_dim,
            num_blocks=num_blocks,
            max_entries=max_entries,
            q_dtype=q_dtype,
            k_dtype=k_dtype,
            block_m_qh=bm_qh,
            threads=threads,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, num_blocks, head_dim), k_dtype),
            name="ejk_tilelang_qsa_block_topk_bwd_dk",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_pass_configs_for_dtypes(q_dtype, k_dtype),
        )
        _BWD_DK_CACHE[key] = ffi
        return ffi


def _select_r_cta_bwd_schedule(*, num_heads: int, head_dim: int, q_dtype, k_dtype) -> tuple[int, int]:
    """Select SMEM-safe ``(block_k, threads)`` for L2-resident R-CTA Tensor-Core backward."""
    budget = get_gpu_smem_budget_bytes(hopper_blackwell=196 * 1024, ampere=156 * 1024, small_gpu=92 * 1024)
    d_pad = _align_head_dim(head_dim)
    h_loc = min(int(num_heads), 16)
    q_slices, k_slices, w_slices = _bwd_slice_counts(head_dim=head_dim, q_dtype=q_dtype, k_dtype=k_dtype)

    def _r_bwd_smem(bk_t: int) -> int:
        tc_bytes = (q_slices * 16 * d_pad + k_slices * bk_t * d_pad + w_slices * 16 * bk_t) * 2
        f32_bytes = (h_loc * d_pad + 16 * bk_t) * 4
        return tc_bytes + f32_bytes + 4096

    bk = 64
    while _r_bwd_smem(bk) > budget and bk > 16:
        bk //= 2
    max_warps = min(_max_mma_warps(16, bk), _max_mma_warps(16, d_pad))
    threads = max(32, min(4, max_warps) * 32)
    return bk, threads


def _get_fwd_score_sm100_tmem_ffi(
    *,
    batch: int,
    q_len: int,
    num_heads: int,
    head_dim: int,
    num_blocks: int,
    sm_scale: float,
    has_segments: bool,
    q_dtype,
    k_dtype,
):
    key = (
        batch,
        q_len,
        num_heads,
        head_dim,
        num_blocks,
        round(float(sm_scale), 10),
        bool(has_segments),
        str(jnp.dtype(q_dtype)),
        str(jnp.dtype(k_dtype)),
    )
    with _LOCK:
        cached = _FWD_SCORE_SM100_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_qsa_block_topk_score_sm100_tmem_prim_func(
            batch=batch,
            q_len=q_len,
            num_heads=num_heads,
            head_dim=head_dim,
            num_blocks=num_blocks,
            sm_scale=sm_scale,
            has_segments=has_segments,
            q_dtype=q_dtype,
            k_dtype=k_dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, q_len, num_blocks), jnp.int32),
                jax.ShapeDtypeStruct((batch, q_len), jnp.int32),
            ),
            name="ejk_tilelang_qsa_block_topk_score_sm100_tmem",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_sm100_pass_configs_for_dtypes(q_dtype, k_dtype),
        )
        _FWD_SCORE_SM100_CACHE[key] = ffi
        return ffi


def _get_fwd_radix_select_ffi(
    *,
    batch: int,
    q_len: int,
    num_blocks: int,
    k_pick: int,
):
    key = (int(batch), int(q_len), int(num_blocks), int(k_pick))
    with _LOCK:
        cached = _FWD_RADIX_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_qsa_block_topk_radix_select_prim_func(
            batch=batch,
            q_len=q_len,
            num_blocks=num_blocks,
            k_pick=k_pick,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, q_len, k_pick), jnp.int32),
                jax.ShapeDtypeStruct((batch, q_len, k_pick), jnp.float32),
            ),
            name="ejk_tilelang_qsa_block_topk_radix_select",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_TOPK_PASS_CONFIGS,
        )
        _FWD_RADIX_CACHE[key] = ffi
        return ffi


def _get_bwd_warp_fp32_ffi(
    *,
    batch: int,
    q_len: int,
    num_heads: int,
    head_dim: int,
    num_blocks: int,
    k_pick: int,
    sm_scale: float,
    q_dtype,
    k_dtype,
    block_k: int = 4,
    swizzle_rows: bool = False,
):
    bk = int(block_k)
    swiz = bool(swizzle_rows)
    key = (
        batch,
        q_len,
        num_heads,
        head_dim,
        num_blocks,
        k_pick,
        round(float(sm_scale), 10),
        str(jnp.dtype(q_dtype)),
        str(jnp.dtype(k_dtype)),
        bk,
        swiz,
    )
    with _LOCK:
        cached = _BWD_WARP_FP32_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_qsa_block_topk_bwd_warp_fp32_prim_func(
            batch=batch,
            q_len=q_len,
            num_heads=num_heads,
            head_dim=head_dim,
            num_blocks=num_blocks,
            k_pick=k_pick,
            sm_scale=sm_scale,
            q_dtype=q_dtype,
            k_dtype=k_dtype,
            block_k=bk,
            swizzle_rows=swiz,
        )
        rows = batch * q_len
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((rows, num_heads, head_dim), q_dtype),
                jax.ShapeDtypeStruct((batch, num_blocks, head_dim), jnp.float32),
            ),
            input_output_aliases={4: 1},
            name="ejk_tilelang_qsa_block_topk_bwd_warp_fp32",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_TOPK_PASS_CONFIGS,
        )
        _BWD_WARP_FP32_CACHE[key] = ffi
        return ffi


def _has_cute_sm100_topk() -> bool:
    """Return True when Blackwell SM100/SM103 CuTe DSL QSA top-k kernels are available."""
    try:
        from ..._cute.qsa_block_topk_select import has_blackwell_cute_qsa_topk_support

        return bool(has_blackwell_cute_qsa_topk_support())
    except Exception:
        return False


def _use_cute_sm100_score(
    *,
    batch: int,
    q_len: int,
    num_heads: int,
    head_dim: int,
    num_blocks: int,
    k_pick: int,
    q_dtype,
    k_dtype,
) -> bool:
    """Return True when CuTe SM100 warp-specialized ``tcgen05`` Stage-1 scorer applies."""
    supported_dtypes = (jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
    return (
        _has_cute_sm100_topk()
        and (0 < int(batch) <= 65535)
        and (1 <= int(num_heads) <= 16)
        and (8 <= int(head_dim) <= 256)
        and ((int(head_dim) % 8) == 0)
        and (0 < int(num_blocks) <= 16384)
        and (int(batch) * int(q_len) * int(num_blocks) <= 536_870_912)
        and (0 < int(k_pick) <= 2048)
        and (jnp.dtype(q_dtype) in supported_dtypes)
        and (jnp.dtype(k_dtype) in supported_dtypes)
    )


def _use_cute_sm100_radix(*, batch: int, q_len: int, num_blocks: int, k_pick: int) -> bool:
    """Return True when CuTe SM100 3-pass (11+11+10-bit) SMEM radix selector applies."""
    _ = q_len
    return (
        _has_cute_sm100_topk()
        and (0 < int(batch) <= 65535)
        and (0 < int(num_blocks) <= 16384)
        and (0 < int(k_pick) <= 2048)
    )


def _use_cute_sm100_bwd(
    *,
    batch: int,
    q_len: int,
    num_heads: int,
    head_dim: int,
    num_blocks: int,
    k_pick: int,
    q_dtype,
    k_dtype,
) -> bool:
    """Return True when CuTe SM100 register-resident IEEE-FP32 ``red.v4.f32`` backward wins.

    B300 hardware profiling (Job 38608) shows single-pass CuTe backward beats
    TileLang ``bwd_warp_fp32`` on low-precision ``D=256`` (``8.753`` vs
    ``9.403 ms``, ``1.07x``), while TileLang ``bwd_warp_fp32`` is faster on
    ``float32`` and ``D=128``; gate strictly to ``bf16``/``fp16`` with ``D >= 256``
    for zero regressions across all Qwen4 shapes and dtypes.
    """
    low_dtypes = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
    rows = int(batch) * int(q_len)
    return (
        _has_cute_sm100_topk()
        and (0 < int(batch) <= 65535)
        and (1 <= int(num_heads) <= 4)
        and (int(head_dim) == 256)
        and (int(num_blocks) > 0)
        and (0 < int(k_pick) <= 1024)
        and (rows * int(num_heads) * int(head_dim) < (1 << 30))
        and (int(batch) * int(num_blocks) * int(head_dim) < (1 << 30))
        and (jnp.dtype(q_dtype) in low_dtypes)
        and (jnp.dtype(k_dtype) in low_dtypes)
    )


def _use_sm100_two_stage_fwd(*, batch: int, q_len: int, num_heads: int, head_dim: int, num_blocks: int, k_pick: int):
    """Return True when Blackwell SM100 TMEM two-stage scorer + SMEM radix top-k applies."""
    return (
        _is_sm100_tmem_gpu()
        and (1 <= int(num_heads) <= 16)
        and (1 <= int(head_dim) <= 256)
        and (0 < int(num_blocks) <= 16384)
        and (int(batch) * int(q_len) * int(num_blocks) <= 536_870_912)
        and (0 < int(k_pick) <= 2048)
    )


def _use_warp_fp32_bwd(*, num_heads: int, head_dim: int, num_blocks: int, k_pick: int) -> bool:
    """Return True when exact IEEE FP32 warp-coalesced R-CTA backward applies."""
    return (
        (1 <= int(num_heads) <= 4)
        and (32 <= int(head_dim) <= 256)
        and ((int(head_dim) % 32) == 0)
        and (int(num_blocks) > 0)
        and (0 < int(k_pick) <= 1024)
    )


def _get_bwd_ffi(
    *,
    batch: int,
    q_len: int,
    num_heads: int,
    head_dim: int,
    num_blocks: int,
    k_pick: int,
    sm_scale: float,
    q_dtype,
    k_dtype,
):
    bk, threads = _select_r_cta_bwd_schedule(
        num_heads=num_heads,
        head_dim=head_dim,
        q_dtype=q_dtype,
        k_dtype=k_dtype,
    )
    key = (
        batch,
        q_len,
        num_heads,
        head_dim,
        num_blocks,
        k_pick,
        round(float(sm_scale), 10),
        str(jnp.dtype(q_dtype)),
        str(jnp.dtype(k_dtype)),
        bk,
        threads,
    )
    with _LOCK:
        cached = _BWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_qsa_block_topk_select_bwd_prim_func(
            batch=batch,
            q_len=q_len,
            num_heads=num_heads,
            head_dim=head_dim,
            num_blocks=num_blocks,
            k_pick=k_pick,
            sm_scale=sm_scale,
            q_dtype=q_dtype,
            k_dtype=k_dtype,
            block_k=bk,
            threads=threads,
        )
        rows = batch * q_len
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((rows, num_heads, head_dim), q_dtype),
                jax.ShapeDtypeStruct((batch, num_blocks, head_dim), jnp.float32),
            ),
            input_output_aliases={4: 1},
            name="ejk_tilelang_qsa_block_topk_select_bwd",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_pass_configs_for_dtypes(q_dtype, k_dtype),
        )
        _BWD_CACHE[key] = ffi
        return ffi


def _get_zero_fill_ffi(n_elems: int, anchor_dtype):
    key = (int(n_elems), str(jnp.dtype(anchor_dtype)))
    with _LOCK:
        cached = _ZERO_FILL_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_qsa_block_topk_zero_fill_prim_func(n_elems=int(n_elems), anchor_dtype=anchor_dtype)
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
        prim = make_qsa_block_topk_cast_prim_func(n_elems=int(n_elems), in_dtype=in_dtype, out_dtype=out_dtype)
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


def _run_topk_fwd_impl(
    q_roped: jax.Array,
    block_keys: jax.Array,
    complete_i32: jax.Array,
    block_end_i32: jax.Array,
    q_idx_i32: jax.Array,
    q_valid_i32: jax.Array,
    block_seg_i32: jax.Array,
    q_seg_i32: jax.Array,
    k_pick: int,
    sm_scale: float,
    has_segments: bool,
) -> tuple[jax.Array, jax.Array]:
    b, q_len, h, d = (int(x) for x in q_roped.shape)
    p = int(block_keys.shape[1])
    if _use_sm100_two_stage_fwd(batch=b, q_len=q_len, num_heads=h, head_dim=d, num_blocks=p, k_pick=k_pick):
        if _use_cute_sm100_score(
            batch=b,
            q_len=q_len,
            num_heads=h,
            head_dim=d,
            num_blocks=p,
            k_pick=k_pick,
            q_dtype=q_roped.dtype,
            k_dtype=block_keys.dtype,
        ):
            from ..._cute.qsa_block_topk_select import get_cute_qsa_topk_score_ffi

            score_ffi = get_cute_qsa_topk_score_ffi(
                batch=b,
                q_len=q_len,
                num_heads=h,
                head_dim=d,
                num_blocks=p,
                sm_scale=sm_scale,
                has_segments=has_segments,
                q_dtype=q_roped.dtype,
                k_dtype=block_keys.dtype,
            )
        else:
            score_ffi = _get_fwd_score_sm100_tmem_ffi(
                batch=b,
                q_len=q_len,
                num_heads=h,
                head_dim=d,
                num_blocks=p,
                sm_scale=sm_scale,
                has_segments=has_segments,
                q_dtype=q_roped.dtype,
                k_dtype=block_keys.dtype,
            )
        score_keys, q_active_end = score_ffi(
            q_roped,
            block_keys,
            complete_i32,
            block_end_i32,
            q_idx_i32,
            q_valid_i32,
            block_seg_i32,
            q_seg_i32,
        )
        if _use_cute_sm100_radix(batch=b, q_len=q_len, num_blocks=p, k_pick=k_pick):
            from ..._cute.qsa_block_topk_select import get_cute_qsa_topk_radix_select_ffi

            radix_ffi = get_cute_qsa_topk_radix_select_ffi(batch=b, q_len=q_len, num_blocks=p, k_pick=k_pick)
        else:
            radix_ffi = _get_fwd_radix_select_ffi(batch=b, q_len=q_len, num_blocks=p, k_pick=k_pick)
        return radix_ffi(score_keys, q_active_end)

    fwd_ffi = _get_fwd_ffi(
        batch=b,
        q_len=q_len,
        num_heads=h,
        head_dim=d,
        num_blocks=p,
        k_pick=k_pick,
        sm_scale=sm_scale,
        has_segments=has_segments,
        q_dtype=q_roped.dtype,
        k_dtype=block_keys.dtype,
    )
    return fwd_ffi(
        q_roped,
        block_keys,
        complete_i32,
        block_end_i32,
        q_idx_i32,
        q_valid_i32,
        block_seg_i32,
        q_seg_i32,
    )


@partial(jax.custom_vjp, nondiff_argnums=(8, 9, 10))
def _qsa_block_topk_core(
    q_roped: jax.Array,
    block_keys: jax.Array,
    complete_i32: jax.Array,
    block_end_i32: jax.Array,
    q_idx_i32: jax.Array,
    q_valid_i32: jax.Array,
    block_seg_i32: jax.Array,
    q_seg_i32: jax.Array,
    k_pick: int,
    sm_scale: float,
    has_segments: bool,
) -> tuple[jax.Array, jax.Array]:
    picked_idx, sel_scores = _run_topk_fwd_impl(
        q_roped,
        block_keys,
        complete_i32,
        block_end_i32,
        q_idx_i32,
        q_valid_i32,
        block_seg_i32,
        q_seg_i32,
        k_pick,
        sm_scale,
        has_segments,
    )
    picked_sg = jax.ad_checkpoint.checkpoint_name(jax.lax.stop_gradient(picked_idx), "attn_fwd_out")
    sel_scores = jax.ad_checkpoint.checkpoint_name(sel_scores, "attn_fwd_out")
    return picked_sg, sel_scores


def _qsa_block_topk_core_fwd(
    q_roped: jax.Array,
    block_keys: jax.Array,
    complete_i32: jax.Array,
    block_end_i32: jax.Array,
    q_idx_i32: jax.Array,
    q_valid_i32: jax.Array,
    block_seg_i32: jax.Array,
    q_seg_i32: jax.Array,
    k_pick: int,
    sm_scale: float,
    has_segments: bool,
):
    picked_idx, sel_scores = _run_topk_fwd_impl(
        q_roped,
        block_keys,
        complete_i32,
        block_end_i32,
        q_idx_i32,
        q_valid_i32,
        block_seg_i32,
        q_seg_i32,
        k_pick,
        sm_scale,
        has_segments,
    )
    picked_sg = jax.ad_checkpoint.checkpoint_name(jax.lax.stop_gradient(picked_idx), "attn_fwd_out")
    sel_scores = jax.ad_checkpoint.checkpoint_name(sel_scores, "attn_fwd_out")
    return (picked_sg, sel_scores), (q_roped, block_keys, picked_sg)


def _qsa_block_topk_core_bwd(
    k_pick: int,
    sm_scale: float,
    has_segments: bool,
    residuals,
    cotangents,
):
    _ = has_segments
    q_roped, block_keys, picked_idx = residuals
    _d_idx, d_scores = cotangents
    b, q_len, h, d = (int(x) for x in q_roped.shape)
    p = int(block_keys.shape[1])
    rows = b * q_len

    d_scores_f32 = _cast_flat(d_scores, jnp.float32).reshape(rows, k_pick)
    picked_2d = picked_idx.reshape(rows, k_pick)
    q_3d = q_roped.reshape(rows, h, d)

    if _use_cute_sm100_bwd(
        batch=b,
        q_len=q_len,
        num_heads=h,
        head_dim=d,
        num_blocks=p,
        k_pick=k_pick,
        q_dtype=q_roped.dtype,
        k_dtype=block_keys.dtype,
    ):
        from ..._cute.qsa_block_topk_select import get_cute_qsa_topk_bwd_ffi

        zero_dk = _zero_f32(block_keys, (b, p, d))
        cute_bwd_ffi = get_cute_qsa_topk_bwd_ffi(
            batch=b,
            q_len=q_len,
            num_heads=h,
            head_dim=d,
            num_blocks=p,
            k_pick=k_pick,
            sm_scale=sm_scale,
            q_dtype=q_roped.dtype,
            k_dtype=block_keys.dtype,
        )
        dq_3d, dk_f32 = cute_bwd_ffi(
            q_3d,
            block_keys,
            picked_2d,
            d_scores_f32,
            zero_dk,
        )
        dq = dq_3d.reshape(b, q_len, h, d)
        dk = _cast_flat(dk_f32, block_keys.dtype)
        return dq, dk, None, None, None, None, None, None

    groups_i, num_chunks_i, _qc, max_entries_i = topk_bwd_inv_layout(q_len, p, k_pick)
    _bk_dq, _thr_dq, dq_fits_smem = _select_bwd_dq_schedule(head_dim=d, q_dtype=q_roped.dtype, k_dtype=block_keys.dtype)
    _bm_dk, _thr_dk, dk_fits_smem = _select_bwd_dk_schedule(head_dim=d, q_dtype=q_roped.dtype, k_dtype=block_keys.dtype)
    # Zero-atomic split TC backward streams QRoped per block group, which thrashes
    # L2 when QRoped is large (e.g. Qwen4 S=32K: 134 MB QRoped vs 8 MB L2-resident
    # BlockKeys; 1,215 ms vs 150-298 ms on B300) and uses 3-slice Ozaki on float32.
    # Keep float32 and large-QRoped shapes on the R-CTA IEEE sparse backward.
    low_dtypes = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
    use_zero_atomic_tc_bwd = (
        (jnp.dtype(q_roped.dtype) in low_dtypes)
        and (jnp.dtype(block_keys.dtype) in low_dtypes)
        and (rows * h * d <= 4_194_304)
        and (p > 0)
        and (k_pick > 0)
        and (groups_i <= TOPK_MAX_GROUPS)
        and (d <= 256)
        and (h <= 64)
        and (q_len < (1 << 27))
        and dq_fits_smem
        and dk_fits_smem
    )

    if use_zero_atomic_tc_bwd:
        dq_3d = _get_bwd_dq_ffi(
            batch=b,
            q_len=q_len,
            num_heads=h,
            head_dim=d,
            num_blocks=p,
            k_pick=k_pick,
            sm_scale=sm_scale,
            q_dtype=q_roped.dtype,
            k_dtype=block_keys.dtype,
        )(q_3d, block_keys, picked_2d, d_scores_f32)

        chunk_counts = _get_bwd_inv_count_ffi(
            batch=b,
            q_len=q_len,
            num_blocks=p,
            k_pick=k_pick,
        )(picked_2d, d_scores_f32)
        group_offsets, chunk_offsets = _get_bwd_inv_scan_ffi(
            batch=b,
            num_chunks=num_chunks_i,
            groups=groups_i,
        )(chunk_counts)
        inv_row_loc, inv_ds = _get_bwd_inv_scatter_ffi(
            batch=b,
            q_len=q_len,
            num_blocks=p,
            k_pick=k_pick,
            sm_scale=sm_scale,
        )(picked_2d, d_scores_f32, chunk_offsets)
        dk = _get_bwd_dk_ffi(
            batch=b,
            q_len=q_len,
            num_heads=h,
            head_dim=d,
            num_blocks=p,
            max_entries=max_entries_i,
            q_dtype=q_roped.dtype,
            k_dtype=block_keys.dtype,
        )(q_3d, block_keys, group_offsets, inv_row_loc, inv_ds)
        dq = dq_3d.reshape(b, q_len, h, d)
        return dq, dk, None, None, None, None, None, None

    zero_dk = _zero_f32(block_keys, (b, p, d))
    if _use_warp_fp32_bwd(num_heads=h, head_dim=d, num_blocks=p, k_pick=k_pick):
        bwd_ffi = _get_bwd_warp_fp32_ffi(
            batch=b,
            q_len=q_len,
            num_heads=h,
            head_dim=d,
            num_blocks=p,
            k_pick=k_pick,
            sm_scale=sm_scale,
            q_dtype=q_roped.dtype,
            k_dtype=block_keys.dtype,
        )
    else:
        bwd_ffi = _get_bwd_ffi(
            batch=b,
            q_len=q_len,
            num_heads=h,
            head_dim=d,
            num_blocks=p,
            k_pick=k_pick,
            sm_scale=sm_scale,
            q_dtype=q_roped.dtype,
            k_dtype=block_keys.dtype,
        )
    dq_3d, dk_f32 = bwd_ffi(
        q_3d,
        block_keys,
        picked_2d,
        d_scores_f32,
        zero_dk,
    )
    dq = dq_3d.reshape(b, q_len, h, d)
    dk = _cast_flat(dk_f32, block_keys.dtype)
    return dq, dk, None, None, None, None, None, None


_qsa_block_topk_core.defvjp(_qsa_block_topk_core_fwd, _qsa_block_topk_core_bwd)


def qsa_block_topk_select_tilelang(
    q_roped: jax.Array,
    block_keys: jax.Array,
    complete: jax.Array,
    block_end: jax.Array,
    q_idx: jax.Array,
    q_valid: jax.Array,
    block_seg: jax.Array | None = None,
    q_seg: jax.Array | None = None,
    *,
    k_pick: int,
    sm_scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Execute differentiable native TileLang QSA block top-k selection."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang qsa_block_topk_select requires both `tilelang` and `jax_tvm_ffi`.")

    b, q_len, _h, d = (int(x) for x in q_roped.shape)
    k_int = int(k_pick)
    if b == 0 or q_len == 0 or k_int == 0:
        return (
            jnp.empty((b, q_len, k_int), dtype=jnp.int32),
            jnp.empty((b, q_len, k_int), dtype=jnp.float32),
        )

    scale = float((1.0 / math.sqrt(d)) if sm_scale is None else sm_scale)
    has_seg = (block_seg is not None) and (q_seg is not None)
    complete_i32 = jax.lax.stop_gradient(complete.astype(jnp.int32))
    block_end_i32 = jax.lax.stop_gradient(block_end.astype(jnp.int32))
    q_idx_i32 = jax.lax.stop_gradient(q_idx.astype(jnp.int32))
    q_valid_i32 = jax.lax.stop_gradient(q_valid.astype(jnp.int32))
    if has_seg:
        block_seg_i32 = jax.lax.stop_gradient(block_seg.astype(jnp.int32))
        q_seg_i32 = jax.lax.stop_gradient(q_seg.astype(jnp.int32))
    else:
        block_seg_i32 = jnp.empty((1, 1), dtype=jnp.int32)
        q_seg_i32 = jnp.empty((1, 1), dtype=jnp.int32)

    return _qsa_block_topk_core(
        q_roped,
        block_keys,
        complete_i32,
        block_end_i32,
        q_idx_i32,
        q_valid_i32,
        block_seg_i32,
        q_seg_i32,
        k_int,
        scale,
        has_seg,
    )


__all__ = (
    "_select_fwd_schedule",
    "qsa_block_topk_select_tilelang",
)
