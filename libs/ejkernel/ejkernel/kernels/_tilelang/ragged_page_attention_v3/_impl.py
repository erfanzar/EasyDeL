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

"""JAX glue, FFI caching, and schedule dispatch for TileLang RPA v3."""

from __future__ import annotations

import math
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import get_gpu_smem_budget_bytes, has_tilelang_ffi_support
from ejkernel.errors import EjkernelRuntimeError

from ..._sinks import reduce_sinks_to_per_head
from ._kernel import (
    make_rpa_v3_fallback_prim_func,
    make_rpa_v3_grouped_gqa_prim_func,
    make_rpa_v3_kv_write_prim_func,
    make_rpa_v3_prefill_prim_func,
    make_rpa_v3_splitk_combine_prim_func,
    resolve_grouped_block_h,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
# Disable SM100 TMA/warp-spec on dynamic paged gathers AND preserve exact IEEE
# FP32 exp2/log2/div (no --use_fast_math) to prevent multi-layer logit drift on
# Qwen4 MoE / Qwen4 Exp decode while staying HBM-bandwidth bound.
_PAGED_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
_KV_WRITE_PRIM_CACHE: dict[tuple, object] = {}
_KV_WRITE_FFI_CACHE: dict[tuple, callable] = {}
_GROUPED_PRIM_CACHE: dict[tuple, object] = {}
_GROUPED_FFI_CACHE: dict[tuple, callable] = {}
_COMBINE_PRIM_CACHE: dict[tuple, object] = {}
_COMBINE_FFI_CACHE: dict[tuple, callable] = {}
_PREFILL_PRIM_CACHE: dict[tuple, object] = {}
_PREFILL_FFI_CACHE: dict[tuple, callable] = {}
_FALLBACK_PRIM_CACHE: dict[tuple, object] = {}
_FALLBACK_FFI_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _pass_configs_for_paged(dtype) -> dict[str, bool]:
    """Return TileLang pass configs for paged ``cp.async`` kernels."""
    _ = dtype
    return _PAGED_PASS_CONFIGS


def _pass_configs_for_combine(dtype) -> dict[str, bool] | None:
    """Return TileLang pass configs for the Split-K combine kernel."""
    _ = dtype
    return None


def _align_to(x: int, multiple: int) -> int:
    return ((int(x) + int(multiple) - 1) // int(multiple)) * int(multiple)


def _get_dtype_packing(dtype) -> int:
    return 32 // (jnp.dtype(dtype).itemsize * 8)


def _next_pow2(x: int) -> int:
    v = max(1, int(x))
    return 1 << (v - 1).bit_length()


def _threads_from_warps(num_warps: int | None, default_threads: int, *, max_threads: int = 128) -> int:
    if num_warps is None:
        return min(max_threads, default_threads)
    return max(32, min(max_threads, int(num_warps) * 32))


def _select_grouped_schedule(
    *,
    total_tokens: int,
    max_num_seqs: int,
    num_q_heads: int,
    num_kv_heads: int,
    num_pages: int = 0,
    page_size: int,
    pages_per_seq: int,
    kv_groups: int = 1,
    kv_packing: int = 2,
    head_dim: int,
    head_dim_padded: int | None = None,
    kv_dtype,
    num_kv_pages_per_block: int | None,
    num_warps: int | None,
    num_stages: int | None,
) -> tuple[int, int, int, int, int]:
    """Select ``(block_h, block_n, num_splits, num_stages, threads)`` for grouped RPA v3."""
    _ = max_num_seqs, num_kv_pages_per_block, num_pages, kv_groups, kv_packing, head_dim_padded
    elem_bytes = int(jnp.dtype(kv_dtype).itemsize)
    q_heads_per_kv = num_q_heads // num_kv_heads
    max_tokens = pages_per_seq * page_size

    # Match KV tile size to page_size whenever page_size is a clean multiple of 32/64
    # so every KV tile uses direct 128-bit cp.async T.copy inside T.Pipelined.
    if elem_bytes <= 2 and head_dim <= 128:
        if page_size == 32:
            block_n = 32
        elif page_size >= 64 and (page_size % 64 == 0):
            block_n = 64
        elif page_size >= 32 and (page_size % 32 == 0):
            block_n = 32
        else:
            block_n = 64
    else:
        block_n = 32

    bh = resolve_grouped_block_h(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        block_n=block_n,
        head_dim=head_dim,
        kv_dtype=kv_dtype,
    )
    head_groups = (q_heads_per_kv + bh - 1) // bh

    base_ctas = max(1, total_tokens * num_kv_heads * head_groups)
    if (base_ctas < 1024 and max_tokens >= 512) or (base_ctas < 128 and max_tokens >= 256):
        # Target ~1024-2048 active CTAs across 148-SM Blackwell B300 while keeping
        # FP32 partial accumulators L2-resident (<= 32 MiB) and max_splits <= 128.
        target_ctas = 1024 if base_ctas <= 8 else 2048
        target_splits = max(2, _next_pow2((target_ctas + base_ctas - 1) // base_ctas))
        if base_ctas <= 8:
            min_tokens_per_split = 64
            cap_splits = 128
        elif base_ctas <= 32:
            min_tokens_per_split = 128
            cap_splits = 64
        else:
            min_tokens_per_split = 256
            cap_splits = 32
        max_useful_splits = max(1, max_tokens // min_tokens_per_split)
        num_splits = min(target_splits, cap_splits, max_useful_splits)
        partial_slice_bytes = total_tokens * num_q_heads * head_dim * 4
        while num_splits > 2 and num_splits * partial_slice_bytes > 32 * 1024 * 1024:
            num_splits //= 2
    else:
        num_splits = 1

    same_page = (page_size >= block_n) and (page_size % block_n == 0)
    smem_base = (bh * head_dim + bh * block_n) * elem_bytes + 1024
    kv_stage_bytes = 2 * block_n * head_dim * elem_bytes
    pipe2_budget = get_gpu_smem_budget_bytes(hopper_blackwell=110 * 1024, ampere=110 * 1024, small_gpu=88 * 1024)
    max_smem_budget = get_gpu_smem_budget_bytes(hopper_blackwell=160 * 1024, ampere=152 * 1024, small_gpu=92 * 1024)
    if same_page:
        if num_stages is not None:
            stages = max(1, min(4, int(num_stages)))
        elif smem_base + 3 * kv_stage_bytes <= 74 * 1024:
            stages = 3
        elif smem_base + 2 * kv_stage_bytes <= pipe2_budget:
            stages = 2
        else:
            stages = 1
        while stages > 1 and (smem_base + (stages + 1) * kv_stage_bytes) > max_smem_budget:
            stages -= 1
    else:
        stages = 1

    # Ensure m_warp * n_warp == num_warps for both T.gemm((BH, D), (BN, D)^T) and
    # T.gemm((BH, BN), (BN, D)), and never exceed 128 threads (4 warps) when BH < 128 on SM100.
    d_tiles = max(1, head_dim // 16)
    d_pow2 = d_tiles & -d_tiles
    max_warps = max(1, (bh // 16) * min(block_n // 16, d_pow2))
    default_warps = min(max_warps, 4)
    threads = min(max_warps * 32, _threads_from_warps(num_warps, default_warps * 32, max_threads=128))
    return bh, block_n, num_splits, stages, threads


def _select_prefill_schedule(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    num_pages: int = 0,
    page_size: int = 32,
    kv_groups: int = 1,
    kv_packing: int = 2,
    head_dim: int,
    head_dim_padded: int | None = None,
    kv_dtype,
    num_warps: int | None,
    num_stages: int | None,
) -> tuple[int, int, int, int]:
    """Select ``(block_m, block_n, num_stages, threads)`` for blocked RPA v3 prefill."""
    _ = num_pages, kv_groups, kv_packing, head_dim_padded
    elem_bytes = int(jnp.dtype(kv_dtype).itemsize)
    gqa = num_q_heads // num_kv_heads
    if elem_bytes <= 2:
        block_m = 64
        if head_dim <= 128:
            if page_size == 32:
                block_n = 32
            elif page_size >= 64 and (page_size % 64 == 0):
                block_n = 64
            elif page_size >= 32 and (page_size % 32 == 0):
                block_n = 32
            else:
                block_n = 64
        else:
            block_n = 32
    else:
        block_m = 32 if gqa <= 32 else 64
        block_n = 32

    same_page = (page_size >= block_n) and (page_size % block_n == 0)
    smem_base = (block_m * head_dim + block_m * block_n) * elem_bytes + 1024
    kv_stage_bytes = 2 * block_n * head_dim * elem_bytes
    pipe2_budget = get_gpu_smem_budget_bytes(hopper_blackwell=110 * 1024, ampere=110 * 1024, small_gpu=88 * 1024)
    max_smem_budget = get_gpu_smem_budget_bytes(hopper_blackwell=160 * 1024, ampere=152 * 1024, small_gpu=92 * 1024)
    if same_page:
        if num_stages is not None:
            stages = max(1, min(4, int(num_stages)))
        elif smem_base + 3 * kv_stage_bytes <= 74 * 1024:
            stages = 3
        elif smem_base + 2 * kv_stage_bytes <= pipe2_budget:
            stages = 2
        else:
            stages = 1
        while stages > 1 and (smem_base + (stages + 1) * kv_stage_bytes) > max_smem_budget:
            stages -= 1
    else:
        stages = 1

    # BM <= 64 < 128: never use threads=256 on SM100.
    d_tiles = max(1, head_dim // 16)
    d_pow2 = d_tiles & -d_tiles
    max_warps = max(1, (block_m // 16) * min(block_n // 16, d_pow2))
    default_warps = min(max_warps, 4)
    threads = min(max_warps * 32, _threads_from_warps(num_warps, default_warps * 32, max_threads=128))
    return block_m, block_n, stages, threads


def _get_kv_write_ffi(
    *,
    total_tokens: int,
    max_num_seqs: int,
    num_kv_heads: int,
    head_dim: int,
    num_pages: int,
    page_size: int,
    pages_per_seq: int,
    kv_groups: int,
    kv_packing: int,
    head_dim_padded: int,
    kv_pair_in_head_dim: bool,
    kv_dtype,
):
    swap_grid = int(total_tokens) > 65535
    bsearch_steps = 16 if int(max_num_seqs) <= 32768 else max(1, int(max_num_seqs).bit_length())
    prim_key = (
        num_kv_heads,
        head_dim,
        page_size,
        pages_per_seq,
        kv_groups,
        kv_packing,
        head_dim_padded,
        bool(kv_pair_in_head_dim),
        swap_grid,
        bsearch_steps,
        str(jnp.dtype(kv_dtype)),
    )
    call_key = (prim_key, num_pages)
    with _LOCK:
        cached = _KV_WRITE_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _KV_WRITE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_rpa_v3_kv_write_prim_func(
                total_tokens=total_tokens,
                max_num_seqs=max_num_seqs,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                num_pages=num_pages,
                page_size=page_size,
                pages_per_seq=pages_per_seq,
                kv_groups=kv_groups,
                kv_packing=kv_packing,
                head_dim_padded=head_dim_padded,
                kv_pair_in_head_dim=kv_pair_in_head_dim,
                kv_dtype=kv_dtype,
                threads=128,
            )
            _KV_WRITE_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct(
                (num_pages, page_size, kv_groups, kv_packing, head_dim_padded), kv_dtype
            ),
            input_output_aliases={2: 0},
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _KV_WRITE_FFI_CACHE[call_key] = ffi
        return ffi


def _get_grouped_ffi(
    *,
    total_tokens: int,
    max_num_seqs: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_pages: int,
    page_size: int,
    pages_per_seq: int,
    kv_groups: int,
    kv_packing: int,
    head_dim_padded: int,
    kv_pair_in_head_dim: bool,
    block_h: int | None = None,
    block_n: int,
    num_splits: int,
    softmax_scale: float,
    sliding_window: int,
    logits_soft_cap: float,
    q_scale: float,
    k_scale: float,
    v_scale: float,
    has_softmax_aux: bool,
    q_dtype,
    kv_dtype,
    aux_dtype,
    num_stages: int,
    threads: int,
):
    resolved_bh = (
        resolve_grouped_block_h(
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            block_n=block_n,
            head_dim=head_dim,
            kv_dtype=kv_dtype,
        )
        if block_h is None
        else int(block_h)
    )
    is_splitk = max(1, int(num_splits)) > 1
    swap_grid = int(total_tokens) > 65535
    bsearch_steps = 16 if int(max_num_seqs) <= 32768 else max(1, int(max_num_seqs).bit_length())
    use_int64_cache_idx = (
        int(num_pages) * int(page_size) * int(kv_groups) * int(kv_packing) * int(head_dim_padded)
    ) >= 2_000_000_000
    pass_configs = _pass_configs_for_paged(kv_dtype)
    prim_key = (
        num_q_heads,
        num_kv_heads,
        head_dim,
        page_size,
        pages_per_seq,
        kv_groups,
        kv_packing,
        head_dim_padded,
        bool(kv_pair_in_head_dim),
        resolved_bh,
        block_n,
        is_splitk,
        swap_grid,
        bsearch_steps,
        use_int64_cache_idx,
        round(float(softmax_scale), 8),
        sliding_window,
        round(float(logits_soft_cap), 8),
        round(float(q_scale), 8),
        round(float(k_scale), 8),
        round(float(v_scale), 8),
        bool(has_softmax_aux),
        str(jnp.dtype(q_dtype)),
        str(jnp.dtype(kv_dtype)),
        str(jnp.dtype(aux_dtype)),
        num_stages,
        threads,
    )
    call_key = (prim_key, total_tokens, num_splits)
    with _LOCK:
        cached = _GROUPED_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _GROUPED_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_rpa_v3_grouped_gqa_prim_func(
                total_tokens=total_tokens,
                max_num_seqs=max_num_seqs,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                num_pages=num_pages,
                page_size=page_size,
                pages_per_seq=pages_per_seq,
                kv_groups=kv_groups,
                kv_packing=kv_packing,
                head_dim_padded=head_dim_padded,
                kv_pair_in_head_dim=kv_pair_in_head_dim,
                block_h=resolved_bh,
                block_n=block_n,
                num_splits=num_splits,
                softmax_scale=softmax_scale,
                sliding_window=sliding_window,
                logits_soft_cap=logits_soft_cap,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                has_softmax_aux=has_softmax_aux,
                q_dtype=q_dtype,
                kv_dtype=kv_dtype,
                aux_dtype=aux_dtype,
                num_stages=num_stages,
                threads=threads,
            )
            _GROUPED_PRIM_CACHE[prim_key] = prim
        if not is_splitk:
            out_spec = jax.ShapeDtypeStruct((total_tokens, num_q_heads, head_dim), q_dtype)
        else:
            out_spec = (
                jax.ShapeDtypeStruct((total_tokens, num_q_heads, num_splits, head_dim), jnp.float32),
                jax.ShapeDtypeStruct((total_tokens, num_q_heads, num_splits), jnp.float32),
                jax.ShapeDtypeStruct((total_tokens, num_q_heads, num_splits), jnp.float32),
            )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=out_spec,
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _GROUPED_FFI_CACHE[call_key] = ffi
        return ffi


def _get_combine_ffi(
    *,
    total_tokens: int,
    num_q_heads: int,
    head_dim: int,
    num_splits: int,
    v_scale: float,
    q_dtype,
):
    swap_grid = int(total_tokens) > 65535
    max_splits = 128 if int(num_splits) <= 128 else _next_pow2(int(num_splits))
    pass_configs = _pass_configs_for_combine(q_dtype)
    prim_key = (
        num_q_heads,
        head_dim,
        max_splits,
        swap_grid,
        round(float(v_scale), 8),
        str(jnp.dtype(q_dtype)),
    )
    call_key = (prim_key, total_tokens)
    with _LOCK:
        cached = _COMBINE_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _COMBINE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_rpa_v3_splitk_combine_prim_func(
                total_tokens=total_tokens,
                num_q_heads=num_q_heads,
                head_dim=head_dim,
                num_splits=num_splits,
                v_scale=v_scale,
                q_dtype=q_dtype,
                threads=128,
            )
            _COMBINE_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((total_tokens, num_q_heads, head_dim), q_dtype),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _COMBINE_FFI_CACHE[call_key] = ffi
        return ffi


def _get_prefill_ffi(
    *,
    total_tokens: int,
    max_num_seqs: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_pages: int,
    page_size: int,
    pages_per_seq: int,
    kv_groups: int,
    kv_packing: int,
    head_dim_padded: int,
    kv_pair_in_head_dim: bool,
    block_m: int,
    block_n: int,
    softmax_scale: float,
    sliding_window: int,
    logits_soft_cap: float,
    q_scale: float,
    k_scale: float,
    v_scale: float,
    has_softmax_aux: bool,
    q_dtype,
    kv_dtype,
    aux_dtype,
    num_stages: int,
    threads: int,
):
    bsearch_steps = 16 if int(max_num_seqs) <= 32768 else max(1, int(max_num_seqs).bit_length())
    use_int64_cache_idx = (
        int(num_pages) * int(page_size) * int(kv_groups) * int(kv_packing) * int(head_dim_padded)
    ) >= 2_000_000_000
    pass_configs = _pass_configs_for_paged(kv_dtype)
    prim_key = (
        num_q_heads,
        num_kv_heads,
        head_dim,
        page_size,
        pages_per_seq,
        kv_groups,
        kv_packing,
        head_dim_padded,
        bool(kv_pair_in_head_dim),
        block_m,
        block_n,
        bsearch_steps,
        use_int64_cache_idx,
        round(float(softmax_scale), 8),
        sliding_window,
        round(float(logits_soft_cap), 8),
        round(float(q_scale), 8),
        round(float(k_scale), 8),
        round(float(v_scale), 8),
        bool(has_softmax_aux),
        str(jnp.dtype(q_dtype)),
        str(jnp.dtype(kv_dtype)),
        str(jnp.dtype(aux_dtype)),
        num_stages,
        threads,
    )
    call_key = (prim_key, total_tokens)
    with _LOCK:
        cached = _PREFILL_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _PREFILL_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_rpa_v3_prefill_prim_func(
                total_tokens=total_tokens,
                max_num_seqs=max_num_seqs,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                num_pages=num_pages,
                page_size=page_size,
                pages_per_seq=pages_per_seq,
                kv_groups=kv_groups,
                kv_packing=kv_packing,
                head_dim_padded=head_dim_padded,
                kv_pair_in_head_dim=kv_pair_in_head_dim,
                block_m=block_m,
                block_n=block_n,
                softmax_scale=softmax_scale,
                sliding_window=sliding_window,
                logits_soft_cap=logits_soft_cap,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                has_softmax_aux=has_softmax_aux,
                q_dtype=q_dtype,
                kv_dtype=kv_dtype,
                aux_dtype=aux_dtype,
                num_stages=num_stages,
                threads=threads,
            )
            _PREFILL_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((total_tokens, num_q_heads, head_dim), q_dtype),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _PREFILL_FFI_CACHE[call_key] = ffi
        return ffi


def _get_fallback_ffi(
    *,
    total_tokens: int,
    max_num_seqs: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_pages: int,
    page_size: int,
    pages_per_seq: int,
    kv_groups: int,
    kv_packing: int,
    head_dim_padded: int,
    kv_pair_in_head_dim: bool,
    block_k: int,
    softmax_scale: float,
    sliding_window: int,
    logits_soft_cap: float,
    q_scale: float,
    k_scale: float,
    v_scale: float,
    has_softmax_aux: bool,
    q_dtype,
    kv_dtype,
    aux_dtype,
    num_stages: int,
    threads: int,
):
    swap_grid = int(total_tokens) > 65535
    bsearch_steps = 16 if int(max_num_seqs) <= 32768 else max(1, int(max_num_seqs).bit_length())
    prim_key = (
        num_q_heads,
        num_kv_heads,
        head_dim,
        page_size,
        pages_per_seq,
        kv_groups,
        kv_packing,
        head_dim_padded,
        bool(kv_pair_in_head_dim),
        block_k,
        swap_grid,
        bsearch_steps,
        round(float(softmax_scale), 8),
        sliding_window,
        round(float(logits_soft_cap), 8),
        round(float(q_scale), 8),
        round(float(k_scale), 8),
        round(float(v_scale), 8),
        bool(has_softmax_aux),
        str(jnp.dtype(q_dtype)),
        str(jnp.dtype(kv_dtype)),
        str(jnp.dtype(aux_dtype)),
        num_stages,
        threads,
    )
    call_key = (prim_key, total_tokens)
    with _LOCK:
        cached = _FALLBACK_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _FALLBACK_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_rpa_v3_fallback_prim_func(
                total_tokens=total_tokens,
                max_num_seqs=max_num_seqs,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                num_pages=num_pages,
                page_size=page_size,
                pages_per_seq=pages_per_seq,
                kv_groups=kv_groups,
                kv_packing=kv_packing,
                head_dim_padded=head_dim_padded,
                kv_pair_in_head_dim=kv_pair_in_head_dim,
                block_k=block_k,
                softmax_scale=softmax_scale,
                sliding_window=sliding_window,
                logits_soft_cap=logits_soft_cap,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                has_softmax_aux=has_softmax_aux,
                q_dtype=q_dtype,
                kv_dtype=kv_dtype,
                aux_dtype=aux_dtype,
                num_stages=num_stages,
                threads=threads,
            )
            _FALLBACK_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((total_tokens, num_q_heads, head_dim), q_dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FALLBACK_FFI_CACHE[call_key] = ffi
        return ffi


def ragged_page_attention_v3_tilelang(
    queries: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    softmax_aux: jax.Array | None = None,
    *,
    softmax_scale: float = 1.0,
    sliding_window: int | None = None,
    logits_soft_cap: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    chunk_prefill_size: int | None = None,
    num_kv_pages_per_block: int | None = None,
    num_queries_per_block: int | None = None,
    vmem_limit_bytes: int | None = None,
    chunk_size: int | None = None,
    alibi_slopes: jax.Array | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Execute RPA v3 via two-stage TileLang KV-cache write + Tensor-Core attention."""
    _ = chunk_prefill_size, vmem_limit_bytes, num_queries_per_block
    if chunk_size is not None or alibi_slopes is not None:
        raise EjkernelRuntimeError(
            "tile-lang ragged_page_attention_v3 does not implement chunk_size/alibi_slopes; the "
            "RaggedPageAttentionv3 module routes such calls to the XLA implementation."
        )
    if softmax_aux is not None:
        softmax_aux = reduce_sinks_to_per_head(
            softmax_aux, num_q_heads=queries.shape[1], num_kv_heads=keys.shape[1]
        ).astype(softmax_aux.dtype)

    if not has_tilelang_ffi_support():
        raise EjkernelRuntimeError("tile-lang ragged_page_attention_v3 requires `tilelang` + `jax_tvm_ffi`.")
    if keys.shape != values.shape:
        raise EjkernelRuntimeError("tile-lang ragged_page_attention_v3 requires keys and values to share shape.")
    if keys.dtype != values.dtype or keys.dtype != kv_cache.dtype:
        raise EjkernelRuntimeError(
            "tile-lang ragged_page_attention_v3 requires keys, values and kv_cache to share dtype."
        )
    if kv_lens.dtype != jnp.int32 or block_tables.dtype != jnp.int32:
        raise EjkernelRuntimeError("tile-lang ragged_page_attention_v3 requires int32 kv_lens and block_tables.")
    if query_start_loc.dtype != jnp.int32 or distribution.dtype != jnp.int32:
        raise EjkernelRuntimeError("tile-lang ragged_page_attention_v3 requires int32 query_start_loc and distribution.")
    if distribution.shape != (3,):
        raise EjkernelRuntimeError("tile-lang ragged_page_attention_v3 requires distribution shape (3,).")

    total_tokens, num_q_heads, head_dim = map(int, queries.shape)
    key_tokens, num_kv_heads, key_dim = map(int, keys.shape)
    num_pages, page_size, kv_groups, kv_packing, head_dim_padded = map(int, kv_cache.shape)
    max_num_seqs = int(kv_lens.shape[0])
    if key_tokens != total_tokens or key_dim != head_dim:
        raise EjkernelRuntimeError("tile-lang ragged_page_attention_v3 requires Q/K/V token and head dims to match.")
    if num_q_heads % num_kv_heads != 0:
        raise EjkernelRuntimeError("tile-lang ragged_page_attention_v3 requires num_q_heads divisible by num_kv_heads.")
    if block_tables.shape[0] % max_num_seqs != 0:
        raise EjkernelRuntimeError("tile-lang ragged_page_attention_v3 requires flat block_tables divisible by kv_lens.")
    if query_start_loc.shape[0] != max_num_seqs + 1:
        raise EjkernelRuntimeError(
            "tile-lang ragged_page_attention_v3 requires query_start_loc length max_num_seqs + 1."
        )
    expected_packing = _get_dtype_packing(kv_cache.dtype)
    if kv_packing != expected_packing:
        raise EjkernelRuntimeError("tile-lang ragged_page_attention_v3 kv_cache packing does not match dtype.")
    combined_heads = kv_groups * kv_packing
    kv_pair_in_head_dim = (
        head_dim == 64 and combined_heads == _align_to(num_kv_heads, kv_packing) and head_dim_padded == 128
    )
    if not kv_pair_in_head_dim and combined_heads < num_kv_heads * 2:
        raise EjkernelRuntimeError("tile-lang ragged_page_attention_v3 kv_cache does not contain all K/V heads.")
    if head_dim_padded < head_dim:
        raise EjkernelRuntimeError("tile-lang ragged_page_attention_v3 requires padded cache head dim >= head_dim.")
    if softmax_aux is not None and softmax_aux.shape != (num_q_heads,):
        raise EjkernelRuntimeError("tile-lang ragged_page_attention_v3 requires softmax_aux shape (num_q_heads,).")

    if total_tokens == 0 or max_num_seqs == 0 or num_pages == 0:
        return queries, kv_cache

    pages_per_seq = int(block_tables.shape[0]) // max_num_seqs
    scale = (1.0 / math.sqrt(head_dim)) if softmax_scale is None else float(softmax_scale)
    window = -1 if sliding_window is None else int(sliding_window)
    soft_cap = -1.0 if logits_soft_cap is None else float(logits_soft_cap)
    q_scale_value = -1.0 if q_scale is None else float(q_scale)
    k_scale_value = -1.0 if k_scale is None else float(k_scale)
    v_scale_value = -1.0 if v_scale is None else float(v_scale)
    has_aux = softmax_aux is not None
    aux_buf = softmax_aux if has_aux else jnp.empty((num_q_heads,), dtype=kv_cache.dtype)

    block_tables_2d = block_tables.reshape(max_num_seqs, pages_per_seq)

    # Step 1: In-place aliased KV-cache write (race-free, zero JAX-side scatter).
    kv_write_ffi = _get_kv_write_ffi(
        total_tokens=total_tokens,
        max_num_seqs=max_num_seqs,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_pages=num_pages,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        kv_groups=kv_groups,
        kv_packing=kv_packing,
        head_dim_padded=head_dim_padded,
        kv_pair_in_head_dim=kv_pair_in_head_dim,
        kv_dtype=kv_cache.dtype,
    )
    updated_cache = kv_write_ffi(keys, values, kv_cache, kv_lens, block_tables_2d, query_start_loc, distribution)

    q_heads_per_kv = num_q_heads // num_kv_heads

    # Step 2: Tensor-Core Grouped-Head Decode / Split-K, Blocked Prefill, or Fallback.
    if head_dim < 16 or (head_dim % 16 != 0):
        attn_args_5d = (queries, updated_cache, kv_lens, block_tables_2d, query_start_loc, distribution, aux_buf)
        max_block_k = 32 if head_dim >= 128 else 64
        block_k = (
            max_block_k
            if num_kv_pages_per_block is None
            else min(max_block_k, max(1, int(num_kv_pages_per_block)) * page_size)
        )
        stages = 2 if num_stages is None else max(1, min(3, int(num_stages)))
        ffi = _get_fallback_ffi(
            total_tokens=total_tokens,
            max_num_seqs=max_num_seqs,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            num_pages=num_pages,
            page_size=page_size,
            pages_per_seq=pages_per_seq,
            kv_groups=kv_groups,
            kv_packing=kv_packing,
            head_dim_padded=head_dim_padded,
            kv_pair_in_head_dim=kv_pair_in_head_dim,
            block_k=block_k,
            softmax_scale=scale,
            sliding_window=window,
            logits_soft_cap=soft_cap,
            q_scale=q_scale_value,
            k_scale=k_scale_value,
            v_scale=v_scale_value,
            has_softmax_aux=has_aux,
            q_dtype=queries.dtype,
            kv_dtype=kv_cache.dtype,
            aux_dtype=aux_buf.dtype,
            num_stages=stages,
            threads=128,
        )
        return ffi(*attn_args_5d), updated_cache

    # Zero-copy 4D view [P, PS, KG * KP, DP] matching unified_attention's 4D cp.async path.
    updated_cache_4d = updated_cache.reshape(num_pages, page_size, combined_heads, head_dim_padded)
    attn_args = (queries, updated_cache_4d, kv_lens, block_tables_2d, query_start_loc, distribution, aux_buf)

    if total_tokens > max_num_seqs and q_heads_per_kv <= 64:
        block_m, block_n, stages, threads = _select_prefill_schedule(
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            num_pages=num_pages,
            page_size=page_size,
            kv_groups=kv_groups,
            kv_packing=kv_packing,
            head_dim=head_dim,
            head_dim_padded=head_dim_padded,
            kv_dtype=kv_cache.dtype,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        prefill_ffi = _get_prefill_ffi(
            total_tokens=total_tokens,
            max_num_seqs=max_num_seqs,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            num_pages=num_pages,
            page_size=page_size,
            pages_per_seq=pages_per_seq,
            kv_groups=kv_groups,
            kv_packing=kv_packing,
            head_dim_padded=head_dim_padded,
            kv_pair_in_head_dim=kv_pair_in_head_dim,
            block_m=block_m,
            block_n=block_n,
            softmax_scale=scale,
            sliding_window=window,
            logits_soft_cap=soft_cap,
            q_scale=q_scale_value,
            k_scale=k_scale_value,
            v_scale=v_scale_value,
            has_softmax_aux=has_aux,
            q_dtype=queries.dtype,
            kv_dtype=kv_cache.dtype,
            aux_dtype=aux_buf.dtype,
            num_stages=stages,
            threads=threads,
        )
        return prefill_ffi(*attn_args), updated_cache

    block_h, block_n, num_splits, stages, threads = _select_grouped_schedule(
        total_tokens=total_tokens,
        max_num_seqs=max_num_seqs,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        num_pages=num_pages,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        kv_groups=kv_groups,
        kv_packing=kv_packing,
        head_dim=head_dim,
        head_dim_padded=head_dim_padded,
        kv_dtype=kv_cache.dtype,
        num_kv_pages_per_block=num_kv_pages_per_block,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    grouped_ffi = _get_grouped_ffi(
        total_tokens=total_tokens,
        max_num_seqs=max_num_seqs,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_pages=num_pages,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        kv_groups=kv_groups,
        kv_packing=kv_packing,
        head_dim_padded=head_dim_padded,
        kv_pair_in_head_dim=kv_pair_in_head_dim,
        block_h=block_h,
        block_n=block_n,
        num_splits=num_splits,
        softmax_scale=scale,
        sliding_window=window,
        logits_soft_cap=soft_cap,
        q_scale=q_scale_value,
        k_scale=k_scale_value,
        v_scale=v_scale_value,
        has_softmax_aux=has_aux,
        q_dtype=queries.dtype,
        kv_dtype=kv_cache.dtype,
        aux_dtype=aux_buf.dtype,
        num_stages=stages,
        threads=threads,
    )
    if num_splits == 1:
        return grouped_ffi(*attn_args), updated_cache

    o_partial, m_partial, l_partial = grouped_ffi(*attn_args)
    combine_ffi = _get_combine_ffi(
        total_tokens=total_tokens,
        num_q_heads=num_q_heads,
        head_dim=head_dim,
        num_splits=num_splits,
        v_scale=v_scale_value,
        q_dtype=queries.dtype,
    )
    return combine_ffi(o_partial, m_partial, l_partial), updated_cache


__all__ = [
    "_get_combine_ffi",
    "_get_fallback_ffi",
    "_get_grouped_ffi",
    "_get_kv_write_ffi",
    "_get_prefill_ffi",
    "_select_grouped_schedule",
    "_select_prefill_schedule",
    "ragged_page_attention_v3_tilelang",
]
