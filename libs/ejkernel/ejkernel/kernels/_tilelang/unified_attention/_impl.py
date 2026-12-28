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

"""JAX glue, two-level dynamic FFI caching, and schedule dispatch for TileLang unified attention."""

from __future__ import annotations

import math
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import get_gpu_smem_budget_bytes, has_tilelang_ffi_support
from ejkernel.errors import EjkernelRuntimeError

from ._kernel import (
    make_unified_fallback_prim_func,
    make_unified_grouped_gqa_prim_func,
    make_unified_prefill_prim_func,
    make_unified_splitk_combine_prim_func,
    resolve_grouped_block_h,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_PAGED_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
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
    """Return TileLang pass configs for paged ``cp.async`` kernels.

    Disables SM100 TMA lowering and warp specialization for dynamic-outer-dim
    indirect paged KV copies while keeping exact IEEE FP32 ``exp2``/``div``
    to prevent multi-layer 1-ULP decode drift at zero HBM-bound throughput cost.
    """
    _ = dtype
    return _PAGED_PASS_CONFIGS


def _pass_configs_for_combine(dtype) -> dict[str, bool] | None:
    """Return TileLang pass configs for the Split-K combine kernel."""
    _ = dtype
    return None


def _next_pow2(x: int) -> int:
    v = max(1, int(x))
    return 1 << (v - 1).bit_length()


def _threads_from_warps(num_warps: int | None, default_threads: int, *, max_threads: int = 128) -> int:
    if num_warps is None:
        return min(max_threads, default_threads)
    return max(32, min(max_threads, int(num_warps) * 32))


def _optional_head_buffer(array: jax.Array | None, queries: jax.Array, num_heads: int) -> tuple[jax.Array, bool]:
    """Validate and materialize an optional per-head buffer without JAX compute."""
    if array is None:
        return jax.lax.broadcast(jnp.asarray(0, dtype=queries.dtype), (num_heads,)), False
    if array.ndim != 1 or array.shape[0] != num_heads:
        raise EjkernelRuntimeError(f"optional head buffer must have shape ({num_heads},), got {array.shape}.")
    return array.astype(queries.dtype), True


def _optional_qq_bias(array: jax.Array | None, queries: jax.Array) -> tuple[jax.Array, bool, int]:
    """Validate and materialize an optional square QQ-bias matrix."""
    if array is None:
        return jax.lax.broadcast(jnp.asarray(0, dtype=queries.dtype), (1, 1)), False, 1
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise EjkernelRuntimeError(f"qq_bias must be square rank-2, got {array.shape}.")
    return array.astype(queries.dtype), True, int(array.shape[0])


def _select_grouped_schedule(
    *,
    total_tokens: int,
    num_seqs: int,
    num_q_heads: int,
    num_kv_heads: int,
    num_blocks: int,
    block_size: int,
    max_blocks_per_seq: int,
    head_dim: int,
    dtype,
    seq_threshold_3d: int | None,
    num_par_softmax_segments: int | None,
    num_warps: int | None,
    num_stages: int | None,
) -> tuple[int, int, int, int, int]:
    """Select ``(block_h, block_n, num_splits, num_stages, threads)`` for grouped-head decode."""
    elem_bytes = int(jnp.dtype(dtype).itemsize)
    q_heads_per_kv = num_q_heads // num_kv_heads
    max_tokens = max_blocks_per_seq * block_size

    # Prefer BN=32 whenever block_size is a multiple of 32 (including page_size=64)
    # for fp16/bf16 with head_dim <= 128: with Tensor-Core K_rem_shared + V_rem_shared,
    # BN=32 fits in 53.5 KiB SMEM at stages=2 (4 CTAs/SM on 227 KiB B300) or 69.5 KiB
    # at stages=3 (3 CTAs/SM) and yields 2x finer Split-K tile granularity than BN=64.
    if elem_bytes <= 2 and head_dim <= 128:
        if block_size >= 32 and (block_size % 32 == 0):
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
        dtype=dtype,
    )
    head_groups = (q_heads_per_kv + bh - 1) // bh

    _ = num_blocks
    same_page = (block_size >= block_n) and (block_size % block_n == 0)
    smem_base = (bh * head_dim + bh * block_n) * elem_bytes + 512
    kv_stage_bytes = 2 * block_n * head_dim * elem_bytes
    pipe2_budget = get_gpu_smem_budget_bytes(hopper_blackwell=112 * 1024, ampere=112 * 1024, small_gpu=88 * 1024)
    max_smem_budget = get_gpu_smem_budget_bytes(hopper_blackwell=160 * 1024, ampere=152 * 1024, small_gpu=92 * 1024)
    if same_page:
        # When stages >= 2, K_rem_shared + V_rem_shared adds 1 * kv_stage_bytes so every
        # boundary and short-split tile runs on Tensor Cores (never scalar). On 227 KiB
        # usable B300 SMEM:
        # - BN=32, D=128, BH=16, bf16: stages=2 -> 53.5 KiB (4 CTAs/SM, 8 warps/SM,
        #   T.Pipelined activates at >= 2 tiles = 64 tokens/split);
        #   stages=3 -> 69.5 KiB (3 CTAs/SM, deeper 3-stage cp.async for KV >= 8192).
        # - BN=64, D=128, BH=16, bf16: stages=2 -> 102.5 KiB (2 CTAs/SM).
        if num_stages is not None:
            stages = max(1, min(4, int(num_stages)))
        elif (smem_base + 4 * kv_stage_bytes <= 75 * 1024) and (
            max_tokens >= 8192 or (smem_base + 4 * kv_stage_bytes <= 56 * 1024)
        ):
            stages = 3
        elif smem_base + 3 * kv_stage_bytes <= pipe2_budget:
            stages = 2
        else:
            stages = 1
        while stages > 1 and (smem_base + (stages + 1) * kv_stage_bytes) > max_smem_budget:
            stages -= 1
    else:
        stages = 1

    max_useful_splits = max(1, (max_tokens + block_n - 1) // block_n)
    base_ctas = max(1, total_tokens * num_kv_heads * head_groups)

    if num_par_softmax_segments is not None:
        req_splits = max(1, int(num_par_softmax_segments))
        threshold_ok = seq_threshold_3d is None or num_seqs <= int(seq_threshold_3d)
        if req_splits > 1 and threshold_ok and max_tokens >= block_n * 2:
            num_splits = min(req_splits, 128, max_useful_splits)
        else:
            num_splits = 1
    elif (base_ctas < 1024 and max_tokens >= 512) or (base_ctas < 128 and max_tokens >= 256):
        # Target ~1024-2048 active CTAs across 148-SM Blackwell B300 while keeping
        # FP32 partial accumulators L2-resident (<= 32 MiB) and capping splits so
        # each split gets >= pipe_stages tiles at max_tokens (T.Pipelined active).
        target_ctas = 1024 if base_ctas <= 8 else 2048
        target_splits = max(2, _next_pow2((target_ctas + base_ctas - 1) // base_ctas))
        pipe_min_tokens = (stages * block_n) if (same_page and stages >= 2) else block_n
        if base_ctas <= 8:
            min_tokens_per_split = max(64, pipe_min_tokens)
            cap_splits = 128
        elif base_ctas <= 32:
            min_tokens_per_split = max(128, pipe_min_tokens)
            cap_splits = 64
        else:
            min_tokens_per_split = max(256, pipe_min_tokens)
            cap_splits = 32
        raw_max_splits = max(1, max_tokens // min_tokens_per_split)
        if max_tokens >= pipe_min_tokens * 2:
            raw_pipe_splits = max(1, max_tokens // pipe_min_tokens)
            pow2_pipe_splits = 1 << (raw_pipe_splits.bit_length() - 1)
            raw_max_splits = min(raw_max_splits, pow2_pipe_splits)
        num_splits = min(target_splits, cap_splits, raw_max_splits)
        partial_slice_bytes = total_tokens * num_q_heads * head_dim * 4
        while num_splits > 2 and num_splits * partial_slice_bytes > 32 * 1024 * 1024:
            num_splits //= 2
    else:
        num_splits = 1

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
    num_blocks: int,
    block_size: int,
    head_dim: int,
    dtype,
    num_warps: int | None,
    num_stages: int | None,
) -> tuple[int, int, int, int]:
    """Select ``(block_m, block_n, num_stages, threads)`` for blocked prefill."""
    elem_bytes = int(jnp.dtype(dtype).itemsize)
    gqa = num_q_heads // num_kv_heads
    if elem_bytes <= 2:
        block_m = 64
        if head_dim <= 128:
            if block_size == 32:
                block_n = 32
            elif block_size >= 64 and (block_size % 64 == 0):
                block_n = 64
            elif block_size >= 32 and (block_size % 32 == 0):
                block_n = 32
            else:
                block_n = 64
        else:
            block_n = 32
    else:
        block_m = 32 if gqa <= 32 else 64
        block_n = 32

    _ = num_blocks
    same_page = (block_size >= block_n) and (block_size % block_n == 0)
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
        while stages > 1 and (smem_base + stages * kv_stage_bytes) > max_smem_budget:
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


def _get_grouped_ffi(
    *,
    total_tokens: int,
    num_seqs: int,
    num_q_heads: int,
    num_kv_heads: int,
    num_blocks: int,
    block_size: int,
    max_blocks_per_seq: int,
    head_dim: int,
    block_h: int | None = None,
    block_n: int,
    num_splits: int,
    qq_dim: int,
    softmax_scale: float,
    sliding_window: int,
    logits_soft_cap: float,
    has_alibi: bool,
    has_qq_bias: bool,
    has_softmax_aux: bool,
    dtype,
    num_stages: int,
    threads: int,
):
    resolved_bh = (
        resolve_grouped_block_h(
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            block_n=block_n,
            head_dim=head_dim,
            dtype=dtype,
        )
        if block_h is None
        else int(block_h)
    )
    is_splitk = max(1, int(num_splits)) > 1
    swap_grid = int(total_tokens) > 65535
    bsearch_steps = 16 if int(num_seqs) <= 32768 else max(1, int(num_seqs).bit_length())
    use_int64_cache_idx = (int(num_blocks) * int(block_size) * int(num_kv_heads) * int(head_dim)) >= 2_000_000_000
    pass_configs = _pass_configs_for_paged(dtype)
    prim_key = (
        num_q_heads,
        num_kv_heads,
        block_size,
        max_blocks_per_seq,
        head_dim,
        resolved_bh,
        block_n,
        is_splitk,
        swap_grid,
        bsearch_steps,
        use_int64_cache_idx,
        qq_dim,
        round(float(softmax_scale), 8),
        sliding_window,
        round(float(logits_soft_cap), 8),
        bool(has_alibi),
        bool(has_qq_bias),
        bool(has_softmax_aux),
        str(jnp.dtype(dtype)),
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
            prim = make_unified_grouped_gqa_prim_func(
                total_tokens=total_tokens,
                num_seqs=num_seqs,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                num_blocks=num_blocks,
                block_size=block_size,
                max_blocks_per_seq=max_blocks_per_seq,
                head_dim=head_dim,
                block_h=resolved_bh,
                block_n=block_n,
                num_splits=num_splits,
                qq_dim=qq_dim,
                softmax_scale=softmax_scale,
                sliding_window=sliding_window,
                logits_soft_cap=logits_soft_cap,
                has_alibi=has_alibi,
                has_qq_bias=has_qq_bias,
                has_softmax_aux=has_softmax_aux,
                dtype=dtype,
                num_stages=num_stages,
                threads=threads,
            )
            _GROUPED_PRIM_CACHE[prim_key] = prim
        if not is_splitk:
            out_spec = jax.ShapeDtypeStruct((total_tokens, num_q_heads, head_dim), dtype)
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
    dtype,
):
    swap_grid = int(total_tokens) > 65535
    max_splits = 128 if int(num_splits) <= 128 else _next_pow2(int(num_splits))
    comb_threads = (
        32 if (head_dim <= 128 and (head_dim % 4 == 0)) else (64 if (head_dim <= 256 and (head_dim % 4 == 0)) else 128)
    )
    pass_configs = _pass_configs_for_combine(dtype)
    prim_key = (num_q_heads, head_dim, max_splits, swap_grid, comb_threads, str(jnp.dtype(dtype)))
    call_key = (prim_key, total_tokens)
    with _LOCK:
        cached = _COMBINE_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _COMBINE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_unified_splitk_combine_prim_func(
                total_tokens=total_tokens,
                num_q_heads=num_q_heads,
                head_dim=head_dim,
                num_splits=num_splits,
                dtype=dtype,
                threads=comb_threads,
            )
            _COMBINE_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((total_tokens, num_q_heads, head_dim), dtype),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _COMBINE_FFI_CACHE[call_key] = ffi
        return ffi


def _get_prefill_ffi(
    *,
    total_tokens: int,
    num_seqs: int,
    num_q_heads: int,
    num_kv_heads: int,
    num_blocks: int,
    block_size: int,
    max_blocks_per_seq: int,
    head_dim: int,
    block_m: int,
    block_n: int,
    qq_dim: int,
    softmax_scale: float,
    sliding_window: int,
    logits_soft_cap: float,
    has_alibi: bool,
    has_qq_bias: bool,
    has_softmax_aux: bool,
    dtype,
    num_stages: int,
    threads: int,
):
    bsearch_steps = 16 if int(num_seqs) <= 32768 else max(1, int(num_seqs).bit_length())
    use_int64_cache_idx = (int(num_blocks) * int(block_size) * int(num_kv_heads) * int(head_dim)) >= 2_000_000_000
    pass_configs = _pass_configs_for_paged(dtype)
    prim_key = (
        num_q_heads,
        num_kv_heads,
        block_size,
        max_blocks_per_seq,
        head_dim,
        block_m,
        block_n,
        bsearch_steps,
        use_int64_cache_idx,
        qq_dim,
        round(float(softmax_scale), 8),
        sliding_window,
        round(float(logits_soft_cap), 8),
        bool(has_alibi),
        bool(has_qq_bias),
        bool(has_softmax_aux),
        str(jnp.dtype(dtype)),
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
            prim = make_unified_prefill_prim_func(
                total_tokens=total_tokens,
                num_seqs=num_seqs,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                num_blocks=num_blocks,
                block_size=block_size,
                max_blocks_per_seq=max_blocks_per_seq,
                head_dim=head_dim,
                block_m=block_m,
                block_n=block_n,
                qq_dim=qq_dim,
                softmax_scale=softmax_scale,
                sliding_window=sliding_window,
                logits_soft_cap=logits_soft_cap,
                has_alibi=has_alibi,
                has_qq_bias=has_qq_bias,
                has_softmax_aux=has_softmax_aux,
                dtype=dtype,
                num_stages=num_stages,
                threads=threads,
            )
            _PREFILL_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((total_tokens, num_q_heads, head_dim), dtype),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _PREFILL_FFI_CACHE[call_key] = ffi
        return ffi


def _get_fallback_ffi(
    *,
    total_tokens: int,
    num_seqs: int,
    num_q_heads: int,
    num_kv_heads: int,
    num_blocks: int,
    block_size: int,
    max_blocks_per_seq: int,
    head_dim: int,
    block_k: int,
    qq_dim: int,
    softmax_scale: float,
    sliding_window: int,
    logits_soft_cap: float,
    has_alibi: bool,
    has_qq_bias: bool,
    has_softmax_aux: bool,
    dtype,
    num_stages: int,
):
    swap_grid = int(total_tokens) > 65535
    bsearch_steps = 16 if int(num_seqs) <= 32768 else max(1, int(num_seqs).bit_length())
    prim_key = (
        num_q_heads,
        num_kv_heads,
        block_size,
        max_blocks_per_seq,
        head_dim,
        block_k,
        swap_grid,
        bsearch_steps,
        qq_dim,
        round(float(softmax_scale), 8),
        sliding_window,
        round(float(logits_soft_cap), 8),
        bool(has_alibi),
        bool(has_qq_bias),
        bool(has_softmax_aux),
        str(jnp.dtype(dtype)),
        num_stages,
    )
    call_key = (prim_key, total_tokens)
    with _LOCK:
        cached = _FALLBACK_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _FALLBACK_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_unified_fallback_prim_func(
                total_tokens=total_tokens,
                num_seqs=num_seqs,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                num_blocks=num_blocks,
                block_size=block_size,
                max_blocks_per_seq=max_blocks_per_seq,
                head_dim=head_dim,
                block_k=block_k,
                qq_dim=qq_dim,
                softmax_scale=softmax_scale,
                sliding_window=sliding_window,
                logits_soft_cap=logits_soft_cap,
                has_alibi=has_alibi,
                has_qq_bias=has_qq_bias,
                has_softmax_aux=has_softmax_aux,
                dtype=dtype,
                num_stages=num_stages,
            )
            _FALLBACK_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((total_tokens, num_q_heads, head_dim), dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FALLBACK_FFI_CACHE[call_key] = ffi
        return ffi


def unified_attention_tilelang(
    queries: jax.Array,
    key_cache: jax.Array,
    value_cache: jax.Array,
    kv_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    alibi_slopes: jax.Array | None = None,
    qq_bias: jax.Array | None = None,
    softmax_aux: jax.Array | None = None,
    *,
    softmax_scale: float | None = None,
    causal: bool = True,
    sliding_window: int | None = None,
    logits_soft_cap: float | None = None,
    seq_threshold_3d: int | None = None,
    num_par_softmax_segments: int | None = None,
    block_dim: int = 128,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> jax.Array:
    """Dispatch unified paged causal attention to Blackwell-optimized TileLang kernels."""
    _ = block_dim

    if not causal:
        raise EjkernelRuntimeError("tile-lang unified_attention only supports causal attention.")
    if not has_tilelang_ffi_support():
        raise EjkernelRuntimeError("tile-lang unified_attention requires `tilelang` + `jax_tvm_ffi`.")
    if key_cache.shape != value_cache.shape:
        raise EjkernelRuntimeError("tile-lang unified_attention requires key/value caches to share shape.")
    if queries.dtype != key_cache.dtype or queries.dtype != value_cache.dtype:
        raise EjkernelRuntimeError("tile-lang unified_attention requires all tensors to share dtype.")
    if kv_lens.dtype != jnp.int32 or block_tables.dtype != jnp.int32 or query_start_loc.dtype != jnp.int32:
        raise EjkernelRuntimeError("tile-lang unified_attention requires int32 metadata.")

    total_tokens, num_q_heads, head_dim = map(int, queries.shape)
    num_blocks, block_size, num_kv_heads, cache_dim = map(int, key_cache.shape)
    num_seqs, max_blocks_per_seq = map(int, block_tables.shape)
    if cache_dim != head_dim:
        raise EjkernelRuntimeError("tile-lang unified_attention requires matching query/cache head_dim.")
    if num_q_heads % num_kv_heads != 0:
        raise EjkernelRuntimeError("tile-lang unified_attention requires num_q_heads divisible by num_kv_heads.")
    if kv_lens.shape[0] != num_seqs or query_start_loc.shape[0] != num_seqs + 1:
        raise EjkernelRuntimeError("tile-lang unified_attention metadata shapes do not match num_seqs.")
    if int(query_start_loc.shape[0]) == 0:
        raise EjkernelRuntimeError("tile-lang unified_attention requires non-empty query_start_loc.")
    if total_tokens == 0 or num_seqs == 0:
        return queries

    alibi_buf, has_alibi = _optional_head_buffer(alibi_slopes, queries, num_q_heads)
    aux_buf, has_aux = _optional_head_buffer(softmax_aux, queries, num_q_heads)
    qq_buf, has_qq, qq_dim = _optional_qq_bias(qq_bias, queries)
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(head_dim)
    window = 0 if sliding_window is None else max(0, int(sliding_window))
    soft_cap = 0.0 if logits_soft_cap is None else float(logits_soft_cap)
    q_heads_per_kv = num_q_heads // num_kv_heads

    kernel_args = (
        queries,
        key_cache,
        value_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        alibi_buf,
        qq_buf,
        aux_buf,
    )

    if head_dim < 16 or (head_dim % 16 != 0):
        stages = 2 if num_stages is None else max(1, min(3, int(num_stages)))
        ffi = _get_fallback_ffi(
            total_tokens=total_tokens,
            num_seqs=num_seqs,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            num_blocks=num_blocks,
            block_size=block_size,
            max_blocks_per_seq=max_blocks_per_seq,
            head_dim=head_dim,
            block_k=block_size,
            qq_dim=qq_dim,
            softmax_scale=scale,
            sliding_window=window,
            logits_soft_cap=soft_cap,
            has_alibi=has_alibi,
            has_qq_bias=has_qq,
            has_softmax_aux=has_aux,
            dtype=queries.dtype,
            num_stages=stages,
        )
        return ffi(*kernel_args)

    if total_tokens > num_seqs and q_heads_per_kv <= 64:
        block_m, block_n, stages, threads = _select_prefill_schedule(
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            num_blocks=num_blocks,
            block_size=block_size,
            head_dim=head_dim,
            dtype=queries.dtype,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        ffi = _get_prefill_ffi(
            total_tokens=total_tokens,
            num_seqs=num_seqs,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            num_blocks=num_blocks,
            block_size=block_size,
            max_blocks_per_seq=max_blocks_per_seq,
            head_dim=head_dim,
            block_m=block_m,
            block_n=block_n,
            qq_dim=qq_dim,
            softmax_scale=scale,
            sliding_window=window,
            logits_soft_cap=soft_cap,
            has_alibi=has_alibi,
            has_qq_bias=has_qq,
            has_softmax_aux=has_aux,
            dtype=queries.dtype,
            num_stages=stages,
            threads=threads,
        )
        return ffi(*kernel_args)

    block_h, block_n, num_splits, stages, threads = _select_grouped_schedule(
        total_tokens=total_tokens,
        num_seqs=num_seqs,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        num_blocks=num_blocks,
        block_size=block_size,
        max_blocks_per_seq=max_blocks_per_seq,
        head_dim=head_dim,
        dtype=queries.dtype,
        seq_threshold_3d=seq_threshold_3d,
        num_par_softmax_segments=num_par_softmax_segments,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    grouped_ffi = _get_grouped_ffi(
        total_tokens=total_tokens,
        num_seqs=num_seqs,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        num_blocks=num_blocks,
        block_size=block_size,
        max_blocks_per_seq=max_blocks_per_seq,
        head_dim=head_dim,
        block_h=block_h,
        block_n=block_n,
        num_splits=num_splits,
        qq_dim=qq_dim,
        softmax_scale=scale,
        sliding_window=window,
        logits_soft_cap=soft_cap,
        has_alibi=has_alibi,
        has_qq_bias=has_qq,
        has_softmax_aux=has_aux,
        dtype=queries.dtype,
        num_stages=stages,
        threads=threads,
    )
    if num_splits == 1:
        return grouped_ffi(*kernel_args)

    o_partial, m_partial, l_partial = grouped_ffi(*kernel_args)
    combine_ffi = _get_combine_ffi(
        total_tokens=total_tokens,
        num_q_heads=num_q_heads,
        head_dim=head_dim,
        num_splits=num_splits,
        dtype=queries.dtype,
    )
    return combine_ffi(o_partial, m_partial, l_partial)


__all__ = [
    "_get_combine_ffi",
    "_get_fallback_ffi",
    "_get_grouped_ffi",
    "_get_prefill_ffi",
    "_select_grouped_schedule",
    "_select_prefill_schedule",
    "unified_attention_tilelang",
]
