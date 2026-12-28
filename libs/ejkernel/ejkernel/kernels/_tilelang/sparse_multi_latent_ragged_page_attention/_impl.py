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

"""TileLang sparse MLA compilation caches, SMEM-aware launch heuristics, and runner.

Shares the in-place KV-cache write + metadata kernel and fused Split-K LSE
reduction kernel with ``multi_latent_ragged_page_attention`` so there is zero
duplicate code and zero JAX-side orchestration compute.
"""

from __future__ import annotations

import math
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call

from ..multi_latent_ragged_page_attention._impl import (
    _align_to,
    _get_kv_write_ffi,
    _get_token_meta_ffi,
    _select_block_h,
)
from ..multi_latent_ragged_page_attention._kernel import make_mla_splitk_reduce_prim_func
from ._kernel import (
    make_sparse_pooled_mla_prim_func,
    make_sparse_token_mla_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
# Disable SM100 TMA/warp-spec on dynamic paged gathers AND keep exact IEEE fp32
# exp2/log2/div (no --use_fast_math) to prevent multi-layer logit drift in
# GLM-5.3-Flash / GLM-5 while keeping HBM-bandwidth-bound decode at full speed.
_SPARSE_MLA_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
_SMEM_PIPELINE_BUDGET_BYTES = 180 * 1024
_SMEM_SINGLE_STAGE_BUDGET_BYTES = 200 * 1024
# Hopper/Blackwell exposes 227 KiB usable SMEM/CTA:
# - 2-stage + rem allows up to 212 KiB unmerged (live peak <= 180 KiB)
# - 3-stage + rem allows up to 224 KiB unmerged (live peak <= 192 KiB) when each
#   split processes >= 4 blocks, doubling in-flight cp.async latency hiding at the
#   same 1 CTA/SM occupancy (e.g., GLM-5.3-Flash 202 KiB, GLM-5 223 KiB).
_SMEM_UNMERGED_BUDGET_BYTES = 212 * 1024
_SMEM_3STAGE_LIVE_BUDGET_BYTES = 192 * 1024
_SMEM_3STAGE_UNMERGED_BUDGET_BYTES = 224 * 1024

_SPARSE_POOLED_PRIM_CACHE: dict[tuple, object] = {}
_SPARSE_POOLED_CACHE: dict[tuple, callable] = {}
_SPARSE_TOKEN_PRIM_CACHE: dict[tuple, object] = {}
_SPARSE_TOKEN_CACHE: dict[tuple, callable] = {}
_SPARSE_REDUCE_PRIM_CACHE: dict[tuple, object] = {}
_SPARSE_REDUCE_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _get_sparse_splitk_reduce_ffi(
    *,
    total_tokens: int,
    num_q_heads: int,
    num_splits: int,
    nope_dim: int,
    v_scale: float,
    dtype,
):
    """Retrieve (compiling on first call) the exact-IEEE Split-K LSE reduction FFI."""
    swap_grid = int(total_tokens) > 65535
    max_splits = 64 if int(num_splits) <= 64 else (1 << (int(num_splits) - 1).bit_length())
    prim_key = (
        num_q_heads,
        max_splits,
        swap_grid,
        nope_dim,
        round(float(v_scale), 8),
        str(jnp.dtype(dtype)),
    )
    call_key = (prim_key, total_tokens)
    with _LOCK:
        cached = _SPARSE_REDUCE_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _SPARSE_REDUCE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mla_splitk_reduce_prim_func(
                total_tokens=total_tokens,
                num_q_heads=num_q_heads,
                num_splits=num_splits,
                nope_dim=nope_dim,
                v_scale=v_scale,
                dtype=dtype,
            )
            _SPARSE_REDUCE_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((total_tokens, num_q_heads, nope_dim), dtype),
            name="ejk_tilelang_sparse_mla_reduce",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_SPARSE_MLA_PASS_CONFIGS,
        )
        _SPARSE_REDUCE_CACHE[call_key] = ffi
        return ffi


def _estimate_sparse_smem_bytes(
    *,
    block_h: int,
    block_k: int,
    nope_dim: int,
    pe_dim: int,
    elem_bytes: int,
    num_stages: int,
    aux_bytes: int,
) -> tuple[int, int]:
    """Return ``(live_peak_bytes, unmerged_bytes)`` SMEM estimates for sparse MLA kernels."""
    fixed = (block_h * nope_dim + block_h * pe_dim + block_h * block_k) * elem_bytes + aux_bytes
    stage_one = (block_k * nope_dim + block_k * pe_dim) * elem_bytes
    live_peak = fixed + num_stages * stage_one
    unmerged = fixed + (num_stages + (1 if num_stages >= 2 else 0)) * stage_one
    return live_peak, unmerged


def _select_sparse_launch_params(
    *,
    total_tokens: int,
    num_q_heads: int,
    page_size: int,
    nope_dim: int,
    pe_dim: int,
    width: int,
    chunk_size: int,
    dtype,
    use_int64_cache_idx: bool = False,
) -> tuple[bool, int, int, int, int, int]:
    """Select ``(use_pooled, block_h, block_k, num_stages, num_splits, threads)``."""
    _ = use_int64_cache_idx
    block_h, threads = _select_block_h(num_q_heads)
    elem_bytes = int(jnp.dtype(dtype).itemsize)
    use_pooled = (chunk_size in (16, 32, 64)) and (page_size >= chunk_size) and ((page_size % chunk_size) == 0)

    def _aux_bytes(pooled: bool) -> int:
        if not pooled:
            return 3 * 1024
        return 6 * 1024 if chunk_size == 16 else 5 * 1024

    def _fits_stages(bk: int, stages: int, aux_b: int) -> bool:
        kv_aligned = (
            ((bk * nope_dim * elem_bytes) >= 1024)
            and (((bk * nope_dim * elem_bytes) % 1024) == 0)
            and (pe_dim == 0 or (((bk * pe_dim * elem_bytes) >= 1024) and (((bk * pe_dim * elem_bytes) % 1024) == 0)))
        )
        if not kv_aligned:
            return False
        live, unmerged = _estimate_sparse_smem_bytes(
            block_h=block_h,
            block_k=bk,
            nope_dim=nope_dim,
            pe_dim=pe_dim,
            elem_bytes=elem_bytes,
            num_stages=stages,
            aux_bytes=aux_b,
        )
        if stages >= 3:
            return live <= _SMEM_3STAGE_LIVE_BUDGET_BYTES and unmerged <= _SMEM_3STAGE_UNMERGED_BUDGET_BYTES
        return live <= _SMEM_PIPELINE_BUDGET_BYTES and unmerged <= _SMEM_UNMERGED_BUDGET_BYTES

    aux_b = _aux_bytes(use_pooled)
    if use_pooled:
        # TileLang 0.1.9 hangs inside LayoutInference on pooled sparse MLA with
        # block_k=16 (swizzled (16, DN) K_nope_sh + K=16 GEMM). Always use
        # block_k=32 (which pairs two chunk_size=16 pools per MMA tile and keeps
        # threads=128/256 with 2x higher Tensor-Core arithmetic intensity).
        block_k = 32
        if chunk_size == 16:
            total_blocks = (width + 1) // 2
        elif chunk_size > block_k:
            total_blocks = width * (chunk_size // block_k)
        else:
            total_blocks = width
    else:
        preferred_bk = 64 if nope_dim <= 256 else 32
        if preferred_bk == 64 and _fits_stages(64, 2, aux_b):
            block_k = 64
        else:
            block_k = 32
        total_blocks = (width * chunk_size + block_k - 1) // block_k

    # Clamp CTA threads to available 16x16 MMA warp tiles so TileLang SM100
    # lowering never assigns more warps than (BH // 16) * (BK // 16).
    max_mma_threads = max(32, (block_h // 16) * (block_k // 16) * 32)
    threads = min(threads, max_mma_threads)

    # Calibrate Split-K BEFORE picking 2 vs 3 pipeline stages so we know
    # blocks_per_split:
    # - base_ctas <= 2 (B=1..2): >= 2 blocks/split (sp=32 on 64 blocks -> 2-stage
    #   T.Pipelined active even on B=1 while keeping reduce traffic at 4-8 MiB!)
    # - base_ctas > 2 (B=4..128): >= 4 blocks/split (sp=16 at B=4/8/16 -> even
    #   4-block splits with 3-stage T.Pipelined and 2x lighter reduce than sp=32/19!)
    head_groups = (num_q_heads + block_h - 1) // block_h
    base_ctas = total_tokens * head_groups
    if base_ctas < 148 and total_blocks >= 4:
        if base_ctas <= 2:
            min_blocks_per_split = 2
            split_cap = 32
        else:
            min_blocks_per_split = 4 if total_blocks >= 16 else 2
            split_cap = 32
        max_by_work = max(1, total_blocks // min_blocks_per_split)
        target_ctas = 148 if base_ctas <= 8 else 296
        partial_slice_bytes = total_tokens * num_q_heads * nope_dim * 4
        max_by_l2 = max(1, (32 * 1024 * 1024) // max(1, partial_slice_bytes))
        num_splits = max(1, min(split_cap, max_by_work, max_by_l2, (target_ctas + base_ctas - 1) // base_ctas))
    else:
        num_splits = 1

    blocks_per_split = total_blocks // max(1, num_splits)
    if blocks_per_split >= 4 and _fits_stages(block_k, 3, aux_b):
        num_stages = 3
    elif _fits_stages(block_k, 2, aux_b):
        num_stages = 2
    else:
        live1, _ = _estimate_sparse_smem_bytes(
            block_h=block_h,
            block_k=block_k,
            nope_dim=nope_dim,
            pe_dim=pe_dim,
            elem_bytes=elem_bytes,
            num_stages=1,
            aux_bytes=aux_b,
        )
        if live1 <= _SMEM_SINGLE_STAGE_BUDGET_BYTES:
            num_stages = 1
        elif use_pooled:
            # Keep block_k=32 for pooled MLA to avoid TileLang 0.1.9's BK=16 hang;
            # even at BH=64, DN=512, DPE=128, single-stage SMEM is ~130 KiB (< 200 KiB).
            num_stages = 1
        else:
            block_k = 16
            total_blocks = (width * chunk_size + block_k - 1) // block_k
            max_mma_threads = max(32, (block_h // 16) * (block_k // 16) * 32)
            threads = min(threads, max_mma_threads)
            num_stages = 2 if _fits_stages(16, 2, aux_b) else 1

    return use_pooled, block_h, block_k, num_stages, num_splits, threads


def _get_sparse_pooled_ffi(
    *,
    total_tokens: int,
    num_q_heads: int,
    num_pages: int,
    page_size: int,
    cache_dim: int,
    max_num_seqs: int,
    pages_per_seq: int,
    nope_dim: int,
    pe_dim: int,
    nope_dim_padded: int,
    width: int,
    block_h: int,
    block_k: int,
    num_splits: int,
    softmax_scale: float,
    sliding_window: int,
    logits_soft_cap: float,
    q_scale: float,
    k_scale: float,
    v_scale: float,
    dtype,
    num_stages: int,
    threads: int,
    chunk_size: int | None = None,
):
    """Retrieve (compiling on first call) the pooled sparse MLA TileLang FFI."""
    cs = int(page_size if chunk_size is None else chunk_size)
    is_splitk = int(num_splits) > 1
    swap_grid = int(total_tokens) > 65535
    use_int64_cache_idx = (int(num_pages) * int(page_size) * int(cache_dim)) >= (1 << 30)
    prim_key = (
        num_q_heads,
        page_size,
        cs,
        cache_dim,
        pages_per_seq,
        nope_dim,
        pe_dim,
        nope_dim_padded,
        width,
        block_h,
        block_k,
        is_splitk,
        swap_grid,
        use_int64_cache_idx,
        round(float(softmax_scale), 8),
        sliding_window,
        round(float(logits_soft_cap), 8),
        round(float(q_scale), 8),
        round(float(k_scale), 8),
        round(float(v_scale), 8),
        str(jnp.dtype(dtype)),
        num_stages,
        threads,
    )
    call_key = (prim_key, total_tokens, num_splits)
    with _LOCK:
        cached = _SPARSE_POOLED_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _SPARSE_POOLED_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_sparse_pooled_mla_prim_func(
                total_tokens=total_tokens,
                num_q_heads=num_q_heads,
                num_pages=num_pages,
                page_size=page_size,
                chunk_size=cs,
                cache_dim=cache_dim,
                max_num_seqs=max_num_seqs,
                pages_per_seq=pages_per_seq,
                nope_dim=nope_dim,
                pe_dim=pe_dim,
                nope_dim_padded=nope_dim_padded,
                width=width,
                block_h=block_h,
                block_k=block_k,
                num_splits=num_splits,
                softmax_scale=softmax_scale,
                sliding_window=sliding_window,
                logits_soft_cap=logits_soft_cap,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                dtype=dtype,
                num_stages=num_stages,
                threads=threads,
            )
            _SPARSE_POOLED_PRIM_CACHE[prim_key] = prim
        part_dtype = jnp.float32 if is_splitk else dtype
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((total_tokens, num_q_heads, num_splits, nope_dim), part_dtype),
                jax.ShapeDtypeStruct((total_tokens, num_q_heads, num_splits), jnp.float32),
            ),
            name="ejk_tilelang_sparse_pooled_mla",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_SPARSE_MLA_PASS_CONFIGS,
        )
        _SPARSE_POOLED_CACHE[call_key] = ffi
        return ffi


def _get_sparse_token_ffi(
    *,
    total_tokens: int,
    num_q_heads: int,
    num_pages: int,
    page_size: int,
    cache_dim: int,
    max_num_seqs: int,
    pages_per_seq: int,
    nope_dim: int,
    pe_dim: int,
    nope_dim_padded: int,
    width: int,
    chunk_size: int,
    block_h: int,
    block_k: int,
    num_splits: int,
    softmax_scale: float,
    sliding_window: int,
    logits_soft_cap: float,
    q_scale: float,
    k_scale: float,
    v_scale: float,
    dtype,
    num_stages: int,
    threads: int,
):
    """Retrieve (compiling on first call) the token/chunked sparse MLA TileLang FFI."""
    is_splitk = int(num_splits) > 1
    swap_grid = int(total_tokens) > 65535
    use_int64_cache_idx = (int(num_pages) * int(page_size) * int(cache_dim)) >= (1 << 30)
    prim_key = (
        num_q_heads,
        page_size,
        cache_dim,
        pages_per_seq,
        nope_dim,
        pe_dim,
        nope_dim_padded,
        width,
        chunk_size,
        block_h,
        block_k,
        is_splitk,
        swap_grid,
        use_int64_cache_idx,
        round(float(softmax_scale), 8),
        sliding_window,
        round(float(logits_soft_cap), 8),
        round(float(q_scale), 8),
        round(float(k_scale), 8),
        round(float(v_scale), 8),
        str(jnp.dtype(dtype)),
        num_stages,
        threads,
    )
    call_key = (prim_key, total_tokens, num_splits)
    with _LOCK:
        cached = _SPARSE_TOKEN_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _SPARSE_TOKEN_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_sparse_token_mla_prim_func(
                total_tokens=total_tokens,
                num_q_heads=num_q_heads,
                num_pages=num_pages,
                page_size=page_size,
                cache_dim=cache_dim,
                max_num_seqs=max_num_seqs,
                pages_per_seq=pages_per_seq,
                nope_dim=nope_dim,
                pe_dim=pe_dim,
                nope_dim_padded=nope_dim_padded,
                width=width,
                chunk_size=chunk_size,
                block_h=block_h,
                block_k=block_k,
                num_splits=num_splits,
                softmax_scale=softmax_scale,
                sliding_window=sliding_window,
                logits_soft_cap=logits_soft_cap,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                dtype=dtype,
                num_stages=num_stages,
                threads=threads,
            )
            _SPARSE_TOKEN_PRIM_CACHE[prim_key] = prim
        part_dtype = jnp.float32 if is_splitk else dtype
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((total_tokens, num_q_heads, num_splits, nope_dim), part_dtype),
                jax.ShapeDtypeStruct((total_tokens, num_q_heads, num_splits), jnp.float32),
            ),
            name="ejk_tilelang_sparse_token_mla",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_SPARSE_MLA_PASS_CONFIGS,
        )
        _SPARSE_TOKEN_CACHE[call_key] = ffi
        return ffi


def _run_sparse_mla_tilelang_native(
    queries_nope: jax.Array,
    queries_pe: jax.Array,
    keys_values: jax.Array,
    keys_pe: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    selected: jax.Array,
    *,
    chunk_size: int,
    softmax_scale: float | None,
    sliding_window: int | None,
    logits_soft_cap: float | None,
    q_scale: float | None,
    k_scale: float | None,
    v_scale: float | None,
    write_kv_cache: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Run in-place KV-cache write, sparse TileLang FlashMLA, and optional Split-K reduce."""
    total_tokens, num_q_heads, nope_dim = queries_nope.shape
    pe_dim = queries_pe.shape[-1]
    num_pages, page_size_per_pack, kv_packing, cache_dim = kv_cache.shape
    page_size = page_size_per_pack * kv_packing
    max_num_seqs = kv_lens.shape[0]
    pages_per_seq = block_tables.size // max_num_seqs
    width = selected.shape[1]
    nope_dim_padded = _align_to(nope_dim, 128)

    scale = (1.0 / math.sqrt(nope_dim + pe_dim)) if softmax_scale is None else float(softmax_scale)
    window = 0 if sliding_window is None else int(sliding_window)
    soft_cap = 0.0 if logits_soft_cap is None else float(logits_soft_cap)
    q_mul = 1.0 if q_scale is None else float(q_scale)
    k_mul = 1.0 if k_scale is None else float(k_scale)
    v_mul = 1.0 if v_scale is None else float(v_scale)

    block_tables_2d = block_tables.reshape(max_num_seqs, pages_per_seq)

    # Step 1: In-place KV cache write + ragged token layout metadata,
    # or read-only metadata when ``write_kv_cache=False`` (caller already wrote KV).
    if write_kv_cache:
        # For pure NoPE MLA (pe_dim == 0, cache_dim == nope_dim_padded), pass a valid
        # 1-wide view for KPe so the shared TVM-FFI buffer contract stays non-empty;
        # the write kernel never touches KPe when d < cache_dim == nope_dim_padded.
        kv_write_pe_dim = pe_dim if pe_dim > 0 else 1
        keys_pe_write = keys_pe if pe_dim > 0 else keys_values[:, :1]
        kv_write_ffi = _get_kv_write_ffi(
            total_tokens=total_tokens,
            num_pages=num_pages,
            page_size_per_pack=page_size_per_pack,
            kv_packing=kv_packing,
            cache_dim=cache_dim,
            max_num_seqs=max_num_seqs,
            pages_per_seq=pages_per_seq,
            nope_dim=nope_dim,
            pe_dim=kv_write_pe_dim,
            nope_dim_padded=nope_dim_padded,
            dtype=queries_nope.dtype,
        )
        updated_cache, seq_idx, q_pos, token_kv_len, token_valid = kv_write_ffi(
            keys_values,
            keys_pe_write,
            kv_cache,
            kv_lens,
            block_tables_2d,
            query_start_loc,
            distribution,
        )
    else:
        meta_ffi = _get_token_meta_ffi(
            total_tokens=total_tokens,
            max_num_seqs=max_num_seqs,
            prefill_q_threshold=0,
        )
        seq_idx, q_pos, token_kv_len, token_valid = meta_ffi(
            kv_lens,
            query_start_loc,
            distribution,
        )
        updated_cache = kv_cache
    flat_cache = updated_cache.reshape(num_pages, page_size, cache_dim)

    use_int64_cache_idx = (num_pages * page_size * cache_dim) >= (1 << 30)
    use_pooled, block_h, block_k, num_stages, num_splits, threads = _select_sparse_launch_params(
        total_tokens=total_tokens,
        num_q_heads=num_q_heads,
        page_size=page_size,
        nope_dim=nope_dim,
        pe_dim=pe_dim,
        width=width,
        chunk_size=chunk_size,
        dtype=queries_nope.dtype,
        use_int64_cache_idx=use_int64_cache_idx,
    )

    if use_pooled:
        single_subpage_tcopy = (chunk_size >= block_k) and ((chunk_size % block_k) == 0)
        cache_view = (
            updated_cache.reshape(num_pages * (page_size // block_k), block_k, cache_dim)
            if single_subpage_tcopy
            else flat_cache
        )
        attn_ffi = _get_sparse_pooled_ffi(
            total_tokens=total_tokens,
            num_q_heads=num_q_heads,
            num_pages=num_pages,
            page_size=page_size,
            chunk_size=chunk_size,
            cache_dim=cache_dim,
            max_num_seqs=max_num_seqs,
            pages_per_seq=pages_per_seq,
            nope_dim=nope_dim,
            pe_dim=pe_dim,
            nope_dim_padded=nope_dim_padded,
            width=width,
            block_h=block_h,
            block_k=block_k,
            num_splits=num_splits,
            softmax_scale=scale,
            sliding_window=window,
            logits_soft_cap=soft_cap,
            q_scale=q_mul,
            k_scale=k_mul,
            v_scale=v_mul,
            dtype=queries_nope.dtype,
            num_stages=num_stages,
            threads=threads,
        )
        scope_name = "ejk_tilelang_sparse_pooled_mla"
    else:
        cache_view = flat_cache
        attn_ffi = _get_sparse_token_ffi(
            total_tokens=total_tokens,
            num_q_heads=num_q_heads,
            num_pages=num_pages,
            page_size=page_size,
            cache_dim=cache_dim,
            max_num_seqs=max_num_seqs,
            pages_per_seq=pages_per_seq,
            nope_dim=nope_dim,
            pe_dim=pe_dim,
            nope_dim_padded=nope_dim_padded,
            width=width,
            chunk_size=chunk_size,
            block_h=block_h,
            block_k=block_k,
            num_splits=num_splits,
            softmax_scale=scale,
            sliding_window=window,
            logits_soft_cap=soft_cap,
            q_scale=q_mul,
            k_scale=k_mul,
            v_scale=v_mul,
            dtype=queries_nope.dtype,
            num_stages=num_stages,
            threads=threads,
        )
        scope_name = "ejk_tilelang_sparse_token_mla"

    queries_pe_arg = queries_pe if pe_dim > 0 else queries_nope[:, :, :1]
    with jax.named_scope(scope_name):
        o_part, lse_part = attn_ffi(
            queries_nope,
            queries_pe_arg,
            cache_view,
            block_tables_2d,
            seq_idx,
            q_pos,
            token_kv_len,
            token_valid,
            selected,
        )

    if num_splits == 1:
        return o_part.reshape(total_tokens, num_q_heads, nope_dim), updated_cache

    reduce_ffi = _get_sparse_splitk_reduce_ffi(
        total_tokens=total_tokens,
        num_q_heads=num_q_heads,
        num_splits=num_splits,
        nope_dim=nope_dim,
        v_scale=v_mul,
        dtype=queries_nope.dtype,
    )
    with jax.named_scope("ejk_tilelang_sparse_mla_reduce"):
        out = reduce_ffi(o_part, lse_part)
    return out, updated_cache


__all__ = (
    "_run_sparse_mla_tilelang_native",
    "_select_sparse_launch_params",
)
