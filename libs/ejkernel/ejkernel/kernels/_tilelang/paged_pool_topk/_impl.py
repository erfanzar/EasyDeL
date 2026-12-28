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

"""JAX glue for native TileLang paged pool scoring and exact radix top-k."""

from __future__ import annotations

import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ._kernel import (
    make_paged_pool_radix_topk_prim_func,
    make_paged_pool_score_and_topk_prim_func,
    make_paged_pool_score_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_SCORE_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
_SCORE_PRIM_CACHE: dict[tuple, object] = {}
_SCORE_CACHE: dict[tuple, callable] = {}
_TOPK_PRIM_CACHE: dict[tuple, object] = {}
_TOPK_CACHE: dict[tuple, callable] = {}
_FUSED_PRIM_CACHE: dict[tuple, object] = {}
_FUSED_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _get_score_ffi(
    total_rows: int,
    num_heads: int,
    head_dim: int,
    num_pages: int,
    pools_per_page: int,
    num_seqs: int,
    pages_per_seq: int,
    sm_scale: float,
    relu: bool,
    q_dtype,
    w_dtype,
    k_dtype,
):
    max_pools = pages_per_seq * pools_per_page
    bh = 64 if num_heads >= 64 else (32 if num_heads >= 32 else 16)
    bp = 64
    head_tiles = (num_heads + bh - 1) // bh
    # Keep Q resident in SMEM across multiple BP=64 K sub-tiles at medium/large batch
    # (B >= 32, e.g. GLM-5 decode B=32..64 and prefill): preserves same_page contiguous
    # loads for page_size=64/128, quarters redundant Q loads & Ozaki splits, and quarters
    # empty CTAs on long max_model_len caches.
    if total_rows >= 32 and head_dim <= 128 and head_tiles == 1 and bh <= 32 and max_pools >= 1024:
        sub_tiles = 4
    elif total_rows >= 256 and head_dim <= 128 and head_tiles == 1 and bh <= 32 and max_pools >= 256:
        sub_tiles = 2
    else:
        sub_tiles = 1
    threads = 256 if bh >= 64 else 128
    num_stages = 2
    swap_grid = total_rows > 65535
    use_int64_cache_idx = (int(num_pages) * int(pools_per_page) * int(head_dim)) >= 2_000_000_000
    prim_key = (
        num_heads,
        head_dim,
        pools_per_page,
        pages_per_seq,
        round(float(sm_scale), 8),
        bool(relu),
        str(jnp.dtype(q_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(k_dtype)),
        bp,
        bh,
        sub_tiles,
        num_stages,
        threads,
        swap_grid,
        use_int64_cache_idx,
    )
    call_key = (prim_key, total_rows)
    with _LOCK:
        cached = _SCORE_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _SCORE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_paged_pool_score_prim_func(
                total_rows=total_rows,
                num_heads=num_heads,
                head_dim=head_dim,
                num_pages=num_pages,
                pools_per_page=pools_per_page,
                num_seqs=num_seqs,
                pages_per_seq=pages_per_seq,
                sm_scale=float(sm_scale),
                relu=bool(relu),
                q_dtype=q_dtype,
                w_dtype=w_dtype,
                k_dtype=k_dtype,
                block_p=bp,
                block_h=bh,
                sub_tiles=sub_tiles,
                num_stages=num_stages,
                threads=threads,
            )
            _SCORE_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((total_rows, max_pools), jnp.float32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_SCORE_PASS_CONFIGS,
        )
        _SCORE_CACHE[call_key] = ffi
        return ffi


def _get_radix_topk_ffi(total_rows: int, max_pools: int, k: int):
    smem_tier = 4096 if int(max_pools) <= 4096 else 16384
    prim_key = (k, smem_tier)
    call_key = (k, smem_tier, total_rows)
    with _LOCK:
        cached = _TOPK_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _TOPK_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_paged_pool_radix_topk_prim_func(
                total_rows=total_rows,
                max_pools=max_pools,
                k=k,
            )
            _TOPK_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((total_rows, k), jnp.int32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _TOPK_CACHE[call_key] = ffi
        return ffi


def _get_fused_score_topk_ffi(
    total_rows: int,
    num_heads: int,
    head_dim: int,
    num_pages: int,
    pools_per_page: int,
    num_seqs: int,
    pages_per_seq: int,
    k: int,
    sm_scale: float,
    relu: bool,
    q_dtype,
    w_dtype,
    k_dtype,
):
    use_int64_cache_idx = (int(num_pages) * int(pools_per_page) * int(head_dim)) >= 2_000_000_000
    prim_key = (
        num_heads,
        head_dim,
        pools_per_page,
        pages_per_seq,
        int(k),
        round(float(sm_scale), 8),
        bool(relu),
        str(jnp.dtype(q_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(k_dtype)),
        use_int64_cache_idx,
    )
    call_key = (prim_key, total_rows)
    with _LOCK:
        cached = _FUSED_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _FUSED_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_paged_pool_score_and_topk_prim_func(
                total_rows=total_rows,
                num_heads=num_heads,
                head_dim=head_dim,
                num_pages=num_pages,
                pools_per_page=pools_per_page,
                num_seqs=num_seqs,
                pages_per_seq=pages_per_seq,
                k=int(k),
                sm_scale=float(sm_scale),
                relu=bool(relu),
                q_dtype=q_dtype,
                w_dtype=w_dtype,
                k_dtype=k_dtype,
            )
            _FUSED_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((total_rows, int(k)), jnp.int32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_SCORE_PASS_CONFIGS,
        )
        _FUSED_CACHE[call_key] = ffi
        return ffi


def paged_pool_topk_tilelang(
    query: jax.Array,
    head_weights: jax.Array,
    pool_pages: jax.Array,
    block_tables: jax.Array,
    seq_ids: jax.Array,
    num_pools: jax.Array,
    *,
    k: int,
    sm_scale: float,
    relu: bool = True,
) -> jax.Array:
    """Execute native TileLang paged pool scoring and exact radix top-k."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang paged_pool_topk requires both `tilelang` and `jax_tvm_ffi`.")

    total, heads, dim = (int(x) for x in query.shape)
    num_pages, pools_per_page, _ = (int(x) for x in pool_pages.shape)
    num_seqs, pages_per_seq = (int(x) for x in block_tables.shape)
    max_pools = pages_per_seq * pools_per_page
    k_int = int(k)

    if total == 0 or k_int == 0:
        return jnp.empty((total, max(0, k_int)), dtype=jnp.int32)

    bt_i32 = block_tables.astype(jnp.int32)
    seq_i32 = seq_ids.astype(jnp.int32)
    npool_i32 = num_pools.astype(jnp.int32)

    # Single-launch fused score + SMEM radix top-k for pooled indexers (e.g. GLM-5.3-Flash
    # kpool=16, k=128, max_pools<=2048): eliminates the [T, max_pools] fp32 Scores HBM buffer
    # and second kernel launch. Large-k per-token indexers (e.g. GLM-5 k=2048) stay on the
    # multi-CTA parallel scorer + 256-thread SMEM radix top-k path to saturate all SMs at B=1.
    if (
        k_int <= 512
        and max_pools <= 2048
        and dim <= 128
        and heads <= 32
        and (total >= 16 or max_pools <= 1024 or k_int <= 256)
    ):
        fused_ffi = _get_fused_score_topk_ffi(
            total_rows=total,
            num_heads=heads,
            head_dim=dim,
            num_pages=num_pages,
            pools_per_page=pools_per_page,
            num_seqs=num_seqs,
            pages_per_seq=pages_per_seq,
            k=k_int,
            sm_scale=float(sm_scale),
            relu=bool(relu),
            q_dtype=query.dtype,
            w_dtype=head_weights.dtype,
            k_dtype=pool_pages.dtype,
        )
        return fused_ffi(query, head_weights, pool_pages, bt_i32, seq_i32, npool_i32)

    score_ffi = _get_score_ffi(
        total_rows=total,
        num_heads=heads,
        head_dim=dim,
        num_pages=num_pages,
        pools_per_page=pools_per_page,
        num_seqs=num_seqs,
        pages_per_seq=pages_per_seq,
        sm_scale=float(sm_scale),
        relu=bool(relu),
        q_dtype=query.dtype,
        w_dtype=head_weights.dtype,
        k_dtype=pool_pages.dtype,
    )
    scores = score_ffi(query, head_weights, pool_pages, bt_i32, seq_i32, npool_i32)

    score_bits = jax.lax.bitcast_convert_type(scores, jnp.int32)
    topk_ffi = _get_radix_topk_ffi(total, max_pools, k_int)
    return topk_ffi(score_bits, npool_i32)
