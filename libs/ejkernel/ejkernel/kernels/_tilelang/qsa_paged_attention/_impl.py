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

"""JAX glue, FFI caching, and Blackwell schedule dispatch for TileLang QSA paged attention."""

from __future__ import annotations

import math
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ._kernel import (
    _align_to,
    _next_pow2,
    make_qsa_paged_attn_prim_func,
    make_qsa_paged_attn_splitk_combine_prim_func,
    resolve_qsa_block_h,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
# Disable SM100 TMA/warp-spec on dynamic paged gathers AND preserve exact IEEE
# FP32 exp2/log2/div (no tl.enable_fast_math) for multi-layer Qwen4 parity.
_PAGED_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}

_ATTN_PRIM_CACHE: dict[tuple, object] = {}
_ATTN_FFI_CACHE: dict[tuple, callable] = {}
_COMBINE_PRIM_CACHE: dict[tuple, object] = {}
_COMBINE_FFI_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _prev_pow2(x: int) -> int:
    v = max(1, int(x))
    return 1 << (v.bit_length() - 1)


def _select_qsa_schedule(
    *,
    total_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_sel_blocks: int,
    compress_ratio: int,
    kv_dtype,
) -> tuple[int, int, int, int]:
    """Select ``(block_h, block_n, num_splits, threads)`` for Blackwell B300/Hopper."""
    d_pad = _align_to(head_dim, 16)
    groups = num_q_heads // num_kv_heads
    bh_probe = resolve_qsa_block_h(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        block_n=32,
        head_dim_pad=d_pad,
        kv_dtype=kv_dtype,
    )
    head_groups = (groups + bh_probe - 1) // bh_probe
    base_ctas = max(1, total_tokens * num_kv_heads * head_groups)

    # Saturate B300's 148 SMs (~296 target CTAs) on small-T decode via Split-K,
    # keeping FP32 partial accumulators L2-resident (<= 32 MiB).
    use_splitk = base_ctas < 296 and num_sel_blocks >= 8
    if use_splitk:
        block_n = 32
        min_blocks_per_split = max(1, (block_n + compress_ratio - 1) // compress_ratio)
        max_by_work = num_sel_blocks // min_blocks_per_split
        target_splits = (296 + base_ctas - 1) // base_ctas
        raw_splits = min(64, max_by_work, target_splits)
        num_splits = _prev_pow2(raw_splits) if raw_splits >= 2 else 1
        partial_slice_bytes = total_tokens * num_q_heads * head_dim * 4
        while num_splits > 1 and num_splits * partial_slice_bytes > 32 * 1024 * 1024:
            num_splits //= 2
    else:
        num_splits = 1

    if num_splits > 1:
        block_n = 32
    else:
        # Single-pass prefill: BN=64 doubles Tensor-Core N and halves online-softmax syncs
        # while fitting easily inside <= 96 KiB SMEM (2 CTAs/SM on B300) for D <= 256.
        block_n = 64 if (d_pad <= 256 and bh_probe <= 32) else 32

    block_h = resolve_qsa_block_h(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        block_n=block_n,
        head_dim_pad=d_pad,
        kv_dtype=kv_dtype,
    )

    # Clamp threads so MMA warp partitions stay legal for both QK^T (BH x BN) and PV (BH x D_PAD).
    max_warps_qk = max(1, (block_h // 16) * (block_n // 16))
    max_warps_pv = max(1, (block_h // 16) * (d_pad // 16))
    max_warps = _prev_pow2(min(max_warps_qk, max_warps_pv))
    desired_warps = 4 if (block_n >= 64 or block_h >= 32) else 2
    threads = max(32, min(desired_warps, max_warps) * 32)
    return block_h, block_n, num_splits, threads


def _get_qsa_attn_ffi(
    *,
    total_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_pages: int,
    page_size: int,
    pages_per_seq: int,
    kv_head_slots: int,
    head_dim_padded: int,
    num_sel_blocks: int,
    compress_ratio: int,
    pair_in_head_dim: bool,
    k_headdim: int,
    softmax_scale: float,
    q_dtype,
    kv_dtype,
    block_h: int,
    block_n: int,
    num_splits: int,
    threads: int,
):
    is_splitk = int(num_splits) > 1
    swap_grid = int(total_tokens) > 65535
    use_int64_cache_idx = (int(num_pages) * int(page_size) * int(kv_head_slots) * int(head_dim_padded)) >= (1 << 30)
    prim_key = (
        num_q_heads,
        num_kv_heads,
        head_dim,
        page_size,
        pages_per_seq,
        kv_head_slots,
        head_dim_padded,
        num_sel_blocks,
        compress_ratio,
        bool(pair_in_head_dim),
        int(k_headdim),
        round(float(softmax_scale), 10),
        str(jnp.dtype(q_dtype)),
        str(jnp.dtype(kv_dtype)),
        block_h,
        block_n,
        is_splitk,
        threads,
        swap_grid,
        use_int64_cache_idx,
    )
    call_key = (prim_key, total_tokens, num_splits)
    with _LOCK:
        cached = _ATTN_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _ATTN_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_qsa_paged_attn_prim_func(
                total_tokens=total_tokens,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                num_pages=num_pages,
                page_size=page_size,
                pages_per_seq=pages_per_seq,
                kv_head_slots=kv_head_slots,
                head_dim_padded=head_dim_padded,
                num_sel_blocks=num_sel_blocks,
                compress_ratio=compress_ratio,
                pair_in_head_dim=pair_in_head_dim,
                k_headdim=k_headdim,
                softmax_scale=softmax_scale,
                q_dtype=q_dtype,
                kv_dtype=kv_dtype,
                block_h=block_h,
                block_n=block_n,
                num_splits=num_splits,
                threads=threads,
            )
            _ATTN_PRIM_CACHE[prim_key] = prim
        if is_splitk:
            out_spec = (
                jax.ShapeDtypeStruct((total_tokens, num_q_heads, num_splits, head_dim), jnp.float32),
                jax.ShapeDtypeStruct((total_tokens, num_q_heads, num_splits), jnp.float32),
                jax.ShapeDtypeStruct((total_tokens, num_q_heads, num_splits), jnp.float32),
            )
            name = "ejk_tilelang_qsa_paged_attn_splitk"
        else:
            out_spec = jax.ShapeDtypeStruct((total_tokens, num_q_heads, head_dim), kv_dtype)
            name = "ejk_tilelang_qsa_paged_attn_single"
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=out_spec,
            name=name,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_PAGED_PASS_CONFIGS,
        )
        _ATTN_FFI_CACHE[call_key] = ffi
        return ffi


def _get_splitk_combine_ffi(
    *,
    total_tokens: int,
    num_q_heads: int,
    head_dim: int,
    num_splits: int,
    out_dtype,
):
    swap_grid = int(total_tokens) > 65535
    max_splits = 64 if int(num_splits) <= 64 else _next_pow2(int(num_splits))
    prim_key = (num_q_heads, head_dim, max_splits, swap_grid, str(jnp.dtype(out_dtype)))
    call_key = (prim_key, total_tokens)
    with _LOCK:
        cached = _COMBINE_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _COMBINE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_qsa_paged_attn_splitk_combine_prim_func(
                total_tokens=total_tokens,
                num_q_heads=num_q_heads,
                head_dim=head_dim,
                num_splits=num_splits,
                out_dtype=out_dtype,
            )
            _COMBINE_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((total_tokens, num_q_heads, head_dim), out_dtype),
            name="ejk_tilelang_qsa_paged_attn_combine",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_PAGED_PASS_CONFIGS,
        )
        _COMBINE_FFI_CACHE[call_key] = ffi
        return ffi


def qsa_paged_attention_tilelang(
    queries: jax.Array,
    kv_pages: jax.Array,
    block_tables: jax.Array,
    block_ids: jax.Array,
    req_ids: jax.Array,
    logical_positions: jax.Array,
    valid: jax.Array,
    *,
    compress_ratio: int,
    softmax_scale: float | None = None,
    pair_in_head_dim: bool = False,
    k_headdim: int | None = None,
) -> jax.Array:
    """Execute native TileLang QSA block-aligned paged sparse gather attention."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang qsa_paged_attention requires both `tilelang` and `jax_tvm_ffi`.")

    total, num_q_heads, head_dim = (int(x) for x in queries.shape)
    if total == 0:
        return jnp.empty((0, num_q_heads, head_dim), dtype=kv_pages.dtype)

    num_pages = int(kv_pages.shape[0])
    page_size = int(kv_pages.shape[1])
    head_dim_padded = int(kv_pages.shape[-1])
    kv_head_slots = math.prod(int(d) for d in kv_pages.shape[2:-1])
    num_kv_heads = kv_head_slots if pair_in_head_dim else kv_head_slots // 2
    pages_per_seq = int(block_tables.shape[1])
    num_sel_blocks = int(block_ids.shape[1])
    ratio = int(compress_ratio)
    stored_k_dim = head_dim if k_headdim is None else int(k_headdim)
    scale = float(head_dim**-0.5 if softmax_scale is None else softmax_scale)

    kv_4d = kv_pages.reshape(num_pages, page_size, kv_head_slots, head_dim_padded)
    bt_i32 = block_tables.astype(jnp.int32)
    req_i32 = req_ids.astype(jnp.int32)
    log_i32 = logical_positions.astype(jnp.int32)
    val_i32 = valid.astype(jnp.int32)
    blk_i32 = block_ids.astype(jnp.int32) if num_sel_blocks > 0 else req_i32.reshape(total, 1)

    block_h, block_n, num_splits, threads = _select_qsa_schedule(
        total_tokens=total,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_sel_blocks=num_sel_blocks,
        compress_ratio=ratio,
        kv_dtype=kv_pages.dtype,
    )
    attn_ffi = _get_qsa_attn_ffi(
        total_tokens=total,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_pages=num_pages,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        kv_head_slots=kv_head_slots,
        head_dim_padded=head_dim_padded,
        num_sel_blocks=num_sel_blocks,
        compress_ratio=ratio,
        pair_in_head_dim=pair_in_head_dim,
        k_headdim=stored_k_dim,
        softmax_scale=scale,
        q_dtype=queries.dtype,
        kv_dtype=kv_pages.dtype,
        block_h=block_h,
        block_n=block_n,
        num_splits=num_splits,
        threads=threads,
    )

    if num_splits == 1:
        with jax.named_scope("ejk_tilelang_qsa_paged_attn"):
            return attn_ffi(queries, kv_4d, bt_i32, blk_i32, req_i32, log_i32, val_i32)

    with jax.named_scope("ejk_tilelang_qsa_paged_attn_splitk"):
        o_part, m_part, l_part = attn_ffi(queries, kv_4d, bt_i32, blk_i32, req_i32, log_i32, val_i32)

    combine_ffi = _get_splitk_combine_ffi(
        total_tokens=total,
        num_q_heads=num_q_heads,
        head_dim=head_dim,
        num_splits=num_splits,
        out_dtype=kv_pages.dtype,
    )
    with jax.named_scope("ejk_tilelang_qsa_paged_attn_combine"):
        return combine_ffi(o_part, m_part, l_part)


__all__ = (
    "_select_qsa_schedule",
    "qsa_paged_attention_tilelang",
)
