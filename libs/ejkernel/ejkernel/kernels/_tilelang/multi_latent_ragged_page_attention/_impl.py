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

"""TileLang FlashMLA compilation caches and native execution runner.

Separates KV-cache write + ragged token metadata computation from Tensor-Core
head-grouped Split-K decode attention and Q-blocked Blackwell prefill
attention with zero host synchronization:

1. ``mla_kv_write_and_meta`` updates ``kv_cache`` in place via
   ``input_output_aliases={2: 0}`` and emits ``(SeqIdx, QPos, TokenKVLen,
   TokenValid)``. When ``total_tokens >= 16``, prefill tokens belonging to
   sequences with ``q_len >= 16`` are tagged with ``TokenValid = -1``.
2. ``mla_prefill_plan`` (1-CTA GPU planner, ``total_tokens >= 16``) packs
   active prefill Q-blocks longest-causal-first into ``BlockMeta`` and emits
   ``PlanCounts``.
3. ``mla_flash_fwd`` runs Tensor-Core ``T.gemm`` FlashMLA with adaptive
   ``BH in {16, 32, 64}``, SMEM-bounded ``BN`` / ``num_stages`` (strictly under
   180 KB for pipelined configs on Blackwell B300), and adaptive Split-K to
   saturate SMs during low-batch decode while skipping ``TokenValid < 0``
   prefill tokens with zero output writes.
4. ``mla_splitk_reduce`` merges ``(OPart, LSEPart)`` when ``num_splits > 1``.
5. ``mla_prefill_fwd`` (``total_tokens >= 16``) runs Q-blocked ``BQ=64``
   Tensor-Core FlashMLA prefill with 2-stage ``T.Pipelined`` 128-bit
   ``cp.async`` over interior unmasked tiles, NaN-safe ``T.serial`` boundary
   handling, and in-place ``OIn -> OOut`` aliasing to preserve decode and
   padding outputs seamlessly in mixed batches.
6. ``mla_general_fwd`` handles ``float32`` or tiny/unaligned test shapes.
"""

from __future__ import annotations

import math
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import get_gpu_smem_budget_bytes, has_tilelang_ffi_support
from ejkernel.errors import EjkernelRuntimeError

from ._kernel import (
    make_mla_flash_fwd_prim_func,
    make_mla_general_fwd_prim_func,
    make_mla_kv_write_prim_func,
    make_mla_meta_prim_func,
    make_mla_prefill_fwd_prim_func,
    make_mla_prefill_plan_prim_func,
    make_mla_splitk_reduce_prim_func,
)

DEFAULT_MASK_VALUE = -2.381976426469702e38
_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_SMEM_PIPELINE_BUDGET_BYTES = 180 * 1024
_SMEM_SINGLE_STAGE_BUDGET_BYTES = 200 * 1024
# Hopper/Blackwell exposes 227 KiB usable SMEM/CTA; allow up to 212 KiB unmerged
# (live peak still <= 180 KiB) so 2-stage pipelined FlashMLA + rem buffers fit
# even for wide PE=128 NoPE-padded caches (e.g. GLM-5.3-Flash mla_cache_rope_width=128).
_SMEM_UNMERGED_BUDGET_BYTES = 212 * 1024
_PREFILL_Q_THRESHOLD = 16


# Disable SM100 TMA/warp-spec on dynamic paged gathers AND keep exact IEEE fp32
# exp2/log2/div (no --use_fast_math) to prevent multi-layer logit drift in
# DeepSeek-V3 / GLM-5 while keeping HBM-bandwidth-bound decode at full speed.
_MLA_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}


def _mla_pass_configs(dtype) -> dict[str, bool]:
    """Pass configs disabling SM100 TMA/WS on dynamic paged MLA with exact IEEE fp32 softmax/LSE math."""
    _ = dtype
    return dict(_MLA_PASS_CONFIGS)


_KV_WRITE_PRIM_CACHE: dict[tuple, object] = {}
_KV_WRITE_CACHE: dict[tuple, callable] = {}
_TOKEN_META_PRIM_CACHE: dict[tuple, object] = {}
_TOKEN_META_CACHE: dict[tuple, callable] = {}
_PREFILL_PLAN_PRIM_CACHE: dict[tuple, object] = {}
_PREFILL_PLAN_CACHE: dict[tuple, callable] = {}
_FLASH_FWD_PRIM_CACHE: dict[tuple, object] = {}
_FLASH_FWD_CACHE: dict[tuple, callable] = {}
_REDUCE_PRIM_CACHE: dict[tuple, object] = {}
_REDUCE_CACHE: dict[tuple, callable] = {}
_PREFILL_FWD_PRIM_CACHE: dict[tuple, object] = {}
_PREFILL_FWD_CACHE: dict[tuple, callable] = {}
_GENERAL_FWD_PRIM_CACHE: dict[tuple, object] = {}
_GENERAL_FWD_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _align_to(x: int, alignment: int) -> int:
    """Round *x* up to the nearest multiple of *alignment*."""
    return ((int(x) + int(alignment) - 1) // int(alignment)) * int(alignment)


def _dtype_packing(dtype) -> int:
    """Return the KV-cache packing factor ``32 // bits_per_element``."""
    return 32 // (jnp.dtype(dtype).itemsize * 8)


def _normalize_mla_block_hint(value: tuple[int, int, int] | list[int] | int | None, field_name: str) -> int | None:
    """Normalise a scalar or 3-tuple ``(decode, prefill, mixed)`` block hint."""
    if value is None or isinstance(value, int):
        return value
    if len(value) != 3:
        raise EjkernelRuntimeError(f"{field_name} must have exactly three entries.")
    return int(value[2])


def _select_block_h(num_q_heads: int) -> tuple[int, int]:
    """Select Tensor-Core head tile ``BH`` and CTA ``threads``."""
    if num_q_heads >= 64:
        return 64, 256
    if num_q_heads >= 32:
        return 32, 128
    return 16, 128


def _estimate_flash_smem_bytes(
    *,
    block_h: int,
    block_n: int,
    nope_dim: int,
    pe_dim: int,
    elem_bytes: int,
    num_stages: int,
    uses_tok_table: bool,
) -> int:
    """Estimate shared-memory footprint for ``make_mla_flash_fwd_prim_func``."""
    fixed = (block_h * nope_dim + block_h * pe_dim + block_h * block_n) * elem_bytes
    staged = (block_n * nope_dim + block_n * pe_dim) * elem_bytes
    if uses_tok_table:
        staged += 3 * block_n * 4
    return fixed + num_stages * staged


def _select_flash_mla_params(
    *,
    total_tokens: int,
    num_q_heads: int,
    page_size: int,
    pages_per_seq: int,
    nope_dim: int,
    pe_dim: int,
    dtype,
    kv_pages_hint: int | None,
) -> tuple[int, int, int, int, int]:
    """Choose ``(block_h, block_n, num_stages, num_splits, threads)`` within SMEM limits."""
    block_h, threads = _select_block_h(num_q_heads)
    elem_bytes = int(jnp.dtype(dtype).itemsize)
    max_tokens = pages_per_seq * page_size

    if kv_pages_hint is not None:
        requested = max(16, int(kv_pages_hint) * page_size)
        if requested >= 64:
            preferred_bn = 64
        elif requested >= 32:
            preferred_bn = 32
        else:
            preferred_bn = 16
        # On large nope_dim (>=384, e.g. DeepSeek-V3 / GLM-5 DN=512), both BN=16
        # (swizzled (16, 512) K=16 GEMM) and BN=64 (168 KiB single-stage SMEM,
        # 1 CTA/SM) hang TileLang 0.1.9 LayoutInference or lose pipelining;
        # always use BN=32 for 2-stage cp.async pipelining, 2 CTAs/SM, and ~7s compile.
        if nope_dim >= 384:
            preferred_bn = 32
    elif page_size == 16 and nope_dim >= 384:
        # Avoid BN=16 on nope_dim>=384: TileLang 0.1.9 hangs inside LayoutInference
        # on swizzled (16, 512) K_nope_sh with K=16 GEMM; BN=32 uses dual-page tiles.
        preferred_bn = 32
    else:
        preferred_bn = 64 if nope_dim <= 256 else 32

    pipeline_budget = get_gpu_smem_budget_bytes(
        hopper_blackwell=_SMEM_PIPELINE_BUDGET_BYTES,
        ampere=140 * 1024,
        small_gpu=84 * 1024,
    )
    single_budget = get_gpu_smem_budget_bytes(
        hopper_blackwell=_SMEM_SINGLE_STAGE_BUDGET_BYTES,
        ampere=152 * 1024,
        small_gpu=92 * 1024,
    )
    unmerged_budget = get_gpu_smem_budget_bytes(
        hopper_blackwell=_SMEM_UNMERGED_BUDGET_BYTES,
        ampere=156 * 1024,
        small_gpu=96 * 1024,
    )

    def _fit_stages(bn: int, bh: int = block_h) -> int:
        single_page = (page_size >= bn) and ((page_size % bn) == 0)
        uses_tok_table = not single_page
        kv_aligned = (
            ((bn * nope_dim * elem_bytes) >= 1024)
            and (((bn * nope_dim * elem_bytes) % 1024) == 0)
            and (pe_dim == 0 or (((bn * pe_dim * elem_bytes) >= 1024) and (((bn * pe_dim * elem_bytes) % 1024) == 0)))
        )
        if single_page and kv_aligned:
            fixed = (bh * nope_dim + bh * pe_dim + bh * bn) * elem_bytes + 4 * 1024
            stage_one = (bn * nope_dim + bn * pe_dim) * elem_bytes
            live2 = fixed + 2 * stage_one
            unmerged2 = fixed + 3 * stage_one
            if live2 <= pipeline_budget and unmerged2 <= unmerged_budget:
                return 2
        if (
            _estimate_flash_smem_bytes(
                block_h=bh,
                block_n=bn,
                nope_dim=nope_dim,
                pe_dim=pe_dim,
                elem_bytes=elem_bytes,
                num_stages=1,
                uses_tok_table=uses_tok_table,
            )
            <= single_budget
        ):
            return 1
        return 0

    block_n = preferred_bn
    num_stages = _fit_stages(block_n)
    # Prefer 2-stage pipelining when no explicit hint forced BN=64.
    if kv_pages_hint is None and block_n == 64 and num_stages < 2:
        if _fit_stages(32) >= 2:
            block_n = 32
            num_stages = 2
    while num_stages == 0 and block_h > 32 and single_budget < 120 * 1024:
        block_h //= 2
        num_stages = _fit_stages(block_n, block_h)
    while num_stages == 0 and block_n > 16:
        block_n //= 2
        num_stages = _fit_stages(block_n, block_h)
    if num_stages == 0:
        num_stages = 1

    # Upgrade to 3 pipeline stages for tiny BN=16 single-page tiles when comfortably in budget.
    if block_n == 16 and (page_size >= 16 and page_size % 16 == 0):
        smem3 = _estimate_flash_smem_bytes(
            block_h=block_h,
            block_n=16,
            nope_dim=nope_dim,
            pe_dim=pe_dim,
            elem_bytes=elem_bytes,
            num_stages=3,
            uses_tok_table=False,
        )
        if smem3 <= pipeline_budget:
            num_stages = 3

    max_tiles = (max_tokens + block_n - 1) // block_n
    # Keep BH=64 (threads=256) on large nope_dim: dropping to BH=32 with threads=128
    # (4 warps on a 32x32 tile with swizzled (32, 512) SMEM) triggers a TileLang 0.1.9
    # LayoutInference hang on T=1..2 decode.

    # Clamp CTA threads to available 16x16 MMA warp tiles so TileLang SM100
    # lowering never assigns more warps than (BH // 16) * (BN // 16).
    max_mma_threads = max(32, (block_h // 16) * (block_n // 16) * 32)
    threads = min(threads, max_mma_threads)

    head_groups = (num_q_heads + block_h - 1) // block_h
    base_ctas = total_tokens * head_groups
    if base_ctas <= 8 and max_tokens >= 256 and max_tiles >= 4:
        num_splits = max(1, min(64, max_tiles, (296 + base_ctas - 1) // base_ctas))
    elif base_ctas < 148 and max_tokens >= 256 and max_tiles >= 4:
        max_by_work = max(1, max_tiles // 2)
        num_splits = max(1, min(64, max_by_work, (296 + base_ctas - 1) // base_ctas))
    else:
        num_splits = 1

    return block_h, block_n, num_stages, num_splits, threads


def _estimate_prefill_smem_bytes(
    *,
    block_q: int,
    block_n: int,
    nope_dim: int,
    pe_dim: int,
    elem_bytes: int,
    num_stages: int,
    uses_tok_table: bool,
) -> tuple[int, int]:
    """Return ``(live_peak_bytes, unmerged_bytes)`` SMEM estimates for ``make_mla_prefill_fwd_prim_func``."""
    fixed = (block_q * nope_dim + block_q * pe_dim + block_q * block_n) * elem_bytes + 2 * 1024
    if uses_tok_table:
        tok_slots = max(256, ((block_n + 255) // 256) * 256)
        fixed += 3 * tok_slots * 4
    stage_one = (block_n * nope_dim + block_n * pe_dim) * elem_bytes
    live_peak = fixed + num_stages * stage_one
    unmerged = fixed + (num_stages + (1 if num_stages >= 2 else 0)) * stage_one
    return live_peak, unmerged


def _select_prefill_mla_params(
    *,
    page_size: int,
    nope_dim: int,
    pe_dim: int,
    dtype,
    num_pages: int,
    cache_dim: int,
) -> tuple[int, int, int, int]:
    """Choose ``(block_q, block_n, num_stages, threads)`` for Q-blocked FlashMLA prefill within SMEM limits."""
    _ = num_pages, cache_dim
    elem_bytes = int(jnp.dtype(dtype).itemsize)

    if nope_dim >= 384:
        bn_candidates = (32,)
    elif page_size >= 64 and (page_size % 64) == 0:
        bn_candidates = (64, 32)
    elif page_size >= 32 and (page_size % 32) == 0:
        bn_candidates = (32, 16)
    elif page_size == 16:
        bn_candidates = (16, 32)
    else:
        bn_candidates = (32, 16)

    pipeline_budget = get_gpu_smem_budget_bytes(
        hopper_blackwell=_SMEM_PIPELINE_BUDGET_BYTES,
        ampere=140 * 1024,
        small_gpu=84 * 1024,
    )
    single_budget = get_gpu_smem_budget_bytes(
        hopper_blackwell=_SMEM_SINGLE_STAGE_BUDGET_BYTES,
        ampere=152 * 1024,
        small_gpu=92 * 1024,
    )
    unmerged_budget = get_gpu_smem_budget_bytes(
        hopper_blackwell=_SMEM_UNMERGED_BUDGET_BYTES,
        ampere=156 * 1024,
        small_gpu=96 * 1024,
    )

    def _fit_stages(bq: int, bn: int) -> int:
        # Both int32 (T.copy) and int64 (unpredicated T.Parallel) paths use the
        # subpage cache view [num_pages * (page_size // bn), bn, cache_dim] and
        # support 2-stage T.Pipelined cp.async overlap whenever page_size % bn == 0.
        single_subpage = (page_size >= bn) and ((page_size % bn) == 0)
        kv_aligned = (
            ((bn * nope_dim * elem_bytes) >= 1024)
            and (((bn * nope_dim * elem_bytes) % 1024) == 0)
            and (pe_dim == 0 or (((bn * pe_dim * elem_bytes) >= 1024) and (((bn * pe_dim * elem_bytes) % 1024) == 0)))
        )
        if single_subpage and kv_aligned:
            live2, unmerged2 = _estimate_prefill_smem_bytes(
                block_q=bq,
                block_n=bn,
                nope_dim=nope_dim,
                pe_dim=pe_dim,
                elem_bytes=elem_bytes,
                num_stages=2,
                uses_tok_table=False,
            )
            if live2 <= pipeline_budget and unmerged2 <= unmerged_budget:
                return 2
        live1, _ = _estimate_prefill_smem_bytes(
            block_q=bq,
            block_n=bn,
            nope_dim=nope_dim,
            pe_dim=pe_dim,
            elem_bytes=elem_bytes,
            num_stages=1,
            uses_tok_table=not single_subpage,
        )
        if live1 <= single_budget:
            return 1
        return 0

    chosen: tuple[int, int, int] | None = None
    for bq in (64, 32):
        # Prefer 2-stage pipelining over single-stage at the same BQ.
        for bn in bn_candidates:
            if _fit_stages(bq, bn) >= 2:
                chosen = (bq, bn, 2)
                break
        if chosen is not None:
            break
        for bn in bn_candidates:
            if _fit_stages(bq, bn) >= 1:
                chosen = (bq, bn, 1)
                break
        if chosen is not None:
            break

    if chosen is None:
        block_q, block_n, num_stages = 32, bn_candidates[-1], 1
    else:
        block_q, block_n, num_stages = chosen

    d_tiles = max(1, nope_dim // 16)
    d_pow2 = d_tiles & -d_tiles
    max_mma_threads = max(32, (block_q // 16) * min(block_n // 16, d_pow2) * 32)
    desired_threads = 256 if nope_dim >= 256 else 128
    threads = min(desired_threads, max_mma_threads)
    return block_q, block_n, num_stages, threads


def _max_prefill_q_blocks(
    *,
    total_tokens: int,
    max_num_seqs: int,
    block_q: int,
    q_prefill_threshold: int,
) -> int:
    """Compute a guaranteed upper bound on active prefill Q-blocks without host sync."""
    by_seqs = (int(total_tokens) + int(block_q) - 1) // int(block_q) + int(max_num_seqs)
    if int(block_q) >= 2 * int(q_prefill_threshold) - 1:
        return max(1, min(int(total_tokens) // int(q_prefill_threshold), by_seqs))
    return max(1, min(int(total_tokens), by_seqs))


def _get_kv_write_ffi(
    *,
    total_tokens: int,
    num_pages: int,
    page_size_per_pack: int,
    kv_packing: int,
    cache_dim: int,
    max_num_seqs: int,
    pages_per_seq: int,
    nope_dim: int,
    pe_dim: int,
    nope_dim_padded: int,
    dtype,
    kv_dtype=None,
    prefill_q_threshold: int = 0,
):
    """Retrieve (compiling on first call) the in-place KV-write + metadata FFI."""
    resolved_kv_dtype = dtype if kv_dtype is None else kv_dtype
    bsearch_iters = 16 if int(max_num_seqs) <= 32768 else max(1, int(max_num_seqs).bit_length() + 1)
    use_int64_cache_idx = (int(num_pages) * int(page_size_per_pack) * int(kv_packing) * int(cache_dim)) >= (1 << 30)
    prefill_thresh = max(0, int(prefill_q_threshold))
    prim_key = (
        page_size_per_pack,
        kv_packing,
        cache_dim,
        pages_per_seq,
        nope_dim,
        pe_dim,
        nope_dim_padded,
        bsearch_iters,
        use_int64_cache_idx,
        prefill_thresh,
        str(jnp.dtype(dtype)),
        str(jnp.dtype(resolved_kv_dtype)),
    )
    call_key = (prim_key, total_tokens, num_pages)
    with _LOCK:
        cached = _KV_WRITE_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _KV_WRITE_PRIM_CACHE.get(prim_key)
        if prim is None:
            kv_write_kwargs = {
                "total_tokens": total_tokens,
                "num_pages": num_pages,
                "page_size_per_pack": page_size_per_pack,
                "kv_packing": kv_packing,
                "cache_dim": cache_dim,
                "max_num_seqs": max_num_seqs,
                "pages_per_seq": pages_per_seq,
                "nope_dim": nope_dim,
                "pe_dim": pe_dim,
                "nope_dim_padded": nope_dim_padded,
                "dtype": dtype,
                "kv_dtype": resolved_kv_dtype,
            }
            if prefill_thresh > 0:
                kv_write_kwargs["prefill_q_threshold"] = prefill_thresh
            prim = make_mla_kv_write_prim_func(**kv_write_kwargs)
            _KV_WRITE_PRIM_CACHE[prim_key] = prim
        i32_tok = jax.ShapeDtypeStruct((total_tokens,), jnp.int32)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((num_pages, page_size_per_pack, kv_packing, cache_dim), resolved_kv_dtype),
                i32_tok,
                i32_tok,
                i32_tok,
                i32_tok,
            ),
            input_output_aliases={2: 0},
            name="ejk_tilelang_mla_kv_write",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _KV_WRITE_CACHE[call_key] = ffi
        return ffi


def _get_token_meta_ffi(
    *,
    total_tokens: int,
    max_num_seqs: int,
    prefill_q_threshold: int = 0,
    threads: int = 128,
):
    """Retrieve (compiling on first call) the read-only token-metadata FFI (no KV write)."""
    bsearch_iters = 16 if int(max_num_seqs) <= 32768 else max(1, int(max_num_seqs).bit_length() + 1)
    prefill_thresh = max(0, int(prefill_q_threshold))
    meta_threads = int(threads)
    prim_key = (bsearch_iters, prefill_thresh, meta_threads)
    call_key = (prim_key, int(total_tokens))
    with _LOCK:
        cached = _TOKEN_META_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _TOKEN_META_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mla_meta_prim_func(
                total_tokens=total_tokens,
                max_num_seqs=max_num_seqs,
                prefill_q_threshold=prefill_thresh,
                threads=meta_threads,
            )
            _TOKEN_META_PRIM_CACHE[prim_key] = prim
        i32_tok = jax.ShapeDtypeStruct((total_tokens,), jnp.int32)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(i32_tok, i32_tok, i32_tok, i32_tok),
            name="ejk_tilelang_mla_token_meta",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _TOKEN_META_CACHE[call_key] = ffi
        return ffi


def _get_prefill_plan_ffi(
    *,
    total_tokens: int,
    max_num_seqs: int,
    max_q_blocks: int,
    block_q: int,
    q_prefill_threshold: int,
    threads: int = 128,
):
    """Retrieve (compiling on first call) the single-CTA Q-block prefill planner FFI."""
    prim_key = (int(block_q), int(q_prefill_threshold), int(threads))
    call_key = (prim_key, int(total_tokens), int(max_num_seqs), int(max_q_blocks))
    with _LOCK:
        cached = _PREFILL_PLAN_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _PREFILL_PLAN_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mla_prefill_plan_prim_func(
                block_q=block_q,
                q_prefill_threshold=q_prefill_threshold,
                threads=threads,
            )
            _PREFILL_PLAN_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((max_q_blocks, 4), jnp.int32),
                jax.ShapeDtypeStruct((4,), jnp.int32),
            ),
            name="ejk_tilelang_mla_prefill_plan",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _PREFILL_PLAN_CACHE[call_key] = ffi
        return ffi


def _get_prefill_fwd_ffi(
    *,
    total_tokens: int,
    num_q_heads: int,
    num_pages: int,
    page_size: int,
    cache_dim: int,
    max_num_seqs: int,
    pages_per_seq: int,
    max_q_blocks: int,
    nope_dim: int,
    pe_dim: int,
    nope_dim_padded: int,
    block_q: int,
    block_n: int,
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
    """Retrieve (compiling on first call) the Q-blocked FlashMLA prefill forward FFI."""
    swap_grid = int(max_q_blocks) > 65535
    use_int64_cache_idx = (int(num_pages) * int(page_size) * int(cache_dim)) >= (1 << 30)
    prim_key = (
        num_q_heads,
        page_size,
        cache_dim,
        pages_per_seq,
        nope_dim,
        pe_dim,
        nope_dim_padded,
        block_q,
        block_n,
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
    call_key = (prim_key, total_tokens)
    with _LOCK:
        cached = _PREFILL_FWD_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _PREFILL_FWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mla_prefill_fwd_prim_func(
                total_tokens=total_tokens,
                num_q_heads=num_q_heads,
                num_pages=num_pages,
                page_size=page_size,
                cache_dim=cache_dim,
                max_num_seqs=max_num_seqs,
                pages_per_seq=pages_per_seq,
                max_q_blocks=max_q_blocks,
                nope_dim=nope_dim,
                pe_dim=pe_dim,
                nope_dim_padded=nope_dim_padded,
                block_q=block_q,
                block_n=block_n,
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
            _PREFILL_FWD_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((total_tokens, num_q_heads, nope_dim), dtype),
            input_output_aliases={7: 0},
            name="ejk_tilelang_flash_mla_prefill_fwd",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_mla_pass_configs(dtype),
        )
        _PREFILL_FWD_CACHE[call_key] = ffi
        return ffi


def _get_flash_fwd_ffi(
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
    block_h: int,
    block_n: int,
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
    """Retrieve (compiling on first call) the Tensor-Core FlashMLA forward FFI."""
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
        block_h,
        block_n,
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
        cached = _FLASH_FWD_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _FLASH_FWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mla_flash_fwd_prim_func(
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
                block_h=block_h,
                block_n=block_n,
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
            _FLASH_FWD_PRIM_CACHE[prim_key] = prim
        part_dtype = jnp.float32 if is_splitk else dtype
        out_spec = (
            jax.ShapeDtypeStruct((total_tokens, num_q_heads, num_splits, nope_dim), part_dtype),
            jax.ShapeDtypeStruct((total_tokens, num_q_heads, num_splits), jnp.float32),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=out_spec,
            name="ejk_tilelang_flash_mla_fwd",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_mla_pass_configs(dtype),
        )
        _FLASH_FWD_CACHE[call_key] = ffi
        return ffi


def _get_splitk_reduce_ffi(
    *,
    total_tokens: int,
    num_q_heads: int,
    num_splits: int,
    nope_dim: int,
    v_scale: float,
    dtype,
):
    """Retrieve (compiling on first call) the fused Split-K LSE reduction FFI."""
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
        cached = _REDUCE_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _REDUCE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mla_splitk_reduce_prim_func(
                total_tokens=total_tokens,
                num_q_heads=num_q_heads,
                num_splits=num_splits,
                nope_dim=nope_dim,
                v_scale=v_scale,
                dtype=dtype,
            )
            _REDUCE_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((total_tokens, num_q_heads, nope_dim), dtype),
            name="ejk_tilelang_flash_mla_reduce",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_mla_pass_configs(dtype),
        )
        _REDUCE_CACHE[call_key] = ffi
        return ffi


def _get_general_fwd_ffi(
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
    block_k: int,
    softmax_scale: float,
    sliding_window: int,
    logits_soft_cap: float,
    q_scale: float,
    k_scale: float,
    v_scale: float,
    dtype,
    num_stages: int,
):
    """Retrieve (compiling on first call) the general non-aligned / float32 MLA FFI."""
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
        block_k,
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
    )
    call_key = (prim_key, total_tokens)
    with _LOCK:
        cached = _GENERAL_FWD_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _GENERAL_FWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mla_general_fwd_prim_func(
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
                block_k=block_k,
                softmax_scale=softmax_scale,
                sliding_window=sliding_window,
                logits_soft_cap=logits_soft_cap,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                dtype=dtype,
                num_stages=num_stages,
            )
            _GENERAL_FWD_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((total_tokens, num_q_heads, nope_dim), dtype),
            name="ejk_tilelang_mla_general_fwd",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _GENERAL_FWD_CACHE[call_key] = ffi
        return ffi


def _run_multi_latent_ragged_page_attention_native(
    queries_nope: jax.Array,
    queries_pe: jax.Array,
    keys_values: jax.Array,
    keys_pe: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    *,
    softmax_scale: float | None,
    sliding_window: int | None,
    logits_soft_cap: float | None,
    mask_value: float | None,
    q_scale: float | None,
    k_scale: float | None,
    v_scale: float | None,
    chunk_prefill_size: int | None,
    num_kv_pages_per_block: tuple[int, int, int] | list[int] | int | None,
    num_queries_per_block: tuple[int, int, int] | list[int] | int | None,
    vmem_limit_bytes: int | None,
    debug_mode: bool,
    write_kv_cache: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Validate inputs, update KV cache in-place, and run FlashMLA attention."""
    _ = mask_value, chunk_prefill_size, vmem_limit_bytes, debug_mode
    kv_pages_hint = _normalize_mla_block_hint(num_kv_pages_per_block, "num_kv_pages_per_block")
    _ = _normalize_mla_block_hint(num_queries_per_block, "num_queries_per_block")

    if not has_tilelang_ffi_support():
        raise EjkernelRuntimeError("tile-lang multi_latent_ragged_page_attention requires `tilelang` + `jax_tvm_ffi`.")
    if queries_nope.ndim != 3 or queries_pe.ndim != 3:
        raise EjkernelRuntimeError("queries_nope and queries_pe must be rank-3.")
    if keys_values.ndim != 2 or keys_pe.ndim != 2:
        raise EjkernelRuntimeError("keys_values and keys_pe must be rank-2.")
    if queries_nope.shape[:2] != queries_pe.shape[:2]:
        raise EjkernelRuntimeError("queries_nope and queries_pe must share token/head dimensions.")
    if queries_nope.shape[0] != keys_values.shape[0] or queries_nope.shape[0] != keys_pe.shape[0]:
        raise EjkernelRuntimeError("all token-major MLA inputs must share total_tokens.")
    if queries_nope.shape[-1] != keys_values.shape[-1] or queries_pe.shape[-1] != keys_pe.shape[-1]:
        raise EjkernelRuntimeError("MLA key update dims must match query dims.")
    if queries_nope.dtype != queries_pe.dtype or queries_nope.dtype != keys_values.dtype:
        raise EjkernelRuntimeError("tile-lang MLA requires query/update tensors to share dtype.")
    if queries_nope.dtype != keys_pe.dtype or queries_nope.dtype != kv_cache.dtype:
        raise EjkernelRuntimeError("tile-lang MLA requires cache and updates to share dtype.")
    if kv_lens.dtype != jnp.int32 or block_tables.dtype != jnp.int32 or query_start_loc.dtype != jnp.int32:
        raise EjkernelRuntimeError("tile-lang MLA requires int32 kv_lens/block_tables/query_start_loc.")
    if distribution.dtype != jnp.int32 or distribution.shape != (3,):
        raise EjkernelRuntimeError("tile-lang MLA requires int32 distribution with shape (3,).")
    if kv_cache.ndim != 4 or kv_lens.ndim != 1 or block_tables.ndim != 1 or query_start_loc.ndim != 1:
        raise EjkernelRuntimeError("tile-lang MLA expects rank-4 cache and rank-1 metadata.")

    total_tokens, num_q_heads, nope_dim = queries_nope.shape
    pe_dim = queries_pe.shape[-1]
    num_pages, page_size_per_pack, kv_packing, cache_dim = kv_cache.shape
    max_num_seqs = kv_lens.shape[0]
    if max_num_seqs <= 0 or block_tables.shape[0] % max_num_seqs != 0:
        raise EjkernelRuntimeError("block_tables length must be divisible by kv_lens length.")
    if query_start_loc.shape[0] != max_num_seqs + 1:
        raise EjkernelRuntimeError("query_start_loc must have max_num_seqs + 1 entries.")
    if kv_packing != _dtype_packing(kv_cache.dtype):
        raise EjkernelRuntimeError("kv_cache packing axis does not match dtype packing.")

    nope_dim_padded = _align_to(nope_dim, 128)
    pe_dim_padded = _align_to(pe_dim, 128)
    if cache_dim != nope_dim_padded + pe_dim_padded:
        raise EjkernelRuntimeError("kv_cache last dimension must equal padded nope_dim + padded pe_dim.")
    if sliding_window is not None and int(sliding_window) <= 0:
        raise EjkernelRuntimeError("sliding_window must be positive when provided.")
    if logits_soft_cap is not None and float(logits_soft_cap) == 0.0:
        raise EjkernelRuntimeError("logits_soft_cap must be non-zero when provided.")

    pages_per_seq = block_tables.shape[0] // max_num_seqs
    page_size = page_size_per_pack * kv_packing
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(nope_dim + pe_dim)
    window = 0 if sliding_window is None else int(sliding_window)
    soft_cap = 0.0 if logits_soft_cap is None else float(logits_soft_cap)
    q_mul = 1.0 if q_scale is None else float(q_scale)
    k_mul = 1.0 if k_scale is None else float(k_scale)
    v_mul = 1.0 if v_scale is None else float(v_scale)

    block_tables_2d = block_tables.reshape(max_num_seqs, pages_per_seq)

    use_flash_tc = (
        jnp.dtype(queries_nope.dtype) in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16))
        and nope_dim >= 16
        and (nope_dim % 16) == 0
        and (pe_dim == 0 or (pe_dim >= 16 and (pe_dim % 16) == 0))
    )
    use_hybrid_prefill = use_flash_tc and (total_tokens >= _PREFILL_Q_THRESHOLD)

    # Step 1: Lightweight in-place KV-cache write + O(log NS) ragged metadata computation,
    # or read-only metadata computation when ``write_kv_cache=False`` (caller already wrote KV).
    if write_kv_cache:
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
            prefill_q_threshold=_PREFILL_Q_THRESHOLD if use_hybrid_prefill else 0,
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
            prefill_q_threshold=_PREFILL_Q_THRESHOLD if use_hybrid_prefill else 0,
        )
        seq_idx, q_pos, token_kv_len, token_valid = meta_ffi(
            kv_lens,
            query_start_loc,
            distribution,
        )
        updated_cache = kv_cache
    # Zero-copy 3D view exposing contiguous [page_size, cache_dim] slices per physical page.
    flat_cache = updated_cache.reshape(num_pages, page_size, cache_dim)
    queries_pe_arg = queries_pe if pe_dim > 0 else queries_nope[:, :, :1]

    if use_flash_tc:
        block_h, block_n, num_stages, num_splits, threads = _select_flash_mla_params(
            total_tokens=total_tokens,
            num_q_heads=num_q_heads,
            page_size=page_size,
            pages_per_seq=pages_per_seq,
            nope_dim=nope_dim,
            pe_dim=pe_dim,
            dtype=queries_nope.dtype,
            kv_pages_hint=kv_pages_hint,
        )
        flash_ffi = _get_flash_fwd_ffi(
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
            block_h=block_h,
            block_n=block_n,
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
        single_subpage_tcopy = (page_size >= block_n) and ((page_size % block_n) == 0)
        if single_subpage_tcopy:
            cache_view = updated_cache.reshape(num_pages * (page_size // block_n), block_n, cache_dim)
        else:
            cache_view = flat_cache

        if use_hybrid_prefill:
            block_q, prefill_bn, prefill_stages, prefill_threads = _select_prefill_mla_params(
                page_size=page_size,
                nope_dim=nope_dim,
                pe_dim=pe_dim,
                dtype=queries_nope.dtype,
                num_pages=num_pages,
                cache_dim=cache_dim,
            )
            max_q_blocks = _max_prefill_q_blocks(
                total_tokens=total_tokens,
                max_num_seqs=max_num_seqs,
                block_q=block_q,
                q_prefill_threshold=_PREFILL_Q_THRESHOLD,
            )
            plan_ffi = _get_prefill_plan_ffi(
                total_tokens=total_tokens,
                max_num_seqs=max_num_seqs,
                max_q_blocks=max_q_blocks,
                block_q=block_q,
                q_prefill_threshold=_PREFILL_Q_THRESHOLD,
            )
            block_meta, plan_counts = plan_ffi(kv_lens, query_start_loc, distribution, token_valid)

        o_part, lse_part = flash_ffi(
            queries_nope,
            queries_pe_arg,
            cache_view,
            block_tables_2d,
            seq_idx,
            q_pos,
            token_kv_len,
            token_valid,
        )
        if num_splits == 1:
            out = o_part.reshape(total_tokens, num_q_heads, nope_dim)
        else:
            reduce_ffi = _get_splitk_reduce_ffi(
                total_tokens=total_tokens,
                num_q_heads=num_q_heads,
                num_splits=num_splits,
                nope_dim=nope_dim,
                v_scale=v_mul,
                dtype=queries_nope.dtype,
            )
            out = reduce_ffi(o_part, lse_part)

        if not use_hybrid_prefill:
            return out, updated_cache

        prefill_ffi = _get_prefill_fwd_ffi(
            total_tokens=total_tokens,
            num_q_heads=num_q_heads,
            num_pages=num_pages,
            page_size=page_size,
            cache_dim=cache_dim,
            max_num_seqs=max_num_seqs,
            pages_per_seq=pages_per_seq,
            max_q_blocks=max_q_blocks,
            nope_dim=nope_dim,
            pe_dim=pe_dim,
            nope_dim_padded=nope_dim_padded,
            block_q=block_q,
            block_n=prefill_bn,
            softmax_scale=scale,
            sliding_window=window,
            logits_soft_cap=soft_cap,
            q_scale=q_mul,
            k_scale=k_mul,
            v_scale=v_mul,
            dtype=queries_nope.dtype,
            num_stages=prefill_stages,
            threads=prefill_threads,
        )
        prefill_single_subpage = (page_size >= prefill_bn) and ((page_size % prefill_bn) == 0)
        if prefill_single_subpage:
            prefill_cache_view = updated_cache.reshape(num_pages * (page_size // prefill_bn), prefill_bn, cache_dim)
        else:
            prefill_cache_view = flat_cache
        out = prefill_ffi(
            queries_nope,
            queries_pe_arg,
            prefill_cache_view,
            block_tables_2d,
            kv_lens,
            block_meta,
            plan_counts,
            out,
        )
        return out, updated_cache

    # General fallback for float32 or tiny/non-16-divisible shapes.
    block_k = page_size if kv_pages_hint is None else max(1, min(pages_per_seq, int(kv_pages_hint))) * page_size
    block_k = min(block_k, 64)
    general_ffi = _get_general_fwd_ffi(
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
        block_k=block_k,
        softmax_scale=scale,
        sliding_window=window,
        logits_soft_cap=soft_cap,
        q_scale=q_mul,
        k_scale=k_mul,
        v_scale=v_mul,
        dtype=queries_nope.dtype,
        num_stages=2,
    )
    out = general_ffi(
        queries_nope,
        queries_pe,
        flat_cache,
        block_tables_2d,
        seq_idx,
        q_pos,
        token_kv_len,
        token_valid,
    )
    return out, updated_cache


__all__ = (
    "DEFAULT_MASK_VALUE",
    "_PREFILL_Q_THRESHOLD",
    "_align_to",
    "_dtype_packing",
    "_estimate_prefill_smem_bytes",
    "_get_kv_write_ffi",
    "_get_prefill_fwd_ffi",
    "_get_prefill_plan_ffi",
    "_get_splitk_reduce_ffi",
    "_get_token_meta_ffi",
    "_max_prefill_q_blocks",
    "_normalize_mla_block_hint",
    "_run_multi_latent_ragged_page_attention_native",
    "_select_block_h",
    "_select_flash_mla_params",
    "_select_prefill_mla_params",
)
