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

"""JAX glue for native TileLang DeepSeek Sparse Attention (forward + backward).

Architecture for Blackwell B300 (SM100/SM103) and Hopper (SM90):

* **Dense regime (``index_topk >= seq_len``):** skips the Lightning Indexer,
  top-k selection, and dense bias mask completely, executing optimized
  pipelined KV reconstruction plus lean FlashAttention (``bias=None``).
* **Sparse regime (``index_topk < seq_len``):**
  1. 2D-tiled Lightning Indexer with ``T.use_swizzle(10)`` and causal
     upper-triangle early-skip.
  2. Native radix-select top-k indices kernel emitting compact
     ``(B, S, K_eff)`` int32 indices and ``(B, S)`` valid counts (eliminating
     the ``(B, 1, S, S)`` float32 bias mask).
  3. True ``O(S * K)`` Tensor-Core sparse MLA (forward + ``custom_vjp``
     backward):
     - **Absorbed latent-space sparse MLA** when ``L <= 768`` and
       ``(G < 16 or L <= D_nope + D_v)``: projects ``Q_abs = Q_nope @ W_kc^T``,
       runs sparse attention directly against the shared ``(B, S, L)`` latent
       (so all ``H_Q`` query heads form full ``BH = 64`` Tensor-Core tiles and
       share an L2-resident latent even under MHA ``H_Q == H_KV``), and
       projects ``O = O_abs @ W_vc``.
     - **Decompressed sparse MLA** when ``G >= 16 and D_nope + D_v < L`` (or
       ``L > 768``) and ``max(D_nope, D_v) <= 512``: reconstructs compact
       ``(K_r, V_r)`` and runs native ``O(S * K)`` Tensor-Core sparse MLA with
       fused RoPE tails and arbitrary ``D_v != D_nope`` (zero pad/crop/pack
       kernels).
     - **Fallback** for extreme dimensions (``L > 768`` and
       ``max(D_nope, D_v) > 512``) using native ``topk_bias`` + FlashAttention.
"""

from __future__ import annotations

import math
import threading
from functools import partial

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import get_gpu_smem_budget_bytes, has_tilelang_ffi_support

from ..flash_attention._impl import flash_attention_tilelang
from ._kernel import (
    _align_dim,
    _can_swizzle,
    _dtype_str,
    _elem_bytes,
    _split_dim_2,
    _split_dim_3,
    make_absorbed_sparse_mla_bwd_prim_func,
    make_absorbed_sparse_mla_fwd_prim_func,
    make_absorbed_sparse_mla_splitk_fwd_prim_func,
    make_add_prim_func,
    make_bwd_delta_prim_func,
    make_cast_prim_func,
    make_concat_lastdim_prim_func,
    make_crop_lastdim_prim_func,
    make_dsa_indexer_prim_func,
    make_head_proj_dw_prim_func,
    make_head_proj_prim_func,
    make_matmul_prim_func,
    make_pack_shared_tail_prim_func,
    make_pad_lastdim_prim_func,
    make_reduce_shared_tail_prim_func,
    make_sparse_mla_bwd_prim_func,
    make_sparse_mla_fwd_prim_func,
    make_sparse_mla_splitk_combine_prim_func,
    make_sparse_mla_splitk_fwd_prim_func,
    make_topk_bias_prim_func,
    make_topk_indices_prim_func,
    make_zero_fill_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_SIMT_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
_INDEXER_CACHE: dict[tuple, callable] = {}
_TOPK_INDICES_CACHE: dict[tuple, callable] = {}
_MATMUL_CACHE: dict[tuple, callable] = {}
_HEAD_PROJ_CACHE: dict[tuple, callable] = {}
_HEAD_PROJ_DW_CACHE: dict[tuple, callable] = {}
_ABSORBED_FWD_CACHE: dict[tuple, callable] = {}
_ABSORBED_SPLITK_FWD_CACHE: dict[tuple, callable] = {}
_ABSORBED_BWD_CACHE: dict[tuple, callable] = {}
_DECOMP_FWD_CACHE: dict[tuple, callable] = {}
_DECOMP_SPLITK_FWD_CACHE: dict[tuple, callable] = {}
_DECOMP_BWD_CACHE: dict[tuple, callable] = {}
_SPLITK_COMBINE_CACHE: dict[tuple, callable] = {}
_DELTA_CACHE: dict[tuple, callable] = {}
_ZERO_FILL_CACHE: dict[tuple, callable] = {}
_CONCAT4_CACHE: dict[tuple, callable] = {}
_ADD_CACHE: dict[tuple, callable] = {}
_CAST_CACHE: dict[tuple, callable] = {}
_PAD4_CACHE: dict[tuple, callable] = {}
_CROP4_CACHE: dict[tuple, callable] = {}
_PACK_TAIL_CACHE: dict[tuple, callable] = {}
_REDUCE_TAIL_CACHE: dict[tuple, callable] = {}
_TOPK_BIAS_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


_DEFAULT_GEMM_BLOCK: int = 128
"""Constant fallback for direct-kernel callers (tests / low-level scripts).
The operation layer (``DeepSeekAttention`` op via ``DeepSeekAttentionConfig``)
is the single source of truth for shape-aware tile selection."""


def _prev_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (int(n).bit_length() - 1)


def _select_indexer_tiles(
    q_len: int,
    kv_len: int,
    index_heads: int,
    index_head_dim: int,
    dtype,
    *,
    gemm_block: int,
    num_stages: int | None,
) -> tuple[int, int, int, int]:
    """Select ``(block_t, block_s, num_stages, threads)`` for the 2D Lightning Indexer."""
    ts = _dtype_str(dtype)
    elem_b = _elem_bytes(ts)
    is_fp32 = elem_b == 4
    di_pad = _align_dim(index_head_dim, ts)

    if q_len <= 16:
        bt, bs = 16, 64
    elif q_len <= 32:
        bt, bs = 32, 64
    elif q_len <= 64 or gemm_block <= 64:
        bt, bs = 64, 64
    elif max(q_len, kv_len) <= 2048:
        # 2D (32 x 16) grid at S=2048 yields 272 active causal CTAs -> saturates B300's SMs.
        bt, bs = 64, 128
    else:
        bt = bs = min(int(gemm_block), 128)

    if is_fp32 and di_pad > 64:
        bt, bs = min(bt, 64), min(bs, 64)

    stages = 3 if (num_stages is None or int(num_stages) >= 3) else max(1, int(num_stages))
    if index_heads <= 1 or bt < 64:
        stages = 1
    else:
        stages = min(stages, int(index_heads))
    align_h = max(1, 256 // bt)
    hi_pad = ((int(index_heads) + align_h - 1) // align_h) * align_h if index_heads <= 128 else 0
    smem_budget = get_gpu_smem_budget_bytes(hopper_blackwell=160 * 1024, ampere=152 * 1024, small_gpu=92 * 1024)
    while stages > 1:
        smem = (stages * bt * di_pad + bs * di_pad) * elem_b + bt * hi_pad * 4
        if smem <= smem_budget:
            break
        stages -= 1

    max_warps = _prev_pow2(max(1, (bt // 16) * (bs // 16)))
    # SM90/SM100 WGMMA requires >= 64 rows per warp-group (4 warps); never assign 8 warps when bt < 128.
    desired_warps = 8 if bt >= 128 else 4
    threads = max(32, min(desired_warps, max_warps) * 32)
    return bt, bs, stages, threads


def _select_matmul_tiles(
    m: int,
    k: int,
    n: int,
    dtype,
    *,
    gemm_block: int,
    num_stages: int | None,
) -> tuple[int, int, int, int, int]:
    """Select ``(bm, bn, bk, num_stages, threads)`` for Blackwell SM100 GEMM."""
    ts = _dtype_str(dtype)
    elem_b = _elem_bytes(ts)
    is_fp32 = elem_b == 4

    if (not is_fp32) and m >= 128 and n >= 256 and k >= 64 and gemm_block >= 128:
        bm, bn, bk, desired_warps = 128, 256, 64, 8
    elif (not is_fp32) and m >= 128 and n >= 128 and k >= 64 and gemm_block >= 128:
        bm, bn, bk, desired_warps = 128, 128, 64, 4
    elif m >= 64 and n >= 64:
        cap = 64 if is_fp32 else min(int(gemm_block), 128)
        bm = bn = max(64, cap)
        bk = 64 if (not is_fp32 and k >= 64) else (32 if k >= 32 else 16)
        desired_warps = 4
    else:
        bm = 64 if m >= 64 else (32 if m >= 32 else 16)
        bn = 64 if n >= 64 else (32 if n >= 32 else 16)
        bk = 64 if (not is_fp32 and k >= 64) else (32 if k >= 32 else 16)
        desired_warps = 4

    # Prefer a BK that evenly divides K so Tensor Cores stay engaged for K % 16 == 0.
    if (k % bk) != 0:
        if (k % 32) == 0 and k >= 32:
            bk = 32
        elif (k % 16) == 0 and k >= 16:
            bk = 16

    stages = 3 if (num_stages is None or int(num_stages) >= 3) else max(1, int(num_stages))
    smem_budget = get_gpu_smem_budget_bytes(hopper_blackwell=160 * 1024, ampere=152 * 1024, small_gpu=92 * 1024)
    while stages > 1:
        smem = stages * (bm * bk + bk * bn) * elem_b
        if smem <= smem_budget:
            break
        stages -= 1

    max_warps = _prev_pow2(max(1, (bm // 16) * (bn // 16)))
    threads = max(32, min(desired_warps, max_warps) * 32)
    return bm, bn, bk, stages, threads


def _select_head_proj_tiles(
    m_tot: int,
    k_dim: int,
    n_out: int,
    dtype,
    *,
    num_stages: int | None,
) -> tuple[int, int, int, int, int]:
    """Select ``(bm, bn, bk, num_stages, threads)`` for batched per-KV-head projections."""
    ts = _dtype_str(dtype)
    elem_b = _elem_bytes(ts)
    is_fp32 = elem_b == 4

    if (not is_fp32) and m_tot >= 128 and n_out >= 128:
        bm, bn, desired_warps = 128, 128, 8
    elif m_tot >= 64 and n_out >= 128 and (not is_fp32):
        bm, bn, desired_warps = 64, 128, 4
    else:
        bm = 64 if m_tot >= 64 else (32 if m_tot >= 32 else 16)
        bn = 64 if n_out >= 64 else (32 if n_out >= 32 else 16)
        desired_warps = 4

    bk = 64 if (not is_fp32 and k_dim >= 64) else (32 if k_dim >= 32 else 16)
    stages = 3 if (num_stages is None or int(num_stages) >= 3) else max(1, int(num_stages))
    smem_budget = get_gpu_smem_budget_bytes(hopper_blackwell=128 * 1024, ampere=128 * 1024, small_gpu=92 * 1024)
    while stages > 1:
        smem = stages * (bm * bk + bk * bn) * elem_b
        if smem <= smem_budget:
            break
        stages -= 1

    max_warps = _prev_pow2(max(1, (bm // 16) * (bn // 16)))
    threads = max(32, min(desired_warps, max_warps) * 32)
    return bm, bn, bk, stages, threads


def _select_absorbed_fwd_params(
    num_q_heads: int,
    latent_dim: int,
    k_eff: int,
    rope_mode: int,
    rope_dim: int,
    dtype,
    *,
    block_k: int | None,
) -> tuple[int, int, int]:
    """Select ``(block_h, block_k, threads)`` for Absorbed Sparse MLA Forward."""
    ts = _dtype_str(dtype)
    elem_b = _elem_bytes(ts)
    is_fp32 = elem_b == 4
    l_pad, n_slices, l0, l1, l2 = _split_dim_3(latent_dim, ts)
    dr_pad = _align_dim(rope_dim, ts) if rope_mode != 0 else 0

    if num_q_heads >= 64 and not (is_fp32 and latent_dim > 256):
        bh = 64
    elif num_q_heads >= 32:
        bh = 32
    else:
        bh = 16

    prefer_bk64 = (block_k is None or int(block_k) >= 64) and k_eff > 32 and (not is_fp32) and latent_dim <= 512
    bk = 64 if prefer_bk64 else 32

    def _smem(h_t: int, k_t: int) -> int:
        return ((h_t + k_t) * (l_pad + dr_pad) + h_t * k_t) * elem_b + 2 * max(256, k_t) * 4

    smem_budget = get_gpu_smem_budget_bytes(hopper_blackwell=192 * 1024, ampere=152 * 1024, small_gpu=92 * 1024)
    if _smem(bh, bk) > smem_budget and bk > 32:
        bk = 32
    while _smem(bh, bk) > smem_budget and bh > 16:
        bh //= 2

    l_min = min(l0, l1) if n_slices == 2 else (min(l0, l1, l2) if n_slices == 3 else l0)
    # Cap warps to bh // 16 so FullRow (n_warp == 1) keeps intra-warp online
    # softmax reductions and S_frag/O_acc row layouts aligned for BH=16/32/64.
    max_warps = _prev_pow2(min(max(1, bh // 16), (bh // 16) * (bk // 16), (bh // 16) * (l_min // 16)))
    desired_warps = 8 if bh >= 128 else min(4, max(1, bh // 16))
    threads = max(32, min(desired_warps, max_warps) * 32)
    return bh, bk, threads


def _select_absorbed_bwd_params(
    num_q_heads: int,
    latent_dim: int,
    rope_mode: int,
    rope_dim: int,
    dtype,
) -> tuple[int, int, int]:
    """Select ``(block_h, block_k, threads)`` for Absorbed Sparse MLA Backward."""
    ts = _dtype_str(dtype)
    elem_b = _elem_bytes(ts)
    is_fp32 = elem_b == 4
    l_pad, n_slices, l0, l1, l2 = _split_dim_3(latent_dim, ts)
    dr_pad = _align_dim(rope_dim, ts) if rope_mode != 0 else 0

    if latent_dim <= 256 and (not is_fp32) and num_q_heads >= 64:
        bh = 64
    elif num_q_heads >= 32 and not (is_fp32 and latent_dim > 256):
        bh = 32
    else:
        bh = 16
    bk = 32

    def _smem(h_t: int, k_t: int) -> int:
        stage_cols = max(l0, dr_pad)
        return (
            ((2 * h_t + k_t) * l_pad + (h_t + k_t) * dr_pad + 2 * h_t * k_t) * elem_b
            + k_t * stage_cols * 4
            + 2 * 1024
            + (h_t * dr_pad * 4 if rope_mode == 2 else 0)
        )

    smem_budget = get_gpu_smem_budget_bytes(hopper_blackwell=192 * 1024, ampere=152 * 1024, small_gpu=92 * 1024)
    while _smem(bh, bk) > smem_budget and bh > 16:
        bh //= 2

    l_min = min(l0, l1) if n_slices == 2 else (min(l0, l1, l2) if n_slices == 3 else l0)
    warp_caps = [
        (bh // 16) * (bk // 16),
        (bh // 16) * (l_min // 16),
        (bk // 16) * (l_min // 16),
    ]
    if rope_mode != 0:
        warp_caps.append((bh // 16) * (dr_pad // 16))
        warp_caps.append((bk // 16) * (dr_pad // 16))
    max_warps = _prev_pow2(min(warp_caps))
    desired_warps = 8 if bh >= 128 else 4
    threads = max(32, min(desired_warps, max_warps) * 32)
    return bh, bk, threads


def _select_decompressed_fwd_params(
    g_ratio: int,
    qk_nope_dim: int,
    v_head_dim: int,
    k_eff: int,
    rope_mode: int,
    rope_dim: int,
    dtype,
    *,
    block_k: int | None,
) -> tuple[int, int, int]:
    """Select ``(block_h, block_k, threads)`` for Decompressed Sparse MLA Forward."""
    ts = _dtype_str(dtype)
    elem_b = _elem_bytes(ts)
    is_fp32 = elem_b == 4
    dn_pad, _n_dn, _dn0, _dn1 = _split_dim_2(qk_nope_dim, ts)
    dv_pad, n_dv, dv0, dv1 = _split_dim_2(v_head_dim, ts)
    dr_pad = _align_dim(rope_dim, ts) if rope_mode != 0 else 0

    if g_ratio >= 64 and not is_fp32:
        bh = 64
    elif g_ratio >= 32:
        bh = 32
    else:
        bh = 16

    prefer_bk64 = (block_k is None or int(block_k) >= 64) and k_eff > 32 and (not is_fp32)
    bk = 64 if prefer_bk64 else 32

    def _smem(h_t: int, k_t: int) -> int:
        return ((h_t + k_t) * (dn_pad + dr_pad) + k_t * dv_pad + h_t * k_t) * elem_b + 2 * max(256, k_t) * 4

    if _smem(bh, bk) > 192 * 1024 and bk > 32:
        bk = 32
    while _smem(bh, bk) > 192 * 1024 and bh > 16:
        bh //= 2

    dv_min = min(dv0, dv1) if n_dv == 2 else dv0
    max_warps = _prev_pow2(min(max(1, bh // 16), (bh // 16) * (bk // 16), (bh // 16) * (dv_min // 16)))
    desired_warps = 8 if bh >= 128 else min(4, max(1, bh // 16))
    threads = max(32, min(desired_warps, max_warps) * 32)
    return bh, bk, threads


def _select_decompressed_bwd_params(
    g_ratio: int,
    qk_nope_dim: int,
    v_head_dim: int,
    rope_mode: int,
    rope_dim: int,
    dtype,
) -> tuple[int, int, int]:
    """Select ``(block_h, block_k, threads)`` for Decompressed Sparse MLA Backward."""
    ts = _dtype_str(dtype)
    elem_b = _elem_bytes(ts)
    is_fp32 = elem_b == 4
    dn_pad, n_dn, dn0, dn1 = _split_dim_2(qk_nope_dim, ts)
    dv_pad, n_dv, dv0, dv1 = _split_dim_2(v_head_dim, ts)
    dr_pad = _align_dim(rope_dim, ts) if rope_mode != 0 else 0

    if g_ratio >= 64 and not is_fp32:
        bh = 64
    elif g_ratio >= 32:
        bh = 32
    else:
        bh = 16
    bk = 32

    def _smem(h_t: int, k_t: int) -> int:
        stage_cols = max(dn0, dv0, dr_pad)
        return (
            ((h_t + k_t) * (dn_pad + dv_pad + dr_pad) + 2 * h_t * k_t) * elem_b
            + k_t * stage_cols * 4
            + 2 * 1024
            + (h_t * dr_pad * 4 if rope_mode == 2 else 0)
        )

    while _smem(bh, bk) > 192 * 1024 and bh > 16:
        bh //= 2

    dn_min = min(dn0, dn1) if n_dn == 2 else dn0
    dv_min = min(dv0, dv1) if n_dv == 2 else dv0
    warp_caps = [
        (bh // 16) * (bk // 16),
        (bh // 16) * (dn_min // 16),
        (bk // 16) * (dn_min // 16),
        (bk // 16) * (dv_min // 16),
    ]
    if rope_mode != 0:
        warp_caps.append((bh // 16) * (dr_pad // 16))
        warp_caps.append((bk // 16) * (dr_pad // 16))
    max_warps = _prev_pow2(min(warp_caps))
    desired_warps = 8 if bh >= 128 else 4
    threads = max(32, min(desired_warps, max_warps) * 32)
    return bh, bk, threads


def _select_splitk_schedule(
    batch: int,
    q_len: int,
    num_kv_heads: int,
    heads_per_group: int,
    k_eff: int,
    bh_default: int,
    bk_default: int,
    dim_min_slice: int,
    *,
    is_fp32: bool,
) -> tuple[int, int, int, int]:
    """Choose ``(num_splits, bh, bk, threads)`` for Blackwell Split-K small-Q decode.

    Targets ``512`` active CTAs across Blackwell B300's 148 SMs whenever
    ``q_len <= 64`` (or base CTA count ``< 148``) and ``k_eff >= 128``.
    Returns ``num_splits = 1`` when the workload already saturates the GPU.
    """
    bh = int(bh_default)
    bk = int(bk_default)
    g_tiles_def = (int(heads_per_group) + bh - 1) // bh
    base_ctas_def = int(batch) * int(q_len) * int(num_kv_heads) * g_tiles_def

    if int(k_eff) < 128 or (int(q_len) > 64 and base_ctas_def >= 148) or base_ctas_def >= 512:
        max_warps = _prev_pow2(min(max(1, bh // 16), (bh // 16) * (bk // 16), (bh // 16) * (int(dim_min_slice) // 16)))
        return 1, bh, bk, max(32, min(4, max_warps) * 32)

    # For ultra-low-Q decode (B * Q <= 4), halve BH=64 -> 32 to 2x head-group CTAs
    # with 2 warps (64 threads) so FullRow (n_warp == 1) keeps S_frag/O_acc aligned.
    if (int(batch) * int(q_len) <= 4) and (not is_fp32) and bh >= 64 and int(heads_per_group) >= 64:
        bh = 32

    g_tiles = (int(heads_per_group) + bh - 1) // bh
    base_ctas = int(batch) * int(q_len) * int(num_kv_heads) * g_tiles

    # Drop BK=64 -> 32 when 64-token blocks don't provide enough splits to saturate 256+ CTAs.
    blocks_bk = (int(k_eff) + bk - 1) // bk
    if bk > 32 and (base_ctas * blocks_bk < 256 or (int(batch) * int(q_len) <= 4 and int(k_eff) <= 2048)):
        bk = 32
        blocks_bk = (int(k_eff) + bk - 1) // bk

    target_ctas = 512
    desired_splits = (target_ctas + base_ctas - 1) // base_ctas
    num_splits = min(64, blocks_bk, max(2, desired_splits))
    if num_splits < 2:
        num_splits = 1

    max_warps = _prev_pow2(min(max(1, bh // 16), (bh // 16) * (bk // 16), (bh // 16) * (int(dim_min_slice) // 16)))
    desired_warps = 8 if bh >= 128 else min(4, max(1, bh // 16))
    threads = max(32, min(desired_warps, max_warps) * 32)
    return num_splits, bh, bk, threads


def _get_indexer_ffi(
    B,
    Q,
    KV,
    HI,
    DI,
    index_scale,
    causal,
    dtype,
    iw_dtype,
    *,
    gemm_block: int,
    num_stages: int | None = None,
    write_future_neg_inf: bool = False,
):
    bt, bs, stages, threads = _select_indexer_tiles(Q, KV, HI, DI, dtype, gemm_block=gemm_block, num_stages=num_stages)
    key = (
        B,
        Q,
        KV,
        HI,
        DI,
        bt,
        bs,
        stages,
        threads,
        round(float(index_scale), 8),
        bool(causal),
        bool(write_future_neg_inf),
        str(jnp.dtype(dtype)),
        str(jnp.dtype(iw_dtype)),
    )
    with _LOCK:
        cached = _INDEXER_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_dsa_indexer_prim_func(
            batch=B,
            seq_len=Q,
            kv_len=KV,
            index_heads=HI,
            index_head_dim=DI,
            block_t=bt,
            block_s=bs,
            index_scale=float(index_scale),
            causal=bool(causal),
            dtype=dtype,
            iw_dtype=iw_dtype,
            threads=threads,
            num_stages=stages,
            write_future_neg_inf=bool(write_future_neg_inf),
        )
        ts = _dtype_str(dtype)
        di_pad = _align_dim(DI, ts)
        use_indexer_tma = (
            (DI == di_pad)
            and ((Q % bt) == 0)
            and ((KV % bs) == 0)
            and (bt >= 64)
            and _can_swizzle(bt, di_pad, ts)
            and _can_swizzle(bs, di_pad, ts)
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((B, Q, KV), jnp.float32),
            pass_configs=None if use_indexer_tma else _SIMT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _INDEXER_CACHE[key] = ffi
        return ffi


def _get_topk_indices_ffi(B, Q, KV, index_topk, causal):
    ktop = max(0, min(int(index_topk), KV))
    k_eff = 1 if ktop == 0 else min(ktop + 1, KV)
    key = (B, Q, KV, ktop, k_eff, bool(causal))
    with _LOCK:
        cached = _TOPK_INDICES_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_topk_indices_prim_func(
            batch=B,
            seq_len=Q,
            kv_len=KV,
            index_topk=ktop,
            causal=bool(causal),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, Q, k_eff), jnp.int32),
                jax.ShapeDtypeStruct((B, Q), jnp.int32),
            ),
            pass_configs=_SIMT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _TOPK_INDICES_CACHE[key] = ffi
        return ffi


def _get_matmul_ffi(
    M,
    K,
    N,
    dtype,
    out_dtype,
    *,
    gemm_block: int,
    num_stages: int | None = None,
    transpose_a: bool = False,
    transpose_b: bool = False,
):
    """Native ``(M, K) @ (K, N) -> (M, N)`` GEMM FFI."""
    bm, bn, bk, stages, threads = _select_matmul_tiles(M, K, N, dtype, gemm_block=gemm_block, num_stages=num_stages)
    key = (
        M,
        K,
        N,
        bm,
        bn,
        bk,
        stages,
        threads,
        bool(transpose_a),
        bool(transpose_b),
        str(jnp.dtype(dtype)),
        str(jnp.dtype(out_dtype)),
    )
    with _LOCK:
        cached = _MATMUL_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_matmul_prim_func(
            m=M,
            k=K,
            n=N,
            block_m=bm,
            block_n=bn,
            block_k=bk,
            dtype=dtype,
            out_dtype=out_dtype,
            threads=threads,
            num_stages=stages,
            transpose_a=bool(transpose_a),
            transpose_b=bool(transpose_b),
        )
        ts = _dtype_str(dtype)
        eb = _elem_bytes(ts)
        ta = bool(transpose_a)
        tb = bool(transpose_b)
        a_shape = (K, M) if ta else (M, K)
        b_shape = (N, K) if tb else (K, N)
        a_sh_shape = (bk, bm) if ta else (bm, bk)
        b_sh_shape = (bn, bk) if tb else (bk, bn)
        k_tiles = K // bk if (K % bk) == 0 else 0
        eff_stages = max(1, min(int(stages), k_tiles)) if k_tiles > 0 else 1
        use_tma_pipe = (
            (k_tiles >= 2)
            and (eff_stages >= 2)
            and (int(threads) >= 128)
            and _can_swizzle(a_sh_shape[0], a_sh_shape[1], ts)
            and _can_swizzle(b_sh_shape[0], b_sh_shape[1], ts)
            and ((a_shape[1] * eb) % 16 == 0)
            and ((b_shape[1] * eb) % 16 == 0)
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((M, N), out_dtype),
            pass_configs=None if use_tma_pipe else _SIMT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _MATMUL_CACHE[key] = ffi
        return ffi


def _get_head_proj_ffi(
    bs_total: int,
    num_q_heads: int,
    num_kv_heads: int,
    in_dim: int,
    in_stride: int,
    out_dim: int,
    transpose_w: bool,
    dtype,
    out_dtype,
    *,
    num_stages: int | None = None,
):
    m_tot = bs_total * (num_q_heads // num_kv_heads)
    bm, bn, bk, stages, threads = _select_head_proj_tiles(m_tot, in_dim, out_dim, dtype, num_stages=num_stages)
    key = (
        bs_total,
        num_q_heads,
        num_kv_heads,
        in_dim,
        in_stride,
        out_dim,
        bool(transpose_w),
        bm,
        bn,
        bk,
        stages,
        threads,
        str(jnp.dtype(dtype)),
        str(jnp.dtype(out_dtype)),
    )
    with _LOCK:
        cached = _HEAD_PROJ_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_head_proj_prim_func(
            bs_total=bs_total,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            in_dim=in_dim,
            in_stride=in_stride,
            out_dim=out_dim,
            transpose_w=bool(transpose_w),
            block_m=bm,
            block_n=bn,
            block_k=bk,
            dtype=dtype,
            out_dtype=out_dtype,
            threads=threads,
            num_stages=stages,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((bs_total, num_q_heads, out_dim), out_dtype),
            pass_configs=_SIMT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _HEAD_PROJ_CACHE[key] = ffi
        return ffi


def _get_head_proj_dw_ffi(
    bs_total: int,
    num_q_heads: int,
    num_kv_heads: int,
    dim_a: int,
    dim_b: int,
    dim_b_stride: int,
    dtype,
    out_dtype,
    *,
    num_stages: int | None = None,
):
    m_tot = bs_total * (num_q_heads // num_kv_heads)
    bm, bn, bk, stages, threads = _select_head_proj_tiles(dim_a, m_tot, dim_b, dtype, num_stages=num_stages)
    key = (
        bs_total,
        num_q_heads,
        num_kv_heads,
        dim_a,
        dim_b,
        dim_b_stride,
        bm,
        bn,
        bk,
        stages,
        threads,
        str(jnp.dtype(dtype)),
        str(jnp.dtype(out_dtype)),
    )
    with _LOCK:
        cached = _HEAD_PROJ_DW_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_head_proj_dw_prim_func(
            bs_total=bs_total,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            dim_a=dim_a,
            dim_b=dim_b,
            dim_b_stride=dim_b_stride,
            block_m=bm,
            block_n=bn,
            block_k=bk,
            dtype=dtype,
            out_dtype=out_dtype,
            threads=threads,
            num_stages=stages,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((dim_a, num_kv_heads, dim_b), out_dtype),
            pass_configs=_SIMT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _HEAD_PROJ_DW_CACHE[key] = ffi
        return ffi


def _get_absorbed_fwd_ffi(
    B: int,
    Q: int,
    KV: int,
    HQ: int,
    L: int,
    k_eff: int,
    rope_mode: int,
    rope_dim: int,
    q_pe_offset: int,
    q_pe_heads: int,
    q_pe_stride: int,
    softmax_scale: float,
    causal: bool,
    dtype,
    *,
    block_k: int | None,
):
    bh, bk, threads = _select_absorbed_fwd_params(HQ, L, k_eff, rope_mode, rope_dim, dtype, block_k=block_k)
    key = (
        B,
        Q,
        KV,
        HQ,
        L,
        k_eff,
        rope_mode,
        rope_dim,
        q_pe_offset,
        q_pe_heads,
        q_pe_stride,
        round(float(softmax_scale), 10),
        bool(causal),
        bh,
        bk,
        threads,
        str(jnp.dtype(dtype)),
    )
    with _LOCK:
        cached = _ABSORBED_FWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_absorbed_sparse_mla_fwd_prim_func(
            batch=B,
            seq_len=Q,
            kv_len=KV,
            num_q_heads=HQ,
            latent_dim=L,
            k_eff=k_eff,
            rope_mode=rope_mode,
            rope_dim=rope_dim,
            q_pe_offset=q_pe_offset,
            q_pe_heads=q_pe_heads,
            q_pe_stride=q_pe_stride,
            softmax_scale=float(softmax_scale),
            causal=bool(causal),
            dtype=dtype,
            block_h=bh,
            block_k=bk,
            threads=threads,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, Q, HQ, L), dtype),
                jax.ShapeDtypeStruct((B, Q, HQ), jnp.float32),
            ),
            pass_configs=_SIMT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _ABSORBED_FWD_CACHE[key] = ffi
        return ffi


def _get_absorbed_splitk_fwd_ffi(
    B: int,
    Q: int,
    KV: int,
    HQ: int,
    L: int,
    k_eff: int,
    rope_mode: int,
    rope_dim: int,
    q_pe_offset: int,
    q_pe_heads: int,
    q_pe_stride: int,
    softmax_scale: float,
    dtype,
    *,
    block_h: int,
    block_k: int,
    num_splits: int,
    threads: int,
):
    key = (
        B,
        Q,
        KV,
        HQ,
        L,
        k_eff,
        rope_mode,
        rope_dim,
        q_pe_offset,
        q_pe_heads,
        q_pe_stride,
        round(float(softmax_scale), 10),
        int(block_h),
        int(block_k),
        int(num_splits),
        int(threads),
        str(jnp.dtype(dtype)),
    )
    with _LOCK:
        cached = _ABSORBED_SPLITK_FWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_absorbed_sparse_mla_splitk_fwd_prim_func(
            batch=B,
            seq_len=Q,
            kv_len=KV,
            num_q_heads=HQ,
            latent_dim=L,
            k_eff=k_eff,
            rope_mode=rope_mode,
            rope_dim=rope_dim,
            q_pe_offset=q_pe_offset,
            q_pe_heads=q_pe_heads,
            q_pe_stride=q_pe_stride,
            softmax_scale=float(softmax_scale),
            dtype=dtype,
            block_h=int(block_h),
            block_k=int(block_k),
            num_splits=int(num_splits),
            threads=int(threads),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, Q, HQ, int(num_splits), L), jnp.float32),
                jax.ShapeDtypeStruct((B, Q, HQ, int(num_splits)), jnp.float32),
                jax.ShapeDtypeStruct((B, Q, HQ, int(num_splits)), jnp.float32),
            ),
            pass_configs=_SIMT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _ABSORBED_SPLITK_FWD_CACHE[key] = ffi
        return ffi


def _get_splitk_combine_ffi(
    B: int,
    Q: int,
    HQ: int,
    num_splits: int,
    out_dim: int,
    dtype,
):
    key = (B, Q, HQ, int(num_splits), int(out_dim), str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _SPLITK_COMBINE_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_sparse_mla_splitk_combine_prim_func(
            batch=B,
            seq_len=Q,
            num_q_heads=HQ,
            num_splits=int(num_splits),
            out_dim=int(out_dim),
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, Q, HQ, int(out_dim)), dtype),
                jax.ShapeDtypeStruct((B, Q, HQ), jnp.float32),
            ),
            pass_configs=_SIMT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SPLITK_COMBINE_CACHE[key] = ffi
        return ffi


def _get_absorbed_bwd_ffi(
    B: int,
    Q: int,
    KV: int,
    HQ: int,
    L: int,
    k_eff: int,
    rope_mode: int,
    rope_dim: int,
    q_pe_offset: int,
    q_pe_heads: int,
    q_pe_stride: int,
    softmax_scale: float,
    causal: bool,
    dtype,
):
    bh, bk, threads = _select_absorbed_bwd_params(HQ, L, rope_mode, rope_dim, dtype)
    key = (
        B,
        Q,
        KV,
        HQ,
        L,
        k_eff,
        rope_mode,
        rope_dim,
        q_pe_offset,
        q_pe_heads,
        q_pe_stride,
        round(float(softmax_scale), 10),
        bool(causal),
        bh,
        bk,
        threads,
        str(jnp.dtype(dtype)),
    )
    with _LOCK:
        cached = _ABSORBED_BWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_absorbed_sparse_mla_bwd_prim_func(
            batch=B,
            seq_len=Q,
            kv_len=KV,
            num_q_heads=HQ,
            latent_dim=L,
            k_eff=k_eff,
            rope_mode=rope_mode,
            rope_dim=rope_dim,
            q_pe_offset=q_pe_offset,
            q_pe_heads=q_pe_heads,
            q_pe_stride=q_pe_stride,
            softmax_scale=float(softmax_scale),
            causal=bool(causal),
            dtype=dtype,
            block_h=bh,
            block_k=bk,
            threads=threads,
        )
        dqpe_shape = (B, Q, HQ, rope_dim) if rope_mode == 1 else (1, 1, 1, 1)
        dbk_shape = (B, KV, rope_dim) if rope_mode != 0 else (1, 1, 1)
        dbq_shape = (B, Q, rope_dim) if rope_mode == 2 else (1, 1, 1)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, Q, HQ, L), dtype),
                jax.ShapeDtypeStruct((B, KV, L), jnp.float32),
                jax.ShapeDtypeStruct(dqpe_shape, dtype),
                jax.ShapeDtypeStruct(dbk_shape, jnp.float32),
                jax.ShapeDtypeStruct(dbq_shape, jnp.float32),
            ),
            input_output_aliases={9: 1, 10: 3, 11: 4},
            pass_configs=_SIMT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _ABSORBED_BWD_CACHE[key] = ffi
        return ffi


def _get_decompressed_fwd_ffi(
    B: int,
    Q: int,
    KV: int,
    HQ: int,
    HKV: int,
    DN: int,
    DV: int,
    k_eff: int,
    rope_mode: int,
    rope_dim: int,
    softmax_scale: float,
    causal: bool,
    dtype,
    *,
    block_k: int | None,
):
    G = HQ // HKV
    bh, bk, threads = _select_decompressed_fwd_params(G, DN, DV, k_eff, rope_mode, rope_dim, dtype, block_k=block_k)
    key = (
        B,
        Q,
        KV,
        HQ,
        HKV,
        DN,
        DV,
        k_eff,
        rope_mode,
        rope_dim,
        round(float(softmax_scale), 10),
        bool(causal),
        bh,
        bk,
        threads,
        str(jnp.dtype(dtype)),
    )
    with _LOCK:
        cached = _DECOMP_FWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_sparse_mla_fwd_prim_func(
            batch=B,
            seq_len=Q,
            kv_len=KV,
            num_q_heads=HQ,
            num_kv_heads=HKV,
            qk_nope_dim=DN,
            v_head_dim=DV,
            k_eff=k_eff,
            rope_mode=rope_mode,
            rope_dim=rope_dim,
            softmax_scale=float(softmax_scale),
            causal=bool(causal),
            dtype=dtype,
            block_h=bh,
            block_k=bk,
            threads=threads,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, Q, HQ, DV), dtype),
                jax.ShapeDtypeStruct((B, Q, HQ), jnp.float32),
            ),
            pass_configs=_SIMT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _DECOMP_FWD_CACHE[key] = ffi
        return ffi


def _get_decompressed_splitk_fwd_ffi(
    B: int,
    Q: int,
    KV: int,
    HQ: int,
    HKV: int,
    DN: int,
    DV: int,
    k_eff: int,
    rope_mode: int,
    rope_dim: int,
    softmax_scale: float,
    dtype,
    *,
    block_h: int,
    block_k: int,
    num_splits: int,
    threads: int,
):
    key = (
        B,
        Q,
        KV,
        HQ,
        HKV,
        DN,
        DV,
        k_eff,
        rope_mode,
        rope_dim,
        round(float(softmax_scale), 10),
        int(block_h),
        int(block_k),
        int(num_splits),
        int(threads),
        str(jnp.dtype(dtype)),
    )
    with _LOCK:
        cached = _DECOMP_SPLITK_FWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_sparse_mla_splitk_fwd_prim_func(
            batch=B,
            seq_len=Q,
            kv_len=KV,
            num_q_heads=HQ,
            num_kv_heads=HKV,
            qk_nope_dim=DN,
            v_head_dim=DV,
            k_eff=k_eff,
            rope_mode=rope_mode,
            rope_dim=rope_dim,
            softmax_scale=float(softmax_scale),
            dtype=dtype,
            block_h=int(block_h),
            block_k=int(block_k),
            num_splits=int(num_splits),
            threads=int(threads),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, Q, HQ, int(num_splits), DV), jnp.float32),
                jax.ShapeDtypeStruct((B, Q, HQ, int(num_splits)), jnp.float32),
                jax.ShapeDtypeStruct((B, Q, HQ, int(num_splits)), jnp.float32),
            ),
            pass_configs=_SIMT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _DECOMP_SPLITK_FWD_CACHE[key] = ffi
        return ffi


def _get_decompressed_bwd_ffi(
    B: int,
    Q: int,
    KV: int,
    HQ: int,
    HKV: int,
    DN: int,
    DV: int,
    k_eff: int,
    rope_mode: int,
    rope_dim: int,
    softmax_scale: float,
    causal: bool,
    dtype,
):
    G = HQ // HKV
    bh, bk, threads = _select_decompressed_bwd_params(G, DN, DV, rope_mode, rope_dim, dtype)
    key = (
        B,
        Q,
        KV,
        HQ,
        HKV,
        DN,
        DV,
        k_eff,
        rope_mode,
        rope_dim,
        round(float(softmax_scale), 10),
        bool(causal),
        bh,
        bk,
        threads,
        str(jnp.dtype(dtype)),
    )
    with _LOCK:
        cached = _DECOMP_BWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_sparse_mla_bwd_prim_func(
            batch=B,
            seq_len=Q,
            kv_len=KV,
            num_q_heads=HQ,
            num_kv_heads=HKV,
            qk_nope_dim=DN,
            v_head_dim=DV,
            k_eff=k_eff,
            rope_mode=rope_mode,
            rope_dim=rope_dim,
            softmax_scale=float(softmax_scale),
            causal=bool(causal),
            dtype=dtype,
            block_h=bh,
            block_k=bk,
            threads=threads,
        )
        dq_dim = (DN + rope_dim) if rope_mode == 1 else DN
        dbk_shape = (B, KV, rope_dim) if rope_mode != 0 else (1, 1, 1)
        dbq_shape = (B, Q, rope_dim) if rope_mode == 2 else (1, 1, 1)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, Q, HQ, dq_dim), dtype),
                jax.ShapeDtypeStruct((B, KV, HKV, DN), jnp.float32),
                jax.ShapeDtypeStruct((B, KV, HKV, DV), jnp.float32),
                jax.ShapeDtypeStruct(dbk_shape, jnp.float32),
                jax.ShapeDtypeStruct(dbq_shape, jnp.float32),
            ),
            input_output_aliases={10: 1, 11: 2, 12: 3, 13: 4},
            pass_configs=_SIMT_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _DECOMP_BWD_CACHE[key] = ffi
        return ffi


def _get_delta_ffi(B: int, S: int, H: int, D: int, dtype):
    key = (B, S, H, D, str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _DELTA_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_bwd_delta_prim_func(batch=B, seq_len=S, num_heads=H, head_dim=D, dtype=dtype)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((B, S, H), jnp.float32),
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
        prim = make_zero_fill_prim_func(n_elems=int(n_elems), anchor_dtype=anchor_dtype)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((int(n_elems),), jnp.float32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _ZERO_FILL_CACHE[key] = ffi
        return ffi


def _get_concat4_ffi(B: int, S: int, H: int, dim_a: int, dim_b: int, dtype):
    key = (B, S, H, dim_a, dim_b, str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _CONCAT4_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_concat_lastdim_prim_func(
            batch=B,
            seq_len=S,
            heads=H,
            dim_a=dim_a,
            dim_b=dim_b,
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((B, S, H, dim_a + dim_b), dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CONCAT4_CACHE[key] = ffi
        return ffi


def _get_add_ffi(M, N, dtype, *, gemm_block: int):
    """Native elementwise add FFI."""
    bm = bn = int(gemm_block)
    key = (M, N, bm, bn, str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _ADD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_add_prim_func(
            m=M,
            n=N,
            dtype=dtype,
            block_m=bm,
            block_n=bn,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((M, N), dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _ADD_CACHE[key] = ffi
        return ffi


def _get_cast_ffi(M, N, in_dtype, out_dtype, *, gemm_block: int):
    """Native 2D dtype cast FFI."""
    bm = bn = int(gemm_block)
    key = (M, N, bm, bn, str(jnp.dtype(in_dtype)), str(jnp.dtype(out_dtype)))
    with _LOCK:
        cached = _CAST_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_cast_prim_func(
            m=M,
            n=N,
            in_dtype=in_dtype,
            out_dtype=out_dtype,
            block_m=bm,
            block_n=bn,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((M, N), out_dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CAST_CACHE[key] = ffi
        return ffi


def _get_pad4_ffi(B, S, H, in_dim, out_dim, dtype):
    """Native 4D last-dimension pad FFI."""
    key = (B, S, H, in_dim, out_dim, str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _PAD4_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_pad_lastdim_prim_func(
            batch=B,
            seq_len=S,
            heads=H,
            in_dim=in_dim,
            out_dim=out_dim,
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((B, S, H, out_dim), dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _PAD4_CACHE[key] = ffi
        return ffi


def _get_crop4_ffi(B, S, H, in_dim, out_dim, dtype):
    """Native 4D last-dimension crop FFI."""
    key = (B, S, H, in_dim, out_dim, str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _CROP4_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_crop_lastdim_prim_func(
            batch=B,
            seq_len=S,
            heads=H,
            in_dim=in_dim,
            out_dim=out_dim,
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((B, S, H, out_dim), dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CROP4_CACHE[key] = ffi
        return ffi


def _get_pack_tail_ffi(B, S, H, main_dim, tail_dim, out_dim, dtype):
    """Native shared-tail pack FFI."""
    key = (B, S, H, main_dim, tail_dim, out_dim, str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _PACK_TAIL_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_pack_shared_tail_prim_func(
            batch=B,
            seq_len=S,
            heads=H,
            main_dim=main_dim,
            tail_dim=tail_dim,
            out_dim=out_dim,
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((B, S, H, out_dim), dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _PACK_TAIL_CACHE[key] = ffi
        return ffi


def _get_reduce_tail_ffi(B, S, H, main_dim, tail_dim, in_dim, dtype):
    """Native shared-tail gradient reduction FFI."""
    key = (B, S, H, main_dim, tail_dim, in_dim, str(jnp.dtype(dtype)))
    with _LOCK:
        cached = _REDUCE_TAIL_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_reduce_shared_tail_prim_func(
            batch=B,
            seq_len=S,
            heads=H,
            main_dim=main_dim,
            tail_dim=tail_dim,
            in_dim=in_dim,
            dtype=dtype,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((B, S, tail_dim), dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _REDUCE_TAIL_CACHE[key] = ffi
        return ffi


def _get_topk_bias_ffi(B, S, index_topk, causal, *, gemm_block: int):
    """Fallback top-k bias mask FFI call for extreme dimensions."""
    bs = int(gemm_block)
    key = (B, S, int(index_topk), bs, bool(causal))
    with _LOCK:
        cached = _TOPK_BIAS_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_topk_bias_prim_func(
            batch=B,
            seq_len=S,
            index_topk=int(index_topk),
            block_s=bs,
            causal=bool(causal),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((B, 1, S, S), jnp.float32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _TOPK_BIAS_CACHE[key] = ffi
        return ffi


def _matmul(
    a,
    b,
    out_dtype,
    *,
    gemm_block: int,
    num_stages: int | None = None,
    transpose_a: bool = False,
    transpose_b: bool = False,
):
    """``a @ b`` (with optional native transpose flags) via the Blackwell GEMM kernel."""
    m = a.shape[1] if transpose_a else a.shape[0]
    k = a.shape[0] if transpose_a else a.shape[1]
    k2 = b.shape[1] if transpose_b else b.shape[0]
    n = b.shape[0] if transpose_b else b.shape[1]
    assert k == k2, (a.shape, b.shape, transpose_a, transpose_b)
    ffi = _get_matmul_ffi(
        m,
        k,
        n,
        a.dtype,
        out_dtype,
        gemm_block=gemm_block,
        num_stages=num_stages,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
    )
    return ffi(a, b)


def _add(a, b, *, gemm_block: int):
    """``a + b`` through a native tile-lang elementwise kernel."""
    m, n = a.shape
    assert a.shape == b.shape, (a.shape, b.shape)
    ffi = _get_add_ffi(m, n, a.dtype, gemm_block=gemm_block)
    return ffi(a, b)


def _cast2d(a, out_dtype, *, gemm_block: int):
    """Cast a 2D tensor through a native tile-lang kernel."""
    if jnp.dtype(a.dtype) == jnp.dtype(out_dtype):
        return a
    m, n = a.shape
    ffi = _get_cast_ffi(m, n, a.dtype, out_dtype, gemm_block=gemm_block)
    return ffi(a)


def _cast_nd(a, out_dtype, *, gemm_block: int):
    """Cast an N-D tensor through the native 2D cast kernel."""
    if jnp.dtype(a.dtype) == jnp.dtype(out_dtype):
        return a
    orig_shape = a.shape
    last_dim = orig_shape[-1]
    rows = 1
    for s in orig_shape[:-1]:
        rows *= s
    return _cast2d(a.reshape(rows, last_dim), out_dtype, gemm_block=gemm_block).reshape(orig_shape)


def _zero_fill_f32(anchor: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    """Allocate a zero-initialized float32 buffer natively on ``anchor``'s device."""
    n_elems = 1
    for s in shape:
        n_elems *= int(s)
    anchor_1d = anchor.reshape(-1)[0:1]
    ffi = _get_zero_fill_ffi(n_elems, anchor_1d.dtype)
    return ffi(anchor_1d).reshape(shape)


def _head_proj(
    x: jax.Array,
    w: jax.Array,
    *,
    in_dim: int,
    transpose_w: bool,
    out_dtype,
    gemm_block: int,
    num_stages: int | None,
) -> jax.Array:
    """Batched per-KV-head projection ``(B, S, H_Q, in_stride) x W -> (B, S, H_Q, out_dim)``."""
    B, S, HQ, in_stride = x.shape
    HKV = w.shape[1]
    out_dim = w.shape[0] if transpose_w else w.shape[2]
    bs_tot = B * S
    x_3d = x.reshape(bs_tot, HQ, in_stride)
    if HKV == 1 and in_stride == in_dim:
        y_2d = _matmul(
            x_3d.reshape(bs_tot * HQ, in_dim),
            w.reshape(out_dim, in_dim) if transpose_w else w.reshape(in_dim, out_dim),
            out_dtype,
            gemm_block=gemm_block,
            num_stages=num_stages,
            transpose_b=transpose_w,
        )
        return y_2d.reshape(B, S, HQ, out_dim)
    ffi = _get_head_proj_ffi(
        bs_tot,
        HQ,
        HKV,
        in_dim,
        in_stride,
        out_dim,
        transpose_w,
        x.dtype,
        out_dtype,
        num_stages=num_stages,
    )
    return ffi(x_3d, w).reshape(B, S, HQ, out_dim)


def _head_proj_dw(
    a: jax.Array,
    b: jax.Array,
    *,
    num_kv_heads: int,
    dim_b: int,
    out_dtype,
    gemm_block: int,
    num_stages: int | None,
) -> jax.Array:
    """Batched per-KV-head weight gradient ``A^T @ B -> (dim_a, H_KV, dim_b)``."""
    B, S, HQ, dim_a = a.shape
    dim_b_stride = b.shape[-1]
    bs_tot = B * S
    a_3d = a.reshape(bs_tot, HQ, dim_a)
    b_3d = b.reshape(bs_tot, HQ, dim_b_stride)
    if num_kv_heads == 1 and dim_b_stride == dim_b:
        dw_2d = _matmul(
            a_3d.reshape(bs_tot * HQ, dim_a),
            b_3d.reshape(bs_tot * HQ, dim_b),
            out_dtype,
            gemm_block=gemm_block,
            num_stages=num_stages,
            transpose_a=True,
        )
        return dw_2d.reshape(dim_a, 1, dim_b)
    ffi = _get_head_proj_dw_ffi(
        bs_tot,
        HQ,
        num_kv_heads,
        dim_a,
        dim_b,
        dim_b_stride,
        a.dtype,
        out_dtype,
        num_stages=num_stages,
    )
    return ffi(a_3d, b_3d)


def _pad_lastdim_impl(x, out_dim):
    """Native 4D last-dimension zero pad."""
    B, S, H, in_dim = x.shape
    if in_dim == out_dim:
        return x
    ffi = _get_pad4_ffi(B, S, H, in_dim, out_dim, x.dtype)
    return ffi(x)


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def _pad_lastdim(x, out_dim):
    """Differentiable native 4D last-dimension zero pad."""
    return _pad_lastdim_impl(x, out_dim)


def _pad_lastdim_fwd(x, out_dim):
    return _pad_lastdim_impl(x, out_dim), x.shape[-1]


def _pad_lastdim_bwd(out_dim, in_dim, g):
    if in_dim == out_dim:
        return (g,)
    return (_crop_lastdim_impl(g, in_dim),)


_pad_lastdim.defvjp(_pad_lastdim_fwd, _pad_lastdim_bwd)


def _crop_lastdim_impl(x, out_dim):
    """Native 4D last-dimension crop."""
    B, S, H, in_dim = x.shape
    if in_dim == out_dim:
        return x
    ffi = _get_crop4_ffi(B, S, H, in_dim, out_dim, x.dtype)
    return ffi(x)


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def _crop_lastdim(x, out_dim):
    """Differentiable native 4D last-dimension crop."""
    return _crop_lastdim_impl(x, out_dim)


def _crop_lastdim_fwd(x, out_dim):
    return _crop_lastdim_impl(x, out_dim), x.shape[-1]


def _crop_lastdim_bwd(out_dim, in_dim, g):
    if in_dim == out_dim:
        return (g,)
    return (_pad_lastdim_impl(g, in_dim),)


_crop_lastdim.defvjp(_crop_lastdim_fwd, _crop_lastdim_bwd)


def _pack_shared_tail_impl(main, tail, out_dim):
    """Native pack of per-head main dims and head-shared tail dims."""
    B, S, H, main_dim = main.shape
    tail_dim = tail.shape[-1]
    ffi = _get_pack_tail_ffi(B, S, H, main_dim, tail_dim, out_dim, main.dtype)
    return ffi(main, tail)


@partial(jax.custom_vjp, nondiff_argnums=(2,))
def _pack_shared_tail(main, tail, out_dim):
    """Differentiable native shared-tail pack."""
    return _pack_shared_tail_impl(main, tail, out_dim)


def _pack_shared_tail_fwd(main, tail, out_dim):
    return _pack_shared_tail_impl(main, tail, out_dim), (main.shape[-1], tail.shape[-1])


def _pack_shared_tail_bwd(out_dim, residual, g):
    main_dim, tail_dim = residual
    B, S, H, _ = g.shape
    d_main = _crop_lastdim_impl(g, main_dim)
    reduce_tail = _get_reduce_tail_ffi(B, S, H, main_dim, tail_dim, out_dim, g.dtype)
    d_tail = reduce_tail(g)
    return d_main, d_tail


_pack_shared_tail.defvjp(_pack_shared_tail_fwd, _pack_shared_tail_bwd)


def _mla_attention_tilelang(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    b_q: jax.Array | None,
    b_k: jax.Array | None,
    softmax_scale: float,
    causal: bool,
    bias: jax.Array | None = None,
    attention_mask: jax.Array | None = None,
    softmax_aux: jax.Array | None = None,
    sliding_window: int | tuple[int, int] | None = None,
    logits_soft_cap: float | None = None,
    dropout_prob: float = 0.0,
    dropout_key=None,
) -> jax.Array:
    """Run dense MLA attention through native pack/pad kernels plus FlashAttention."""
    _, _, _, q_dim = query.shape
    _, _, _, k_dim = key.shape
    v_dim = value.shape[-1]

    if b_k is None:
        score_dim = q_dim
        if k_dim != q_dim:
            raise ValueError(f"MLA without b_k requires query dim {q_dim} to match key dim {k_dim}.")
        attn_dim = max(score_dim, v_dim)
        # Pad sub-64 fp16/bf16 head dims to 64 so dense MLA backward routes onto
        # FlashAttention's Blackwell SM100 TMEM path (avoiding legacy D=32 1D-TMA
        # pipeline deadlocks). Zero-padded dims contribute exact 0 under explicit softmax_scale.
        if attn_dim < 64 and jnp.dtype(query.dtype) in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)):
            attn_dim = 64
        q_full = _pad_lastdim(query, attn_dim)
        k_full = _pad_lastdim(key, attn_dim)
    else:
        rope_dim = b_k.shape[-1]
        if b_q is None:
            score_dim = q_dim
            if q_dim != k_dim + rope_dim:
                raise ValueError(
                    f"MLA with b_k requires query dim {q_dim} to equal key dim {k_dim} plus rope dim {rope_dim}."
                )
            attn_dim = max(score_dim, v_dim)
            if attn_dim < 64 and jnp.dtype(query.dtype) in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)):
                attn_dim = 64
            q_full = _pad_lastdim(query, attn_dim)
        else:
            score_dim = k_dim + rope_dim
            if q_dim != k_dim:
                raise ValueError(f"MLA with b_q/b_k requires query dim {q_dim} to match key dim {k_dim}.")
            attn_dim = max(score_dim, v_dim)
            if attn_dim < 64 and jnp.dtype(query.dtype) in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)):
                attn_dim = 64
            q_full = _pack_shared_tail(query, b_q, attn_dim)
        k_full = _pack_shared_tail(key, b_k, attn_dim)

    v_full = _pad_lastdim(value, attn_dim)
    out_full = flash_attention_tilelang(
        q_full,
        k_full,
        v_full,
        softmax_scale=softmax_scale,
        causal=causal,
        bias=bias,
        attention_mask=attention_mask,
        softmax_aux=softmax_aux,
        sliding_window=sliding_window,
        logits_soft_cap=logits_soft_cap,
        dropout_prob=dropout_prob,
        dropout_key=dropout_key,
    )
    return _crop_lastdim(out_full, v_dim)


def _kv_recon_impl(key_value, w_kc, w_vc, *, gemm_block: int, num_stages: int | None):
    """Reconstruct ``K`` / ``V`` from the compressed latent via Blackwell SM100 GEMMs."""
    B, S, L = key_value.shape
    _, H, Dk = w_kc.shape
    _, Hv, Dv = w_vc.shape
    assert H == Hv, (w_kc.shape, w_vc.shape)
    k_hd = H * Dk
    v_hd = H * Dv
    kv_flat = key_value.reshape(B * S, L)
    wkc_flat = w_kc.reshape(L, k_hd)
    wvc_flat = w_vc.reshape(L, v_hd)
    k_r = _matmul(kv_flat, wkc_flat, key_value.dtype, gemm_block=gemm_block, num_stages=num_stages).reshape(B, S, H, Dk)
    v_r = _matmul(kv_flat, wvc_flat, key_value.dtype, gemm_block=gemm_block, num_stages=num_stages).reshape(B, S, H, Dv)
    return k_r, v_r


@partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def _kv_recon(key_value, w_kc, w_vc, gemm_block=_DEFAULT_GEMM_BLOCK, num_stages=None):
    """Differentiable KV up-projection ``(K_r, V_r)`` from the latent."""
    return _kv_recon_impl(key_value, w_kc, w_vc, gemm_block=int(gemm_block), num_stages=num_stages)


def _kv_recon_fwd(key_value, w_kc, w_vc, gemm_block=_DEFAULT_GEMM_BLOCK, num_stages=None):
    k_r, v_r = _kv_recon_impl(key_value, w_kc, w_vc, gemm_block=int(gemm_block), num_stages=num_stages)
    return (k_r, v_r), (key_value, w_kc, w_vc)


def _kv_recon_bwd(gemm_block, num_stages, residual, g):
    gb = int(gemm_block)
    key_value, w_kc, w_vc = residual
    dk_r, dv_r = g
    B, S, L = key_value.shape
    _, H, Dk = w_kc.shape
    _, Hv, Dv = w_vc.shape
    assert H == Hv, (w_kc.shape, w_vc.shape)
    k_hd = H * Dk
    v_hd = H * Dv
    kv_flat = key_value.reshape(B * S, L)
    wkc_flat = w_kc.reshape(L, k_hd)
    wvc_flat = w_vc.reshape(L, v_hd)
    dkr_flat = _cast2d(dk_r.reshape(B * S, k_hd), key_value.dtype, gemm_block=gb)
    dvr_flat = _cast2d(dv_r.reshape(B * S, v_hd), key_value.dtype, gemm_block=gb)

    dkv_k = _matmul(dkr_flat, wkc_flat, key_value.dtype, gemm_block=gb, num_stages=num_stages, transpose_b=True)
    dkv_v = _matmul(dvr_flat, wvc_flat, key_value.dtype, gemm_block=gb, num_stages=num_stages, transpose_b=True)
    dkv = _add(dkv_k, dkv_v, gemm_block=gb).reshape(B, S, L)

    dwkc = _matmul(kv_flat, dkr_flat, w_kc.dtype, gemm_block=gb, num_stages=num_stages, transpose_a=True).reshape(
        L, H, Dk
    )
    dwvc = _matmul(kv_flat, dvr_flat, w_vc.dtype, gemm_block=gb, num_stages=num_stages, transpose_a=True).reshape(
        L, H, Dv
    )
    return dkv, dwkc, dwvc


_kv_recon.defvjp(_kv_recon_fwd, _kv_recon_bwd)


def _rope_args_absorbed(query: jax.Array, key_value: jax.Array, d_nope: int, b_q, b_k):
    """Resolve ``(rope_mode, rope_dim, q_pe_offset, q_pe_heads, q_pe_stride, q_pe_arg, k_pe_arg)``."""
    B, S, HQ, DQ = query.shape
    if b_k is None:
        return 0, 1, 0, 1, 1, query[0:1, 0:1, 0:1, 0:1], key_value[0:1, 0:1, 0:1]
    rope_dim = b_k.shape[-1]
    if b_q is None:
        return 1, rope_dim, d_nope, HQ, DQ, query, b_k
    return 2, rope_dim, 0, 1, rope_dim, b_q.reshape(B, S, 1, rope_dim), b_k


@partial(jax.custom_vjp, nondiff_argnums=(8, 9, 10, 11, 12))
def _absorbed_sparse_mla_op(
    query: jax.Array,
    key_value: jax.Array,
    w_kc: jax.Array,
    w_vc: jax.Array,
    selected_ids: jax.Array,
    valid_count: jax.Array,
    b_q: jax.Array | None,
    b_k: jax.Array | None,
    softmax_scale: float,
    causal: bool,
    gemm_block: int,
    block_k: int | None,
    num_stages: int | None,
) -> jax.Array:
    """True ``O(S * K)`` Tensor-Core Absorbed Sparse MLA (forward + custom VJP)."""
    out, _ = _absorbed_sparse_mla_fwd(
        query,
        key_value,
        w_kc,
        w_vc,
        selected_ids,
        valid_count,
        b_q,
        b_k,
        softmax_scale,
        causal,
        gemm_block,
        block_k,
        num_stages,
    )
    return out


def _absorbed_sparse_mla_fwd(
    query: jax.Array,
    key_value: jax.Array,
    w_kc: jax.Array,
    w_vc: jax.Array,
    selected_ids: jax.Array,
    valid_count: jax.Array,
    b_q: jax.Array | None,
    b_k: jax.Array | None,
    softmax_scale: float,
    causal: bool,
    gemm_block: int,
    block_k: int | None,
    num_stages: int | None,
):
    B, Q, HQ, _ = query.shape
    KV = key_value.shape[1]
    L = key_value.shape[-1]
    d_nope = w_kc.shape[-1]
    k_eff = selected_ids.shape[-1]
    gb = int(gemm_block)

    q_abs = _head_proj(
        query,
        w_kc,
        in_dim=d_nope,
        transpose_w=True,
        out_dtype=query.dtype,
        gemm_block=gb,
        num_stages=num_stages,
    )
    rope_mode, rope_dim, q_pe_off, q_pe_h, q_pe_s, q_pe_arg, k_pe_arg = _rope_args_absorbed(
        query, key_value, d_nope, b_q, b_k
    )
    bh_def, bk_def, _ = _select_absorbed_fwd_params(HQ, L, k_eff, rope_mode, rope_dim, query.dtype, block_k=block_k)
    ts = _dtype_str(query.dtype)
    _, n_slices, l0, l1, l2 = _split_dim_3(L, ts)
    l_min = l0 if n_slices == 1 else (min(l0, l1) if n_slices == 2 else min(l0, l1, l2))
    num_splits, bh_sp, bk_sp, threads_sp = _select_splitk_schedule(
        B,
        Q,
        1,
        HQ,
        k_eff,
        bh_def,
        bk_def,
        l_min,
        is_fp32=(_elem_bytes(ts) == 4),
    )
    if num_splits > 1:
        split_ffi = _get_absorbed_splitk_fwd_ffi(
            B,
            Q,
            KV,
            HQ,
            L,
            k_eff,
            rope_mode,
            rope_dim,
            q_pe_off,
            q_pe_h,
            q_pe_s,
            softmax_scale,
            query.dtype,
            block_h=bh_sp,
            block_k=bk_sp,
            num_splits=num_splits,
            threads=threads_sp,
        )
        o_partial, m_partial, l_partial = split_ffi(q_abs, key_value, selected_ids, valid_count, q_pe_arg, k_pe_arg)
        combine_ffi = _get_splitk_combine_ffi(B, Q, HQ, num_splits, L, query.dtype)
        o_abs, lse = combine_ffi(o_partial, m_partial, l_partial)
    else:
        fwd_ffi = _get_absorbed_fwd_ffi(
            B,
            Q,
            KV,
            HQ,
            L,
            k_eff,
            rope_mode,
            rope_dim,
            q_pe_off,
            q_pe_h,
            q_pe_s,
            softmax_scale,
            causal,
            query.dtype,
            block_k=block_k,
        )
        o_abs, lse = fwd_ffi(q_abs, key_value, selected_ids, valid_count, q_pe_arg, k_pe_arg)
    out = _head_proj(
        o_abs,
        w_vc,
        in_dim=L,
        transpose_w=False,
        out_dtype=query.dtype,
        gemm_block=gb,
        num_stages=num_stages,
    )
    residuals = (query, key_value, w_kc, w_vc, selected_ids, valid_count, b_q, b_k, q_abs, o_abs, lse)
    return out, residuals


def _absorbed_sparse_mla_bwd(
    softmax_scale: float,
    causal: bool,
    gemm_block: int,
    block_k: int | None,
    num_stages: int | None,
    residuals,
    do: jax.Array,
):
    _ = block_k
    query, key_value, w_kc, w_vc, selected_ids, valid_count, b_q, b_k, q_abs, o_abs, lse = residuals
    B, Q, HQ, _ = query.shape
    KV = key_value.shape[1]
    L = key_value.shape[-1]
    HKV = w_kc.shape[1]
    d_nope = w_kc.shape[-1]
    d_v = w_vc.shape[-1]
    k_eff = selected_ids.shape[-1]
    gb = int(gemm_block)

    do_t = _cast_nd(do, query.dtype, gemm_block=gb)
    do_abs = _head_proj(
        do_t,
        w_vc,
        in_dim=d_v,
        transpose_w=True,
        out_dtype=query.dtype,
        gemm_block=gb,
        num_stages=num_stages,
    )
    dw_vc = _head_proj_dw(
        o_abs,
        do_t,
        num_kv_heads=HKV,
        dim_b=d_v,
        out_dtype=w_vc.dtype,
        gemm_block=gb,
        num_stages=num_stages,
    )
    delta = _get_delta_ffi(B, Q, HQ, L, query.dtype)(o_abs, do_abs)

    rope_mode, rope_dim, q_pe_off, q_pe_h, q_pe_s, q_pe_arg, k_pe_arg = _rope_args_absorbed(
        query, key_value, d_nope, b_q, b_k
    )
    dbk_shape = (B, KV, rope_dim) if rope_mode != 0 else (1, 1, 1)
    dbq_shape = (B, Q, rope_dim) if rope_mode == 2 else (1, 1, 1)
    zero_dkv = _zero_fill_f32(key_value, (B, KV, L))
    zero_dbk = _zero_fill_f32(key_value, dbk_shape)
    zero_dbq = _zero_fill_f32(key_value, dbq_shape)

    bwd_ffi = _get_absorbed_bwd_ffi(
        B,
        Q,
        KV,
        HQ,
        L,
        k_eff,
        rope_mode,
        rope_dim,
        q_pe_off,
        q_pe_h,
        q_pe_s,
        softmax_scale,
        causal,
        query.dtype,
    )
    dq_abs, dkv_f32, dq_pe, dbk_f32, dbq_f32 = bwd_ffi(
        q_abs,
        key_value,
        do_abs,
        lse,
        delta,
        selected_ids,
        valid_count,
        q_pe_arg,
        k_pe_arg,
        zero_dkv,
        zero_dbk,
        zero_dbq,
    )

    dkv = _cast_nd(dkv_f32, key_value.dtype, gemm_block=gb)
    dw_kc = _head_proj_dw(
        dq_abs,
        query,
        num_kv_heads=HKV,
        dim_b=d_nope,
        out_dtype=w_kc.dtype,
        gemm_block=gb,
        num_stages=num_stages,
    )
    dq_nope = _head_proj(
        dq_abs,
        w_kc,
        in_dim=L,
        transpose_w=False,
        out_dtype=query.dtype,
        gemm_block=gb,
        num_stages=num_stages,
    )

    if rope_mode == 0:
        dq = dq_nope
        db_q = None
        db_k = None
    elif rope_mode == 1:
        dq = _get_concat4_ffi(B, Q, HQ, d_nope, rope_dim, query.dtype)(dq_nope, dq_pe)
        db_q = None
        db_k = _cast_nd(dbk_f32, b_k.dtype, gemm_block=gb)
    else:
        dq = dq_nope
        db_q = _cast_nd(dbq_f32, b_q.dtype, gemm_block=gb)
        db_k = _cast_nd(dbk_f32, b_k.dtype, gemm_block=gb)

    return dq, dkv, dw_kc, dw_vc, None, None, db_q, db_k


_absorbed_sparse_mla_op.defvjp(_absorbed_sparse_mla_fwd, _absorbed_sparse_mla_bwd)


def _rope_args_decompressed(query: jax.Array, key: jax.Array, b_q, b_k):
    """Resolve ``(rope_mode, rope_dim, q_pe_arg, k_pe_arg)`` for decompressed sparse MLA."""
    if b_k is None:
        return 0, 1, query[0:1, 0:1, 0, 0:1], key[0:1, 0:1, 0, 0:1]
    rope_dim = b_k.shape[-1]
    if b_q is None:
        return 1, rope_dim, query[0:1, 0:1, 0, 0:1], b_k
    return 2, rope_dim, b_q, b_k


@partial(jax.custom_vjp, nondiff_argnums=(7, 8, 9, 10))
def _decompressed_sparse_mla_op(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    selected_ids: jax.Array,
    valid_count: jax.Array,
    b_q: jax.Array | None,
    b_k: jax.Array | None,
    softmax_scale: float,
    causal: bool,
    gemm_block: int,
    block_k: int | None,
) -> jax.Array:
    """True ``O(Q * K)`` Tensor-Core Decompressed Sparse MLA (forward + custom VJP)."""
    out, _ = _decompressed_sparse_mla_fwd(
        query,
        key,
        value,
        selected_ids,
        valid_count,
        b_q,
        b_k,
        softmax_scale,
        causal,
        gemm_block,
        block_k,
    )
    return out


def _decompressed_sparse_mla_fwd(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    selected_ids: jax.Array,
    valid_count: jax.Array,
    b_q: jax.Array | None,
    b_k: jax.Array | None,
    softmax_scale: float,
    causal: bool,
    gemm_block: int,
    block_k: int | None,
):
    _ = gemm_block
    B, Q, HQ, _ = query.shape
    KV = key.shape[1]
    HKV, DN = key.shape[2], key.shape[3]
    DV = value.shape[3]
    G = HQ // HKV
    k_eff = selected_ids.shape[-1]
    rope_mode, rope_dim, q_pe_arg, k_pe_arg = _rope_args_decompressed(query, key, b_q, b_k)
    bh_def, bk_def, _ = _select_decompressed_fwd_params(
        G, DN, DV, k_eff, rope_mode, rope_dim, query.dtype, block_k=block_k
    )
    ts = _dtype_str(query.dtype)
    _, n_dv, dv0, dv1 = _split_dim_2(DV, ts)
    dv_min = dv0 if n_dv == 1 else min(dv0, dv1)
    num_splits, bh_sp, bk_sp, threads_sp = _select_splitk_schedule(
        B,
        Q,
        HKV,
        G,
        k_eff,
        bh_def,
        bk_def,
        dv_min,
        is_fp32=(_elem_bytes(ts) == 4),
    )
    if num_splits > 1:
        split_ffi = _get_decompressed_splitk_fwd_ffi(
            B,
            Q,
            KV,
            HQ,
            HKV,
            DN,
            DV,
            k_eff,
            rope_mode,
            rope_dim,
            softmax_scale,
            query.dtype,
            block_h=bh_sp,
            block_k=bk_sp,
            num_splits=num_splits,
            threads=threads_sp,
        )
        o_partial, m_partial, l_partial = split_ffi(query, key, value, selected_ids, valid_count, q_pe_arg, k_pe_arg)
        combine_ffi = _get_splitk_combine_ffi(B, Q, HQ, num_splits, DV, query.dtype)
        out, lse = combine_ffi(o_partial, m_partial, l_partial)
    else:
        fwd_ffi = _get_decompressed_fwd_ffi(
            B,
            Q,
            KV,
            HQ,
            HKV,
            DN,
            DV,
            k_eff,
            rope_mode,
            rope_dim,
            softmax_scale,
            causal,
            query.dtype,
            block_k=block_k,
        )
        out, lse = fwd_ffi(query, key, value, selected_ids, valid_count, q_pe_arg, k_pe_arg)
    residuals = (query, key, value, selected_ids, valid_count, b_q, b_k, out, lse)
    return out, residuals


def _decompressed_sparse_mla_bwd(
    softmax_scale: float,
    causal: bool,
    gemm_block: int,
    block_k: int | None,
    residuals,
    do: jax.Array,
):
    _ = block_k
    query, key, value, selected_ids, valid_count, b_q, b_k, out, lse = residuals
    B, Q, HQ, _ = query.shape
    KV = key.shape[1]
    HKV, DN = key.shape[2], key.shape[3]
    DV = value.shape[3]
    k_eff = selected_ids.shape[-1]
    gb = int(gemm_block)

    do_t = _cast_nd(do, query.dtype, gemm_block=gb)
    delta = _get_delta_ffi(B, Q, HQ, DV, query.dtype)(out, do_t)
    rope_mode, rope_dim, q_pe_arg, k_pe_arg = _rope_args_decompressed(query, key, b_q, b_k)

    dbk_shape = (B, KV, rope_dim) if rope_mode != 0 else (1, 1, 1)
    dbq_shape = (B, Q, rope_dim) if rope_mode == 2 else (1, 1, 1)
    zero_dk = _zero_fill_f32(key, (B, KV, HKV, DN))
    zero_dv = _zero_fill_f32(value, (B, KV, HKV, DV))
    zero_dbk = _zero_fill_f32(key, dbk_shape)
    zero_dbq = _zero_fill_f32(key, dbq_shape)

    bwd_ffi = _get_decompressed_bwd_ffi(
        B,
        Q,
        KV,
        HQ,
        HKV,
        DN,
        DV,
        k_eff,
        rope_mode,
        rope_dim,
        softmax_scale,
        causal,
        query.dtype,
    )
    dq, dk_f32, dv_f32, dbk_f32, dbq_f32 = bwd_ffi(
        query,
        key,
        value,
        do_t,
        lse,
        delta,
        selected_ids,
        valid_count,
        q_pe_arg,
        k_pe_arg,
        zero_dk,
        zero_dv,
        zero_dbk,
        zero_dbq,
    )
    dk = _cast_nd(dk_f32, key.dtype, gemm_block=gb)
    dv = _cast_nd(dv_f32, value.dtype, gemm_block=gb)
    db_q = _cast_nd(dbq_f32, b_q.dtype, gemm_block=gb) if rope_mode == 2 else None
    db_k = _cast_nd(dbk_f32, b_k.dtype, gemm_block=gb) if rope_mode != 0 else None
    return dq, dk, dv, None, None, db_q, db_k


_decompressed_sparse_mla_op.defvjp(_decompressed_sparse_mla_fwd, _decompressed_sparse_mla_bwd)


def deepseek_attn_tilelang(
    query: jax.Array,
    key_value: jax.Array,
    w_kc: jax.Array,
    w_vc: jax.Array,
    query_index: jax.Array,
    key_index: jax.Array,
    index_weights: jax.Array,
    *,
    index_topk: int,
    softmax_scale: float | None,
    index_softmax_scale: float | None,
    causal: bool,
    b_q: jax.Array | None = None,
    b_k: jax.Array | None = None,
    gemm_block: int = _DEFAULT_GEMM_BLOCK,
    block_k: int | None = None,
    num_stages: int | None = None,
) -> jax.Array:
    """DeepSeek Sparse Attention - native TileLang kernels, forward + backward.

    Dispatches across four regimes:

    1. **Dense prefill (``index_topk >= kv_len`` and ``q_len == kv_len``):**
       skips the indexer and top-k selection altogether and runs pipelined KV
       reconstruction plus lean ``FlashAttention(causal=causal, bias=None)``.
    2. **Split-K sparse decode (``q_len <= 64`` or low CTA count, ``k_eff >= 128``):**
       launches up to 64 KV splits across ``(head_groups, splits, B * Q)`` to
       saturate Blackwell B300's 148 SMs (reading each gathered KV + RoPE entry
       once across ``BH`` query heads) followed by exact FP32 base-2 LSE combine
       (emitting both ``O`` and ``LSE`` so ``custom_vjp`` backward works cleanly).
    3. **Sparse Absorbed MLA (``L <= 768`` and ``G < 16 or L <= D_nope + D_v``):**
       runs the 2D-tiled Lightning Indexer, native radix-select top-k indices
       ``(B, Q, K_eff)``, and ``O(Q * K)`` Tensor-Core sparse MLA directly in the
       shared ``(B, KV, L)`` latent space.
    4. **Sparse Decompressed MLA (large GQA ``G >= 16 and D_nope + D_v < L`` or
       ``L > 768``):** runs the 2D-tiled indexer, native top-k indices, pipelined
       KV reconstruction, and ``O(Q * K)`` Tensor-Core decompressed sparse MLA
       with fused RoPE tails and native ``D_v != D_nope``.

    Differentiable w.r.t. ``query``, ``key_value``, ``w_kc``, ``w_vc``,
    ``b_q``, and ``b_k``. The indexer / top-k path is integer-valued and
    stop-gradient (matching the XLA reference).
    """
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang deepseek_attn requires both `tilelang` and `jax_tvm_ffi`.")

    B, Q, HQ, D = query.shape
    KV = key_value.shape[1]
    L = key_value.shape[-1]
    HKV, d_nope = w_kc.shape[1], w_kc.shape[2]
    d_v = w_vc.shape[2]
    G = HQ // HKV
    HI, DI = query_index.shape[2], query_index.shape[3]
    rope_dim = 0 if b_k is None else b_k.shape[-1]
    eff_b_q = b_q if b_k is not None else None

    if softmax_scale is None:
        effective_dim = d_nope + rope_dim
        softmax_scale = 1.0 / math.sqrt(effective_dim if b_k is not None else D)
    if index_softmax_scale is None:
        index_softmax_scale = 1.0 / math.sqrt(DI)

    gb = int(gemm_block)
    if gb <= 0:
        raise ValueError(f"deepseek_attn: gemm_block must be a positive int (got {gb}).")
    bk_hint = None if block_k is None else int(block_k)
    ns_hint = None if num_stages is None else int(num_stages)

    # Dense prefill fast path: every causally reachable token is selected; skip indexer, top-k, and bias.
    if int(index_topk) >= KV and Q == KV:
        k_r, v_r = _kv_recon(key_value, w_kc, w_vc, gb, ns_hint)
        return _mla_attention_tilelang(
            query,
            k_r,
            v_r,
            b_q=eff_b_q,
            b_k=b_k,
            softmax_scale=float(softmax_scale),
            causal=bool(causal),
            bias=None,
        )

    # Sparse / decode regime: 2D-tiled Lightning Indexer -> compact (B, Q, K_eff) top-k indices.
    indexer = _get_indexer_ffi(
        B,
        Q,
        KV,
        HI,
        DI,
        index_softmax_scale,
        causal,
        query_index.dtype,
        index_weights.dtype,
        gemm_block=gb,
        num_stages=ns_hint,
        write_future_neg_inf=False,
    )
    index_score = indexer(query_index, key_index, index_weights)
    score_bits = jax.lax.bitcast_convert_type(index_score, jnp.int32)

    can_absorbed = (L <= 768) and (rope_dim <= 256)
    can_decompressed = (d_nope <= 512) and (d_v <= 512) and (rope_dim <= 256)
    prefer_decompressed = can_decompressed and ((G >= 16 and (d_nope + d_v) < L) or (not can_absorbed))

    if can_absorbed and (not prefer_decompressed):
        topk_ids_ffi = _get_topk_indices_ffi(B, Q, KV, int(index_topk), causal)
        selected_ids, valid_count = topk_ids_ffi(score_bits)
        selected_ids = jax.lax.stop_gradient(selected_ids)
        valid_count = jax.lax.stop_gradient(valid_count)
        return _absorbed_sparse_mla_op(
            query,
            key_value,
            w_kc,
            w_vc,
            selected_ids,
            valid_count,
            eff_b_q,
            b_k,
            float(softmax_scale),
            bool(causal),
            gb,
            bk_hint,
            ns_hint,
        )

    if can_decompressed:
        topk_ids_ffi = _get_topk_indices_ffi(B, Q, KV, int(index_topk), causal)
        selected_ids, valid_count = topk_ids_ffi(score_bits)
        selected_ids = jax.lax.stop_gradient(selected_ids)
        valid_count = jax.lax.stop_gradient(valid_count)
        k_r, v_r = _kv_recon(key_value, w_kc, w_vc, gb, ns_hint)
        return _decompressed_sparse_mla_op(
            query,
            k_r,
            v_r,
            selected_ids,
            valid_count,
            eff_b_q,
            b_k,
            float(softmax_scale),
            bool(causal),
            gb,
            bk_hint,
        )

    if Q != KV:
        raise ValueError(
            f"deepseek_attn decode (q_len={Q} != kv_len={KV}) requires latent_dim <= 768 "
            f"or max(d_nope, d_v) <= 512 (got L={L}, d_nope={d_nope}, d_v={d_v})."
        )

    # Exotic fallback (L > 768 and max(D_nope, D_v) > 512)
    topk_bias = _get_topk_bias_ffi(B, KV, int(index_topk), causal, gemm_block=gb)
    mask = jax.lax.stop_gradient(topk_bias(score_bits))
    k_r, v_r = _kv_recon(key_value, w_kc, w_vc, gb, ns_hint)
    return _mla_attention_tilelang(
        query,
        k_r,
        v_r,
        b_q=eff_b_q,
        b_k=b_k,
        softmax_scale=float(softmax_scale),
        causal=False,
        bias=mask,
    )
