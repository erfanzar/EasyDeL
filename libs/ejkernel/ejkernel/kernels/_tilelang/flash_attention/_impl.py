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

"""JAX glue around the tile-lang FlashAttention prim_funcs.

Three execution paths share this module:

* The **Blackwell SM100/SM103 TMEM + ``tcgen05`` path**
  (:func:`_flash_attention_sm100_tmem_core`) is selected automatically on
  datacenter Blackwell GPUs (``100 <= cc < 120``) for ``fp16``/``bf16`` with
  ``head_dim in (64, 128, 256)`` when no dense bias/mask/segments/sinks/softcap/
  dropout are active (supporting causal, non-causal, sliding window, and native
  GQA/MQA directly on public BSHD with zero transposes, 128-row TMEM
  accumulators, ``tcgen05.mma``, and zero-atomic GQA-grouped ``dK/dV``).
* The **lean path** (:func:`_flash_attention_core`) handles non-SM100 GPUs,
  ``float32``, or other head dimensions when no score-space features are
  requested (native BSHD layout, zero transposes, swizzled SMEM, zero-atomic
  GQA backward).
* The **full path** (:func:`_fa_full_core`) is selected when any remaining
  score-space modifier (``bias`` / ``attention_mask`` / ``q_segment_ids`` /
  ``kv_segment_ids`` / ``logits_soft_cap`` / ``softmax_aux`` / dropout /
  ``normalize_output=False`` — plus ``sliding_window`` on non-SM100 paths) is
  in play. It runs the feature-complete tile-lang kernels natively inside the
  kernel.
"""

from __future__ import annotations

import functools
import math
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ._kernel import (
    make_bwd_dkdv_prim_func,
    make_bwd_dkdv_prim_func_full,
    make_bwd_dkv_gqa_sm100_tmem_prim_func,
    make_bwd_dq_prim_func,
    make_bwd_dq_prim_func_full,
    make_bwd_dq_sm100_tmem_prim_func,
    make_bwd_fused_dqdkv_gqa_sm100_tmem_prim_func,
    make_bwd_fused_qstat_dqdkv_d256_sm100_tmem_prim_func,
    make_bwd_preprocess_prim_func,
    make_bwd_reduce_dkdv_prim_func,
    make_bwd_scale_cast_dkv_prim_func,
    make_bwd_scale_cast_dq_prim_func,
    make_bwd_zero_dq_prim_func,
    make_bwd_zero_pair_prim_func,
    make_fwd_prim_func,
    make_fwd_prim_func_full,
    make_fwd_sm100_tmem_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_FAST_MATH_PASS_CONFIGS: dict[str, bool] = {"tl.enable_fast_math": True}
# TileLang 0.1.9's SM100 ProducerConsumerWarpSpecialized pass inserts mbarrier waits
# before TMA lowering checks whether padded/unswizzled copies (e.g. D < 32 or N < BM)
# fall back to normal copy — causing a hardware deadlock if TMA falls back. Disable
# warp specialization + TMA lowering on feature-full and small/unaligned lean kernels.
_NO_WS_TMA_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}


_FWD_SM100_TMEM_FFI_CACHE: dict[tuple, callable] = {}
_BWD_DQ_SM100_TMEM_FFI_CACHE: dict[tuple, callable] = {}
_BWD_DKV_SM100_TMEM_FFI_CACHE: dict[tuple, callable] = {}
_BWD_FUSED_QSTAT_D256_SM100_TMEM_FFI_CACHE: dict[tuple, callable] = {}
_BWD_FUSED_DQDKV_SM100_TMEM_FFI_CACHE: dict[tuple, callable] = {}
_BWD_ZERO_DQ_FFI_CACHE: dict[tuple, callable] = {}
_BWD_ZERO_PAIR_FFI_CACHE: dict[tuple, callable] = {}
_BWD_SCALE_CAST_DQ_FFI_CACHE: dict[tuple, callable] = {}
_BWD_SCALE_CAST_DKV_FFI_CACHE: dict[tuple, callable] = {}
_FWD_FFI_CACHE: dict[tuple, callable] = {}
_BWD_PRE_FFI_CACHE: dict[tuple, callable] = {}
_BWD_DKDV_FFI_CACHE: dict[tuple, callable] = {}
_BWD_REDUCE_DKDV_FFI_CACHE: dict[tuple, callable] = {}
_BWD_DQ_FFI_CACHE: dict[tuple, callable] = {}
_FWD_FULL_CACHE: dict[tuple, callable] = {}
_BWD_DKDV_FULL_CACHE: dict[tuple, callable] = {}
_BWD_DQ_FULL_CACHE: dict[tuple, callable] = {}
_CACHE_LOCK = threading.Lock()


_DEFAULT_FWD_BLOCK_M: int = 64
_DEFAULT_FWD_BLOCK_N: int = 64
_DEFAULT_BWD_BLOCK_M: int = 32
_DEFAULT_BWD_BLOCK_N: int = 64
_SMEM_BUDGET_SM100_TMEM_BYTES: int = 208 * 1024
_SMEM_BUDGET_HOPPER_BLACKWELL_BYTES: int = 216 * 1024
_SMEM_BUDGET_AMPERE_BYTES: int = 156 * 1024
_SMEM_BUDGET_SMALL_GPU_BYTES: int = 96 * 1024
_MIN_DKDV_CTAS_FOR_NOSPLIT: int = 256
_MIN_DKDV_CTAS_FOR_NOSPLIT_SM100: int = 512


@functools.lru_cache(maxsize=1)
def _get_gpu_compute_capability() -> int | None:
    """Return active NVIDIA GPU compute capability as ``major * 10 + minor`` (e.g. ``103`` for B300)."""
    try:
        if jax.default_backend() != "gpu":
            return None
        devices = jax.devices("gpu")
        if devices:
            cc = getattr(devices[0], "compute_capability", None)
            if cc is not None:
                if isinstance(cc, str) and "." in cc:
                    major, minor = cc.split(".", 1)
                    return int(major) * 10 + int(minor[:1] or 0)
                if isinstance(cc, tuple) and len(cc) >= 2:
                    return int(cc[0]) * 10 + int(cc[1])
                cc_int = round(cc * 10) if isinstance(cc, float) else int(cc)
                if cc_int < 20:
                    cc_int *= 10
                return cc_int
    except Exception:
        pass
    return None


def _is_sm100_tmem_gpu() -> bool:
    """Return True on datacenter Blackwell SM100/SM103 GPUs supporting TMEM + ``tcgen05``."""
    cc = _get_gpu_compute_capability()
    return cc is not None and 100 <= cc < 120


@functools.lru_cache(maxsize=1)
def _get_smem_budget_bytes() -> int:
    """Return a safe per-CTA SMEM budget for the active NVIDIA GPU architecture."""
    cc_int = _get_gpu_compute_capability()
    if cc_int is None:
        return _SMEM_BUDGET_HOPPER_BLACKWELL_BYTES
    if cc_int >= 90:
        return _SMEM_BUDGET_HOPPER_BLACKWELL_BYTES
    if cc_int == 80:
        return _SMEM_BUDGET_AMPERE_BYTES
    return _SMEM_BUDGET_SMALL_GPU_BYTES


def _can_use_sm100_tmem(
    *,
    dtype,
    head_dim: int,
    bias,
    attention_mask,
    q_segment_ids,
    kv_segment_ids,
    softmax_aux,
    logits_soft_cap,
    dropout_prob: float,
    normalize_output: bool,
) -> bool:
    """Return whether the call is eligible for the Blackwell SM100 TMEM + ``tcgen05`` path."""
    if not _is_sm100_tmem_gpu():
        return False
    if jnp.dtype(dtype) not in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)):
        return False
    if int(head_dim) not in (64, 128, 256):
        return False
    return (
        bias is None
        and attention_mask is None
        and q_segment_ids is None
        and kv_segment_ids is None
        and softmax_aux is None
        and logits_soft_cap is None
        and float(dropout_prob) == 0.0
        and bool(normalize_output)
    )


def _clamp_sm100_tmem_stages(block_m: int, block_n: int, head_dim: int, num_stages: int, *, kind: str) -> int:
    """Clamp SM100 TMEM pipeline depth so CTA SMEM stays within 208 KiB."""
    stages = max(1, min(3, int(num_stages)))
    while stages > 1:
        if kind == "fwd":
            smem = (block_m * head_dim + 2 * stages * block_n * head_dim + block_m * block_n) * 2
        elif kind == "dq":
            smem = (2 * block_m * head_dim + 2 * stages * block_n * head_dim + block_m * block_n) * 2
        elif head_dim == 256:
            smem = (2 * block_n * head_dim + 2 * stages * block_m * head_dim + block_m * block_n) * 2
        else:
            smem = (
                2 * block_n * head_dim + 2 * stages * block_m * head_dim + 2 * block_m * block_n
            ) * 2 + 8 * stages * block_m
        if smem <= _SMEM_BUDGET_SM100_TMEM_BYTES:
            break
        stages -= 1
    return stages


def _select_sm100_bwd_g_splits(batch: int, num_heads: int, num_kv_heads: int, seq_len_k: int, block_n: int) -> int:
    """Choose zero-atomic GQA head-group split count for SM100 TMEM ``dK/dV``.

    Keeps ``g_splits == 1`` whenever ``B * HK * ceildiv(NK, BN) >= 512`` (zero
    reduction pass on long sequences such as Nemotron 65K/131K). On short/medium
    GQA sequences (including 16K where 256 causal CTAs suffer wave tail
    imbalance across B300's 148 SMs), caps ``g_splits <= G // 2`` so every CTA
    processes at least ``G_sub >= 2`` query heads, keeping multi-stage
    ``T.Pipelined`` safe even on 1-block causal/window tail tiles.
    """
    gqa_ratio = num_heads // num_kv_heads
    if gqa_ratio <= 1:
        return 1
    num_k_blocks = (seq_len_k + block_n - 1) // block_n
    base_ctas = batch * num_kv_heads * num_k_blocks
    if base_ctas >= _MIN_DKDV_CTAS_FOR_NOSPLIT_SM100:
        return 1
    max_splits = max(1, gqa_ratio // 2)
    chosen = max_splits
    for d in range(2, max_splits + 1):
        if gqa_ratio % d == 0 and base_ctas * d >= _MIN_DKDV_CTAS_FOR_NOSPLIT_SM100:
            chosen = d
            break
    if gqa_ratio % chosen != 0:
        chosen = 1
        for d in range(max_splits, 1, -1):
            if gqa_ratio % d == 0:
                chosen = d
                break
    return chosen


def _resolve_sm100_tmem_config(head_dim: int, fwd_params, bwd_params):
    """Resolve SM100 TMEM + ``tcgen05`` tile/stage/thread parameters.

    Enforces 128-row TMEM accumulators across all three kernels, ``threads in
    (128, 256)`` so warp counts divide all tile widths, zero register spills
    under warp specialization, strict 1024-byte alignment on every 2D
    ``tcgen05`` SMEM descriptor, and CTA SMEM ``<= 208 KiB``. Ignores legacy
    Triton heuristic hints (``<=64x<=32`` fwd or ``<=64x<=64`` bwd) so
    ``ejkernel.modules.flash_attention(..., platform="tilelang")`` runs at full
    Blackwell throughput under heuristics policy.
    """
    fwd_bm = 128
    fwd_bn = 64 if head_dim == 256 else 128
    req_fwd_stages = 3 if head_dim == 64 else 2
    # D=256 uses split 128+128 tiles with 256 consumer threads (208 KiB SMEM, 384 TMEM cols,
    # 192 fragment regs/thr peak reusing a single PV_local); D=128 uses 256 consumer threads (+128 TMA producer = 384)
    # with unified S/PV register buffer (128 regs/thr, zero spills); D=64 fits cleanly in 128
    # consumer threads (+128 TMA producer = 256) with thread-local online-softmax reductions.
    fwd_threads = 256 if head_dim >= 128 else 128
    if fwd_params is not None and head_dim != 256:
        fqb = getattr(fwd_params, "q_blocksize", None)
        fkvb = getattr(fwd_params, "kv_blocksize", None)
        is_legacy_fwd_hint = fqb is not None and fkvb is not None and int(fqb) <= 64 and int(fkvb) <= 32
        if not is_legacy_fwd_hint:
            if fkvb is not None and int(fkvb) == 64:
                fwd_bn = 64
            ns = getattr(fwd_params, "num_stages", None)
            if ns is not None:
                req_fwd_stages = int(ns)
            nw = getattr(fwd_params, "num_warps", None)
            if nw is not None:
                fwd_threads = 128 if int(nw) <= 4 else 256
    fwd_stages = _clamp_sm100_tmem_stages(fwd_bm, fwd_bn, head_dim, req_fwd_stages, kind="fwd")

    # Backward defaults:
    # - D=256: Q-stationary Fused 5-GEMM dQ+dK+dV uses 128x64 stg=1 thr=256
    #   (208 KiB SMEM, 384 TMEM cols, split 128+128, T.tcgen05_gemm,
    #   __launch_bounds__(256, 1), 82 loop regs/thr zero spills, L2-resident
    #   coalesced 128B staggered dK/dV atomics); standalone dQ (128x64) and
    #   dKV (64x128) prim_funcs remain available for direct codegen/unit tests.
    # - D=128: dQ uses 128x64 stg=3 thr=256 (176 KiB SMEM, __launch_bounds__(384, 1),
    #   2 warps/SM sub-partition, 64 regs/thr zero spills, register L/Delta);
    #   dKV uses 64x128 stg=2 thr=256 (161 KiB SMEM with separate PT_shared + dST_shared
    #   for single-pass fused exp2+dS and back-to-back dV/dK GEMMs, __launch_bounds__(384, 1),
    #   64 regs/thr zero spills, exact 2*256+2*256 = 1024B 1D TMA L/D!).
    # - D=64: both dQ and dKV double the inner tile to 128x128 stg=2 thr=256
    #   (128 / 162 KiB SMEM, __launch_bounds__(384, 1), halving tcgen05 barriers).
    if head_dim == 64:
        dq_bm, dq_bn, dq_threads, req_dq_stages = 128, 128, 256, 2
        dkv_bm, dkv_bn, dkv_threads, req_dkv_stages = 128, 128, 256, 2
    elif head_dim == 256:
        dq_bm, dq_bn, dq_threads, req_dq_stages = 128, 64, 256, 1
        dkv_bm, dkv_bn, dkv_threads, req_dkv_stages = 64, 128, 256, 1
    else:
        dq_bm, dq_bn, dq_threads, req_dq_stages = 128, 64, 256, 3
        dkv_bm, dkv_bn, dkv_threads, req_dkv_stages = 64, 128, 256, 2
    if bwd_params is not None and head_dim != 256:
        bqb = getattr(bwd_params, "q_blocksize", None)
        bkvb = getattr(bwd_params, "kv_blocksize", None)
        is_legacy_bwd_hint = bqb is not None and bkvb is not None and int(bqb) <= 64 and int(bkvb) <= 64
        if not is_legacy_bwd_hint:
            ns = getattr(bwd_params, "num_stages", None)
            if ns is not None:
                req_dq_stages = int(ns)
                req_dkv_stages = int(ns)
            nw = getattr(bwd_params, "num_warps", None)
            if nw is not None:
                bwd_thr = 128 if int(nw) <= 4 else 256
                dq_threads = bwd_thr
                dkv_threads = bwd_thr
    dq_stages = _clamp_sm100_tmem_stages(dq_bm, dq_bn, head_dim, req_dq_stages, kind="dq")
    dkv_stages = _clamp_sm100_tmem_stages(dkv_bm, dkv_bn, head_dim, req_dkv_stages, kind="dkv")

    return (
        fwd_bm,
        fwd_bn,
        fwd_stages,
        fwd_threads,
        dq_bm,
        dq_bn,
        dq_stages,
        dq_threads,
        dkv_bm,
        dkv_bn,
        dkv_stages,
        dkv_threads,
    )


def _pass_configs_for_dtype(dtype) -> dict[str, bool] | None:
    """Enable TileLang fast-math (hardware SFU ``ex2.approx.ftz.f32``) for fp16/bf16."""
    if jnp.dtype(dtype) in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)):
        return _FAST_MATH_PASS_CONFIGS
    return None


def _pass_configs_for_lean_shape(
    dtype,
    *,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    block_m: int,
    block_n: int,
) -> dict[str, bool] | None:
    """Return pass configs for non-SM100-TMEM lean FA2 kernels, guarding unaligned SM100 TMA fallback."""
    base = _pass_configs_for_dtype(dtype)
    elem_bytes = int(jnp.dtype(dtype).itemsize)
    row_bytes = int(head_dim) * elem_bytes
    tma_unsafe = (
        row_bytes < 64
        or (int(head_dim) % 16) != 0
        or int(seq_len_q) < int(block_m)
        or int(seq_len_k) < int(block_n)
        or (int(seq_len_q) % int(block_m)) != 0
        or (int(seq_len_k) % int(block_n)) != 0
    )
    if not tma_unsafe:
        return base
    merged = dict(_NO_WS_TMA_PASS_CONFIGS)
    if base:
        merged.update(base)
    return merged


def _threads_from_warps(num_warps, default_threads: int = 128) -> int:
    """Convert a warp-count hint to TileLang CTA threads."""
    if num_warps is None:
        return default_threads
    return max(32, min(256, int(num_warps) * 32))


def _clamp_fwd_num_stages(block_m: int, block_n: int, head_dim: int, dtype, num_stages: int) -> int:
    """Clamp forward pipeline depth so SMEM stays safely within the active GPU's CTA budget."""
    elem_bytes = int(jnp.dtype(dtype).itemsize)
    budget = _get_smem_budget_bytes()
    stages = max(1, min(3, int(num_stages)))
    while stages > 1:
        smem = (block_m * head_dim + 2 * stages * block_n * head_dim + block_m * block_n) * elem_bytes
        if smem <= budget:
            break
        stages -= 1
    return stages


def _clamp_bwd_dkdv_num_stages(block_m: int, block_n: int, head_dim: int, dtype, num_stages: int) -> int:
    """Clamp lean ``dK/dV`` pipeline depth (single reused ``P_dS_shared`` + ``L/D`` SMEM)."""
    elem_bytes = int(jnp.dtype(dtype).itemsize)
    budget = _get_smem_budget_bytes()
    stages = max(1, min(3, int(num_stages)))
    while stages > 1:
        smem = (2 * block_n * head_dim + 2 * stages * block_m * head_dim + block_m * block_n) * elem_bytes + (
            8 * stages * block_m
        )
        if smem <= budget:
            break
        stages -= 1
    return stages


def _clamp_bwd_dq_num_stages(block_m: int, block_n: int, head_dim: int, dtype, num_stages: int) -> int:
    """Clamp lean ``dQ`` pipeline depth within the active GPU's CTA SMEM budget."""
    elem_bytes = int(jnp.dtype(dtype).itemsize)
    budget = _get_smem_budget_bytes()
    stages = max(1, min(3, int(num_stages)))
    while stages > 1:
        smem = (2 * block_m * head_dim + 2 * stages * block_n * head_dim + block_m * block_n) * elem_bytes + (
            8 * block_m
        )
        if smem <= budget:
            break
        stages -= 1
    return stages


def _clamp_bwd_num_stages(block_m: int, block_n: int, head_dim: int, dtype, num_stages: int) -> int:
    """Clamp full-path backward pipeline depth (separate ``P_shared`` and ``dS_shared``)."""
    elem_bytes = int(jnp.dtype(dtype).itemsize)
    budget = _get_smem_budget_bytes()
    stages = max(1, min(3, int(num_stages)))
    while stages > 1:
        smem_dkdv = (2 * block_n * head_dim + 2 * stages * block_m * head_dim + 2 * block_m * block_n) * elem_bytes
        smem_dq = (2 * block_m * head_dim + 2 * stages * block_n * head_dim + block_m * block_n) * elem_bytes
        if max(smem_dkdv, smem_dq) <= budget:
            break
        stages -= 1
    return stages


def _fit_tile_to_smem(
    block_m: int,
    block_n: int,
    head_dim: int,
    dtype,
    *,
    kind: str,
) -> tuple[int, int]:
    """Shrink ``(block_m, block_n)`` if even 1-stage SMEM exceeds the GPU budget."""
    elem_bytes = int(jnp.dtype(dtype).itemsize)
    budget = _get_smem_budget_bytes()
    bm, bn = int(block_m), int(block_n)

    def _smem_1(m_val: int, n_val: int) -> int:
        if kind == "fwd":
            return (m_val * head_dim + 2 * n_val * head_dim + m_val * n_val) * elem_bytes
        if kind == "dkdv":
            return (2 * n_val * head_dim + 2 * m_val * head_dim + m_val * n_val) * elem_bytes + 8 * m_val
        if kind == "dq":
            return (2 * m_val * head_dim + 2 * n_val * head_dim + m_val * n_val) * elem_bytes + 8 * m_val
        smem_dkdv = (2 * n_val * head_dim + 2 * m_val * head_dim + 2 * m_val * n_val) * elem_bytes
        smem_dq = (2 * m_val * head_dim + 2 * n_val * head_dim + m_val * n_val) * elem_bytes
        return max(smem_dkdv, smem_dq)

    while _smem_1(bm, bn) > budget and (bm > 16 or bn > 16):
        if bn >= bm and bn > 16:
            bn //= 2
        elif bm > 16:
            bm //= 2
        else:
            break
    return bm, bn


def _select_bwd_g_splits(batch: int, num_heads: int, num_kv_heads: int, seq_len_k: int, block_n: int) -> int:
    """Choose zero-atomic GQA head-group split count ``g_splits`` dividing ``H // HK``.

    At long context (e.g. ``S=131072, HK=2, BN=128`` -> 2,048 CTAs), returns
    ``1`` (single launch, zero partial buffers, zero reduction). At small/medium
    GQA sequences where ``ceildiv(NK, BN) * HK * B < 256``, splits ``G`` across
    disjoint CTA head subgroups so SM100 stays saturated without atomics.
    """
    gqa_ratio = num_heads // num_kv_heads
    if gqa_ratio <= 1:
        return 1
    num_k_blocks = (seq_len_k + block_n - 1) // block_n
    base_ctas = batch * num_kv_heads * num_k_blocks
    if base_ctas >= _MIN_DKDV_CTAS_FOR_NOSPLIT:
        return 1
    chosen = gqa_ratio
    for d in range(2, gqa_ratio + 1):
        if gqa_ratio % d == 0 and base_ctas * d >= _MIN_DKDV_CTAS_FOR_NOSPLIT:
            chosen = d
            break
    return chosen


def _get_fwd_sm100_tmem_ffi(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    softmax_scale: float,
    causal: bool,
    window: tuple[int, int] | None,
    dtype: jnp.dtype,
    block_m: int = 128,
    block_n: int = 128,
    num_stages: int = 2,
    threads: int = 256,
):
    """Build (and cache) the Blackwell SM100 TMEM + ``tcgen05`` forward FFI call."""
    safe_stages = _clamp_sm100_tmem_stages(block_m, block_n, head_dim, num_stages, kind="fwd")
    pass_configs = _pass_configs_for_dtype(dtype)
    win_key = None if window is None else (int(window[0]), int(window[1]))
    key = (
        "fwd_sm100_tmem",
        batch,
        num_heads,
        num_kv_heads,
        seq_len_q,
        seq_len_k,
        head_dim,
        int(block_m),
        int(block_n),
        int(safe_stages),
        int(threads),
        round(float(softmax_scale), 8),
        bool(causal),
        win_key,
        str(jnp.dtype(dtype)),
        bool(pass_configs),
    )
    with _CACHE_LOCK:
        cached = _FWD_SM100_TMEM_FFI_CACHE.get(key)
        if cached is not None:
            return cached

    prim = make_fwd_sm100_tmem_prim_func(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        block_m=int(block_m),
        block_n=int(block_n),
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        window=win_key,
        dtype=dtype,
        num_stages=int(safe_stages),
        threads=int(threads),
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((batch, seq_len_q, num_heads, head_dim), dtype),
            jax.ShapeDtypeStruct((batch, num_heads, seq_len_q), jnp.float32),
        ),
        pass_configs=pass_configs,
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _FWD_SM100_TMEM_FFI_CACHE[key] = ffi
    return ffi


def _get_bwd_dq_sm100_tmem_ffi(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    softmax_scale: float,
    causal: bool,
    window: tuple[int, int] | None,
    dtype: jnp.dtype,
    block_m: int = 128,
    block_n: int = 64,
    num_stages: int = 3,
    threads: int = 256,
):
    """Build (and cache) the Blackwell SM100 TMEM + ``tcgen05`` ``dQ`` backward FFI call."""
    safe_stages = _clamp_sm100_tmem_stages(block_m, block_n, head_dim, num_stages, kind="dq")
    pass_configs = _pass_configs_for_dtype(dtype)
    win_key = None if window is None else (int(window[0]), int(window[1]))
    key = (
        "dq_sm100_tmem",
        batch,
        num_heads,
        num_kv_heads,
        seq_len_q,
        seq_len_k,
        head_dim,
        int(block_m),
        int(block_n),
        int(safe_stages),
        int(threads),
        round(float(softmax_scale), 8),
        bool(causal),
        win_key,
        str(jnp.dtype(dtype)),
        bool(pass_configs),
    )
    with _CACHE_LOCK:
        cached = _BWD_DQ_SM100_TMEM_FFI_CACHE.get(key)
        if cached is not None:
            return cached

    prim = make_bwd_dq_sm100_tmem_prim_func(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        block_m=int(block_m),
        block_n=int(block_n),
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        window=win_key,
        dtype=dtype,
        num_stages=int(safe_stages),
        threads=int(threads),
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=jax.ShapeDtypeStruct((batch, seq_len_q, num_heads, head_dim), dtype),
        pass_configs=pass_configs,
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _BWD_DQ_SM100_TMEM_FFI_CACHE[key] = ffi
    return ffi


def _get_bwd_dkv_gqa_sm100_tmem_ffi(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    softmax_scale: float,
    causal: bool,
    window: tuple[int, int] | None,
    dtype: jnp.dtype,
    block_m: int = 64,
    block_n: int = 128,
    num_stages: int = 2,
    threads: int = 256,
    g_splits: int = 1,
):
    """Build (and cache) the Blackwell SM100 TMEM + ``tcgen05`` GQA ``dK/dV`` backward FFI call."""
    safe_stages = _clamp_sm100_tmem_stages(block_m, block_n, head_dim, num_stages, kind="dkv")
    pass_configs = _pass_configs_for_dtype(dtype)
    win_key = None if window is None else (int(window[0]), int(window[1]))
    gs = int(g_splits)
    key = (
        "dkv_gqa_sm100_tmem",
        batch,
        num_heads,
        num_kv_heads,
        seq_len_q,
        seq_len_k,
        head_dim,
        int(block_m),
        int(block_n),
        int(safe_stages),
        int(threads),
        gs,
        round(float(softmax_scale), 8),
        bool(causal),
        win_key,
        str(jnp.dtype(dtype)),
        bool(pass_configs),
    )
    with _CACHE_LOCK:
        cached = _BWD_DKV_SM100_TMEM_FFI_CACHE.get(key)
        if cached is not None:
            return cached

    if gs == 1:
        out_spec = (
            jax.ShapeDtypeStruct((batch, seq_len_k, num_kv_heads, head_dim), dtype),
            jax.ShapeDtypeStruct((batch, seq_len_k, num_kv_heads, head_dim), dtype),
        )
    else:
        out_spec = (
            jax.ShapeDtypeStruct((batch, num_kv_heads * gs, seq_len_k, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((batch, num_kv_heads * gs, seq_len_k, head_dim), jnp.float32),
        )

    prim = make_bwd_dkv_gqa_sm100_tmem_prim_func(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        block_m=int(block_m),
        block_n=int(block_n),
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        window=win_key,
        dtype=dtype,
        num_stages=int(safe_stages),
        threads=int(threads),
        g_splits=gs,
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=out_spec,
        pass_configs=pass_configs,
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _BWD_DKV_SM100_TMEM_FFI_CACHE[key] = ffi
    return ffi


def _get_bwd_zero_pair_ffi(*, num_rows: int, head_dim: int, anchor_dtype: jnp.dtype):
    """Build (and cache) the fused 2-output float32 zero-init FFI call for ``dK/dV``."""
    key = ("zero_pair_f32", int(num_rows), int(head_dim), str(jnp.dtype(anchor_dtype)))
    with _CACHE_LOCK:
        cached = _BWD_ZERO_PAIR_FFI_CACHE.get(key)
        if cached is not None:
            return cached

    prim = make_bwd_zero_pair_prim_func(
        num_rows=int(num_rows),
        head_dim=int(head_dim),
        anchor_dtype=anchor_dtype,
    )
    out_spec = jax.ShapeDtypeStruct((int(num_rows), int(head_dim)), jnp.float32)
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=(out_spec, out_spec),
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _BWD_ZERO_PAIR_FFI_CACHE[key] = ffi
    return ffi


def _get_bwd_scale_cast_dkv_ffi(
    *,
    num_rows: int,
    head_dim: int,
    softmax_scale: float,
    out_dtype: jnp.dtype,
):
    """Build (and cache) the fused ``fp32 -> ts`` scale+cast FFI call for ``dK`` & ``dV``."""
    key = (
        "scale_cast_dkv",
        int(num_rows),
        int(head_dim),
        round(float(softmax_scale), 8),
        str(jnp.dtype(out_dtype)),
    )
    with _CACHE_LOCK:
        cached = _BWD_SCALE_CAST_DKV_FFI_CACHE.get(key)
        if cached is not None:
            return cached

    prim = make_bwd_scale_cast_dkv_prim_func(
        num_rows=int(num_rows),
        head_dim=int(head_dim),
        softmax_scale=float(softmax_scale),
        out_dtype=out_dtype,
    )
    out_spec = jax.ShapeDtypeStruct((int(num_rows), int(head_dim)), out_dtype)
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=(out_spec, out_spec),
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _BWD_SCALE_CAST_DKV_FFI_CACHE[key] = ffi
    return ffi


def _get_bwd_fused_qstat_dqdkv_d256_sm100_tmem_ffi(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    softmax_scale: float,
    causal: bool,
    window: tuple[int, int] | None,
    dtype: jnp.dtype,
    block_m: int = 128,
    block_n: int = 64,
    threads: int = 256,
):
    """Build (and cache) the Q-stationary Fused 5-GEMM SM100 TMEM ``dQ+dK+dV`` FFI call for ``D = 256``."""
    pass_configs = _pass_configs_for_dtype(dtype)
    win_key = None if window is None else (int(window[0]), int(window[1]))
    key = (
        "fused_qstat_dqdkv_d256_sm100_tmem",
        batch,
        num_heads,
        num_kv_heads,
        seq_len_q,
        seq_len_k,
        head_dim,
        int(block_m),
        int(block_n),
        int(threads),
        round(float(softmax_scale), 8),
        bool(causal),
        win_key,
        str(jnp.dtype(dtype)),
        bool(pass_configs),
    )
    with _CACHE_LOCK:
        cached = _BWD_FUSED_QSTAT_D256_SM100_TMEM_FFI_CACHE.get(key)
        if cached is not None:
            return cached

    dq_spec = jax.ShapeDtypeStruct((batch, seq_len_q, num_heads, head_dim), dtype)
    dkv_spec = jax.ShapeDtypeStruct((batch, seq_len_k, num_kv_heads, head_dim), jnp.float32)

    prim = make_bwd_fused_qstat_dqdkv_d256_sm100_tmem_prim_func(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        block_m=int(block_m),
        block_n=int(block_n),
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        window=win_key,
        dtype=dtype,
        threads=int(threads),
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=(dq_spec, dkv_spec, dkv_spec),
        input_output_aliases={6: 1, 7: 2},
        pass_configs=pass_configs,
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _BWD_FUSED_QSTAT_D256_SM100_TMEM_FFI_CACHE[key] = ffi
    return ffi


def _get_bwd_zero_dq_ffi(*, num_rows: int, head_dim: int, anchor_dtype: jnp.dtype):
    """Build (and cache) the vectorized 2D float32 zero-init FFI call for fused ``dQ``."""
    key = ("zero_dq_f32", int(num_rows), int(head_dim), str(jnp.dtype(anchor_dtype)))
    with _CACHE_LOCK:
        cached = _BWD_ZERO_DQ_FFI_CACHE.get(key)
        if cached is not None:
            return cached

    prim = make_bwd_zero_dq_prim_func(
        num_rows=int(num_rows),
        head_dim=int(head_dim),
        anchor_dtype=anchor_dtype,
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=jax.ShapeDtypeStruct((int(num_rows), int(head_dim)), jnp.float32),
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _BWD_ZERO_DQ_FFI_CACHE[key] = ffi
    return ffi


def _get_bwd_scale_cast_dq_ffi(
    *,
    num_rows: int,
    head_dim: int,
    softmax_scale: float,
    out_dtype: jnp.dtype,
):
    """Build (and cache) the vectorized 2D ``fp32 -> ts`` scale+cast FFI call for fused ``dQ``."""
    key = (
        "scale_cast_dq",
        int(num_rows),
        int(head_dim),
        round(float(softmax_scale), 8),
        str(jnp.dtype(out_dtype)),
    )
    with _CACHE_LOCK:
        cached = _BWD_SCALE_CAST_DQ_FFI_CACHE.get(key)
        if cached is not None:
            return cached

    prim = make_bwd_scale_cast_dq_prim_func(
        num_rows=int(num_rows),
        head_dim=int(head_dim),
        softmax_scale=float(softmax_scale),
        out_dtype=out_dtype,
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=jax.ShapeDtypeStruct((int(num_rows), int(head_dim)), out_dtype),
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _BWD_SCALE_CAST_DQ_FFI_CACHE[key] = ffi
    return ffi


def _get_bwd_fused_dqdkv_gqa_sm100_tmem_ffi(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    softmax_scale: float,
    causal: bool,
    window: tuple[int, int] | None,
    dtype: jnp.dtype,
    block_m: int = 64,
    block_n: int = 128,
    num_stages: int = 2,
    threads: int = 256,
    g_splits: int = 1,
):
    """Build (and cache) the Blackwell SM100 TMEM + ``tcgen05`` Fused 5-GEMM ``dQ+dKV`` FFI call."""
    safe_stages = _clamp_sm100_tmem_stages(block_m, block_n, head_dim, num_stages, kind="dkv")
    pass_configs = _pass_configs_for_dtype(dtype)
    win_key = None if window is None else (int(window[0]), int(window[1]))
    gs = int(g_splits)
    key = (
        "fused_dqdkv_gqa_sm100_tmem",
        batch,
        num_heads,
        num_kv_heads,
        seq_len_q,
        seq_len_k,
        head_dim,
        int(block_m),
        int(block_n),
        int(safe_stages),
        int(threads),
        gs,
        round(float(softmax_scale), 8),
        bool(causal),
        win_key,
        str(jnp.dtype(dtype)),
        bool(pass_configs),
    )
    with _CACHE_LOCK:
        cached = _BWD_FUSED_DQDKV_SM100_TMEM_FFI_CACHE.get(key)
        if cached is not None:
            return cached

    dq_spec = jax.ShapeDtypeStruct((batch, seq_len_q, num_heads, head_dim), jnp.float32)
    if gs == 1:
        dk_spec = jax.ShapeDtypeStruct((batch, seq_len_k, num_kv_heads, head_dim), dtype)
        dv_spec = jax.ShapeDtypeStruct((batch, seq_len_k, num_kv_heads, head_dim), dtype)
    else:
        dk_spec = jax.ShapeDtypeStruct((batch, num_kv_heads * gs, seq_len_k, head_dim), jnp.float32)
        dv_spec = jax.ShapeDtypeStruct((batch, num_kv_heads * gs, seq_len_k, head_dim), jnp.float32)

    prim = make_bwd_fused_dqdkv_gqa_sm100_tmem_prim_func(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        block_m=int(block_m),
        block_n=int(block_n),
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        window=win_key,
        dtype=dtype,
        num_stages=int(safe_stages),
        threads=int(threads),
        g_splits=gs,
    )
    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=(dq_spec, dk_spec, dv_spec),
        input_output_aliases={6: 0},
        pass_configs=pass_configs,
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )
    with _CACHE_LOCK:
        _BWD_FUSED_DQDKV_SM100_TMEM_FFI_CACHE[key] = ffi
    return ffi


def _get_fwd_ffi(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    softmax_scale: float,
    causal: bool,
    dtype: jnp.dtype,
    block_m: int | None = None,
    block_n: int | None = None,
    num_stages: int = 3,
    threads: int = 128,
):
    default_m, default_n = _DEFAULT_FWD_BLOCK_M, _DEFAULT_FWD_BLOCK_N
    block_m = default_m if block_m is None else int(block_m)
    block_n = default_n if block_n is None else int(block_n)
    block_m, block_n = _fit_tile_to_smem(block_m, block_n, head_dim, dtype, kind="fwd")
    safe_stages = _clamp_fwd_num_stages(block_m, block_n, head_dim, dtype, num_stages)
    pass_configs = _pass_configs_for_lean_shape(
        dtype,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        block_m=block_m,
        block_n=block_n,
    )
    key = (
        "fwd_bshd",
        batch,
        num_heads,
        num_kv_heads,
        seq_len_q,
        seq_len_k,
        head_dim,
        block_m,
        block_n,
        int(safe_stages),
        int(threads),
        round(float(softmax_scale), 8),
        bool(causal),
        str(jnp.dtype(dtype)),
        tuple(sorted(pass_configs.items())) if pass_configs else (),
    )
    with _CACHE_LOCK:
        cached = _FWD_FFI_CACHE.get(key)
        if cached is not None:
            return cached, block_m, block_n

    out_spec = (
        jax.ShapeDtypeStruct((batch, seq_len_q, num_heads, head_dim), dtype),
        jax.ShapeDtypeStruct((batch, num_heads, seq_len_q), jnp.float32),
    )

    prim = make_fwd_prim_func(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        block_m=block_m,
        block_n=block_n,
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        dtype=dtype,
        num_stages=int(safe_stages),
        threads=int(threads),
    )

    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=out_spec,
        pass_configs=pass_configs,
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )

    with _CACHE_LOCK:
        _FWD_FFI_CACHE[key] = ffi
    return ffi, block_m, block_n


def _get_bwd_pre_ffi(
    *,
    batch: int,
    num_heads: int,
    seq_len_q: int,
    head_dim: int,
    dtype: jnp.dtype,
    block_m: int | None = None,
    threads: int = 128,
):
    default_m = 32 if head_dim > 128 else 64
    block_m = default_m if block_m is None else min(int(block_m), default_m)
    pre_threads = 128
    key = ("pre_bshd", batch, num_heads, seq_len_q, head_dim, block_m, pre_threads, str(jnp.dtype(dtype)))
    with _CACHE_LOCK:
        cached = _BWD_PRE_FFI_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_bwd_preprocess_prim_func(
            batch=batch,
            num_heads=num_heads,
            seq_len_q=seq_len_q,
            head_dim=head_dim,
            block_m=block_m,
            dtype=dtype,
            threads=pre_threads,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, num_heads, seq_len_q), jnp.float32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_PRE_FFI_CACHE[key] = ffi
        return ffi


def _get_bwd_dkdv_ffi(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    softmax_scale: float,
    causal: bool,
    dtype: jnp.dtype,
    block_m: int | None = None,
    block_n: int | None = None,
    num_stages: int = 3,
    threads: int = 256,
    g_splits: int = 1,
):
    default_m, default_n = _DEFAULT_BWD_BLOCK_M, _DEFAULT_BWD_BLOCK_N
    block_m = default_m if block_m is None else int(block_m)
    block_n = default_n if block_n is None else int(block_n)
    block_m, block_n = _fit_tile_to_smem(block_m, block_n, head_dim, dtype, kind="dkdv")
    safe_stages = _clamp_bwd_dkdv_num_stages(block_m, block_n, head_dim, dtype, num_stages)
    pass_configs = _pass_configs_for_lean_shape(
        dtype,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        block_m=block_m,
        block_n=block_n,
    )
    gs = int(g_splits)
    key = (
        "dkdv_bshd",
        batch,
        num_heads,
        num_kv_heads,
        seq_len_q,
        seq_len_k,
        head_dim,
        block_m,
        block_n,
        int(safe_stages),
        int(threads),
        gs,
        round(float(softmax_scale), 8),
        bool(causal),
        str(jnp.dtype(dtype)),
        tuple(sorted(pass_configs.items())) if pass_configs else (),
    )
    with _CACHE_LOCK:
        cached = _BWD_DKDV_FFI_CACHE.get(key)
        if cached is not None:
            return cached

    if gs == 1:
        out_spec = (
            jax.ShapeDtypeStruct((batch, seq_len_k, num_kv_heads, head_dim), dtype),
            jax.ShapeDtypeStruct((batch, seq_len_k, num_kv_heads, head_dim), dtype),
        )
    else:
        out_spec = (
            jax.ShapeDtypeStruct((batch, num_kv_heads * gs, seq_len_k, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((batch, num_kv_heads * gs, seq_len_k, head_dim), jnp.float32),
        )

    prim = make_bwd_dkdv_prim_func(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        block_m=block_m,
        block_n=block_n,
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        dtype=dtype,
        num_stages=int(safe_stages),
        threads=int(threads),
        g_splits=gs,
    )

    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=out_spec,
        pass_configs=pass_configs,
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )

    with _CACHE_LOCK:
        _BWD_DKDV_FFI_CACHE[key] = ffi
    return ffi


def _get_bwd_reduce_dkdv_ffi(
    *,
    batch: int,
    num_kv_heads: int,
    g_splits: int,
    seq_len_k: int,
    head_dim: int,
    dtype: jnp.dtype,
):
    block_n = 32 if head_dim > 128 else 64
    key = ("reduce_dkdv_bshd", batch, num_kv_heads, int(g_splits), seq_len_k, head_dim, block_n, str(jnp.dtype(dtype)))
    with _CACHE_LOCK:
        cached = _BWD_REDUCE_DKDV_FFI_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_bwd_reduce_dkdv_prim_func(
            batch=batch,
            num_kv_heads=num_kv_heads,
            g_splits=int(g_splits),
            seq_len_k=seq_len_k,
            head_dim=head_dim,
            dtype=dtype,
            block_n=block_n,
            threads=128,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, seq_len_k, num_kv_heads, head_dim), dtype),
                jax.ShapeDtypeStruct((batch, seq_len_k, num_kv_heads, head_dim), dtype),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_REDUCE_DKDV_FFI_CACHE[key] = ffi
        return ffi


def _get_bwd_dq_ffi(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    softmax_scale: float,
    causal: bool,
    dtype: jnp.dtype,
    block_m: int | None = None,
    block_n: int | None = None,
    num_stages: int = 3,
    threads: int = 256,
):
    default_m, default_n = _DEFAULT_BWD_BLOCK_M, _DEFAULT_BWD_BLOCK_N
    block_m = default_m if block_m is None else int(block_m)
    block_n = default_n if block_n is None else int(block_n)
    block_m, block_n = _fit_tile_to_smem(block_m, block_n, head_dim, dtype, kind="dq")
    safe_stages = _clamp_bwd_dq_num_stages(block_m, block_n, head_dim, dtype, num_stages)
    pass_configs = _pass_configs_for_lean_shape(
        dtype,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        block_m=block_m,
        block_n=block_n,
    )
    key = (
        "dq_bshd",
        batch,
        num_heads,
        num_kv_heads,
        seq_len_q,
        seq_len_k,
        head_dim,
        block_m,
        block_n,
        int(safe_stages),
        int(threads),
        round(float(softmax_scale), 8),
        bool(causal),
        str(jnp.dtype(dtype)),
        tuple(sorted(pass_configs.items())) if pass_configs else (),
    )
    with _CACHE_LOCK:
        cached = _BWD_DQ_FFI_CACHE.get(key)
        if cached is not None:
            return cached

    out_spec = jax.ShapeDtypeStruct((batch, seq_len_q, num_heads, head_dim), dtype)

    prim = make_bwd_dq_prim_func(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        block_m=block_m,
        block_n=block_n,
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        dtype=dtype,
        num_stages=int(safe_stages),
        threads=int(threads),
    )

    ffi = build_tilelang_call(
        prim,
        output_shape_dtype=out_spec,
        pass_configs=pass_configs,
        compile_flags=_DEFAULT_COMPILE_FLAGS,
    )

    with _CACHE_LOCK:
        _BWD_DQ_FFI_CACHE[key] = ffi
    return ffi


def _get_fwd_ffi_full(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    softmax_scale: float,
    causal: bool,
    logits_soft_cap: float | None,
    normalize_output: bool,
    block_m: int,
    block_n: int,
    dtype: jnp.dtype,
    bias_shape: tuple[int, int, int, int],
    bias_dtype,
    use_bias: bool,
    mask_shape: tuple[int, int, int, int],
    mask_dtype,
    use_mask: bool,
    q_segment_shape: tuple[int, int],
    q_segment_dtype,
    kv_segment_shape: tuple[int, int],
    kv_segment_dtype,
    use_segments: bool,
    softmax_aux_shape: tuple[int, int],
    softmax_aux_dtype,
    use_softmax_aux: bool,
    window: tuple[int, int] | None,
    dropout_prob: float,
    num_stages: int = 2,
    threads: int = 128,
):
    """Build (and cache) the feature-complete forward FFI call."""
    safe_stages = _clamp_fwd_num_stages(block_m, block_n, head_dim, dtype, num_stages)
    key = (
        "fwd_full",
        batch,
        num_heads,
        num_kv_heads,
        seq_len_q,
        seq_len_k,
        head_dim,
        round(float(softmax_scale), 8),
        bool(causal),
        None if logits_soft_cap is None else round(float(logits_soft_cap), 8),
        bool(normalize_output),
        block_m,
        block_n,
        int(safe_stages),
        int(threads),
        str(jnp.dtype(dtype)),
        tuple(bias_shape),
        str(jnp.dtype(bias_dtype)),
        bool(use_bias),
        tuple(mask_shape),
        str(jnp.dtype(mask_dtype)),
        bool(use_mask),
        tuple(q_segment_shape),
        str(jnp.dtype(q_segment_dtype)),
        tuple(kv_segment_shape),
        str(jnp.dtype(kv_segment_dtype)),
        bool(use_segments),
        tuple(softmax_aux_shape),
        str(jnp.dtype(softmax_aux_dtype)),
        bool(use_softmax_aux),
        None if window is None else tuple(int(x) for x in window),
        round(float(dropout_prob), 8),
    )
    with _CACHE_LOCK:
        cached = _FWD_FULL_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_fwd_prim_func_full(
            batch=batch,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            seq_len_q=seq_len_q,
            seq_len_k=seq_len_k,
            head_dim=head_dim,
            block_m=block_m,
            block_n=block_n,
            softmax_scale=float(softmax_scale),
            causal=bool(causal),
            dtype=dtype,
            bias_shape=tuple(bias_shape),
            bias_dtype=bias_dtype,
            use_bias=bool(use_bias),
            mask_shape=tuple(mask_shape),
            mask_dtype=mask_dtype,
            use_mask=bool(use_mask),
            q_segment_shape=tuple(q_segment_shape),
            q_segment_dtype=q_segment_dtype,
            kv_segment_shape=tuple(kv_segment_shape),
            kv_segment_dtype=kv_segment_dtype,
            use_segments=bool(use_segments),
            softmax_aux_shape=tuple(softmax_aux_shape),
            softmax_aux_dtype=softmax_aux_dtype,
            use_softmax_aux=bool(use_softmax_aux),
            window=window,
            dropout_prob=float(dropout_prob),
            logits_soft_cap=logits_soft_cap,
            normalize_output=bool(normalize_output),
            num_stages=int(safe_stages),
            threads=int(threads),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, num_heads, seq_len_q, head_dim), dtype),
                jax.ShapeDtypeStruct((batch, num_heads, seq_len_q), jnp.float32),
                jax.ShapeDtypeStruct((batch, num_heads, seq_len_q), jnp.float32),
                jax.ShapeDtypeStruct((batch, num_heads, seq_len_q), jnp.float32),
            ),
            pass_configs=_NO_WS_TMA_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FWD_FULL_CACHE[key] = ffi
        return ffi


def _get_bwd_dkdv_ffi_full(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    softmax_scale: float,
    causal: bool,
    logits_soft_cap: float | None,
    normalize_output: bool,
    block_m: int,
    block_n: int,
    dtype: jnp.dtype,
    bias_shape: tuple[int, int, int, int],
    bias_dtype,
    use_bias: bool,
    mask_shape: tuple[int, int, int, int],
    mask_dtype,
    use_mask: bool,
    q_segment_shape: tuple[int, int],
    q_segment_dtype,
    kv_segment_shape: tuple[int, int],
    kv_segment_dtype,
    use_segments: bool,
    window: tuple[int, int] | None,
    dropout_prob: float,
    num_stages: int = 2,
    threads: int = 128,
):
    """Build (and cache) the feature-complete dK/dV backward FFI call."""
    safe_stages = _clamp_bwd_num_stages(block_m, block_n, head_dim, dtype, num_stages)
    key = (
        "dkdv_full",
        batch,
        num_heads,
        num_kv_heads,
        seq_len_q,
        seq_len_k,
        head_dim,
        round(float(softmax_scale), 8),
        bool(causal),
        None if logits_soft_cap is None else round(float(logits_soft_cap), 8),
        bool(normalize_output),
        block_m,
        block_n,
        int(safe_stages),
        int(threads),
        str(jnp.dtype(dtype)),
        tuple(bias_shape),
        str(jnp.dtype(bias_dtype)),
        bool(use_bias),
        tuple(mask_shape),
        str(jnp.dtype(mask_dtype)),
        bool(use_mask),
        tuple(q_segment_shape),
        str(jnp.dtype(q_segment_dtype)),
        tuple(kv_segment_shape),
        str(jnp.dtype(kv_segment_dtype)),
        bool(use_segments),
        None if window is None else tuple(int(x) for x in window),
        round(float(dropout_prob), 8),
    )
    with _CACHE_LOCK:
        cached = _BWD_DKDV_FULL_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_bwd_dkdv_prim_func_full(
            batch=batch,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            seq_len_q=seq_len_q,
            seq_len_k=seq_len_k,
            head_dim=head_dim,
            block_m=block_m,
            block_n=block_n,
            softmax_scale=float(softmax_scale),
            causal=bool(causal),
            dtype=dtype,
            bias_shape=tuple(bias_shape),
            bias_dtype=bias_dtype,
            use_bias=bool(use_bias),
            mask_shape=tuple(mask_shape),
            mask_dtype=mask_dtype,
            use_mask=bool(use_mask),
            q_segment_shape=tuple(q_segment_shape),
            q_segment_dtype=q_segment_dtype,
            kv_segment_shape=tuple(kv_segment_shape),
            kv_segment_dtype=kv_segment_dtype,
            use_segments=bool(use_segments),
            window=window,
            dropout_prob=float(dropout_prob),
            logits_soft_cap=logits_soft_cap,
            normalize_output=bool(normalize_output),
            num_stages=int(safe_stages),
            threads=int(threads),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, num_kv_heads, seq_len_k, head_dim), jnp.float32),
                jax.ShapeDtypeStruct((batch, num_kv_heads, seq_len_k, head_dim), jnp.float32),
            ),
            pass_configs=_NO_WS_TMA_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DKDV_FULL_CACHE[key] = ffi
        return ffi


def _get_bwd_dq_ffi_full(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim: int,
    softmax_scale: float,
    causal: bool,
    logits_soft_cap: float | None,
    normalize_output: bool,
    block_m: int,
    block_n: int,
    dtype: jnp.dtype,
    bias_shape: tuple[int, int, int, int],
    bias_dtype,
    use_bias: bool,
    mask_shape: tuple[int, int, int, int],
    mask_dtype,
    use_mask: bool,
    q_segment_shape: tuple[int, int],
    q_segment_dtype,
    kv_segment_shape: tuple[int, int],
    kv_segment_dtype,
    use_segments: bool,
    window: tuple[int, int] | None,
    dropout_prob: float,
    num_stages: int = 2,
    threads: int = 128,
):
    """Build (and cache) the feature-complete dQ backward FFI call."""
    safe_stages = _clamp_bwd_num_stages(block_m, block_n, head_dim, dtype, num_stages)
    key = (
        "dq_full",
        batch,
        num_heads,
        num_kv_heads,
        seq_len_q,
        seq_len_k,
        head_dim,
        round(float(softmax_scale), 8),
        bool(causal),
        None if logits_soft_cap is None else round(float(logits_soft_cap), 8),
        bool(normalize_output),
        block_m,
        block_n,
        int(safe_stages),
        int(threads),
        str(jnp.dtype(dtype)),
        tuple(bias_shape),
        str(jnp.dtype(bias_dtype)),
        bool(use_bias),
        tuple(mask_shape),
        str(jnp.dtype(mask_dtype)),
        bool(use_mask),
        tuple(q_segment_shape),
        str(jnp.dtype(q_segment_dtype)),
        tuple(kv_segment_shape),
        str(jnp.dtype(kv_segment_dtype)),
        bool(use_segments),
        None if window is None else tuple(int(x) for x in window),
        round(float(dropout_prob), 8),
    )
    with _CACHE_LOCK:
        cached = _BWD_DQ_FULL_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_bwd_dq_prim_func_full(
            batch=batch,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            seq_len_q=seq_len_q,
            seq_len_k=seq_len_k,
            head_dim=head_dim,
            block_m=block_m,
            block_n=block_n,
            softmax_scale=float(softmax_scale),
            causal=bool(causal),
            dtype=dtype,
            bias_shape=tuple(bias_shape),
            bias_dtype=bias_dtype,
            use_bias=bool(use_bias),
            mask_shape=tuple(mask_shape),
            mask_dtype=mask_dtype,
            use_mask=bool(use_mask),
            q_segment_shape=tuple(q_segment_shape),
            q_segment_dtype=q_segment_dtype,
            kv_segment_shape=tuple(kv_segment_shape),
            kv_segment_dtype=kv_segment_dtype,
            use_segments=bool(use_segments),
            window=window,
            dropout_prob=float(dropout_prob),
            logits_soft_cap=logits_soft_cap,
            normalize_output=bool(normalize_output),
            num_stages=int(safe_stages),
            threads=int(threads),
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, num_heads, seq_len_q, head_dim), dtype),
            pass_configs=_NO_WS_TMA_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DQ_FULL_CACHE[key] = ffi
        return ffi


def _to_bhnd(x: jax.Array) -> jax.Array:
    """``(B, N, H, D) -> (B, H, N, D)``."""
    return jnp.transpose(x, (0, 2, 1, 3))


def _to_bnhd(x: jax.Array) -> jax.Array:
    """Transpose ``(B, H, N, D)`` to public ``(B, N, H, D)`` layout."""
    return jnp.transpose(x, (0, 2, 1, 3))


def _flash_attention_sm100_tmem_fwd_only(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    softmax_scale: float,
    causal: bool,
    window: tuple[int, int] | None,
    fwd_block_m: int,
    fwd_block_n: int,
    fwd_num_stages: int,
    fwd_threads: int,
):
    """Blackwell SM100 TMEM + ``tcgen05`` forward-only entry point (native BSHD). Returns ``(O, L)``."""
    batch, seq_len_q, num_heads, head_dim = q.shape
    _, seq_len_k, num_kv_heads, _ = k.shape
    ffi = _get_fwd_sm100_tmem_ffi(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        window=window,
        dtype=q.dtype,
        block_m=fwd_block_m,
        block_n=fwd_block_n,
        num_stages=fwd_num_stages,
        threads=fwd_threads,
    )
    return ffi(q, k, v)


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(3, 18)))
def _flash_attention_sm100_tmem_core(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    softmax_scale: float,
    causal: bool,
    window: tuple[int, int] | None,
    fwd_block_m: int,
    fwd_block_n: int,
    fwd_num_stages: int,
    fwd_threads: int,
    dq_block_m: int,
    dq_block_n: int,
    dq_num_stages: int,
    dq_threads: int,
    dkv_block_m: int,
    dkv_block_n: int,
    dkv_num_stages: int,
    dkv_threads: int,
) -> jax.Array:
    """Blackwell SM100 TMEM + ``tcgen05`` differentiable core on public BSHD (zero transposes)."""
    _ = dq_block_m, dq_block_n, dq_num_stages, dq_threads, dkv_block_m, dkv_block_n, dkv_num_stages, dkv_threads
    o, _ = _flash_attention_sm100_tmem_fwd_only(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        window=window,
        fwd_block_m=fwd_block_m,
        fwd_block_n=fwd_block_n,
        fwd_num_stages=fwd_num_stages,
        fwd_threads=fwd_threads,
    )
    return o


def _fwd_sm100_tmem_vjp(
    q,
    k,
    v,
    softmax_scale,
    causal,
    window,
    fwd_block_m,
    fwd_block_n,
    fwd_num_stages,
    fwd_threads,
    dq_block_m,
    dq_block_n,
    dq_num_stages,
    dq_threads,
    dkv_block_m,
    dkv_block_n,
    dkv_num_stages,
    dkv_threads,
):
    _ = dq_block_m, dq_block_n, dq_num_stages, dq_threads, dkv_block_m, dkv_block_n, dkv_num_stages, dkv_threads
    o, lse = _flash_attention_sm100_tmem_fwd_only(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        window=window,
        fwd_block_m=fwd_block_m,
        fwd_block_n=fwd_block_n,
        fwd_num_stages=fwd_num_stages,
        fwd_threads=fwd_threads,
    )
    o = jax.ad_checkpoint.checkpoint_name(o, "attn_fwd_out")
    lse = jax.ad_checkpoint.checkpoint_name(lse, "attn_fwd_lse")
    return o, (q, k, v, o, lse)


def _bwd_sm100_tmem_vjp(
    softmax_scale,
    causal,
    window,
    fwd_block_m,
    fwd_block_n,
    fwd_num_stages,
    fwd_threads,
    dq_block_m,
    dq_block_n,
    dq_num_stages,
    dq_threads,
    dkv_block_m,
    dkv_block_n,
    dkv_num_stages,
    dkv_threads,
    residual,
    dO,
):
    _ = fwd_block_m, fwd_block_n, fwd_num_stages, fwd_threads
    q, k, v, o, lse = residual
    batch, seq_len_q, num_heads, head_dim = q.shape
    _, seq_len_k, num_kv_heads, _ = k.shape

    pre = _get_bwd_pre_ffi(
        batch=batch,
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        head_dim=head_dim,
        dtype=q.dtype,
        block_m=dq_block_m,
        threads=dq_threads,
    )
    delta = pre(o, dO)

    if head_dim == 256:
        # Q-stationary Fused 5-GEMM dQ+dK+dV: keeps Q/dO in SMEM and L/Delta in
        # registers while streaming compact L2-resident K/V and writing dK/dV via
        # coalesced 128B staggered L2 atomics (cuts 7-8 GEMMs -> 5 GEMMs, -37.5%).
        num_kv_rows = batch * seq_len_k * num_kv_heads
        anchor = q.reshape(-1)[:1]
        dk_zero_2d, dv_zero_2d = _get_bwd_zero_pair_ffi(
            num_rows=num_kv_rows,
            head_dim=head_dim,
            anchor_dtype=q.dtype,
        )(anchor)
        kv_shape = (batch, seq_len_k, num_kv_heads, head_dim)
        fused_d256 = _get_bwd_fused_qstat_dqdkv_d256_sm100_tmem_ffi(
            batch=batch,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            seq_len_q=seq_len_q,
            seq_len_k=seq_len_k,
            head_dim=head_dim,
            softmax_scale=float(softmax_scale),
            causal=bool(causal),
            window=window,
            dtype=q.dtype,
            block_m=dq_block_m,
            block_n=dq_block_n,
            threads=dq_threads,
        )
        dq, dk_fp32, dv_fp32 = fused_d256(
            q,
            k,
            v,
            dO,
            lse,
            delta,
            dk_zero_2d.reshape(kv_shape),
            dv_zero_2d.reshape(kv_shape),
        )
        dk_2d, dv_2d = _get_bwd_scale_cast_dkv_ffi(
            num_rows=num_kv_rows,
            head_dim=head_dim,
            softmax_scale=float(softmax_scale),
            out_dtype=q.dtype,
        )(dk_fp32.reshape(num_kv_rows, head_dim), dv_fp32.reshape(num_kv_rows, head_dim))
        return dq, dk_2d.reshape(kv_shape), dv_2d.reshape(kv_shape)

    g_splits = _select_sm100_bwd_g_splits(batch, num_heads, num_kv_heads, seq_len_k, dkv_block_n)
    dkv = _get_bwd_dkv_gqa_sm100_tmem_ffi(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        window=window,
        dtype=q.dtype,
        block_m=dkv_block_m,
        block_n=dkv_block_n,
        num_stages=dkv_num_stages,
        threads=dkv_threads,
        g_splits=g_splits,
    )
    dk_raw, dv_raw = dkv(q, k, v, dO, lse, delta)

    if g_splits == 1:
        dk, dv = dk_raw, dv_raw
    else:
        reduce_dkdv = _get_bwd_reduce_dkdv_ffi(
            batch=batch,
            num_kv_heads=num_kv_heads,
            g_splits=g_splits,
            seq_len_k=seq_len_k,
            head_dim=head_dim,
            dtype=q.dtype,
        )
        dk, dv = reduce_dkdv(dk_raw, dv_raw)

    dq_kernel = _get_bwd_dq_sm100_tmem_ffi(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        window=window,
        dtype=q.dtype,
        block_m=dq_block_m,
        block_n=dq_block_n,
        num_stages=dq_num_stages,
        threads=dq_threads,
    )
    dq = dq_kernel(q, k, v, dO, lse, delta)

    return dq, dk, dv


_flash_attention_sm100_tmem_core.defvjp(_fwd_sm100_tmem_vjp, _bwd_sm100_tmem_vjp)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13))
def _flash_attention_sm100_tmem_fused_bwd_core(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    softmax_scale: float,
    causal: bool,
    window: tuple[int, int] | None,
    fwd_block_m: int,
    fwd_block_n: int,
    fwd_num_stages: int,
    fwd_threads: int,
    bwd_block_m: int,
    bwd_block_n: int,
    bwd_num_stages: int,
    bwd_threads: int,
) -> jax.Array:
    """Blackwell SM100 TMEM forward + Fused 5-GEMM GQA ``dQ+dKV`` backward."""
    _ = bwd_block_m, bwd_block_n, bwd_num_stages, bwd_threads
    o, _ = _flash_attention_sm100_tmem_fwd_only(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        window=window,
        fwd_block_m=fwd_block_m,
        fwd_block_n=fwd_block_n,
        fwd_num_stages=fwd_num_stages,
        fwd_threads=fwd_threads,
    )
    return o


def _fwd_sm100_tmem_fused_bwd_vjp(
    q,
    k,
    v,
    softmax_scale,
    causal,
    window,
    fwd_block_m,
    fwd_block_n,
    fwd_num_stages,
    fwd_threads,
    bwd_block_m,
    bwd_block_n,
    bwd_num_stages,
    bwd_threads,
):
    _ = bwd_block_m, bwd_block_n, bwd_num_stages, bwd_threads
    o, lse = _flash_attention_sm100_tmem_fwd_only(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        window=window,
        fwd_block_m=fwd_block_m,
        fwd_block_n=fwd_block_n,
        fwd_num_stages=fwd_num_stages,
        fwd_threads=fwd_threads,
    )
    o = jax.ad_checkpoint.checkpoint_name(o, "attn_fwd_out")
    lse = jax.ad_checkpoint.checkpoint_name(lse, "attn_fwd_lse")
    return o, (q, k, v, o, lse)


def _bwd_sm100_tmem_fused_bwd_vjp(
    softmax_scale,
    causal,
    window,
    fwd_block_m,
    fwd_block_n,
    fwd_num_stages,
    fwd_threads,
    bwd_block_m,
    bwd_block_n,
    bwd_num_stages,
    bwd_threads,
    residual,
    dO,
):
    _ = fwd_block_m, fwd_block_n, fwd_num_stages, fwd_threads
    q, k, v, o, lse = residual
    batch, seq_len_q, num_heads, head_dim = q.shape
    _, seq_len_k, num_kv_heads, _ = k.shape

    pre = _get_bwd_pre_ffi(
        batch=batch,
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        head_dim=head_dim,
        dtype=q.dtype,
        block_m=bwd_block_m,
        threads=bwd_threads,
    )
    delta = pre(o, dO)

    num_q_rows = batch * seq_len_q * num_heads
    anchor = q.reshape(-1)[:1]
    dq_zero = _get_bwd_zero_dq_ffi(num_rows=num_q_rows, head_dim=head_dim, anchor_dtype=q.dtype)(anchor).reshape(
        batch, seq_len_q, num_heads, head_dim
    )

    g_splits = _select_sm100_bwd_g_splits(batch, num_heads, num_kv_heads, seq_len_k, bwd_block_n)
    fused_bwd = _get_bwd_fused_dqdkv_gqa_sm100_tmem_ffi(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        window=window,
        dtype=q.dtype,
        block_m=bwd_block_m,
        block_n=bwd_block_n,
        num_stages=bwd_num_stages,
        threads=bwd_threads,
        g_splits=g_splits,
    )
    dq_fp32, dk_raw, dv_raw = fused_bwd(q, k, v, dO, lse, delta, dq_zero)

    dq = _get_bwd_scale_cast_dq_ffi(
        num_rows=num_q_rows,
        head_dim=head_dim,
        softmax_scale=float(softmax_scale),
        out_dtype=q.dtype,
    )(dq_fp32.reshape(num_q_rows, head_dim)).reshape(batch, seq_len_q, num_heads, head_dim)

    if g_splits == 1:
        dk, dv = dk_raw, dv_raw
    else:
        reduce_dkdv = _get_bwd_reduce_dkdv_ffi(
            batch=batch,
            num_kv_heads=num_kv_heads,
            g_splits=g_splits,
            seq_len_k=seq_len_k,
            head_dim=head_dim,
            dtype=q.dtype,
        )
        dk, dv = reduce_dkdv(dk_raw, dv_raw)

    return dq, dk, dv


_flash_attention_sm100_tmem_fused_bwd_core.defvjp(_fwd_sm100_tmem_fused_bwd_vjp, _bwd_sm100_tmem_fused_bwd_vjp)


def flash_attention_sm100_fused_bwd_tilelang(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    softmax_scale: float | None = None,
    causal: bool = False,
    sliding_window: int | tuple[int, int] | None = None,
    fwd_params=None,
    bwd_params=None,
) -> jax.Array:
    """Opt-in Blackwell SM100 TMEM FlashAttention using the Fused 5-GEMM ``dQ+dKV`` backward.

    Supports ``head_dim == 128`` in ``float16``/``bfloat16`` on SM100/SM103 GPUs
    with native GQA/MQA, causal, non-causal, and sliding-window masking.
    """
    if not has_tilelang_ffi_support():
        raise ValueError("tile-lang backend requires `tilelang` and `jax_tvm_ffi` to be installed.")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("flash_attention_sm100_fused_bwd_tilelang expects 4D BSHD tensors (B, N, H, D).")
    head_dim = int(query.shape[3])
    if head_dim != 128:
        raise ValueError(f"flash_attention_sm100_fused_bwd_tilelang requires head_dim=128, got {head_dim}.")
    if jnp.dtype(query.dtype) not in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)):
        raise ValueError(f"flash_attention_sm100_fused_bwd_tilelang requires fp16/bf16, got {query.dtype}.")
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)
    window = _normalize_window(sliding_window)
    (
        fwd_bm,
        fwd_bn,
        fwd_stages,
        fwd_threads,
        _,
        _,
        _,
        _,
        dkv_bm,
        dkv_bn,
        dkv_stages,
        dkv_threads,
    ) = _resolve_sm100_tmem_config(head_dim, fwd_params, bwd_params)
    return _flash_attention_sm100_tmem_fused_bwd_core(
        query,
        key,
        value,
        float(softmax_scale),
        bool(causal),
        window,
        int(fwd_bm),
        int(fwd_bn),
        int(fwd_stages),
        int(fwd_threads),
        int(dkv_bm),
        int(dkv_bn),
        int(dkv_stages),
        int(dkv_threads),
    )


def _flash_attention_fwd_only(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    softmax_scale: float | None,
    causal: bool,
    fwd_block_m: int | None = None,
    fwd_block_n: int | None = None,
    fwd_num_stages: int = 2,
    fwd_threads: int = 128,
):
    """Lean forward-only entry point (native BSHD, MHA and GQA). Returns ``(O, L)``."""
    assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4
    batch, seq_len_q, num_heads, head_dim = q.shape
    _, seq_len_k, num_kv_heads, _ = k.shape
    assert num_heads % num_kv_heads == 0, "num_kv_heads must divide num_heads"
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)

    ffi, _, _ = _get_fwd_ffi(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        dtype=q.dtype,
        block_m=fwd_block_m,
        block_n=fwd_block_n,
        num_stages=fwd_num_stages,
        threads=fwd_threads,
    )
    return ffi(q, k, v)


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(3, 17)))
def _flash_attention_core(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    softmax_scale: float | None,
    causal: bool,
    fwd_block_m: int,
    fwd_block_n: int,
    dkdv_block_m: int,
    dkdv_block_n: int,
    dq_block_m: int,
    dq_block_n: int,
    fwd_num_stages: int,
    dkdv_num_stages: int,
    dq_num_stages: int,
    fwd_threads: int,
    dkdv_threads: int,
    dq_threads: int,
) -> jax.Array:
    """The lean differentiable core. Public ``(B, N, H, D)`` layout (zero transposes)."""
    _ = dkdv_block_m, dkdv_block_n, dq_block_m, dq_block_n, dkdv_num_stages, dq_num_stages, dkdv_threads, dq_threads
    o, _ = _flash_attention_fwd_only(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        fwd_block_m=fwd_block_m,
        fwd_block_n=fwd_block_n,
        fwd_num_stages=fwd_num_stages,
        fwd_threads=fwd_threads,
    )
    return o


def _fwd_for_vjp(
    q,
    k,
    v,
    softmax_scale,
    causal,
    fwd_block_m,
    fwd_block_n,
    dkdv_block_m,
    dkdv_block_n,
    dq_block_m,
    dq_block_n,
    fwd_num_stages,
    dkdv_num_stages,
    dq_num_stages,
    fwd_threads,
    dkdv_threads,
    dq_threads,
):
    _ = dkdv_block_m, dkdv_block_n, dq_block_m, dq_block_n, dkdv_num_stages, dq_num_stages, dkdv_threads, dq_threads
    o, lse = _flash_attention_fwd_only(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        fwd_block_m=fwd_block_m,
        fwd_block_n=fwd_block_n,
        fwd_num_stages=fwd_num_stages,
        fwd_threads=fwd_threads,
    )
    o = jax.ad_checkpoint.checkpoint_name(o, "attn_fwd_out")
    lse = jax.ad_checkpoint.checkpoint_name(lse, "attn_fwd_lse")
    return o, (q, k, v, o, lse)


def _bwd_from_vjp(
    softmax_scale,
    causal,
    fwd_block_m,
    fwd_block_n,
    dkdv_block_m,
    dkdv_block_n,
    dq_block_m,
    dq_block_n,
    fwd_num_stages,
    dkdv_num_stages,
    dq_num_stages,
    fwd_threads,
    dkdv_threads,
    dq_threads,
    residual,
    dO,
):
    _ = fwd_block_m, fwd_block_n, fwd_num_stages, fwd_threads
    q, k, v, o, lse = residual
    batch, seq_len_q, num_heads, head_dim = q.shape
    _, seq_len_k, num_kv_heads, _ = k.shape
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)

    pre = _get_bwd_pre_ffi(
        batch=batch,
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        head_dim=head_dim,
        dtype=q.dtype,
        block_m=dq_block_m,
        threads=dq_threads,
    )
    delta = pre(o, dO)

    g_splits = _select_bwd_g_splits(batch, num_heads, num_kv_heads, seq_len_k, dkdv_block_n)
    dkdv = _get_bwd_dkdv_ffi(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        dtype=q.dtype,
        block_m=dkdv_block_m,
        block_n=dkdv_block_n,
        num_stages=dkdv_num_stages,
        threads=dkdv_threads,
        g_splits=g_splits,
    )
    if g_splits == 1:
        dk, dv = dkdv(q, k, v, dO, lse, delta)
    else:
        dk_part, dv_part = dkdv(q, k, v, dO, lse, delta)
        reduce_dkdv = _get_bwd_reduce_dkdv_ffi(
            batch=batch,
            num_kv_heads=num_kv_heads,
            g_splits=g_splits,
            seq_len_k=seq_len_k,
            head_dim=head_dim,
            dtype=q.dtype,
        )
        dk, dv = reduce_dkdv(dk_part, dv_part)

    dq_kernel = _get_bwd_dq_ffi(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        dtype=q.dtype,
        block_m=dq_block_m,
        block_n=dq_block_n,
        num_stages=dq_num_stages,
        threads=dq_threads,
    )
    dq = dq_kernel(q, k, v, dO, lse, delta)

    return dq, dk, dv


_flash_attention_core.defvjp(_fwd_for_vjp, _bwd_from_vjp)


def _full_fwd_only(
    q,
    k,
    v,
    bias,
    attention_mask,
    q_segment_ids,
    kv_segment_ids,
    softmax_aux,
    dropout_seed_buf,
    softmax_scale,
    causal,
    logits_soft_cap,
    num_kv_heads,
    normalize_output,
    fwd_block_m,
    fwd_block_n,
    fwd_num_stages,
    fwd_threads,
    use_bias,
    use_mask,
    use_segments,
    use_softmax_aux,
    window,
    dropout_prob,
):
    """Feature-complete forward-only entry point. Returns ``(O, L, M, AM)``."""
    batch, seq_len_q, num_heads, head_dim = q.shape
    _, seq_len_k, _, _ = k.shape

    qb = _to_bhnd(q)
    kb = _to_bhnd(k)
    vb = _to_bhnd(v)

    ffi = _get_fwd_ffi_full(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        logits_soft_cap=logits_soft_cap,
        normalize_output=bool(normalize_output),
        block_m=fwd_block_m,
        block_n=fwd_block_n,
        dtype=q.dtype,
        bias_shape=bias.shape,
        bias_dtype=bias.dtype,
        use_bias=bool(use_bias),
        mask_shape=attention_mask.shape,
        mask_dtype=attention_mask.dtype,
        use_mask=bool(use_mask),
        q_segment_shape=q_segment_ids.shape,
        q_segment_dtype=q_segment_ids.dtype,
        kv_segment_shape=kv_segment_ids.shape,
        kv_segment_dtype=kv_segment_ids.dtype,
        use_segments=bool(use_segments),
        softmax_aux_shape=softmax_aux.shape,
        softmax_aux_dtype=softmax_aux.dtype,
        use_softmax_aux=bool(use_softmax_aux),
        window=window,
        dropout_prob=float(dropout_prob),
        num_stages=fwd_num_stages,
        threads=fwd_threads,
    )
    o_bhnd, lse, m, am = ffi(
        qb,
        kb,
        vb,
        bias,
        attention_mask,
        q_segment_ids,
        kv_segment_ids,
        softmax_aux,
        dropout_seed_buf,
    )
    return _to_bnhd(o_bhnd), lse, m, am


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(9, 28)))
def _fa_full_core(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array,
    attention_mask: jax.Array,
    q_segment_ids: jax.Array,
    kv_segment_ids: jax.Array,
    softmax_aux: jax.Array,
    dropout_seed_buf: jax.Array,
    softmax_scale: float,
    causal: bool,
    logits_soft_cap: float | None,
    num_kv_heads: int,
    normalize_output: bool,
    fwd_block_m: int,
    fwd_block_n: int,
    bwd_block_m: int,
    bwd_block_n: int,
    fwd_num_stages: int,
    bwd_num_stages: int,
    fwd_threads: int,
    bwd_threads: int,
    use_bias: bool,
    use_mask: bool,
    use_segments: bool,
    use_softmax_aux: bool,
    window: tuple[int, int] | None,
    dropout_prob: float,
) -> jax.Array:
    """Feature-complete differentiable core (differentiates ``q/k/v`` only,
    matching the XLA reference - ``bias`` / mask / sink / dropout are
    constants w.r.t. autodiff)."""
    _ = bwd_block_m, bwd_block_n, bwd_num_stages, bwd_threads
    o, _, _, _ = _full_fwd_only(
        q,
        k,
        v,
        bias,
        attention_mask,
        q_segment_ids,
        kv_segment_ids,
        softmax_aux,
        dropout_seed_buf,
        softmax_scale,
        causal,
        logits_soft_cap,
        num_kv_heads,
        normalize_output,
        fwd_block_m,
        fwd_block_n,
        fwd_num_stages,
        fwd_threads,
        use_bias,
        use_mask,
        use_segments,
        use_softmax_aux,
        window,
        dropout_prob,
    )
    return o


def _fa_full_fwd(
    q,
    k,
    v,
    bias,
    attention_mask,
    q_segment_ids,
    kv_segment_ids,
    softmax_aux,
    dropout_seed_buf,
    softmax_scale,
    causal,
    logits_soft_cap,
    num_kv_heads,
    normalize_output,
    fwd_block_m,
    fwd_block_n,
    bwd_block_m,
    bwd_block_n,
    fwd_num_stages,
    bwd_num_stages,
    fwd_threads,
    bwd_threads,
    use_bias,
    use_mask,
    use_segments,
    use_softmax_aux,
    window,
    dropout_prob,
):
    _ = bwd_block_m, bwd_block_n, bwd_num_stages, bwd_threads
    o, lse, m, am = _full_fwd_only(
        q,
        k,
        v,
        bias,
        attention_mask,
        q_segment_ids,
        kv_segment_ids,
        softmax_aux,
        dropout_seed_buf,
        softmax_scale,
        causal,
        logits_soft_cap,
        num_kv_heads,
        normalize_output,
        fwd_block_m,
        fwd_block_n,
        fwd_num_stages,
        fwd_threads,
        use_bias,
        use_mask,
        use_segments,
        use_softmax_aux,
        window,
        dropout_prob,
    )
    o = jax.ad_checkpoint.checkpoint_name(o, "attn_fwd_out")
    lse = jax.ad_checkpoint.checkpoint_name(lse, "attn_fwd_lse")
    return o, (q, k, v, o, lse, m, am, bias, attention_mask, q_segment_ids, kv_segment_ids, dropout_seed_buf)


def _fa_full_bwd(
    softmax_scale,
    causal,
    logits_soft_cap,
    num_kv_heads,
    normalize_output,
    fwd_block_m,
    fwd_block_n,
    bwd_block_m,
    bwd_block_n,
    fwd_num_stages,
    bwd_num_stages,
    fwd_threads,
    bwd_threads,
    use_bias,
    use_mask,
    use_segments,
    use_softmax_aux,
    window,
    dropout_prob,
    residual,
    dO,
):
    _ = fwd_block_m, fwd_block_n, fwd_num_stages, fwd_threads
    q, k, v, o, lse, m, am, bias, attention_mask, q_segment_ids, kv_segment_ids, dropout_seed_buf = residual
    batch, seq_len_q, num_heads, head_dim = q.shape
    _, seq_len_k, _, _ = k.shape

    qb = _to_bhnd(q)
    kb = _to_bhnd(k)
    vb = _to_bhnd(v)
    dob = _to_bhnd(dO)

    pre = _get_bwd_pre_ffi(
        batch=batch,
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        head_dim=head_dim,
        dtype=q.dtype,
        block_m=bwd_block_m,
        threads=bwd_threads,
    )
    delta = pre(o, dO)

    block_m, block_n = bwd_block_m, bwd_block_n

    dkdv = _get_bwd_dkdv_ffi_full(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        logits_soft_cap=logits_soft_cap,
        normalize_output=bool(normalize_output),
        block_m=block_m,
        block_n=block_n,
        dtype=q.dtype,
        bias_shape=bias.shape,
        bias_dtype=bias.dtype,
        use_bias=bool(use_bias),
        mask_shape=attention_mask.shape,
        mask_dtype=attention_mask.dtype,
        use_mask=bool(use_mask),
        q_segment_shape=q_segment_ids.shape,
        q_segment_dtype=q_segment_ids.dtype,
        kv_segment_shape=kv_segment_ids.shape,
        kv_segment_dtype=kv_segment_ids.dtype,
        use_segments=bool(use_segments),
        window=window,
        dropout_prob=float(dropout_prob),
        num_stages=bwd_num_stages,
        threads=bwd_threads,
    )
    dk, dv = dkdv(
        qb,
        kb,
        vb,
        dob,
        lse,
        m,
        am,
        delta,
        bias,
        attention_mask,
        q_segment_ids,
        kv_segment_ids,
        dropout_seed_buf,
    )

    dq_kernel = _get_bwd_dq_ffi_full(
        batch=batch,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        head_dim=head_dim,
        softmax_scale=float(softmax_scale),
        causal=bool(causal),
        logits_soft_cap=logits_soft_cap,
        normalize_output=bool(normalize_output),
        block_m=block_m,
        block_n=block_n,
        dtype=q.dtype,
        bias_shape=bias.shape,
        bias_dtype=bias.dtype,
        use_bias=bool(use_bias),
        mask_shape=attention_mask.shape,
        mask_dtype=attention_mask.dtype,
        use_mask=bool(use_mask),
        q_segment_shape=q_segment_ids.shape,
        q_segment_dtype=q_segment_ids.dtype,
        kv_segment_shape=kv_segment_ids.shape,
        kv_segment_dtype=kv_segment_ids.dtype,
        use_segments=bool(use_segments),
        window=window,
        dropout_prob=float(dropout_prob),
        num_stages=bwd_num_stages,
        threads=bwd_threads,
    )
    dq = dq_kernel(
        qb,
        kb,
        vb,
        dob,
        lse,
        m,
        am,
        delta,
        bias,
        attention_mask,
        q_segment_ids,
        kv_segment_ids,
        dropout_seed_buf,
    )

    return _to_bnhd(dq), _to_bnhd(dk), _to_bnhd(dv), None, None, None, None, None, None


_fa_full_core.defvjp(_fa_full_fwd, _fa_full_bwd)


def _normalize_window(sliding_window):
    """Normalise a ``sliding_window`` argument to ``(left, right)`` or ``None``.

    Args:
        sliding_window: ``None`` (disabled), a symmetric integer, or a
            ``(left, right)`` tuple.

    Returns:
        ``None`` if disabled, else ``(int, int)`` with non-negative bounds.

    Raises:
        ValueError: if either bound is negative.
    """
    if sliding_window is None:
        return None
    if isinstance(sliding_window, int):
        # An int is a window *size* (HF convention): the query plus its ``W - 1`` neighbours.
        return (max(int(sliding_window) - 1, 0), max(int(sliding_window) - 1, 0))
    left, right = sliding_window
    if left < 0 or right < 0:
        raise ValueError("sliding_window bounds must be non-negative.")
    return (int(left), int(right))


def _as_4d_feature(x: jax.Array, name: str) -> jax.Array:
    """Reshape a broadcastable score feature to rank four.

    Prepends unit dimensions until rank 4 is reached.  Does not copy data.

    Raises:
        ValueError: if ``x.ndim > 4``.
    """
    if x.ndim > 4:
        raise ValueError(f"{name} must be broadcastable to (B,H,NQ,NK); got rank {x.ndim}.")
    if x.ndim == 4:
        return x
    return jnp.reshape(x, (1,) * (4 - x.ndim) + x.shape)


def _as_2d_softmax_aux(x: jax.Array, *, num_q_heads: int, num_kv_heads: int) -> jax.Array:
    """Normalize ``softmax_aux`` to rank-2 ``(1 | num_kv_heads | num_q_heads, num_sinks)`` matching XLA.

    Matches :func:`ejkernel.kernels._xla.attention._xla_impl_fwd._normalize_softmax_aux`:
    - 1-D ``(num_q_heads,)`` -> ``(num_q_heads, 1)`` (one sink per query head)
    - 1-D ``(num_sinks,)`` of any other length -> ``(1, num_sinks)`` (shared sinks)
    - 2-D ``(1 | num_kv_heads | num_q_heads, num_sinks)`` -> passed directly to the kernel
    """
    if x.ndim > 2:
        raise ValueError(f"softmax_aux must be rank 1 or 2; got rank {x.ndim}.")
    if x.ndim == 1:
        if int(x.shape[0]) == num_q_heads:
            return jnp.reshape(x, (num_q_heads, 1))
        return jnp.reshape(x, (1, x.shape[0]))
    if int(x.shape[0]) in (1, num_kv_heads, num_q_heads):
        return x
    raise ValueError(
        f"softmax_aux first dim must be 1, num_kv_heads ({num_kv_heads}) or num_q_heads ({num_q_heads}); "
        f"got {x.shape[0]}"
    )


def _dropout_seed_buffer(dropout_seed: int | None, dropout_key) -> jax.Array:
    """Return the compact seed buffer consumed by the native dropout hash."""
    if dropout_key is not None:
        if getattr(dropout_key, "shape", None) == (2,) and jnp.dtype(dropout_key.dtype) == jnp.dtype(jnp.uint32):
            return dropout_key
        raise ValueError(
            "tile-lang flash_attention accepts dropout_seed or a legacy uint32[2] dropout_key; "
            "typed JAX keys would require host-side key unpacking."
        )
    return jnp.array([0 if dropout_seed is None else int(dropout_seed), 0], dtype=jnp.uint32)


def _prepare_full_features(
    query,
    num_kv_heads,
    bias,
    attention_mask,
    q_segment_ids,
    kv_segment_ids,
    softmax_aux,
    dropout_seed,
    dropout_key,
):
    """Prepare compact per-feature buffers for the full-path kernel.

    For each optional feature either normalises the caller-supplied array to
    the shape expected by the kernel, or creates a unit-sized placeholder when
    the feature is absent.  No score-space values are computed here; that
    happens inside the tile-lang kernel.

    Returns:
        A 10-tuple ``(bias_buf, mask_buf, qseg_buf, kvseg_buf, aux_buf,
        seed_buf, use_bias, use_mask, use_segments, use_softmax_aux)``.
    """
    use_bias = bias is not None
    use_mask = attention_mask is not None
    use_segments = q_segment_ids is not None
    use_softmax_aux = softmax_aux is not None

    if use_bias:
        bias_buf = _as_4d_feature(bias, "bias")
    else:
        bias_buf = jnp.empty((1, 1, 1, 1), dtype=query.dtype)

    if use_mask:
        mask_buf = _as_4d_feature(attention_mask, "attention_mask")
    else:
        mask_buf = jnp.empty((1, 1, 1, 1), dtype=jnp.bool_)

    if use_segments:
        qseg_buf = q_segment_ids
        kvseg_buf = kv_segment_ids if kv_segment_ids is not None else q_segment_ids
    else:
        qseg_buf = jnp.empty((1, 1), dtype=jnp.int32)
        kvseg_buf = jnp.empty((1, 1), dtype=jnp.int32)

    if use_softmax_aux:
        aux_buf = _as_2d_softmax_aux(softmax_aux, num_q_heads=int(query.shape[2]), num_kv_heads=int(num_kv_heads))
    else:
        aux_buf = jnp.empty((1, 1), dtype=query.dtype)

    seed_buf = _dropout_seed_buffer(dropout_seed, dropout_key)
    return (
        bias_buf,
        mask_buf,
        qseg_buf,
        kvseg_buf,
        aux_buf,
        seed_buf,
        use_bias,
        use_mask,
        use_segments,
        use_softmax_aux,
    )


def _resolve_block_sizes(head_dim, seq_len_q, seq_len_k, dtype, fwd_params, bwd_params, *, needs_full: bool = False):
    """Pick Blackwell SM100-tuned FA tiles, honouring caller ``FwdParams`` / ``BwdParams``.

    On the lean fp16/bf16 path for sequences >= 128:
    - Forward defaults to ``BM=128, BN=128`` (or ``128x64``), ``threads=256``,
      SMEM-clamped ``num_stages=2..3``.
    - Backward uses dual asymmetric FlashAttention-3 tiles matching Blackwell
      SM100 register/SMEM sweet spots:
      * ``dK/dV``: ``BM=64, BN=128`` (or ``128x128`` for ``D<=64``; ``64x64``
        for ``D==256``), ``threads=256``, ``num_stages=3`` (177.5 KB SMEM,
        192 regs/thread, zero spilling).
      * ``dQ``: ``BM=128, BN=64`` (or ``128x128`` for ``D<=64``; ``64x64``
        for ``D==256``), ``threads=256``, ``num_stages=3`` (177.0 KB SMEM,
        128 regs/thread, zero spilling).

    Also upgrades legacy Triton heuristic defaults (e.g. ``fwd=64x32``,
    ``bwd=32x32`` or ``64x64`` with 4 warps) on long fp16/bf16 sequences
    (``>= 512``) so ``ejkernel.modules.flash_attention(..., platform="tilelang")``
    always hits full Blackwell Tensor-Core throughput under heuristics policy.
    """
    is_low_prec = jnp.dtype(dtype) in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16))
    use_b300_large = is_low_prec and seq_len_q >= 128 and seq_len_k >= 128 and head_dim <= 128
    use_b300_256 = is_low_prec and seq_len_q >= 128 and seq_len_k >= 128 and head_dim > 128 and head_dim <= 256
    is_long_seq = is_low_prec and seq_len_q >= 512 and seq_len_k >= 512 and head_dim <= 128

    if use_b300_large:
        fwd_bm = 128
        fwd_bn = 128 if (head_dim <= 64 or seq_len_k >= 512) else 64
        default_fwd_stages = 3
        default_fwd_threads = 256
    elif use_b300_256:
        fwd_bm, fwd_bn = 128, 64
        default_fwd_stages = 2
        default_fwd_threads = 256
    else:
        fwd_bm, fwd_bn = _DEFAULT_FWD_BLOCK_M, _DEFAULT_FWD_BLOCK_N
        default_fwd_stages = 2
        default_fwd_threads = 128

    if (not needs_full) and use_b300_large:
        if head_dim <= 64:
            dkdv_bm, dkdv_bn = 128, 128
            dq_bm, dq_bn = 128, 128
        else:
            dkdv_bm, dkdv_bn = 64, 128
            dq_bm, dq_bn = 128, 64
        default_dkdv_stages = 3
        default_dq_stages = 3
        default_dkdv_threads = 256
        default_dq_threads = 256
    elif (not needs_full) and use_b300_256:
        dkdv_bm, dkdv_bn = 64, 64
        dq_bm, dq_bn = 64, 64
        default_dkdv_stages = 2
        default_dq_stages = 2
        default_dkdv_threads = 256
        default_dq_threads = 256
    else:
        dkdv_bm, dkdv_bn = _DEFAULT_BWD_BLOCK_M, _DEFAULT_BWD_BLOCK_N
        dq_bm, dq_bn = _DEFAULT_BWD_BLOCK_M, _DEFAULT_BWD_BLOCK_N
        default_dkdv_stages = 2
        default_dq_stages = 2
        default_dkdv_threads = 128
        default_dq_threads = 128

    explicit_fwd_warps = None if fwd_params is None else getattr(fwd_params, "num_warps", None)
    explicit_fwd_stages = None if fwd_params is None else getattr(fwd_params, "num_stages", None)
    if fwd_params is not None:
        qb = getattr(fwd_params, "q_blocksize", None)
        kvb = getattr(fwd_params, "kv_blocksize", None)
        # Upgrade Triton's 99KB heuristic (64x32, 4 warps) on long sequences so TileLang
        # never gets trapped in non-WGMMA/tcgen05 32-wide tiles.
        is_triton_fwd_heuristic = (
            (not needs_full) and is_long_seq and qb is not None and kvb is not None and int(qb) <= 64 and int(kvb) <= 32
        )
        if not is_triton_fwd_heuristic:
            if qb is not None:
                fwd_bm = max(16, int(qb))
            if kvb is not None:
                fwd_bn = max(16, int(kvb))
        else:
            explicit_fwd_warps = None
            explicit_fwd_stages = None

    explicit_bwd_warps = None if bwd_params is None else getattr(bwd_params, "num_warps", None)
    explicit_bwd_stages = None if bwd_params is None else getattr(bwd_params, "num_stages", None)
    if bwd_params is not None:
        qb = getattr(bwd_params, "q_blocksize", None)
        kvb = getattr(bwd_params, "kv_blocksize", None)
        # Upgrade legacy small symmetric backward hints (<=64x<=64) on long lean sequences
        # to Blackwell SM100's dual 64x128 / 128x64 tiles while honoring explicit >=128 overrides.
        is_legacy_bwd_hint = (
            (not needs_full) and is_long_seq and qb is not None and kvb is not None and int(qb) <= 64 and int(kvb) <= 64
        )
        if not is_legacy_bwd_hint:
            if qb is not None:
                dkdv_bm = max(16, int(qb))
                dq_bm = max(16, int(qb))
            if kvb is not None:
                dkdv_bn = max(16, int(kvb))
                dq_bn = max(16, int(kvb))
        else:
            explicit_bwd_warps = None
            explicit_bwd_stages = None

    fwd_bm, fwd_bn = _fit_tile_to_smem(fwd_bm, fwd_bn, head_dim, dtype, kind="fwd")
    if needs_full:
        dkdv_bm, dkdv_bn = _fit_tile_to_smem(dkdv_bm, dkdv_bn, head_dim, dtype, kind="full_bwd")
        dq_bm, dq_bn = dkdv_bm, dkdv_bn
    else:
        dkdv_bm, dkdv_bn = _fit_tile_to_smem(dkdv_bm, dkdv_bn, head_dim, dtype, kind="dkdv")
        dq_bm, dq_bn = _fit_tile_to_smem(dq_bm, dq_bn, head_dim, dtype, kind="dq")

    req_fwd_stages = default_fwd_stages if explicit_fwd_stages is None else int(explicit_fwd_stages)
    req_dkdv_stages = default_dkdv_stages if explicit_bwd_stages is None else int(explicit_bwd_stages)
    req_dq_stages = default_dq_stages if explicit_bwd_stages is None else int(explicit_bwd_stages)

    fwd_stages = _clamp_fwd_num_stages(fwd_bm, fwd_bn, head_dim, dtype, req_fwd_stages)
    if needs_full:
        dkdv_stages = _clamp_bwd_num_stages(dkdv_bm, dkdv_bn, head_dim, dtype, req_dkdv_stages)
        dq_stages = dkdv_stages
    else:
        dkdv_stages = _clamp_bwd_dkdv_num_stages(dkdv_bm, dkdv_bn, head_dim, dtype, req_dkdv_stages)
        dq_stages = _clamp_bwd_dq_num_stages(dq_bm, dq_bn, head_dim, dtype, req_dq_stages)

    fwd_threads = _threads_from_warps(
        explicit_fwd_warps,
        default_threads=256 if (fwd_bm >= 128 and fwd_bn >= 64) else default_fwd_threads,
    )
    dkdv_threads = _threads_from_warps(
        explicit_bwd_warps,
        default_threads=256
        if (not needs_full and (dkdv_bm * dkdv_bn >= 8192 or head_dim > 128))
        else default_dkdv_threads,
    )
    dq_threads = _threads_from_warps(
        explicit_bwd_warps,
        default_threads=256 if (not needs_full and (dq_bm * dq_bn >= 8192 or head_dim > 128)) else default_dq_threads,
    )
    return (
        fwd_bm,
        fwd_bn,
        dkdv_bm,
        dkdv_bn,
        dq_bm,
        dq_bn,
        fwd_stages,
        dkdv_stages,
        dq_stages,
        fwd_threads,
        dkdv_threads,
        dq_threads,
    )


def flash_attention_tilelang(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    softmax_scale: float | None = None,
    causal: bool = False,
    bias: jax.Array | None = None,
    attention_mask: jax.Array | None = None,
    q_segment_ids: jax.Array | None = None,
    kv_segment_ids: jax.Array | None = None,
    softmax_aux: jax.Array | None = None,
    sliding_window: int | tuple[int, int] | None = None,
    logits_soft_cap: float | None = None,
    dropout_prob: float = 0.0,
    dropout_seed: int | None = None,
    dropout_key=None,
    normalize_output: bool = True,
    fwd_params=None,
    bwd_params=None,
) -> jax.Array:
    """Tile-lang FlashAttention-2 entry point (forward + backward).

    Every score-space feature is applied natively inside the tile-lang
    kernel. When none is requested the call routes to the lean autotuned
    FA2 kernel; otherwise it routes to the feature-complete kernel - both
    forward and backward.

    Args:
        query: ``(batch, seq_len_q, num_heads, head_dim)``.
        key:   ``(batch, seq_len_k, num_kv_heads, head_dim)`` - GQA/MQA
            (``num_kv_heads`` dividing ``num_heads``) is supported.
        value: ``(batch, seq_len_k, num_kv_heads, head_dim)``.
        softmax_scale: ``QK^T`` multiplier. Defaults to ``1/sqrt(head_dim)``.
        causal: upper-triangular causal mask aligned to ``seq_len_k - seq_len_q``.
        bias: additive ``(batch, num_heads, seq_len_q, seq_len_k)`` logit bias.
        attention_mask: boolean/int keep-mask broadcastable to
            ``(batch, num_heads, seq_len_q, seq_len_k)``.
        q_segment_ids / kv_segment_ids: packed-sequence segment ids.
        softmax_aux: attention-sink logits ``(num_sinks,)`` or
            ``(num_heads, num_sinks)``.
        sliding_window: local-attention window (symmetric int or
            ``(left, right)``).
        logits_soft_cap: ``cap * tanh(logits / cap)`` soft cap.
        dropout_prob / dropout_seed: attention-weight dropout.
        normalize_output: divide by the softmax denominator (default True).

    Returns:
        ``(batch, seq_len_q, num_heads, head_dim)`` attention output.
    """
    if not has_tilelang_ffi_support():
        raise RuntimeError(
            "tile-lang FlashAttention requires both `tilelang` and `jax_tvm_ffi` to be importable in this environment."
        )

    _, seq_len_q, num_heads, head_dim = query.shape
    _, seq_len_k, num_kv_heads, _ = key.shape
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"num_kv_heads ({num_kv_heads}) must divide num_heads ({num_heads}).")
    if not 0.0 <= float(dropout_prob) < 1.0:
        raise ValueError("dropout_prob must be in [0, 1).")
    if q_segment_ids is not None:
        if int(q_segment_ids.shape[-1]) != seq_len_q:
            raise ValueError(f"q_segment_ids last dim must be seq_len_q ({seq_len_q}); got {q_segment_ids.shape}.")
        if kv_segment_ids is None:
            # The full-path kernels fall back to reading q_segment_ids on the KEY axis; with
            # seq_len_k > seq_len_q that indexes past the end of the buffer, and with
            # seq_len_k < seq_len_q it silently compares the wrong positions.
            if seq_len_k != seq_len_q:
                raise ValueError(
                    "kv_segment_ids are required when seq_len_k != seq_len_q "
                    f"({seq_len_k} != {seq_len_q}); the q_segment_ids fallback only covers packed "
                    "layouts where both axes have equal length."
                )
            kv_segment_ids = q_segment_ids
    if kv_segment_ids is not None and int(kv_segment_ids.shape[-1]) != seq_len_k:
        raise ValueError(f"kv_segment_ids last dim must be seq_len_k ({seq_len_k}); got {kv_segment_ids.shape}.")

    window = _normalize_window(sliding_window)

    if _can_use_sm100_tmem(
        dtype=query.dtype,
        head_dim=head_dim,
        bias=bias,
        attention_mask=attention_mask,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
        softmax_aux=softmax_aux,
        logits_soft_cap=logits_soft_cap,
        dropout_prob=dropout_prob,
        normalize_output=normalize_output,
    ):
        (
            fwd_bm,
            fwd_bn,
            fwd_stages,
            fwd_threads,
            dq_bm,
            dq_bn,
            dq_stages,
            dq_threads,
            dkv_bm,
            dkv_bn,
            dkv_stages,
            dkv_threads,
        ) = _resolve_sm100_tmem_config(head_dim, fwd_params, bwd_params)
        return _flash_attention_sm100_tmem_core(
            query,
            key,
            value,
            float(softmax_scale),
            bool(causal),
            window,
            int(fwd_bm),
            int(fwd_bn),
            int(fwd_stages),
            int(fwd_threads),
            int(dq_bm),
            int(dq_bn),
            int(dq_stages),
            int(dq_threads),
            int(dkv_bm),
            int(dkv_bn),
            int(dkv_stages),
            int(dkv_threads),
        )

    needs_full = (
        bias is not None
        or attention_mask is not None
        or q_segment_ids is not None
        or kv_segment_ids is not None
        or softmax_aux is not None
        or window is not None
        or logits_soft_cap is not None
        or dropout_prob > 0.0
        or not normalize_output
    )

    (
        fwd_bm,
        fwd_bn,
        dkdv_bm,
        dkdv_bn,
        dq_bm,
        dq_bn,
        fwd_stages,
        dkdv_stages,
        dq_stages,
        fwd_threads,
        dkdv_threads,
        dq_threads,
    ) = _resolve_block_sizes(
        head_dim,
        seq_len_q,
        seq_len_k,
        query.dtype,
        fwd_params,
        bwd_params,
        needs_full=needs_full,
    )

    if not needs_full:
        return _flash_attention_core(
            query,
            key,
            value,
            float(softmax_scale),
            bool(causal),
            int(fwd_bm),
            int(fwd_bn),
            int(dkdv_bm),
            int(dkdv_bn),
            int(dq_bm),
            int(dq_bn),
            int(fwd_stages),
            int(dkdv_stages),
            int(dq_stages),
            int(fwd_threads),
            int(dkdv_threads),
            int(dq_threads),
        )

    bwd_bm, bwd_bn, bwd_stages, bwd_threads = dkdv_bm, dkdv_bn, dkdv_stages, dkdv_threads

    (
        bias_buf,
        mask_buf,
        qseg_buf,
        kvseg_buf,
        aux_buf,
        seed_buf,
        use_bias,
        use_mask,
        use_segments,
        use_softmax_aux,
    ) = _prepare_full_features(
        query,
        num_kv_heads,
        bias=bias,
        attention_mask=attention_mask,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
        softmax_aux=softmax_aux,
        dropout_seed=dropout_seed,
        dropout_key=dropout_key,
    )
    return _fa_full_core(
        query,
        key,
        value,
        bias_buf,
        mask_buf,
        qseg_buf,
        kvseg_buf,
        aux_buf,
        seed_buf,
        float(softmax_scale),
        bool(causal),
        None if logits_soft_cap is None else float(logits_soft_cap),
        int(num_kv_heads),
        bool(normalize_output),
        int(fwd_bm),
        int(fwd_bn),
        int(bwd_bm),
        int(bwd_bn),
        int(fwd_stages),
        int(bwd_stages),
        int(fwd_threads),
        int(bwd_threads),
        bool(use_bias),
        bool(use_mask),
        bool(use_segments),
        bool(use_softmax_aux),
        window,
        float(dropout_prob),
    )
