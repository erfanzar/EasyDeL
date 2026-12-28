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

"""JAX execution glue and ``custom_vjp`` wiring for TileLang compressed-window attention.

Routes DeepSeek V4 / V4.1 full-sequence prefill & training attention across
three native TileLang execution regimes on NVIDIA GPUs (zero JAX-side compute,
zero atomics):

1. **Dense bias** (``token_valid is None`` and ``entry_topk is None``):
   Shared-KV MQA FlashAttention forward + backward (``dQ``, ``dKV``, ``dBias``,
   optional ``dSink``) with band/causal tile skipping when sinks are present.
2. **Implicit token mask** (``token_valid is not None``, ``entry_topk is None``):
   In-kernel sliding-window + causal + validity token mask (zero dense
   ``[Q, Q]`` bias or bias cotangent) with optional entry-column bias and
   zero-atomic split-G parallelism on the token region.
3. **Sparse top-k** (``entry_topk is not None``):
   - With ``softmax_aux`` (DeepSeek V4.1 CSA hot path): ``O(Q * (window + K))``
     forward + backward using SMEM bitonic dedupe, Tensor-Core token-window +
     MQA head-packing sparse entry attention, and zero-atomic 4-bit radix-sort
     CSR inversion for ``dKV_ent``.
   - Without ``softmax_aux``: pure TileLang selection-bias expansion followed
     by the exact implicit-token-mask kernel (preserving dense uniform average
     semantics for fully masked sink-free rows).
"""

from __future__ import annotations

import functools
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.errors import EjkernelRuntimeError

from ._kernel import (
    _split_head_dim,
    make_cwa_bwd_dkv_prim_func,
    make_cwa_bwd_dq_prim_func,
    make_cwa_bwd_dsink_prim_func,
    make_cwa_bwd_pre_prim_func,
    make_cwa_bwd_reduce_dkv_prim_func,
    make_cwa_csr_bounds_prim_func,
    make_cwa_csr_init_prim_func,
    make_cwa_dedupe_topk_prim_func,
    make_cwa_fwd_prim_func,
    make_cwa_prefix_scan_add_prim_func,
    make_cwa_prefix_scan_block_prim_func,
    make_cwa_radix_hist_prim_func,
    make_cwa_radix_scatter_prim_func,
    make_cwa_selection_bias_prim_func,
    make_cwa_sparse_ent_bwd_dkv_prim_func,
    make_cwa_sparse_ent_bwd_dq_prim_func,
    make_cwa_sparse_ent_fwd_prim_func,
    make_cwa_zero_3d_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_FAST_MATH_PASS_CONFIGS: dict[str, bool] = {"tl.enable_fast_math": True}
_DQ_FAST_MATH_PASS_CONFIGS: dict[str, bool] = {
    "tl.enable_fast_math": True,
    "tl.disable_warp_specialized": True,
}
_DQ_FP32_PASS_CONFIGS: dict[str, bool] = {"tl.disable_warp_specialized": True}
_DQ_BIAS_FAST_MATH_PASS_CONFIGS: dict[str, bool] = {
    "tl.enable_fast_math": True,
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
_DQ_BIAS_FP32_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}

_SMEM_BUDGET_HOPPER_BLACKWELL_BYTES: int = 208 * 1024
_SMEM_BUDGET_AMPERE_BYTES: int = 156 * 1024
_SMEM_BUDGET_SMALL_GPU_BYTES: int = 96 * 1024
_MIN_DKV_CTAS_FOR_NOSPLIT: int = 256

_FWD_CACHE: dict[tuple, callable] = {}
_BWD_PRE_CACHE: dict[tuple, callable] = {}
_BWD_DSINK_CACHE: dict[tuple, callable] = {}
_BWD_DQ_CACHE: dict[tuple, callable] = {}
_BWD_DKV_CACHE: dict[tuple, callable] = {}
_BWD_REDUCE_DKV_CACHE: dict[tuple, callable] = {}
_DEDUPE_TOPK_CACHE: dict[tuple, callable] = {}
_SEL_BIAS_CACHE: dict[tuple, callable] = {}
_ZERO_3D_CACHE: dict[tuple, callable] = {}
_SPARSE_ENT_FWD_CACHE: dict[tuple, callable] = {}
_SPARSE_ENT_BWD_DQ_CACHE: dict[tuple, callable] = {}
_SPARSE_ENT_BWD_DKV_CACHE: dict[tuple, callable] = {}
_CSR_INIT_CACHE: dict[tuple, callable] = {}
_RADIX_HIST_CACHE: dict[tuple, callable] = {}
_PREFIX_BLOCK_CACHE: dict[tuple, callable] = {}
_PREFIX_ADD_CACHE: dict[tuple, callable] = {}
_RADIX_SCATTER_CACHE: dict[tuple, callable] = {}
_CSR_BOUNDS_CACHE: dict[tuple, callable] = {}
_CACHE_LOCK = threading.Lock()


@functools.lru_cache(maxsize=1)
def _get_smem_budget_bytes() -> int:
    """Return a safe per-CTA SMEM budget for the active NVIDIA GPU architecture."""
    try:
        if jax.default_backend() != "gpu":
            return _SMEM_BUDGET_HOPPER_BLACKWELL_BYTES
        devices = jax.devices("gpu")
        if devices:
            cc = getattr(devices[0], "compute_capability", None)
            if cc is not None:
                if isinstance(cc, str) and "." in cc:
                    major, minor = cc.split(".", 1)
                    cc_int = int(major) * 10 + int(minor[:1] or 0)
                elif isinstance(cc, tuple) and len(cc) >= 2:
                    cc_int = int(cc[0]) * 10 + int(cc[1])
                else:
                    cc_int = round(cc * 10) if isinstance(cc, float) else int(cc)
                    if cc_int < 20:
                        cc_int *= 10
                if cc_int >= 90:
                    return _SMEM_BUDGET_HOPPER_BLACKWELL_BYTES
                if cc_int == 80:
                    return _SMEM_BUDGET_AMPERE_BYTES
                return _SMEM_BUDGET_SMALL_GPU_BYTES
    except Exception:
        pass
    return _SMEM_BUDGET_HOPPER_BLACKWELL_BYTES


def _pass_configs_for_dtype(dtype) -> dict[str, bool] | None:
    """Enable TileLang fast-math (hardware SFU ``ex2.approx.ftz.f32``) for fp16/bf16."""
    if jnp.dtype(dtype) in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)):
        return _FAST_MATH_PASS_CONFIGS
    return None


def _pass_configs_for_bwd_dq(dtype, *, use_bias_sh: bool) -> dict[str, bool]:
    """Return SM100-safe pass configs for ``cwa_bwd_dq``."""
    is_low_prec = jnp.dtype(dtype) in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16))
    if use_bias_sh:
        return _DQ_BIAS_FAST_MATH_PASS_CONFIGS if is_low_prec else _DQ_BIAS_FP32_PASS_CONFIGS
    return _DQ_FAST_MATH_PASS_CONFIGS if is_low_prec else _DQ_FP32_PASS_CONFIGS


def _prev_pow2(x: int) -> int:
    v = max(1, int(x))
    return 1 << (v.bit_length() - 1)


def _next_pow2(x: int) -> int:
    v = max(1, int(x))
    return 1 << (v - 1).bit_length()


def _align16(x: int, minimum: int = 16) -> int:
    return max(minimum, ((int(x) + 15) // 16) * 16)


def _d_pad_and_min_slice(head_dim: int) -> tuple[int, int]:
    d_pad, n_slices, d0, d1, d2 = _split_head_dim(head_dim)
    d_min = d0 if n_slices == 1 else (min(d0, d1) if n_slices == 2 else min(d0, d1, d2))
    return d_pad, d_min


def _clamp_threads(block_m: int, block_n: int, out_rows: int, d_min_slice: int, desired_threads: int) -> int:
    """Clamp CTA thread count so every ``T.gemm`` tile has a legal MMA warp partition."""
    max_warps_qk = max(1, (block_m // 16) * (block_n // 16))
    max_warps_out = max(1, (out_rows // 16) * (d_min_slice // 16))
    max_warps = _prev_pow2(min(max_warps_qk, max_warps_out))
    # When a 3-slice head dim has a narrow tail slice (e.g. D=576 -> D2=64) alongside
    # a <=64-row tile (32x64 or 64x64), 8 warps fails SM100 LayoutInference when
    # combined with wider 256-col slices; 4 warps (128 threads) compiles cleanly.
    if out_rows <= 64 and d_min_slice < 128:
        max_warps = min(max_warps, 4)
    desired_warps = max(1, min(8, _prev_pow2(max(32, int(desired_threads)) // 32)))
    return max(32, min(desired_warps, max_warps) * 32)


def _smem_bytes(
    block_m: int,
    block_n: int,
    d_pad: int,
    elem_bytes: int,
    stages: int,
    *,
    kind: str,
    write_dbias: bool = False,
    has_bias_sh: bool = False,
) -> int:
    if kind == "fwd":
        return (block_m * d_pad + stages * block_n * d_pad + block_m * block_n) * elem_bytes
    if kind == "dq":
        base = (2 * block_m * d_pad + block_m * block_n) * elem_bytes
        stage = block_n * d_pad * elem_bytes + (4 * block_m * block_n if has_bias_sh else 0)
        return base + stages * stage
    # dkv
    base = (block_n * d_pad + 2 * stages * block_m * d_pad + block_m * block_n) * elem_bytes
    return base + (4 * block_m * block_n if write_dbias else 0)


def _fit_tile_and_stages(
    block_m: int,
    block_n: int,
    head_dim: int,
    dtype,
    desired_stages: int,
    *,
    kind: str,
    write_dbias: bool = False,
    has_bias_sh: bool = False,
) -> tuple[int, int, int]:
    """Fit ``(BM, BN, num_stages)`` safely inside the active GPU's CTA SMEM budget."""
    elem_bytes = int(jnp.dtype(dtype).itemsize)
    d_pad, _ = _d_pad_and_min_slice(head_dim)
    budget = _get_smem_budget_bytes()
    bm = _align16(block_m)
    bn = _align16(block_n)
    stages = max(1, min(3, int(desired_stages)))

    while _smem_bytes(
        bm, bn, d_pad, elem_bytes, 1, kind=kind, write_dbias=write_dbias, has_bias_sh=has_bias_sh
    ) > budget and (bm > 16 or bn > 16):
        if bn >= bm and bn > 16:
            bn = max(16, (bn // 2 // 16) * 16)
        elif bm > 16:
            bm = max(16, (bm // 2 // 16) * 16)
        else:
            break

    while (
        stages > 1
        and _smem_bytes(bm, bn, d_pad, elem_bytes, stages, kind=kind, write_dbias=write_dbias, has_bias_sh=has_bias_sh)
        > budget
    ):
        stages -= 1
    return bm, bn, stages


def _resolve_dense_tiles(
    head_dim: int,
    seq_len_q: int,
    seq_len_kv: int,
    dtype,
    fwd_params,
    *,
    has_dq_bias_sh: bool = True,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Return ``(fwd_cfg, dq_cfg, dkv_cfg)`` where each tuple is ``(bm, bn, stages, threads)``."""
    is_low_prec = jnp.dtype(dtype) in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16))
    d_pad, d_min = _d_pad_and_min_slice(head_dim)

    if is_low_prec:
        if d_pad <= 128:
            fwd_bm = 128 if seq_len_q >= 128 else 64
            fwd_bn = 64
            fwd_stages = 3 if seq_len_kv >= 256 else 2
            fwd_threads = 256 if fwd_bm >= 128 else 128
            dq_bm, dq_bn, dq_stages, dq_threads = (128 if seq_len_q >= 128 else 64), 64, 2, 256
            dkv_bm, dkv_bn, dkv_stages, dkv_threads = 64, (128 if seq_len_kv >= 128 else 64), 2, 256
        elif d_pad <= 256:
            fwd_bm, fwd_bn, fwd_stages, fwd_threads = 64, 64, 2, 256
            dq_bm, dq_bn, dq_stages, dq_threads = 64, 64, 2, 256
            dkv_bm, dkv_bn, dkv_stages, dkv_threads = 32, 64, 2, 256
        else:
            # DeepSeek V4.1 D=512 / D=576 Blackwell SM100 sweet spot (<= 204 KiB SMEM, zero spilling)
            fwd_bm, fwd_bn, fwd_stages, fwd_threads = 64, 64, 2, 256
            dq_bm, dq_bn, dq_stages, dq_threads = 32, 64, 2, 256
            if jnp.dtype(dtype) == jnp.dtype(jnp.float16):
                # Separate dK/dV accumulators in fp16 -> BN=32 keeps 128 regs/thr
                dkv_bm, dkv_bn, dkv_stages, dkv_threads = 32, 32, 2, 256
            else:
                dkv_bm, dkv_bn, dkv_stages, dkv_threads = 32, 64, 2, 256
    else:
        # float32
        if d_pad <= 128:
            fwd_bm, fwd_bn, fwd_stages, fwd_threads = 64, 32, 2, 128
            dq_bm, dq_bn, dq_stages, dq_threads = 32, 32, 2, 128
            dkv_bm, dkv_bn, dkv_stages, dkv_threads = 32, 32, 2, 128
        elif d_pad <= 256:
            fwd_bm, fwd_bn, fwd_stages, fwd_threads = 32, 32, 2, 128
            dq_bm, dq_bn, dq_stages, dq_threads = 32, 32, 1, 128
            dkv_bm, dkv_bn, dkv_stages, dkv_threads = 32, 32, 1, 128
        else:
            # D=512 fp32: 32x32 stages=1 fits <= 200 KiB SMEM & 128 regs/thr
            fwd_bm, fwd_bn, fwd_stages, fwd_threads = 32, 32, 1, 128
            dq_bm, dq_bn, dq_stages, dq_threads = 16, 32, 1, 64
            dkv_bm, dkv_bn, dkv_stages, dkv_threads = 32, 32, 1, 128

    if fwd_params is not None:
        qb = getattr(fwd_params, "q_blocksize", None)
        kvb = getattr(fwd_params, "kv_blocksize", None)
        nw = getattr(fwd_params, "num_warps", None)
        ns = getattr(fwd_params, "num_stages", None)
        if qb is not None:
            fwd_bm = _align16(int(qb))
        if kvb is not None:
            fwd_bn = _align16(int(kvb))
        if nw is not None:
            fwd_threads = max(32, min(256, int(nw) * 32))
        if ns is not None:
            fwd_stages = max(1, min(3, int(ns)))

    fwd_bm, fwd_bn, fwd_stages = _fit_tile_and_stages(fwd_bm, fwd_bn, head_dim, dtype, fwd_stages, kind="fwd")
    dq_bm, dq_bn, dq_stages = _fit_tile_and_stages(
        dq_bm, dq_bn, head_dim, dtype, dq_stages, kind="dq", has_bias_sh=has_dq_bias_sh
    )
    dkv_bm, dkv_bn, dkv_stages = _fit_tile_and_stages(
        dkv_bm, dkv_bn, head_dim, dtype, dkv_stages, kind="dkv", write_dbias=True
    )

    fwd_threads = _clamp_threads(fwd_bm, fwd_bn, fwd_bm, d_min, fwd_threads)
    dq_threads = _clamp_threads(dq_bm, dq_bn, dq_bm, d_min, dq_threads)
    dkv_threads = _clamp_threads(dkv_bm, dkv_bn, dkv_bn, d_min, dkv_threads)

    return (
        (fwd_bm, fwd_bn, fwd_stages, fwd_threads),
        (dq_bm, dq_bn, dq_stages, dq_threads),
        (dkv_bm, dkv_bn, dkv_stages, dkv_threads),
    )


def _resolve_sparse_ent_tiles(num_heads: int, k_sel: int, head_dim: int, dtype, *, is_bwd: bool) -> tuple[int, int, int]:
    """Return ``(BH, BK, threads)`` for MQA head-packing sparse entry forward / ``dQ`` backward."""
    elem_bytes = int(jnp.dtype(dtype).itemsize)
    d_pad, d_min = _d_pad_and_min_slice(head_dim)
    budget = _get_smem_budget_bytes()

    bh = min(64, max(16, _next_pow2(num_heads)))
    if d_pad > 256 and (is_bwd or elem_bytes == 4):
        bh = min(bh, 32)
    bk = 64 if (k_sel >= 64 and d_pad <= 256 and elem_bytes == 2) else 32
    q_factor = 2 if is_bwd else 1

    def _smem(h_val: int, k_val: int) -> int:
        return (q_factor * h_val * d_pad + k_val * d_pad + h_val * k_val) * elem_bytes + 1024

    while _smem(bh, bk) > budget and (bh > 16 or bk > 16):
        if bk >= bh and bk > 16:
            bk = max(16, (bk // 2 // 16) * 16)
        elif bh > 16:
            bh = max(16, (bh // 2 // 16) * 16)
        else:
            break

    desired_threads = 256 if (bh >= 32 and d_pad >= 256) else 128
    threads = _clamp_threads(bh, bk, bh, d_min, desired_threads)
    return bh, bk, threads


def _select_dkv_g_splits(batch: int, num_heads: int, tok_len: int, block_n: int) -> int:
    """Choose zero-atomic head split count ``g_splits`` dividing ``H`` for implicit token ``bwd_dkv``.

    When ``num_heads >= 2``, caps ``g_splits <= num_heads // 2`` so every CTA
    processes at least ``H_SUB >= 2`` heads per active query block. This keeps
    ``num_q * H_SUB >= 2`` even on single-query-block tail KV tiles under
    sliding-window band skipping, allowing 2-stage ``T.Pipelined`` to remain
    valid without edge-case pipeline underflow.
    """
    if num_heads <= 1:
        return 1
    num_k_blocks = (tok_len + block_n - 1) // block_n
    base_ctas = batch * num_k_blocks
    if base_ctas >= _MIN_DKV_CTAS_FOR_NOSPLIT:
        return 1
    max_splits = max(1, num_heads // 2)
    chosen = max_splits
    for d in range(2, max_splits + 1):
        if num_heads % d == 0 and base_ctas * d >= _MIN_DKV_CTAS_FOR_NOSPLIT:
            chosen = d
            break
    if num_heads % chosen != 0:
        chosen = 1
        for d in range(max_splits, 1, -1):
            if num_heads % d == 0:
                chosen = d
                break
    return chosen


# =============================================================================
# Process-local FFI compile caches
# =============================================================================


def _get_fwd_ffi(
    *,
    batch: int,
    num_heads: int,
    seq_len_q: int,
    seq_len_kv: int,
    head_dim: int,
    tok_len: int,
    bias_len: int,
    bias_dtype,
    softmax_scale: float,
    dtype,
    use_sink: bool,
    implicit: bool,
    window: int,
    use_band_skip: bool,
    use_causal_skip: bool,
    diag_offset: int,
    tokens_only: bool,
    normalize_output: bool,
    block_m: int,
    block_n: int,
    num_stages: int,
    threads: int,
):
    pass_configs = _pass_configs_for_dtype(dtype)
    key = (
        batch,
        num_heads,
        seq_len_q,
        seq_len_kv,
        head_dim,
        tok_len,
        bias_len,
        str(jnp.dtype(bias_dtype)),
        round(float(softmax_scale), 8),
        str(jnp.dtype(dtype)),
        bool(use_sink),
        bool(implicit),
        int(window),
        bool(use_band_skip),
        bool(use_causal_skip),
        int(diag_offset),
        bool(tokens_only),
        bool(normalize_output),
        int(block_m),
        int(block_n),
        int(num_stages),
        int(threads),
        bool(pass_configs),
    )
    with _CACHE_LOCK:
        cached = _FWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_cwa_fwd_prim_func(
            batch=batch,
            num_heads=num_heads,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            head_dim=head_dim,
            tok_len=tok_len,
            bias_len=bias_len,
            bias_dtype=bias_dtype,
            softmax_scale=softmax_scale,
            dtype=dtype,
            use_sink=use_sink,
            implicit=implicit,
            window=window,
            use_band_skip=use_band_skip,
            use_causal_skip=use_causal_skip,
            diag_offset=diag_offset,
            tokens_only=tokens_only,
            normalize_output=normalize_output,
            block_m=block_m,
            block_n=block_n,
            num_stages=num_stages,
            threads=threads,
        )
        out_dtype = dtype if normalize_output else jnp.float32
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, num_heads, seq_len_q, head_dim), out_dtype),
                jax.ShapeDtypeStruct((batch, num_heads, seq_len_q), jnp.float32),
                jax.ShapeDtypeStruct((batch, num_heads, seq_len_q), jnp.float32),
            ),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FWD_CACHE[key] = ffi
        return ffi


def _get_bwd_pre_ffi(batch: int, num_heads: int, seq_len_q: int, head_dim: int, dtype):
    d_pad, _ = _d_pad_and_min_slice(head_dim)
    elem_bytes = int(jnp.dtype(dtype).itemsize)
    budget = _get_smem_budget_bytes()
    bm = 64 if (d_pad <= 128 and elem_bytes == 2) else 32
    while 2 * bm * d_pad * elem_bytes > budget and bm > 16:
        bm //= 2
    key = (batch, num_heads, seq_len_q, head_dim, bm, str(jnp.dtype(dtype)))
    with _CACHE_LOCK:
        cached = _BWD_PRE_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_cwa_bwd_pre_prim_func(
            batch=batch,
            num_heads=num_heads,
            seq_len_q=seq_len_q,
            head_dim=head_dim,
            block_m=bm,
            dtype=dtype,
            threads=128,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, num_heads, seq_len_q), jnp.float32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_PRE_CACHE[key] = ffi
        return ffi


def _get_bwd_dsink_ffi(batch: int, num_heads: int, seq_len_q: int):
    key = (batch, num_heads, seq_len_q)
    with _CACHE_LOCK:
        cached = _BWD_DSINK_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_cwa_bwd_dsink_prim_func(batch=batch, num_heads=num_heads, seq_len_q=seq_len_q, threads=256)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((num_heads,), jnp.float32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DSINK_CACHE[key] = ffi
        return ffi


def _get_bwd_dq_ffi(
    *,
    batch: int,
    num_heads: int,
    seq_len_q: int,
    seq_len_kv: int,
    head_dim: int,
    tok_len: int,
    bias_len: int,
    bias_dtype,
    softmax_scale: float,
    dtype,
    implicit: bool,
    window: int,
    use_band_skip: bool,
    use_causal_skip: bool,
    diag_offset: int,
    tokens_only: bool,
    out_fp32: bool,
    block_m: int,
    block_n: int,
    num_stages: int,
    threads: int,
):
    use_bias_sh = (not tokens_only) and (not implicit)
    pass_configs = _pass_configs_for_bwd_dq(dtype, use_bias_sh=use_bias_sh)
    key = (
        batch,
        num_heads,
        seq_len_q,
        seq_len_kv,
        head_dim,
        tok_len,
        bias_len,
        str(jnp.dtype(bias_dtype)),
        round(float(softmax_scale), 8),
        str(jnp.dtype(dtype)),
        bool(implicit),
        int(window),
        bool(use_band_skip),
        bool(use_causal_skip),
        int(diag_offset),
        bool(tokens_only),
        bool(out_fp32),
        int(block_m),
        int(block_n),
        int(num_stages),
        int(threads),
        tuple(sorted(pass_configs.items())),
    )
    with _CACHE_LOCK:
        cached = _BWD_DQ_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_cwa_bwd_dq_prim_func(
            batch=batch,
            num_heads=num_heads,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            head_dim=head_dim,
            tok_len=tok_len,
            bias_len=bias_len,
            bias_dtype=bias_dtype,
            softmax_scale=softmax_scale,
            dtype=dtype,
            implicit=implicit,
            window=window,
            use_band_skip=use_band_skip,
            use_causal_skip=use_causal_skip,
            diag_offset=diag_offset,
            tokens_only=tokens_only,
            out_fp32=out_fp32,
            block_m=block_m,
            block_n=block_n,
            num_stages=num_stages,
            threads=threads,
        )
        out_dtype = jnp.float32 if out_fp32 else dtype
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, num_heads, seq_len_q, head_dim), out_dtype),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DQ_CACHE[key] = ffi
        return ffi


def _get_bwd_dkv_ffi(
    *,
    batch: int,
    num_heads: int,
    seq_len_q: int,
    seq_len_kv: int,
    head_dim: int,
    tok_len: int,
    bias_len: int,
    bias_dtype,
    softmax_scale: float,
    dtype,
    region: str,
    implicit: bool,
    write_dbias: bool,
    alias_dkv: bool,
    alias_dbias: bool,
    window: int,
    use_band_skip: bool,
    use_causal_skip: bool,
    diag_offset: int,
    g_splits: int,
    merge_dkv_acc: bool,
    block_m: int,
    block_n: int,
    num_stages: int,
    threads: int,
):
    pass_configs = _pass_configs_for_dtype(dtype)
    gs = 1 if write_dbias else int(g_splits)
    key = (
        batch,
        num_heads,
        seq_len_q,
        seq_len_kv,
        head_dim,
        tok_len,
        bias_len,
        str(jnp.dtype(bias_dtype)),
        round(float(softmax_scale), 8),
        str(jnp.dtype(dtype)),
        str(region),
        bool(implicit),
        bool(write_dbias),
        bool(alias_dkv),
        bool(alias_dbias),
        int(window),
        bool(use_band_skip),
        bool(use_causal_skip),
        int(diag_offset),
        gs,
        bool(merge_dkv_acc),
        int(block_m),
        int(block_n),
        int(num_stages),
        int(threads),
        bool(pass_configs),
    )
    with _CACHE_LOCK:
        cached = _BWD_DKV_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_cwa_bwd_dkv_prim_func(
            batch=batch,
            num_heads=num_heads,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            head_dim=head_dim,
            tok_len=tok_len,
            bias_len=bias_len,
            bias_dtype=bias_dtype,
            softmax_scale=softmax_scale,
            dtype=dtype,
            region=region,
            implicit=implicit,
            write_dbias=write_dbias,
            alias_dkv=alias_dkv,
            alias_dbias=alias_dbias,
            window=window,
            use_band_skip=use_band_skip,
            use_causal_skip=use_causal_skip,
            diag_offset=diag_offset,
            g_splits=gs,
            merge_dkv_acc=merge_dkv_acc,
            block_m=block_m,
            block_n=block_n,
            num_stages=num_stages,
            threads=threads,
        )
        dkv_spec = (
            jax.ShapeDtypeStruct((batch, seq_len_kv, head_dim), dtype)
            if gs == 1
            else jax.ShapeDtypeStruct((batch, gs, tok_len, head_dim), jnp.float32)
        )
        dbias_spec = (
            jax.ShapeDtypeStruct((batch, seq_len_q, bias_len), bias_dtype)
            if write_dbias
            else jax.ShapeDtypeStruct((1, 1, 1), jnp.float32)
        )
        aliases: dict[int, int] = {}
        if alias_dkv:
            aliases[8] = 0
        if alias_dbias:
            aliases[9] = 1
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(dkv_spec, dbias_spec),
            input_output_aliases=aliases or None,
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_DKV_CACHE[key] = ffi
        return ffi


def _get_bwd_reduce_dkv_ffi(batch: int, g_splits: int, tok_len: int, seq_len_kv: int, head_dim: int, dtype):
    key = (batch, g_splits, tok_len, seq_len_kv, head_dim, str(jnp.dtype(dtype)))
    with _CACHE_LOCK:
        cached = _BWD_REDUCE_DKV_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_cwa_bwd_reduce_dkv_prim_func(
            batch=batch,
            g_splits=g_splits,
            tok_len=tok_len,
            seq_len_kv=seq_len_kv,
            head_dim=head_dim,
            dtype=dtype,
            block_n=32,
            threads=128,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, seq_len_kv, head_dim), dtype),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_REDUCE_DKV_CACHE[key] = ffi
        return ffi


def _get_dedupe_topk_ffi(batch: int, seq_len_q: int, k_sel: int, n_entries: int):
    key = (batch, seq_len_q, k_sel, n_entries)
    with _CACHE_LOCK:
        cached = _DEDUPE_TOPK_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_cwa_dedupe_topk_prim_func(
            batch=batch, seq_len_q=seq_len_q, k_sel=k_sel, n_entries=n_entries, threads=128
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, seq_len_q, k_sel), jnp.int32),
                jax.ShapeDtypeStruct((batch, seq_len_q), jnp.int32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _DEDUPE_TOPK_CACHE[key] = ffi
        return ffi


def _get_selection_bias_ffi(batch: int, seq_len_q: int, k_sel: int, n_entries: int):
    key = (batch, seq_len_q, k_sel, n_entries)
    with _CACHE_LOCK:
        cached = _SEL_BIAS_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_cwa_selection_bias_prim_func(
            batch=batch, seq_len_q=seq_len_q, k_sel=k_sel, n_entries=n_entries, threads=128
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, seq_len_q, n_entries), jnp.float32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SEL_BIAS_CACHE[key] = ffi
        return ffi


def _get_zero_3d_ffi(dim0: int, dim1: int, dim2: int, dtype, *, start_1: int = 0, alias_in: bool = False):
    key = (dim0, dim1, dim2, str(jnp.dtype(dtype)), int(start_1), bool(alias_in))
    with _CACHE_LOCK:
        cached = _ZERO_3D_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_cwa_zero_3d_prim_func(
            dim0=dim0, dim1=dim1, dim2=dim2, dtype=dtype, start_1=start_1, alias_in=alias_in, threads=256
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((dim0, dim1, dim2), dtype),
            input_output_aliases={0: 0} if alias_in else None,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _ZERO_3D_CACHE[key] = ffi
        return ffi


def _get_sparse_ent_fwd_ffi(
    *,
    batch: int,
    num_heads: int,
    seq_len_q: int,
    seq_len_kv: int,
    head_dim: int,
    tok_len: int,
    k_sel: int,
    softmax_scale: float,
    dtype,
):
    bh, bk, threads = _resolve_sparse_ent_tiles(num_heads, k_sel, head_dim, dtype, is_bwd=False)
    pass_configs = _pass_configs_for_dtype(dtype)
    key = (
        batch,
        num_heads,
        seq_len_q,
        seq_len_kv,
        head_dim,
        tok_len,
        k_sel,
        round(float(softmax_scale), 8),
        str(jnp.dtype(dtype)),
        bh,
        bk,
        threads,
        bool(pass_configs),
    )
    with _CACHE_LOCK:
        cached = _SPARSE_ENT_FWD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_cwa_sparse_ent_fwd_prim_func(
            batch=batch,
            num_heads=num_heads,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            head_dim=head_dim,
            tok_len=tok_len,
            k_sel=k_sel,
            softmax_scale=softmax_scale,
            dtype=dtype,
            block_h=bh,
            block_k=bk,
            threads=threads,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, num_heads, seq_len_q, head_dim), dtype),
                jax.ShapeDtypeStruct((batch, num_heads, seq_len_q), jnp.float32),
                jax.ShapeDtypeStruct((batch, num_heads, seq_len_q), jnp.float32),
            ),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SPARSE_ENT_FWD_CACHE[key] = ffi
        return ffi


def _get_sparse_ent_bwd_dq_ffi(
    *,
    batch: int,
    num_heads: int,
    seq_len_q: int,
    seq_len_kv: int,
    head_dim: int,
    tok_len: int,
    k_sel: int,
    softmax_scale: float,
    dtype,
):
    bh, bk, threads = _resolve_sparse_ent_tiles(num_heads, k_sel, head_dim, dtype, is_bwd=True)
    pass_configs = _pass_configs_for_dtype(dtype)
    key = (
        batch,
        num_heads,
        seq_len_q,
        seq_len_kv,
        head_dim,
        tok_len,
        k_sel,
        round(float(softmax_scale), 8),
        str(jnp.dtype(dtype)),
        bh,
        bk,
        threads,
        bool(pass_configs),
    )
    with _CACHE_LOCK:
        cached = _SPARSE_ENT_BWD_DQ_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_cwa_sparse_ent_bwd_dq_prim_func(
            batch=batch,
            num_heads=num_heads,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            head_dim=head_dim,
            tok_len=tok_len,
            k_sel=k_sel,
            softmax_scale=softmax_scale,
            dtype=dtype,
            block_h=bh,
            block_k=bk,
            threads=threads,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, num_heads, seq_len_q, head_dim), dtype),
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SPARSE_ENT_BWD_DQ_CACHE[key] = ffi
        return ffi


def _get_csr_init_ffi(batch: int, seq_len_q: int, k_sel: int, n_entries: int):
    key = (batch, seq_len_q, k_sel, n_entries)
    with _CACHE_LOCK:
        cached = _CSR_INIT_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_cwa_csr_init_prim_func(batch=batch, seq_len_q=seq_len_q, k_sel=k_sel, n_entries=n_entries)
        num_edges = seq_len_q * k_sel
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, num_edges), jnp.int32),
                jax.ShapeDtypeStruct((batch, num_edges), jnp.int32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CSR_INIT_CACHE[key] = ffi
        return ffi


def _get_radix_hist_ffi(batch: int, num_edges: int, shift: int):
    key = (batch, num_edges, shift)
    with _CACHE_LOCK:
        cached = _RADIX_HIST_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_cwa_radix_hist_prim_func(batch=batch, num_edges=num_edges, shift=shift)
        n_blocks = (num_edges + 511) // 512
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, 16, n_blocks), jnp.int32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _RADIX_HIST_CACHE[key] = ffi
        return ffi


def _get_prefix_block_ffi(batch: int, length: int):
    key = (batch, length)
    with _CACHE_LOCK:
        cached = _PREFIX_BLOCK_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_cwa_prefix_scan_block_prim_func(batch=batch, length=length)
        n_blks = (length + 511) // 512
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, length), jnp.int32),
                jax.ShapeDtypeStruct((batch, n_blks), jnp.int32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _PREFIX_BLOCK_CACHE[key] = ffi
        return ffi


def _get_prefix_add_ffi(batch: int, length: int):
    key = (batch, length)
    with _CACHE_LOCK:
        cached = _PREFIX_ADD_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_cwa_prefix_scan_add_prim_func(batch=batch, length=length)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, length), jnp.int32),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _PREFIX_ADD_CACHE[key] = ffi
        return ffi


def _get_radix_scatter_ffi(batch: int, num_edges: int, shift: int):
    key = (batch, num_edges, shift)
    with _CACHE_LOCK:
        cached = _RADIX_SCATTER_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_cwa_radix_scatter_prim_func(batch=batch, num_edges=num_edges, shift=shift)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, num_edges), jnp.int32),
                jax.ShapeDtypeStruct((batch, num_edges), jnp.int32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _RADIX_SCATTER_CACHE[key] = ffi
        return ffi


def _get_csr_bounds_ffi(batch: int, num_edges: int, n_entries: int):
    key = (batch, num_edges, n_entries)
    with _CACHE_LOCK:
        cached = _CSR_BOUNDS_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_cwa_csr_bounds_prim_func(batch=batch, num_edges=num_edges, n_entries=n_entries, threads=128)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((batch, n_entries), jnp.int32),
                jax.ShapeDtypeStruct((batch, n_entries), jnp.int32),
            ),
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _CSR_BOUNDS_CACHE[key] = ffi
        return ffi


def _get_sparse_ent_bwd_dkv_ffi(
    *,
    batch: int,
    num_heads: int,
    seq_len_q: int,
    seq_len_kv: int,
    head_dim: int,
    tok_len: int,
    n_entries: int,
    num_edges: int,
    softmax_scale: float,
    dtype,
):
    pass_configs = _pass_configs_for_dtype(dtype)
    key = (
        batch,
        num_heads,
        seq_len_q,
        seq_len_kv,
        head_dim,
        tok_len,
        n_entries,
        num_edges,
        round(float(softmax_scale), 8),
        str(jnp.dtype(dtype)),
        bool(pass_configs),
    )
    with _CACHE_LOCK:
        cached = _SPARSE_ENT_BWD_DKV_CACHE.get(key)
        if cached is not None:
            return cached
        prim = make_cwa_sparse_ent_bwd_dkv_prim_func(
            batch=batch,
            num_heads=num_heads,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            head_dim=head_dim,
            tok_len=tok_len,
            n_entries=n_entries,
            num_edges=num_edges,
            softmax_scale=softmax_scale,
            dtype=dtype,
            threads=128,
        )
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, seq_len_kv, head_dim), dtype),
            input_output_aliases={9: 0},
            pass_configs=pass_configs,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SPARSE_ENT_BWD_DKV_CACHE[key] = ffi
        return ffi


def _exclusive_prefix_sum_tilelang(x: jax.Array) -> jax.Array:
    """Recursive zero-atomic block-level exclusive prefix sum in pure TileLang."""
    batch, length = int(x.shape[0]), int(x.shape[1])
    local_scan, block_totals = _get_prefix_block_ffi(batch, length)(x)
    n_blks = (length + 511) // 512
    if n_blks == 1:
        return local_scan
    block_offsets = _exclusive_prefix_sum_tilelang(block_totals)
    return _get_prefix_add_ffi(batch, length)(local_scan, block_offsets)


def _build_entry_csr_tilelang(deduped_topk: jax.Array, n_entries: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Invert ``deduped_topk (B, Q, K)`` into ``(entry_start, entry_end, sorted_q)`` via zero-atomic radix sort."""
    batch, seq_len_q, k_sel = (int(x) for x in deduped_topk.shape)
    num_edges = seq_len_q * k_sel
    n_blocks = (num_edges + 511) // 512

    keys, vals = _get_csr_init_ffi(batch, seq_len_q, k_sel, n_entries)(deduped_topk)
    num_bits = max(1, int(n_entries).bit_length())
    num_passes = (num_bits + 3) // 4
    for p in range(num_passes):
        shift = 4 * p
        hist = _get_radix_hist_ffi(batch, num_edges, shift)(keys)
        offsets_flat = _exclusive_prefix_sum_tilelang(hist.reshape(batch, 16 * n_blocks))
        offsets = offsets_flat.reshape(batch, 16, n_blocks)
        keys, vals = _get_radix_scatter_ffi(batch, num_edges, shift)(keys, vals, offsets)

    entry_start, entry_end = _get_csr_bounds_ffi(batch, num_edges, n_entries)(keys)
    return entry_start, entry_end, vals


# =============================================================================
# Differentiable Core 1: Dense & Implicit-Token-Mask (custom_vjp)
# =============================================================================


def _run_dense_fwd(
    query: jax.Array,
    kv: jax.Array,
    bias: jax.Array,
    sink: jax.Array,
    token_valid_i32: jax.Array,
    *,
    softmax_scale: float,
    use_sink: bool,
    implicit: bool,
    tok_len: int,
    window: int,
    use_band_skip: bool,
    use_causal_skip: bool,
    diag_offset: int,
    tokens_only: bool,
    fwd_cfg: tuple[int, int, int, int],
) -> tuple[jax.Array, jax.Array, jax.Array]:
    batch, num_heads, seq_len_q, head_dim = (int(x) for x in query.shape)
    seq_len_kv = int(kv.shape[1])
    n_entries = 0 if tokens_only else (seq_len_kv - tok_len)
    has_bias_data = (not tokens_only) and ((not implicit) or (n_entries > 0))
    bias_buf = bias if has_bias_data else jnp.empty((1, 1, 1), dtype=jnp.float32)
    bias_len = int(bias.shape[2]) if has_bias_data else 1
    bm, bn, stages, threads = fwd_cfg

    ffi = _get_fwd_ffi(
        batch=batch,
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        seq_len_kv=seq_len_kv,
        head_dim=head_dim,
        tok_len=tok_len,
        bias_len=bias_len,
        bias_dtype=bias_buf.dtype,
        softmax_scale=softmax_scale,
        dtype=kv.dtype,
        use_sink=use_sink,
        implicit=implicit,
        window=window,
        use_band_skip=use_band_skip,
        use_causal_skip=use_causal_skip,
        diag_offset=diag_offset,
        tokens_only=tokens_only,
        normalize_output=True,
        block_m=bm,
        block_n=bn,
        num_stages=stages,
        threads=threads,
    )
    return ffi(query, kv, bias_buf, sink, token_valid_i32)


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(5, 17)))
def _cwa_dense_core(
    query: jax.Array,
    kv: jax.Array,
    bias: jax.Array,
    sink: jax.Array,
    token_valid_i32: jax.Array,
    softmax_scale: float,
    use_sink: bool,
    implicit: bool,
    tok_len: int,
    window: int,
    use_band_skip: bool,
    use_causal_skip: bool,
    diag_offset: int,
    tokens_only: bool,
    fwd_cfg: tuple[int, int, int, int],
    dq_cfg: tuple[int, int, int, int],
    dkv_cfg: tuple[int, int, int, int],
) -> jax.Array:
    _ = dq_cfg, dkv_cfg
    out, _, _ = _run_dense_fwd(
        query,
        kv,
        bias,
        sink,
        token_valid_i32,
        softmax_scale=softmax_scale,
        use_sink=use_sink,
        implicit=implicit,
        tok_len=tok_len,
        window=window,
        use_band_skip=use_band_skip,
        use_causal_skip=use_causal_skip,
        diag_offset=diag_offset,
        tokens_only=tokens_only,
        fwd_cfg=fwd_cfg,
    )
    return out


def _cwa_dense_fwd_vjp(
    query,
    kv,
    bias,
    sink,
    token_valid_i32,
    softmax_scale,
    use_sink,
    implicit,
    tok_len,
    window,
    use_band_skip,
    use_causal_skip,
    diag_offset,
    tokens_only,
    fwd_cfg,
    dq_cfg,
    dkv_cfg,
):
    _ = dq_cfg, dkv_cfg
    out, m, logl = _run_dense_fwd(
        query,
        kv,
        bias,
        sink,
        token_valid_i32,
        softmax_scale=softmax_scale,
        use_sink=use_sink,
        implicit=implicit,
        tok_len=tok_len,
        window=window,
        use_band_skip=use_band_skip,
        use_causal_skip=use_causal_skip,
        diag_offset=diag_offset,
        tokens_only=tokens_only,
        fwd_cfg=fwd_cfg,
    )
    return out, (query, kv, bias, sink, token_valid_i32, out, m, logl)


def _cwa_dense_bwd_vjp(
    softmax_scale,
    use_sink,
    implicit,
    tok_len,
    window,
    use_band_skip,
    use_causal_skip,
    diag_offset,
    tokens_only,
    fwd_cfg,
    dq_cfg,
    dkv_cfg,
    residuals,
    dO,
):
    _ = fwd_cfg
    query, kv, bias, sink, token_valid_i32, out, m, logl = residuals
    batch, num_heads, seq_len_q, head_dim = (int(x) for x in query.shape)
    seq_len_kv = int(kv.shape[1])
    n_entries = 0 if tokens_only else (seq_len_kv - tok_len)
    dO_c = dO.astype(kv.dtype)

    # 1. Preprocess Delta = rowsum(O * dO)
    delta = _get_bwd_pre_ffi(batch, num_heads, seq_len_q, head_dim, kv.dtype)(out, dO_c)

    # 2. Optional dSink
    dsink = _get_bwd_dsink_ffi(batch, num_heads, seq_len_q)(sink, m, logl, delta) if use_sink else None

    # 3. dQ backward
    has_bias_data = (not tokens_only) and ((not implicit) or (n_entries > 0))
    bias_buf = bias if has_bias_data else jnp.empty((1, 1, 1), dtype=jnp.float32)
    bias_len = int(bias.shape[2]) if has_bias_data else 1
    dq_bm, dq_bn, dq_stages, dq_threads = dq_cfg
    dq = _get_bwd_dq_ffi(
        batch=batch,
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        seq_len_kv=seq_len_kv,
        head_dim=head_dim,
        tok_len=tok_len,
        bias_len=bias_len,
        bias_dtype=bias_buf.dtype,
        softmax_scale=softmax_scale,
        dtype=kv.dtype,
        implicit=implicit,
        window=window,
        use_band_skip=use_band_skip,
        use_causal_skip=use_causal_skip,
        diag_offset=diag_offset,
        tokens_only=tokens_only,
        out_fp32=False,
        block_m=dq_bm,
        block_n=dq_bn,
        num_stages=dq_stages,
        threads=dq_threads,
    )(query, kv, bias_buf, token_valid_i32, dO_c, m, logl, delta)

    # 4. dKV + dBias backward (token region, then optional entry region aliased in-place)
    dkv_bm, dkv_bn, dkv_stages, dkv_threads = dkv_cfg
    d_pad, _ = _d_pad_and_min_slice(head_dim)
    merge_dkv_acc = (d_pad > 256) and (jnp.dtype(kv.dtype) != jnp.dtype(jnp.float16))
    dummy_i32 = jnp.empty((1,), dtype=jnp.int32)

    tok_write_dbias = not implicit
    tok_g_splits = 1 if tok_write_dbias else _select_dkv_g_splits(batch, num_heads, tok_len, dkv_bn)
    tok_bias_buf = bias if tok_write_dbias else jnp.empty((1, 1, 1), dtype=jnp.float32)
    tok_bias_len = int(bias.shape[2]) if tok_write_dbias else 1

    dkv_tok_raw, dbias_tok = _get_bwd_dkv_ffi(
        batch=batch,
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        seq_len_kv=seq_len_kv,
        head_dim=head_dim,
        tok_len=tok_len,
        bias_len=tok_bias_len,
        bias_dtype=tok_bias_buf.dtype,
        softmax_scale=softmax_scale,
        dtype=kv.dtype,
        region="token",
        implicit=implicit,
        write_dbias=tok_write_dbias,
        alias_dkv=False,
        alias_dbias=False,
        window=window,
        use_band_skip=use_band_skip,
        use_causal_skip=use_causal_skip,
        diag_offset=diag_offset,
        g_splits=tok_g_splits,
        merge_dkv_acc=merge_dkv_acc,
        block_m=dkv_bm,
        block_n=dkv_bn,
        num_stages=dkv_stages,
        threads=dkv_threads,
    )(query, kv, tok_bias_buf, token_valid_i32, dO_c, m, logl, delta, dummy_i32, dummy_i32)

    if tok_g_splits > 1:
        dkv = _get_bwd_reduce_dkv_ffi(batch, tok_g_splits, tok_len, seq_len_kv, head_dim, kv.dtype)(dkv_tok_raw)
    else:
        dkv = dkv_tok_raw

    if n_entries > 0:
        alias_dbias = not implicit
        dbias_in = dbias_tok if alias_dbias else dummy_i32
        entry_tv_buf = jnp.empty((1, 1), dtype=jnp.int32)
        dkv, dbias = _get_bwd_dkv_ffi(
            batch=batch,
            num_heads=num_heads,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            head_dim=head_dim,
            tok_len=tok_len,
            bias_len=int(bias.shape[2]),
            bias_dtype=bias.dtype,
            softmax_scale=softmax_scale,
            dtype=kv.dtype,
            region="entry",
            implicit=implicit,
            write_dbias=True,
            alias_dkv=True,
            alias_dbias=alias_dbias,
            window=window,
            use_band_skip=False,
            use_causal_skip=False,
            diag_offset=0,
            g_splits=1,
            merge_dkv_acc=merge_dkv_acc,
            block_m=dkv_bm,
            block_n=dkv_bn,
            num_stages=dkv_stages,
            threads=dkv_threads,
        )(query, kv, bias, entry_tv_buf, dO_c, m, logl, delta, dkv, dbias_in)
    else:
        if tok_len < seq_len_kv:
            # tokens_only=True with trailing unused entry KV slots -> zero tail in-place
            dkv = _get_zero_3d_ffi(batch, seq_len_kv, head_dim, kv.dtype, start_1=tok_len, alias_in=True)(dkv)
        if tok_write_dbias:
            dbias = dbias_tok
        elif bias.size == 0:
            dbias = jnp.empty(bias.shape, dtype=bias.dtype)
        else:
            dbias = _get_zero_3d_ffi(int(bias.shape[0]), int(bias.shape[1]), int(bias.shape[2]), bias.dtype)(dummy_i32)

    return dq, dkv, dbias, dsink, None


_cwa_dense_core.defvjp(_cwa_dense_fwd_vjp, _cwa_dense_bwd_vjp)


# =============================================================================
# Differentiable Core 2: Sparse Top-K (entry_topk + token_valid + softmax_aux)
# =============================================================================


def _run_sparse_topk_fwd(
    query: jax.Array,
    kv: jax.Array,
    sink: jax.Array,
    token_valid_i32: jax.Array,
    entry_topk_i32: jax.Array,
    *,
    softmax_scale: float,
    window: int,
    fwd_cfg: tuple[int, int, int, int],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    batch, num_heads, seq_len_q, head_dim = (int(x) for x in query.shape)
    seq_len_kv = int(kv.shape[1])
    tok_len = seq_len_q
    n_entries = seq_len_kv - tok_len
    k_sel = int(entry_topk_i32.shape[2])
    bm, bn, stages, threads = fwd_cfg
    dummy_bias = jnp.empty((1, 1, 1), dtype=jnp.float32)

    # 1. Dedupe & compact entry_topk in pure TileLang
    deduped_topk, valid_counts = _get_dedupe_topk_ffi(batch, seq_len_q, k_sel, n_entries)(entry_topk_i32)

    # 2. Token-window Tensor-Core forward (unnormalized fp32 accumulator + M + L)
    o_tok, m_tok, l_tok = _get_fwd_ffi(
        batch=batch,
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        seq_len_kv=seq_len_kv,
        head_dim=head_dim,
        tok_len=tok_len,
        bias_len=1,
        bias_dtype=jnp.float32,
        softmax_scale=softmax_scale,
        dtype=kv.dtype,
        use_sink=True,
        implicit=True,
        window=window,
        use_band_skip=True,
        use_causal_skip=False,
        diag_offset=0,
        tokens_only=True,
        normalize_output=False,
        block_m=bm,
        block_n=bn,
        num_stages=stages,
        threads=threads,
    )(query, kv, dummy_bias, sink, token_valid_i32)

    # 3. Selected-entry MQA head-packing Tensor-Core forward (continues online softmax & normalizes)
    out, m, logl = _get_sparse_ent_fwd_ffi(
        batch=batch,
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        seq_len_kv=seq_len_kv,
        head_dim=head_dim,
        tok_len=tok_len,
        k_sel=k_sel,
        softmax_scale=softmax_scale,
        dtype=kv.dtype,
    )(query, kv, deduped_topk, valid_counts, o_tok, m_tok, l_tok)

    return out, m, logl, deduped_topk, valid_counts


@functools.partial(jax.custom_vjp, nondiff_argnums=(6, 7, 8, 9, 10))
def _cwa_sparse_topk_core(
    query: jax.Array,
    kv: jax.Array,
    bias: jax.Array,
    sink: jax.Array,
    token_valid_i32: jax.Array,
    entry_topk_i32: jax.Array,
    softmax_scale: float,
    window: int,
    fwd_cfg: tuple[int, int, int, int],
    dq_cfg: tuple[int, int, int, int],
    dkv_cfg: tuple[int, int, int, int],
) -> jax.Array:
    _ = bias, dq_cfg, dkv_cfg
    out, _, _, _, _ = _run_sparse_topk_fwd(
        query,
        kv,
        sink,
        token_valid_i32,
        entry_topk_i32,
        softmax_scale=softmax_scale,
        window=window,
        fwd_cfg=fwd_cfg,
    )
    return out


def _cwa_sparse_topk_fwd_vjp(
    query,
    kv,
    bias,
    sink,
    token_valid_i32,
    entry_topk_i32,
    softmax_scale,
    window,
    fwd_cfg,
    dq_cfg,
    dkv_cfg,
):
    _ = dq_cfg, dkv_cfg
    out, m, logl, deduped_topk, valid_counts = _run_sparse_topk_fwd(
        query,
        kv,
        sink,
        token_valid_i32,
        entry_topk_i32,
        softmax_scale=softmax_scale,
        window=window,
        fwd_cfg=fwd_cfg,
    )
    return out, (query, kv, bias, sink, token_valid_i32, deduped_topk, valid_counts, out, m, logl)


def _cwa_sparse_topk_bwd_vjp(
    softmax_scale,
    window,
    fwd_cfg,
    dq_cfg,
    dkv_cfg,
    residuals,
    dO,
):
    _ = fwd_cfg
    query, kv, bias, sink, token_valid_i32, deduped_topk, valid_counts, out, m, logl = residuals
    batch, num_heads, seq_len_q, head_dim = (int(x) for x in query.shape)
    seq_len_kv = int(kv.shape[1])
    tok_len = seq_len_q
    n_entries = seq_len_kv - tok_len
    k_sel = int(deduped_topk.shape[2])
    num_edges = seq_len_q * k_sel
    dO_c = dO.astype(kv.dtype)
    dummy_bias = jnp.empty((1, 1, 1), dtype=jnp.float32)
    dummy_i32 = jnp.empty((1,), dtype=jnp.int32)

    # 1. Preprocess Delta + dSink
    delta = _get_bwd_pre_ffi(batch, num_heads, seq_len_q, head_dim, kv.dtype)(out, dO_c)
    dsink = _get_bwd_dsink_ffi(batch, num_heads, seq_len_q)(sink, m, logl, delta)

    # 2. dQ = dQ_tok (Tensor-Core token window) + dQ_ent (MQA head-packing sparse entries)
    dq_bm, dq_bn, dq_stages, dq_threads = dq_cfg
    dq_tok = _get_bwd_dq_ffi(
        batch=batch,
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        seq_len_kv=seq_len_kv,
        head_dim=head_dim,
        tok_len=tok_len,
        bias_len=1,
        bias_dtype=jnp.float32,
        softmax_scale=softmax_scale,
        dtype=kv.dtype,
        implicit=True,
        window=window,
        use_band_skip=True,
        use_causal_skip=False,
        diag_offset=0,
        tokens_only=True,
        out_fp32=True,
        block_m=dq_bm,
        block_n=dq_bn,
        num_stages=dq_stages,
        threads=dq_threads,
    )(query, kv, dummy_bias, token_valid_i32, dO_c, m, logl, delta)

    dq = _get_sparse_ent_bwd_dq_ffi(
        batch=batch,
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        seq_len_kv=seq_len_kv,
        head_dim=head_dim,
        tok_len=tok_len,
        k_sel=k_sel,
        softmax_scale=softmax_scale,
        dtype=kv.dtype,
    )(query, kv, deduped_topk, valid_counts, dO_c, m, logl, delta, dq_tok)

    # 3. dKV_tok (Tensor-Core token window, zero-atomic split-G)
    dkv_bm, dkv_bn, dkv_stages, dkv_threads = dkv_cfg
    d_pad, _ = _d_pad_and_min_slice(head_dim)
    merge_dkv_acc = (d_pad > 256) and (jnp.dtype(kv.dtype) != jnp.dtype(jnp.float16))
    tok_g_splits = _select_dkv_g_splits(batch, num_heads, tok_len, dkv_bn)

    dkv_tok_raw, _ = _get_bwd_dkv_ffi(
        batch=batch,
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        seq_len_kv=seq_len_kv,
        head_dim=head_dim,
        tok_len=tok_len,
        bias_len=1,
        bias_dtype=jnp.float32,
        softmax_scale=softmax_scale,
        dtype=kv.dtype,
        region="token",
        implicit=True,
        write_dbias=False,
        alias_dkv=False,
        alias_dbias=False,
        window=window,
        use_band_skip=True,
        use_causal_skip=False,
        diag_offset=0,
        g_splits=tok_g_splits,
        merge_dkv_acc=merge_dkv_acc,
        block_m=dkv_bm,
        block_n=dkv_bn,
        num_stages=dkv_stages,
        threads=dkv_threads,
    )(query, kv, dummy_bias, token_valid_i32, dO_c, m, logl, delta, dummy_i32, dummy_i32)

    if tok_g_splits > 1:
        dkv = _get_bwd_reduce_dkv_ffi(batch, tok_g_splits, tok_len, seq_len_kv, head_dim, kv.dtype)(dkv_tok_raw)
    else:
        dkv = dkv_tok_raw

    # 4. dKV_ent via zero-atomic radix-sort CSR (updates dKV[:, tok_len:, :] in-place!)
    entry_start, entry_end, sorted_q = _build_entry_csr_tilelang(deduped_topk, n_entries)
    dkv = _get_sparse_ent_bwd_dkv_ffi(
        batch=batch,
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        seq_len_kv=seq_len_kv,
        head_dim=head_dim,
        tok_len=tok_len,
        n_entries=n_entries,
        num_edges=num_edges,
        softmax_scale=softmax_scale,
        dtype=kv.dtype,
    )(query, kv, dO_c, m, logl, delta, entry_start, entry_end, sorted_q, dkv)

    # 5. Bias cotangent (unused in entry_topk mode)
    if bias.size == 0:
        dbias = jnp.empty(bias.shape, dtype=bias.dtype)
    else:
        dbias = _get_zero_3d_ffi(int(bias.shape[0]), int(bias.shape[1]), int(bias.shape[2]), bias.dtype)(dummy_i32)

    return dq, dkv, dbias, dsink, None, None


_cwa_sparse_topk_core.defvjp(_cwa_sparse_topk_fwd_vjp, _cwa_sparse_topk_bwd_vjp)


# =============================================================================
# Public Backend Entry Point
# =============================================================================


def compressed_window_attention_tilelang(
    query: jax.Array,
    kv: jax.Array,
    bias: jax.Array,
    softmax_aux: jax.Array | None = None,
    softmax_scale: float | None = None,
    fwd_params=None,
    window: int = 0,
    token_kv_len: int = 0,
    token_valid: jax.Array | None = None,
    entry_topk: jax.Array | None = None,
    backward: str = "flash",
    causal: bool = False,
    vmem_capacity_bytes: int | None = None,
) -> jax.Array:
    """Execute pure TileLang compressed-window full-sequence attention on NVIDIA GPU."""
    _ = vmem_capacity_bytes  # TPU-only VMEM hint; GPU uses SMEM architecture detection
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang compressed_window_attention requires both `tilelang` and `jax_tvm_ffi`.")

    if backward not in ("flash", "reference"):
        raise ValueError(f"backward must be 'flash' or 'reference', got {backward!r}")
    if backward == "reference":
        raise EjkernelRuntimeError(
            "compressed_window_attention (platform=tilelang): backward='reference' (forward-mode JVP) "
            "is not supported; use backward='flash' or platform='xla'."
        )

    batch, num_heads, seq_len_q, head_dim = (int(x) for x in query.shape)
    seq_len_kv = int(kv.shape[1])
    if min(batch, num_heads, seq_len_q, head_dim, seq_len_kv) == 0:
        return query.astype(kv.dtype)

    scale = float(head_dim**-0.5 if softmax_scale is None else softmax_scale)
    win = int(window)
    implicit = token_valid is not None
    use_sink = softmax_aux is not None

    if entry_topk is not None and not implicit:
        raise ValueError("entry_topk requires token_valid (the implicit token mask).")
    if implicit and (win <= 0 or int(token_kv_len) != seq_len_q or int(token_kv_len) > seq_len_kv):
        raise ValueError("token_valid requires window > 0 and token_kv_len == q_len.")

    band = win > 0 and 0 < int(token_kv_len) <= seq_len_kv
    tok_len = int(token_kv_len) if (implicit or band) else seq_len_kv
    n_entries = seq_len_kv - tok_len
    diag_offset = max(tok_len - seq_len_q, 0)

    q_in = query.astype(kv.dtype) if query.dtype != kv.dtype else query
    sink_in = softmax_aux.astype(jnp.float32) if use_sink else jnp.empty((1,), dtype=jnp.float32)
    tv_i32 = (
        (jax.lax.stop_gradient(token_valid) > 0).astype(jnp.int32) if implicit else jnp.empty((1, 1), dtype=jnp.int32)
    )

    fwd_cfg, dq_cfg, dkv_cfg = _resolve_dense_tiles(
        head_dim,
        seq_len_q,
        seq_len_kv,
        kv.dtype,
        fwd_params,
        has_dq_bias_sh=(not implicit) and (entry_topk is None),
    )

    # Regime 3: Sparse Top-K (entry_topk is not None)
    if entry_topk is not None:
        k_sel = int(entry_topk.shape[2])
        topk_i32 = jax.lax.stop_gradient(entry_topk).astype(jnp.int32)
        if use_sink:
            if n_entries == 0 or k_sel == 0:
                return _cwa_dense_core(
                    q_in,
                    kv,
                    bias,
                    sink_in,
                    tv_i32,
                    scale,
                    True,
                    True,
                    tok_len,
                    win,
                    True,
                    False,
                    0,
                    True,
                    fwd_cfg,
                    dq_cfg,
                    dkv_cfg,
                )
            return _cwa_sparse_topk_core(
                q_in,
                kv,
                bias,
                sink_in,
                tv_i32,
                topk_i32,
                scale,
                win,
                fwd_cfg,
                dq_cfg,
                dkv_cfg,
            )

        # Sink-free entry_topk: expand selection bias in pure TileLang so fully masked rows
        # match the dense uniform-average reference identically in forward and backward.
        if n_entries > 0 and k_sel > 0:
            sel_bias = _get_selection_bias_ffi(batch, seq_len_q, k_sel, n_entries)(topk_i32)
        elif n_entries > 0:
            sel_bias = _get_selection_bias_ffi(batch, seq_len_q, 0, n_entries)(
                jnp.empty((batch, seq_len_q, 1), dtype=jnp.int32)
            )
        else:
            sel_bias = jnp.empty((batch, seq_len_q, 0), dtype=jnp.float32)

        return _cwa_dense_core(
            q_in,
            kv,
            sel_bias,
            sink_in,
            tv_i32,
            scale,
            False,
            True,
            tok_len,
            win,
            False,
            False,
            0,
            False,
            fwd_cfg,
            dq_cfg,
            dkv_cfg,
        )

    # Regimes 1 & 2: Dense bias or Implicit token mask
    # Tile skipping is exact whenever a sink is present (skipped tiles hold MASK_MIN).
    # Without a sink, full-scan preserves exact dense uniform-average semantics for fully masked rows.
    use_band_skip = bool(use_sink and (implicit or band))
    use_causal_skip = bool(use_sink and causal and (not implicit) and (not use_band_skip))

    return _cwa_dense_core(
        q_in,
        kv,
        bias,
        sink_in,
        tv_i32,
        scale,
        use_sink,
        implicit,
        tok_len,
        win,
        use_band_skip,
        use_causal_skip,
        diag_offset,
        False,
        fwd_cfg,
        dq_cfg,
        dkv_cfg,
    )
