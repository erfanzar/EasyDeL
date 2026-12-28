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

"""JAX glue, two-level dynamic FFI caching, and SMEM-aware schedule selection for TileLang compressed-window extend."""

from __future__ import annotations

import functools
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ._kernel import (
    _dtype_str,
    _elem_bytes,
    _split_head_dim,
    make_compressed_window_extend_fp32_prim_func,
    make_compressed_window_extend_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
# Disable SM100 TMA/warp-spec on dynamic indirect entry gathers AND preserve
# exact IEEE FP32 exp2/div (no tl.enable_fast_math) for 40-layer DeepSeek-V4.1 parity.
_EXTEND_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}

_SMEM_BUDGET_HOPPER_BLACKWELL_BYTES: int = 208 * 1024
_SMEM_BUDGET_AMPERE_BYTES: int = 156 * 1024
_SMEM_BUDGET_SMALL_GPU_BYTES: int = 96 * 1024

_PRIM_CACHE: dict[tuple, object] = {}
_FFI_CACHE: dict[tuple, callable] = {}
_FP32_PRIM_CACHE: dict[tuple, object] = {}
_FP32_FFI_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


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


def _prev_pow2(x: int) -> int:
    v = max(1, int(x))
    return 1 << (v.bit_length() - 1)


def _next_pow2(x: int) -> int:
    v = max(1, int(x))
    return 1 << (v - 1).bit_length()


def _align32(x: int) -> int:
    return max(32, ((int(x) + 31) // 32) * 32)


def _select_extend_tiles(
    *,
    num_heads: int,
    head_dim: int,
    dtype,
    fwd_params=None,
) -> tuple[int, int, int]:
    """Select SMEM-safe, MMA-legal ``(block_h, block_n, threads)`` for Blackwell/Hopper."""
    ts = _dtype_str(dtype)
    elem_b = _elem_bytes(ts)
    d_pad, n_slices, d0, d1, d2 = _split_head_dim(head_dim, ts)
    d_min = d0 if n_slices == 1 else (min(d0, d1) if n_slices == 2 else min(d0, d1, d2))
    budget = _get_smem_budget_bytes()

    bh = min(64, max(16, _next_pow2(num_heads)))
    bn = 64

    desired_threads = 256 if (bh >= 32 and d_pad >= 256) else 128
    if fwd_params is not None:
        qb = getattr(fwd_params, "q_blocksize", None)
        kvb = getattr(fwd_params, "kv_blocksize", None)
        nw = getattr(fwd_params, "num_warps", None)
        if qb is not None:
            bh = min(64, max(16, _prev_pow2(int(qb))))
        if kvb is not None:
            bn = min(128, max(32, _align32(int(kvb))))
        if nw is not None:
            desired_threads = max(32, min(256, int(nw) * 32))

    # Auxiliary 1D SMEM = 5 * 1024 bytes (meta_sh, Bias_sh, alpha_sh, RawEids_sh, ValidEids_sh).
    def _smem_bytes(h_t: int, n_t: int) -> int:
        return (h_t * d_pad + n_t * d_pad + h_t * n_t) * elem_b + 5 * 1024

    while _smem_bytes(bh, bn) > budget and (bn > 32 or bh > 16):
        if bn > 32:
            bn = max(32, bn // 2)
        elif bh > 16:
            bh = max(16, bh // 2)
        else:
            break

    max_warps_qk = max(1, (bh // 16) * (bn // 16))
    max_warps_pv = max(1, (bh // 16) * (d_min // 16))
    max_warps = _prev_pow2(min(max_warps_qk, max_warps_pv))
    if bh <= 64 and d_min < 128:
        max_warps = min(max_warps, 4)
    desired_warps = max(1, min(8, _prev_pow2(max(32, int(desired_threads)) // 32)))
    threads = max(32, min(desired_warps, max_warps) * 32)
    return bh, bn, threads


def _get_extend_ffi(
    *,
    batch: int,
    num_heads: int,
    q_len: int,
    head_dim: int,
    softmax_scale: float,
    dtype,
    use_sink: bool,
    has_entries: bool,
    has_valid: bool,
    block_h: int,
    block_n: int,
    threads: int,
):
    """Retrieve (compiling once per static model config) the dynamic Tensor-Core FFI callable."""
    prim_key = (
        int(num_heads),
        int(head_dim),
        round(float(softmax_scale), 10),
        str(jnp.dtype(dtype)),
        bool(use_sink),
        bool(has_entries),
        bool(has_valid),
        int(block_h),
        int(block_n),
        int(threads),
    )
    call_key = (prim_key, int(batch), int(q_len))
    with _LOCK:
        cached = _FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_compressed_window_extend_prim_func(
                num_heads=num_heads,
                head_dim=head_dim,
                softmax_scale=softmax_scale,
                dtype=dtype,
                use_sink=use_sink,
                has_entries=has_entries,
                has_valid=has_valid,
                block_h=block_h,
                block_n=block_n,
                threads=threads,
            )
            _PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, num_heads, q_len, head_dim), dtype),
            name="ejk_tilelang_compressed_window_extend",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_EXTEND_PASS_CONFIGS,
        )
        _FFI_CACHE[call_key] = ffi
        return ffi


def _get_extend_fp32_ffi(
    *,
    batch: int,
    num_heads: int,
    q_len: int,
    head_dim: int,
    softmax_scale: float,
    use_sink: bool,
    has_entries: bool,
    has_valid: bool,
):
    """Retrieve (compiling once per static model config) the exact IEEE-754 FP32 FFI callable."""
    prim_key = (
        int(num_heads),
        int(head_dim),
        round(float(softmax_scale), 10),
        bool(use_sink),
        bool(has_entries),
        bool(has_valid),
    )
    call_key = (prim_key, int(batch), int(q_len))
    with _LOCK:
        cached = _FP32_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _FP32_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_compressed_window_extend_fp32_prim_func(
                num_heads=num_heads,
                head_dim=head_dim,
                softmax_scale=softmax_scale,
                use_sink=use_sink,
                has_entries=has_entries,
                has_valid=has_valid,
                threads=128,
            )
            _FP32_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((batch, num_heads, q_len, head_dim), jnp.float32),
            name="ejk_tilelang_compressed_window_extend_fp32",
            compile_flags=_DEFAULT_COMPILE_FLAGS,
            pass_configs=_EXTEND_PASS_CONFIGS,
        )
        _FP32_FFI_CACHE[call_key] = ffi
        return ffi


def compressed_window_extend_tilelang(
    query: jax.Array,
    token_keys: jax.Array,
    token_bias: jax.Array,
    softmax_aux: jax.Array | None = None,
    entries: jax.Array | None = None,
    top_k: jax.Array | None = None,
    valid: jax.Array | None = None,
    softmax_scale: float | None = None,
    fwd_params=None,
) -> jax.Array:
    """Execute zero-gather, slot-skipping TileLang compressed-window block-extend attention."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang compressed_window_extend requires both `tilelang` and `jax_tvm_ffi`.")

    batch, num_heads, q_len, head_dim = (int(x) for x in query.shape)
    out_dtype = token_keys.dtype
    if min(batch, num_heads, q_len, head_dim) == 0:
        return jnp.empty((batch, num_heads, q_len, head_dim), dtype=out_dtype)

    scale = float(head_dim**-0.5 if softmax_scale is None else softmax_scale)
    q_in = query.astype(out_dtype) if query.dtype != out_dtype else query
    bias_in = token_bias.astype(jnp.float32) if token_bias.dtype != jnp.float32 else token_bias

    use_sink = softmax_aux is not None
    sink_in = softmax_aux.astype(jnp.float32) if use_sink else bias_in[0, 0, 0:1]

    has_entries = entries is not None and top_k is not None and int(entries.shape[1]) > 0 and int(top_k.shape[-1]) > 0
    if has_entries:
        assert entries is not None and top_k is not None
        entries_in = entries.astype(out_dtype) if entries.dtype != out_dtype else entries
        topk_in = top_k.astype(jnp.int32)
    else:
        entries_in = token_keys[0:1, 0:1, 0:1]
        topk_in = jax.lax.bitcast_convert_type(bias_in[0:1, 0:1, 0:1], jnp.int32)

    has_valid = valid is not None
    if has_valid:
        assert valid is not None
        valid_in = valid.astype(jnp.int32)
    else:
        valid_in = jax.lax.bitcast_convert_type(bias_in[0:1, 0:1, 0], jnp.int32)

    if jnp.dtype(out_dtype) == jnp.dtype(jnp.float32):
        ffi_fp32 = _get_extend_fp32_ffi(
            batch=batch,
            num_heads=num_heads,
            q_len=q_len,
            head_dim=head_dim,
            softmax_scale=scale,
            use_sink=use_sink,
            has_entries=has_entries,
            has_valid=has_valid,
        )
        with jax.named_scope("ejk_tilelang_compressed_window_extend_fp32"):
            return ffi_fp32(q_in, token_keys, bias_in, sink_in, entries_in, topk_in, valid_in)

    block_h, block_n, threads = _select_extend_tiles(
        num_heads=num_heads,
        head_dim=head_dim,
        dtype=out_dtype,
        fwd_params=fwd_params,
    )
    ffi = _get_extend_ffi(
        batch=batch,
        num_heads=num_heads,
        q_len=q_len,
        head_dim=head_dim,
        softmax_scale=scale,
        dtype=out_dtype,
        use_sink=use_sink,
        has_entries=has_entries,
        has_valid=has_valid,
        block_h=block_h,
        block_n=block_n,
        threads=threads,
    )
    with jax.named_scope("ejk_tilelang_compressed_window_extend"):
        return ffi(q_in, token_keys, bias_in, sink_in, entries_in, topk_in, valid_in)


__all__ = (
    "_select_extend_tiles",
    "compressed_window_extend_tilelang",
)
