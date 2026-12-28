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

"""JAX TVM-FFI glue for TileLang ``mhc_prefill_project``, ``mhc_prefill_read`` & ``mhc_prefill_write``."""

from __future__ import annotations

import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.kernels._xla.mhc_decode_fused._xla_impl import gate_table_layout
from ejkernel.kernels._xla.mhc_prefill_fused._xla_impl import stats_rows

from ..mhc_decode_fused._impl import _get_mhc_collapse_ffi, mhc_decode_write_tilelang
from ..mhc_decode_fused._kernel import _stream_vec_layout_local
from ._kernel import (
    _PROJECT_CHANNEL_CHUNK,
    _PROJECT_GEMM_BK,
    _PROJECT_GEMM_BM,
    _decode_project_vec_layout,
    make_mhc_prefill_project_gemm_prim_func,
    make_mhc_prefill_project_prim_func,
    make_mhc_prefill_project_reduce_prim_func,
    make_mhc_prefill_read_prim_func,
    make_mhc_prefill_sinkhorn_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_SM100_SAFE_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
# Split Sinkhorn (1 thread/token, zero barriers) + 128-bit collapse (zero barriers)
# when tokens >= 64 to avoid 1-thread-per-CTA serial Sinkhorn saturation across SMs.
_READ_SPLIT_MIN_TOKENS = 64
# Use single-pass Tensor-Core T.gemm + sum_sq projection for N >= 32 (matching bf16/fp16, K % 64 == 0).
_PROJECT_GEMM_MIN_TOKENS = 32
_TENSOR_CORE_DTYPES = frozenset({jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16)})

_PROJ_PRIM_CACHE: dict[tuple, object] = {}
_PROJ_FFI_CACHE: dict[tuple, callable] = {}
_PROJ_GEMM_PRIM_CACHE: dict[tuple, object] = {}
_PROJ_GEMM_FFI_CACHE: dict[tuple, callable] = {}
_PROJ_RED_PRIM_CACHE: dict[int, object] = {}
_PROJ_RED_FFI_CACHE: dict[tuple, callable] = {}
_READ_PRIM_CACHE: dict[tuple, object] = {}
_READ_FFI_CACHE: dict[tuple, callable] = {}
_SINKHORN_PRIM_CACHE: dict[tuple, object] = {}
_SINKHORN_FFI_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _choose_gemm_split_k(tokens: int, k_tiles: int) -> int:
    """Choose split-K partition count ``PB`` for the Tensor-Core projection kernel."""
    m_tiles = (int(tokens) + _PROJECT_GEMM_BM - 1) // _PROJECT_GEMM_BM
    if m_tiles >= 148 or int(k_tiles) < 4:
        return 1
    target_pb = (256 + m_tiles - 1) // m_tiles
    max_pb = min(64, int(k_tiles) // 2)
    pb = min(target_pb, max_pb)
    return int(pb) if pb > 1 else 1


def _choose_decode_split_k(tokens: int, hc: int, num_tiles: int) -> int:
    """Choose split-K partition count ``PB`` for the single-pass decode/FP32 projection kernel."""
    if int(num_tiles) < 8:
        return 1
    mix = int(hc) * (int(hc) + 2)
    cm = min(mix, _PROJECT_CHANNEL_CHUNK)
    mg = (mix + cm - 1) // cm
    base_ctas = int(tokens) * mg
    if base_ctas >= 128:
        return 1
    target_pb = (128 + base_ctas - 1) // base_ctas
    max_pb = min(32, int(num_tiles) // 2)
    pb = min(target_pb, max_pb)
    return int(pb) if pb > 1 else 1


def _get_mhc_prefill_project_reduce_ffi(n_tokens: int, pb: int, hc: int):
    """Return cached dynamic-``(N, PB)`` Stage-2 split-K partial reducer FFI."""
    hc_i = int(hc)
    s_rows = stats_rows(hc_i * (hc_i + 2))
    call_key = (hc_i, int(n_tokens), int(pb))
    with _LOCK:
        cached = _PROJ_RED_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _PROJ_RED_PRIM_CACHE.get(hc_i)
        if prim is None:
            prim = make_mhc_prefill_project_reduce_prim_func(hc=hc_i)
            _PROJ_RED_PRIM_CACHE[hc_i] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((s_rows, int(n_tokens)), jnp.float32),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _PROJ_RED_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mhc_prefill_project_gemm_ffi(n_tokens: int, pb: int, hc: int, width: int, dtype):
    """Return cached dynamic-``(N, PB)`` single-pass Tensor-Core projection FFI."""
    hc_i, w_i = int(hc), int(width)
    mix = hc_i * (hc_i + 2)
    s_rows = stats_rows(mix)
    aligned_n = (int(n_tokens) % _PROJECT_GEMM_BM) == 0
    split_k = int(pb) > 1
    prim_key = (hc_i, w_i, str(jnp.dtype(dtype)), aligned_n, split_k)
    call_key = (prim_key, int(n_tokens), int(pb))
    with _LOCK:
        cached = _PROJ_GEMM_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _PROJ_GEMM_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_prefill_project_gemm_prim_func(
                hc=hc_i,
                width=w_i,
                dtype=dtype,
                aligned_n=aligned_n,
                split_k=split_k,
            )
            _PROJ_GEMM_PRIM_CACHE[prim_key] = prim
        out_shape = (int(pb), mix + 1, int(n_tokens)) if split_k else (s_rows, int(n_tokens))
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct(out_shape, jnp.float32),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _PROJ_GEMM_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mhc_prefill_project_ffi(n_tokens: int, hc: int, width: int, streams_dtype, fn_dtype, pb: int = 1):
    """Return cached dynamic-``N`` single-pass decode/FP32 TileLang ``mhc_prefill_project`` FFI."""
    hc_i, w_i = int(hc), int(width)
    mix = hc_i * (hc_i + 2)
    s_rows = stats_rows(mix)
    split_k = int(pb) > 1
    prim_key = (hc_i, w_i, str(jnp.dtype(streams_dtype)), str(jnp.dtype(fn_dtype)), split_k)
    call_key = (prim_key, int(n_tokens), int(pb))
    with _LOCK:
        cached = _PROJ_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _PROJ_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_prefill_project_prim_func(
                hc=hc_i,
                width=w_i,
                streams_dtype=streams_dtype,
                fn_dtype=fn_dtype,
                split_k=split_k,
            )
            _PROJ_PRIM_CACHE[prim_key] = prim
        out_shape = (int(pb), mix + 1, int(n_tokens)) if split_k else (s_rows, int(n_tokens))
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct(out_shape, jnp.float32),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _PROJ_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mhc_prefill_read_ffi(
    n_tokens: int,
    hc: int,
    width: int,
    global_width: int,
    norm_eps: float,
    n_iters: int,
    eps: float,
    dtype,
):
    """Return cached dynamic-``N`` TileLang ``mhc_prefill_read`` FFI."""
    hc_i, w_i = int(hc), int(width)
    _, lanes = gate_table_layout(hc_i)
    vec, wv, bv = _stream_vec_layout_local(w_i, hc_i, dtype)
    use_vec = bv > 0
    prim_key = (hc_i, w_i, int(global_width), float(norm_eps), int(n_iters), float(eps), str(jnp.dtype(dtype)))
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _READ_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _READ_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_prefill_read_prim_func(
                hc=hc_i,
                width=w_i,
                global_width=int(global_width),
                norm_eps=float(norm_eps),
                n_iters=int(n_iters),
                eps=float(eps),
                dtype=dtype,
            )
            _READ_PRIM_CACHE[prim_key] = prim
        n = int(n_tokens)
        col_shape = (n, wv, vec) if use_vec else (n, w_i)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((n, lanes), jnp.float32),
                jax.ShapeDtypeStruct(col_shape, dtype),
            ),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _READ_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mhc_prefill_sinkhorn_ffi(
    n_tokens: int,
    hc: int,
    global_width: int,
    norm_eps: float,
    n_iters: int,
    eps: float,
):
    """Return cached dynamic-``N`` TileLang 1-thread-per-token Sinkhorn FFI."""
    hc_i = int(hc)
    _, lanes = gate_table_layout(hc_i)
    prim_key = (hc_i, int(global_width), float(norm_eps), int(n_iters), float(eps))
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _SINKHORN_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _SINKHORN_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_prefill_sinkhorn_prim_func(
                hc=hc_i,
                global_width=int(global_width),
                norm_eps=float(norm_eps),
                n_iters=int(n_iters),
                eps=float(eps),
            )
            _SINKHORN_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((int(n_tokens), lanes), jnp.float32),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SINKHORN_FFI_CACHE[call_key] = ffi
        return ffi


def mhc_prefill_project_tilelang(
    streams: jax.Array,
    fn: jax.Array,
    *,
    tokens: int,
    hc: int,
    width: int,
) -> jax.Array:
    """Execute ``mhc_prefill_project`` natively on NVIDIA GPU via TileLang."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang mhc_prefill_project requires both `tilelang` and `jax_tvm_ffi`.")
    k = hc * width
    mix = hc * (hc + 2)
    s_dt = jnp.dtype(streams.dtype)
    f_dt = jnp.dtype(fn.dtype)

    # Single-pass Tensor-Core T.gemm + FP32 sum_sq path for prefill / medium-batch bf16/fp16.
    if (
        tokens >= _PROJECT_GEMM_MIN_TOKENS
        and s_dt == f_dt
        and s_dt in _TENSOR_CORE_DTYPES
        and k >= _PROJECT_GEMM_BK
        and (k % _PROJECT_GEMM_BK) == 0
    ):
        k_tiles = k // _PROJECT_GEMM_BK
        pb = _choose_gemm_split_k(tokens, k_tiles)
        ffi = _get_mhc_prefill_project_gemm_ffi(tokens, pb, hc, width, s_dt)
        s_2d = streams.reshape(tokens, k)
        fn_2d = fn.reshape(mix, k)
        out = ffi(s_2d, fn_2d)
        if pb > 1:
            red_ffi = _get_mhc_prefill_project_reduce_ffi(tokens, pb, hc)
            return red_ffi(out)
        return out

    # Single-pass vectorized LDG.E.128 (or general) path for decode, exact IEEE FP32, or unaligned K.
    vec, kv, bv = _decode_project_vec_layout(k, s_dt, f_dt)
    if bv > 0:
        num_tiles = kv // bv
        s_view = streams.reshape(tokens, kv, vec)
        fn_view = fn.reshape(mix, kv, vec)
    else:
        bv_gen = 64 if k >= 64 else 32
        num_tiles = (k + bv_gen - 1) // bv_gen
        s_view = streams.reshape(tokens, k)
        fn_view = fn.reshape(mix, k)

    pb = _choose_decode_split_k(tokens, hc, num_tiles)
    ffi = _get_mhc_prefill_project_ffi(tokens, hc, width, s_dt, f_dt, pb=pb)
    out = ffi(s_view, fn_view)
    if pb > 1:
        red_ffi = _get_mhc_prefill_project_reduce_ffi(tokens, pb, hc)
        return red_ffi(out)
    return out


def mhc_prefill_read_tilelang(
    stats: jax.Array,
    base: jax.Array,
    scale: jax.Array,
    streams: jax.Array,
    *,
    tokens: int,
    hc: int,
    width: int,
    global_width: int,
    norm_eps: float = 1e-6,
    n_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[jax.Array, jax.Array]:
    """Execute ``mhc_prefill_read`` natively on NVIDIA GPU via TileLang."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang mhc_prefill_read requires both `tilelang` and `jax_tvm_ffi`.")
    stats_f32 = stats.astype(jnp.float32) if stats.dtype != jnp.float32 else stats
    base_f32 = base.astype(jnp.float32) if base.dtype != jnp.float32 else base
    scale_f32 = scale.astype(jnp.float32) if scale.dtype != jnp.float32 else scale
    dtype = streams.dtype

    vec, wv, bv = _stream_vec_layout_local(width, hc, dtype)
    s_view = streams.reshape(tokens, hc, wv, vec) if bv > 0 else streams.reshape(tokens, hc, width)

    if tokens >= _READ_SPLIT_MIN_TOKENS:
        sinkhorn_ffi = _get_mhc_prefill_sinkhorn_ffi(
            tokens,
            hc,
            int(global_width),
            float(norm_eps),
            int(n_iters),
            float(eps),
        )
        collapse_ffi = _get_mhc_collapse_ffi(tokens, hc, width, dtype)
        table = sinkhorn_ffi(stats_f32, base_f32, scale_f32)
        collapsed = collapse_ffi(table, s_view)
        return table, collapsed.reshape(tokens, width)

    ffi = _get_mhc_prefill_read_ffi(
        tokens,
        hc,
        width,
        int(global_width),
        float(norm_eps),
        int(n_iters),
        float(eps),
        dtype,
    )
    table, collapsed = ffi(stats_f32, base_f32, scale_f32, s_view)
    return table, collapsed.reshape(tokens, width)


def mhc_prefill_write_tilelang(
    streams: jax.Array,
    out: jax.Array,
    table: jax.Array,
    *,
    tokens: int,
    hc: int,
    width: int,
) -> jax.Array:
    """Execute ``mhc_prefill_write`` natively on NVIDIA GPU via the shared 128-bit TileLang write kernel."""
    return mhc_decode_write_tilelang(
        streams,
        out,
        table.reshape(1, tokens, table.shape[1]),
        tokens=tokens,
        hc=hc,
        width=width,
    )


__all__ = (
    "_get_mhc_prefill_project_ffi",
    "_get_mhc_prefill_read_ffi",
    "mhc_prefill_project_tilelang",
    "mhc_prefill_read_tilelang",
    "mhc_prefill_write_tilelang",
)
