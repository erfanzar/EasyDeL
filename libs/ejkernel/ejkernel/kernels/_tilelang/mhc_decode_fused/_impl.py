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

"""JAX TVM-FFI glue for single-launch TileLang ``mhc_decode_read`` & ``mhc_decode_write``."""

from __future__ import annotations

import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.kernels._xla.mhc_decode_fused._xla_impl import gate_table_layout

from ._kernel import (
    _stream_vec_layout_local,
    make_mhc_collapse_prim_func,
    make_mhc_decode_read_prim_func,
    make_mhc_decode_sinkhorn_prim_func,
    make_mhc_decode_write_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_SM100_SAFE_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
_DECODE_SPLIT_MIN_TOKENS = 64

_READ_PRIM_CACHE: dict[tuple, object] = {}
_READ_FFI_CACHE: dict[tuple, callable] = {}
_SINKHORN_PRIM_CACHE: dict[tuple, object] = {}
_SINKHORN_FFI_CACHE: dict[tuple, callable] = {}
_COLLAPSE_PRIM_CACHE: dict[tuple, object] = {}
_COLLAPSE_FFI_CACHE: dict[tuple, callable] = {}
_WRITE_PRIM_CACHE: dict[tuple, object] = {}
_WRITE_FFI_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _get_mhc_collapse_ffi(n_tokens: int, hc: int, width: int, dtype):
    """Return cached dynamic-``N`` TileLang zero-barrier 128-bit stream-collapse FFI (shared by decode & prefill)."""
    hc_i, w_i = int(hc), int(width)
    vec, wv, bv = _stream_vec_layout_local(w_i, hc_i, dtype)
    use_vec = bv > 0
    prim_key = (hc_i, w_i, str(jnp.dtype(dtype)))
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _COLLAPSE_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _COLLAPSE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_collapse_prim_func(hc=hc_i, width=w_i, dtype=dtype)
            _COLLAPSE_PRIM_CACHE[prim_key] = prim
        n = int(n_tokens)
        col_shape = (n, wv, vec) if use_vec else (n, w_i)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct(col_shape, dtype),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _COLLAPSE_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mhc_decode_sinkhorn_ffi(n_tokens: int, hc: int, n_iters: int, eps: float):
    """Return cached dynamic-``N`` TileLang 1-thread-per-token decode Sinkhorn FFI."""
    hc_i = int(hc)
    _, lanes = gate_table_layout(hc_i)
    prim_key = (hc_i, int(n_iters), float(eps))
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _SINKHORN_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _SINKHORN_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_decode_sinkhorn_prim_func(hc=hc_i, n_iters=int(n_iters), eps=float(eps))
            _SINKHORN_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((1, int(n_tokens), lanes), jnp.float32),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _SINKHORN_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mhc_decode_read_ffi(n_tokens: int, hc: int, width: int, n_iters: int, eps: float, dtype):
    """Return cached dynamic-``N`` TileLang ``mhc_decode_read`` FFI."""
    hc_i, w_i = int(hc), int(width)
    _, lanes = gate_table_layout(hc_i)
    vec, wv, bv = _stream_vec_layout_local(w_i, hc_i, dtype)
    use_vec = bv > 0
    prim_key = (hc_i, w_i, int(n_iters), float(eps), str(jnp.dtype(dtype)))
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _READ_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _READ_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_decode_read_prim_func(
                hc=hc_i,
                width=w_i,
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
                jax.ShapeDtypeStruct((1, n, lanes), jnp.float32),
                jax.ShapeDtypeStruct(col_shape, dtype),
            ),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _READ_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mhc_decode_write_ffi(n_tokens: int, splits: int, hc: int, width: int, dtype):
    """Return cached dynamic-``(N, S_SPLITS)`` TileLang ``mhc_decode_write`` FFI."""
    hc_i, w_i = int(hc), int(width)
    vec, wv, bv = _stream_vec_layout_local(w_i, hc_i, dtype)
    use_vec = bv > 0
    prim_key = (hc_i, w_i, str(jnp.dtype(dtype)))
    call_key = (prim_key, int(n_tokens), int(splits))
    with _LOCK:
        cached = _WRITE_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _WRITE_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_decode_write_prim_func(hc=hc_i, width=w_i, dtype=dtype)
            _WRITE_PRIM_CACHE[prim_key] = prim
        n = int(n_tokens)
        out_shape = (n, hc_i, wv, vec) if use_vec else (n, hc_i, w_i)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct(out_shape, dtype),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _WRITE_FFI_CACHE[call_key] = ffi
        return ffi


def mhc_decode_read_tilelang(
    logits: jax.Array,
    base: jax.Array,
    scale: jax.Array,
    streams: jax.Array,
    *,
    tokens: int,
    hc: int,
    width: int,
    n_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[jax.Array, jax.Array]:
    """Execute ``mhc_decode_read`` natively on NVIDIA GPU via TileLang."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang mhc_decode_read requires both `tilelang` and `jax_tvm_ffi`.")
    logits_f32 = logits.astype(jnp.float32) if logits.dtype != jnp.float32 else logits
    base_f32 = base.astype(jnp.float32) if base.dtype != jnp.float32 else base
    scale_f32 = scale.astype(jnp.float32) if scale.dtype != jnp.float32 else scale
    dtype = streams.dtype

    vec, wv, bv = _stream_vec_layout_local(width, hc, dtype)
    s_view = streams.reshape(tokens, hc, wv, vec) if bv > 0 else streams.reshape(tokens, hc, width)

    if tokens >= _DECODE_SPLIT_MIN_TOKENS:
        sinkhorn_ffi = _get_mhc_decode_sinkhorn_ffi(tokens, hc, int(n_iters), float(eps))
        collapse_ffi = _get_mhc_collapse_ffi(tokens, hc, width, dtype)
        table = sinkhorn_ffi(logits_f32, base_f32, scale_f32)
        collapsed = collapse_ffi(table.reshape(tokens, table.shape[2]), s_view)
        return table, collapsed.reshape(tokens, width)

    ffi = _get_mhc_decode_read_ffi(tokens, hc, width, int(n_iters), float(eps), dtype)
    table, collapsed = ffi(logits_f32, base_f32, scale_f32, s_view)
    return table, collapsed.reshape(tokens, width)


def mhc_decode_write_tilelang(
    streams: jax.Array,
    out: jax.Array,
    table: jax.Array,
    *,
    tokens: int,
    hc: int,
    width: int,
) -> jax.Array:
    """Execute ``mhc_decode_write`` natively on NVIDIA GPU via TileLang."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang mhc_decode_write requires both `tilelang` and `jax_tvm_ffi`.")
    dtype = streams.dtype
    out_c = out.astype(dtype) if out.dtype != dtype else out
    table_f32 = table.astype(jnp.float32) if table.dtype != jnp.float32 else table
    splits = int(table_f32.shape[0])

    vec, wv, bv = _stream_vec_layout_local(width, hc, dtype)
    if bv > 0:
        s_view = streams.reshape(tokens, hc, wv, vec)
        o_view = out_c.reshape(tokens, wv, vec)
    else:
        s_view = streams.reshape(tokens, hc, width)
        o_view = out_c.reshape(tokens, width)

    ffi = _get_mhc_decode_write_ffi(tokens, splits, hc, width, dtype)
    new_streams = ffi(s_view, o_view, table_f32)
    return new_streams.reshape(tokens, hc * width)


__all__ = (
    "_get_mhc_decode_read_ffi",
    "_get_mhc_decode_write_ffi",
    "mhc_decode_read_tilelang",
    "mhc_decode_write_tilelang",
)
