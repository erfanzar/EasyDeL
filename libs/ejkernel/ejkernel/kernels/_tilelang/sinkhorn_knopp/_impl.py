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

"""JAX TVM-FFI glue and native ``custom_vjp`` for TileLang Sinkhorn-Knopp projection."""

from __future__ import annotations

import functools
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ._kernel import make_sinkhorn_knopp_bwd_prim_func, make_sinkhorn_knopp_fwd_prim_func

# Explicit IEEE-754 division precision (no --use_fast_math) across 20 Sinkhorn iterations.
_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK", "--prec-div=true")
_SM100_SAFE_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
_FWD_PRIM_CACHE: dict[tuple, object] = {}
_FWD_FFI_CACHE: dict[tuple, callable] = {}
_BWD_PRIM_CACHE: dict[tuple, object] = {}
_BWD_FFI_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _get_sinkhorn_fwd_ffi(n_matrices: int, rows: int, cols: int, n_iters: int, eps: float, dtype):
    """Return cached dynamic-``N`` Sinkhorn-Knopp forward FFI."""
    prim_key = (int(rows), int(cols), int(n_iters), float(eps), str(jnp.dtype(dtype)))
    call_key = (prim_key, int(n_matrices))
    with _LOCK:
        cached = _FWD_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _FWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_sinkhorn_knopp_fwd_prim_func(
                rows=int(rows),
                cols=int(cols),
                n_iters=int(n_iters),
                eps=float(eps),
                dtype=dtype,
            )
            _FWD_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((int(n_matrices), int(rows), int(cols)), dtype),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FWD_FFI_CACHE[call_key] = ffi
        return ffi


def _get_sinkhorn_bwd_ffi(n_matrices: int, rows: int, cols: int, n_iters: int, eps: float, dtype):
    """Return cached dynamic-``N`` Sinkhorn-Knopp backward FFI."""
    prim_key = (int(rows), int(cols), int(n_iters), float(eps), str(jnp.dtype(dtype)))
    call_key = (prim_key, int(n_matrices))
    with _LOCK:
        cached = _BWD_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _BWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_sinkhorn_knopp_bwd_prim_func(
                rows=int(rows),
                cols=int(cols),
                n_iters=int(n_iters),
                eps=float(eps),
                dtype=dtype,
            )
            _BWD_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((int(n_matrices), int(rows), int(cols)), dtype),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_FFI_CACHE[call_key] = ffi
        return ffi


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def _sinkhorn_knopp_core(matrix: jax.Array, n_iters: int, eps: float) -> jax.Array:
    """Run fused TileLang Sinkhorn-Knopp forward with native single-launch TileLang backward."""
    orig_shape = matrix.shape
    rows, cols = int(orig_shape[-2]), int(orig_shape[-1])
    n_matrices = int(matrix.size) // (rows * cols)
    if n_matrices == 0:
        return matrix
    flat = matrix.reshape(n_matrices, rows, cols)
    ffi = _get_sinkhorn_fwd_ffi(n_matrices, rows, cols, int(n_iters), float(eps), matrix.dtype)
    return ffi(flat).reshape(orig_shape)


def _sinkhorn_knopp_fwd(matrix: jax.Array, n_iters: int, eps: float):
    return _sinkhorn_knopp_core(matrix, n_iters, eps), matrix


def _sinkhorn_knopp_bwd(n_iters: int, eps: float, residual: jax.Array, g: jax.Array):
    orig_shape = residual.shape
    rows, cols = int(orig_shape[-2]), int(orig_shape[-1])
    n_matrices = int(residual.size) // (rows * cols)
    if n_matrices == 0:
        return (g.astype(residual.dtype),)
    flat_x = residual.reshape(n_matrices, rows, cols)
    flat_g = (g.astype(residual.dtype) if g.dtype != residual.dtype else g).reshape(n_matrices, rows, cols)
    ffi = _get_sinkhorn_bwd_ffi(n_matrices, rows, cols, int(n_iters), float(eps), residual.dtype)
    return (ffi(flat_x, flat_g).reshape(orig_shape),)


_sinkhorn_knopp_core.defvjp(_sinkhorn_knopp_fwd, _sinkhorn_knopp_bwd)


def sinkhorn_knopp_tilelang(matrix: jax.Array, *, n_iters: int = 20, eps: float = 1e-6) -> jax.Array:
    """Execute Sinkhorn-Knopp projection natively on GPU via TileLang."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang sinkhorn_knopp requires both `tilelang` and `jax_tvm_ffi`.")
    return _sinkhorn_knopp_core(matrix, int(n_iters), float(eps))


__all__ = ("_get_sinkhorn_bwd_ffi", "_get_sinkhorn_fwd_ffi", "sinkhorn_knopp_tilelang")
