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

"""JAX TVM-FFI glue for native TileLang Sinkhorn-Knopp projection."""

from __future__ import annotations

import functools
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.kernels._xla.sinkhorn_knopp._interface import sinkhorn_knopp as _xla_sinkhorn_knopp

from ._kernel import make_sinkhorn_knopp_fwd_prim_func

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_FWD_PRIM_CACHE: dict[tuple, object] = {}
_FWD_FFI_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _get_sinkhorn_fwd_ffi(n_matrices: int, rows: int, cols: int, n_iters: int, eps: float, dtype):
    """Return cached dynamic-N Sinkhorn-Knopp forward FFI."""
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
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FWD_FFI_CACHE[call_key] = ffi
        return ffi


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def _sinkhorn_knopp_core(matrix: jax.Array, n_iters: int, eps: float) -> jax.Array:
    """Run fused TileLang Sinkhorn-Knopp forward with exact XLA-reference backward VJP."""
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
    _, vjp_fn = jax.vjp(lambda x: _xla_sinkhorn_knopp(x, n_iters=n_iters, eps=eps), residual)
    return (vjp_fn(g)[0],)


_sinkhorn_knopp_core.defvjp(_sinkhorn_knopp_fwd, _sinkhorn_knopp_bwd)


def sinkhorn_knopp_tilelang(matrix: jax.Array, *, n_iters: int = 20, eps: float = 1e-6) -> jax.Array:
    """Execute Sinkhorn-Knopp projection natively on GPU via TileLang."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang sinkhorn_knopp requires both `tilelang` and `jax_tvm_ffi`.")
    return _sinkhorn_knopp_core(matrix, int(n_iters), float(eps))


__all__ = ("_get_sinkhorn_fwd_ffi", "sinkhorn_knopp_tilelang")
