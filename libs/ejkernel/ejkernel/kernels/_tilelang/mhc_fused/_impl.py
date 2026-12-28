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

"""JAX TVM-FFI glue and ``custom_vjp`` for TileLang ``mhc_collapse`` & ``mhc_expand``."""

from __future__ import annotations

import functools
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.kernels._xla.mhc_fused._xla_impl_fwd import (
    mhc_collapse as _xla_mhc_collapse,
)
from ejkernel.kernels._xla.mhc_fused._xla_impl_fwd import (
    mhc_expand as _xla_mhc_expand,
)
from ejkernel.kernels._xla.mhc_fused._xla_impl_fwd import (
    resolve_hidden_size,
)

from ._kernel import (
    _reduce_vec_layout,
    _stream_vec_layout,
    make_mhc_collapse_project_prim_func,
    make_mhc_collapse_read_prim_func,
    make_mhc_expand_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_SM100_SAFE_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}

_EXPAND_PRIM_CACHE: dict[tuple, object] = {}
_EXPAND_FFI_CACHE: dict[tuple, callable] = {}
_COLLAPSE_PROJ_PRIM_CACHE: dict[tuple, object] = {}
_COLLAPSE_PROJ_FFI_CACHE: dict[tuple, callable] = {}
_COLLAPSE_READ_PRIM_CACHE: dict[tuple, object] = {}
_COLLAPSE_READ_FFI_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _get_mhc_expand_ffi(n_tokens: int, hc: int, width: int, dtype):
    """Return cached dynamic-``N`` TileLang ``mhc_expand`` forward FFI."""
    hc_i, w_i = int(hc), int(width)
    vec, wv, bv = _stream_vec_layout(w_i, hc_i, dtype)
    use_vec = bv > 0
    prim_key = (hc_i, w_i, str(jnp.dtype(dtype)))
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _EXPAND_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _EXPAND_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_expand_prim_func(hc=hc_i, width=w_i, dtype=dtype)
            _EXPAND_PRIM_CACHE[prim_key] = prim
        n = int(n_tokens)
        out_shape = (n, hc_i, wv, vec) if use_vec else (n, hc_i, w_i)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct(out_shape, dtype),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _EXPAND_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mhc_collapse_project_ffi(n_tokens: int, hc: int, width: int, x_dtype, fn_dtype):
    """Return cached dynamic-``N`` TileLang Stage-1 ``mhc_collapse`` projection FFI."""
    hc_i, w_i = int(hc), int(width)
    mix = hc_i * (hc_i + 2)
    prim_key = (hc_i, w_i, str(jnp.dtype(x_dtype)), str(jnp.dtype(fn_dtype)))
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _COLLAPSE_PROJ_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _COLLAPSE_PROJ_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_collapse_project_prim_func(hc=hc_i, width=w_i, x_dtype=x_dtype, fn_dtype=fn_dtype)
            _COLLAPSE_PROJ_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct((int(n_tokens), mix + 1), jnp.float32),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _COLLAPSE_PROJ_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mhc_collapse_read_ffi(
    n_tokens: int,
    hc: int,
    width: int,
    hidden_size: int,
    sinkhorn_iters: int,
    eps: float,
    rms_eps: float,
    dtype,
):
    """Return cached dynamic-``N`` TileLang Stage-2 ``mhc_collapse`` read FFI."""
    hc_i, w_i = int(hc), int(width)
    vec, wv, bv = _stream_vec_layout(w_i, hc_i, dtype)
    use_vec = bv > 0
    prim_key = (hc_i, w_i, int(hidden_size), int(sinkhorn_iters), float(eps), float(rms_eps), str(jnp.dtype(dtype)))
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _COLLAPSE_READ_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _COLLAPSE_READ_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_collapse_read_prim_func(
                hc=hc_i,
                width=w_i,
                hidden_size=int(hidden_size),
                sinkhorn_iters=int(sinkhorn_iters),
                eps=float(eps),
                rms_eps=float(rms_eps),
                dtype=dtype,
            )
            _COLLAPSE_READ_PRIM_CACHE[prim_key] = prim
        n = int(n_tokens)
        col_shape = (n, wv, vec) if use_vec else (n, w_i)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((n, hc_i), jnp.float32),
                jax.ShapeDtypeStruct((n, hc_i, hc_i), jnp.float32),
                jax.ShapeDtypeStruct(col_shape, dtype),
            ),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _COLLAPSE_READ_FFI_CACHE[call_key] = ffi
        return ffi


@jax.custom_vjp
def _mhc_expand_core(x: jax.Array, out: jax.Array, post: jax.Array, comb: jax.Array) -> jax.Array:
    """Run single-launch 128-bit TileLang ``mhc_expand`` with exact XLA backward VJP."""
    batch, seq, hc, width = (int(s) for s in x.shape)
    n_tokens = batch * seq
    dtype = x.dtype
    out_c = out.astype(dtype) if out.dtype != dtype else out
    post_f32 = post.astype(jnp.float32) if post.dtype != jnp.float32 else post
    comb_f32 = comb.astype(jnp.float32) if comb.dtype != jnp.float32 else comb

    vec, wv, bv = _stream_vec_layout(width, hc, dtype)
    if bv > 0:
        x_view = x.reshape(n_tokens, hc, wv, vec)
        o_view = out_c.reshape(n_tokens, wv, vec)
    else:
        x_view = x.reshape(n_tokens, hc, width)
        o_view = out_c.reshape(n_tokens, width)

    ffi = _get_mhc_expand_ffi(n_tokens, hc, width, dtype)
    new_x = ffi(x_view, o_view, post_f32.reshape(n_tokens, hc), comb_f32.reshape(n_tokens, hc, hc))
    return new_x.reshape(batch, seq, hc, width)


def _mhc_expand_fwd(x: jax.Array, out: jax.Array, post: jax.Array, comb: jax.Array):
    return _mhc_expand_core(x, out, post, comb), (x, out, post, comb)


def _mhc_expand_bwd(residuals: tuple[jax.Array, jax.Array, jax.Array, jax.Array], g: jax.Array):
    x, out, post, comb = residuals
    _, vjp_fn = jax.vjp(_xla_mhc_expand, x, out, post, comb)
    return vjp_fn(g)


_mhc_expand_core.defvjp(_mhc_expand_fwd, _mhc_expand_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(4, 5, 6, 7, 8))
def _mhc_collapse_core(
    x: jax.Array,
    fn: jax.Array,
    base: jax.Array,
    scale: jax.Array,
    hidden_size: int | None,
    sinkhorn_iters: int,
    eps: float,
    rms_eps: float,
    axis_name: str | tuple[str, ...] | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run two-stage 128-bit TileLang ``mhc_collapse`` with exact XLA backward VJP."""
    batch, seq, hc, width = (int(s) for s in x.shape)
    n_tokens = batch * seq
    mix = hc * (hc + 2)
    full_hidden = resolve_hidden_size(width, hidden_size, axis_name)
    base_f32 = base.astype(jnp.float32) if base.dtype != jnp.float32 else base
    scale_f32 = scale.astype(jnp.float32) if scale.dtype != jnp.float32 else scale

    k = hc * width
    p_vec, kv, p_bv = _reduce_vec_layout(k, x.dtype, fn.dtype)
    if p_bv > 0:
        x_proj = x.reshape(n_tokens, kv, p_vec)
        fn_proj = fn.reshape(mix, kv, p_vec)
    else:
        x_proj = x.reshape(n_tokens, k)
        fn_proj = fn.reshape(mix, k)

    proj_ffi = _get_mhc_collapse_project_ffi(n_tokens, hc, width, x.dtype, fn.dtype)
    stats = proj_ffi(x_proj, fn_proj)
    if axis_name is not None:
        stats = jax.lax.psum(stats, axis_name)

    r_vec, r_wv, r_bv = _stream_vec_layout(width, hc, x.dtype)
    x_read = x.reshape(n_tokens, hc, r_wv, r_vec) if r_bv > 0 else x.reshape(n_tokens, hc, width)

    read_ffi = _get_mhc_collapse_read_ffi(
        n_tokens,
        hc,
        width,
        full_hidden,
        int(sinkhorn_iters),
        float(eps),
        float(rms_eps),
        x.dtype,
    )
    post, comb, collapsed = read_ffi(stats, base_f32, scale_f32, x_read)
    return post.reshape(batch, seq, hc), comb.reshape(batch, seq, hc, hc), collapsed.reshape(batch, seq, width)


def _mhc_collapse_fwd(
    x: jax.Array,
    fn: jax.Array,
    base: jax.Array,
    scale: jax.Array,
    hidden_size: int | None,
    sinkhorn_iters: int,
    eps: float,
    rms_eps: float,
    axis_name: str | tuple[str, ...] | None,
):
    out = _mhc_collapse_core(x, fn, base, scale, hidden_size, sinkhorn_iters, eps, rms_eps, axis_name)
    return out, (x, fn, base, scale)


def _mhc_collapse_bwd(
    hidden_size: int | None,
    sinkhorn_iters: int,
    eps: float,
    rms_eps: float,
    axis_name: str | tuple[str, ...] | None,
    residuals: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    g: tuple[jax.Array, jax.Array, jax.Array],
):
    x, fn, base, scale = residuals
    _, vjp_fn = jax.vjp(
        lambda x_, fn_, b_, s_: _xla_mhc_collapse(
            x_,
            fn_,
            b_,
            s_,
            hidden_size=hidden_size,
            sinkhorn_iters=sinkhorn_iters,
            eps=eps,
            rms_eps=rms_eps,
            axis_name=axis_name,
        ),
        x,
        fn,
        base,
        scale,
    )
    return vjp_fn(g)


_mhc_collapse_core.defvjp(_mhc_collapse_fwd, _mhc_collapse_bwd)


def mhc_expand_tilelang(
    x: jax.Array,
    out: jax.Array,
    post: jax.Array,
    comb: jax.Array,
) -> jax.Array:
    """Execute ``mhc_expand`` natively on NVIDIA GPU via TileLang."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang mhc_expand requires both `tilelang` and `jax_tvm_ffi`.")
    return _mhc_expand_core(x, out, post, comb)


def mhc_collapse_tilelang(
    x: jax.Array,
    fn: jax.Array,
    base: jax.Array,
    scale: jax.Array,
    *,
    hidden_size: int | None = None,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
    rms_eps: float = 1e-6,
    axis_name: str | tuple[str, ...] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Execute ``mhc_collapse`` natively on NVIDIA GPU via TileLang."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang mhc_collapse requires both `tilelang` and `jax_tvm_ffi`.")
    return _mhc_collapse_core(
        x,
        fn,
        base,
        scale,
        hidden_size,
        int(sinkhorn_iters),
        float(eps),
        float(rms_eps),
        axis_name,
    )


__all__ = (
    "_get_mhc_collapse_project_ffi",
    "_get_mhc_collapse_read_ffi",
    "_get_mhc_expand_ffi",
    "mhc_collapse_tilelang",
    "mhc_expand_tilelang",
)
