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

"""JAX TVM-FFI glue and native ``custom_vjp`` for TileLang ``mhc_coefficients``."""

from __future__ import annotations

import functools
import math
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ._kernel import (
    BWD_NUM_CTAS,
    make_mhc_coefficients_bwd_prim_func,
    make_mhc_coefficients_bwd_reduce_prim_func,
    make_mhc_coefficients_fwd_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_SM100_SAFE_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
_FWD_PRIM_CACHE: dict[tuple, object] = {}
_FWD_FFI_CACHE: dict[tuple, callable] = {}
_BWD_PRIM_CACHE: dict[tuple, object] = {}
_BWD_FFI_CACHE: dict[tuple, callable] = {}
_RED_PRIM_CACHE: dict[tuple, object] = {}
_RED_FFI_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _get_mhc_coefficients_fwd_ffi(n_tokens: int, hc_mult: int, n_iters: int, eps: float):
    """Return cached dynamic-``N`` TileLang ``mhc_coefficients`` forward FFI."""
    hc = int(hc_mult)
    prim_key = (hc, int(n_iters), float(eps))
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _FWD_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _FWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_coefficients_fwd_prim_func(
                hc_mult=hc,
                n_iters=int(n_iters),
                eps=float(eps),
            )
            _FWD_PRIM_CACHE[prim_key] = prim
        n = int(n_tokens)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((n, hc), jnp.float32),
                jax.ShapeDtypeStruct((n, hc), jnp.float32),
                jax.ShapeDtypeStruct((n, hc, hc), jnp.float32),
            ),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _FWD_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mhc_coefficients_bwd_ffi(n_tokens: int, hc_mult: int, n_iters: int, eps: float, num_ctas: int = BWD_NUM_CTAS):
    """Return cached dynamic-``N`` TileLang Stage-1 ``mhc_coefficients`` backward FFI."""
    hc = int(hc_mult)
    mix = hc * (hc + 2)
    c = int(num_ctas)
    prim_key = (hc, int(n_iters), float(eps), c)
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _BWD_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _BWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_coefficients_bwd_prim_func(
                hc_mult=hc,
                n_iters=int(n_iters),
                eps=float(eps),
                num_ctas=c,
            )
            _BWD_PRIM_CACHE[prim_key] = prim
        n = int(n_tokens)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((n, mix), jnp.float32),
                jax.ShapeDtypeStruct((c, mix), jnp.float32),
                jax.ShapeDtypeStruct((c, 3), jnp.float32),
            ),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _BWD_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mhc_coefficients_bwd_reduce_ffi(hc_mult: int, num_ctas: int = BWD_NUM_CTAS):
    """Return cached Stage-2 1-CTA reducer FFI for ``dBase`` & ``dScale``."""
    hc = int(hc_mult)
    mix = hc * (hc + 2)
    c = int(num_ctas)
    prim_key = (hc, c)
    with _LOCK:
        cached = _RED_FFI_CACHE.get(prim_key)
        if cached is not None:
            return cached
        prim = _RED_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_mhc_coefficients_bwd_reduce_prim_func(hc_mult=hc, num_ctas=c)
            _RED_PRIM_CACHE[prim_key] = prim
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((mix,), jnp.float32),
                jax.ShapeDtypeStruct((3,), jnp.float32),
            ),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _RED_FFI_CACHE[prim_key] = ffi
        return ffi


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
def _mhc_coefficients_core(
    logits: jax.Array,
    base: jax.Array,
    scale: jax.Array,
    hc_mult: int,
    n_iters: int,
    eps: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run single-launch TileLang ``mhc_coefficients`` forward with native TileLang backward VJP."""
    lead = logits.shape[:-1]
    n_tokens = math.prod(lead)
    hc = int(hc_mult)
    mix = hc * (hc + 2)
    flat = logits.reshape(n_tokens, mix)
    ffi = _get_mhc_coefficients_fwd_ffi(n_tokens, hc, int(n_iters), float(eps))
    pre, post, comb = ffi(flat, base, scale)
    return pre.reshape(*lead, hc), post.reshape(*lead, hc), comb.reshape(*lead, hc, hc)


def _mhc_coefficients_fwd(
    logits: jax.Array,
    base: jax.Array,
    scale: jax.Array,
    hc_mult: int,
    n_iters: int,
    eps: float,
):
    out = _mhc_coefficients_core(logits, base, scale, hc_mult, n_iters, eps)
    return out, (logits, base, scale)


def _mhc_coefficients_bwd(
    hc_mult: int,
    n_iters: int,
    eps: float,
    residuals: tuple[jax.Array, jax.Array, jax.Array],
    g: tuple[jax.Array, jax.Array, jax.Array],
):
    logits, base, scale = residuals
    g_pre, g_post, g_comb = g
    lead = logits.shape[:-1]
    n_tokens = math.prod(lead)
    hc = int(hc_mult)
    mix = hc * (hc + 2)
    if n_tokens == 0:
        return (
            jnp.empty(logits.shape, dtype=jnp.float32),
            jax.lax.broadcast(jnp.asarray(0.0, dtype=jnp.float32), (mix,)),
            jax.lax.broadcast(jnp.asarray(0.0, dtype=jnp.float32), (3,)),
        )
    bwd_ffi = _get_mhc_coefficients_bwd_ffi(n_tokens, hc, int(n_iters), float(eps), BWD_NUM_CTAS)
    red_ffi = _get_mhc_coefficients_bwd_reduce_ffi(hc, BWD_NUM_CTAS)
    d_logits, p_base, p_scale = bwd_ffi(
        logits.reshape(n_tokens, mix),
        base,
        scale,
        g_pre.astype(jnp.float32).reshape(n_tokens, hc),
        g_post.astype(jnp.float32).reshape(n_tokens, hc),
        g_comb.astype(jnp.float32).reshape(n_tokens, hc, hc),
    )
    d_base, d_scale = red_ffi(p_base, p_scale)
    return d_logits.reshape(*lead, mix), d_base, d_scale


_mhc_coefficients_core.defvjp(_mhc_coefficients_fwd, _mhc_coefficients_bwd)


def mhc_coefficients_tilelang(
    logits: jax.Array,
    base: jax.Array,
    scale: jax.Array,
    *,
    hc_mult: int = 4,
    n_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Execute ``mhc_coefficients`` natively on NVIDIA GPU via TileLang."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang mhc_coefficients requires both `tilelang` and `jax_tvm_ffi`.")
    return _mhc_coefficients_core(logits, base, scale, int(hc_mult), int(n_iters), float(eps))


__all__ = (
    "_get_mhc_coefficients_bwd_ffi",
    "_get_mhc_coefficients_bwd_reduce_ffi",
    "_get_mhc_coefficients_fwd_ffi",
    "mhc_coefficients_tilelang",
)
