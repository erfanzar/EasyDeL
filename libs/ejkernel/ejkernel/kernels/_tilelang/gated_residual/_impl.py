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

"""JAX TVM-FFI glue and native ``custom_vjp`` for TileLang ``gated_residual`` ops."""

from __future__ import annotations

import functools
import math
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ._kernel import (
    _pred_vec_layout,
    make_gated_residual_inject_bwd_prim_func,
    make_gated_residual_inject_fwd_prim_func,
    make_gated_residual_mix_mean_bwd_prim_func,
    make_gated_residual_mix_mean_fwd_prim_func,
)

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_FAST_MATH_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK", "--use_fast_math")
_LOW_PREC_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)})
_SM100_SAFE_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}

_MIX_FWD_PRIM_CACHE: dict[tuple, object] = {}
_MIX_FWD_FFI_CACHE: dict[tuple, callable] = {}
_MIX_BWD_PRIM_CACHE: dict[tuple, object] = {}
_MIX_BWD_FFI_CACHE: dict[tuple, callable] = {}

_INJ_FWD_PRIM_CACHE: dict[tuple, object] = {}
_INJ_FWD_FFI_CACHE: dict[tuple, callable] = {}
_INJ_BWD_PRIM_CACHE: dict[tuple, object] = {}
_INJ_BWD_FFI_CACHE: dict[tuple, callable] = {}
_LOCK = threading.Lock()


def _get_mix_mean_fwd_ffi(n_tokens: int, hc: int, hidden: int, up_dtype, normed_dtype, out_dtype):
    """Return cached dynamic-``N`` TileLang ``gated_residual_mix_mean`` forward FFI."""
    hc_i, h_i = int(hc), int(hidden)
    vec, wv, bv = _pred_vec_layout(h_i, up_dtype, normed_dtype, out_dtype, max_bv=256)
    use_vec = bv > 0
    use_fast_exp = jnp.dtype(out_dtype) in _LOW_PREC_DTYPES
    prim_key = (hc_i, h_i, str(jnp.dtype(up_dtype)), str(jnp.dtype(normed_dtype)), str(jnp.dtype(out_dtype)))
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _MIX_FWD_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _MIX_FWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_gated_residual_mix_mean_fwd_prim_func(
                hc_count=hc_i,
                hidden=h_i,
                up_dtype=up_dtype,
                normed_dtype=normed_dtype,
                out_dtype=out_dtype,
                use_fast_exp=use_fast_exp,
            )
            _MIX_FWD_PRIM_CACHE[prim_key] = prim
        n = int(n_tokens)
        out_shape = (n, wv, vec) if use_vec else (n, h_i)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct(out_shape, out_dtype),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_FAST_MATH_COMPILE_FLAGS if use_fast_exp else _DEFAULT_COMPILE_FLAGS,
        )
        _MIX_FWD_FFI_CACHE[call_key] = ffi
        return ffi


def _get_mix_mean_bwd_ffi(n_tokens: int, hc: int, hidden: int, up_dtype, normed_dtype, dy_dtype):
    """Return cached dynamic-``N`` TileLang ``gated_residual_mix_mean`` backward FFI."""
    hc_i, h_i = int(hc), int(hidden)
    vec, wv, bv = _pred_vec_layout(h_i, up_dtype, normed_dtype, dy_dtype, max_bv=256)
    use_vec = bv > 0
    use_fast_exp = (jnp.dtype(up_dtype) in _LOW_PREC_DTYPES) and (jnp.dtype(normed_dtype) in _LOW_PREC_DTYPES)
    prim_key = (hc_i, h_i, str(jnp.dtype(up_dtype)), str(jnp.dtype(normed_dtype)), str(jnp.dtype(dy_dtype)))
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _MIX_BWD_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _MIX_BWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_gated_residual_mix_mean_bwd_prim_func(
                hc_count=hc_i,
                hidden=h_i,
                up_dtype=up_dtype,
                normed_dtype=normed_dtype,
                dy_dtype=dy_dtype,
                use_fast_exp=use_fast_exp,
            )
            _MIX_BWD_PRIM_CACHE[prim_key] = prim
        n = int(n_tokens)
        grad_shape = (n, hc_i, wv, vec) if use_vec else (n, hc_i, h_i)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct(grad_shape, up_dtype),
                jax.ShapeDtypeStruct(grad_shape, normed_dtype),
            ),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_FAST_MATH_COMPILE_FLAGS if use_fast_exp else _DEFAULT_COMPILE_FLAGS,
        )
        _MIX_BWD_FFI_CACHE[call_key] = ffi
        return ffi


def _get_inject_fwd_ffi(n_tokens: int, hc: int, hidden: int, x_dtype, y_dtype, w_dtype, out_dtype):
    """Return cached dynamic-``N`` TileLang ``gated_residual_inject`` forward FFI."""
    hc_i, h_i = int(hc), int(hidden)
    vec, wv, bv = _pred_vec_layout(h_i, x_dtype, y_dtype, out_dtype, max_bv=256)
    use_vec = bv > 0
    prim_key = (
        hc_i,
        h_i,
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(y_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(out_dtype)),
    )
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _INJ_FWD_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _INJ_FWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_gated_residual_inject_fwd_prim_func(
                hc_count=hc_i,
                hidden=h_i,
                x_dtype=x_dtype,
                y_dtype=y_dtype,
                w_dtype=w_dtype,
                out_dtype=out_dtype,
            )
            _INJ_FWD_PRIM_CACHE[prim_key] = prim
        n = int(n_tokens)
        out_shape = (n, hc_i, wv, vec) if use_vec else (n, hc_i, h_i)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct(out_shape, out_dtype),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _INJ_FWD_FFI_CACHE[call_key] = ffi
        return ffi


def _get_inject_bwd_ffi(n_tokens: int, hc: int, hidden: int, y_dtype, w_dtype, g_dtype):
    """Return cached dynamic-``N`` TileLang ``gated_residual_inject`` backward FFI."""
    hc_i, h_i = int(hc), int(hidden)
    vec, wv, bv = _pred_vec_layout(h_i, y_dtype, g_dtype, max_bv=256)
    use_vec = bv > 0
    prim_key = (hc_i, h_i, str(jnp.dtype(y_dtype)), str(jnp.dtype(w_dtype)), str(jnp.dtype(g_dtype)))
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _INJ_BWD_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _INJ_BWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_gated_residual_inject_bwd_prim_func(
                hc_count=hc_i,
                hidden=h_i,
                y_dtype=y_dtype,
                w_dtype=w_dtype,
                g_dtype=g_dtype,
            )
            _INJ_BWD_PRIM_CACHE[prim_key] = prim
        n = int(n_tokens)
        dy_shape = (n, wv, vec) if use_vec else (n, h_i)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct(dy_shape, y_dtype),
                jax.ShapeDtypeStruct((n, hc_i), w_dtype),
            ),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _INJ_BWD_FFI_CACHE[call_key] = ffi
        return ffi


@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def _gated_residual_mix_mean_core(up_logits: jax.Array, normed: jax.Array, hc_count: int) -> jax.Array:
    """Fused 128-bit TileLang ``mean_c(sigmoid(up_logits[c]) * normed[c])`` with native backward."""
    hc = int(hc_count)
    lead = up_logits.shape[:-1]
    n_tokens = math.prod(lead)
    hidden = int(up_logits.shape[-1]) // hc
    out_dtype = jnp.result_type(up_logits.dtype, normed.dtype)
    vec, wv, bv = _pred_vec_layout(hidden, up_logits.dtype, normed.dtype, out_dtype, max_bv=256)
    if bv > 0:
        u_view = up_logits.reshape(n_tokens, hc, wv, vec)
        n_view = normed.reshape(n_tokens, hc, wv, vec)
    else:
        u_view = up_logits.reshape(n_tokens, hc, hidden)
        n_view = normed.reshape(n_tokens, hc, hidden)
    ffi = _get_mix_mean_fwd_ffi(n_tokens, hc, hidden, up_logits.dtype, normed.dtype, out_dtype)
    return ffi(u_view, n_view).reshape(*lead, hidden)


def _gated_residual_mix_mean_fwd(up_logits: jax.Array, normed: jax.Array, hc_count: int):
    return _gated_residual_mix_mean_core(up_logits, normed, hc_count), (up_logits, normed)


def _gated_residual_mix_mean_bwd(hc_count: int, residuals: tuple[jax.Array, jax.Array], dy: jax.Array):
    up_logits, normed = residuals
    hc = int(hc_count)
    lead = up_logits.shape[:-1]
    n_tokens = math.prod(lead)
    hidden = int(up_logits.shape[-1]) // hc
    dy_dt = dy.dtype if jnp.dtype(dy.dtype) in (jnp.float16, jnp.bfloat16, jnp.float32) else jnp.float32
    dy_c = dy.astype(dy_dt) if dy.dtype != dy_dt else dy

    vec, wv, bv = _pred_vec_layout(hidden, up_logits.dtype, normed.dtype, dy_dt, max_bv=256)
    if bv > 0:
        u_view = up_logits.reshape(n_tokens, hc, wv, vec)
        n_view = normed.reshape(n_tokens, hc, wv, vec)
        g_view = dy_c.reshape(n_tokens, wv, vec)
    else:
        u_view = up_logits.reshape(n_tokens, hc, hidden)
        n_view = normed.reshape(n_tokens, hc, hidden)
        g_view = dy_c.reshape(n_tokens, hidden)

    bwd_ffi = _get_mix_mean_bwd_ffi(n_tokens, hc, hidden, up_logits.dtype, normed.dtype, dy_dt)
    d_up, d_normed = bwd_ffi(u_view, n_view, g_view)
    return d_up.reshape(up_logits.shape), d_normed.reshape(normed.shape)


_gated_residual_mix_mean_core.defvjp(_gated_residual_mix_mean_fwd, _gated_residual_mix_mean_bwd)


@jax.custom_vjp
def _gated_residual_inject_core(
    hyper_input: jax.Array,
    sublayer_output: jax.Array,
    injection_weights: jax.Array,
) -> jax.Array:
    """Fused 128-bit TileLang ``hyper_input + flatten(sublayer * weights)`` with native backward."""
    lead = hyper_input.shape[:-1]
    n_tokens = math.prod(lead)
    hc = int(injection_weights.shape[-1])
    hidden = int(sublayer_output.shape[-1])
    out_dtype = jnp.result_type(hyper_input.dtype, sublayer_output.dtype, injection_weights.dtype)

    vec, wv, bv = _pred_vec_layout(hidden, hyper_input.dtype, sublayer_output.dtype, out_dtype, max_bv=256)
    if bv > 0:
        x_view = hyper_input.reshape(n_tokens, hc, wv, vec)
        y_view = sublayer_output.reshape(n_tokens, wv, vec)
    else:
        x_view = hyper_input.reshape(n_tokens, hc, hidden)
        y_view = sublayer_output.reshape(n_tokens, hidden)
    w_view = injection_weights.reshape(n_tokens, hc)

    ffi = _get_inject_fwd_ffi(
        n_tokens, hc, hidden, hyper_input.dtype, sublayer_output.dtype, injection_weights.dtype, out_dtype
    )
    return ffi(x_view, y_view, w_view).reshape(hyper_input.shape)


def _gated_residual_inject_fwd(
    hyper_input: jax.Array,
    sublayer_output: jax.Array,
    injection_weights: jax.Array,
):
    out = _gated_residual_inject_core(hyper_input, sublayer_output, injection_weights)
    # Save ONLY (sublayer_output, injection_weights) + tiny dtype carrier for hyper_input (zero 4*H residual!).
    return out, (sublayer_output, injection_weights, hyper_input.reshape(-1)[:1])


def _gated_residual_inject_bwd(
    residuals: tuple[jax.Array, jax.Array, jax.Array],
    g: jax.Array,
):
    sublayer_output, injection_weights, hyper_carrier = residuals
    lead = sublayer_output.shape[:-1]
    n_tokens = math.prod(lead)
    hc = int(injection_weights.shape[-1])
    hidden = int(sublayer_output.shape[-1])
    hyper_dtype = hyper_carrier.dtype
    g_dt = g.dtype if jnp.dtype(g.dtype) in (jnp.float16, jnp.bfloat16, jnp.float32) else jnp.float32
    g_c = g.astype(g_dt) if g.dtype != g_dt else g

    vec, wv, bv = _pred_vec_layout(hidden, sublayer_output.dtype, g_dt, max_bv=256)
    if bv > 0:
        y_view = sublayer_output.reshape(n_tokens, wv, vec)
        g_view = g_c.reshape(n_tokens, hc, wv, vec)
    else:
        y_view = sublayer_output.reshape(n_tokens, hidden)
        g_view = g_c.reshape(n_tokens, hc, hidden)
    w_view = injection_weights.reshape(n_tokens, hc)

    bwd_ffi = _get_inject_bwd_ffi(n_tokens, hc, hidden, sublayer_output.dtype, injection_weights.dtype, g_dt)
    d_sub, d_w = bwd_ffi(y_view, w_view, g_view)
    # Zero-copy identity for d_hyper when dtypes match (saves a full [N, hc, H] HBM write!).
    d_hyper = g if g.dtype == hyper_dtype else g.astype(hyper_dtype)
    return d_hyper, d_sub.reshape(sublayer_output.shape), d_w.reshape(injection_weights.shape)


_gated_residual_inject_core.defvjp(_gated_residual_inject_fwd, _gated_residual_inject_bwd)


def gated_residual_mix_mean_tilelang(
    up_logits: jax.Array,
    normed: jax.Array,
    *,
    hc_count: int = 4,
) -> jax.Array:
    """Execute ``gated_residual_mix_mean`` natively on NVIDIA GPU via TileLang."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang gated_residual_mix_mean requires both `tilelang` and `jax_tvm_ffi`.")
    return _gated_residual_mix_mean_core(up_logits, normed, int(hc_count))


def gated_residual_inject_tilelang(
    hyper_input: jax.Array,
    sublayer_output: jax.Array,
    injection_weights: jax.Array,
) -> jax.Array:
    """Execute ``gated_residual_inject`` natively on NVIDIA GPU via TileLang."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang gated_residual_inject requires both `tilelang` and `jax_tvm_ffi`.")
    return _gated_residual_inject_core(hyper_input, sublayer_output, injection_weights)


__all__ = (
    "_get_inject_bwd_ffi",
    "_get_inject_fwd_ffi",
    "_get_mix_mean_bwd_ffi",
    "_get_mix_mean_fwd_ffi",
    "gated_residual_inject_tilelang",
    "gated_residual_mix_mean_tilelang",
)
