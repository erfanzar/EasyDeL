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
from jax import lax

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ._inject_norm_kernel import (
    make_gated_residual_dw_reduce_prim_func,
    make_gated_residual_inject_rms_norm_bwd_prim_func,
    make_gated_residual_inject_rms_norm_fwd_prim_func,
    resolve_inject_rms_norm_bwd_blocks,
)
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
_ALL_PREC_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})
_SM100_SAFE_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}


@functools.lru_cache(maxsize=1)
def _has_cute_sm100_inject_norm() -> bool:
    """Return True when Blackwell SM100/SM103 CuTe DSL ``inject_rms_norm`` kernels are available."""
    try:
        from ..._cute.gated_residual import has_blackwell_cute_gated_residual_support

        return bool(has_blackwell_cute_gated_residual_support())
    except Exception:
        return False


def _use_cute_sm100_inject_rms_norm_fwd(
    *,
    hc: int,
    hidden: int,
    x_dtype,
    y_dtype,
    w_dtype,
    nw_dtype,
    updated_dtype,
    compute_dtype,
    norm_out_dtype,
) -> bool:
    """Return True when Blackwell CuTe SM100 ``inject_rms_norm`` forward fast path applies."""
    if not _has_cute_sm100_inject_norm():
        return False
    if (
        jnp.dtype(x_dtype) not in _LOW_PREC_DTYPES
        or jnp.dtype(y_dtype) not in _LOW_PREC_DTYPES
        or jnp.dtype(updated_dtype) not in _LOW_PREC_DTYPES
    ):
        return False
    if (
        jnp.dtype(w_dtype) not in _ALL_PREC_DTYPES
        or jnp.dtype(nw_dtype) not in _ALL_PREC_DTYPES
        or jnp.dtype(compute_dtype) not in _ALL_PREC_DTYPES
        or jnp.dtype(norm_out_dtype) not in _ALL_PREC_DTYPES
    ):
        return False
    from ..._cute.gated_residual import resolve_cute_inject_norm_tiling

    mode, _ = resolve_cute_inject_norm_tiling(int(hidden), int(hc))
    return mode != "none"


def _use_cute_sm100_inject_rms_norm_bwd(
    *,
    hc: int,
    hidden: int,
    has_weight: bool,
    x_dtype,
    y_dtype,
    w_dtype,
    nw_dtype,
    u_dtype,
    ds_dtype,
    dn_dtype,
) -> bool:
    """Return True when Blackwell CuTe SM100 ``inject_rms_norm`` backward fast path applies."""
    if not _has_cute_sm100_inject_norm():
        return False
    if (
        jnp.dtype(x_dtype) not in _LOW_PREC_DTYPES
        or jnp.dtype(y_dtype) not in _LOW_PREC_DTYPES
        or jnp.dtype(u_dtype) not in _LOW_PREC_DTYPES
    ):
        return False
    if (
        jnp.dtype(w_dtype) not in _ALL_PREC_DTYPES
        or jnp.dtype(nw_dtype) not in _ALL_PREC_DTYPES
        or jnp.dtype(ds_dtype) not in _ALL_PREC_DTYPES
        or jnp.dtype(dn_dtype) not in _ALL_PREC_DTYPES
    ):
        return False
    from ..._cute.gated_residual import can_use_cute_inject_norm_bwd

    return bool(can_use_cute_inject_norm_bwd(hidden=int(hidden), hc_count=int(hc), has_weight=bool(has_weight)))


def _use_cute_sm100_dw_reduce(*, dim: int, w_dtype) -> bool:
    """Return True when Blackwell CuTe SM100 single-wave ``DWPartials`` reducer applies."""
    return (
        _has_cute_sm100_inject_norm()
        and int(dim) >= 128
        and (int(dim) % 4) == 0
        and jnp.dtype(w_dtype) in _ALL_PREC_DTYPES
    )


_MIX_FWD_PRIM_CACHE: dict[tuple, object] = {}
_MIX_FWD_FFI_CACHE: dict[tuple, callable] = {}
_MIX_BWD_PRIM_CACHE: dict[tuple, object] = {}
_MIX_BWD_FFI_CACHE: dict[tuple, callable] = {}

_INJ_FWD_PRIM_CACHE: dict[tuple, object] = {}
_INJ_FWD_FFI_CACHE: dict[tuple, callable] = {}
_INJ_BWD_PRIM_CACHE: dict[tuple, object] = {}
_INJ_BWD_FFI_CACHE: dict[tuple, callable] = {}

_INJ_NORM_FWD_PRIM_CACHE: dict[tuple, object] = {}
_INJ_NORM_FWD_FFI_CACHE: dict[tuple, callable] = {}
_INJ_NORM_BWD_PRIM_CACHE: dict[tuple, object] = {}
_INJ_NORM_BWD_FFI_CACHE: dict[tuple, callable] = {}
_DW_RED_PRIM_CACHE: dict[tuple, object] = {}
_DW_RED_FFI_CACHE: dict[tuple, callable] = {}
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


def _get_inject_rms_norm_fwd_ffi(
    *,
    n_tokens: int,
    hc: int,
    hidden: int,
    has_weight: bool,
    eps: float,
    scale_offset: float,
    fp32_scale: bool,
    x_dtype,
    y_dtype,
    w_dtype,
    nw_dtype,
    updated_dtype,
    compute_dtype,
    norm_out_dtype,
    save_rstd: bool,
):
    """Return cached dynamic-``N`` TileLang ``gated_residual_inject_rms_norm`` forward FFI."""
    hc_i, h_i = int(hc), int(hidden)
    vec, wv, bv = _pred_vec_layout(
        h_i,
        x_dtype,
        y_dtype,
        updated_dtype,
        norm_out_dtype,
        nw_dtype if has_weight else updated_dtype,
        max_bv=256,
    )
    use_vec = bv > 0
    prim_key = (
        hc_i,
        h_i,
        bool(has_weight),
        float(eps),
        float(scale_offset),
        bool(fp32_scale),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(y_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(nw_dtype)),
        str(jnp.dtype(updated_dtype)),
        str(jnp.dtype(compute_dtype)),
        str(jnp.dtype(norm_out_dtype)),
        bool(save_rstd),
    )
    call_key = (prim_key, int(n_tokens))
    with _LOCK:
        cached = _INJ_NORM_FWD_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _INJ_NORM_FWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_gated_residual_inject_rms_norm_fwd_prim_func(
                hc_count=hc_i,
                hidden=h_i,
                has_weight=bool(has_weight),
                eps=float(eps),
                scale_offset=float(scale_offset),
                fp32_scale=bool(fp32_scale),
                x_dtype=x_dtype,
                y_dtype=y_dtype,
                w_dtype=w_dtype,
                nw_dtype=nw_dtype,
                updated_dtype=updated_dtype,
                compute_dtype=compute_dtype,
                norm_out_dtype=norm_out_dtype,
                save_rstd=bool(save_rstd),
            )
            _INJ_NORM_FWD_PRIM_CACHE[prim_key] = prim
        n = int(n_tokens)
        out_shape = (n, hc_i, wv, vec) if use_vec else (n, hc_i, h_i)
        rstd_shape = (n, hc_i) if save_rstd else (1, 1)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct(out_shape, updated_dtype),
                jax.ShapeDtypeStruct(out_shape, norm_out_dtype),
                jax.ShapeDtypeStruct(rstd_shape, jnp.float32),
            ),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _INJ_NORM_FWD_FFI_CACHE[call_key] = ffi
        return ffi


def _get_inject_rms_norm_bwd_ffi(
    *,
    n_tokens: int,
    num_blocks: int,
    hc: int,
    hidden: int,
    has_weight: bool,
    scale_offset: float,
    x_dtype,
    y_dtype,
    w_dtype,
    nw_dtype,
    u_dtype,
    ds_dtype,
    dn_dtype,
):
    """Return cached dynamic-``(N, PB)`` TileLang ``gated_residual_inject_rms_norm`` Stage-1 bwd FFI."""
    hc_i, h_i = int(hc), int(hidden)
    vec, wv, bv = _pred_vec_layout(
        h_i,
        x_dtype,
        y_dtype,
        u_dtype,
        ds_dtype,
        dn_dtype,
        nw_dtype if has_weight else u_dtype,
        max_bv=256,
    )
    use_vec = bv > 0
    pb = int(num_blocks)
    prim_key = (
        hc_i,
        h_i,
        bool(has_weight),
        float(scale_offset),
        str(jnp.dtype(x_dtype)),
        str(jnp.dtype(y_dtype)),
        str(jnp.dtype(w_dtype)),
        str(jnp.dtype(nw_dtype)),
        str(jnp.dtype(u_dtype)),
        str(jnp.dtype(ds_dtype)),
        str(jnp.dtype(dn_dtype)),
    )
    call_key = (prim_key, int(n_tokens), pb if has_weight else 1)
    with _LOCK:
        cached = _INJ_NORM_BWD_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _INJ_NORM_BWD_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_gated_residual_inject_rms_norm_bwd_prim_func(
                hc_count=hc_i,
                hidden=h_i,
                has_weight=bool(has_weight),
                scale_offset=float(scale_offset),
                x_dtype=x_dtype,
                y_dtype=y_dtype,
                w_dtype=w_dtype,
                nw_dtype=nw_dtype,
                u_dtype=u_dtype,
                ds_dtype=ds_dtype,
                dn_dtype=dn_dtype,
            )
            _INJ_NORM_BWD_PRIM_CACHE[prim_key] = prim
        n = int(n_tokens)
        dh_shape = (n, hc_i, wv, vec) if use_vec else (n, hc_i, h_i)
        dy_shape = (n, wv, vec) if use_vec else (n, h_i)
        if has_weight:
            dw_shape = (pb, hc_i, wv, vec) if use_vec else (pb, hc_i, h_i)
        else:
            dw_shape = (1, 1, 1, 1) if use_vec else (1, 1, 1)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=(
                jax.ShapeDtypeStruct(dh_shape, x_dtype),
                jax.ShapeDtypeStruct(dy_shape, y_dtype),
                jax.ShapeDtypeStruct((n, hc_i), w_dtype),
                jax.ShapeDtypeStruct(dw_shape, jnp.float32),
            ),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _INJ_NORM_BWD_FFI_CACHE[call_key] = ffi
        return ffi


def _get_dw_reduce_ffi(*, num_blocks: int, dim: int, w_dtype):
    """Return cached dynamic-``PB`` Stage-2 weight-gradient reducer FFI."""
    pb = int(num_blocks)
    d = int(dim)
    use_vec = (d % 4) == 0 and d >= 128
    prim_key = (d, str(jnp.dtype(w_dtype)))
    call_key = (prim_key, pb)
    with _LOCK:
        cached = _DW_RED_FFI_CACHE.get(call_key)
        if cached is not None:
            return cached
        prim = _DW_RED_PRIM_CACHE.get(prim_key)
        if prim is None:
            prim = make_gated_residual_dw_reduce_prim_func(dim=d, w_dtype=w_dtype)
            _DW_RED_PRIM_CACHE[prim_key] = prim
        out_shape = (d // 4, 4) if use_vec else (d,)
        ffi = build_tilelang_call(
            prim,
            output_shape_dtype=jax.ShapeDtypeStruct(out_shape, w_dtype),
            pass_configs=_SM100_SAFE_PASS_CONFIGS,
            compile_flags=_DEFAULT_COMPILE_FLAGS,
        )
        _DW_RED_FFI_CACHE[call_key] = ffi
        return ffi


@functools.partial(jax.custom_vjp, nondiff_argnums=(4, 5, 6, 7, 8))
def _gated_residual_inject_rms_norm_core(
    hyper_input: jax.Array,
    sublayer_output: jax.Array,
    injection_weights: jax.Array,
    norm_weight: jax.Array | None,
    eps: float,
    scale_offset: float,
    fp32_scale: bool,
    compute_dtype_str: str,
    output_dtype_str: str,
) -> tuple[jax.Array, jax.Array]:
    """Fused 128-bit TileLang ``inject_streams + grouped RMSNorm`` primal."""
    lead = hyper_input.shape[:-1]
    n_tokens = math.prod(lead)
    hc = int(injection_weights.shape[-1])
    hidden = int(sublayer_output.shape[-1])
    updated_dt = jnp.result_type(hyper_input.dtype, sublayer_output.dtype, injection_weights.dtype)
    comp_dt = updated_dt if not compute_dtype_str else jnp.dtype(compute_dtype_str)
    out_dt = updated_dt if not output_dtype_str else jnp.dtype(output_dtype_str)
    has_weight = norm_weight is not None
    nw_dt = norm_weight.dtype if has_weight else updated_dt

    if _use_cute_sm100_inject_rms_norm_fwd(
        hc=hc,
        hidden=hidden,
        x_dtype=hyper_input.dtype,
        y_dtype=sublayer_output.dtype,
        w_dtype=injection_weights.dtype,
        nw_dtype=nw_dt,
        updated_dtype=updated_dt,
        compute_dtype=comp_dt,
        norm_out_dtype=out_dt,
    ):
        from ..._cute.gated_residual import get_cute_inject_rms_norm_fwd_ffi

        x_view = hyper_input.reshape(n_tokens, hc * hidden)
        y_view = sublayer_output.reshape(n_tokens, hidden)
        w_view = injection_weights.reshape(n_tokens, hc)
        nw_view = norm_weight if has_weight else x_view.reshape(-1)[:1]
        ffi = get_cute_inject_rms_norm_fwd_ffi(
            num_rows=n_tokens,
            hc_count=hc,
            hidden=hidden,
            has_weight=has_weight,
            eps=float(eps),
            scale_offset=float(scale_offset),
            fp32_scale=bool(fp32_scale),
            x_dtype=hyper_input.dtype,
            y_dtype=sublayer_output.dtype,
            w_dtype=injection_weights.dtype,
            nw_dtype=nw_view.dtype,
            updated_dtype=updated_dt,
            compute_dtype=comp_dt,
            norm_out_dtype=out_dt,
            save_rstd=False,
        )
        upd_v, norm_v, _ = ffi(x_view, y_view, w_view, nw_view)
        return upd_v.reshape(hyper_input.shape), norm_v.reshape(hyper_input.shape)

    vec, wv, bv = _pred_vec_layout(
        hidden, hyper_input.dtype, sublayer_output.dtype, updated_dt, out_dt, nw_dt, max_bv=256
    )
    if bv > 0:
        x_view = hyper_input.reshape(n_tokens, hc, wv, vec)
        y_view = sublayer_output.reshape(n_tokens, wv, vec)
        nw_view = norm_weight.reshape(hc, wv, vec) if has_weight else x_view[:1, :1, :1, :1].reshape(1, 1, 1)
    else:
        x_view = hyper_input.reshape(n_tokens, hc, hidden)
        y_view = sublayer_output.reshape(n_tokens, hidden)
        nw_view = norm_weight.reshape(hc, hidden) if has_weight else x_view[:1, :1, :1].reshape(1, 1)
    w_view = injection_weights.reshape(n_tokens, hc)

    ffi = _get_inject_rms_norm_fwd_ffi(
        n_tokens=n_tokens,
        hc=hc,
        hidden=hidden,
        has_weight=has_weight,
        eps=float(eps),
        scale_offset=float(scale_offset),
        fp32_scale=bool(fp32_scale),
        x_dtype=hyper_input.dtype,
        y_dtype=sublayer_output.dtype,
        w_dtype=injection_weights.dtype,
        nw_dtype=nw_view.dtype,
        updated_dtype=updated_dt,
        compute_dtype=comp_dt,
        norm_out_dtype=out_dt,
        save_rstd=False,
    )
    upd_v, norm_v, _ = ffi(x_view, y_view, w_view, nw_view)
    return upd_v.reshape(hyper_input.shape), norm_v.reshape(hyper_input.shape)


def _gated_residual_inject_rms_norm_fwd(
    hyper_input: jax.Array,
    sublayer_output: jax.Array,
    injection_weights: jax.Array,
    norm_weight: jax.Array | None,
    eps: float,
    scale_offset: float,
    fp32_scale: bool,
    compute_dtype_str: str,
    output_dtype_str: str,
):
    """VJP forward saving only ``(updated, sublayer, weights, norm_weight, rstd)``."""
    lead = hyper_input.shape[:-1]
    n_tokens = math.prod(lead)
    hc = int(injection_weights.shape[-1])
    hidden = int(sublayer_output.shape[-1])
    updated_dt = jnp.result_type(hyper_input.dtype, sublayer_output.dtype, injection_weights.dtype)
    comp_dt = updated_dt if not compute_dtype_str else jnp.dtype(compute_dtype_str)
    out_dt = updated_dt if not output_dtype_str else jnp.dtype(output_dtype_str)
    has_weight = norm_weight is not None
    nw_dt = norm_weight.dtype if has_weight else updated_dt

    if _use_cute_sm100_inject_rms_norm_fwd(
        hc=hc,
        hidden=hidden,
        x_dtype=hyper_input.dtype,
        y_dtype=sublayer_output.dtype,
        w_dtype=injection_weights.dtype,
        nw_dtype=nw_dt,
        updated_dtype=updated_dt,
        compute_dtype=comp_dt,
        norm_out_dtype=out_dt,
    ):
        from ..._cute.gated_residual import get_cute_inject_rms_norm_fwd_ffi

        x_view = hyper_input.reshape(n_tokens, hc * hidden)
        y_view = sublayer_output.reshape(n_tokens, hidden)
        w_view = injection_weights.reshape(n_tokens, hc)
        nw_view = norm_weight if has_weight else x_view.reshape(-1)[:1]
        ffi = get_cute_inject_rms_norm_fwd_ffi(
            num_rows=n_tokens,
            hc_count=hc,
            hidden=hidden,
            has_weight=has_weight,
            eps=float(eps),
            scale_offset=float(scale_offset),
            fp32_scale=bool(fp32_scale),
            x_dtype=hyper_input.dtype,
            y_dtype=sublayer_output.dtype,
            w_dtype=injection_weights.dtype,
            nw_dtype=nw_view.dtype,
            updated_dtype=updated_dt,
            compute_dtype=comp_dt,
            norm_out_dtype=out_dt,
            save_rstd=True,
        )
        upd_v, norm_v, rstd = ffi(x_view, y_view, w_view, nw_view)
        updated = upd_v.reshape(hyper_input.shape)
        normed = norm_v.reshape(hyper_input.shape)
        return (updated, normed), (
            updated,
            sublayer_output,
            injection_weights,
            norm_weight,
            rstd,
            hyper_input.reshape(-1)[:1],
        )

    vec, wv, bv = _pred_vec_layout(
        hidden, hyper_input.dtype, sublayer_output.dtype, updated_dt, out_dt, nw_dt, max_bv=256
    )
    if bv > 0:
        x_view = hyper_input.reshape(n_tokens, hc, wv, vec)
        y_view = sublayer_output.reshape(n_tokens, wv, vec)
        nw_view = norm_weight.reshape(hc, wv, vec) if has_weight else x_view[:1, :1, :1, :1].reshape(1, 1, 1)
    else:
        x_view = hyper_input.reshape(n_tokens, hc, hidden)
        y_view = sublayer_output.reshape(n_tokens, hidden)
        nw_view = norm_weight.reshape(hc, hidden) if has_weight else x_view[:1, :1, :1].reshape(1, 1)
    w_view = injection_weights.reshape(n_tokens, hc)

    ffi = _get_inject_rms_norm_fwd_ffi(
        n_tokens=n_tokens,
        hc=hc,
        hidden=hidden,
        has_weight=has_weight,
        eps=float(eps),
        scale_offset=float(scale_offset),
        fp32_scale=bool(fp32_scale),
        x_dtype=hyper_input.dtype,
        y_dtype=sublayer_output.dtype,
        w_dtype=injection_weights.dtype,
        nw_dtype=nw_view.dtype,
        updated_dtype=updated_dt,
        compute_dtype=comp_dt,
        norm_out_dtype=out_dt,
        save_rstd=True,
    )
    upd_v, norm_v, rstd = ffi(x_view, y_view, w_view, nw_view)
    updated = upd_v.reshape(hyper_input.shape)
    normed = norm_v.reshape(hyper_input.shape)
    return (updated, normed), (
        updated,
        sublayer_output,
        injection_weights,
        norm_weight,
        rstd,
        hyper_input.reshape(-1)[:1],
    )


def _gated_residual_inject_rms_norm_bwd(
    eps: float,
    scale_offset: float,
    fp32_scale: bool,
    compute_dtype_str: str,
    output_dtype_str: str,
    residuals: tuple[jax.Array, jax.Array, jax.Array, jax.Array | None, jax.Array, jax.Array],
    cotangents: tuple[jax.Array, jax.Array],
):
    """Fused Stage-1 + Stage-2 backward replacing rms_norm_bwd + XLA add + inject_bwd."""
    _ = eps, fp32_scale, compute_dtype_str, output_dtype_str
    updated, sublayer_output, injection_weights, norm_weight, rstd, hyper_carrier = residuals
    d_hyper_skip, d_normed = cotangents
    updated, sublayer_output, d_hyper_skip, d_normed = lax.optimization_barrier(
        (updated, sublayer_output, d_hyper_skip, d_normed)
    )

    lead = sublayer_output.shape[:-1]
    n_tokens = math.prod(lead)
    hc = int(injection_weights.shape[-1])
    hidden = int(sublayer_output.shape[-1])
    hyper_dtype = hyper_carrier.dtype
    has_weight = norm_weight is not None
    _valid_dts = (jnp.float16, jnp.bfloat16, jnp.float32)
    ds_dt = d_hyper_skip.dtype if jnp.dtype(d_hyper_skip.dtype) in _valid_dts else jnp.float32
    dn_dt = d_normed.dtype if jnp.dtype(d_normed.dtype) in _valid_dts else jnp.float32
    ds_c = d_hyper_skip.astype(ds_dt) if d_hyper_skip.dtype != ds_dt else d_hyper_skip
    dn_c = d_normed.astype(dn_dt) if d_normed.dtype != dn_dt else d_normed
    nw_dt = norm_weight.dtype if has_weight else updated.dtype

    if _use_cute_sm100_inject_rms_norm_bwd(
        hc=hc,
        hidden=hidden,
        has_weight=has_weight,
        x_dtype=hyper_dtype,
        y_dtype=sublayer_output.dtype,
        w_dtype=injection_weights.dtype,
        nw_dtype=nw_dt,
        u_dtype=updated.dtype,
        ds_dtype=ds_dt,
        dn_dtype=dn_dt,
    ):
        from ..._cute.gated_residual import (
            get_cute_gr_dw_reduce_ffi,
            get_cute_inject_rms_norm_bwd_ffi,
            resolve_cute_inject_norm_bwd_blocks,
        )

        has_fp32_ext = (
            (jnp.dtype(ds_dt) == jnp.float32)
            or (jnp.dtype(dn_dt) == jnp.float32)
            or (has_weight and jnp.dtype(nw_dt) == jnp.float32)
        )
        pb = resolve_cute_inject_norm_bwd_blocks(
            n_tokens,
            hidden=hidden,
            hc_count=hc,
            has_weight=has_weight,
            has_fp32_ext=has_fp32_ext,
        )
        u_view = updated.reshape(n_tokens, hc * hidden)
        y_view = sublayer_output.reshape(n_tokens, hidden)
        w_view = injection_weights.reshape(n_tokens, hc)
        ds_view = ds_c.reshape(n_tokens, hc * hidden)
        dn_view = dn_c.reshape(n_tokens, hc * hidden)
        nw_view = norm_weight if has_weight else u_view.reshape(-1)[:1]
        bwd_ffi = get_cute_inject_rms_norm_bwd_ffi(
            num_rows=n_tokens,
            num_blocks=pb,
            hc_count=hc,
            hidden=hidden,
            has_weight=has_weight,
            scale_offset=float(scale_offset),
            x_dtype=hyper_dtype,
            y_dtype=sublayer_output.dtype,
            w_dtype=injection_weights.dtype,
            nw_dtype=nw_view.dtype,
            u_dtype=updated.dtype,
            ds_dtype=ds_dt,
            dn_dtype=dn_dt,
        )
        d_hyper_v, d_sub_v, d_w_v, dw_partials = bwd_ffi(u_view, y_view, w_view, nw_view, rstd, ds_view, dn_view)
        if has_weight:
            dim = hc * hidden
            if _use_cute_sm100_dw_reduce(dim=dim, w_dtype=norm_weight.dtype):
                red_ffi = get_cute_gr_dw_reduce_ffi(num_blocks=pb, dim=dim, w_dtype=norm_weight.dtype)
                d_nw = red_ffi(dw_partials).reshape(norm_weight.shape)
            else:
                use_red_vec = (dim % 4) == 0 and dim >= 128
                red_in = dw_partials.reshape(pb, dim // 4, 4) if use_red_vec else dw_partials.reshape(pb, dim)
                red_ffi = _get_dw_reduce_ffi(num_blocks=pb, dim=dim, w_dtype=norm_weight.dtype)
                d_nw = red_ffi(red_in).reshape(norm_weight.shape)
        else:
            d_nw = None
        return (
            d_hyper_v.reshape(updated.shape),
            d_sub_v.reshape(sublayer_output.shape),
            d_w_v.reshape(injection_weights.shape),
            d_nw,
        )

    vec, wv, bv = _pred_vec_layout(
        hidden,
        hyper_dtype,
        sublayer_output.dtype,
        updated.dtype,
        ds_dt,
        dn_dt,
        nw_dt,
        max_bv=256,
    )
    if bv > 0:
        u_view = updated.reshape(n_tokens, hc, wv, vec)
        y_view = sublayer_output.reshape(n_tokens, wv, vec)
        ds_view = ds_c.reshape(n_tokens, hc, wv, vec)
        dn_view = dn_c.reshape(n_tokens, hc, wv, vec)
        nw_view = norm_weight.reshape(hc, wv, vec) if has_weight else u_view[:1, :1, :1, :1].reshape(1, 1, 1)
    else:
        u_view = updated.reshape(n_tokens, hc, hidden)
        y_view = sublayer_output.reshape(n_tokens, hidden)
        ds_view = ds_c.reshape(n_tokens, hc, hidden)
        dn_view = dn_c.reshape(n_tokens, hc, hidden)
        nw_view = norm_weight.reshape(hc, hidden) if has_weight else u_view[:1, :1, :1].reshape(1, 1)
    w_view = injection_weights.reshape(n_tokens, hc)

    pb = resolve_inject_rms_norm_bwd_blocks(
        n_tokens,
        hidden,
        hyper_dtype,
        sublayer_output.dtype,
        updated.dtype,
        ds_dt,
        dn_dt,
        nw_dt,
        hc_count=hc,
    )
    bwd_ffi = _get_inject_rms_norm_bwd_ffi(
        n_tokens=n_tokens,
        num_blocks=pb,
        hc=hc,
        hidden=hidden,
        has_weight=has_weight,
        scale_offset=float(scale_offset),
        x_dtype=hyper_dtype,
        y_dtype=sublayer_output.dtype,
        w_dtype=injection_weights.dtype,
        nw_dtype=nw_view.dtype,
        u_dtype=updated.dtype,
        ds_dtype=ds_dt,
        dn_dtype=dn_dt,
    )
    d_hyper_v, d_sub_v, d_w_v, dw_partials = bwd_ffi(u_view, y_view, w_view, nw_view, rstd, ds_view, dn_view)

    if has_weight:
        dim = hc * hidden
        if _use_cute_sm100_dw_reduce(dim=dim, w_dtype=norm_weight.dtype):
            from ..._cute.gated_residual import get_cute_gr_dw_reduce_ffi

            red_ffi = get_cute_gr_dw_reduce_ffi(num_blocks=pb, dim=dim, w_dtype=norm_weight.dtype)
            d_nw = red_ffi(dw_partials.reshape(pb, dim)).reshape(norm_weight.shape)
        else:
            use_red_vec = (dim % 4) == 0 and dim >= 128
            red_in = dw_partials.reshape(pb, dim // 4, 4) if use_red_vec else dw_partials.reshape(pb, dim)
            red_ffi = _get_dw_reduce_ffi(num_blocks=pb, dim=dim, w_dtype=norm_weight.dtype)
            d_nw = red_ffi(red_in).reshape(norm_weight.shape)
    else:
        d_nw = None

    return (
        d_hyper_v.reshape(updated.shape),
        d_sub_v.reshape(sublayer_output.shape),
        d_w_v.reshape(injection_weights.shape),
        d_nw,
    )


_gated_residual_inject_rms_norm_core.defvjp(_gated_residual_inject_rms_norm_fwd, _gated_residual_inject_rms_norm_bwd)


def gated_residual_inject_rms_norm_tilelang(
    hyper_input: jax.Array,
    sublayer_output: jax.Array,
    injection_weights: jax.Array,
    norm_weight: jax.Array | None = None,
    *,
    eps: float = 1e-6,
    scale_offset: float = 1.0,
    fp32_scale: bool = False,
    compute_dtype=None,
    output_dtype=None,
) -> tuple[jax.Array, jax.Array]:
    """Execute fused ``gated_residual_inject_rms_norm`` natively on NVIDIA GPU via TileLang."""
    if not has_tilelang_ffi_support():
        raise RuntimeError("tile-lang gated_residual_inject_rms_norm requires both `tilelang` and `jax_tvm_ffi`.")
    comp_str = "" if compute_dtype is None else str(jnp.dtype(compute_dtype))
    out_str = "" if output_dtype is None else str(jnp.dtype(output_dtype))
    return _gated_residual_inject_rms_norm_core(
        hyper_input,
        sublayer_output,
        injection_weights,
        norm_weight,
        float(eps),
        float(scale_offset),
        bool(fp32_scale),
        comp_str,
        out_str,
    )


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
    "_get_dw_reduce_ffi",
    "_get_inject_bwd_ffi",
    "_get_inject_fwd_ffi",
    "_get_inject_rms_norm_bwd_ffi",
    "_get_inject_rms_norm_fwd_ffi",
    "_get_mix_mean_bwd_ffi",
    "_get_mix_mean_fwd_ffi",
    "gated_residual_inject_rms_norm_tilelang",
    "gated_residual_inject_tilelang",
    "gated_residual_mix_mean_tilelang",
)
