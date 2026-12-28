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

"""JAX TVM-FFI glue and ``custom_vjp`` for native TileLang ``mhc_coefficients``."""

from __future__ import annotations

import functools
import math
import threading

import jax
import jax.numpy as jnp

from ejkernel.callib._tilelang_call import build_tilelang_call
from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support
from ejkernel.kernels._xla.mhc_coefficients._interface import mhc_coefficients as _xla_mhc_coefficients

from ._kernel import make_mhc_coefficients_fwd_prim_func

_DEFAULT_COMPILE_FLAGS: tuple[str, ...] = ("-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",)
_SM100_SAFE_PASS_CONFIGS: dict[str, bool] = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}
_FWD_PRIM_CACHE: dict[tuple, object] = {}
_FWD_FFI_CACHE: dict[tuple, callable] = {}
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


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
def _mhc_coefficients_core(
    logits: jax.Array,
    base: jax.Array,
    scale: jax.Array,
    hc_mult: int,
    n_iters: int,
    eps: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run single-launch TileLang ``mhc_coefficients`` forward with exact XLA backward VJP."""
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
    _, vjp_fn = jax.vjp(
        lambda l_, b_, s_: _xla_mhc_coefficients(l_, b_, s_, hc_mult=hc_mult, n_iters=n_iters, eps=eps),
        logits,
        base,
        scale,
    )
    return vjp_fn(g)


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


__all__ = ("_get_mhc_coefficients_fwd_ffi", "mhc_coefficients_tilelang")
