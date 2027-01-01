# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""CuTe SM100 registry entries and custom VJPs for ``gated_residual`` ops."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jax import lax
from jaxtyping import Array, DTypeLike, Float

from ..._registry import Backend, Platform, kernel_registry
from ..._xla.gated_residual import _interface as _xla
from .._sm100_utils import get_cute_dw_reduce_ffi, has_blackwell_cute_support
from . import _sm100_gated_residual as _k

_LOW_DT = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)})
_ALL_DT = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})
_ok_dt = lambda val, allowed: val is not None and jnp.dtype(val) in allowed  # noqa: E731


def _can_cute_mm(up, normed, hc: int) -> bool:
    if None in (up, normed) or getattr(up, "ndim", 0) < 1 or int(up.size) == 0 or up.shape != normed.shape:
        return False
    u_dt, n_dt = getattr(up, "dtype", None), getattr(normed, "dtype", None)
    ok_d = _ok_dt(u_dt, _LOW_DT) and _ok_dt(n_dt, _LOW_DT) and _ok_dt(jnp.result_type(u_dt, n_dt), _LOW_DT)
    return ok_d and hc >= 1 and int(up.shape[-1]) % hc == 0 and _k._elem_tiling(int(up.shape[-1]) // hc, hc)[0] > 0


def _can_cute_ij(h_in, sub, w, *, nw=None, c_dt=None, o_dt=None, is_norm: bool = False) -> bool:
    if None in (h_in, sub, w) or getattr(h_in, "ndim", 0) < 1 or int(h_in.size) == 0:
        return False
    if sub.ndim != h_in.ndim or w.ndim != h_in.ndim:
        return False
    hc, h, lead = int(w.shape[-1]), int(sub.shape[-1]), h_in.shape[:-1]
    dts = tuple(getattr(a, "dtype", None) for a in (h_in, sub, w))
    if int(h_in.shape[-1]) != hc * h or sub.shape[:-1] != lead or w.shape[:-1] != lead:
        return False
    if not (_ok_dt(dts[0], _LOW_DT) and _ok_dt(dts[1], _LOW_DT) and _ok_dt(dts[2], _ALL_DT)):
        return False
    mode, bv = _k.resolve_cute_inject_norm_tiling(h, hc)
    if not _ok_dt(jnp.result_type(*dts), _LOW_DT) or mode == "none":
        return False
    ok_d = (c_dt is None or _ok_dt(c_dt, _ALL_DT)) and (o_dt is None or _ok_dt(o_dt, _LOW_DT))
    ok_w = nw is None or (4 * 8 * bv * 4 <= 65536 and getattr(nw, "ndim", 0) == 1 and int(nw.shape[0]) == hc * h)
    return (not is_norm) or (mode == "cta_hc4" and ok_d and ok_w and (nw is None or _ok_dt(nw.dtype, _ALL_DT)))


def _can_cute_inv(op_id: str, inv) -> bool:
    a, kw = inv.args, inv.kwargs
    get = lambda k, i: a[i] if kw.get(k) is None and len(a) > i else kw.get(k)  # noqa: E731
    if op_id == "gated_residual_mix_mean":
        return _can_cute_mm(get("up_logits", 0), get("normed", 1), int(kw.get("hc_count", 4)))
    xs = (get("hyper_input", 0), get("sublayer_output", 1), get("injection_weights", 2))
    if op_id == "gated_residual_inject":
        return _can_cute_ij(*xs)
    ik = {"nw": get("norm_weight", 3), "c_dt": kw.get("compute_dtype"), "o_dt": kw.get("output_dtype"), "is_norm": True}
    return _can_cute_ij(*xs, **ik)


def _as_low(a: jax.Array, fb, shape):
    dt = a.dtype if _ok_dt(a.dtype, _LOW_DT) else fb
    return dt, (a if a.dtype == dt else a.astype(dt)).reshape(shape)


@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def _mm_core(up: jax.Array, normed: jax.Array, hc: int) -> jax.Array:
    n, d, h = math.prod(up.shape[:-1]), int(up.shape[-1]), int(up.shape[-1]) // hc
    u2, o_dt = up.reshape(n, d), jnp.result_type(up.dtype, normed.dtype)
    ffi = _k.get_cute_gr5_ffi("mmf", n, hc, h, (up.dtype, normed.dtype, o_dt))
    return ffi(u2, normed.reshape(n, d), u2[:1, :1], u2[:1, :1])[0].reshape(*up.shape[:-1], h)


def _mm_bwd(hc: int, res, dy: jax.Array):
    up, normed = res
    n, d, h = math.prod(up.shape[:-1]), int(up.shape[-1]), int(up.shape[-1]) // hc
    u2, (dy_dt, dy2) = up.reshape(n, d), _as_low(dy, jnp.result_type(up.dtype, normed.dtype), (n, h))
    ffi = _k.get_cute_gr5_ffi("mmb", n, hc, h, (up.dtype, normed.dtype, dy_dt))
    du, dn = ffi(u2, normed.reshape(n, d), dy2, u2[:1, :1])[:2]
    return du.reshape(up.shape), dn.reshape(normed.shape)


@jax.custom_vjp
def _ij_core(hyper: jax.Array, sub: jax.Array, w: jax.Array) -> jax.Array:
    n, hc, h = math.prod(hyper.shape[:-1]), int(w.shape[-1]), int(sub.shape[-1])
    x2, o_dt = hyper.reshape(n, hc * h), jnp.result_type(hyper.dtype, sub.dtype, w.dtype)
    ffi = _k.get_cute_gr5_ffi("ijf", n, hc, h, (hyper.dtype, sub.dtype, w.dtype, o_dt))
    return ffi(x2, sub.reshape(n, h), w.reshape(n, hc), x2[:1, :1])[0].reshape(hyper.shape)


def _ij_bwd(res, g: jax.Array):
    sub, w, car = res
    n, hc, h = math.prod(sub.shape[:-1]), int(w.shape[-1]), int(sub.shape[-1])
    y2, (g_dt, g2) = sub.reshape(n, h), _as_low(g, car.dtype, (n, hc * h))
    ffi = _k.get_cute_gr5_ffi("ijb", n, hc, h, (sub.dtype, w.dtype, g_dt))
    d_sub, d_w = ffi(y2, w.reshape(n, hc), g2, y2[:1, :1])[:2]
    return (g if g.dtype == car.dtype else g.astype(car.dtype)), d_sub.reshape(sub.shape), d_w.reshape(w.shape)


def _run_in_fwd(hyper, sub, w, nw, cfg: tuple, save: bool):
    eps, off, fp32_s, c_str, o_str = cfg
    n, hc, h, hw = math.prod(hyper.shape[:-1]), int(w.shape[-1]), int(sub.shape[-1]), nw is not None
    u_dt = jnp.result_type(hyper.dtype, sub.dtype, w.dtype)
    c_dt, o_dt = (u_dt if not c_str else jnp.dtype(c_str)), (u_dt if not o_str else jnp.dtype(o_str))
    nw1 = nw if hw else hyper.reshape(-1)[:1]
    dts = (hyper.dtype, sub.dtype, w.dtype, nw1.dtype, u_dt, c_dt, o_dt)
    ffi = _k.get_cute_inject_rms_norm_fwd_ffi(n, hc, h, hw, eps, off, fp32_s, save, dts)
    uv, nv, rstd = ffi(hyper.reshape(n, hc * h), sub.reshape(n, h), w.reshape(n, hc), nw1)
    return uv.reshape(hyper.shape), nv.reshape(hyper.shape), rstd


@functools.partial(jax.custom_vjp, nondiff_argnums=(4,))
def _in_core(hyper, sub, w, nw, cfg: tuple):
    return _run_in_fwd(hyper, sub, w, nw, cfg, False)[:2]


def _in_bwd(cfg: tuple, res, ct):
    _, off, _, _, o_str = cfg
    upd, sub, w, nw, rstd, car = res
    upd, sub, ds, dn = lax.optimization_barrier((upd, sub, ct[0], ct[1]))
    n, hc, h, hw = math.prod(sub.shape[:-1]), int(w.shape[-1]), int(sub.shape[-1]), nw is not None
    ds_dt, ds2 = _as_low(ds, upd.dtype, (n, hc * h))
    dn_dt, dn2 = _as_low(dn, upd.dtype if not o_str else jnp.dtype(o_str), (n, hc * h))
    pb = _k.resolve_cute_inject_norm_bwd_blocks(n, h, hc, hw, hw and jnp.dtype(nw.dtype) == jnp.float32)
    u2, nw1 = upd.reshape(n, hc * h), (nw if hw else upd.reshape(-1)[:1])
    dts = (car.dtype, sub.dtype, w.dtype, nw1.dtype, upd.dtype, ds_dt, dn_dt)
    ffi = _k.get_cute_inject_rms_norm_bwd_ffi(n, pb, hc, h, hw, off, dts)
    dh, dsub, dw, dwp = ffi(u2, sub.reshape(n, h), w.reshape(n, hc), nw1, rstd, ds2, dn2)
    dnw = get_cute_dw_reduce_ffi(num_blocks=pb, dim=hc * h, w_dtype=nw.dtype)(dwp).reshape(nw.shape) if hw else None
    return dh.reshape(upd.shape), dsub.reshape(sub.shape), dw.reshape(w.shape), dnw


_mm_core.defvjp(lambda u, n, hc: (_mm_core(u, n, hc), (u, n)), _mm_bwd)
_ij_core.defvjp(lambda x, y, w: (_ij_core(x, y, w), (y, w, x.reshape(-1)[:1])), _ij_bwd)
_in_core.defvjp(
    lambda x, y, w, nw, c: ((r := _run_in_fwd(x, y, w, nw, c, True))[:2], (r[0], y, w, nw, r[2], x.reshape(-1)[:1])),
    _in_bwd,
)


@kernel_registry.register("gated_residual_mix_mean", Platform.CUTE, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def gated_residual_mix_mean(
    up_logits: Float[Array, "... hc_hidden"], normed: Float[Array, "... hc_hidden"], *, hc_count: int = 4
) -> Float[Array, "... hidden"]:
    """Compute ``mean_c(sigmoid(up_logits[..., c, :]) * normed[..., c, :])`` on SM100+ GPU via CuTe DSL."""
    hc, _ = _xla._validate_mix_mean(up_logits, normed, hc_count)
    if has_blackwell_cute_support() and _can_cute_mm(up_logits, normed, hc):
        return _mm_core(up_logits, normed, hc)
    return _xla.gated_residual_mix_mean(up_logits, normed, hc_count=hc)


@kernel_registry.register("gated_residual_inject", Platform.CUTE, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def gated_residual_inject(
    hyper_input: Float[Array, "... hc_hidden"],
    sublayer_output: Float[Array, "... hidden"],
    injection_weights: Float[Array, "... hc"],
) -> Float[Array, "... hc_hidden"]:
    """Compute ``hyper_input + flatten(sublayer_output * injection_weights)`` on SM100+ GPU via CuTe DSL."""
    _xla._validate_inject_shapes(hyper_input, sublayer_output, injection_weights, "gated_residual_inject")
    if has_blackwell_cute_support() and _can_cute_ij(hyper_input, sublayer_output, injection_weights):
        return _ij_core(hyper_input, sublayer_output, injection_weights)
    return _xla.gated_residual_inject(hyper_input, sublayer_output, injection_weights)


@kernel_registry.register("gated_residual_inject_rms_norm", Platform.CUTE, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def gated_residual_inject_rms_norm(
    hyper_input: Float[Array, "... hc_hidden"],
    sublayer_output: Float[Array, "... hidden"],
    injection_weights: Float[Array, "... hc"],
    norm_weight: Float[Array, "hc_hidden"] | None = None,
    *,
    eps: float = 1e-6,
    scale_offset: float = 1.0,
    fp32_scale: bool = False,
    compute_dtype: DTypeLike | None = None,
    output_dtype: DTypeLike | None = None,
) -> tuple[Float[Array, "... hc_hidden"], Float[Array, "... hc_hidden"]]:
    """Compute fused ``inject_streams + grouped RMSNorm`` on SM100+ GPU via CuTe DSL."""
    args = (hyper_input, sublayer_output, injection_weights)
    _xla._validate_inject_shapes(*args, "gated_residual_inject_rms_norm")
    u_dt = jnp.result_type(hyper_input.dtype, sublayer_output.dtype, injection_weights.dtype)
    c_dt = u_dt if compute_dtype is None else jnp.dtype(compute_dtype)
    o_dt = u_dt if output_dtype is None else jnp.dtype(output_dtype)
    if has_blackwell_cute_support() and _can_cute_ij(*args, nw=norm_weight, c_dt=c_dt, o_dt=o_dt, is_norm=True):
        return _in_core(*args, norm_weight, (float(eps), float(scale_offset), bool(fp32_scale), str(c_dt), str(o_dt)))
    kw = {"eps": eps, "scale_offset": scale_offset, "fp32_scale": fp32_scale, "compute_dtype": compute_dtype}
    return _xla.gated_residual_inject_rms_norm(*args, norm_weight, **kw, output_dtype=output_dtype)


__all__ = ("gated_residual_inject", "gated_residual_inject_rms_norm", "gated_residual_mix_mean")
