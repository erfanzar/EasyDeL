# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Portable XLA reference & mandatory fallback for ``rms_norm`` and ``rms_norm_gated``."""

from __future__ import annotations

import functools
from typing import Literal

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jax import lax
from jaxtyping import Array, DTypeLike, Float

from ..._registry import Backend, Platform, kernel_registry


def _validate_norm(x: Array, weight: Array | None, *, name: str, group_size=None, n_groups=None, activation=None):
    dim = int(x.shape[-1]) if x.ndim >= 1 else 0
    if dim <= 0 or (weight is not None and tuple(int(s) for s in weight.shape) != (dim,)):
        raise ValueError(f"{name} invalid x/weight shapes: {x.shape}, {None if weight is None else weight.shape}.")
    if activation is not None and activation not in ("silu", "sigmoid"):
        raise ValueError(f"{name} activation must be 'silu' or 'sigmoid', got {activation!r}.")
    val = int(n_groups) if n_groups is not None else (dim if group_size is None else int(group_size))
    if val <= 0 or dim % val != 0:
        raise ValueError(f"{name} dim ({dim}) must be divisible by {val}.")
    return dim, val


def _unbroadcast(grad: Array, target: tuple[int, ...]) -> Array:
    if grad.shape == target:
        return grad
    lead = grad.ndim - len(target)
    tail = (lead + i for i, (g, t) in enumerate(zip(grad.shape[lead:], target, strict=True)) if t == 1 and g != 1)
    axes = (*range(lead), *tail)
    return (jnp.sum(grad, axis=axes, keepdims=True) if axes else grad).reshape(target)


def _gated_impl(x: Array, gate: Array | None, w: Array, cfg: tuple):
    eps, act, ng, nbg, is_rms = cfg
    hs = x.astype(jnp.float32)
    ag = None if gate is None else (jax.nn.silu if act == "silu" else jax.nn.sigmoid)(gate.astype(jnp.float32))
    hs = hs * ag if (ag is not None and not nbg) else hs
    hg = hs.reshape(*hs.shape[:-1], ng, int(hs.shape[-1]) // ng)
    mean = None if is_rms else jnp.mean(hg, axis=-1, keepdims=True)
    hg = hg if mean is None else (hg - mean)
    rstd = lax.rsqrt(jnp.mean(jnp.square(hg), axis=-1, keepdims=True) + eps)
    hs = w.astype(jnp.float32) * (hg * rstd).reshape(hs.shape)
    return (hs * ag if (ag is not None and nbg) else hs).astype(x.dtype), rstd, mean


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def _gated_core(x: Array, gate: Array | None, w: Array, cfg: tuple) -> Array:
    return _gated_impl(x, gate, w, cfg)[0]


def _gated_bwd(cfg: tuple, res, dy):
    _, act, ng, nbg, is_rms = cfg
    x, gate, w, rstd, mean = res
    if gate is None:
        x, dy = lax.optimization_barrier((x, dy))
    else:
        x, gate, dy = lax.optimization_barrier((x, gate, dy))
    dy32, x32, w32 = dy.astype(jnp.float32), x.astype(jnp.float32), w.astype(jnp.float32)
    gs, r_axes = int(dy32.shape[-1]) // ng, tuple(range(dy32.ndim - 1))
    if gate is not None:
        sig = jax.nn.sigmoid(g32 := gate.astype(jnp.float32))
        ga, gp = (g32 * sig, sig * (1.0 + g32 * (1.0 - sig))) if act == "silu" else (sig, sig * (1.0 - sig))
    pre = gate is not None and not nbg
    u = x32 * ga if pre else x32
    ug = u.reshape(*u.shape[:-1], ng, gs)
    xhg = (ug if is_rms or mean is None else (ug - mean)) * rstd
    xh, dz = xhg.reshape(u.shape), (dy32 * ga if (gate is not None and nbg) else dy32)
    dw = (jnp.sum(dz * xh, axis=r_axes) if r_axes else (dz * xh)).astype(w.dtype)
    d_xh = ((dz if pre else _unbroadcast(dz, x32.shape)) * w32).reshape(*u.shape[:-1], ng, gs)
    c1, m_d = jnp.mean(d_xh * xhg, axis=-1, keepdims=True), (0.0 if is_rms else jnp.mean(d_xh, axis=-1, keepdims=True))
    du = (rstd * (d_xh - m_d - xhg * c1)).reshape(u.shape)
    if pre:
        dx, dg = _unbroadcast(du * ga, x.shape).astype(x.dtype), _unbroadcast(du * x32 * gp, gate.shape)
        return dx, dg.astype(gate.dtype), dw
    dg = None if gate is None else _unbroadcast(dy32 * (w32 * xh) * gp, gate.shape).astype(gate.dtype)
    return du.astype(x.dtype), dg, dw


_gated_core.defvjp(lambda x, g, w, c: ((r := _gated_impl(x, g, w, c))[0], (x, g, w, r[1], r[2])), _gated_bwd)


@kernel_registry.register("rms_norm", Platform.XLA, Backend.ANY, priority=0)
@jaxtyping.jaxtyped(typechecker=beartype)
def rms_norm(
    x: Float[Array, "... dim"],
    weight: Float[Array, "dim"] | None = None,
    eps: float = 1e-6,
    *,
    scale_offset: float = 0.0,
    group_size: int | None = None,
    fp32_scale: bool = False,
    compute_dtype: DTypeLike | None = None,
    output_dtype: DTypeLike | None = None,
) -> Float[Array, "... dim"]:
    """Apply RMS normalization over the trailing dimension on XLA."""
    dim, gs = _validate_norm(x, weight, name="rms_norm", group_size=group_size)
    xg = x.astype(jnp.float32).reshape(*x.shape[:-1], dim // gs, gs)
    xh = (xg * lax.rsqrt(jnp.mean(jnp.square(xg), axis=-1, keepdims=True) + float(eps))).reshape(x.shape)
    o_dt = x.dtype if output_dtype is None else jnp.dtype(output_dtype)
    s_dt = jnp.float32 if fp32_scale else (x.dtype if compute_dtype is None else jnp.dtype(compute_dtype))
    out = xh if s_dt == jnp.float32 else xh.astype(s_dt)
    if weight is not None:
        out = (weight.astype(s_dt) + (jnp.asarray(float(scale_offset), s_dt) if scale_offset else 0)) * out
    return out.astype(o_dt)


@kernel_registry.register("rms_norm_gated", Platform.XLA, Backend.ANY, priority=0)
@jaxtyping.jaxtyped(typechecker=beartype)
def rms_norm_gated(
    x: Float[Array, "... dim"],
    gate: Float[Array, "... dim"] | None,
    weight: Float[Array, "dim"],
    eps: float = 1e-6,
    *,
    activation: Literal["silu", "sigmoid"] = "silu",
    n_groups: int = 1,
    norm_before_gate: bool = False,
    rms_norm: bool = True,
) -> Float[Array, "... dim"]:
    """Apply grouped gated RMSNorm / LayerNorm over the trailing dimension on XLA."""
    _, ng = _validate_norm(x, weight, name="rms_norm_gated", n_groups=n_groups, activation=activation)
    return _gated_core(x, gate, weight, (float(eps), str(activation), ng, bool(norm_before_gate), bool(rms_norm)))


__all__ = ("rms_norm", "rms_norm_gated")
