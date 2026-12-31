# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""CuTe SM100 registry entries and custom VJPs for ``rms_norm`` and ``rms_norm_gated``."""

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
from ..._xla.rms_norm import _interface as _xla
from .._sm100_utils import get_cute_dw_reduce_ffi, has_blackwell_cute_support
from . import _sm100_rms_norm as _k

_ALL_DT = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})
_LOW_DT = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)})
_ok_dt = lambda val, allowed: val is not None and jnp.dtype(val) in allowed  # noqa: E731


def _can_cute_rms(x, w, *, gs=None, ng=None, gated=False, gate=None, c_dt=None, o_dt=None, is_rms=True) -> bool:
    if not is_rms or x is None or getattr(x, "ndim", 0) < 1 or int(x.size) == 0 or not _ok_dt(x.dtype, _LOW_DT):
        return False
    dim, n_g = int(x.shape[-1]), int(ng or 1)
    g_size = (dim // n_g) if gated else (dim if gs is None else int(gs))
    if (gated and (w is None or n_g <= 0 or dim % n_g != 0)) or g_size <= 0 or dim % g_size != 0:
        return False
    if gated and gate is not None and (not _ok_dt(getattr(gate, "dtype", None), _LOW_DT) or gate.shape != x.shape):
        return False
    if w is not None and not _ok_dt(getattr(w, "dtype", None), _ALL_DT):
        return False
    if (c_dt is not None and not _ok_dt(c_dt, _ALL_DT)) or (o_dt is not None and not _ok_dt(o_dt, _LOW_DT)):
        return False
    return _k.resolve_cute_rms_tiling(g_size, dim // g_size, is_gated=gated)[0] != "none"


def _can_cute_inv(op_id: str, inv) -> bool:
    a, kw = inv.args, inv.kwargs
    get = lambda k, i: a[i] if kw.get(k) is None and len(a) > i else kw.get(k)  # noqa: E731
    if op_id == "rms_norm":
        rk = {"gs": kw.get("group_size"), "c_dt": kw.get("compute_dtype"), "o_dt": kw.get("output_dtype")}
        return _can_cute_rms(get("x", 0), get("weight", 1), **rk)
    gk = {"ng": kw.get("n_groups", 1), "gated": True, "gate": get("gate", 1), "is_rms": bool(kw.get("rms_norm", True))}
    return _can_cute_rms(get("x", 0), get("weight", 2), **gk)


def _prep(x, gate, w, cfg: tuple):
    gated, _, off, gs, _, act, nbg, _, _ = cfg
    d, hw, hg = int(x.shape[-1]), w is not None, gate is not None
    n, x2 = int(x.size) // d, x.reshape(-1, d)
    g2, w1 = (gate.reshape(n, d) if hg else x2[:1, :1]), (w.reshape(d) if hw else x2.reshape(-1)[:1])
    kw = {"is_gated": gated, "has_weight": hw, "has_gate": hg, "gate_dtype": g2.dtype, "w_dtype": w1.dtype}
    kw |= {"scale_offset": off, "activation": act, "norm_before_gate": nbg}
    return n, d, gs, hw, hg, x2, g2, w1, kw


def _norm_fwd(x, gate, w, cfg: tuple, save: bool):
    n, d, gs, _, _, x2, g2, w1, kw = _prep(x, gate, w, cfg)
    kw |= {"eps": cfg[1], "fp32_scale": cfg[4], "compute_dtype": jnp.dtype(cfg[7]), "out_dtype": jnp.dtype(cfg[8])}
    ffi = _k.get_cute_rms_norm_fwd_ffi(n, d, gs, x.dtype, **kw, save_stats=save)
    out2, rstd, _ = ffi(x2, g2, w1, x2[:1, :1], jnp.zeros((1, 1), jnp.float32))
    return out2.reshape(x.shape), rstd


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def _rms_vjp(x, gate, w, cfg: tuple) -> jax.Array:
    return _norm_fwd(x, gate, w, cfg, False)[0]


def _rms_vjp_bwd(cfg: tuple, res, dy):
    x, gate, w, rstd = res
    if gate is None:
        x, dy = lax.optimization_barrier((x, dy))
    else:
        x, gate, dy = lax.optimization_barrier((x, gate, dy))
    n, d, gs, hw, hg, x2, g2, w1, kw = _prep(x, gate, w, cfg)
    dy_dt = dy.dtype if _ok_dt(dy.dtype, _LOW_DT) else x.dtype
    dy2 = (dy if dy.dtype == dy_dt else dy.astype(dy_dt)).reshape(n, d)
    pb = _k.resolve_cute_rms_bwd_blocks(n, d, gs, is_gated=cfg[0]) if hw else 1
    dx2, dg2, dwp = _k.get_cute_rms_norm_bwd_ffi(n, pb, d, gs, x.dtype, **kw, dy_dtype=dy_dt)(x2, g2, w1, dy2, rstd)
    dw = get_cute_dw_reduce_ffi(num_blocks=pb, dim=d, w_dtype=w.dtype)(dwp.reshape(pb, d)) if hw else None
    return dx2.reshape(x.shape), (dg2.reshape(x.shape) if hg else None), dw


_rms_vjp.defvjp(lambda x, g, w, c: ((r := _norm_fwd(x, g, w, c, True))[0], (x, g, w, r[1])), _rms_vjp_bwd)


@kernel_registry.register("rms_norm", Platform.CUTE, Backend.GPU, priority=200)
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
    """Apply fused RMS normalization on SM100+ NVIDIA GPU via CuTe DSL (with XLA fallback)."""
    _, gs = _xla._validate_norm(x, weight, name="rms_norm", group_size=group_size)
    c_dt = jnp.dtype(x.dtype if compute_dtype is None else compute_dtype)
    o_dt = jnp.dtype(x.dtype if output_dtype is None else output_dtype)
    if not (has_blackwell_cute_support() and _can_cute_rms(x, weight, gs=gs, c_dt=c_dt, o_dt=o_dt)):
        kw = {"eps": eps, "scale_offset": scale_offset, "group_size": group_size, "fp32_scale": fp32_scale}
        return _xla.rms_norm(x, weight, **kw, compute_dtype=compute_dtype, output_dtype=output_dtype)
    cfg = (False, float(eps), float(scale_offset), gs, bool(fp32_scale), "silu", False, str(c_dt), str(o_dt))
    return _rms_vjp(x, None, weight, cfg)


@kernel_registry.register("rms_norm_gated", Platform.CUTE, Backend.GPU, priority=200)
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
    """Apply fused grouped gated RMSNorm / LayerNorm on SM100+ NVIDIA GPU via CuTe DSL."""
    dim, ng = _xla._validate_norm(x, weight, name="rms_norm_gated", n_groups=n_groups, activation=activation)
    ok = has_blackwell_cute_support() and _can_cute_rms(x, weight, ng=ng, gated=True, gate=gate, is_rms=bool(rms_norm))
    if not ok:
        kw = {"eps": eps, "activation": activation, "n_groups": ng, "norm_before_gate": norm_before_gate}
        return _xla.rms_norm_gated(x, gate, weight, **kw, rms_norm=rms_norm)
    cfg = (True, float(eps), 0.0, dim // ng, True, str(activation), bool(norm_before_gate), "float32", str(x.dtype))
    return _rms_vjp(x, gate, weight, cfg)


__all__ = ("rms_norm", "rms_norm_gated")
