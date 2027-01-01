# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Portable XLA reference & mandatory fallback for gated residual operations."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, DTypeLike, Float

from ..._registry import Backend, Platform, kernel_registry
from ..rms_norm._interface import rms_norm as _xla_rms_norm


def _validate_mix_mean(up: Array, normed: Array, hc_count: int) -> tuple[int, int]:
    hc, d = int(hc_count), int(up.shape[-1]) if up.ndim >= 1 else 0
    if hc < 1 or up.ndim < 1 or up.shape != normed.shape or d <= 0 or d % hc != 0:
        raise ValueError(f"gated_residual_mix_mean invalid inputs: hc={hc}, shapes={up.shape}, {normed.shape}.")
    return hc, d // hc


def _validate_inject_shapes(hyper: Array, sub: Array, w: Array, name: str) -> tuple[int, int]:
    if hyper.ndim < 1 or sub.ndim != hyper.ndim or w.ndim != hyper.ndim:
        raise ValueError(f"{name} expects matching ranks >= 1, got {hyper.shape}, {sub.shape}, {w.shape}.")
    hc, h, lead = int(w.shape[-1]), int(sub.shape[-1]), hyper.shape[:-1]
    if hc < 1 or h <= 0 or int(hyper.shape[-1]) != hc * h or sub.shape[:-1] != lead or w.shape[:-1] != lead:
        raise ValueError(f"{name} shape mismatch: {hyper.shape}, {sub.shape}, {w.shape}.")
    return hc, h


def _inject_f32(hyper: Array, sub: Array, w: Array) -> Array:
    o_dt = jnp.result_type(hyper.dtype, sub.dtype, w.dtype)
    inj = sub[..., None, :].astype(jnp.float32) * w[..., None].astype(jnp.float32)
    return (hyper.astype(jnp.float32) + inj.reshape(hyper.shape)).astype(o_dt)


@kernel_registry.register("gated_residual_mix_mean", Platform.XLA, Backend.ANY, priority=0)
@jaxtyping.jaxtyped(typechecker=beartype)
def gated_residual_mix_mean(
    up_logits: Float[Array, "... hc_hidden"], normed: Float[Array, "... hc_hidden"], *, hc_count: int = 4
) -> Float[Array, "... hidden"]:
    """Compute ``mean_c(sigmoid(up_logits[..., c, :]) * normed[..., c, :])`` via XLA."""
    hc, h = _validate_mix_mean(up_logits, normed, hc_count)
    lead, o_dt = up_logits.shape[:-1], jnp.result_type(up_logits.dtype, normed.dtype)
    mix = jax.nn.sigmoid(up_logits.astype(jnp.float32)).reshape(*lead, hc, h)
    return jnp.mean(mix * normed.astype(jnp.float32).reshape(*lead, hc, h), axis=-2).astype(o_dt)


@kernel_registry.register("gated_residual_inject", Platform.XLA, Backend.ANY, priority=0)
@jaxtyping.jaxtyped(typechecker=beartype)
def gated_residual_inject(
    hyper_input: Float[Array, "... hc_hidden"],
    sublayer_output: Float[Array, "... hidden"],
    injection_weights: Float[Array, "... hc"],
) -> Float[Array, "... hc_hidden"]:
    """Compute ``hyper_input + flatten(sublayer_output * injection_weights)`` via XLA."""
    _validate_inject_shapes(hyper_input, sublayer_output, injection_weights, "gated_residual_inject")
    return _inject_f32(hyper_input, sublayer_output, injection_weights)


@kernel_registry.register("gated_residual_inject_rms_norm", Platform.XLA, Backend.ANY, priority=0)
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
    """Compute fused ``inject_streams`` followed by grouped ``RMSNorm`` via XLA."""
    _, h = _validate_inject_shapes(hyper_input, sublayer_output, injection_weights, "gated_residual_inject_rms_norm")
    updated = _inject_f32(hyper_input, sublayer_output, injection_weights)
    kw = {"eps": eps, "scale_offset": scale_offset, "group_size": h, "fp32_scale": fp32_scale}
    return updated, _xla_rms_norm(updated, norm_weight, **kw, compute_dtype=compute_dtype, output_dtype=output_dtype)


__all__ = ("gated_residual_inject", "gated_residual_inject_rms_norm", "gated_residual_mix_mean")
