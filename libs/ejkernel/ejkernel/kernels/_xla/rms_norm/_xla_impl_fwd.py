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

"""Portable XLA reference implementations for ``rms_norm`` and ``rms_norm_gated``.

These functions define the exact numerical contract reproduced by the TileLang
GPU backend and serve as the mandatory ``Platform.XLA / Backend.ANY`` fallback.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jaxtyping import Array, DTypeLike


def rms_norm_xla(
    x: Array,
    weight: Array | None = None,
    eps: float = 1e-6,
    *,
    scale_offset: float = 0.0,
    group_size: int | None = None,
    fp32_scale: bool = False,
    compute_dtype: DTypeLike | None = None,
    output_dtype: DTypeLike | None = None,
) -> Array:
    """Apply RMS normalization over the trailing dimension in XLA.

    Supports both rounding conventions used across EasyDeL model families:

    - ``fp32_scale=True``: accumulate variance and multiply ``(weight + offset)``
      in ``float32``, then cast once to ``output_dtype`` (defaults to ``x.dtype``).
    - ``fp32_scale=False``: compute RMS statistics in ``float32``, cast normalized
      activations ``x_hat`` to ``compute_dtype`` (defaults to ``x.dtype``),
      multiply by ``weight.astype(compute_dtype) + offset`` in ``compute_dtype``,
      then cast to ``output_dtype`` (defaults to ``x.dtype``).

    Args:
        x: Input tensor of shape ``(..., D)`` with rank >= 1.
        weight: Optional 1-D scale vector of shape ``(D,)``.
        eps: Epsilon added to the mean square before ``rsqrt``.
        scale_offset: Additive constant applied to ``weight`` (e.g. ``1.0`` for
            Gemma-style ``(1 + weight)`` scaling).
        group_size: Optional group width dividing ``D`` for per-group RMSNorm.
        fp32_scale: Whether to perform the affine weight multiplication in
            ``float32`` prior to casting to ``output_dtype``.
        compute_dtype: Rounding dtype for ``x_hat`` and ``weight`` when
            ``fp32_scale=False``. Defaults to ``x.dtype``.
        output_dtype: Final output dtype. Defaults to ``x.dtype``.

    Returns:
        Normalized array with shape ``x.shape`` and dtype ``output_dtype`` (or
        ``x.dtype`` when ``output_dtype is None``).
    """
    if x.ndim < 1:
        raise ValueError(f"rms_norm expects rank >= 1 input, got shape {x.shape}.")
    dim = int(x.shape[-1])
    if dim <= 0:
        raise ValueError(f"rms_norm trailing dimension must be positive, got {dim}.")
    if weight is not None and tuple(int(s) for s in weight.shape) != (dim,):
        raise ValueError(f"rms_norm weight shape {weight.shape} must match trailing dim ({dim},).")
    if group_size is not None:
        gs = int(group_size)
        if gs <= 0 or dim % gs != 0:
            raise ValueError(f"rms_norm dim ({dim}) must be divisible by group_size ({group_size}).")
    else:
        gs = None

    org_dtype = x.dtype
    eps_f = float(eps)
    offset_f = float(scale_offset)
    x_f32 = x.astype(jnp.float32)

    if gs is not None and gs != dim:
        grouped = x_f32.reshape(*x.shape[:-1], dim // gs, gs)
        rstd = lax.rsqrt(jnp.mean(jnp.square(grouped), axis=-1, keepdims=True) + eps_f)
        x_hat_f32 = (grouped * rstd).reshape(x.shape)
    else:
        rstd = lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps_f)
        x_hat_f32 = x_f32 * rstd

    target_dtype = org_dtype if output_dtype is None else jnp.dtype(output_dtype)

    if fp32_scale:
        out_f32 = x_hat_f32
        if weight is not None:
            w_f32 = weight.astype(jnp.float32)
            if offset_f != 0.0:
                w_f32 = w_f32 + jnp.asarray(offset_f, jnp.float32)
            out_f32 = w_f32 * out_f32
        return out_f32.astype(target_dtype)

    comp_dtype = org_dtype if compute_dtype is None else jnp.dtype(compute_dtype)
    out = x_hat_f32.astype(comp_dtype)
    if weight is not None:
        w_c = weight.astype(comp_dtype)
        if offset_f != 0.0:
            w_c = w_c + jnp.asarray(offset_f, comp_dtype)
        out = w_c * out
    return out.astype(target_dtype)


def _gate_activation(gate: Array, activation: str) -> Array:
    """Apply the gated-norm activation (``silu`` or ``sigmoid``) in float32."""
    if activation == "silu":
        return jax.nn.silu(gate)
    if activation == "sigmoid":
        return jax.nn.sigmoid(gate)
    raise ValueError(f"Unsupported rms_norm_gated activation: {activation!r}")


def _gate_activation_and_grad(gate: Array, activation: str) -> tuple[Array, Array]:
    """Compute ``(act(gate), act'(gate))`` in float32 using a single sigmoid."""
    sig = jax.nn.sigmoid(gate)
    if activation == "silu":
        return gate * sig, sig * (1.0 + gate * (1.0 - sig))
    if activation == "sigmoid":
        return sig, sig * (1.0 - sig)
    raise ValueError(f"Unsupported rms_norm_gated activation: {activation!r}")


def _norm_bwd_group(d_xhat_g: Array, x_hat_g: Array, rstd: Array, rms_norm: bool) -> Array:
    """Compute per-group input cotangent through RMSNorm or mean-centered LayerNorm."""
    c1 = jnp.mean(d_xhat_g * x_hat_g, axis=-1, keepdims=True)
    if rms_norm:
        return rstd * (d_xhat_g - x_hat_g * c1)
    c0 = jnp.mean(d_xhat_g, axis=-1, keepdims=True)
    return rstd * (d_xhat_g - c0 - x_hat_g * c1)


def _unbroadcast_to(grad: Array, target_shape: tuple[int, ...]) -> Array:
    """Reduce any broadcast axes so ``grad`` matches ``target_shape``."""
    if grad.shape == target_shape:
        return grad
    lead = grad.ndim - len(target_shape)
    axes = tuple(range(lead)) + tuple(
        lead + i
        for i, (g_dim, t_dim) in enumerate(zip(grad.shape[lead:], target_shape, strict=True))
        if t_dim == 1 and g_dim != 1
    )
    if axes:
        grad = jnp.sum(grad, axis=axes, keepdims=True)
    return grad.reshape(target_shape)


def _rms_norm_gated_xla_impl(
    x: Array,
    gate: Array | None,
    weight: Array,
    eps: float,
    activation: str,
    n_groups: int,
    norm_before_gate: bool,
    rms_norm: bool,
) -> tuple[Array, Array, Array | None]:
    """Forward body returning ``(out, rstd, mean)`` for ``rms_norm_gated_xla``."""
    input_dtype = x.dtype
    hs = x.astype(jnp.float32)
    activated_gate = None if gate is None else _gate_activation(gate.astype(jnp.float32), activation)
    if activated_gate is not None and not norm_before_gate:
        hs = hs * activated_gate

    orig_shape = hs.shape
    hidden_size = int(orig_shape[-1])
    if n_groups <= 0 or hidden_size % n_groups != 0:
        raise ValueError(f"rms_norm_gated hidden_size ({hidden_size}) must be divisible by n_groups ({n_groups}).")
    group_size = hidden_size // n_groups
    hs = hs.reshape(*orig_shape[:-1], n_groups, group_size)
    if rms_norm:
        mean = None
    else:
        mean = jnp.mean(hs, axis=-1, keepdims=True)
        hs = hs - mean
    rstd = lax.rsqrt(jnp.mean(jnp.square(hs), axis=-1, keepdims=True) + eps)
    hs = (hs * rstd).reshape(orig_shape)

    hs = weight.astype(jnp.float32) * hs
    if activated_gate is not None and norm_before_gate:
        hs = hs * activated_gate
    return hs.astype(input_dtype), rstd, mean


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6, 7))
def _rms_norm_gated_xla_core(
    x: Array,
    gate: Array | None,
    weight: Array,
    eps: float,
    activation: str,
    n_groups: int,
    norm_before_gate: bool,
    rms_norm: bool,
) -> Array:
    """Memory-efficient custom-VJP XLA implementation of gated RMSNorm / LayerNorm."""
    out, _, _ = _rms_norm_gated_xla_impl(
        x,
        gate,
        weight,
        eps,
        activation,
        n_groups,
        norm_before_gate,
        rms_norm,
    )
    return out


def _rms_norm_gated_xla_fwd(
    x: Array,
    gate: Array | None,
    weight: Array,
    eps: float,
    activation: str,
    n_groups: int,
    norm_before_gate: bool,
    rms_norm: bool,
) -> tuple[Array, tuple[Array, Array | None, Array, Array, Array | None]]:
    out, rstd, mean = _rms_norm_gated_xla_impl(
        x,
        gate,
        weight,
        eps,
        activation,
        n_groups,
        norm_before_gate,
        rms_norm,
    )
    return out, (x, gate, weight, rstd, mean)


def _rms_norm_gated_xla_bwd(
    eps: float,
    activation: str,
    n_groups: int,
    norm_before_gate: bool,
    rms_norm: bool,
    residuals: tuple[Array, Array | None, Array, Array, Array | None],
    dy: Array,
) -> tuple[Array, Array | None, Array]:
    del eps
    x, gate, weight, rstd, mean = residuals
    if gate is not None:
        x, gate, dy = lax.optimization_barrier((x, gate, dy))
    else:
        x, dy = lax.optimization_barrier((x, dy))

    dy_f32 = dy.astype(jnp.float32)
    x_f32 = x.astype(jnp.float32)
    w_f32 = weight.astype(jnp.float32)
    group_size = int(dy_f32.shape[-1]) // n_groups
    reduce_axes = tuple(range(dy_f32.ndim - 1))

    if gate is not None and not norm_before_gate:
        g_f32 = gate.astype(jnp.float32)
        g_act, g_prime = _gate_activation_and_grad(g_f32, activation)
        u = x_f32 * g_act
        u_shape = u.shape
        u_g = u.reshape(*u_shape[:-1], n_groups, group_size)
        u_c = u_g if rms_norm or mean is None else (u_g - mean)
        x_hat_g = u_c * rstd
        x_hat = x_hat_g.reshape(u_shape)

        dw_prod = dy_f32 * x_hat
        d_weight = jnp.sum(dw_prod, axis=reduce_axes) if reduce_axes else dw_prod

        d_xhat_g = (dy_f32 * w_f32).reshape(*u_shape[:-1], n_groups, group_size)
        du = _norm_bwd_group(d_xhat_g, x_hat_g, rstd, rms_norm).reshape(u_shape)

        d_x = _unbroadcast_to(du * g_act, x.shape)
        d_gate = _unbroadcast_to(du * x_f32 * g_prime, gate.shape).astype(gate.dtype)
        return d_x.astype(x.dtype), d_gate, d_weight.astype(weight.dtype)

    x_shape = x_f32.shape
    x_g = x_f32.reshape(*x_shape[:-1], n_groups, group_size)
    x_c = x_g if rms_norm or mean is None else (x_g - mean)
    x_hat_g = x_c * rstd
    x_hat = x_hat_g.reshape(x_shape)

    if gate is not None:
        g_f32 = gate.astype(jnp.float32)
        g_act, g_prime = _gate_activation_and_grad(g_f32, activation)
        z = w_f32 * x_hat
        d_gate = _unbroadcast_to(dy_f32 * z * g_prime, gate.shape).astype(gate.dtype)
        dz = dy_f32 * g_act
    else:
        d_gate = None
        dz = dy_f32

    dw_prod = dz * x_hat
    d_weight = jnp.sum(dw_prod, axis=reduce_axes) if reduce_axes else dw_prod

    dz_for_x = _unbroadcast_to(dz, x_shape)
    d_xhat_g = (dz_for_x * w_f32).reshape(*x_shape[:-1], n_groups, group_size)
    d_x = _norm_bwd_group(d_xhat_g, x_hat_g, rstd, rms_norm).reshape(x_shape)
    return d_x.astype(x.dtype), d_gate, d_weight.astype(weight.dtype)


_rms_norm_gated_xla_core.defvjp(_rms_norm_gated_xla_fwd, _rms_norm_gated_xla_bwd)


def rms_norm_gated_xla(
    x: Array,
    gate: Array | None,
    weight: Array,
    eps: float = 1e-6,
    *,
    activation: str = "silu",
    n_groups: int = 1,
    norm_before_gate: bool = False,
    rms_norm: bool = True,
) -> Array:
    """Apply grouped gated RMSNorm or mean-centered LayerNorm in XLA.

    Args:
        x: Input tensor of shape ``(..., D)`` with rank >= 1.
        gate: Optional gate tensor broadcastable to ``x.shape``.
        weight: 1-D scale vector of shape ``(D,)``.
        eps: Epsilon added to the mean square / variance before ``rsqrt``.
        activation: Gate activation (``"silu"`` or ``"sigmoid"``).
        n_groups: Number of equal-sized normalization groups dividing ``D``.
        norm_before_gate: If ``True``, normalize ``x`` and apply ``weight``
            before multiplying by ``act(gate)``; if ``False``, multiply
            ``x * act(gate)`` before normalizing.
        rms_norm: If ``True``, use RMSNorm; if ``False``, subtract per-group
            mean (LayerNorm).

    Returns:
        Normalized tensor with shape matching broadcast ``(x, gate)`` and dtype
        ``x.dtype``.
    """
    if x.ndim < 1:
        raise ValueError(f"rms_norm_gated expects rank >= 1 input, got shape {x.shape}.")
    dim = int(x.shape[-1])
    if dim <= 0:
        raise ValueError(f"rms_norm_gated trailing dimension must be positive, got {dim}.")
    if tuple(int(s) for s in weight.shape) != (dim,):
        raise ValueError(f"rms_norm_gated weight shape {weight.shape} must match trailing dim ({dim},).")
    if activation not in ("silu", "sigmoid"):
        raise ValueError(f"rms_norm_gated activation must be 'silu' or 'sigmoid', got {activation!r}.")
    ng = int(n_groups)
    if ng <= 0 or dim % ng != 0:
        raise ValueError(f"rms_norm_gated hidden_size ({dim}) must be divisible by n_groups ({ng}).")
    return _rms_norm_gated_xla_core(
        x,
        gate,
        weight,
        float(eps),
        str(activation),
        ng,
        bool(norm_before_gate),
        bool(rms_norm),
    )


__all__ = ("rms_norm_gated_xla", "rms_norm_xla")
