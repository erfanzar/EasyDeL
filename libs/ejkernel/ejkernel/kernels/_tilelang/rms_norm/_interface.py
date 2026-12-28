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

"""TileLang GPU registry entries for ``rms_norm`` and ``rms_norm_gated``."""

from __future__ import annotations

from typing import Literal

import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, DTypeLike, Float

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ..._registry import Backend, Platform, kernel_registry
from ..._xla.rms_norm._interface import rms_norm as _xla_rms_norm
from ..._xla.rms_norm._interface import rms_norm_gated as _xla_rms_norm_gated
from ._impl import rms_norm_gated_tilelang, rms_norm_tilelang
from ._kernel import TILELANG_MAX_DIM

_SUPPORTED_DTYPES = frozenset(
    {
        jnp.dtype(jnp.float16),
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float32),
    }
)


@kernel_registry.register("rms_norm", Platform.TILELANG, Backend.GPU, priority=200)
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
    """Apply fused RMS normalization on NVIDIA GPU via TileLang (with XLA fallback).

    Args:
        x: Input activations of shape ``(..., D)``.
        weight: Optional 1-D scale parameter of shape ``(D,)``.
        eps: Epsilon added to the mean square before ``rsqrt``.
        scale_offset: Additive constant applied to ``weight``.
        group_size: Optional group width dividing ``D``.
        fp32_scale: Whether to multiply ``(weight + scale_offset) * x_hat`` in
            ``float32`` before casting to ``output_dtype``.
        compute_dtype: Rounding dtype used when ``fp32_scale=False``.
        output_dtype: Optional output dtype override (defaults to ``x.dtype``).

    Returns:
        Normalized activations of shape ``x.shape``.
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
        gs = dim

    n_rows = int(x.size) // dim
    comp_dt = jnp.dtype(x.dtype if compute_dtype is None else compute_dtype)
    out_dt = jnp.dtype(x.dtype if output_dtype is None else output_dtype)
    w_ok = weight is None or jnp.dtype(weight.dtype) in _SUPPORTED_DTYPES

    if not (
        n_rows > 0
        and 1 <= dim <= TILELANG_MAX_DIM
        and jnp.dtype(x.dtype) in _SUPPORTED_DTYPES
        and w_ok
        and comp_dt in _SUPPORTED_DTYPES
        and out_dt in _SUPPORTED_DTYPES
        and has_tilelang_ffi_support()
    ):
        return _xla_rms_norm(
            x,
            weight,
            eps=eps,
            scale_offset=scale_offset,
            group_size=group_size,
            fp32_scale=fp32_scale,
            compute_dtype=compute_dtype,
            output_dtype=output_dtype,
        )

    return rms_norm_tilelang(
        x,
        weight,
        eps=float(eps),
        scale_offset=float(scale_offset),
        group_size=gs,
        fp32_scale=bool(fp32_scale),
        compute_dtype=comp_dt,
        output_dtype=out_dt,
    )


@kernel_registry.register("rms_norm_gated", Platform.TILELANG, Backend.GPU, priority=200)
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
    """Apply fused grouped gated RMSNorm / LayerNorm on NVIDIA GPU via TileLang.

    Args:
        x: Input activations of shape ``(..., D)``.
        gate: Optional gate activations of shape ``(..., D)``.
        weight: 1-D scale parameter of shape ``(D,)``.
        eps: Epsilon added to the mean square / variance before ``rsqrt``.
        activation: Gate activation function (``"silu"`` or ``"sigmoid"``).
        n_groups: Number of equal-sized normalization groups dividing ``D``.
        norm_before_gate: If ``True``, normalize ``x`` before multiplying by
            ``act(gate)``; if ``False``, gate ``x`` before normalizing.
        rms_norm: If ``True``, compute RMSNorm; if ``False``, subtract per-group
            mean (LayerNorm).

    Returns:
        Normalized activations of shape ``x.shape`` and dtype ``x.dtype``.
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

    n_rows = int(x.size) // dim
    gate_ok = gate is None or (gate.shape == x.shape and jnp.dtype(gate.dtype) in _SUPPORTED_DTYPES)

    if not (
        n_rows > 0
        and 1 <= dim <= TILELANG_MAX_DIM
        and jnp.dtype(x.dtype) in _SUPPORTED_DTYPES
        and jnp.dtype(weight.dtype) in _SUPPORTED_DTYPES
        and gate_ok
        and has_tilelang_ffi_support()
    ):
        return _xla_rms_norm_gated(
            x,
            gate,
            weight,
            eps=eps,
            activation=activation,
            n_groups=n_groups,
            norm_before_gate=norm_before_gate,
            rms_norm=rms_norm,
        )

    return rms_norm_gated_tilelang(
        x,
        gate,
        weight,
        eps=float(eps),
        activation=activation,
        n_groups=ng,
        norm_before_gate=bool(norm_before_gate),
        rms_norm=bool(rms_norm),
    )


__all__ = ("rms_norm", "rms_norm_gated")
