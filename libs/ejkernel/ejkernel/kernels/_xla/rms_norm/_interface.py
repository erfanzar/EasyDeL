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

"""XLA registry entries for ``rms_norm`` and ``rms_norm_gated``."""

from __future__ import annotations

from typing import Literal

import jaxtyping
from beartype import beartype
from jaxtyping import Array, DTypeLike, Float

from ..._registry import Backend, Platform, kernel_registry
from ._xla_impl_fwd import rms_norm_gated_xla, rms_norm_xla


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
    """Apply RMS normalization over the trailing dimension on XLA.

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
    return rms_norm_xla(
        x,
        weight,
        eps=eps,
        scale_offset=scale_offset,
        group_size=group_size,
        fp32_scale=fp32_scale,
        compute_dtype=compute_dtype,
        output_dtype=output_dtype,
    )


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
    """Apply grouped gated RMSNorm / LayerNorm over the trailing dimension on XLA.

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
    return rms_norm_gated_xla(
        x,
        gate,
        weight,
        eps=eps,
        activation=activation,
        n_groups=n_groups,
        norm_before_gate=norm_before_gate,
        rms_norm=rms_norm,
    )


__all__ = ("rms_norm", "rms_norm_gated")
