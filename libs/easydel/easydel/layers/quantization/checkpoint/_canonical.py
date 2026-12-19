# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Canonical runtime seam between externally quantized checkpoints and EasyDeL layers."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass, field, replace
from enum import StrEnum

from .._configs import QuantizationConfig, QuantizationType, resolve_ejkernel_quant_params

if tp.TYPE_CHECKING:
    from jax import Array


class ActivationQuantKind(StrEnum):
    """How activations are treated at matmul time."""

    NONE = "none"
    DYNAMIC = "dynamic"
    STATIC = "static"


@dataclass(frozen=True, slots=True)
class ActivationPolicy:
    """Hashable activation-quantization policy attached to a quantized weight."""

    kind: ActivationQuantKind = ActivationQuantKind.NONE
    dtype: tp.Literal["int8", "fp8_e4m3"] | None = None

    def __post_init__(self) -> None:
        if self.kind is ActivationQuantKind.NONE and self.dtype is not None:
            raise ValueError(f"ActivationPolicy(kind=none) cannot carry dtype={self.dtype!r}.")

    @property
    def quantizes(self) -> bool:
        return self.kind is not ActivationQuantKind.NONE

    @classmethod
    def none(cls) -> ActivationPolicy:
        return cls(kind=ActivationQuantKind.NONE)

    @classmethod
    def dynamic(cls, dtype: tp.Literal["int8", "fp8_e4m3"] | None = None) -> ActivationPolicy:
        return cls(kind=ActivationQuantKind.DYNAMIC, dtype=dtype)

    @classmethod
    def static(cls, dtype: tp.Literal["int8", "fp8_e4m3"] | None = None) -> ActivationPolicy:
        return cls(kind=ActivationQuantKind.STATIC, dtype=dtype)


@dataclass(frozen=True, slots=True)
class QuantSpec:
    """Runtime quantization target executed by EasyDeL kernels."""

    dtype: QuantizationType
    group_size: int
    bits: int
    expert_dim: bool = False
    activation: ActivationPolicy = field(default_factory=ActivationPolicy.none)

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", QuantizationType(self.dtype))
        object.__setattr__(self, "group_size", int(self.group_size))
        object.__setattr__(self, "bits", int(self.bits))
        resolve_ejkernel_quant_params(self.to_quantization_config())

    @property
    def resolved(self) -> tuple[str, int, int, bool]:
        return resolve_ejkernel_quant_params(self.to_quantization_config())

    @property
    def mode(self) -> str:
        return self.resolved[0]

    @property
    def needs_biases(self) -> bool:
        return self.resolved[3]

    def to_quantization_config(self) -> QuantizationConfig:
        return QuantizationConfig(dtype=self.dtype, group_size=self.group_size, bits=self.bits)


@dataclass(frozen=True, slots=True)
class SourceFormat:
    """Descriptive on-disk format parsed from a checkpoint's ``quantization_config``."""

    quant_method: str
    weight_dtype: str | None = None
    block_shape: tuple[int, ...] | None = None
    group_size: int | None = None
    symmetric: bool = True
    has_zero_point: bool = False
    has_global_scale: bool = False
    activation: ActivationPolicy = field(default_factory=ActivationPolicy.none)
    raw: tp.Mapping[str, tp.Any] = field(default_factory=dict, hash=False)

    @property
    def is_block_scaled(self) -> bool:
        return self.block_shape is not None


@dataclass(frozen=True, slots=True)
class CanonicalQuantizedWeight:
    """Single canonical quantized weight representation consumed by EasyDeL layers."""

    quant_kernel: Array
    quant_scales: Array
    quant_biases: Array | None
    spec: QuantSpec
    output_scale: Array | None = None
    activation_scale: Array | None = None

    def __post_init__(self) -> None:
        if self.spec.needs_biases and self.quant_biases is None:
            raise ValueError(f"spec.dtype={self.spec.dtype} requires quant_biases, got None.")
        if not self.spec.needs_biases and self.quant_biases is not None:
            raise ValueError(f"spec.dtype={self.spec.dtype} does not use quant_biases, but one was provided.")
        is_static = self.spec.activation.kind is ActivationQuantKind.STATIC
        if is_static and self.activation_scale is None:
            raise ValueError("A static activation policy requires activation_scale.")
        if not is_static and self.activation_scale is not None:
            raise ValueError(
                f"activation_scale is only valid for a static activation policy, got kind={self.spec.activation.kind}."
            )

    @classmethod
    def from_dense(
        cls,
        dense: Array,
        *,
        spec: QuantSpec,
        output_scale: Array | None = None,
        activation_scale: Array | None = None,
    ) -> CanonicalQuantizedWeight:
        """Pack a dense ``[in, out]`` (or ``[experts, in, out]``) float weight into canonical ejkernel layout."""
        from easydel.layers.linears._linear_quantized import (
            _effective_ejkernel_group_size,
            prepack_quantized_weights_jit,
        )

        mode, group_size, bits, needs_biases = spec.resolved
        effective_group_size = _effective_ejkernel_group_size(mode, group_size, tuple(dense.shape))
        if effective_group_size != group_size:
            spec = replace(spec, group_size=effective_group_size)

        packed = prepack_quantized_weights_jit(dense, group_size=effective_group_size, bits=bits, mode=mode)
        quant_kernel, quant_scales, quant_biases = packed if needs_biases else (*packed, None)
        return cls(
            quant_kernel=quant_kernel,
            quant_scales=quant_scales,
            quant_biases=quant_biases,
            spec=spec,
            output_scale=output_scale,
            activation_scale=activation_scale,
        )

    def arrays(self) -> dict[str, Array]:
        """Return the non-``None`` array payload keyed by EasyDeL parameter name."""
        payload: dict[str, Array] = {"quant_kernel": self.quant_kernel, "quant_scales": self.quant_scales}
        for name in ("quant_biases", "output_scale", "activation_scale"):
            value = getattr(self, name)
            if value is not None:
                payload[name] = value
        return payload
