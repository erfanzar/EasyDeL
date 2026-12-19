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

"""Project resolved checkpoint quantization schemes onto EasyDeL ``reform_param`` rules."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass

from ._canonical import ActivationQuantKind, CanonicalQuantizedWeight, QuantSpec, SourceFormat

if tp.TYPE_CHECKING:
    from jax import Array

    from ._adapter import CheckpointQuantAdapter
    from ._scheme import ResolvedScheme

LOADABLE_PARAM_NAMES: frozenset[str] = frozenset({"quant_kernel", "quant_scales", "quant_biases"})


def canonical_param_names(target: QuantSpec, source: SourceFormat) -> tuple[str, ...]:
    """List the EasyDeL parameter names a quantized weight expands into."""
    names = ["quant_kernel", "quant_scales"]
    if target.needs_biases:
        names.append("quant_biases")
    if source.has_global_scale:
        names.append("output_scale")
    if target.activation.kind is ActivationQuantKind.STATIC:
        names.append("activation_scale")
    return tuple(names)


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _to_jax(tensor: tp.Any) -> Array:
    from easydel.utils.parameters_transformation import TensorConverter

    return TensorConverter.to_jax_preserving_dtype(tensor)


@dataclass(frozen=True, slots=True)
class ToCanonical:
    """``fuser`` callable: checkpoint tensors -> :class:`CanonicalQuantizedWeight`."""

    adapter: type[CheckpointQuantAdapter]
    source: SourceFormat
    target: QuantSpec
    suffixes: tuple[str, ...]

    def __call__(self, *tensors: tp.Any) -> CanonicalQuantizedWeight:
        if len(tensors) != len(self.suffixes):
            raise ValueError(
                f"{self.adapter.__name__} expected {len(self.suffixes)} source tensors "
                f"{self.suffixes}, got {len(tensors)}."
            )
        payload = {suffix: _to_jax(tensor) for suffix, tensor in zip(self.suffixes, tensors, strict=True)}
        return self.adapter.to_canonical(payload, source=self.source, target=self.target)


@dataclass(frozen=True, slots=True)
class ExtractField:
    """``spliter`` callable: project one parameter out of a :class:`CanonicalQuantizedWeight`."""

    name: str

    def __call__(self, weight: CanonicalQuantizedWeight) -> Array:
        if not isinstance(weight, CanonicalQuantizedWeight):
            raise TypeError(
                f"Split {self.name!r} expected a CanonicalQuantizedWeight, got {type(weight).__name__}. "
                f"This means the rule's fuser did not run before its splits."
            )
        arrays = weight.arrays()
        if self.name not in arrays:
            raise KeyError(
                f"Adapter produced no {self.name!r}, but the reform rule declared it. Available: {sorted(arrays)}."
            )
        return arrays[self.name]


@dataclass(frozen=True, slots=True)
class FromCanonical:
    """``inverse_fuser`` callable used when exporting back to checkpoint form."""

    adapter: type[CheckpointQuantAdapter]
    source: SourceFormat
    target: QuantSpec
    sources: tuple[str, ...]

    def __call__(self, weight: CanonicalQuantizedWeight) -> dict[str, Array]:
        tensors = self.adapter.from_canonical(weight, source=self.source, target=self.target)
        return dict(zip(self.sources, tensors, strict=True))


@dataclass(frozen=True, slots=True)
class RebuildCanonical:
    """``inverse_spliter`` placeholder raising until checkpoint-quantized export is implemented."""

    adapter: type[CheckpointQuantAdapter]
    quant_method: str

    def __call__(self, *args: tp.Any, **kwargs: tp.Any) -> tp.Never:
        raise NotImplementedError(
            f"Exporting a model loaded from a {self.quant_method!r} checkpoint is not supported yet "
            f"(adapter={self.adapter.__name__}). Dequantize the model before exporting."
        )


def checkpoint_quant_reform_param(
    scheme: ResolvedScheme,
    *,
    target_prefix: str = "",
    source_prefix: str | None = None,
    log_label: str | None = None,
) -> dict[str, dict[str, tp.Any]]:
    """Build the ``reform_param`` rule loading one pre-quantized weight."""
    suffixes = scheme.source_suffixes
    if not suffixes:
        raise ValueError(f"{scheme.adapter.__name__}.source_suffixes() returned no suffixes for {scheme.path!r}.")
    if len(set(suffixes)) != len(suffixes):
        raise ValueError(f"{scheme.adapter.__name__}.source_suffixes() returned duplicates: {suffixes}.")

    src_prefix = target_prefix if source_prefix is None else source_prefix
    param_names = canonical_param_names(scheme.target, scheme.source)
    unsupported = tuple(name for name in param_names if name not in LOADABLE_PARAM_NAMES)
    if unsupported:
        raise NotImplementedError(
            f"{scheme.source.quant_method!r} checkpoints at {scheme.path!r} expand into {unsupported}, which "
            f"ParallelLinearQuantized does not register (it holds {sorted(LOADABLE_PARAM_NAMES)}). Loading one "
            f"needs the layer to gain the parameter and apply it in forward; until then the split would write "
            f"to nothing."
        )

    rule_key = _join(target_prefix, param_names[0])
    sources = tuple(_join(src_prefix, suffix) for suffix in suffixes)
    if rule_key in sources:
        raise ValueError(
            f"{scheme.adapter.__name__} declares a source {rule_key!r} that collides with the rule key; "
            f"the fusion would be skipped because the target already exists in the checkpoint."
        )

    return {
        rule_key: {
            "sources": sources,
            "fuser": ToCanonical(adapter=scheme.adapter, source=scheme.source, target=scheme.target, suffixes=suffixes),
            "inverse_fuser": FromCanonical(
                adapter=scheme.adapter, source=scheme.source, target=scheme.target, sources=sources
            ),
            "splits": [{"name": _join(target_prefix, name), "spliter": ExtractField(name)} for name in param_names],
            "inverse_spliter": RebuildCanonical(adapter=scheme.adapter, quant_method=scheme.source.quant_method),
            "preserve_dtype": True,
            "log_label": log_label or f"{scheme.source.quant_method} quantized weights",
        }
    }
