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

"""Adapter contract, :class:`DeclarativeCheckpointAdapter`, and registry for pre-quantized checkpoints."""

from __future__ import annotations

import abc
import functools
import re
import typing as tp
from dataclasses import dataclass, field

from eformer.loggings import get_logger

from easydel.utils.registery import Registry

from .._configs import QuantizationType
from ._canonical import ActivationPolicy, CanonicalQuantizedWeight, QuantSpec, SourceFormat
from ._decode import largest_supported_group_size

if tp.TYPE_CHECKING:
    from jax import Array

logger = get_logger(__name__)

CHECKPOINT_QUANT_CATEGORY = "checkpoint-quant"


@dataclass(frozen=True, slots=True)
class IgnoreRules:
    """Layers a checkpoint declares as unquantized (exact paths, HF prefixes/suffixes, and regex patterns)."""

    exact: frozenset[str] = frozenset()
    prefixes: tuple[str, ...] = ()
    patterns: tuple[str, ...] = ()

    def matches(self, path: str) -> bool:
        """Return ``True`` when ``path`` is excluded from quantization."""
        return (
            path in self.exact
            or any(_module_pattern_matches(entry, path) for entry in self.prefixes)
            or any(re.search(pattern, path) for pattern in self.patterns)
        )

    def merged_with(self, other: IgnoreRules) -> IgnoreRules:
        """Union this rule set with ``other``."""
        return IgnoreRules(
            exact=self.exact | other.exact,
            prefixes=(*self.prefixes, *other.prefixes),
            patterns=(*self.patterns, *other.patterns),
        )


def _module_pattern_matches(entry: str, path: str) -> bool:
    """HF-compatible ``modules_to_not_convert`` matching (suffix, container prefix regex, or whole regex)."""
    if path.endswith(entry):
        return True
    container = _compile_or_none(f"{entry}\\.")
    if container is not None and container.match(path):
        return True
    whole = _compile_or_none(entry) if container is not None else None
    if whole is None:
        return path == entry or path.startswith(f"{entry}.")
    return bool(whole.match(path))


@functools.cache
def _compile_or_none(pattern: str) -> re.Pattern[str] | None:
    try:
        return re.compile(pattern)
    except re.error:
        return None


def parse_ignore_rules(quant_config: tp.Mapping[str, tp.Any]) -> IgnoreRules:
    """Parse ``ignored_layers``, ``ignore`` (including ``re:`` patterns), and ``modules_to_not_convert``."""
    exact: set[str] = set()
    patterns: list[str] = []
    for key in ("ignored_layers", "ignore"):
        for entry in quant_config.get(key) or ():
            if isinstance(entry, str) and entry.startswith("re:"):
                patterns.append(entry[3:])
            else:
                exact.add(str(entry))
    prefixes = tuple(str(entry) for entry in (quant_config.get("modules_to_not_convert") or ()))
    return IgnoreRules(exact=frozenset(exact), prefixes=prefixes, patterns=tuple(patterns))


def parse_activation_policy(
    scheme: str | None,
    *,
    dtype: tp.Literal["int8", "fp8_e4m3"] = "fp8_e4m3",
) -> ActivationPolicy:
    """Translate an ``activation_scheme`` string into an :class:`ActivationPolicy`."""
    if scheme == "dynamic":
        return ActivationPolicy.dynamic(dtype)
    if scheme == "static":
        return ActivationPolicy.static(dtype)
    return ActivationPolicy.none()


def build_affine_spec(
    *,
    bits: int,
    group_size: int | None,
    expert_dim: bool,
    activation: ActivationPolicy,
    contracting_hint: int | None = None,
) -> QuantSpec:
    """Build an affine :class:`QuantSpec`, resolving a legal group size for per-channel schemes."""
    resolved = (
        largest_supported_group_size(int(contracting_hint or 128))
        if not group_size or int(group_size) <= 0
        else int(group_size)
    )
    return QuantSpec(
        dtype=QuantizationType.AFFINE,
        group_size=resolved,
        bits=bits,
        expert_dim=expert_dim,
        activation=activation,
    )


@dataclass(frozen=True, slots=True)
class ConfigParse:
    """An adapter's reading of a checkpoint's ``quantization_config``."""

    default: SourceFormat | None = None
    overrides: tuple[tuple[str, SourceFormat], ...] = ()
    ignored: IgnoreRules = field(default_factory=IgnoreRules)


class CheckpointQuantAdapter(abc.ABC):
    """Base namespace class for one on-disk quantized checkpoint format."""

    quant_methods: tp.ClassVar[tuple[str, ...]] = ()

    @classmethod
    @abc.abstractmethod
    def parse_config(cls, quant_config: tp.Mapping[str, tp.Any]) -> ConfigParse:
        """Read the checkpoint's ``quantization_config`` block."""

    @classmethod
    @abc.abstractmethod
    def target_spec(cls, source: SourceFormat, *, expert_dim: bool = False) -> QuantSpec:
        """Choose the runtime :class:`QuantSpec` target for ``source``."""

    @classmethod
    @abc.abstractmethod
    def source_suffixes(cls, source: SourceFormat) -> tuple[str, ...]:
        """Return the ordered checkpoint tensor suffixes consumed for one weight."""

    @classmethod
    @abc.abstractmethod
    def to_canonical(
        cls,
        tensors: tp.Mapping[str, Array],
        *,
        source: SourceFormat,
        target: QuantSpec,
    ) -> CanonicalQuantizedWeight:
        """Convert checkpoint tensors into :class:`CanonicalQuantizedWeight`."""

    @classmethod
    def from_canonical(
        cls,
        weight: CanonicalQuantizedWeight,
        *,
        source: SourceFormat,
        target: QuantSpec,
    ) -> tuple[Array, ...]:
        """Invert :meth:`to_canonical` for checkpoint export (optional)."""
        raise NotImplementedError(
            f"{cls.__name__} does not implement checkpoint export. "
            f"Exporting a model loaded from a {source.quant_method!r} checkpoint requires "
            f"either dequantizing first or implementing from_canonical()."
        )


class DeclarativeCheckpointAdapter(CheckpointQuantAdapter):
    """Declarative base adapter for single-scheme pre-quantized checkpoint formats.

    Subclasses declare format metadata as class attributes and implement
    :meth:`_decode_dense` (and optionally :meth:`_build_source_format` or
    :meth:`_extract_output_scale`), eliminating repetitive ``parse_config``,
    ``target_spec``, ``source_suffixes``, and ``to_canonical`` boilerplate.
    """

    source_method: tp.ClassVar[str | None] = None
    source_weight_dtype: tp.ClassVar[str | None] = None
    default_group_size: tp.ClassVar[int | None] = None
    has_global_scale: tp.ClassVar[bool] = False
    read_activation_scheme: tp.ClassVar[bool] = False
    target_dtype: tp.ClassVar[QuantizationType] = QuantizationType.AFFINE
    target_group_size: tp.ClassVar[int | None] = None
    target_bits: tp.ClassVar[int] = 4
    base_suffixes: tp.ClassVar[tuple[str, ...]] = ("weight", "weight_scale")
    static_activation_suffix: tp.ClassVar[str | None] = None

    @classmethod
    def _build_source_format(cls, quant_config: tp.Mapping[str, tp.Any]) -> SourceFormat:
        group_size = (
            int(quant_config.get("group_size", cls.default_group_size)) if cls.default_group_size is not None else None
        )
        activation = (
            parse_activation_policy(quant_config.get("activation_scheme"))
            if cls.read_activation_scheme
            else ActivationPolicy.none()
        )
        return SourceFormat(
            quant_method=cls.source_method or cls.quant_methods[0],
            weight_dtype=cls.source_weight_dtype,
            group_size=group_size,
            has_global_scale=cls.has_global_scale,
            activation=activation,
            raw=dict(quant_config),
        )

    @classmethod
    def parse_config(cls, quant_config: tp.Mapping[str, tp.Any]) -> ConfigParse:
        return ConfigParse(default=cls._build_source_format(quant_config), ignored=parse_ignore_rules(quant_config))

    @classmethod
    def target_spec(cls, source: SourceFormat, *, expert_dim: bool = False) -> QuantSpec:
        bits = (
            int(source.raw.get("bits", cls.target_bits))
            if cls.target_dtype is QuantizationType.AFFINE
            else cls.target_bits
        )
        if cls.target_dtype is QuantizationType.AFFINE:
            return build_affine_spec(
                bits=bits,
                group_size=cls.target_group_size if cls.target_group_size is not None else source.group_size,
                expert_dim=expert_dim,
                activation=source.activation,
            )
        return QuantSpec(
            dtype=cls.target_dtype,
            group_size=int(cls.target_group_size if cls.target_group_size is not None else (source.group_size or 32)),
            bits=bits,
            expert_dim=expert_dim,
            activation=source.activation,
        )

    @classmethod
    def source_suffixes(cls, source: SourceFormat) -> tuple[str, ...]:
        suffixes = cls.base_suffixes
        if cls.static_activation_suffix and source.activation.kind.value == "static":
            return (*suffixes, cls.static_activation_suffix)
        return suffixes

    @classmethod
    @abc.abstractmethod
    def _decode_dense(cls, tensors: tp.Mapping[str, Array], source: SourceFormat) -> Array:
        """Decode checkpoint tensors to dense float array in ``[in, out]`` layout."""

    @classmethod
    def _extract_output_scale(cls, tensors: tp.Mapping[str, Array], source: SourceFormat) -> Array | None:
        del tensors, source
        return None

    @classmethod
    def to_canonical(
        cls,
        tensors: tp.Mapping[str, Array],
        *,
        source: SourceFormat,
        target: QuantSpec,
    ) -> CanonicalQuantizedWeight:
        dense = cls._decode_dense(tensors, source)
        act_scale = tensors.get(cls.static_activation_suffix) if cls.static_activation_suffix else None
        return CanonicalQuantizedWeight.from_dense(
            dense,
            spec=target,
            output_scale=cls._extract_output_scale(tensors, source),
            activation_scale=act_scale,
        )


def register_adapter(
    *quant_methods: str,
    overwrite: bool = False,
) -> tp.Callable[[type[CheckpointQuantAdapter]], type[CheckpointQuantAdapter]]:
    """Register a :class:`CheckpointQuantAdapter` under its ``quant_method`` names."""

    def decorator(adapter_cls: type[CheckpointQuantAdapter]) -> type[CheckpointQuantAdapter]:
        if not issubclass(adapter_cls, CheckpointQuantAdapter):
            raise TypeError(f"{adapter_cls.__name__} must subclass CheckpointQuantAdapter to be registered.")
        names = tuple(quant_methods) or adapter_cls.quant_methods
        if not names:
            raise ValueError(f"{adapter_cls.__name__} must declare `quant_methods` or pass names to register_adapter().")
        adapter_cls.quant_methods = names
        Registry.register(
            CHECKPOINT_QUANT_CATEGORY,
            list(names),
            metadata={"quant_methods": tuple(names)},
            overwrite=overwrite,
        )(adapter_cls)
        logger.debug("Registered checkpoint quantization adapter %s for %s", adapter_cls.__name__, names)
        return adapter_cls

    return decorator


def get_adapter(quant_method: str) -> type[CheckpointQuantAdapter]:
    """Look up the adapter registered for ``quant_method``."""
    adapter = Registry.get(CHECKPOINT_QUANT_CATEGORY, quant_method)
    if adapter is None:
        available = sorted(Registry.list_implementations(CHECKPOINT_QUANT_CATEGORY))
        raise NotImplementedError(
            f"No checkpoint quantization adapter registered for quant_method={quant_method!r}. "
            f"Available: {available or '(none)'}."
        )
    return tp.cast(type[CheckpointQuantAdapter], adapter)


def available_quant_methods() -> list[str]:
    """Return sorted list of every registered ``quant_method``."""
    return sorted(Registry.list_implementations(CHECKPOINT_QUANT_CATEGORY))
