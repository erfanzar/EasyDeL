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

"""Core requirement dataclasses for the operation requirements system."""

from __future__ import annotations

from dataclasses import dataclass, field

from .types import CacheType, ExecutionMode, MetadataField

__all__ = ["CacheRequirements", "MetadataRequirements", "ModeSpecificRequirements", "OperationRequirements"]


def _merge_optional(left, right):
    if left == right or right is None:
        return left
    return right if left is None else None


@dataclass(frozen=True)
class MetadataRequirements:
    """Required and optional metadata field flags for an operation."""

    required: MetadataField = MetadataField.NONE
    optional: MetadataField = MetadataField.NONE

    def __or__(self, other: MetadataRequirements) -> MetadataRequirements:
        return MetadataRequirements(self.required | other.required, self.optional | other.optional)

    def __and__(self, other: MetadataRequirements) -> MetadataRequirements:
        return MetadataRequirements(self.required & other.required, self.optional & other.optional)

    @property
    def all_fields(self) -> MetadataField:
        """All metadata fields touched by the operation (``required | optional``)."""
        return self.required | self.optional

    def is_satisfied_by(self, available: MetadataField) -> bool:
        """Return True if all required fields are present in ``available``."""
        return (self.required & available) == self.required

    def missing_fields(self, available: MetadataField) -> MetadataField:
        """Return required fields absent from ``available``."""
        return self.required & ~available


@dataclass(frozen=True)
class CacheRequirements:
    """Supported/preferred cache types and cache view class for an operation."""

    supported: CacheType = field(default_factory=CacheType.any)
    preferred: CacheType | None = None
    requires_cache: bool = True
    cache_view_class: type | None = None

    def __or__(self, other: CacheRequirements) -> CacheRequirements:
        """Combine cache requirements (intersect supported, OR requires_cache)."""
        return CacheRequirements(
            supported=self.supported & other.supported,
            preferred=_merge_optional(self.preferred, other.preferred),
            requires_cache=self.requires_cache or other.requires_cache,
            cache_view_class=_merge_optional(self.cache_view_class, other.cache_view_class),
        )

    def is_compatible_with(self, cache_type: CacheType) -> bool:
        """Return True if ``cache_type`` satisfies these cache requirements."""
        if cache_type == CacheType.NONE:
            return not self.requires_cache
        return self.supported.is_compatible_with(cache_type)


@dataclass(frozen=True)
class OperationRequirements:
    """Complete metadata and cache requirements for an operation."""

    metadata: MetadataRequirements = field(default_factory=MetadataRequirements)
    cache: CacheRequirements = field(default_factory=CacheRequirements)
    name: str = ""

    def __or__(self, other: OperationRequirements) -> OperationRequirements:
        return OperationRequirements(
            metadata=self.metadata | other.metadata,
            cache=self.cache | other.cache,
            name=f"{self.name}+{other.name}" if self.name and other.name else self.name or other.name,
        )

    @classmethod
    def create(
        cls,
        name: str = "",
        required_metadata: MetadataField = MetadataField.NONE,
        optional_metadata: MetadataField = MetadataField.NONE,
        supported_cache: CacheType | None = None,
        preferred_cache: CacheType | None = None,
        requires_cache: bool = True,
        cache_view_class: type | None = None,
    ) -> OperationRequirements:
        """Create an :class:`OperationRequirements` from flat fields."""
        return cls(
            metadata=MetadataRequirements(required=required_metadata, optional=optional_metadata),
            cache=CacheRequirements(
                supported=CacheType.any() if supported_cache is None else supported_cache,
                preferred=preferred_cache,
                requires_cache=requires_cache,
                cache_view_class=cache_view_class,
            ),
            name=name,
        )

    @classmethod
    def default(cls, name: str = "") -> OperationRequirements:
        """Create default requirements (basic metadata, any cache)."""
        return cls.create(name=name, required_metadata=MetadataField.basic(), supported_cache=CacheType.any())

    def with_requires_cache(self, requires_cache: bool) -> OperationRequirements:
        """Return a copy with ``requires_cache`` updated (clearing ``cache_view_class`` if False)."""
        return OperationRequirements(
            metadata=self.metadata,
            cache=CacheRequirements(
                supported=self.cache.supported,
                preferred=self.cache.preferred,
                requires_cache=requires_cache,
                cache_view_class=self.cache.cache_view_class if requires_cache else None,
            ),
            name=self.name,
        )


@dataclass(frozen=True)
class ModeSpecificRequirements:
    """Requirements that may differ across prefill, decode, and mixed modes."""

    prefill: OperationRequirements = field(default_factory=OperationRequirements.default)
    decode: OperationRequirements = field(default_factory=OperationRequirements.default)
    mixed: OperationRequirements | None = None

    def get(self, mode: ExecutionMode) -> OperationRequirements:
        """Return requirements for ``mode`` (mixed defaults to ``prefill | decode``)."""
        if mode == ExecutionMode.PREFILL:
            return self.prefill
        if mode == ExecutionMode.DECODE:
            return self.decode
        return self.mixed if self.mixed is not None else (self.prefill | self.decode)

    @classmethod
    def uniform(cls, requirements: OperationRequirements) -> ModeSpecificRequirements:
        """Create mode-specific requirements using ``requirements`` for every mode."""
        return cls(prefill=requirements, decode=requirements, mixed=requirements)
