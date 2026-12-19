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

"""Fluent builder API for operation requirements."""

from __future__ import annotations

from .requirements import CacheRequirements, MetadataRequirements, ModeSpecificRequirements, OperationRequirements
from .types import CacheType, ExecutionMode, MetadataField

__all__ = ["ModeSpecificBuilder", "RequirementsBuilder"]


class RequirementsBuilder:
    """Fluent builder for :class:`OperationRequirements`."""

    def __init__(self, name: str = ""):
        self._name = name
        self._required_metadata = MetadataField.NONE
        self._optional_metadata = MetadataField.NONE
        self._supported_cache = CacheType.any()
        self._preferred_cache: CacheType | None = None
        self._requires_cache: bool = True
        self._cache_view_class: type | None = None

    def require_metadata(self, fields: MetadataField) -> RequirementsBuilder:
        """Add required metadata fields."""
        self._required_metadata |= fields
        return self

    def optional_metadata(self, fields: MetadataField) -> RequirementsBuilder:
        """Add optional metadata fields."""
        self._optional_metadata |= fields
        return self

    def support_cache(self, cache_types: CacheType) -> RequirementsBuilder:
        """Replace supported cache types with ``cache_types``."""
        self._supported_cache = cache_types
        return self

    def add_cache_support(self, cache_types: CacheType) -> RequirementsBuilder:
        """Union ``cache_types`` into supported cache types."""
        self._supported_cache |= cache_types
        return self

    def prefer_cache(self, cache_type: CacheType) -> RequirementsBuilder:
        """Set preferred cache type."""
        self._preferred_cache = cache_type
        return self

    def requires_cache(self, value: bool = True) -> RequirementsBuilder:
        """Set whether the operation requires a cache."""
        self._requires_cache = value
        return self

    def no_cache_required(self) -> RequirementsBuilder:
        """Mark the operation as not requiring a cache."""
        self._requires_cache = False
        return self

    def use_cache_view(self, cache_view_class: type) -> RequirementsBuilder:
        """Set the required cache view class."""
        self._cache_view_class = cache_view_class
        return self

    def build(self) -> OperationRequirements:
        """Construct the :class:`OperationRequirements` instance."""
        return OperationRequirements(
            metadata=MetadataRequirements(self._required_metadata, self._optional_metadata),
            cache=CacheRequirements(
                supported=self._supported_cache,
                preferred=self._preferred_cache,
                requires_cache=self._requires_cache,
                cache_view_class=self._cache_view_class,
            ),
            name=self._name,
        )


class ModeSpecificBuilder:
    """Fluent builder for :class:`ModeSpecificRequirements`."""

    def __init__(self, name: str = ""):
        self._name = name
        self._prefill_builder = RequirementsBuilder(f"{name}_prefill")
        self._decode_builder = RequirementsBuilder(f"{name}_decode")
        self._mixed_builder: RequirementsBuilder | None = None
        self._current_builder: RequirementsBuilder = self._prefill_builder

    def for_prefill(self) -> ModeSpecificBuilder:
        """Switch to configuring prefill requirements."""
        self._current_builder = self._prefill_builder
        return self

    def for_decode(self) -> ModeSpecificBuilder:
        """Switch to configuring decode requirements."""
        self._current_builder = self._decode_builder
        return self

    def for_mixed(self) -> ModeSpecificBuilder:
        """Switch to configuring explicit mixed-mode requirements."""
        if self._mixed_builder is None:
            self._mixed_builder = RequirementsBuilder(f"{self._name}_mixed")
        self._current_builder = self._mixed_builder
        return self

    def _forward(self, method: str, *args) -> ModeSpecificBuilder:
        getattr(self._current_builder, method)(*args)
        return self

    def require_metadata(self, fields: MetadataField) -> ModeSpecificBuilder:
        return self._forward("require_metadata", fields)

    def optional_metadata(self, fields: MetadataField) -> ModeSpecificBuilder:
        return self._forward("optional_metadata", fields)

    def support_cache(self, cache_types: CacheType) -> ModeSpecificBuilder:
        return self._forward("support_cache", cache_types)

    def prefer_cache(self, cache_type: CacheType) -> ModeSpecificBuilder:
        return self._forward("prefer_cache", cache_type)

    def requires_cache(self, value: bool = True) -> ModeSpecificBuilder:
        return self._forward("requires_cache", value)

    def no_cache_required(self) -> ModeSpecificBuilder:
        return self._forward("no_cache_required")

    def use_cache_view(self, cache_view_class: type) -> ModeSpecificBuilder:
        return self._forward("use_cache_view", cache_view_class)

    def build(self) -> ModeSpecificRequirements:
        """Construct the :class:`ModeSpecificRequirements` instance."""
        return ModeSpecificRequirements(
            prefill=self._prefill_builder.build(),
            decode=self._decode_builder.build(),
            mixed=self._mixed_builder.build() if self._mixed_builder else None,
        )

    def get(self, mode: ExecutionMode) -> OperationRequirements:
        """Build and return requirements for ``mode``."""
        return self.build().get(mode)
