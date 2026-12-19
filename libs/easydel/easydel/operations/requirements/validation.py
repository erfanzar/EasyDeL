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

"""Validation utilities for operation requirements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .requirements import OperationRequirements
from .types import CacheType, ExecutionMode, MetadataField

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "RequirementsValidator",
    "ValidationResult",
    "get_metadata_field_names",
    "validate_cache_compatibility",
    "validate_metadata_availability",
]


@dataclass
class ValidationResult:
    """Result of validating operation requirements."""

    is_valid: bool
    errors: list[str]
    warnings: list[str]

    @classmethod
    def success(cls, warnings: list[str] | None = None) -> ValidationResult:
        """Return a passing :class:`ValidationResult`."""
        return cls(is_valid=True, errors=[], warnings=warnings or [])

    @classmethod
    def failure(cls, errors: list[str], warnings: list[str] | None = None) -> ValidationResult:
        """Return a failing :class:`ValidationResult`."""
        return cls(is_valid=False, errors=errors, warnings=warnings or [])

    def __bool__(self) -> bool:
        return self.is_valid

    def raise_if_invalid(self, error_class: type[Exception] = ValueError) -> None:
        """Raise ``error_class`` with joined error messages if validation failed."""
        if not self.is_valid:
            raise error_class("\n".join(self.errors))


def get_metadata_field_names(fields: MetadataField) -> list[str]:
    """Return human-readable flag names set in ``fields``."""
    return [f.name for f in MetadataField if f != MetadataField.NONE and f in fields and f.name is not None]


def validate_cache_compatibility(requirements: OperationRequirements, cache_type: CacheType) -> ValidationResult:
    """Validate that ``cache_type`` satisfies ``requirements``."""
    if requirements.cache.is_compatible_with(cache_type):
        return ValidationResult.success()
    supported_names = [ct.name for ct in CacheType if ct in requirements.cache.supported and ct != CacheType.NONE]
    return ValidationResult.failure(
        errors=[
            f"Operation '{requirements.name}' does not support cache type '{cache_type.name}'. "
            f"Supported types: {supported_names}"
        ]
    )


def validate_metadata_availability(requirements: OperationRequirements, available: MetadataField) -> ValidationResult:
    """Validate that all required metadata fields in ``requirements`` exist in ``available``."""
    if requirements.metadata.is_satisfied_by(available):
        unused_optional = requirements.metadata.optional & ~available
        warnings = (
            [f"Optional metadata fields not available: {get_metadata_field_names(unused_optional)}"]
            if unused_optional != MetadataField.NONE
            else []
        )
        return ValidationResult.success(warnings=warnings)
    missing_names = get_metadata_field_names(requirements.metadata.missing_fields(available))
    return ValidationResult.failure(
        errors=[f"Operation '{requirements.name}' requires metadata fields that are not available: {missing_names}"]
    )


class RequirementsValidator:
    """Validate operation requirements against runtime cache and metadata availability."""

    def __init__(
        self, cache_type: CacheType, available_metadata: MetadataField, mode: ExecutionMode = ExecutionMode.MIXED
    ):
        self.cache_type = cache_type
        self.available_metadata = available_metadata
        self.mode = mode

    def validate(self, requirements: OperationRequirements) -> ValidationResult:
        """Validate a single :class:`OperationRequirements`."""
        cache_res = validate_cache_compatibility(requirements, self.cache_type)
        meta_res = validate_metadata_availability(requirements, self.available_metadata)
        errors = [*cache_res.errors, *meta_res.errors]
        warnings = [*cache_res.warnings, *meta_res.warnings]
        return ValidationResult.failure(errors, warnings) if errors else ValidationResult.success(warnings)

    def validate_all(self, requirements_list: Sequence[OperationRequirements]) -> ValidationResult:
        """Validate a sequence of :class:`OperationRequirements`."""
        errors: list[str] = []
        warnings: list[str] = []
        for reqs in requirements_list:
            res = self.validate(reqs)
            errors.extend(res.errors)
            warnings.extend(res.warnings)
        return ValidationResult.failure(errors, warnings) if errors else ValidationResult.success(warnings)

    def get_combined_metadata_requirements(self, requirements_list: Sequence[OperationRequirements]) -> MetadataField:
        """Return union of required metadata fields across ``requirements_list``."""
        combined = MetadataField.NONE
        for reqs in requirements_list:
            combined |= reqs.metadata.required
        return combined

    def get_common_cache_types(self, requirements_list: Sequence[OperationRequirements]) -> CacheType:
        """Return intersection of supported cache types across ``requirements_list``."""
        if not requirements_list:
            return CacheType.any()
        common = requirements_list[0].cache.supported
        for reqs in requirements_list[1:]:
            common &= reqs.cache.supported
        return common
