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

"""Declarative metadata and cache requirements for EasyDeL operations."""

from .builder import ModeSpecificBuilder, RequirementsBuilder
from .requirements import (
    CacheRequirements,
    MetadataRequirements,
    ModeSpecificRequirements,
    OperationRequirements,
)
from .types import CacheType, ExecutionMode, MetadataField
from .validation import (
    RequirementsValidator,
    ValidationResult,
    get_metadata_field_names,
    validate_cache_compatibility,
    validate_metadata_availability,
)

__all__ = [
    "CacheRequirements",
    "CacheType",
    "ExecutionMode",
    "MetadataField",
    "MetadataRequirements",
    "ModeSpecificBuilder",
    "ModeSpecificRequirements",
    "OperationRequirements",
    "RequirementsBuilder",
    "RequirementsValidator",
    "ValidationResult",
    "get_metadata_field_names",
    "validate_cache_compatibility",
    "validate_metadata_availability",
]
