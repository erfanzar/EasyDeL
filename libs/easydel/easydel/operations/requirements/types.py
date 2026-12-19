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

"""Type definitions for the operation requirements system."""

from enum import Enum, Flag, auto

__all__ = ["CacheType", "ExecutionMode", "MetadataField"]


class ExecutionMode(Enum):
    """Execution mode for inference operations."""

    PREFILL = "prefill"
    DECODE = "decode"
    MIXED = "mixed"


class MetadataField(Flag):
    """Metadata fields that operations can require."""

    NONE = 0
    SEQ_LENS = auto()
    CONTEXT_LENS = auto()
    POSITIONS = auto()
    QUERY_START_LOC = auto()
    PAGES_TABLES = auto()
    SLOT_MAPPING = auto()
    REQUEST_DISTRIBUTION = auto()
    HAS_INITIAL_STATE = auto()
    STATE_INDICES = auto()
    LOGITS_INDICES = auto()

    @classmethod
    def basic(cls) -> "MetadataField":
        """Minimal metadata bundle (``SEQ_LENS | POSITIONS | LOGITS_INDICES``)."""
        return cls.SEQ_LENS | cls.POSITIONS | cls.LOGITS_INDICES

    @classmethod
    def ragged(cls) -> "MetadataField":
        """Metadata for ragged-batch attention."""
        return cls.basic() | cls.QUERY_START_LOC | cls.CONTEXT_LENS

    @classmethod
    def paged_v2(cls) -> "MetadataField":
        """Metadata for RPA v2 paged attention."""
        return cls.ragged() | cls.PAGES_TABLES | cls.SLOT_MAPPING

    @classmethod
    def paged_v3(cls) -> "MetadataField":
        """Metadata for RPA v3 paged attention."""
        return cls.ragged() | cls.PAGES_TABLES | cls.REQUEST_DISTRIBUTION

    @classmethod
    def recurrent(cls) -> "MetadataField":
        """Metadata for recurrent / state-space models."""
        return cls.basic() | cls.HAS_INITIAL_STATE | cls.STATE_INDICES


class CacheType(Flag):
    """Cache types that operations can support."""

    NONE = 0
    TRANSFORMER = auto()
    RAGGED_PAGES = auto()
    RECURRENT = auto()
    HYBRID = auto()

    @classmethod
    def any(cls) -> "CacheType":
        """Union of all cache types."""
        return cls.TRANSFORMER | cls.RAGGED_PAGES | cls.RECURRENT | cls.HYBRID

    @classmethod
    def attention(cls) -> "CacheType":
        """Cache types suitable for attention operations."""
        return cls.TRANSFORMER | cls.RAGGED_PAGES | cls.HYBRID

    def is_compatible_with(self, other: "CacheType") -> bool:
        """Return True if this cache type overlaps with ``other``."""
        return bool(self & other)
