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

"""Base transform abstractions and sequential transform chaining."""

from __future__ import annotations

import typing as tp
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass

Example = dict[str, tp.Any]


class Transform(ABC):
    """One-in / one-out (or drop-via-``None``) composable row transform."""

    @abstractmethod
    def __call__(self, example: Example) -> Example | None:
        """Transform ``example`` and return the new row dict, or ``None`` to drop it."""
        ...

    def __rshift__(self, other: Transform) -> ChainedTransform:
        """Compose ``self`` followed by ``other`` into a flat :class:`ChainedTransform`."""
        return ChainedTransform([self, other])

    @property
    def is_filter(self) -> bool:
        """Whether this transform may drop rows by returning ``None``."""
        return False

    @property
    def is_expand(self) -> bool:
        """Whether this transform may yield multiple rows per input."""
        return False

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


class ExpandTransform(ABC):
    """One-in / many-out row transform yielding zero or more derived examples."""

    @abstractmethod
    def __call__(self, example: Example) -> Iterator[Example]:
        """Yield zero or more transformed examples derived from ``example``."""
        ...

    @property
    def is_expand(self) -> bool:
        return True

    @property
    def is_filter(self) -> bool:
        return True

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


@dataclass(eq=False)
class ChainedTransform(Transform):
    """Flat sequential composition of :class:`Transform` instances (short-circuiting on ``None``)."""

    transforms: list[Transform]

    def __call__(self, example: Example) -> Example | None:
        result: Example | None = example
        for transform in self.transforms:
            if result is None:
                return None
            result = transform(result)
        return result

    def __rshift__(self, other: Transform) -> ChainedTransform:
        return ChainedTransform([*self.transforms, other])

    @property
    def is_filter(self) -> bool:
        return any(t.is_filter for t in self.transforms)

    def __repr__(self) -> str:
        return f"ChainedTransform({' >> '.join(repr(t) for t in self.transforms)})"

    def __len__(self) -> int:
        return len(self.transforms)

    def __iter__(self) -> Iterator[Transform]:
        return iter(self.transforms)
