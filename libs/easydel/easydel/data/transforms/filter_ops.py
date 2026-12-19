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

"""Filter transforms for dropping rows by predicate or field emptiness."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass

from .base import Example, Transform


@dataclass(eq=False)
class FilterTransform(Transform):
    """Drop rows for which ``predicate(example)`` is falsy."""

    predicate: tp.Callable[[Example], bool]

    def __call__(self, example: Example) -> Example | None:
        return example if self.predicate(example) else None

    @property
    def is_filter(self) -> bool:
        return True

    def __repr__(self) -> str:
        return f"FilterTransform({getattr(self.predicate, '__name__', 'lambda')})"


@dataclass(eq=False)
class FilterByField(Transform):
    """Keep rows carrying ``field`` whose value satisfies ``predicate``."""

    field: str
    predicate: tp.Callable[[tp.Any], bool]

    def __call__(self, example: Example) -> Example | None:
        if self.field not in example:
            return None
        return example if self.predicate(example[self.field]) else None

    @property
    def is_filter(self) -> bool:
        return True

    def __repr__(self) -> str:
        return f"FilterByField({self.field!r}, {getattr(self.predicate, '__name__', 'lambda')})"


@dataclass(eq=False)
class FilterNonEmpty(Transform):
    """Drop rows where any required field in ``fields`` is missing, ``None``, or zero-length."""

    fields: list[str]

    def __call__(self, example: Example) -> Example | None:
        for name in self.fields:
            value = example.get(name)
            if value is None:
                return None
            try:
                if len(value) == 0:
                    return None
            except TypeError:
                pass
        return example

    @property
    def is_filter(self) -> bool:
        return True

    def __repr__(self) -> str:
        return f"FilterNonEmpty({self.fields!r})"
