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

"""Field manipulation transforms (rename, select, drop, extract, combine, add)."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass, field

from .base import Example, Transform


@dataclass(eq=False)
class RenameFields(Transform):
    """Rename top-level row keys according to ``mapping`` (non-mutating)."""

    mapping: dict[str, str]

    def __call__(self, example: Example) -> Example:
        return {self.mapping.get(k, k): v for k, v in example.items()}

    def __repr__(self) -> str:
        return f"RenameFields({self.mapping!r})"


@dataclass(frozen=True)
class SelectFields(Transform):
    """Project each row to only the whitelisted ``fields``."""

    fields: tp.Iterable[str] = field(compare=False)
    _field_set: frozenset[str] = field(init=False, repr=False, compare=True)

    def __post_init__(self):
        materialized = tuple(self.fields)
        object.__setattr__(self, "fields", materialized)
        object.__setattr__(self, "_field_set", frozenset(materialized))

    def __call__(self, example: Example) -> Example:
        return {k: v for k, v in example.items() if k in self._field_set}

    def __repr__(self) -> str:
        return f"SelectFields({list(self._field_set)!r})"


@dataclass(frozen=True)
class DropFields(Transform):
    """Remove all keys listed in ``fields`` from each row."""

    fields: tp.Iterable[str] = field(compare=False)
    _field_set: frozenset[str] = field(init=False, repr=False, compare=True)

    def __post_init__(self):
        materialized = tuple(self.fields)
        object.__setattr__(self, "fields", materialized)
        object.__setattr__(self, "_field_set", frozenset(materialized))

    def __call__(self, example: Example) -> Example:
        return {k: v for k, v in example.items() if k not in self._field_set}

    def __repr__(self) -> str:
        return f"DropFields({list(self._field_set)!r})"


@dataclass(eq=False)
class ExtractField(Transform):
    """Extract a nested field via dot/bracket path (e.g. ``"messages[0].content"``)."""

    source_path: str
    target_field: str
    default: tp.Any = None

    def __call__(self, example: Example) -> Example:
        result = example.copy()
        value = self._extract_path(example, self.source_path)
        result[self.target_field] = value if value is not None else self.default
        return result

    @staticmethod
    def _extract_path(data: tp.Any, path: str) -> tp.Any:
        current = data
        for part in path.replace("]", "").replace("[", ".").split("."):
            if current is None:
                return None
            if part.isdigit():
                idx = int(part)
                current = current[idx] if isinstance(current, list) and 0 <= idx < len(current) else None
            elif isinstance(current, dict):
                current = current.get(part)
            else:
                return None
        return current

    def __repr__(self) -> str:
        return f"ExtractField({self.source_path!r} -> {self.target_field!r})"


@dataclass(eq=False)
class CombineFields(Transform):
    """Combine ``source_fields`` into ``target_field`` via ``combiner`` or string join."""

    source_fields: list[str]
    target_field: str
    combiner: tp.Callable[[list[tp.Any]], tp.Any] | None = None
    separator: str = " "
    drop_sources: bool = False

    def __call__(self, example: Example) -> Example:
        values = [example.get(f) for f in self.source_fields]
        combined = (
            self.combiner(values) if self.combiner else self.separator.join(str(v) for v in values if v is not None)
        )
        result = example.copy()
        if self.drop_sources:
            for src_field in self.source_fields:
                result.pop(src_field, None)
        # Write target after dropping sources so target may alias one of source_fields.
        result[self.target_field] = combined
        return result

    def __repr__(self) -> str:
        return f"CombineFields({self.source_fields!r} -> {self.target_field!r})"


@dataclass(eq=False)
class AddField(Transform):
    """Add ``field`` with a constant value or a per-row callable ``value(example)``."""

    field: str
    value: tp.Any | tp.Callable[[Example], tp.Any]

    def __call__(self, example: Example) -> Example:
        result = example.copy()
        result[self.field] = self.value(example) if callable(self.value) else self.value
        return result

    def __repr__(self) -> str:
        if callable(self.value):
            return f"AddField({self.field!r}, {getattr(self.value, '__name__', 'lambda')})"
        return f"AddField({self.field!r}, {self.value!r})"
