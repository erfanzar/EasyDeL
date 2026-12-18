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

"""Map transforms for row-level and field-level functions."""

from __future__ import annotations

import dataclasses
import typing as tp
from dataclasses import dataclass

from .base import Example, Transform


@dataclass(eq=False)
class MapTransform(Transform):
    """Apply ``fn(example)`` to every row."""

    fn: tp.Callable[[Example], Example]

    def __call__(self, example: Example) -> Example:
        return self.fn(example)

    def __repr__(self) -> str:
        return f"MapTransform({getattr(self.fn, '__name__', 'lambda')})"


@dataclass(frozen=True)
class MapField(Transform):
    """Apply ``fn`` to ``example[field]`` and write the result to ``output_field`` (or ``field``)."""

    field: str
    fn: tp.Callable[[tp.Any], tp.Any]
    output_field: str | None = dataclasses.field(default=None, compare=False)
    _target: str = dataclasses.field(init=False, repr=False, compare=True)

    def __post_init__(self):
        object.__setattr__(self, "_target", self.output_field or self.field)

    def __call__(self, example: Example) -> Example:
        if self.field not in example:
            return example
        result = example.copy()
        result[self._target] = self.fn(example[self.field])
        return result

    def __repr__(self) -> str:
        fn_name = getattr(self.fn, "__name__", "lambda")
        if self._target != self.field:
            return f"MapField({self.field!r} -> {self._target!r}, {fn_name})"
        return f"MapField({self.field!r}, {fn_name})"
