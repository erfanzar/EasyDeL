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

"""Declarative checkpoint-key rules mapping vendor tensor names onto EasyDeL parameter names."""

from __future__ import annotations

import re
import typing as tp
from dataclasses import dataclass, field

__all__ = ("KEEP", "KeyRuleSet", "Map", "Nested", "Rewrite")

KEEP: tp.Final[str] = "{0}"
_Rename = tp.Mapping[str, tp.Mapping[str, str]]


def _groups(match: re.Match, rename: _Rename) -> dict[str, str]:
    groups = match.groupdict(default="")
    for name, table in rename.items():
        groups[name] = table.get(groups[name], groups[name])
    return groups


@dataclass(frozen=True)
class Map:
    """Terminal rule: on full match of ``pattern``, return ``target`` formatted from match (``None`` = unowned)."""

    pattern: str
    target: str | None
    rename: _Rename = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "_compiled", re.compile(self.pattern))

    def apply(self, key: str) -> tuple[bool, str | None]:
        """Return ``(matched, result)``."""
        match = self._compiled.fullmatch(key)
        if match is None:
            return False, None
        if self.target is None:
            return True, None
        return True, self.target.format(match.group(0), **_groups(match, self.rename))


@dataclass(frozen=True)
class Rewrite:
    """Non-terminal rule: substitute ``pattern`` (search semantics) and continue evaluating rules."""

    pattern: str
    replacement: str
    count: int = 0

    def __post_init__(self):
        object.__setattr__(self, "_compiled", re.compile(self.pattern))

    def apply(self, key: str) -> str:
        """Return the rewritten key."""
        return self._compiled.sub(
            lambda m: self.replacement.format(m.group(0), **m.groupdict(default="")), key, count=self.count
        )


@dataclass(frozen=True)
class Nested:
    """Terminal rule delegating a derived ``inner_key`` through another :class:`KeyRuleSet`."""

    pattern: str
    rules: KeyRuleSet
    inner_key: str
    inner_result: str
    target: str

    def __post_init__(self):
        object.__setattr__(self, "_compiled", re.compile(self.pattern))

    def apply(self, key: str) -> tuple[bool, str | None]:
        """Return ``(matched, result)``."""
        match = self._compiled.fullmatch(key)
        if match is None:
            return False, None
        outer = match.groupdict(default="")
        inner = self.rules(self.inner_key.format(match.group(0), **outer))
        if inner is None:
            return True, None
        escaped = {name: re.escape(value) for name, value in outer.items()}
        inner_match = re.fullmatch(self.inner_result.format(re.escape(match.group(0)), **escaped), inner)
        if inner_match is None:
            return True, None
        return True, self.target.format(match.group(0), **{**outer, **inner_match.groupdict(default="")})


Rule = Map | Rewrite | Nested


class KeyRuleSet:
    """Ordered checkpoint-key rules mapping one raw key to an EasyDeL name or ``None`` (unowned)."""

    def __init__(self, rules: tp.Sequence[Rule], *, otherwise: str | KeyRuleSet | None = None, name: str = ""):
        for rule in rules:
            if not isinstance(rule, Map | Rewrite | Nested):
                raise TypeError(f"KeyRuleSet rules must be Map / Rewrite / Nested, got {type(rule).__name__}.")
        self.rules: tuple[Rule, ...] = tuple(rules)
        self.otherwise = otherwise
        self.name = name

    def normalize(self, key: str) -> str | None:
        """Map ``key`` to its EasyDeL parameter name, or ``None`` when unowned."""
        for rule in self.rules:
            if isinstance(rule, Rewrite):
                key = rule.apply(key)
                continue
            matched, result = rule.apply(key)
            if matched:
                return result
        if self.otherwise is None:
            return None
        return self.otherwise(key) if isinstance(self.otherwise, KeyRuleSet) else self.otherwise.format(key)

    __call__ = normalize

    def __repr__(self) -> str:
        return f"KeyRuleSet({self.name or '<anonymous>'}, {len(self.rules)} rules)"
