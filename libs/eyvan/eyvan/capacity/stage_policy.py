# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Cell-local asset staging budget and eviction policy declarations."""

from __future__ import annotations

from dataclasses import dataclass

from eyvan._internal.compat import StrEnum


class StageEvictionPolicy(StrEnum):
    """Which staged asset is evicted first when a cell is over budget."""

    LEAST_RECENTLY_USED = "least_recently_used"
    LARGEST_FIRST = "largest_first"


@dataclass(frozen=True, slots=True)
class CellStagePolicy:
    """Operator-declared bounds one fleet stages and evicts under."""

    budget_bytes: int
    max_stage_bytes: int
    eviction: StageEvictionPolicy
    max_attempts: int = 3

    def __post_init__(self) -> None:
        if not isinstance(self.eviction, StageEvictionPolicy):
            raise ValueError("a cell stage policy requires an explicit eviction policy")
        for name in ("budget_bytes", "max_stage_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"cell stage {name} must be a non-negative integer")
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int) or self.max_attempts < 1:
            raise ValueError("cell stage max_attempts must be a positive integer")
        if self.max_stage_bytes > self.budget_bytes:
            raise ValueError("cell stage max_stage_bytes must not exceed the per-cell budget")

    @property
    def enabled(self) -> bool:
        return self.budget_bytes > 0 and self.max_stage_bytes > 0


__all__ = ("CellStagePolicy", "StageEvictionPolicy")
