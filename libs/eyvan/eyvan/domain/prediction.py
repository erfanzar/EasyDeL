# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Default-off, budget-gated predictive pre-warming over repeating hourly demand."""

from __future__ import annotations

import math
import typing as tp
from dataclasses import dataclass

from eyvan.domain.costing import money

MINIMUM_OBSERVATIONS = 3
MINIMUM_AGREEMENT = 2 / 3


@dataclass(frozen=True, slots=True)
class PredictiveConfig:
    """Operator opt-in and hourly dollar budget for predictive pre-warming."""

    enabled: bool = False
    hourly_budget_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.hourly_budget_usd < 0:
            raise ValueError("a predictive budget cannot be negative")
        if not math.isfinite(self.hourly_budget_usd):
            raise ValueError("a predictive budget must be finite")


@dataclass(frozen=True, slots=True)
class DemandObservation:
    """One past hour, and whether this pool was wanted during it."""

    weekday: int
    hour: int
    wanted: bool


@dataclass(frozen=True, slots=True)
class Prediction:
    """What the predictor concluded, and why."""

    cells: int
    reason: str

    @property
    def acts(self) -> bool:
        return self.cells > 0


def predict_demand(
    observations: tp.Sequence[DemandObservation],
    *,
    weekday: int,
    hour: int,
    config: PredictiveConfig,
    cell_hourly_cost: float,
    max_cells: int,
) -> Prediction:
    """Decide how many cells to warm for one upcoming hour."""

    if not config.enabled:
        return Prediction(0, "predictive scale-up is disabled")
    matching = [obs for obs in observations if obs.weekday == weekday and obs.hour == hour]
    if len(matching) < MINIMUM_OBSERVATIONS:
        return Prediction(0, f"only {len(matching)} of {MINIMUM_OBSERVATIONS} observations of this hour")
    agreement = sum(1 for obs in matching if obs.wanted) / len(matching)
    if agreement < MINIMUM_AGREEMENT:
        return Prediction(0, f"demand appeared in {agreement:.0%} of observations, below {MINIMUM_AGREEMENT:.0%}")
    pattern = f"demand appeared in {agreement:.0%} of {len(matching)} observations of this hour"
    if config.hourly_budget_usd <= 0:
        return Prediction(0, f"{pattern}, unfunded")
    if cell_hourly_cost <= 0:
        return Prediction(0, "this pool has no hourly cost, so a budget cannot bound the prediction")
    if not math.isfinite(cell_hourly_cost):
        return Prediction(0, "this pool has no finite hourly cost, so a budget cannot bound the prediction")
    budget_num, budget_den = money(config.hourly_budget_usd).as_integer_ratio()
    cost_num, cost_den = money(cell_hourly_cost).as_integer_ratio()
    cells = min((budget_num * cost_den) // (budget_den * cost_num), max_cells)
    if cells <= 0:
        return Prediction(0, f"the budget affords no cell at {cell_hourly_cost}/h")
    return Prediction(cells, pattern)


__all__ = (
    "MINIMUM_AGREEMENT",
    "MINIMUM_OBSERVATIONS",
    "DemandObservation",
    "Prediction",
    "PredictiveConfig",
    "predict_demand",
)
