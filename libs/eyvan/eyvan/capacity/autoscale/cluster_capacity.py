# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Observed cluster free capacity as a default-off autoscale plan input."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass
from datetime import datetime, timedelta

from eyvan._internal.compat import UTC
from eyvan.capacity.providers.kubernetes.kueue import (
    ClusterCapacityExplanation,
    ClusterCapacityReading,
    ClusterCapacityState,
    explain_cluster_capacity,
)

DEFAULT_MAX_OBSERVATION_AGE_S = 60.0
MAX_OBSERVATION_SKEW_S = 5.0


@dataclass(frozen=True, slots=True)
class ClusterCapacityPolicy:
    """Operator control over whether observed cluster capacity plans at all."""

    enabled: bool = False
    max_observation_age_s: float = DEFAULT_MAX_OBSERVATION_AGE_S

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be a boolean")
        if (
            isinstance(self.max_observation_age_s, bool)
            or not isinstance(self.max_observation_age_s, (int, float))
            or not 0 < float(self.max_observation_age_s) <= 3600
        ):
            raise ValueError("max_observation_age_s must be greater than 0 and at most 3600")
        object.__setattr__(self, "max_observation_age_s", float(self.max_observation_age_s))


@dataclass(frozen=True, slots=True)
class ClusterCapacityAdvice:
    """What an observed cluster allows, and whether it was allowed to say so."""

    requested_cells: int
    allowed_cells: int
    state: ClusterCapacityState
    applied: bool
    reason: str
    explanation: ClusterCapacityExplanation | None = None

    @property
    def withheld_cells(self) -> int:
        """Return how many requested cells the observed cluster cannot take."""
        return max(self.requested_cells - self.allowed_cells, 0)


def _unchanged(
    requested: int, reason: str, *, explanation: ClusterCapacityExplanation | None = None
) -> ClusterCapacityAdvice:
    return ClusterCapacityAdvice(requested, requested, ClusterCapacityState.UNKNOWN, False, reason, explanation)


def observation_age(reading: ClusterCapacityReading, now: datetime | None = None) -> timedelta:
    """Return how old one cluster capacity reading is at ``now``."""
    moment = now or datetime.now(UTC)
    if not isinstance(moment, datetime) or moment.tzinfo is None:
        raise ValueError("now must be a timezone-aware datetime")
    return moment.astimezone(UTC) - reading.observed_at


def advise_launch(
    requested_cells: int,
    reading: ClusterCapacityReading | None,
    request: tp.Mapping[str, str | int | float] | None = None,
    *,
    policy: ClusterCapacityPolicy | None = None,
    now: datetime | None = None,
) -> ClusterCapacityAdvice:
    """Return how many cells the observed cluster is proven to admit."""
    if isinstance(requested_cells, bool) or not isinstance(requested_cells, int) or requested_cells < 0:
        raise ValueError("requested_cells must be a non-negative integer")
    active = policy or ClusterCapacityPolicy()
    if not active.enabled:
        return _unchanged(requested_cells, "cluster capacity is not enabled as a plan input")
    if reading is None:
        return _unchanged(requested_cells, "no cluster capacity reading was taken")
    age = observation_age(reading, now).total_seconds()
    if age > active.max_observation_age_s:
        return _unchanged(
            requested_cells,
            f"the cluster capacity reading is {age:.0f}s old, past the {active.max_observation_age_s:.0f}s bound",
        )
    if age < -MAX_OBSERVATION_SKEW_S:
        return _unchanged(requested_cells, "the cluster capacity reading is stamped in the future")
    explanation = explain_cluster_capacity(reading, dict(request or {}))
    fit = explanation.fit
    if fit.state is not ClusterCapacityState.OBSERVED or fit.admits is None:
        return _unchanged(
            requested_cells,
            f"cluster free capacity is unknown: {fit.reason or 'nothing was established'}",
            explanation=explanation,
        )
    if not fit.exact:
        return _unchanged(
            requested_cells,
            f"cluster free capacity for {fit.limiting_resource or 'the request'} is a lower bound, "
            "which cannot prove a shortage",
            explanation=explanation,
        )
    allowed = min(requested_cells, fit.admits)
    cq = reading.queue.cluster_queue
    reason = (
        f"ClusterQueue {cq!r} admits {fit.admits} cell(s) of this shape"
        if allowed < requested_cells
        else f"ClusterQueue {cq!r} has room for all {requested_cells} cell(s)"
    )
    return ClusterCapacityAdvice(requested_cells, allowed, ClusterCapacityState.OBSERVED, True, reason, explanation)


__all__ = (
    "DEFAULT_MAX_OBSERVATION_AGE_S",
    "MAX_OBSERVATION_SKEW_S",
    "ClusterCapacityAdvice",
    "ClusterCapacityPolicy",
    "advise_launch",
    "observation_age",
)
