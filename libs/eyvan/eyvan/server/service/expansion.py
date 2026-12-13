# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Admission control for fan-out: hard child ceilings and bounded release waves."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass

from eyvan.records import ExpansionMode
from eyvan.server.service.errors import InputError

_ChildT = tp.TypeVar("_ChildT")
DEFAULT_EXPANSION_CEILING = 1000
DEFAULT_EXPANSION_WAVE_SIZE = 0


class ExpansionRefused(InputError, ValueError):
    """Raised when an expansion exceeds its effective admission ceiling."""


@dataclass(frozen=True, slots=True)
class ExpansionLimits:
    """Operator-configured ceiling and wave bounds for fan-out expansions."""

    ceiling: int = DEFAULT_EXPANSION_CEILING
    wave_size: int = DEFAULT_EXPANSION_WAVE_SIZE

    def __post_init__(self) -> None:
        if self.ceiling < 1:
            raise ValueError("expansion ceiling must be positive")
        if self.wave_size < 0:
            raise ValueError("expansion wave size must not be negative; use 0 to disable waves")

    def effective_ceiling(self, requested_ceiling: int | None) -> int:
        if requested_ceiling is None:
            return self.ceiling
        if requested_ceiling < 1:
            raise ExpansionRefused("a request-scoped fan-out limit must be positive")
        return min(self.ceiling, requested_ceiling)


@dataclass(frozen=True, slots=True)
class AdmissionPlan:
    """Admitted ceiling and wave sizing for one expansion."""

    requested: int
    ceiling: int
    wave_size: int
    admitted_now: int
    mode: ExpansionMode

    @property
    def deferred(self) -> int:
        return self.requested - self.admitted_now

    def describe(self) -> str:
        if self.mode is ExpansionMode.IMMEDIATE:
            return f"admitted {self.requested} children immediately (ceiling {self.ceiling})"
        return (
            f"admitted {self.requested} children in waves of {self.wave_size}: "
            f"{self.admitted_now} competing now, {self.deferred} waiting (ceiling {self.ceiling})"
        )


def plan_expansion(
    requested: int,
    *,
    limits: ExpansionLimits,
    requested_ceiling: int | None = None,
    quota_headroom: int | None = None,
    subject: str = "expansion",
) -> AdmissionPlan:
    """Validate an expansion count and compute its immediate vs. wave admission plan."""

    if requested < 1:
        raise ExpansionRefused(f"a {subject} must create at least one child")
    ceiling = limits.effective_ceiling(requested_ceiling)
    if requested > ceiling:
        raise ExpansionRefused(
            f"{subject} of {requested} children exceeds the {ceiling}-child admission ceiling; "
            f"submit at most {ceiling} children per request, or ask an operator to raise "
            "EYVAN_MAX_EXPANSION_CHILDREN"
        )
    wave = wave_size_for(requested, limits=limits, quota_headroom=quota_headroom)
    if wave >= requested:
        return AdmissionPlan(requested, ceiling, requested, requested, ExpansionMode.IMMEDIATE)
    return AdmissionPlan(requested, ceiling, wave, wave, ExpansionMode.WAVES)


def wave_size_for(requested: int, *, limits: ExpansionLimits, quota_headroom: int | None = None) -> int:
    """Return the effective concurrency wave size for an expansion (at least 1)."""

    if limits.wave_size <= 0 and quota_headroom is None:
        return requested
    candidates = [requested]
    if limits.wave_size > 0:
        candidates.append(limits.wave_size)
    if quota_headroom is not None:
        candidates.append(max(int(quota_headroom), 1))
    return max(min(candidates), 1)


def wave_openings(wave_size: int | None, *, competing: int) -> int | None:
    """Return additional competing slots open under ``wave_size``, or ``None`` if unbounded."""

    return None if wave_size is None else max(wave_size - max(competing, 0), 0)


def bounded_release(
    ready: tp.Sequence[_ChildT],
    *,
    competing: int,
    wave_size: int | None,
) -> tuple[_ChildT, ...]:
    """Return the prefix of ``ready`` that fits within remaining wave openings."""

    openings = wave_openings(wave_size, competing=competing)
    return tuple(ready) if openings is None else tuple(ready[:openings])


def quota_headroom_children(
    limits: tp.Mapping[str, float],
    usage: tp.Mapping[str, float],
    per_child: tp.Mapping[str, float],
) -> int | None:
    """Return how many children fit in remaining quota across constrained dimensions."""

    if not limits:
        return None
    headroom: int | None = None
    for dim, limit in limits.items():
        need = float(per_child.get(dim, 0.0))
        if need <= 0.0:
            continue
        fits = int(max(float(limit) - float(usage.get(dim, 0.0)), 0.0) // need)
        headroom = fits if headroom is None else min(headroom, fits)
    return headroom


__all__ = (
    "DEFAULT_EXPANSION_CEILING",
    "DEFAULT_EXPANSION_WAVE_SIZE",
    "AdmissionPlan",
    "ExpansionLimits",
    "ExpansionMode",
    "ExpansionRefused",
    "bounded_release",
    "plan_expansion",
    "quota_headroom_children",
    "wave_openings",
    "wave_size_for",
)
