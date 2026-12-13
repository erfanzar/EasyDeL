# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Carbon intensity reporting contract (reporting-only; never imported by placement)."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite

from eyvan._internal.compat import StrEnum

DEFAULT_MAX_AGE_S = 3600.0
FUTURE_TOLERANCE_S = 60.0


class CarbonUnavailableReason(StrEnum):
    """Why no intensity is being reported."""

    NO_PROVIDER = "no_provider"
    REGION_UNKNOWN = "region_unknown"
    STALE = "stale"
    PROVIDER_ERROR = "provider_error"


@dataclass(frozen=True, slots=True)
class CarbonUnavailable:
    """No intensity for this region, and why."""

    reason: CarbonUnavailableReason
    detail: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.reason, CarbonUnavailableReason):
            raise ValueError("carbon unavailability requires a known reason code")


@dataclass(frozen=True, slots=True)
class CarbonIntensity:
    """One grid-intensity reading, with the provenance that makes it checkable."""

    region: str
    grams_co2e_per_kwh: float
    source: str
    observed_at: datetime

    def __post_init__(self) -> None:
        if not self.region:
            raise ValueError("a carbon reading requires a region")
        if not self.source:
            raise ValueError("a carbon reading requires a source; an unattributed number is not a reading")
        if self.grams_co2e_per_kwh < 0:
            raise ValueError("carbon intensity cannot be negative")
        if not isfinite(self.grams_co2e_per_kwh):
            raise ValueError("carbon intensity must be finite")
        if self.observed_at.tzinfo is None:
            raise ValueError("a carbon reading requires a timezone-aware observation time")

    def age_seconds(self, now: datetime) -> float:
        return (now - self.observed_at).total_seconds()


CarbonReading: tp.TypeAlias = "CarbonIntensity | CarbonUnavailable"


class CarbonSource(tp.Protocol):
    """Read the current grid intensity for one region."""

    def read(self, region: str) -> CarbonReading: ...


class NoCarbonSource:
    """The shipped default: nothing configured, and it says so."""

    def read(self, region: str) -> CarbonReading:
        del region
        return CarbonUnavailable(
            CarbonUnavailableReason.NO_PROVIDER,
            "no carbon intensity provider is configured for this control plane",
        )


def fresh_reading(
    reading: CarbonReading,
    *,
    now: datetime,
    max_age_s: float = DEFAULT_MAX_AGE_S,
) -> CarbonReading:
    """Return the reading, or ``CarbonUnavailable`` when stale or stamped in the future."""

    if isinstance(reading, CarbonUnavailable):
        return reading
    if max_age_s <= 0:
        raise ValueError("carbon freshness window must be positive")
    if not isfinite(max_age_s):
        raise ValueError("carbon freshness window must be finite")
    age = reading.age_seconds(now)
    if age < -FUTURE_TOLERANCE_S:
        return CarbonUnavailable(
            CarbonUnavailableReason.STALE,
            f"carbon reading for {reading.region!r} is timestamped {-age:.0f}s in the future",
        )
    if age > max_age_s:
        return CarbonUnavailable(
            CarbonUnavailableReason.STALE,
            f"carbon reading for {reading.region!r} is {timedelta(seconds=int(age))} old "
            f"(window is {timedelta(seconds=int(max_age_s))})",
        )
    return reading


__all__ = (
    "DEFAULT_MAX_AGE_S",
    "FUTURE_TOLERANCE_S",
    "CarbonIntensity",
    "CarbonReading",
    "CarbonSource",
    "CarbonUnavailable",
    "CarbonUnavailableReason",
    "NoCarbonSource",
    "fresh_reading",
)
