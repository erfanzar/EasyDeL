# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Versioned pricing samples used for admission and budget reservation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation


def _money(value: Decimal | int | float | str) -> Decimal:
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError("price must be a finite decimal") from exc
    if not result.is_finite() or result < 0:
        raise ValueError("price must be finite and non-negative")
    return result


@dataclass(frozen=True, slots=True)
class PriceKey:
    """Lookup dimensions for one accelerator price."""

    provider: str
    accelerator_type: str
    capacity_class: str
    project: str | None = None
    region: str | None = None
    zone: str | None = None


@dataclass(frozen=True, slots=True)
class PriceSample:
    """Observed or configured hourly price for one allocation unit."""

    key: PriceKey
    hourly_unit_usd: Decimal
    source: str
    observed_at: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "hourly_unit_usd", _money(self.hourly_unit_usd))
        if self.observed_at.tzinfo is None:
            raise ValueError("price samples require a timezone-aware observed_at")


@dataclass(frozen=True, slots=True)
class CostProjection:
    """Admission-time cost and accelerator-hour reservation."""

    hourly_cost_usd: Decimal
    reserved_cost_usd: Decimal
    accelerator_hours: Decimal
    price_observed_at: datetime
    price_source: str


class PricingCatalog:
    """In-memory view of persisted samples with deterministic specificity."""

    def __init__(self, samples: tuple[PriceSample, ...] = ()):
        self._samples: dict[PriceKey, PriceSample] = {}
        for sample in samples:
            self.put(sample)

    def put(self, sample: PriceSample) -> None:
        current = self._samples.get(sample.key)
        if current is None or sample.observed_at >= current.observed_at:
            self._samples[sample.key] = sample

    def quote(self, key: PriceKey) -> PriceSample:
        candidates = [
            sample
            for ck, sample in self._samples.items()
            if ck.provider == key.provider
            and ck.accelerator_type == key.accelerator_type
            and ck.capacity_class == key.capacity_class
            and (ck.project is None or ck.project == key.project)
            and (ck.region is None or ck.region == key.region)
            and (ck.zone is None or ck.zone == key.zone)
        ]
        if not candidates:
            raise LookupError(
                f"no price for {key.provider}/{key.accelerator_type}/{key.capacity_class} in {key.project or '*'}"
            )
        return max(
            candidates,
            key=lambda s: (
                (s.key.project is not None) + (s.key.region is not None) + (s.key.zone is not None),
                s.observed_at,
                s.key.project or "",
                s.key.region or "",
                s.key.zone or "",
            ),
        )

    def project(self, key: PriceKey, *, accelerator_units: int, duration_seconds: int) -> CostProjection:
        if accelerator_units <= 0 or duration_seconds <= 0:
            raise ValueError("cost projection requires positive accelerator units and duration")
        sample = self.quote(key)
        hours = Decimal(accelerator_units) * Decimal(duration_seconds) / Decimal(3600)
        return CostProjection(
            hourly_cost_usd=sample.hourly_unit_usd * accelerator_units,
            reserved_cost_usd=sample.hourly_unit_usd * hours,
            accelerator_hours=hours,
            price_observed_at=sample.observed_at,
            price_source=sample.source,
        )


__all__ = ("CostProjection", "PriceKey", "PriceSample", "PricingCatalog")
