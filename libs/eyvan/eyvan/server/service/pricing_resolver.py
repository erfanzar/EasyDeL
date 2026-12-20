# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Resolve accelerator prices from durable fleet pools and audit cell price drift."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass
from decimal import Decimal

from eyvan.domain.pricing import PriceKey, PriceSample, PricingCatalog
from eyvan.records import CapacityPoolRecord, CellRecord, ResourceLimits, utcnow

ACCELERATOR_DIMENSIONS: tuple[str, ...] = ("tpu", "gpu")


@dataclass(frozen=True, slots=True)
class PriceDrift:
    """Disagreement between a record's unit price and its pool catalog quote."""

    accelerator_type: str
    capacity_class: str
    region: str
    zone: str | None
    expected_hourly_unit: Decimal
    expected_source: str
    observed_hourly_unit: Decimal
    record_kind: tp.Literal["cell", "pool"]
    record_id: str

    @property
    def relative_delta(self) -> Decimal:
        if self.expected_hourly_unit == 0:
            return Decimal(0)
        return (self.observed_hourly_unit - self.expected_hourly_unit) / self.expected_hourly_unit


def accelerator_unit_price(
    unit_prices: tp.Mapping[str, float], *, capacity: ResourceLimits | None = None
) -> tuple[str, Decimal] | None:
    """When capacity is known, only count a rate for hardware the cell actually supplies."""

    for dim in ACCELERATOR_DIMENSIONS:
        if capacity is not None and not getattr(capacity, dim):
            continue
        if (price := unit_prices.get(dim)) is not None:
            return dim, Decimal(str(price))
    return None


def has_capacity_price(cell: CellRecord) -> bool:
    """CPU rates cover CPU-only supply, never a missing accelerator rate."""
    capacity = cell.capacity
    if capacity.tpu or capacity.gpu:
        return (not capacity.tpu or cell.unit_prices.get("tpu", 0) > 0) and (
            not capacity.gpu or cell.unit_prices.get("gpu", 0) > 0
        )
    return capacity.cpu > 0 and cell.unit_prices.get("cpu", 0) > 0


def _price_key(record: CapacityPoolRecord | CellRecord) -> PriceKey:
    assert record.accelerator_type is not None
    return PriceKey(
        provider=record.provider,
        accelerator_type=record.accelerator_type,
        capacity_class=str(record.capacity_class),
        region=record.region,
        zone=record.zone,
    )


def catalog_from_pools(pools: tp.Sequence[CapacityPoolRecord]) -> PricingCatalog:
    """Build a specificity-ranked pricing catalog from declared capacity pools."""

    catalog = PricingCatalog()
    observed_at = utcnow()
    for pool in pools:
        priced = accelerator_unit_price(pool.unit_prices, capacity=pool.capacity)
        if priced is None or not pool.accelerator_type:
            continue
        catalog.put(
            PriceSample(
                key=_price_key(pool), hourly_unit_usd=priced[1], source=f"pool:{pool.id}", observed_at=observed_at
            )
        )
    return catalog


def audit_price_drift(
    *,
    pools: tp.Sequence[CapacityPoolRecord],
    cells: tp.Sequence[CellRecord],
) -> tuple[PriceDrift, ...]:
    """Return sorted drift findings for cells whose price disagrees with their pool quote."""

    catalog = catalog_from_pools(pools)
    findings: list[PriceDrift] = []
    for cell in cells:
        priced = accelerator_unit_price(cell.unit_prices, capacity=cell.capacity)
        if priced is None or not cell.accelerator_type:
            continue
        try:
            quote = catalog.quote(_price_key(cell))
        except LookupError:
            continue
        if quote.hourly_unit_usd != priced[1]:
            findings.append(
                PriceDrift(
                    accelerator_type=cell.accelerator_type,
                    capacity_class=str(cell.capacity_class),
                    region=cell.region,
                    zone=cell.zone,
                    expected_hourly_unit=quote.hourly_unit_usd,
                    expected_source=quote.source,
                    observed_hourly_unit=priced[1],
                    record_kind="cell",
                    record_id=cell.id,
                )
            )
    findings.sort(key=lambda f: (f.accelerator_type, f.record_id))
    return tuple(findings)


__all__ = (
    "ACCELERATOR_DIMENSIONS",
    "PriceDrift",
    "accelerator_unit_price",
    "audit_price_drift",
    "catalog_from_pools",
)
