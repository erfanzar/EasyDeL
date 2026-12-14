# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pure arithmetic over lease documents for workload spend and accelerator hours."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass
from decimal import Decimal

from eyvan.domain import costing

_ACCELERATOR_DIMENSIONS: tuple[str, ...] = ("tpu", "gpu")


@dataclass(frozen=True, slots=True)
class RunSpend:
    """What one workload's capacity cost, and what it used."""

    accelerator_hours: dict[str, float]
    settled: float
    priced: bool
    reserved: float
    leases: int

    @property
    def dimension(self) -> str | None:
        """Return the accelerator dimension this run used, if exactly one."""

        used = [name for name in _ACCELERATOR_DIMENSIONS if self.accelerator_hours.get(name)]
        return used[0] if len(used) == 1 else None

    @property
    def hours(self) -> float:
        """Return the accelerator-hours of this run's single dimension."""

        dimension = self.dimension
        return float(self.accelerator_hours.get(dimension, 0.0)) if dimension else 0.0


def spend_of(leases: tp.Sequence[tp.Mapping[str, object]], *, priced_cells: tp.Container[str] | None = None) -> RunSpend:
    """Total what a workload's leases used and were charged."""

    zero = Decimal(0)
    hours: dict[str, Decimal] = {}
    settled = zero
    reserved = zero
    priced = bool(leases) and priced_cells is not None
    for lease in leases:
        measured = lease.get("accelerator_hours_settled")
        if isinstance(measured, dict):
            for dimension, value in measured.items():
                if isinstance(value, int | float) and not isinstance(value, bool):
                    hours[str(dimension)] = hours.get(str(dimension), zero) + costing.money(value)
        has_settled = lease.get("settled_at") is not None
        if isinstance(sv := lease.get("settled_cost"), int | float) and not isinstance(sv, bool):
            settled += costing.money(sv)
        if not has_settled and isinstance(rv := lease.get("reserved_cost"), int | float) and not isinstance(rv, bool):
            reserved += costing.money(rv)
        cell_id = lease.get("cell_id")
        if priced_cells is not None and (not isinstance(cell_id, str) or cell_id not in priced_cells):
            priced = False
    return RunSpend(
        accelerator_hours={name: float(value) for name, value in hours.items()},
        settled=float(settled),
        priced=priced,
        reserved=float(reserved),
        leases=len(leases),
    )


__all__ = ("RunSpend", "spend_of")
