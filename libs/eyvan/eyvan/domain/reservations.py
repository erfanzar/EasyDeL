# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pure, half-open whole-cell reservations. Persistence and locking belong to the caller."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

from .models import CapacityCell, CapacityClass, PlacementMode, WorkloadSpec
from .scheduler import Scheduler


class ReservationStatus(StrEnum):
    BOOKED = "booked"
    PREPARING = "preparing"
    READY = "ready"
    ACTIVE = "active"
    CANCELLED = "cancelled"
    NO_SHOW = "no_show"
    EXPIRED = "expired"


_RELEASED = frozenset({ReservationStatus.CANCELLED, ReservationStatus.NO_SHOW, ReservationStatus.EXPIRED})


def _utc(value: datetime) -> None:
    if value.utcoffset() != timedelta(0):
        raise ValueError("reservation timestamps must be UTC-aware")


def _integer(name: str, value: int, *, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _cell_ids(values: Iterable[str]) -> tuple[str, ...]:
    if isinstance(values, str):
        raise ValueError("cell_ids must identify concrete cells")
    ids = tuple(values)
    if not ids or any(not isinstance(cid, str) or not cid.strip() for cid in ids):
        raise ValueError("cell_ids must identify concrete cells")
    if len(set(ids)) != len(ids):
        raise ValueError("cell_ids must be distinct")
    return ids


@dataclass(frozen=True, slots=True)
class ReservationWindow:
    """One principal's claim on a fixed gang in a single pool.

    ``deadline`` is the exclusive latest launch time; grace runs from the
    scheduled start. The earlier cutoff wins. ``ACTIVE`` requires a durable
    admission, never just the passage of time. A cold hold is best-effort,
    not provider-backed supply.
    """

    reservation_id: str
    owner: str
    workload_id: str
    pool_id: str
    cell_ids: tuple[str, ...]
    starts_at: datetime
    ends_at: datetime
    deadline: datetime
    grace_seconds: int
    cold_start_seconds: int = 0
    best_effort: bool = False
    status: ReservationStatus = ReservationStatus.BOOKED
    revision: int = 1

    def __post_init__(self) -> None:
        for name, value in (
            ("reservation_id", self.reservation_id),
            ("owner", self.owner),
            ("workload_id", self.workload_id),
            ("pool_id", self.pool_id),
        ):
            if not value.strip():
                raise ValueError(f"{name} must not be blank")
        object.__setattr__(self, "cell_ids", _cell_ids(self.cell_ids))
        object.__setattr__(self, "status", ReservationStatus(self.status))
        for timestamp in (self.starts_at, self.ends_at, self.deadline):
            _utc(timestamp)
        if self.ends_at <= self.starts_at:
            raise ValueError("ends_at must follow starts_at")
        if not self.starts_at < self.deadline <= self.ends_at:
            raise ValueError("deadline must be after starts_at and no later than ends_at")
        _integer("grace_seconds", self.grace_seconds, minimum=1)
        _integer("cold_start_seconds", self.cold_start_seconds)
        _integer("revision", self.revision, minimum=1)
        since_min = self.starts_at.replace(tzinfo=None) - datetime.min
        if self.cold_start_seconds > since_min // timedelta(seconds=1):
            raise ValueError("cold_start_seconds puts the hold before the earliest timestamp")
        if not isinstance(self.best_effort, bool) or (self.cold_start_seconds and not self.best_effort):
            raise ValueError("cold supply requires explicit best_effort=True")

    @property
    def units(self) -> int:
        return len(self.cell_ids)

    @property
    def hold_from(self) -> datetime:
        """Lose access to these cells for backfill at this instant, not at launch."""
        return self.starts_at - timedelta(seconds=self.cold_start_seconds)

    def status_at(self, now: datetime) -> ReservationStatus:
        """Replay from the persisted status and clock, even after missing every timer."""
        _utc(now)
        if self.status in _RELEASED:
            return self.status
        if self.status is ReservationStatus.ACTIVE:
            return ReservationStatus.EXPIRED if now >= self.ends_at else self.status
        if now < self.hold_from:
            return ReservationStatus.BOOKED
        if now < self.starts_at:
            return ReservationStatus.PREPARING
        if now >= self.deadline or (now - self.starts_at) // timedelta(seconds=1) >= self.grace_seconds:
            return ReservationStatus.NO_SHOW
        return ReservationStatus.READY


def check_booking(
    window: ReservationWindow,
    existing: Iterable[ReservationWindow],
    *,
    workload: WorkloadSpec,
    cells: Iterable[CapacityCell],
    now: datetime,
) -> None:
    """Validate under the service's pool lock, against one pool/template snapshot.

    The caller verifies queued state, pool membership and lack of unbounded
    incumbent leases. Supply enabled cells (or projected cells for a cold
    best-effort booking); never substitute a different cell for a missing ID.
    """
    _utc(now)
    if window.status is not ReservationStatus.BOOKED or now > window.hold_from:
        raise ValueError("new bookings must be booked with sufficient lead time")
    if window.workload_id != workload.workload_id or window.owner != workload.identity.principal_id:
        raise ValueError("reservation owner and workload must match the queued job")
    if workload.placement is not PlacementMode.ATOMIC or workload.tpu_chip_count is not None:
        raise ValueError("reservations require atomic whole-cell placement")
    if window.units != workload.cell_group_count:
        raise ValueError("reserve every cell in the workload's group exactly once")

    selected = set(window.cell_ids)
    missing = selected.copy()
    requested = workload.allocation_resources
    for cell in cells:
        if cell.cell_id not in selected:
            continue
        if cell.cell_id not in missing:
            raise ValueError(f"ambiguous cell {cell.cell_id!r}")
        missing.remove(cell.cell_id)
        if not cell.exclusive_workloads or cell.chip_sharing:
            raise ValueError(f"cell {cell.cell_id!r} is not exclusive")
        if failure := Scheduler._static_cell_failure(workload, requested, cell):
            raise ValueError(f"cell {cell.cell_id!r}: {failure.message}")
        if cell.capacity_class in (CapacityClass.SPOT, CapacityClass.FLEX_START) and not window.best_effort:
            raise ValueError("interruptible supply requires best_effort=True")
        if window.cold_start_seconds and window.cold_start_seconds < cell.startup_latency_seconds:
            raise ValueError(f"cold lead time below startup latency of cell {cell.cell_id!r}")
    if missing:
        raise ValueError(f"missing reserved cells: {sorted(missing)}")

    for other in existing:
        if other.pool_id != window.pool_id:
            raise ValueError("expected a single pool snapshot")
        if other.reservation_id == window.reservation_id:
            raise ValueError("reservation_id already exists")
        if other.status_at(now) in _RELEASED:
            continue
        if other.workload_id == window.workload_id:
            raise ValueError("workload already has a reservation")
        overlaps = window.hold_from < other.ends_at and other.hold_from < window.ends_at
        if overlaps and not selected.isdisjoint(other.cell_ids):
            raise ValueError(f"cell overlap with reservation {other.reservation_id!r}")


def backfill_fits(
    now: datetime,
    hold_from: datetime,
    *,
    cleanup_seconds: int,
    runtime_limit_seconds: int | None = None,
    reclaim_seconds: int | None = None,
    cold_start_seconds: int = 0,
) -> bool:
    """Can a whole backfill gang release all cells by the earliest conflicting hold?

    Pass only enforced runtime limits or a proven worst-case bound from
    launch to forced stop, not duration estimates or a checkpoint request.
    Both paths pay the backfill job's startup and cleanup costs.
    """
    _utc(now)
    _utc(hold_from)
    _integer("cleanup_seconds", cleanup_seconds, minimum=1)
    _integer("cold_start_seconds", cold_start_seconds)
    bounds = []
    for name, bound in (("runtime_limit_seconds", runtime_limit_seconds), ("reclaim_seconds", reclaim_seconds)):
        if bound is not None:
            _integer(name, bound, minimum=1)
            bounds.append(bound)
    available = (hold_from - now) // timedelta(seconds=1)
    return bool(bounds) and cold_start_seconds + min(bounds) + cleanup_seconds <= available
