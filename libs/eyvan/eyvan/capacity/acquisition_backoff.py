# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pool-level view of failed capacity-acquisition backoff streaks."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from eyvan.capacity.drivers.base import CapacityProviderFailureCode, backend_capabilities, provision_outcome
from eyvan.records import CapacityPoolRecord, CellRecord, WorkloadRecord, candidate_pool_templates
from eyvan.secrets import redact_secret_material

ACQUISITION_BACKOFF_SCHEDULING_REASON_PREFIX = "capacity acquisition is backing off"
ACQUISITION_BACKOFF_MEMORY_S = 3600.0
EXISTING_HARDWARE_MAX_BACKOFF_S = 300.0
_ERROR_LIMIT = 500


@dataclass(frozen=True, slots=True)
class PoolAcquisitionBackoff:
    """A pool's current run of failed capacity acquisitions."""

    pool_id: str
    failed_attempts: int
    last_failure_at: datetime
    next_attempt_at: datetime
    backoff_s: float
    last_error: str | None
    failure_code: CapacityProviderFailureCode | None
    last_failed_cell_id: str

    def active(self, now: datetime) -> bool:
        return self.next_attempt_at > now

    def recent(self, now: datetime, *, memory_s: float = ACQUISITION_BACKOFF_MEMORY_S) -> bool:
        return self.active(now) or (now - self.last_failure_at).total_seconds() <= memory_s


def _outcome_at(cell: CellRecord) -> datetime:
    moment = cell.availability.last_observed_at or cell.created_at
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def _streak_backoff_s(newest: CellRecord, failed_attempts: int) -> float:
    if failed_attempts < 2:
        return 0.0
    policy = newest.availability_policy
    outcome = provision_outcome(newest.provider_failure_code, newest.provider_phase)
    base = policy.backoff_base_s.get(outcome.value, policy.default_backoff_s)
    ceiling = float(policy.max_backoff_s)
    if backend_capabilities(newest.capacity_backend).existing_hardware:
        ceiling = min(ceiling, EXISTING_HARDWARE_MAX_BACKOFF_S)
    return float(min(ceiling, base * (2 ** min(failed_attempts - 2, 30))))


def pool_acquisition_backoffs(
    pools: tp.Iterable[CapacityPoolRecord], cells: tp.Iterable[CellRecord], now: datetime
) -> dict[str, PoolAcquisitionBackoff]:
    """Return every pool's current failed-acquisition streak, keyed by pool id."""

    pool_ids = {pool.id for pool in pools}
    delivered_at: dict[str, datetime] = {}
    failing: dict[str, list[tuple[datetime, str, CellRecord]]] = {}
    for cell in cells:
        pid = cell.pool_id
        if pid is None or pid not in pool_ids:
            continue
        belief = cell.availability
        moment = _outcome_at(cell)
        if belief.provision_latencies_s:
            if pid not in delivered_at or moment > delivered_at[pid]:
                delivered_at[pid] = moment
        elif belief.consecutive_failures > 0 and belief.last_observed_at is not None:
            failing.setdefault(pid, []).append((moment, cell.id, cell))

    backoffs: dict[str, PoolAcquisitionBackoff] = {}
    for pid, entries in failing.items():
        boundary = delivered_at.get(pid)
        ordered = [e for e in entries if boundary is None or e[0] > boundary]
        if not ordered:
            continue
        ordered.sort(key=lambda e: (e[0], e[1]), reverse=True)
        newest_at, _, newest = ordered[0]
        horizon = timedelta(seconds=newest.availability_policy.max_backoff_s + ACQUISITION_BACKOFF_MEMORY_S)
        if now - newest_at > horizon:
            continue
        streak = [newest]
        prev_at = newest_at
        for at, _, cell in ordered[1:]:
            if prev_at - at > horizon:
                break
            streak.append(cell)
            prev_at = at
        backoff_s = _streak_backoff_s(newest, len(streak))
        source = next((c for c in streak if c.unavailable_detail), None)
        error = (
            redact_secret_material(source.unavailable_detail)[:_ERROR_LIMIT]
            if source is not None and source.unavailable_detail
            else None
        )
        backoffs[pid] = PoolAcquisitionBackoff(
            pool_id=pid,
            failed_attempts=len(streak),
            last_failure_at=newest_at,
            next_attempt_at=newest_at + timedelta(seconds=backoff_s),
            backoff_s=backoff_s,
            last_error=error or None,
            failure_code=None if source is None else source.provider_failure_code,
            last_failed_cell_id=newest.id,
        )
    return backoffs


def workload_acquisition_backoff(
    workload: WorkloadRecord, backoffs: tp.Mapping[str, PoolAcquisitionBackoff], now: datetime
) -> PoolAcquisitionBackoff | None:
    """Return the streak explaining why all of this workload's pools keep failing."""

    pool_ids = tuple(candidate_pool_templates(workload.spec.required_labels))
    if not pool_ids:
        return None
    present = [
        s for pid in pool_ids if (s := backoffs.get(pid)) is not None and s.failed_attempts >= 2 and s.recent(now)
    ]
    if len(present) != len(pool_ids):
        return None
    return min(present, key=lambda s: (s.next_attempt_at, s.pool_id))


def acquisition_backoff_reason(backoff: PoolAcquisitionBackoff, now: datetime) -> str:
    """Return the operator-facing sentence for a pool whose acquisitions keep failing."""

    attempts = f"{backoff.failed_attempts} failed capacity request" + ("" if backoff.failed_attempts == 1 else "s")
    when = (
        f"next attempt after {backoff.next_attempt_at.astimezone(UTC):%Y-%m-%d %H:%M:%S} UTC"
        if backoff.active(now)
        else "retrying now"
    )
    cause = f": {backoff.last_error}" if backoff.last_error else ""
    return (
        f"{ACQUISITION_BACKOFF_SCHEDULING_REASON_PREFIX} in pool {backoff.pool_id} "
        f"after {attempts} in a row; {when}{cause}"
    )


def is_acquisition_backoff_reason(reason: str | None) -> bool:
    return reason is not None and reason.startswith(ACQUISITION_BACKOFF_SCHEDULING_REASON_PREFIX)


__all__ = (
    "ACQUISITION_BACKOFF_MEMORY_S",
    "ACQUISITION_BACKOFF_SCHEDULING_REASON_PREFIX",
    "EXISTING_HARDWARE_MAX_BACKOFF_S",
    "PoolAcquisitionBackoff",
    "acquisition_backoff_reason",
    "is_acquisition_backoff_reason",
    "pool_acquisition_backoffs",
    "workload_acquisition_backoff",
)
