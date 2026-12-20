# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""One snapshot of whole-cell claims, shared by planning and final lease validation."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime

from eyvan import records as rec
from eyvan.domain.models import CapacityCell, PlacementMode, WorkloadSpec
from eyvan.domain.reservations import ReservationStatus as Status
from eyvan.domain.reservations import backfill_fits
from eyvan.domain.scheduler import Scheduler
from eyvan.server.service.errors import ConflictError


@dataclass(frozen=True, slots=True)
class EnforcedRelease:
    """Trusted executor evidence, including dispatch lag; never derived from a workload estimate."""

    startup_seconds: int
    cleanup_seconds: int
    runtime_limit_seconds: int | None = None
    reclaim_seconds: int | None = None


ReleaseProof = Callable[[rec.WorkloadRecord, rec.CellRecord], EnforcedRelease | None]
_LIVE = frozenset({Status.BOOKED, Status.PREPARING, Status.READY, Status.ACTIVE})


def holds_cell(record: rec.CellReservationRecord, now: datetime) -> bool:
    return record.to_window().status_at(now) in _LIVE


def matches_template(cell: rec.CellRecord, reservation: rec.CellReservationRecord) -> bool:
    return (
        cell.pool_id == reservation.pool_id
        and cell.labels.get(rec.POOL_LABEL) == reservation.pool_id
        and cell.labels.get(rec.POOL_TEMPLATE_LABEL) == reservation.template_fingerprint
        and cell.executor in {"native-local", "eyvan-native"}
        and not cell.chip_sharing
    )


class ReservationCalendar:
    """Fail closed when a dependency disappears. A no-show releases the cells, not a late launch."""

    def __init__(
        self,
        rows: Iterable[rec.CellReservationRecord],
        pools: Iterable[rec.CapacityPoolRecord],
        now: datetime,
        proof: ReleaseProof | None,
    ) -> None:
        self.now = now
        self.proof = proof
        self._pools = {p.id: p for p in pools if p.enabled and p.max_cells > 0 and not p.chip_sharing}
        self._claims: dict[tuple[str, int], rec.CellReservationRecord] = {}
        self.held: dict[str, rec.CellReservationRecord] = {}
        # Each row is a separate booking, not a lifecycle event for another booking.
        for row in rows:
            status = row.to_window().status_at(now)
            key = (row.workload_id, row.generation)
            if status in {Status.CANCELLED, Status.EXPIRED}:
                continue
            self._claims[key] = row
            if status in _LIVE:
                for cid in row.cell_ids:
                    current = self.held.get(cid)
                    if current is None or row.to_window().hold_from < current.to_window().hold_from:
                        self.held[cid] = row

    def claim(self, job: rec.WorkloadRecord) -> rec.CellReservationRecord | None:
        return self._claims.get((job.id, job.generation))

    def _owner_ready(self, job: rec.WorkloadRecord, cell: rec.CellRecord, claim: rec.CellReservationRecord) -> bool:
        pool = self._pools.get(claim.pool_id)
        return (
            self.held.get(cell.id) == claim
            and claim.to_window().status_at(self.now) is Status.READY
            and (claim.org_id, claim.project_id, claim.owner) == (job.org_id, job.project_id, job.created_by)
            and pool is not None
            and pool.owner_org_id in (None, job.org_id)
            and pool.template_fingerprint == claim.template_fingerprint
            and matches_template(cell, claim)
            and cell.state is rec.CellState.READY
        )

    def _backfill(self, job: rec.WorkloadRecord, cells: Sequence[rec.CellRecord]) -> bool:
        held = [(cell, self.held[cell.id]) for cell in cells if cell.id in self.held]
        if not held:
            return True
        # A proof for one workload cannot bound a coordinated launch or a different elastic packing.
        if self.proof is None or job.coordination_kind is not None or job.spec.placement is PlacementMode.ELASTIC:
            return False
        hold_from = min(row.to_window().hold_from for _, row in held)
        if self.now >= hold_from or any(not matches_template(cell, row) for cell, row in held):
            return False
        bounds = []
        for cell in cells:
            if (bound := self.proof(job, cell)) is None:
                return False
            bounds.append(bound)
        # Gang barriers couple the slowest startup and cleanup, even on unreserved siblings.
        startup = max(bound.startup_seconds for bound in bounds)
        cleanup = max(bound.cleanup_seconds for bound in bounds)
        return all(
            backfill_fits(
                self.now,
                hold_from,
                cold_start_seconds=startup,
                cleanup_seconds=cleanup,
                runtime_limit_seconds=bound.runtime_limit_seconds,
                reclaim_seconds=bound.reclaim_seconds,
            )
            for bound in bounds
        )

    def require(self, job: rec.WorkloadRecord, cells: Sequence[rec.CellRecord]) -> rec.CellReservationRecord | None:
        claim = self.claim(job)
        if claim is not None and set(claim.cell_ids) != {cell.id for cell in cells}:
            raise ConflictError("Workload requires its entire reserved cell group")
        if claim is None:
            if not self._backfill(job, cells):
                raise ConflictError("Backfill cannot guarantee release of every cell before the reservation")
        elif not all(self._owner_ready(job, cell, claim) for cell in cells):
            raise ConflictError("Reservation window or cell eligibility changed; refresh the queue calendar")
        return claim

    def constrain(
        self,
        jobs: list[WorkloadSpec],
        cells: list[CapacityCell],
        records: dict[str, rec.WorkloadRecord],
        fleet: list[rec.CellRecord],
    ) -> tuple[list[WorkloadSpec], list[CapacityCell]]:
        """Use the existing static label predicate on both backends, without mutating submitted labels."""
        if not self.held and not self._claims:
            return jobs, cells
        # Never overwrite a tenant label, even if a cell or workload used our preferred name.
        key = "eyvan_calendar"
        used = {k for c in cells for k, _ in c.labels}
        for w in jobs:
            used.update(
                k for k, _ in (*w.required_labels, *w.preferred_labels, *w.allowed_label_values, *w.denied_label_values)
            )
            used.update(k for combo in w.allowed_label_combinations for k, _ in combo)
        while key in used:
            key += "_"
        held = [c for c in fleet if c.id in self.held]
        projected = [
            replace(c, labels=(*c.labels, (key, f"held:{c.cell_id}" if c.cell_id in self.held else "free")))
            for c in cells
        ]
        entries = []
        for job in jobs:
            record = records[job.workload_id]
            claim = self.claim(record)
            choices = [] if claim else ["free"]
            if claim is not None:
                choices.extend(f"held:{c.id}" for c in held if self._owner_ready(record, c, claim))
            elif self.proof is not None and held:
                if job.cell_group_count == 1:
                    choices.extend(f"held:{c.id}" for c in held if self._backfill(record, [c]))
                else:
                    # The backend picks the final subset. Prove a conservative envelope for all
                    # compatible siblings here; admission checks the actual members again.
                    compatible = [
                        c
                        for c, core in zip(fleet, cells, strict=True)
                        if Scheduler._static_cell_failure(job, job.allocation_resources, core) is None
                    ]
                    if self._backfill(record, compatible):
                        choices.extend(f"held:{c.id}" for c in compatible if c.id in self.held)
            # No cell has the 'waiting' label. Keep the entry to get the usual infeasibility evidence.
            constraint = (key, tuple(choices) or ("waiting",))
            entries.append(
                replace(
                    job,
                    allowed_label_values=(*job.allowed_label_values, constraint),
                    may_preempt=job.may_preempt and claim is None,
                )
            )
        return entries, projected
