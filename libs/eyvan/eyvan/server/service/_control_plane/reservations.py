# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Review, book and release existing whole cells. A window does not grant workload admission."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import NotRequired, TypedDict, Unpack

from eyvan import records as rec
from eyvan.domain.reservations import ReservationStatus as Status
from eyvan.domain.reservations import check_booking
from eyvan.server.service._control_plane import shared as s
from eyvan.server.service.deployment_review import live_principal
from eyvan.server.service.reservation_calendar import ReservationCalendar, holds_cell, matches_template
from eyvan.server.service.scheduling import to_core_cell, to_core_workload

_SEALED = frozenset({Status.EXPIRED, Status.NO_SHOW, Status.CANCELLED})


class Booking(TypedDict):
    org_id: str
    project_id: str
    workload_id: str
    expected_generation: int
    pool_id: str
    cell_ids: tuple[str, ...]
    starts_at: datetime
    ends_at: datetime
    deadline: datetime
    grace_seconds: int
    cold_start_seconds: NotRequired[int]
    best_effort: NotRequired[bool]
    reason: str


def _summary(row: rec.CellReservationRecord, now: datetime) -> s.JsonObject:
    window = row.to_window()
    return {
        **row.model_dump(mode="json", exclude={"id", "reason", "created_by"}),
        "reservation_id": row.id,
        "status": window.status_at(now).value,
        "hold_from": window.hold_from.isoformat(),
        "units": window.units,
        "supply": "best_effort" if row.best_effort else "local_hold",
    }


def _proposal(request: Booking, subject: str, owner: str, template: str, now: datetime) -> rec.CellReservationRecord:
    if not request["reason"].strip() or not 1 <= len(request["cell_ids"]) <= 64:
        raise s.InputError("A reason and 1 to 64 distinct cell IDs are required")
    try:
        return rec.CellReservationRecord(
            id="preview",
            org_id=request["org_id"],
            project_id=request["project_id"],
            created_by=subject,
            owner=owner,
            workload_id=request["workload_id"],
            generation=request["expected_generation"],
            pool_id=request["pool_id"],
            template_fingerprint=template,
            cell_ids=tuple(sorted(request["cell_ids"])),
            starts_at=request["starts_at"],
            ends_at=request["ends_at"],
            deadline=request["deadline"],
            grace_seconds=request["grace_seconds"],
            cold_start_seconds=request.get("cold_start_seconds", 0),
            best_effort=request.get("best_effort", False),
            reason=request["reason"],
            created_at=now,
            updated_at=now,
        )
    except ValueError as exc:
        raise s.InputError("Invalid reservation identifiers, UTC window, deadline or grace") from exc


class ReservationsMixin:
    """Use the same workload, cell and admission fences as lease creation."""

    def _reservation_admin(self, principal: rec.Principal, expected_subject: str) -> None:
        if not self.governance_enabled or principal.subject in {"eyvan-bootstrap", ""}:
            raise s.AuthorizationError("Reservations require a human team identity")
        if principal.subject != expected_subject:
            raise s.AuthorizationError("Reservation actor changed; refresh the review")
        self._auth(principal, s.Permission.MANAGE_FLEET)

    async def queue_calendar(
        self, principal: rec.Principal, *, org_id: str, project_id: str, offset: int = 0, limit: int = 25
    ) -> s.JsonObject:
        self._auth(principal, s.Permission.READ, org_id, project_id)
        if type(offset) is not int or type(limit) is not int or offset < 0 or not 1 <= limit <= 100:
            raise s.InputError("Calendar requires a nonnegative offset and a limit of 1 to 100")
        async with self._read_session() as tx:
            rows = [
                row for row in await tx.list_cell_reservations() if (row.org_id, row.project_id) == (org_id, project_id)
            ]
        now = s.utcnow()
        items = []
        size = 0
        for row in rows[offset : offset + limit]:
            item = _summary(row, now)
            size += len(s.json.dumps(item))
            if items and size > 14_000:
                break
            items.append(item)
        end = offset + len(items)
        return {
            "enabled": self.reservations_enabled and self.governance_enabled,
            "items": items,
            "next_offset": end if end < len(rows) else None,
            "as_of": now.isoformat(),
        }

    async def preview_reservation(self, principal: rec.Principal, **request: Unpack[Booking]) -> s.JsonObject:
        self._reservation_admin(principal, principal.subject)
        async with self._read_session() as tx:
            row = await self._check_booking(tx, principal, request)
        summary = _summary(row, row.created_at)
        del summary["reservation_id"]
        return {**summary, "enabled": self.reservations_enabled}

    async def _check_booking(
        self,
        tx: s.RepositorySession,
        principal: rec.Principal,
        request: Booking,
        credential_grants: Sequence[rec.RoleGrant] | None = None,
    ) -> rec.CellReservationRecord:
        job = await self._require_workload(tx, request["workload_id"])
        if (job.org_id, job.project_id) != (request["org_id"], request["project_id"]):
            raise s.AuthorizationError("Workload is outside the selected project")
        if credential_grants is not None:
            await self._lock_admission_scope(tx, job.org_id, job.project_id)
        if (
            job.state is not rec.WorkloadState.PENDING
            or job.generation != request["expected_generation"]
            or not job.schedulable
            or job.coordination_kind is not None
            or job.preemption_id is not None
            or job.reclaim_deadline_at is not None
            or job.lease_id is not None
            or job.training_output is not None
        ):
            raise s.ConflictError("Reservation requires the reviewed schedulable pending workload generation")
        await s.require_unreviewed_workload(tx, job)
        if not 1 <= len(request["cell_ids"]) <= 64:
            raise s.InputError("Reservation requires 1 to 64 cells")
        # Sorted, row-locked concrete cells serialize cross-project bookings and competing lease commits.
        cells = [s.require_record(await tx.get_cell(cid), "cell", cid) for cid in sorted(request["cell_ids"])]
        pool = await tx.get_capacity_pool(request["pool_id"])
        if not pool or not pool.enabled or pool.max_cells <= 0 or pool.owner_org_id not in (None, job.org_id):
            raise s.ConflictError("Reservation pool is unavailable for this project")
        await self._require_registered_scope(tx, job.org_id, job.project_id)
        policy = await tx.get_policy(job.org_id, job.project_id)
        if credential_grants is not None:
            self._reservation_admin(await live_principal(tx, principal, credential_grants), principal.subject)
        leases = await tx.list_leases(states=s.ACTIVE_LEASE_STATES)
        existing = await tx.list_cell_reservations()
        now = s.utcnow()
        row = _proposal(request, principal.subject, job.created_by, pool.template_fingerprint, now)
        if any(ls.cell_id in row.cell_ids for ls in leases):
            raise s.ConflictError("Cannot reserve occupied capacity without a proved lease release time")
        core_cells = []
        for cell in cells:
            if not matches_template(cell, row) or cell.autoscale_request_workload_id not in (None, job.id):
                raise s.ConflictError("Cell is not exclusive current-template capacity for this workload")
            if cell.state is rec.CellState.REGISTERING and row.best_effort and row.cold_start_seconds:
                cell = cell.model_copy(update={"state": rec.CellState.READY})
            if cell.state is not rec.CellState.READY:
                raise s.ConflictError("Reservation requires ready cells or explicit best-effort cold lead time")
            core_cells.append(to_core_cell(cell))
        for other in existing:
            if (
                other.workload_id == job.id
                and other.generation == job.generation
                and other.to_window().status_at(now) not in {Status.CANCELLED, Status.EXPIRED}
            ):
                raise s.ConflictError("Workload already has a reservation; cancel it before rebooking")
            if not holds_cell(other, now) or set(row.cell_ids).isdisjoint(other.cell_ids):
                continue
            if other.pool_id != row.pool_id:
                raise s.ConflictError("Cell has an outstanding reservation in another pool")
            # Never promise supply behind a window whose workload could overrun.
            if (other.ends_at <= row.to_window().hold_from and not row.best_effort) or (
                row.ends_at <= other.to_window().hold_from and not other.best_effort
            ):
                raise s.ConflictError("The later reservation must accept best-effort supply after an earlier window")
        try:
            check_booking(
                row.to_window(),
                (other.to_window() for other in existing if other.pool_id == row.pool_id),
                workload=to_core_workload(job, policy),
                cells=core_cells,
                now=now,
            )
        except ValueError as exc:
            raise s.ConflictError("Window conflicts with current bookings, timing or workload compatibility") from exc
        if credential_grants is not None:
            await self._seal_elapsed_windows(tx, principal, existing, set(row.cell_ids), now)
        return row

    async def create_reservation(
        self,
        principal: rec.Principal,
        *,
        expected_template_fingerprint: str,
        expected_subject: str,
        credential_grants: Sequence[rec.RoleGrant],
        idempotency_key: str,
        **request: Unpack[Booking],
    ) -> s.JsonObject:
        self._reservation_admin(principal, expected_subject)
        scope = s.storage_scope("reservation", principal.subject)
        operation = "reservation.create"
        proposal = _proposal(request, principal.subject, principal.subject, expected_template_fingerprint, s.utcnow())
        payload = proposal.model_dump(mode="json", exclude={"id", "created_at", "updated_at", "owner"})
        key, fp = self._idemp_key_fp(idempotency_key, payload)
        async with self.repository.transaction() as tx:
            if replay := await self._idempotent_resource(tx, scope, operation, key, fp):
                # Follow placement's account -> reservation lock order, including on replay.
                await tx.get_user(principal.subject)
                previous = s.require_record(
                    await tx.get_cell_reservation(replay.resource_id), "reservation", replay.resource_id
                )
                self._reservation_admin(await live_principal(tx, principal, credential_grants), expected_subject)
                return {**_summary(previous, s.utcnow()), "replayed": True}
            if not self.reservations_enabled:
                raise s.ConflictError("New reservations are disabled pending scheduler qualification")
            checked = await self._check_booking(tx, principal, request, credential_grants)
            if checked.template_fingerprint != expected_template_fingerprint:
                raise s.ConflictError("Pool template changed; review the reservation again")
            row = checked.model_copy(update={"id": s._new_id("res")})
            await self._record_idempotency(tx, scope, operation, key, fp, "reservation", row.id)
            await self._store_reservation(tx, principal, row, "reservation.created")
            return {**_summary(row, row.created_at), "replayed": False}

    async def cancel_reservation(
        self,
        principal: rec.Principal,
        *,
        reservation_id: str,
        org_id: str,
        project_id: str,
        expected_revision: int,
        expected_subject: str,
        credential_grants: Sequence[rec.RoleGrant],
        idempotency_key: str,
    ) -> s.JsonObject:
        self._reservation_admin(principal, expected_subject)
        if type(expected_revision) is not int or expected_revision < 1:
            raise s.InputError("A positive reservation revision is required")
        scope = s.storage_scope("reservation", principal.subject)
        operation = "reservation.cancel"
        key, fp = self._idemp_key_fp(
            idempotency_key,
            {"id": reservation_id, "org_id": org_id, "project_id": project_id, "revision": expected_revision},
        )
        async with self.repository.transaction() as tx:
            replay = await self._idempotent_resource(tx, scope, operation, key, fp)
            await tx.get_user(principal.subject)
            row = s.require_record(await tx.get_cell_reservation(reservation_id), "reservation", reservation_id)
            self._reservation_admin(await live_principal(tx, principal, credential_grants), expected_subject)
            if (row.org_id, row.project_id) != (org_id, project_id):
                raise s.AuthorizationError("Reservation is outside the selected project")
            now = s.utcnow()
            if replay is not None:
                return {**_summary(row, now), "replayed": True}
            if row.revision != expected_revision or row.to_window().status_at(now) in {
                Status.ACTIVE,
                Status.EXPIRED,
                Status.CANCELLED,
            }:
                raise s.ConflictError("Reservation changed or has already started or ended")
            cancelled = row.model_copy(
                update={"status": Status.CANCELLED, "revision": row.revision + 1, "updated_at": now}
            )
            await self._record_idempotency(tx, scope, operation, key, fp, "reservation", row.id)
            await self._store_reservation(tx, principal, cancelled, "reservation.cancelled")
            return {**_summary(cancelled, now), "replayed": False}

    async def _store_reservation(self, tx, principal, row: rec.CellReservationRecord, action: str) -> None:
        await tx.put_cell_reservation(row)
        await self._audit_scoped(
            tx,
            principal,
            "reservation",
            row.id,
            action,
            _summary(row, row.updated_at),
            scope=(row.org_id, row.project_id),
        )

    async def _reservation_calendar(self, tx, now: datetime | None = None) -> ReservationCalendar | None:
        rows = await tx.list_cell_reservations()
        if not rows:
            return None
        pools = await tx.list_capacity_pools()
        return ReservationCalendar(rows, pools, now or s.utcnow(), self.backfill_proof)

    async def _release_workload_reservations(self, tx, principal, job: rec.WorkloadRecord) -> None:
        """A completed or superseded generation cannot keep capacity from the next owner."""
        for snapshot in await tx.list_cell_reservations(workload_id=job.id):
            if snapshot.generation != job.generation or snapshot.status in _SEALED:
                continue
            row = await tx.get_cell_reservation(snapshot.id)
            # A clock-derived expiry is reversible. Only a stored release survives a clock rollback.
            if row is None or (row.workload_id, row.generation) != (job.id, job.generation) or row.status in _SEALED:
                continue
            status = Status.EXPIRED if row.status is Status.ACTIVE else Status.CANCELLED
            released = row.model_copy(update={"status": status, "revision": row.revision + 1, "updated_at": s.utcnow()})
            await self._store_reservation(tx, principal, released, "reservation.released")

    async def _seal_elapsed_windows(self, tx, principal, rows, cell_ids: set[str], now: datetime) -> None:
        """Record clock-derived releases before reusing a cell, so a restart cannot undo them."""
        for snapshot in rows:
            if snapshot.status in _SEALED:
                continue
            if cell_ids.isdisjoint(snapshot.cell_ids) or holds_cell(snapshot, now):
                continue
            current = await tx.get_cell_reservation(snapshot.id)
            if current is None or current.revision != snapshot.revision:
                raise s.ConflictError("Reservation changed during capacity reuse; refresh the calendar")
            status = current.to_window().status_at(now)
            released = current.model_copy(update={"status": status, "revision": current.revision + 1, "updated_at": now})
            await self._store_reservation(tx, principal, released, f"reservation.{status.value}")

    async def _activate_reservation(self, tx, principal, job, cells) -> None:
        # Cell locks already exclude new bookings. Lock the owner's reservation before checking
        # the clock so a simultaneous cancellation cannot be overwritten by this lease.
        for row in await tx.list_cell_reservations(workload_id=job.id):
            if row.generation == job.generation and row.status not in {Status.CANCELLED, Status.EXPIRED}:
                await tx.get_cell_reservation(row.id)
        rows = await tx.list_cell_reservations()
        if not rows:
            return
        calendar = ReservationCalendar(rows, await tx.list_capacity_pools(), s.utcnow(), self.backfill_proof)
        ids = {cell.id for cell in cells}
        if self.scheduler is None and (calendar.claim(job) or not ids.isdisjoint(calendar.held)):
            raise s.ConflictError("Reservation admission requires scheduler validation")
        row = calendar.require(job, cells)
        await self._seal_elapsed_windows(tx, principal, rows, ids, calendar.now)
        if row is None:
            return
        active = row.model_copy(
            update={"status": Status.ACTIVE, "revision": row.revision + 1, "updated_at": calendar.now}
        )
        await self._store_reservation(tx, principal, active, "reservation.activated")
