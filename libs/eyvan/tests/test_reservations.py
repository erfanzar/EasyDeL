# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Whole-cell reservations use the ordinary scheduler, lease transaction and audit log."""

import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from test_governance_auto_reclaim import ADMIN, BOB, _tpu_pool, _tpu_spec

from eyvan import records as rec
from eyvan.domain.reservations import ReservationStatus
from eyvan.server.persistence import InMemoryRepository
from eyvan.server.service import ControlPlaneService
from eyvan.server.service._control_plane import shared
from eyvan.server.service.errors import AuthorizationError, ConflictError, InputError
from eyvan.server.service.reservation_calendar import EnforcedRelease
from eyvan.server.service.scheduling import CoreSchedulingService, to_core_cell, to_core_workload

SCOPE = {"org_id": "acme", "project_id": "research"}
NOW = datetime(2026, 12, 19, 12, tzinfo=UTC)
START = NOW + timedelta(hours=1)
POOL = _tpu_pool("west/train")
REQUEST = {
    **SCOPE,
    "pool_id": POOL.id,
    "workload_id": "window",
    "expected_generation": 1,
    "cell_ids": ("west-1",),
    "starts_at": START,
    "ends_at": START + timedelta(hours=3),
    "deadline": START + timedelta(minutes=10),
    "grace_seconds": 300,
    "reason": "private review notes",
}
AUTH = {"credential_grants": ADMIN.grants, "expected_subject": ADMIN.subject}
CREATE = {**REQUEST, **AUTH, "expected_template_fingerprint": POOL.template_fingerprint, "idempotency_key": "book"}


def plane(repo, *, enabled=True, **kwargs):
    return ControlPlaneService(
        repo,
        governance_enabled=True,
        reservations_enabled=enabled,
        scheduler=CoreSchedulingService(use_native=False),
        **kwargs,
    )


def job(name, *, cells=1):
    return rec.WorkloadRecord(
        id=name, created_by=BOB.subject, created_at=NOW, spec=_tpu_spec(name, cell_group_count=cells), **SCOPE
    )


@pytest.fixture
async def service(monkeypatch):
    monkeypatch.setattr(shared, "utcnow", lambda: NOW)
    svc = plane(InMemoryRepository())
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(POOL)
        await tx.put_cell(POOL.make_cell("west-1").model_copy(update={"state": rec.CellState.READY}))
        await tx.put_workload(job("window"))
    return svc


async def calendar(svc):
    return (await svc.queue_calendar(BOB, **SCOPE))["items"]


async def lease(svc, placement):
    async with svc.repository.transaction() as tx:
        wl = await tx.get_workload(placement.workload_id)
        cell = await tx.get_cell(placement.lease.cell_id)
    return svc._lease_from_proposal(wl, placement.lease, cell, START + timedelta(minutes=30), fencing_token="fence")


async def test_window_persists_and_fences_old_proposals_even_after_disable(service, monkeypatch):
    async with service.repository.transaction() as tx:
        await tx.put_workload(job("ahead"))
    (early,) = (await service.schedule_once(ADMIN)).placements
    assert early.workload_id == "ahead"
    stale = await lease(service, early)
    preview = await service.preview_reservation(ADMIN, **REQUEST)
    assert preview["template_fingerprint"] == POOL.template_fingerprint
    assert preview["units"] == 1 and preview["enabled"]
    assert not await calendar(service)
    receipt = await service.create_reservation(ADMIN, **CREATE)
    assert not receipt["replayed"] and receipt["status"] == "booked"
    assert REQUEST["reason"] not in str(receipt)
    assert (await service.create_reservation(ADMIN, **CREATE))["replayed"]
    svc = plane(service.repository, enabled=False)
    assert not (await svc.schedule_once(ADMIN)).placements
    assert not (await svc.explain_workload(BOB, "window")).placeable
    with pytest.raises(ConflictError):
        await svc.create_lease(ADMIN, stale, idempotency_key="too-early")
    monkeypatch.setattr(shared, "utcnow", lambda: START)
    assert (await calendar(svc))[0]["status"] == "ready"
    (owner,) = (await svc.schedule_once(ADMIN)).placements
    assert owner.workload_id == "window"
    await svc.create_lease(ADMIN, await lease(svc, owner), idempotency_key="lease")
    (row,) = await calendar(svc)
    assert row["status"] == "active" and row["revision"] == 2
    async with svc.repository.transaction() as tx:
        stored = await tx.get_cell_reservation(receipt["reservation_id"])
        assert stored.status is ReservationStatus.ACTIVE
        assert stored.reason == REQUEST["reason"]
    monkeypatch.setattr(shared, "utcnow", lambda: REQUEST["ends_at"])
    assert (await calendar(svc))[0]["status"] == "expired"
    assert not (await svc.schedule_once(ADMIN)).placements  # expiry does not remove a live lease


async def test_booking_fences_drain_after_disabling_new_reservations(service):
    await service.create_reservation(ADMIN, **CREATE)
    with pytest.raises(ConflictError, match="reserved"):
        await plane(service.repository, enabled=False).drain_cell(ADMIN, "west-1", idempotency_key="no-drain")


async def test_cancelling_pending_work_returns_the_window_to_the_queue(service):
    await service.create_reservation(ADMIN, **CREATE)
    await service.cancel_workload(ADMIN, "window", idempotency_key="cancel-job")
    assert (await calendar(service))[0]["status"] == "cancelled"
    async with service.repository.transaction() as tx:
        await tx.put_workload(job("next"))
    (other,) = (await service.schedule_once(ADMIN)).placements
    assert other.workload_id == "next"


async def test_rebook_same_timestamp_does_not_restore_cancelled_claim(service, monkeypatch):
    new_id = shared._new_id
    ids = iter(["res_zz", "res_aa"])
    monkeypatch.setattr(shared, "_new_id", lambda prefix: next(ids) if prefix == "res" else new_id(prefix))
    row = await service.create_reservation(ADMIN, **CREATE)
    await service.cancel_reservation(
        ADMIN, **AUTH, **SCOPE, reservation_id=row["reservation_id"], expected_revision=1, idempotency_key="cancel"
    )
    await service.create_reservation(ADMIN, **(CREATE | {"idempotency_key": "rebook"}))
    async with service.repository.transaction() as tx:
        await tx.put_cell(POOL.make_cell("other").model_copy(update={"state": rec.CellState.READY}))
    assert not (await service.schedule_once(ADMIN)).placements


async def test_backfill_requires_proven_release_and_rechecks_after_wait(service, monkeypatch):
    await service.create_reservation(ADMIN, **CREATE)
    async with service.repository.transaction() as tx:
        await tx.put_workload(job("short"))
    assert not (await service.schedule_once(ADMIN)).placements
    bound = EnforcedRelease(startup_seconds=30, runtime_limit_seconds=3500, cleanup_seconds=70)
    svc = plane(service.repository, backfill_proof=lambda w, c: bound if w.id == "short" else None)
    (proposal,) = (await svc.schedule_once(ADMIN)).placements
    assert proposal.workload_id == "short"
    late = await lease(svc, proposal)
    monkeypatch.setattr(shared, "utcnow", lambda: NOW + timedelta(microseconds=1))
    assert not (await svc.schedule_once(ADMIN)).placements
    with pytest.raises(ConflictError):
        await svc.create_lease(ADMIN, late, idempotency_key="overrun")


async def test_restricted_label_combinations_cannot_be_satisfied_by_scheduler_metadata(service):
    await service.create_reservation(ADMIN, **CREATE)
    async with service.repository.transaction() as tx:
        claims = await service._reservation_calendar(tx)
    other = job("restricted")
    spec = replace(to_core_workload(other), allowed_label_combinations=((("eyvan_calendar", "free"),),))
    cell = POOL.make_cell("other").model_copy(update={"state": rec.CellState.READY})
    _, projected = claims.constrain([spec], [to_core_cell(cell)], {other.id: other}, [cell])
    assert "eyvan_calendar" not in dict(projected[0].labels)


async def test_settling_a_lease_releases_reserved_inventory_early(service, monkeypatch):
    await service.create_reservation(ADMIN, **CREATE)
    monkeypatch.setattr(shared, "utcnow", lambda: START)
    (owner,) = (await service.schedule_once(ADMIN)).placements
    await service.create_lease(ADMIN, await lease(service, owner), idempotency_key="lease")
    await service.settle_terminal_workload(ADMIN, "window", rec.WorkloadState.FAILED)
    (row,) = await calendar(service)
    assert row["status"] == "expired" and row["revision"] == 3
    async with service.repository.transaction() as tx:
        await tx.put_workload(job("next"))
    (other,) = (await service.schedule_once(ADMIN)).placements
    assert other.workload_id == "next"


async def test_no_show_frees_cell_without_starting_missed_workload(service, monkeypatch):
    await service.create_reservation(ADMIN, **CREATE)
    monkeypatch.setattr(shared, "utcnow", lambda: START)
    (owner,) = (await service.schedule_once(ADMIN)).placements
    stale = await lease(service, owner)
    monkeypatch.setattr(shared, "utcnow", lambda: START + timedelta(seconds=300))
    assert (await calendar(service))[0]["status"] == "no_show"
    with pytest.raises(ConflictError):
        await service.create_lease(ADMIN, stale, idempotency_key="late")
    async with service.repository.transaction() as tx:
        await tx.put_workload(job("zz-unreserved"))
    (other,) = (await service.schedule_once(ADMIN)).placements
    assert other.workload_id == "zz-unreserved"


@pytest.mark.parametrize("reuse", ["book", "lease"])
async def test_reusing_a_no_show_is_durable_across_a_clock_rollback(service, monkeypatch, reuse):
    receipt = await service.create_reservation(ADMIN, **CREATE)
    async with service.repository.transaction() as tx:
        await tx.put_workload(job("next"))
    monkeypatch.setattr(shared, "utcnow", lambda: START + timedelta(minutes=5))
    if reuse == "book":
        later = {"workload_id": "next", "starts_at": START + timedelta(minutes=6), "idempotency_key": "next"}
        await service.create_reservation(ADMIN, **(CREATE | later))
    else:
        (next_job,) = (await service.schedule_once(ADMIN)).placements
        await service.create_lease(ADMIN, await lease(service, next_job), idempotency_key="next")
        await service.settle_terminal_workload(ADMIN, "next", rec.WorkloadState.FAILED)
    monkeypatch.setattr(shared, "utcnow", lambda: START + timedelta(minutes=4))
    restarted = plane(service.repository, enabled=False)
    original = next(row for row in await calendar(restarted) if row["reservation_id"] == receipt["reservation_id"])
    assert original["status"] == "no_show" and original["revision"] == 2
    assert not (await restarted.schedule_once(ADMIN)).placements


async def test_booking_race_authorization_and_cancellation(service):
    async with service.repository.transaction() as tx:
        await tx.put_workload(job("competitor"))
    with pytest.raises(AuthorizationError):
        await service.create_reservation(BOB, **CREATE)
    with pytest.raises(AuthorizationError):
        await service.create_reservation(ADMIN, **(CREATE | {"credential_grants": ()}))
    with pytest.raises(ConflictError):
        await service.create_reservation(ADMIN, **(CREATE | {"expected_template_fingerprint": "stale"}))
    replies = await asyncio.gather(
        service.create_reservation(ADMIN, **CREATE),
        service.create_reservation(ADMIN, **(CREATE | {"workload_id": "competitor", "idempotency_key": "second"})),
        return_exceptions=True,
    )
    assert sum(isinstance(reply, ConflictError) for reply in replies) == 1
    (row,) = await calendar(service)
    assert REQUEST["reason"] not in str(row)
    assert not (await service.queue_calendar(ADMIN, org_id="other", project_id="research"))["items"]
    cancel = {**AUTH, **SCOPE, "reservation_id": row["reservation_id"], "expected_revision": 1, "idempotency_key": "c"}
    with pytest.raises(ConflictError):
        await service.cancel_reservation(ADMIN, **(cancel | {"expected_revision": 2}))
    with pytest.raises(AuthorizationError):
        await service.cancel_reservation(ADMIN, **(cancel | {"project_id": "different"}))
    assert (await service.cancel_reservation(ADMIN, **cancel))["status"] == "cancelled"
    assert (await service.cancel_reservation(ADMIN, **cancel))["replayed"]
    assert (await service.schedule_once(ADMIN)).placements


async def test_disabled_gate_rejects_new_bookings_not_previews(service):
    svc = plane(service.repository, enabled=False)
    assert not (await svc.preview_reservation(ADMIN, **REQUEST))["enabled"]
    with pytest.raises(ConflictError, match="disabled"):
        await svc.create_reservation(ADMIN, **CREATE)


async def test_reserve_full_gang_never_substitute_on_loss(service, monkeypatch):
    async with service.repository.transaction() as tx:
        await tx.put_workload(job("window", cells=2))
        for name in ("west-2", "west-0"):
            await tx.put_cell(POOL.make_cell(name).model_copy(update={"state": rec.CellState.READY}))
    with pytest.raises((InputError, ConflictError)):
        await service.preview_reservation(ADMIN, **REQUEST)
    await service.create_reservation(ADMIN, **(CREATE | {"cell_ids": ("west-1", "west-2")}))
    monkeypatch.setattr(shared, "utcnow", lambda: START)
    (owner,) = (await service.schedule_once(ADMIN)).placements
    assert {p.cell_id for p in owner.all_leases} == {"west-1", "west-2"}
    async with service.repository.transaction() as tx:
        cell = await tx.get_cell("west-2")
        await tx.put_cell(cell.model_copy(update={"state": rec.CellState.UNAVAILABLE}))
    assert not (await service.schedule_once(ADMIN)).placements


async def test_never_trust_running_lease_expiry_or_estimated_duration(service):
    async with service.repository.transaction() as tx:
        other = job("ahead")
        await tx.put_workload(
            other.model_copy(update={"spec": other.spec.model_copy(update={"estimated_duration_seconds": 1})})
        )
    (running,) = (await service.schedule_once(ADMIN)).placements
    await service.create_lease(ADMIN, await lease(service, running), idempotency_key="incumbent")
    with pytest.raises(ConflictError, match="lease"):
        await service.create_reservation(ADMIN, **CREATE)
