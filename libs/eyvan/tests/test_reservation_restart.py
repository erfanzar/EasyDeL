# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""J03 recovery through independent control planes backed by the same SQLite file."""

from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta

import pytest
from test_reservations import ADMIN, CREATE, NOW, POOL, SCOPE, START, calendar, job, plane

from eyvan import records as rec
from eyvan.domain.reservations import ReservationStatus
from eyvan.server.persistence.sqlite_migration import LocalSqliteRepository
from eyvan.server.service._control_plane import lease_settlement, shared
from eyvan.server.service.errors import ConflictError

pytestmark = pytest.mark.fast

CELL = CREATE["cell_ids"][0]
END = CREATE["ends_at"]
CUTOFF = START + timedelta(seconds=CREATE["grace_seconds"])
TICK = timedelta(microseconds=1)


@dataclass
class Clock:
    now: datetime = NOW

    def utcnow(self) -> datetime:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(shared, "utcnow", clock.utcnow)
    monkeypatch.setattr(lease_settlement, "utcnow", clock.utcnow)
    return clock


@asynccontextmanager
async def _open(tmp_path, *, enabled=True):
    repo = LocalSqliteRepository(tmp_path / "control-plane.sqlite3")
    await repo.open()
    try:
        yield plane(repo, enabled=enabled)
    finally:
        await repo.close()


async def _seed(svc, *names):
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(POOL)
        await tx.put_cell(POOL.make_cell(CELL).model_copy(update={"state": rec.CellState.READY}))
        for name in names:
            await tx.put_workload(job(name))


async def _blocked(svc):
    plan = await svc.schedule_once(ADMIN)
    assert not plan.placements and not plan.preemptions


async def _proposal(svc, clock, workload_id, cell_id=CELL):
    (placement,) = (await svc.schedule_once(ADMIN)).placements
    assert (placement.workload_id, placement.lease.cell_id) == (workload_id, cell_id)
    async with svc.repository.transaction() as tx:
        wl = await tx.get_workload(workload_id)
        cell = await tx.get_cell(cell_id)
    return svc._lease_from_proposal(
        wl,
        placement.lease,
        cell,
        clock.now + timedelta(minutes=30),
        created_at=clock.now,
        updated_at=clock.now,
        fencing_token=f"fence-{workload_id}",
    )


async def _start(svc, clock):
    proposal = await _proposal(svc, clock, "window")
    lease, replayed = await svc.create_lease(ADMIN, proposal, idempotency_key="start-window")
    assert not replayed
    await svc.transition_workload(ADMIN, lease.workload_id, rec.WorkloadState.DISPATCHING)
    lease = await svc.transition_lease(ADMIN, lease.id, rec.LeaseState.ACTIVE)
    await svc.transition_workload(ADMIN, lease.workload_id, rec.WorkloadState.RUNNING, remote_id="fake-execution")
    return lease


async def test_booked_hold_survives_reopen_with_new_bookings_disabled(tmp_path, clock):
    hold = START - timedelta(minutes=10)
    async with _open(tmp_path) as svc:
        await _seed(svc, "other")
        stale = await _proposal(svc, clock, "other")
        async with svc.repository.transaction() as tx:
            await tx.put_workload(job("window"))
        booked = await svc.create_reservation(ADMIN, **CREATE, cold_start_seconds=600, best_effort=True)

    clock.now = hold - TICK
    async with _open(tmp_path, enabled=False) as svc:
        view = await svc.queue_calendar(ADMIN, **SCOPE)
        assert view["enabled"] is False
        (row,) = view["items"]
        assert (row["reservation_id"], row["status"], row["revision"], row["hold_from"]) == (
            booked["reservation_id"],
            "booked",
            1,
            hold.isoformat(),
        )
        with pytest.raises(ConflictError, match="New reservations are disabled"):
            await svc.create_reservation(ADMIN, **(CREATE | {"workload_id": "other", "idempotency_key": "disabled"}))
        await _blocked(svc)
        with pytest.raises(ConflictError):
            await svc.create_lease(ADMIN, stale, idempotency_key="stale-other")
        clock.now = hold
        assert (await calendar(svc))[0]["status"] == "preparing"
        await _blocked(svc)
        clock.now = START
        assert (await calendar(svc))[0]["status"] == "ready"
        await _start(svc, clock)
        assert (await calendar(svc))[0]["status"] == "active"


@pytest.mark.parametrize("reuse", ["book", "lease"])
async def test_persisted_no_show_cannot_revive_after_reuse_and_clock_rollback(tmp_path, clock, reuse):
    async with _open(tmp_path) as svc:
        await _seed(svc, "window", "next")
        booked = await svc.create_reservation(ADMIN, **CREATE)

    clock.now = CUTOFF - TICK
    async with _open(tmp_path) as svc:
        assert (await calendar(svc))[0]["status"] == "ready"
        stale = await _proposal(svc, clock, "window")
        clock.now = CUTOFF
        (elapsed,) = await calendar(svc)
        assert (elapsed["status"], elapsed["revision"]) == ("no_show", 1)
        if reuse == "book":
            await svc.create_reservation(
                ADMIN, **(CREATE | {"workload_id": "next", "starts_at": CUTOFF, "idempotency_key": "reuse"})
            )
        else:
            await svc.create_lease(ADMIN, await _proposal(svc, clock, "next"), idempotency_key="reuse")
            await svc.settle_terminal_workload(ADMIN, "next", rec.WorkloadState.FAILED)

    clock.now = CUTOFF - TICK
    async with _open(tmp_path, enabled=False) as svc:
        async with svc.repository.transaction() as tx:
            old = await tx.get_cell_reservation(booked["reservation_id"])
            assert (old.status, old.revision, old.updated_at) == (ReservationStatus.NO_SHOW, 2, CUTOFF)
            if reuse == "lease":
                await tx.put_workload(job("third"))
        row = next(item for item in await calendar(svc) if item["reservation_id"] == old.id)
        assert row["status"] == "no_show"
        with pytest.raises(ConflictError):
            await svc.create_lease(ADMIN, stale, idempotency_key="stale-owner")
        if reuse == "book":
            await _blocked(svc)
            clock.now = CUTOFF
        fresh = await _proposal(svc, clock, "next" if reuse == "book" else "third")
        admitted, replayed = await svc.create_lease(ADMIN, fresh, idempotency_key="reuse-after-rollback")
        assert not replayed and admitted.cell_id == CELL


@pytest.mark.parametrize("started", [False, True], ids=["cancel-after-no-show", "settle-overrun"])
async def test_terminal_job_cannot_restore_an_elapsed_hold_before_reuse(tmp_path, clock, started):
    async with _open(tmp_path) as svc:
        await _seed(svc, "window", "next")
        booked = await svc.create_reservation(ADMIN, **CREATE)
        if started:
            clock.now = START
            await _start(svc, clock)
            clock.now = END
            await svc.settle_terminal_workload(ADMIN, "window", rec.WorkloadState.SUCCEEDED)
            expected = (ReservationStatus.EXPIRED, 3, END)
        else:
            clock.now = CUTOFF
            await svc.cancel_workload(ADMIN, "window", idempotency_key="cancel-after-no-show")
            expected = (ReservationStatus.CANCELLED, 2, CUTOFF)

    # No booking or lease has reused this cell to seal the old window.
    clock.now = START
    async with _open(tmp_path, enabled=False) as svc:
        await _proposal(svc, clock, "next")
        async with svc.repository.transaction() as tx:
            old = await tx.get_cell_reservation(booked["reservation_id"])
            assert (old.status, old.revision, old.updated_at) == expected


async def test_adjacent_window_cannot_take_an_overrunning_cell_after_restart(tmp_path, clock):
    next_window = CREATE | {
        "workload_id": "next",
        "starts_at": END,
        "ends_at": END + timedelta(hours=1),
        "deadline": END + timedelta(minutes=5),
        "best_effort": True,
        "idempotency_key": "adjacent",
    }
    async with _open(tmp_path) as svc:
        await _seed(svc, "window", "next")
        booked = await svc.create_reservation(ADMIN, **CREATE)
        with pytest.raises(ConflictError, match="Window conflicts"):
            await svc.create_reservation(ADMIN, **(next_window | {"starts_at": END - TICK}))
        await svc.create_reservation(ADMIN, **next_window)
        clock.now = START
        incumbent = await _start(svc, clock)

    clock.now = END - TICK
    async with _open(tmp_path, enabled=False) as svc:
        assert [row["status"] for row in await calendar(svc)] == ["active", "booked"]
        await _blocked(svc)
        clock.now = END
        assert [row["status"] for row in await calendar(svc)] == ["expired", "ready"]
        async with svc.repository.transaction() as tx:
            live = await tx.get_lease(incumbent.id)
            assert live.state is rec.LeaseState.ACTIVE and live.expires_at < clock.now
        await _blocked(svc)
        # Only a confirmed terminal observation releases the occupied cell.
        _, released, _ = await svc.settle_terminal_workload(ADMIN, "window", rec.WorkloadState.SUCCEEDED)
        assert released.state is rec.LeaseState.RELEASED
        successor, replayed = await svc.create_lease(
            ADMIN, await _proposal(svc, clock, "next"), idempotency_key="start-next"
        )
        assert not replayed and successor.cell_id == incumbent.cell_id

    clock.now = END - TICK
    async with _open(tmp_path, enabled=False) as svc:
        async with svc.repository.transaction() as tx:
            old = await tx.get_cell_reservation(booked["reservation_id"])
            assert (old.status, old.revision, old.updated_at) == (ReservationStatus.EXPIRED, 3, END)


async def test_unconfirmed_force_finalize_leaves_cell_unassignable_after_restart(tmp_path, clock):
    async with _open(tmp_path) as svc:
        await _seed(svc, "next")
        stale = await _proposal(svc, clock, "next")
        async with svc.repository.transaction() as tx:
            await tx.put_workload(job("window"))
        await svc.create_reservation(ADMIN, **CREATE)
        clock.now = START
        incumbent = await _start(svc, clock)
        cancelling, _ = await svc.cancel_workload(ADMIN, "window", idempotency_key="cancel-window")
        assert cancelling.state is rec.WorkloadState.CANCELLING
        async with svc.repository.transaction() as tx:
            # Simulate the failed stop without an executor; stamp the outbox defaults with fake time.
            (cancel,) = await tx.list_outbox_for_aggregates("workload", {"window": 1}, topic="workload.cancel")
            stamp = dict.fromkeys(("created_at", "updated_at", "available_at"), clock.now)
            await tx.put_outbox(cancel.model_copy(update={**stamp, "state": rec.OutboxState.FAILED, "attempts": 1}))

    clock.now += timedelta(seconds=shared.STUCK_CANCEL_AFTER_S)
    async with _open(tmp_path, enabled=False) as svc:
        await _blocked(svc)
        settled, replayed = await svc.force_finalize_stuck_workload(
            ADMIN, "window", reason="stop not confirmed", idempotency_key="force-window"
        )
        assert not replayed and settled.state is rec.WorkloadState.CANCELLED

    async with _open(tmp_path, enabled=False) as svc:
        assert (await calendar(svc))[0]["status"] == "expired"
        async with svc.repository.transaction() as tx:
            assert (await tx.get_lease(incumbent.id)).state is rec.LeaseState.RELEASED
        assert (await svc.get_cell(ADMIN, CELL)).state is rec.CellState.DRAINING
        await _blocked(svc)
        with pytest.raises(ConflictError, match="draining, not ready"):
            await svc.create_lease(ADMIN, stale, idempotency_key="stale-after-force")
        # Simulate replacement capacity becoming ready, not a reset of the unsafe host.
        replacement = "west-2"
        async with svc.repository.transaction() as tx:
            await tx.put_cell(POOL.make_cell(replacement).model_copy(update={"state": rec.CellState.READY}))
        proposal = await _proposal(svc, clock, "next", replacement)
        admitted, replayed = await svc.create_lease(ADMIN, proposal, idempotency_key="use-replacement")
        assert not replayed and admitted.cell_id == replacement
        assert (await svc.get_cell(ADMIN, CELL)).state is rec.CellState.DRAINING
