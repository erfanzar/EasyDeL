# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Lease admission must not replace another transaction's fencing token."""

from datetime import timedelta

import pytest
from test_reservations import ADMIN, CREATE, NOW, POOL, job, plane

from eyvan import records as rec
from eyvan.server.persistence import InMemoryRepository, base
from eyvan.server.persistence.sqlalchemy import SqlAlchemyRepository, create_schema, create_sqlite_async_engine
from eyvan.server.service import ControlPlaneService
from eyvan.server.service._control_plane import shared
from eyvan.server.service.errors import ConflictError

pytestmark = pytest.mark.fast


def _lease(workload, identifier, cell, index=0):
    return rec.LeaseRecord(
        id=identifier,
        workload_id=workload.id,
        org_id=workload.org_id,
        project_id=workload.project_id,
        cell_id=cell,
        resources=workload.spec.gang,
        fencing_token=f"fence-{cell}",
        group_id=workload.id if workload.spec.cell_group_count > 1 else None,
        group_index=index,
        expires_at=rec.utcnow() + timedelta(hours=1),
    )


@pytest.fixture
async def sqlite_repo(tmp_path):
    engine = create_sqlite_async_engine(tmp_path / "leases.db")
    repo = SqlAlchemyRepository(engine)
    try:
        await create_schema(engine)
        yield repo
    finally:
        await repo.close()
        await engine.dispose()


@pytest.mark.parametrize("same_identifier", [True, False])
async def test_second_sqlite_admission_cannot_overwrite_a_winning_lease(sqlite_repo, monkeypatch, same_identifier):
    gang = job("gang", cells=2)
    single = job("single").model_copy(update={"org_id": "other"})
    leader = _lease(gang, "leader", "west-1")
    sibling = _lease(gang, "shared", "west-2", 1)
    winner = _lease(single, "shared", "west-3") if same_identifier else _lease(single, "other", sibling.cell_id)
    async with sqlite_repo.transaction() as tx:
        await tx.put_workload(gang)
        await tx.put_workload(single)
        for lease in (leader, sibling, winner):
            await tx.put_cell(POOL.make_cell(lease.cell_id).model_copy(update={"state": rec.CellState.READY}))

    loser = ControlPlaneService(sqlite_repo)
    other = SqlAlchemyRepository(create_sqlite_async_engine(sqlite_repo.engine.url.database))
    check = loser._require_current_placement

    async def interleave(tx, workload, cells):
        await check(tx, workload, cells)
        # Both admitters see an absent ID before either has started writing.
        assert await tx.get_lease(sibling.id) is None
        assert await ControlPlaneService(other).create_lease(ADMIN, winner, idempotency_key="win") == (winner, False)

    monkeypatch.setattr(loser, "_require_current_placement", interleave)
    try:
        with pytest.raises(
            (ConflictError, base.TransientRepositoryError),
            match=r"lease identifier already exists|SQLite lock contention",
        ):
            await loser.create_lease_group(ADMIN, [leader, sibling], idempotency_key="lose")
    finally:
        await other.close()
        await other.engine.dispose()

    await sqlite_repo.engine.dispose()  # Read durable state through a fresh connection.
    async with sqlite_repo.transaction() as tx:
        assert await tx.list_leases() == [winner]
        assert await tx.get_workload(gang.id) == gang
        assert (await tx.get_workload(single.id)).lease_id == winner.id
        assert [command.aggregate_id for command in await tx.list_outbox()] == [single.id]
        assert not await tx.list_events(org_id=gang.org_id)


async def test_concurrent_sqlite_reservation_cannot_commit_a_stale_calendar(sqlite_repo, monkeypatch):
    monkeypatch.setattr(shared, "utcnow", lambda: NOW)
    async with sqlite_repo.transaction() as tx:
        await tx.put_capacity_pool(POOL)
        await tx.put_cell(POOL.make_cell("west-1").model_copy(update={"state": rec.CellState.READY}))
        await tx.put_workload(job("window"))
        await tx.put_workload(job("winning-job"))
    loser = plane(sqlite_repo)
    other = SqlAlchemyRepository(create_sqlite_async_engine(sqlite_repo.engine.url.database))
    check = loser._check_booking

    async def interleave(*args, **kwargs):
        checked = await check(*args, **kwargs)
        await plane(other).create_reservation(
            ADMIN, **(CREATE | {"workload_id": "winning-job", "idempotency_key": "win"})
        )
        return checked

    monkeypatch.setattr(loser, "_check_booking", interleave)
    try:
        with pytest.raises(base.TransientRepositoryError, match="SQLite lock contention"):
            await loser.create_reservation(ADMIN, **CREATE)
    finally:
        await other.close()
        await other.engine.dispose()
    async with sqlite_repo.transaction() as tx:
        assert [row.workload_id for row in await tx.list_cell_reservations()] == ["winning-job"]
    with pytest.raises(ConflictError, match="conflicts"):
        await plane(sqlite_repo).create_reservation(ADMIN, **CREATE)


@pytest.fixture(params=["memory", "sqlite"])
def repo(request):
    return InMemoryRepository() if request.param == "memory" else request.getfixturevalue("sqlite_repo")


@pytest.mark.parametrize("count", [1, 2])
async def test_admission_clears_waiting_reclaim_markers_in_the_lease_commit(repo, count):
    svc = ControlPlaneService(repo)
    waiting = job("owner", cells=count).model_copy(
        update={"reclaim_deadline_at": rec.utcnow() + timedelta(minutes=5), "reclaim_requested_by": "bob"}
    )
    members = [_lease(waiting, f"member-{i}", f"west-{i}", i) for i in range(count)]
    async with repo.transaction() as tx:
        await tx.put_workload(waiting)
        for lease in members:
            await tx.put_cell(POOL.make_cell(lease.cell_id).model_copy(update={"state": rec.CellState.READY}))

    if count == 1:
        await svc.create_lease(ADMIN, members[0], idempotency_key="place")
    else:
        await svc.create_lease_group(ADMIN, members, idempotency_key="place")
    # No controller follow-up: the process can exit as soon as the lease is durable.
    async with repo.transaction() as tx:
        placed = await tx.get_workload(waiting.id)
        assert placed.state is rec.WorkloadState.LEASED
        assert placed.reclaim_deadline_at is None and placed.reclaim_requested_by is None


async def test_duplicate_insert_aborts_earlier_members_and_preserves_updates(repo):
    gang = job("gang", cells=2)
    leader = _lease(gang, "leader", "west-1")
    sibling = _lease(gang, "shared", "west-2", 1)
    winner = _lease(job("single"), "shared", "west-3")
    active = winner.model_copy(update={"state": rec.LeaseState.ACTIVE})
    async with repo.transaction() as tx:
        await tx.insert_lease(winner)
        await tx.put_lease(active)
    with pytest.raises(base.LeaseAlreadyExists):
        async with repo.transaction() as tx:
            await tx.insert_lease(leader)
            assert await tx.get_lease(leader.id) == leader
            await tx.insert_lease(sibling)
    async with repo.transaction() as tx:
        assert await tx.list_leases() == [active]


async def test_insert_cannot_skip_a_buffered_put_even_for_an_identical_lease(repo):
    lease = _lease(job("single"), "shared", "west-3")
    with pytest.raises(base.LeaseAlreadyExists):
        async with repo.transaction() as tx:
            await tx.put_lease(lease)
            await tx.insert_lease(lease)
    async with repo.transaction() as tx:
        assert not await tx.list_leases()
