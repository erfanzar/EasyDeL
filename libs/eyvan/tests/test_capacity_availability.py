# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""What a submitter is told about free cells and the queue before choosing hardware."""

from __future__ import annotations

from datetime import timedelta

import pytest
from test_candidate_zones import ZONES, _cell, _pool, _workload

from eyvan.records import (
    CellReservationRecord,
    CellState,
    LeaseRecord,
    LeaseState,
    Principal,
    ResourceGang,
    ResourceVector,
    Role,
    RoleGrant,
    utcnow,
)
from eyvan.server.persistence import InMemoryRepository
from eyvan.server.service import ControlPlaneService
from eyvan.server.service.errors import AuthorizationError

SCOPE = {"org_id": "acme", "project_id": "research"}


def _principal(role: Role = Role.PROJECT_OPERATOR, org: str = "acme") -> Principal:
    return Principal(subject="alice", grants=(RoleGrant(role=role, org_id=org, project_id="research"),))


async def _service(*, cells=(), leases=(), workloads=(), reservations=()) -> ControlPlaneService:
    repository = InMemoryRepository()
    await repository.open()
    async with repository.transaction() as tx:
        for zone in ZONES:
            await tx.put_capacity_pool(_pool(zone))
        for cell in cells:
            await tx.put_cell(cell)
        for workload in workloads:
            await tx.put_workload(workload)
        for lease in leases:
            await tx.insert_lease(lease)
        for reservation in reservations:
            await tx.put_cell_reservation(reservation)
    return ControlPlaneService(repository)


def _free(report) -> dict[str, int]:
    return {p.pool: sum(p.free_cells.values()) for p in report.pools}


@pytest.mark.asyncio
async def test_only_ready_cells_that_nobody_holds_count_as_free() -> None:
    """Every cell here except the first looks like capacity and could not take a new job."""

    now = utcnow()
    lease = LeaseRecord(
        id="lease-1",
        workload_id="wl-other",
        cell_id="leased",
        **SCOPE,
        state=LeaseState.ACTIVE,
        resources=ResourceGang(replicas=1, per_replica=ResourceVector(cpu=1.0)),
        generation=1,
        fencing_token="token-1",
        expires_at=now + timedelta(hours=1),
    )
    booking = CellReservationRecord(
        id="res-1",
        **SCOPE,
        owner="bob",
        workload_id="wl-booked",
        generation=1,
        pool_id=f"pool-{ZONES[0]}",
        template_fingerprint=_pool(ZONES[0]).template_fingerprint,
        cell_ids=("booked",),
        starts_at=now + timedelta(hours=1),
        ends_at=now + timedelta(hours=2),
        deadline=now + timedelta(hours=2),
        grace_seconds=60,
        created_by="root",
    )
    service = await _service(
        cells=[
            _cell("free", ZONES[0]),
            _cell("leased", ZONES[0]),
            _cell("booked", ZONES[0]),
            _cell("owned", ZONES[0], reserved_for="wl-other"),
            _cell("starting", ZONES[0], state=CellState.REGISTERING),
        ],
        leases=[lease],
        reservations=[booking],
    )

    report = await service.capacity_availability(_principal(), **SCOPE)

    assert _free(report) == {f"pool-{ZONES[0]}": 1, f"pool-{ZONES[1]}": 0, f"pool-{ZONES[2]}": 0}
    first = next(p for p in report.pools if p.pool == f"pool-{ZONES[0]}")
    assert first.free_cells == {1: 1}, "keyed by workers per cell, so a wider job is not told it fits"


@pytest.mark.asyncio
async def test_the_queue_counts_this_project_only_and_each_job_once() -> None:
    mine = _workload()
    theirs = mine.model_copy(update={"id": "wl-2", "project_id": "secret"})
    service = await _service(workloads=[mine, theirs])

    report = await service.capacity_availability(_principal(), **SCOPE)

    # The job accepts all three zones of one shape, which is still one job waiting.
    assert [(w.fleet, w.accelerator_type, w.workloads) for w in report.waiting] == [("research-fleet", "v6e-8", 1)]


@pytest.mark.asyncio
async def test_a_submitter_without_read_access_gets_no_queue() -> None:
    service = await _service(cells=[_cell("free", ZONES[0])], workloads=[_workload()])

    report = await service.capacity_availability(_principal(Role.PROJECT_SUBMITTER), **SCOPE)

    assert report.waiting is None
    assert _free(report)[f"pool-{ZONES[0]}"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("caller", (_principal(org="rival"), _principal(Role.PROJECT_VIEWER)))
async def test_only_someone_who_may_submit_here_can_ask(caller) -> None:
    service = await _service()

    with pytest.raises(AuthorizationError):
        await service.capacity_availability(caller, **SCOPE)
