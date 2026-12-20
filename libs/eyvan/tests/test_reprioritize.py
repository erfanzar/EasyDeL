# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Queue-only priority changes must not rewrite a submission or authorize a stale lease."""

from datetime import UTC, datetime, timedelta

import pytest
from test_governance_auto_reclaim import ADMIN, BOB, _tpu_pool, _tpu_spec

from eyvan import records as rec
from eyvan.server.persistence import InMemoryRepository
from eyvan.server.service import ControlPlaneService
from eyvan.server.service._control_plane import shared
from eyvan.server.service.errors import AuthorizationError, ConflictError, InputError
from eyvan.server.service.scheduling import CoreSchedulingService

SCOPE = {"org_id": "acme", "project_id": "research"}
NOW = datetime(2026, 12, 19, 12, tzinfo=UTC)
END = NOW + timedelta(hours=1)
CHANGE = {"band": "interactive", "intra_band_priority": 100, "reason": "deadline", "expires_at": END}
FENCE = {"expected_revision": 0, "expected_generation": 1, "idempotency_key": "change"}


@pytest.fixture(params=[False, True], ids=["python", "native"])
async def queue(monkeypatch, request):
    monkeypatch.setattr(shared, "utcnow", lambda: NOW)
    if request.param:
        pytest.importorskip("eyvancore")
    svc = ControlPlaneService(InMemoryRepository(), scheduler=CoreSchedulingService(use_native=request.param))
    async with svc.repository.transaction() as tx:
        pool = _tpu_pool("west/train")
        await tx.put_capacity_pool(pool)
        await tx.put_cell(pool.make_cell("train-0").model_copy(update={"state": rec.CellState.READY}))
        jobs = []
        for name, value in (("first", 20), ("second", 10)):
            spec = _tpu_spec(name).model_copy(
                update={"intra_band_priority": value, "priority_band": rec.PriorityBand.INTERACTIVE}
            )
            job = rec.WorkloadRecord(id=name, spec=spec, created_by=BOB.subject, created_at=NOW, **SCOPE)
            await tx.put_workload(job)
            jobs.append(job)
    return svc, *jobs


async def proposal(svc, job):
    (placement,) = (await svc.schedule_once(ADMIN)).placements
    assert placement.workload_id == job.id
    async with svc.repository.transaction() as tx:
        cell = await tx.get_cell(placement.lease.cell_id)
    return svc._lease_from_proposal(job, placement.lease, cell, END, fencing_token="fence")


async def test_live_change_replay_expiry_and_concurrent_lease(queue, monkeypatch):
    svc, first, second = queue
    stale = await proposal(svc, first)
    review = await svc.preview_priority_change(ADMIN, second.id, **CHANGE)
    assert review["revision"] == 0 and review["current"]["intra_band_priority"] == 10
    assert await svc.get_workload(ADMIN, second.id) == second
    applied = await svc.reprioritize_workload(ADMIN, second.id, **CHANGE, **FENCE)
    assert applied["revision"] == 1 and not applied["replayed"]
    stored = await svc.get_workload(ADMIN, second.id)
    assert stored.spec == second.spec and stored.generation == second.generation
    assert rec.WorkloadRecord.model_validate_json(stored.model_dump_json()) == stored
    assert stored.priority_change.actor == ADMIN.subject
    assert "priority_change" not in first.model_dump(mode="json")
    with pytest.raises(ConflictError):
        await svc.create_lease(ADMIN, stale, idempotency_key="stale")
    promoted = await proposal(svc, second)
    with pytest.raises(ConflictError, match="revision"):
        await svc.reprioritize_workload(ADMIN, second.id, **CHANGE, **(FENCE | {"idempotency_key": "new"}))
    with pytest.raises(ConflictError, match="different request"):
        await svc.reprioritize_workload(ADMIN, second.id, **(CHANGE | {"reason": "another"}), **FENCE)
    monkeypatch.setattr(shared, "utcnow", lambda: END)
    with pytest.raises(ConflictError):
        await svc.create_lease(ADMIN, promoted, idempotency_key="expired")
    assert (await svc.reprioritize_workload(ADMIN, second.id, **CHANGE, **FENCE)) == applied | {"replayed": True}
    current = await proposal(svc, first)
    await svc.create_lease(ADMIN, current, idempotency_key="current")
    with pytest.raises(ConflictError, match="pending"):
        await svc.reprioritize_workload(
            ADMIN, first.id, **(CHANGE | {"expires_at": None}), **(FENCE | {"idempotency_key": "late"})
        )
    assert (await svc.get_workload(ADMIN, first.id)).state is rec.WorkloadState.LEASED


async def test_permission_project_ceiling_and_scope(queue):
    svc, _, second = queue
    with pytest.raises(AuthorizationError):
        await svc.reprioritize_workload(BOB, second.id, **CHANGE, **FENCE)
    with pytest.raises(AuthorizationError):
        await svc.preview_priority_change(ADMIN, second.id, expected_scope=("different", "research"), **CHANGE)
    with pytest.raises(ConflictError, match="generation"):
        await svc.reprioritize_workload(ADMIN, second.id, **CHANGE, **(FENCE | {"expected_generation": 2}))
    async with svc.repository.transaction() as tx:
        await tx.put_policy(rec.PolicyRecord(**SCOPE, updated_by="admin", max_priority=25))
    with pytest.raises(InputError, match="priority"):
        await svc.reprioritize_workload(ADMIN, second.id, **CHANGE, **FENCE)
    assert await svc.get_workload(ADMIN, second.id) == second


@pytest.mark.parametrize(
    "patch",
    [
        {"band": "spot"},
        {"band": "debug"},
        {"band": "short"},
        {"reason": " "},
        {"intra_band_priority": True},
        {"expires_at": NOW},
    ],
)
async def test_invalid_or_unbounded_change(queue, patch):
    svc, _, second = queue
    with pytest.raises(InputError):
        await svc.preview_priority_change(ADMIN, second.id, **(CHANGE | patch))


async def test_aged_request_precedes_newer_same_band_within_principal(queue):
    svc, first, second = queue
    old = second.model_copy(update={"created_at": NOW - timedelta(hours=2)})
    async with svc.repository.transaction() as tx:
        await tx.put_workload(old)
    await proposal(svc, old)
    assert await svc.get_workload(ADMIN, first.id) == first


async def test_competitor_ages_while_lease_proposal_is_in_flight(queue, monkeypatch):
    svc, first, second = queue
    almost_aged = second.model_copy(update={"created_at": NOW - timedelta(seconds=3599)})
    async with svc.repository.transaction() as tx:
        await tx.put_workload(almost_aged)
    stale = await proposal(svc, first)
    monkeypatch.setattr(shared, "utcnow", lambda: NOW + timedelta(seconds=2))
    await proposal(svc, almost_aged)
    with pytest.raises(ConflictError):
        await svc.create_lease(ADMIN, stale, idempotency_key="stale-after-aging")
