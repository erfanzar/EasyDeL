# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""A reservation is never authority to interrupt a running workload."""

from datetime import timedelta

import pytest
from test_governance_auto_reclaim import ADMIN, _blocked_owner, _tpu_spec
from test_group_lease_lifecycle import _preemption
from test_reclaim import FailedCheckpointAgent, _reclaim_commands, _running, _workload
from test_reservation_persistence import _reservation
from test_reservations import CREATE, NOW, POOL, SCOPE, START, job

from eyvan import records as rec
from eyvan.server.persistence import InMemoryRepository
from eyvan.server.service._control_plane import shared
from eyvan.server.service.errors import ConflictError

pytestmark = pytest.mark.fast


def _hold(cell_id):
    return _reservation(
        **SCOPE,
        cell_ids=(cell_id,),
        starts_at=START,
        ends_at=START + timedelta(hours=1),
        deadline=START + timedelta(minutes=5),
    )


async def _book(service, workload_id):
    service.reservations_enabled = True
    async with service.repository.transaction() as tx:
        await tx.put_capacity_pool(POOL)
        await tx.put_cell(POOL.make_cell("west-1").model_copy(update={"state": rec.CellState.READY}))
    await service.create_reservation(ADMIN, **(CREATE | {"workload_id": workload_id}))
    service.reservations_enabled = False  # Existing holds must survive disabling new bookings.


@pytest.mark.parametrize("when", [NOW, START, START + timedelta(seconds=300)], ids=["booked", "ready", "no-show"])
async def test_claimant_never_requests_borrower_reclaim(monkeypatch, when):
    repo, service, controller, victim, owner, result = await _blocked_owner()
    monkeypatch.setattr(shared, "utcnow", lambda: NOW)
    await _book(service, owner.id)
    monkeypatch.setattr(shared, "utcnow", lambda: when)

    async def unexpected_plan(*args, **kwargs):
        pytest.fail("a reserved job must not even select borrowers")

    monkeypatch.setattr(service, "plan_reclaim_for", unexpected_plan)
    assert not await controller._auto_reclaim_for_infeasible_owners(result)
    assert not await _reclaim_commands(repo)
    assert (await _workload(repo, victim.id)).state is rec.WorkloadState.RUNNING
    assert (await _workload(repo, owner.id)).reclaim_deadline_at is None


@pytest.mark.parametrize("width,timing", [(1, "before_preview"), (2, "before_preview"), (1, "during_confirmation")])
async def test_team_reclaim_respects_every_held_cell(monkeypatch, width, timing):
    repo, service, _, victim = await _running(FailedCheckpointAgent(), cell_group_count=width)
    service.governance_enabled = True
    monkeypatch.setattr(shared, "utcnow", lambda: NOW)
    owner = rec.Principal(subject="bob")
    hold = _hold(f"cell-{width - 1}")
    async with repo.transaction() as tx:
        await tx.put_user(
            rec.UserRecord(subject="bob", email="bob@example.com", created_by="admin", guaranteed_tpu_units=8)
        )
        session = type(tx)
    preview = await service.plan_reclaim_for(owner, tpu_units=8)
    assert preview.victims == (victim.id,)
    if timing == "before_preview":
        async with repo.transaction() as tx:
            await tx.put_cell_reservation(hold)
        assert not (await service.plan_reclaim_for(owner, tpu_units=8)).allowed
    else:
        assert preview.checkpoint_ready and preview.can_requeue
        get_cell = session.get_cell

        async def booking_wins_cell_lock(tx, cell_id):
            if cell_id in hold.cell_ids:
                await tx.put_cell_reservation(hold)
            return await get_cell(tx, cell_id)

        monkeypatch.setattr(session, "get_cell", booking_wins_cell_lock)
    with pytest.raises(ConflictError):
        await service.reclaim_borrowed(
            owner, tpu_units=8, reason="training", idempotency_key="confirm", preview_id=preview.preview_id
        )
    assert (await _workload(repo, victim.id)).state is rec.WorkloadState.RUNNING
    assert not await _reclaim_commands(repo)


async def test_reclaim_must_not_release_a_held_gang_sibling(monkeypatch):
    repo, service, controller, victim = await _running(FailedCheckpointAgent(), cell_group_count=2)
    service.governance_enabled = True
    monkeypatch.setattr(shared, "utcnow", lambda: NOW)
    owner = job("owner").model_copy(update={"spec": _tpu_spec("owner", tpu=8, accelerator_type=None)})
    async with repo.transaction() as tx:
        await tx.put_user(
            rec.UserRecord(subject="bob", email="bob@example.com", created_by="admin", guaranteed_tpu_units=8)
        )
        await tx.put_workload(owner)
        # The owner fits on cell-0 alone. Reclaim would stop the borrower on both cells.
        await tx.put_cell_reservation(_hold("cell-1"))
    result = await service.schedule_once(ADMIN)
    assert [f.workload_id for f in result.infeasibilities] == [owner.id]
    assert not await controller._auto_reclaim_for_infeasible_owners(result)
    assert (await _workload(repo, victim.id)).state is rec.WorkloadState.RUNNING
    assert not await _reclaim_commands(repo)


@pytest.mark.parametrize("reserved_target", [True, False])
async def test_old_proposal_revalidated_against_current_window(monkeypatch, reserved_target):
    repo, service, controller, victim, owner, _ = await _blocked_owner()
    monkeypatch.setattr(shared, "utcnow", lambda: NOW)
    async with repo.transaction() as tx:
        urgent = owner.spec.model_copy(update={"priority_band": rec.PriorityBand.PRODUCTION})
        await tx.put_workload(owner.model_copy(update={"spec": urgent}))
    (plan,) = (await service.schedule_once(ADMIN)).preemptions
    async with repo.transaction() as tx:
        await tx.put_workload(job("window"))
    await _book(service, owner.id if reserved_target else "window")
    if reserved_target:
        # The booked cell goes away, leaving only the stale plan's victim. No substitution.
        async with repo.transaction() as tx:
            cell = await tx.get_cell("west-1")
            await tx.put_cell(cell.model_copy(update={"state": rec.CellState.UNAVAILABLE}))
    await controller._commit_preemption(plan)
    async with repo.transaction() as tx:
        commands = [c for c in await tx.list_outbox() if c.topic == "workload.preempt"]
        if reserved_target:
            assert not commands
            assert (await tx.get_workload(victim.id)).state is rec.WorkloadState.RUNNING
        else:
            # Someone else's empty but held cell is not an alternative to this valid plan.
            assert len(commands) == 1


async def test_scheduler_does_not_propose_preempting_a_held_gang_sibling(monkeypatch):
    repo = InMemoryRepository()
    controller, command = await _preemption(repo)
    monkeypatch.setattr(shared, "utcnow", lambda: NOW)
    sibling = next(v.cell_id for v in controller._preemption_victims(command) if v.cell_id != command.payload["cell_id"])
    async with repo.transaction() as tx:
        jobs = await tx.list_workloads()
        cells = await tx.list_cells()
        leases = await tx.list_leases()
        await tx.put_cell_reservation(_hold(sibling))
        calendar = await controller.service._reservation_calendar(tx)
    scheduler = controller.service.scheduler
    assert scheduler.schedule(jobs, cells, leases=leases).preemptions
    assert not scheduler.schedule(jobs, cells, leases=leases, calendar=calendar).preemptions


async def test_dispatch_rolls_back_proposed_plan_if_another_victim_cell_is_held(monkeypatch):
    repo = InMemoryRepository()
    controller, command = await _preemption(repo)
    monkeypatch.setattr(shared, "utcnow", lambda: NOW)
    sibling = next(v.cell_id for v in controller._preemption_victims(command) if v.cell_id != command.payload["cell_id"])
    async with repo.transaction() as tx:
        await tx.put_cell_reservation(_hold(sibling))
    assert await controller._prepare_preemption_plan(command) is None
    async with repo.transaction() as tx:
        assert (await tx.get_workload("priority")).preemption_id is None
        assert (await tx.get_workload("victim")).state is rec.WorkloadState.RUNNING
        assert all(lease.state is rec.LeaseState.ACTIVE for lease in await tx.list_leases())
