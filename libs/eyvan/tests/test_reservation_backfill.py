# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""J03 offline qualification: simulated executor time, real planning, admission and settlement."""

from dataclasses import replace
from datetime import timedelta
from statistics import mean

import pytest
from test_reservations import ADMIN, CREATE, NOW, POOL, calendar, job, plane

from eyvan import records as rec
from eyvan.server.persistence import InMemoryRepository
from eyvan.server.service._control_plane import lease_settlement, shared
from eyvan.server.service.errors import ConflictError
from eyvan.server.service.reservation_calendar import EnforcedRelease

pytestmark = pytest.mark.fast

START = NOW + timedelta(hours=3)
HOLD = START - timedelta(minutes=10)
SHORT = EnforcedRelease(startup_seconds=120, runtime_limit_seconds=4800, cleanup_seconds=180)
PAIR = ("west-1", "west-2")


def _at(monkeypatch, now):
    monkeypatch.setattr(shared, "utcnow", lambda: now)
    monkeypatch.setattr(lease_settlement, "utcnow", lambda: now)


async def _book(monkeypatch, proof, *candidates, cells=("west-1",)):
    _at(monkeypatch, NOW)
    svc = plane(InMemoryRepository(), backfill_proof=proof)
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(POOL)
        for name in cells:
            await tx.put_cell(POOL.make_cell(name).model_copy(update={"state": rec.CellState.READY}))
        await tx.put_workload(job("window", cells=len(cells)))
        for candidate in candidates:
            await tx.put_workload(candidate)
    booking = {
        **CREATE,
        "cell_ids": cells,
        "starts_at": START,
        "deadline": START + timedelta(minutes=5),
        "ends_at": START + timedelta(minutes=30),
        "cold_start_seconds": 600,
        "best_effort": True,
    }
    receipt = await svc.create_reservation(ADMIN, **booking)
    assert receipt["hold_from"] == HOLD.isoformat()
    return svc


async def _leases(svc, placement):
    now = shared.utcnow()
    members = []
    async with svc.repository.transaction() as tx:
        wl = await tx.get_workload(placement.workload_id)
        for index, proposal in enumerate(placement.all_leases):
            cell = await tx.get_cell(proposal.cell_id)
            members.append(
                svc._lease_from_proposal(
                    wl,
                    proposal,
                    cell,
                    now + timedelta(hours=4),
                    created_at=now,
                    updated_at=now,
                    fencing_token=f"fence-{index}",
                    group_id=wl.id if len(placement.all_leases) > 1 else None,
                    group_index=index,
                )
            )
    return members


async def _replay(monkeypatch, proof):
    """Follow both short jobs through release, including post-window starts in the idle baseline."""
    jobs = {name: job(name) for name in ("short-a", "short-b")}
    svc = await _book(monkeypatch, proof, *jobs.values())
    delays = {}
    occupied = timedelta()
    # Identical reconciliation opportunities on both traces. Only the scheduler selects work.
    for minute in (0, 85, 170, 180, 210, 295):
        now = NOW + timedelta(minutes=minute)
        assert now >= shared.utcnow()
        _at(monkeypatch, now)
        plan = await svc.schedule_once(ADMIN)
        assert not plan.preemptions
        if now == HOLD:
            assert (await calendar(svc))[0]["status"] == "preparing"
            assert not plan.placements
        if now == START:
            assert [p.workload_id for p in plan.placements] == ["window"]
        if not plan.placements:
            continue
        (placement,) = plan.placements
        (proposal,) = await _leases(svc, placement)
        lease, replayed = await svc.create_lease(ADMIN, proposal, idempotency_key=placement.workload_id)
        assert not replayed and lease.cell_id == "west-1"
        name = lease.workload_id
        if name == "window":
            assert now == START and (await calendar(svc))[0]["status"] == "active"
        await svc.transition_workload(ADMIN, name, rec.WorkloadState.DISPATCHING)
        _at(monkeypatch, now + timedelta(seconds=SHORT.startup_seconds))
        await svc.transition_lease(ADMIN, lease.id, rec.LeaseState.ACTIVE)
        await svc.transition_workload(ADMIN, name, rec.WorkloadState.RUNNING)
        assert not (await svc.schedule_once(ADMIN)).placements
        # Fake executor releases after the entire slot, including dispatch and cleanup.
        _at(monkeypatch, now + timedelta(minutes=30 if name == "window" else 85))
        _, released, _ = await svc.settle_terminal_workload(ADMIN, name, rec.WorkloadState.SUCCEEDED)
        assert released.state is rec.LeaseState.RELEASED
        if name in jobs:
            delays[name] = (released.created_at - jobs[name].created_at).total_seconds() / 60
            if released.created_at < START:
                assert released.settled_at <= HOLD
                occupied += released.settled_at - released.created_at
    assert delays.keys() == jobs.keys()
    return sorted(delays.values()), occupied / (START - NOW)


async def test_two_sequential_backfills_without_delaying_the_reservation(monkeypatch):
    # Queue delay is submission to lease, utilization is whole-cell occupancy (not accelerator activity).
    idle, baseline = await _replay(monkeypatch, None)
    filled, utilization = await _replay(monkeypatch, lambda wl, cell: SHORT)
    assert idle == [210, 295] and filled == [0, 85]
    assert mean(idle) - mean(filled) == 210
    assert baseline == 0 and utilization == pytest.approx(170 / 180)


@pytest.mark.parametrize(
    "unsafe",
    [
        None,
        replace(SHORT, runtime_limit_seconds=None),
        replace(SHORT, runtime_limit_seconds=4801),
        replace(SHORT, startup_seconds=121),
        replace(SHORT, cleanup_seconds=181),
    ],
    ids=["no-proof", "unbounded", "runtime-overrun", "startup-overrun", "cleanup-overrun"],
)
async def test_one_second_estimate_cannot_replace_or_extend_release_proof(monkeypatch, unsafe):
    candidate = job("optimistic")
    spec = candidate.spec.model_copy(update={"estimated_duration_seconds": 1})
    candidate = candidate.model_copy(update={"spec": spec})
    bound = SHORT
    svc = await _book(monkeypatch, lambda wl, cell: bound, candidate)
    _at(monkeypatch, HOLD - timedelta(minutes=85))
    (placement,) = (await svc.schedule_once(ADMIN)).placements
    assert placement.workload_id == candidate.id
    (stale,) = await _leases(svc, placement)
    # The 120s startup + 4800s runtime + 180s cleanup fit exactly. Withdraw that evidence before commit.
    bound = unsafe
    assert not (await svc.schedule_once(ADMIN)).placements
    with pytest.raises(ConflictError):
        await svc.create_lease(ADMIN, stale, idempotency_key="stale")
    async with svc.repository.transaction() as tx:
        assert not await tx.list_leases()
        assert (await tx.get_workload(candidate.id)).state is rec.WorkloadState.PENDING


async def test_backfill_requires_proof_for_every_gang_member_at_commit(monkeypatch):
    proofs = dict.fromkeys(PAIR, SHORT)
    svc = await _book(monkeypatch, lambda wl, cell: proofs.get(cell.id), job("gang", cells=2), cells=PAIR)
    (placement,) = (await svc.schedule_once(ADMIN)).placements
    assert placement.workload_id == "gang"
    members = await _leases(svc, placement)
    assert {m.cell_id for m in members} == set(PAIR)
    del proofs[members[1].cell_id]
    assert not (await svc.schedule_once(ADMIN)).placements
    with pytest.raises(ConflictError):
        await svc.create_lease_group(ADMIN, members, idempotency_key="missing-proof")
    async with svc.repository.transaction() as tx:
        assert not await tx.list_leases()
    proofs[members[1].cell_id] = SHORT
    committed, replayed = await svc.create_lease_group(ADMIN, members, idempotency_key="complete")
    assert not replayed and {m.cell_id for m in committed} == set(PAIR)
    assert (await calendar(svc))[0]["status"] == "booked"


async def test_cannot_commit_just_the_leader_of_a_backfill_gang(monkeypatch):
    svc = await _book(monkeypatch, lambda wl, cell: SHORT, job("gang", cells=2), cells=PAIR)
    (placement,) = (await svc.schedule_once(ADMIN)).placements
    leader, _ = await _leases(svc, placement)
    with pytest.raises(ConflictError):
        await svc.create_lease(ADMIN, leader.model_copy(update={"group_id": None}), idempotency_key="partial")
    async with svc.repository.transaction() as tx:
        assert not await tx.list_leases()
        assert (await tx.get_workload("gang")).state is rec.WorkloadState.PENDING


@pytest.mark.parametrize("slow_cell", [None, replace(SHORT, startup_seconds=121), replace(SHORT, cleanup_seconds=181)])
async def test_mixed_gang_needs_release_evidence_for_the_slowest_sibling(monkeypatch, slow_cell):
    proofs = dict.fromkeys(PAIR, SHORT)
    svc = await _book(monkeypatch, lambda wl, cell: proofs.get(cell.id), job("mixed", cells=2))
    async with svc.repository.transaction() as tx:
        await tx.put_cell(POOL.make_cell(PAIR[1]).model_copy(update={"state": rec.CellState.READY}))
    _at(monkeypatch, HOLD - timedelta(minutes=85))
    (placement,) = (await svc.schedule_once(ADMIN)).placements
    members = await _leases(svc, placement)
    proofs[PAIR[1]] = slow_cell
    assert not (await svc.schedule_once(ADMIN)).placements
    with pytest.raises(ConflictError):
        await svc.create_lease_group(ADMIN, members, idempotency_key="slow-sibling")


async def test_individually_safe_bounds_must_also_cover_joint_gang_startup_and_cleanup(monkeypatch):
    proofs = {
        PAIR[0]: replace(SHORT, startup_seconds=121, cleanup_seconds=179),
        PAIR[1]: SHORT,
    }
    svc = await _book(monkeypatch, lambda wl, cell: proofs[cell.id], job("gang", cells=2), cells=PAIR)
    _at(monkeypatch, HOLD - timedelta(minutes=85))
    assert not (await svc.schedule_once(ADMIN)).placements


async def test_schedulerless_restart_does_not_dispatch_over_an_overrun(monkeypatch):
    svc = await _book(monkeypatch, lambda wl, cell: SHORT, job("short"))
    (early,) = (await svc.schedule_once(ADMIN)).placements
    (backfill,) = await _leases(svc, early)
    _at(monkeypatch, START)
    (owner,) = (await svc.schedule_once(ADMIN)).placements
    (stale,) = await _leases(svc, owner)
    async with svc.repository.transaction() as tx:
        await tx.put_lease(backfill.model_copy(update={"state": rec.LeaseState.ACTIVE}))
    svc.scheduler = None
    with pytest.raises(ConflictError):
        await svc.create_lease(ADMIN, stale, idempotency_key="overrun")
    async with svc.repository.transaction() as tx:
        assert [ls.id for ls in await tx.list_leases()] == [backfill.id]
        assert not await tx.list_outbox()
        assert (await tx.get_workload("window")).state is rec.WorkloadState.PENDING


async def test_schedulerless_gang_cannot_overwrite_an_overrun_on_another_cell(monkeypatch):
    svc = await _book(monkeypatch, lambda wl, cell: SHORT, job("short"))
    (early,) = (await svc.schedule_once(ADMIN)).placements
    (backfill,) = await _leases(svc, early)
    incumbent = backfill.model_copy(update={"state": rec.LeaseState.ACTIVE})
    _at(monkeypatch, START)
    (owner,) = (await svc.schedule_once(ADMIN)).placements
    (reserved,) = await _leases(svc, owner)
    async with svc.repository.transaction() as tx:
        running = job("short").model_copy(update={"state": rec.WorkloadState.RUNNING, "lease_id": incumbent.id})
        await tx.put_workload(running)
        await tx.put_lease(incumbent)
        await tx.put_workload(job("gang", cells=2))
        for name in ("west-2", "west-3"):
            await tx.put_cell(POOL.make_cell(name).model_copy(update={"state": rec.CellState.READY}))
    (gang,) = (await svc.schedule_once(ADMIN)).placements
    leader, sibling = await _leases(svc, gang)
    assert {leader.cell_id, sibling.cell_id} == {"west-2", "west-3"}
    svc.scheduler = None
    collision = sibling.model_copy(update={"id": incumbent.id})
    with pytest.raises(ConflictError, match="lease identifier"):
        await svc.create_lease_group(ADMIN, [leader, collision], idempotency_key="collision")
    with pytest.raises(ConflictError, match="occupied"):
        await svc.create_lease(ADMIN, reserved, idempotency_key="still-occupied")
    async with svc.repository.transaction() as tx:
        assert await tx.list_leases() == [incumbent]
        assert not await tx.list_outbox()
        assert (await tx.get_workload("gang")).state is rec.WorkloadState.PENDING
    group, replayed = await svc.create_lease_group(ADMIN, [leader, sibling], idempotency_key="collision")
    assert not replayed
    assert await svc.create_lease_group(ADMIN, [leader, sibling], idempotency_key="collision") == (group, True)


@pytest.mark.parametrize("minute", [186, 211])
async def test_calendar_release_does_not_free_an_occupied_cell_without_a_scheduler(monkeypatch, minute):
    svc = await _book(monkeypatch, lambda wl, cell: SHORT, job("short"))
    (early,) = (await svc.schedule_once(ADMIN)).placements
    (backfill,) = await _leases(svc, early)
    _at(monkeypatch, NOW + timedelta(minutes=minute))
    async with svc.repository.transaction() as tx:
        await tx.put_workload(job("unrelated"))
        await tx.put_workload(job("short").model_copy(update={"state": rec.WorkloadState.RUNNING}))
    (later,) = (await svc.schedule_once(ADMIN)).placements
    assert later.workload_id == "unrelated"
    (stale,) = await _leases(svc, later)
    incumbent = backfill.model_copy(update={"state": rec.LeaseState.ACTIVE})
    async with svc.repository.transaction() as tx:
        await tx.put_lease(incumbent)
    svc.scheduler = None
    with pytest.raises(ConflictError):
        await svc.create_lease(ADMIN, stale, idempotency_key="stale-unrelated")
    async with svc.repository.transaction() as tx:
        assert await tx.list_leases() == [incumbent]
        assert not await tx.list_outbox()
        assert (await tx.get_workload("unrelated")).state is rec.WorkloadState.PENDING


@pytest.mark.parametrize("state", [rec.LeaseState.EXPIRED, rec.LeaseState.RELEASED])
async def test_gang_cannot_dispatch_with_a_terminal_sibling(monkeypatch, state):
    svc = await _book(monkeypatch, lambda wl, cell: SHORT, job("gang", cells=2), cells=PAIR)
    (placement,) = (await svc.schedule_once(ADMIN)).placements
    leader, sibling = await _leases(svc, placement)
    with pytest.raises(ConflictError):
        await svc.create_lease_group(ADMIN, [leader, sibling.model_copy(update={"state": state})], idempotency_key="bad")
    async with svc.repository.transaction() as tx:
        assert not await tx.list_leases() and not await tx.list_outbox()
        assert (await tx.get_workload("gang")).state is rec.WorkloadState.PENDING


@pytest.mark.parametrize("target", [rec.LeaseState.EXPIRED, rec.LeaseState.RELEASED])
async def test_direct_lease_transition_cannot_bypass_confirmed_settlement(monkeypatch, target):
    svc = await _book(monkeypatch, lambda wl, cell: SHORT, job("short"))
    (placement,) = (await svc.schedule_once(ADMIN)).placements
    (lease,) = await _leases(svc, placement)
    await svc.create_lease(ADMIN, lease, idempotency_key="short")
    await svc.transition_workload(ADMIN, "short", rec.WorkloadState.DISPATCHING)
    await svc.transition_lease(ADMIN, lease.id, rec.LeaseState.ACTIVE)
    await svc.transition_workload(ADMIN, "short", rec.WorkloadState.RUNNING)
    with pytest.raises(ConflictError):
        await svc.transition_lease(ADMIN, lease.id, target)
    _at(monkeypatch, START)
    assert not (await svc.schedule_once(ADMIN)).placements
    _, released, _ = await svc.settle_terminal_workload(ADMIN, "short", rec.WorkloadState.SUCCEEDED)
    assert released.state is rec.LeaseState.RELEASED
    assert [p.workload_id for p in (await svc.schedule_once(ADMIN)).placements] == ["window"]


async def test_reservation_cannot_substitute_a_ready_spare_for_a_lost_member(monkeypatch):
    svc = await _book(monkeypatch, lambda wl, cell: SHORT, cells=PAIR)
    async with svc.repository.transaction() as tx:
        await tx.put_cell(POOL.make_cell("west-0").model_copy(update={"state": rec.CellState.READY}))
    assert not (await svc.schedule_once(ADMIN)).placements
    _at(monkeypatch, START)
    (placement,) = (await svc.schedule_once(ADMIN)).placements
    members = await _leases(svc, placement)
    assert {m.cell_id for m in members} == set(PAIR)
    async with svc.repository.transaction() as tx:
        lost = await tx.get_cell(members[1].cell_id)
        await tx.put_cell(lost.model_copy(update={"state": rec.CellState.UNAVAILABLE}))
    assert not (await svc.schedule_once(ADMIN)).placements
    substitute = members[1].model_copy(update={"cell_id": "west-0"})
    with pytest.raises(ConflictError):
        await svc.create_lease_group(ADMIN, [members[0], substitute], idempotency_key="substitute")
    async with svc.repository.transaction() as tx:
        assert not await tx.list_leases()
    assert (await calendar(svc))[0]["status"] == "ready"
