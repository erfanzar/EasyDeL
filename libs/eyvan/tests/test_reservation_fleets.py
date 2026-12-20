# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""A booking survives operator and autoscaler mutations, including stale plans."""

from datetime import timedelta

import pytest
from test_controller import FakeAgent
from test_governance_auto_reclaim import ADMIN, _tpu_pool
from test_reservations import CREATE, NOW, POOL, START, job, plane
from test_reservations import service as service

from eyvan import records as rec
from eyvan.server.controller import CapacityApplySuperseded, EyvanController, fleets
from eyvan.server.service._control_plane import shared
from eyvan.server.service.errors import ConflictError


@pytest.fixture
async def booked(service, monkeypatch):
    monkeypatch.setattr(fleets, "utcnow", lambda: shared.utcnow())
    async with service.repository.transaction() as tx:
        await tx.put_capacity_pool(POOL.model_copy(update={"idle_timeout_s": 0, "shrink_stabilization_s": 0}))
    await service.create_reservation(ADMIN, **CREATE)
    return plane(service.repository, enabled=False)


@pytest.mark.parametrize("action", ["drain", "delete", "force", "upsert", "recreate"])
async def test_cell_mutations_cannot_break_future_hold(booked, action):
    async with booked.repository.transaction() as tx:
        cell = await tx.get_cell("west-1")
        if action == "recreate":
            cell = cell.model_copy(update={"state": rec.CellState.UNAVAILABLE})
            await tx.put_cell(cell)
    with pytest.raises(ConflictError, match="reserved"):
        if action == "drain":
            await booked.drain_cell(ADMIN, cell.id, idempotency_key=action)
        elif action == "upsert":
            await booked.upsert_cell(ADMIN, cell.model_copy(update={"labels": {}}), idempotency_key=action)
        elif action == "recreate":
            await booked.recreate_cell(ADMIN, cell.id, expected_generation=cell.generation, idempotency_key=action)
        else:
            await booked.delete_cell(ADMIN, cell.id, force=action == "force", idempotency_key=action)
    async with booked.repository.transaction() as tx:
        assert await tx.get_cell(cell.id) == cell


@pytest.mark.parametrize("action", ["pool", "fleet", "script", "upsert", "omit", "sharing", "template"])
async def test_reserved_pool_cannot_be_disabled_or_changed(booked, action):
    before = await booked.get_capacity_pool(ADMIN, pool_id=POOL.id)
    sibling = _tpu_pool("west/other")
    with pytest.raises(ConflictError, match="reserved"):
        if action == "pool":
            await booked.disable_capacity_pool(ADMIN, POOL.id, idempotency_key=action)
        elif action == "fleet":
            await booked.disable_fleet(ADMIN, "west", idempotency_key=action)
        elif action == "script":
            await booked.set_fleet_init_script(ADMIN, "west", "echo hello", idempotency_key=action)
        elif action == "upsert":
            await booked.upsert_capacity_pool(ADMIN, before.model_copy(update={"max_cells": 0}), idempotency_key=action)
        else:
            change = {"chip_sharing": True} if action == "sharing" else {"agent_endpoint": "http://other:8090"}
            pools = [sibling] if action == "omit" else [sibling, before.model_copy(update=change)]
            await booked.apply_fleet(ADMIN, "west", pools, idempotency_key=action)
    assert await booked.list_capacity_pools(ADMIN) == [before]
    # A no-op declaration of the held pool must not freeze unrelated capacity.
    pools, _ = await booked.apply_fleet(ADMIN, "west", [sibling, before], idempotency_key="add")
    assert {p.id for p in pools} == {sibling.id, before.id}


@pytest.mark.parametrize("when", [NOW, START, START + timedelta(seconds=300)])
async def test_no_replacement_for_lost_capacity_even_after_no_show(booked, monkeypatch, when):
    monkeypatch.setattr(shared, "utcnow", lambda: when)
    async with booked.repository.transaction() as tx:
        cell = await tx.get_cell("west-1")
        await tx.put_cell(cell.model_copy(update={"state": rec.CellState.UNAVAILABLE}))
    controller = EyvanController(booked.repository, booked)
    result = await controller.reconcile_capacity_pools_once()
    assert not result["launched"]
    if when <= START:
        assert not result["drained"]
    else:
        assert result["drained"] == 1
    async with booked.repository.transaction() as tx:
        assert len(await tx.list_cells()) == 1


async def test_future_hold_is_not_idle_or_warm_supply_for_other_demand(booked):
    controller = EyvanController(booked.repository, booked)
    assert await controller.reconcile_capacity_pools_once() == {"launched": 0, "drained": 0, "deleted": 0}
    async with booked.repository.transaction() as tx:
        cell = await tx.get_cell("west-1")
        assert cell.state is rec.CellState.READY and cell.idle_since is None
        other = job("ahead")
        spec = other.spec.model_copy(update={"required_labels": {rec.POOL_LABEL: POOL.id}})
        await tx.put_workload(other.model_copy(update={"spec": spec}))
    assert (await controller.reconcile_capacity_pools_once())["launched"] == 1
    async with booked.repository.transaction() as tx:
        assert await tx.get_cell(cell.id) == cell
        assert [c.autoscale_request_workload_id for c in await tx.list_cells() if c.id != cell.id] == [other.id]


@pytest.mark.parametrize("late", [False, True])
async def test_stale_autoscale_launch_rechecks_booking_in_write_transaction(service, monkeypatch, late):
    # The plan is already in hand when a booking beats it to the workload lock.
    proposed = POOL.make_cell("stale", autoscale_request_workload_id="window")
    await service.create_reservation(ADMIN, **CREATE)
    if late:
        monkeypatch.setattr(shared, "utcnow", lambda: START + timedelta(seconds=300))
    with pytest.raises(ConflictError, match="reserv"):
        await plane(service.repository, enabled=False).upsert_cell(ADMIN, proposed, idempotency_key="stale")
    async with service.repository.transaction() as tx:
        assert await tx.get_cell("stale") is None


@pytest.mark.parametrize("recreate", [True, False])
async def test_speculative_recovery_cannot_substitute_for_reserved_cell(booked, recreate):
    cell = POOL.make_cell("loser", autoscale_request_workload_id="window")
    if recreate:
        cell = cell.model_copy(update={"state": rec.CellState.UNAVAILABLE})
    async with booked.repository.transaction() as tx:
        await tx.put_cell(cell)
    with pytest.raises(ConflictError, match="reserv"):
        if recreate:
            await booked.recreate_cell(ADMIN, cell.id, expected_generation=cell.generation, idempotency_key="retry")
        else:
            await booked.requeue_unprovisioned_cell(ADMIN, cell.id, expected_generation=cell.generation)


async def test_reconciler_does_not_requeue_an_unstarted_losing_request(booked):
    cell = POOL.make_cell("loser", autoscale_request_workload_id="window")
    async with booked.repository.transaction() as tx:
        await tx.put_cell(cell)
    controller = EyvanController(booked.repository, booked)
    await controller.reconcile_capacity_pools_once()
    async with booked.repository.transaction() as tx:
        stored = await tx.get_cell(cell.id)
        assert stored.state is rec.CellState.DRAINING
        assert stored.availability == cell.availability
        assert not await tx.list_outbox_for_aggregates("cell", {cell.id: stored.generation}, topic="capacity.apply")


async def test_queued_apply_may_start_only_for_exact_cold_hold(service):
    cold = POOL.make_cell("west-1", autoscale_request_workload_id="window")
    loser = POOL.make_cell("loser", autoscale_request_workload_id="window")
    async with service.repository.transaction() as tx:
        await tx.put_cell(cold)
        await tx.put_cell(loser)
    await service.create_reservation(ADMIN, **CREATE, best_effort=True, cold_start_seconds=60)
    controller = EyvanController(service.repository, service)
    async with service.repository.transaction() as tx:
        await controller._require_current_pool_template(tx, cold)
        with pytest.raises(CapacityApplySuperseded, match="reserved"):
            await controller._require_current_pool_template(tx, loser)


@pytest.mark.parametrize("late", [False, True])
async def test_reviewed_cold_hold_can_dispatch_only_its_original_request(service, monkeypatch, late):
    owner = job("window")
    labels = {rec.POOL_LABEL: POOL.id, rec.POOL_TEMPLATE_LABEL: POOL.template_fingerprint}
    spec = owner.spec.model_copy(update={"required_labels": labels})
    async with service.repository.transaction() as tx:
        await tx.put_workload(owner.model_copy(update={"spec": spec, "resolved_pool_id": POOL.id}))
        cell = await tx.get_cell("west-1")
        await tx.put_cell(cell.model_copy(update={"state": rec.CellState.DELETED}))
    cold = POOL.make_cell("west-1", autoscale_request_workload_id=owner.id)
    await service.upsert_cell(ADMIN, cold, idempotency_key="launch")
    await service.create_reservation(ADMIN, **CREATE, best_effort=True, cold_start_seconds=60)
    if late:
        monkeypatch.setattr(shared, "utcnow", lambda: START + timedelta(seconds=300))
    restarted = plane(service.repository, enabled=False)
    agent = FakeAgent()
    controller = EyvanController(restarted.repository, restarted, agent_factory=lambda _: agent)
    await controller.dispatch_outbox_once()
    await controller.close()
    assert [cid for cid, _ in agent.capacity_requests] == ([] if late else [cold.id])
    assert not (await restarted.schedule_once(ADMIN)).placements


async def test_idle_plan_loses_to_booking_before_commit(service, monkeypatch):
    async with service.repository.transaction() as tx:
        await tx.put_capacity_pool(POOL.model_copy(update={"idle_timeout_s": 0, "shrink_stabilization_s": 0}))
        await tx.put_workload(job("window").model_copy(update={"schedulable": False}))
        before = await tx.get_cell("west-1")
    controller = EyvanController(service.repository, service)
    reconcile = controller._reconcile_pool

    async def book_first(pool, plan, advice, ctx):
        assert before.id not in plan.protected_cell_ids
        async with service.repository.transaction() as tx:
            await tx.put_workload(job("window"))
        await service.create_reservation(ADMIN, **CREATE)
        return await reconcile(pool, plan, advice, ctx)

    monkeypatch.setattr(controller, "_reconcile_pool", book_first)
    result = await controller.reconcile_capacity_pools_once()
    assert result == {"launched": 0, "drained": 0, "deleted": 0}
    async with service.repository.transaction() as tx:
        assert await tx.list_cell_reservations()
        assert await tx.get_cell(before.id) == before
