# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Manual and automatic declarations must not spend the same Spot TPU budget."""

import pytest
from test_capacity_autocreate import Discovery, profile, quota
from test_capacity_resolution import SCOPE, intent, pool, review, service
from test_capacity_resolution_admission import submit
from test_governance_auto_reclaim import ADMIN

from eyvan.capacity.automatic import AutomaticCapacity
from eyvan.server.service.errors import ConflictError

TARGET = intent(zone="us-east5-b")


@pytest.fixture
async def svc():
    control = await service()
    control.automatic_capacity = AutomaticCapacity(profile(**SCOPE), Discovery(quota()))
    return control


async def create_automatic(svc):
    decision = await review(svc, zone=TARGET.zone)
    assert decision.decision == "would_create"
    job, _ = await submit(svc, decision, capacity=TARGET)
    return await svc.get_capacity_pool(ADMIN, pool_id=job.resolved_pool_id)


@pytest.mark.parametrize("operation", ["upsert", "apply"])
@pytest.mark.parametrize("collision", ["region", "group"])
async def test_manual_overlap_after_automatic_creation(svc, operation, collision):
    auto = await create_automatic(svc)
    if collision == "region":
        manual = pool(
            provider_project=auto.provider_project, provider_account="other@example.org", accelerator_type="v6e-16"
        )
    else:
        assert auto.quota_group
        manual = pool(quota_group=auto.quota_group, quota_limit=32, quota_units_per_cell=8)
    assert manual.fleet_name != auto.fleet_name and manual.zone != auto.zone
    with pytest.raises(ConflictError, match=r"^capacity quota conflicts with automatic capacity$"):
        if operation == "apply":
            peer = pool(id="peer", node_type="peer")
            await svc.apply_fleet(ADMIN, manual.fleet_name, [peer, manual], idempotency_key="apply")
        else:
            await svc.upsert_capacity_pool(ADMIN, manual, idempotency_key="upsert")
    async with svc.repository.transaction() as tx:
        assert await tx.list_capacity_pools() == [auto]
        assert not await tx.list_events(entity_type="fleet")
        assert len(await tx.list_events(entity_type="capacity_pool")) == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"accelerator_type": "v5p-8"},
        {"region": "us-west1", "zone": "us-west1-a"},
        {"provider_project": "other-project"},
        {"capacity_class": "on_demand"},
    ],
)
async def test_independent_manual_scope_allows_maintenance_but_not_retargeting(svc, changes):
    auto = await create_automatic(svc)
    manual = pool(**{"provider_project": auto.provider_project, **changes})
    await svc.upsert_capacity_pool(ADMIN, manual, idempotency_key="create")
    updated = manual.model_copy(update={"max_cells": 3})
    (stored,), _ = await svc.apply_fleet(ADMIN, manual.fleet_name, [updated], idempotency_key="update")
    assert stored.max_cells == 3
    with pytest.raises(ConflictError):
        await svc.upsert_capacity_pool(ADMIN, pool(provider_project=auto.provider_project), idempotency_key="move")
    disabled, _ = await svc.disable_capacity_pool(ADMIN, manual.id, idempotency_key="disable")
    assert not disabled.enabled and disabled.generation == stored.generation + 1


async def test_manual_insert_during_discovery_blocks_automatic_declaration(svc, monkeypatch):
    decision = await review(svc, zone=TARGET.zone)
    propose = svc.automatic_capacity.propose

    async def insert_before_commit(*args):
        auto, expiry = await propose(*args)
        manual = pool(provider_project=auto.provider_project)
        await svc.upsert_capacity_pool(ADMIN, manual, idempotency_key="manual")
        return auto, expiry

    monkeypatch.setattr(svc.automatic_capacity, "propose", insert_before_commit)
    with pytest.raises(ConflictError, match="Capacity changed during discovery"):
        await submit(svc, decision, capacity=TARGET)
    async with svc.repository.transaction() as tx:
        assert [p.id for p in await tx.list_capacity_pools()] == ["east"]
        assert not await tx.list_workloads()
    assert (await review(svc, zone=TARGET.zone)).blocking_reasons == ("quota_overlap",)


@pytest.mark.parametrize("operation", ["upsert", "apply"])
async def test_first_declarations_lock_across_fleets_before_membership_read(svc, monkeypatch, operation):
    session = svc.repository.session_type
    get_key, list_pools = session.get_idempotency, session.list_capacity_pools
    traces = {}

    async def lock(tx, scope, op, key):
        if scope == "fleet":
            traces.setdefault(tx, []).append((op, key))
        return await get_key(tx, scope, op, key)

    async def read(tx, **kwargs):
        traces.setdefault(tx, []).append("read")
        return await list_pools(tx, **kwargs)

    monkeypatch.setattr(session, "get_idempotency", lock)
    monkeypatch.setattr(session, "list_capacity_pools", read)
    auto = await create_automatic(svc)
    manual = pool()
    if operation == "apply":
        await svc.apply_fleet(ADMIN, manual.fleet_name, [manual], idempotency_key="manual")
    else:
        await svc.upsert_capacity_pool(ADMIN, manual, idempotency_key="manual")
    for target in (auto, manual):
        fleet_lock = ("fleet.identifier", target.fleet_name)
        (trace,) = [events for events in traces.values() if fleet_lock in events]
        assert trace[: trace.index("read")][-3:] == [
            ("capacity.declaration", "global"),
            fleet_lock,
            ("capacity_pool.identifier", target.id),
        ]
