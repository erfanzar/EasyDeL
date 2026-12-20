# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from datetime import timedelta

import pytest
from test_mcp_server import _client
from test_mcp_server import _isolated_home as _isolated_home

from eyvan import records as rec
from eyvan.server.api.mcp_operations import preview_fleet_change
from eyvan.server.api.mcp_routes import McpScope, McpToolError
from eyvan.server.service.errors import AuthorizationError, NotFoundError

ADMIN = rec.Principal(subject="admin", grants=(rec.RoleGrant(role=rec.Role.FLEET_ADMIN),))


def _pool(backend="gcp-tpu"):
    resources = rec.ResourceVector(tpu=8)
    return rec.CapacityPoolRecord(
        id="pool",
        fleet_name="research",
        node_type="v6e-8",
        provider="gcp",
        provider_project="hidden",
        zone="us-east5-a",
        region="us-east5",
        agent_endpoint="https://hidden.local",
        capacity_backend=backend,
        accelerator_type="v6e-8",
        capacity=resources,
        allocatable=resources,
        min_cells=2,
        max_cells=4,
        unit_prices={"tpu": 2.0},
    )


async def _preview(svc, **args):
    return await preview_fleet_change(svc, ADMIN, McpScope(None, None), {"pool_id": "pool", **args})


async def test_apply_restarts_initial_target_only_for_changed_declarations():
    svc = _client().app.state.service
    pool = _pool().model_copy(
        update={"min_cells": 1, "initial_cells": 4, "max_cells": 5, "initialized_at": rec.utcnow()}
    )
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
    doc = await _preview(svc, action="apply", max_cells=6)
    assert doc["before"]["warm_cells"] == 1 and doc["after"]["warm_cells"] == 4
    assert doc["target_worker_units"] == doc["gap_after_acquisitions"] == 4
    assert doc["cost"]["target_hourly_usd"] == 64
    assert (await _preview(svc, action="apply", max_cells=5))["target_worker_units"] == 1
    assert (await _preview(svc, action="expand", warm_cells=2))["target_worker_units"] == 2
    assert await svc.get_capacity_pool(ADMIN, pool_id=pool.id) == pool


async def test_warm_expansion_reports_shared_quota_shortfall_without_mutation():
    svc = _client().app.state.service
    pool = _pool().model_copy(
        update={"min_cells": 1, "max_cells": 6, "quota_group": "shared", "quota_limit": 2, "quota_units_per_cell": 1}
    )
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
    doc = await _preview(svc, action="expand", warm_cells=4)
    assert doc["blocked"] and "quota" in doc["blocked_reason"] and doc["blocked_reason"].endswith(": 2")
    assert not doc["applied"] and doc["target_worker_units"] == 4
    assert not (await _preview(svc, action="expand", warm_cells=2))["blocked"]
    async with svc.repository.transaction() as tx:
        assert await tx.get_capacity_pool(pool.id) == pool and not await tx.list_cells()


async def test_warm_expansion_counts_live_workers_across_fleets_without_double_charging_supply():
    svc = _client().app.state.service
    pool = _pool().model_copy(update={"quota_group": "shared", "quota_limit": 8, "quota_units_per_cell": 1})
    peer = pool.model_copy(
        update={"id": "hidden-peer", "fleet_name": "other", "quota_limit": 7, "quota_units_per_cell": 2, "min_cells": 0}
    )
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
        await tx.put_capacity_pool(peer)
        await tx.put_cell(pool.make_cell("own").model_copy(update={"state": rec.CellState.READY}))
        live = peer.make_cell("hidden-live", worker_count=2)
        await tx.put_cell(live.model_copy(update={"state": rec.CellState.DELETING}))
        await tx.put_cell(peer.make_cell("hidden-old").model_copy(update={"state": rec.CellState.DELETED}))
    assert not (await _preview(svc, action="expand", warm_cells=3))["blocked"]
    doc = await _preview(svc, action="expand", warm_cells=4)
    assert doc["blocked"] and "quota" in doc["blocked_reason"]
    assert doc["observed_cells"] == 1 and "hidden" not in str(doc)


async def test_warm_expansion_must_fit_alongside_peer_floor():
    svc = _client().app.state.service
    pool = _pool().model_copy(update={"quota_group": "shared", "quota_limit": 5, "quota_units_per_cell": 1})
    peer = pool.model_copy(update={"id": "peer"})
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
        await tx.put_capacity_pool(peer)
    assert not (await _preview(svc, action="expand", warm_cells=3))["blocked"]
    doc = await _preview(svc, action="expand", warm_cells=4)
    assert doc["blocked"] and "quota" in doc["blocked_reason"]


async def test_drain_rechecks_stale_lease_and_replay_without_exposing_other_cells():
    svc = _client().app.state.service
    pool = _pool()
    cell = pool.make_cell("busy", worker_count=2).model_copy(update={"state": rec.CellState.READY, "generation": 2})
    lease = rec.LeaseRecord(
        id="lease",
        workload_id="job",
        org_id="hidden",
        project_id="hidden",
        cell_id=cell.id,
        state=rec.LeaseState.QUARANTINED,
        resources=rec.ResourceGang(),
        fencing_token="hidden",
        expires_at=rec.utcnow() - timedelta(hours=1),
    )
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
        await tx.put_cell(cell)
        await tx.put_cell(pool.make_cell("other").model_copy(update={"pool_id": None}))
        await tx.put_lease(lease)
        await tx.put_lease(lease.model_copy(update={"id": "hidden", "cell_id": "other"}))
    args = {"action": "drain", "cell_id": "busy"}
    for _ in range(2):
        doc = await _preview(svc, **args)
        assert not doc["applied"] and doc["requires_reviewed_mutation"] and doc["recheck_live_leases"]
        assert doc["active_leases"][0]["stale"] and doc["displaced_jobs"] == ["job"]
        assert doc["replacement_gap"] == 2 and doc["occupied_cells"] == 1
        assert "hidden" not in str(doc)
    shutdown = await _preview(svc, action="shutdown")
    assert shutdown["displaced_jobs"] == ["job"] and not shutdown["cells"][0]["managed_shutdown_candidate"]
    with pytest.raises(NotFoundError):
        await _preview(svc, action="drain", cell_id="other")
    async with svc.repository.transaction() as tx:
        assert await tx.get_cell(cell.id) == cell and await tx.get_lease(lease.id) == lease
        await tx.put_lease(lease.model_copy(update={"state": rec.LeaseState.RELEASED}))
    assert (await _preview(svc, **args))["active_leases"] == []


@pytest.mark.parametrize(
    "backend,kind", [("manual", "manual"), ("onprem-ssh", "attached"), ("gcp-attach", "attached"), (None, "unknown")]
)
async def test_shutdown_preserves_unmanaged_hardware(backend, kind):
    svc = _client().app.state.service
    pool = _pool(backend)
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
        await tx.put_cell(pool.make_cell("external"))
    for action in ("shutdown", "disable"):
        doc = await _preview(svc, action=action)
        assert doc["ownership"] == kind and doc["cells"][0]["hardware_action"] == "preserve"
        assert not doc["cells"][0]["managed_shutdown_candidate"]
        if action == "shutdown":
            assert doc["blocked"] and doc["after"] == doc["before"]


async def test_partial_failure_expansion_and_disable():
    svc = _client().app.state.service
    pool = _pool()
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
        for name, state in (("good", rec.CellState.READY), ("failed", rec.CellState.UNAVAILABLE)):
            await tx.put_cell(pool.make_cell(name).model_copy(update={"state": state}))
    doc = await _preview(svc, action="expand", max_cells=6, warm_cells=4)
    assert doc["replacement_gap"] == 3 and doc["after"]["max_cells"] == 6
    assert doc["cost"]["target_hourly_usd"] == 64 and doc["ownership"] == "managed"
    for action in ("disable", "shutdown"):
        doc = await _preview(svc, action=action)
        assert not doc["after"]["enabled"] and doc["after"]["max_cells"] == 0
        assert all(row["managed_shutdown_candidate"] for row in doc["cells"])
    assert await svc.get_capacity_pool(ADMIN, pool_id=pool.id) == pool
    for bad in (
        {"action": "expand", "max_cells": 3},
        {"warm_cells": 5},
        {"action": "disable", "min_cells": 0},
        {"action": "drain"},
    ):
        with pytest.raises(McpToolError):
            await _preview(svc, **bad)


async def test_mixed_ownership_beyond_detail_limit_blocks_shutdown_and_rejects_non_admin():
    svc = _client().app.state.service
    with pytest.raises(AuthorizationError):
        await preview_fleet_change(svc, rec.Principal(subject="user"), McpScope(None, None), {"pool_id": "pool"})
    pool = _pool().model_copy(update={"unit_prices": {}})
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
        for i in range(20):
            await tx.put_cell(pool.make_cell(f"cell-{i}"))
        await tx.put_cell(_pool("manual").make_cell("z-external"))
    doc = await _preview(svc, action="shutdown")
    assert doc["truncated"] and doc["blocked"] and doc["ownership_counts"] == {"managed": 20, "manual": 1}
    assert doc["cost"]["target_hourly_usd"] is None and doc["observed_cells"] == 21
    assert not any(row["managed_shutdown_candidate"] for row in doc["cells"])
