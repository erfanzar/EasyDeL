# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Direct spend-tool tests with the in-memory service and a fixed ledger clock."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from eyvan import records as rec
from eyvan.server.api import mcp_spend
from eyvan.server.api.mcp_results import fits_result
from eyvan.server.api.mcp_routes import McpScope, McpToolError
from eyvan.server.persistence import InMemoryRepository
from eyvan.server.service import ControlPlaneService
from eyvan.server.service._control_plane import lease_settlement
from eyvan.server.service.errors import AuthorizationError, NotFoundError

NOW = datetime(2026, 6, 3, 10, tzinfo=UTC)
HOUR = timedelta(hours=1)
ORG, PROJECT = "acme", "research"
SCOPE = McpScope(ORG, PROJECT)
READER = rec.Principal(
    subject="alice", grants=(rec.RoleGrant(role=rec.Role.PROJECT_VIEWER, org_id=ORG, project_id=PROJECT),)
)
ADMIN = rec.Principal(subject="admin", grants=(rec.RoleGrant(role=rec.Role.FLEET_ADMIN),))


def _job(wid, subject="alice", project=PROJECT):
    spec = rec.WorkloadDefinition(
        name=wid,
        execution=rec.CommandExecution(command="train"),
        gang=rec.ResourceGang(per_replica=rec.ResourceVector(tpu=4)),
    )
    return rec.WorkloadRecord(
        org_id=ORG,
        project_id=project,
        id=wid,
        created_by=subject,
        spec=spec,
        created_at=NOW - 60 * HOUR,
        state=rec.WorkloadState.RUNNING,
        attempt=2,
        preemption_count=1,
        remote_id="private-endpoint",
    )


def _lease(job, name, *, age=1, rate=4, settled=None, reason="released", generation=1, period=None):
    return rec.LeaseRecord(
        id=name,
        org_id=job.org_id,
        project_id=job.project_id,
        workload_id=job.id,
        cell_id="cell",
        cell_generation=generation,
        fencing_token="hidden-fence",
        resources=job.spec.gang,
        state=rec.LeaseState.ACTIVE if settled is None else rec.LeaseState.RELEASED,
        created_at=NOW - age * HOUR,
        expires_at=NOW + HOUR,
        hourly_cost=rate,
        reserved_cost=rate * 3,
        settled_at=None if settled is None else NOW - settled * HOUR,
        settlement_reason=None if settled is None else reason,
        settlement_budget_period_id=period,
        settled_cost=0 if settled is None else rate * (age - settled),
        accelerator_hours_settled={} if settled is None else {"tpu": 4 * (age - settled)},
    )


@pytest.fixture
async def plane(monkeypatch):
    monkeypatch.setattr(mcp_spend, "utcnow", lambda: NOW)
    svc = ControlPlaneService(InMemoryRepository())
    a, b, foreign = _job("a"), _job("b", "bob"), _job("foreign", "outsider", "other")
    shape = rec.ResourceLimits(tpu=4)
    async with svc.repository.transaction() as tx:
        for job in (a, b, foreign):
            await tx.put_workload(job)
        for lease in (
            _lease(a, "retry", age=3, settled=2, reason="preempted", period="current"),
            _lease(a, "held"),
            _lease(b, "old", age=27, settled=25, rate=5, period="previous"),
            _lease(b, "missing", age=4, settled=3, rate=0, generation=9),
            _lease(foreign, "foreign-charge", age=2, settled=1, rate=777),
        ):
            await tx.put_lease(lease)
        template = dict(provider="manual", region="us", capacity=shape, allocatable=shape, accelerator_type="v5p-4")
        await tx.put_cell(
            rec.CellRecord(
                **template,
                id="cell",
                pool_id="cheap",
                capacity_class=rec.CapacityClass.SPOT,
                unit_prices={"tpu": 1},
                billed_seconds=7200,
                idle_seconds=3600,
                state=rec.CellState.READY,
            )
        )
        await tx.put_capacity_pool(
            rec.CapacityPoolRecord(
                **template,
                id="regular",
                fleet_name="fleet",
                node_type="regular",
                agent_endpoint="private-agent",
                unit_prices={"tpu": 3},
            )
        )
    return svc


async def _read(svc, principal=READER, **args):
    result = await mcp_spend.explain_spend(svc, principal, SCOPE, args)
    assert fits_result(result)
    text = json.dumps(result, allow_nan=False)
    assert not any(s in text for s in ("private-", "hidden-fence", "foreign", "outsider"))
    return result


@pytest.mark.parametrize("principal", [READER, ADMIN])
async def test_foreign_and_missing_workloads_have_identical_errors(plane, principal):
    errors = []
    for wid in ("absent", "foreign"):
        with pytest.raises(NotFoundError) as error:
            await _read(plane, principal, workload_id=wid)
        errors.append(str(error.value))
    assert errors == ["workload not found in this project"] * 2


async def test_orphan_settlement_remains_in_project_not_workload_or_subject_totals(plane, monkeypatch):
    monkeypatch.setattr(lease_settlement, "utcnow", lambda: NOW)
    orphan = _lease(_job("unresolved-id"), "orphan", rate=7).model_copy(
        update={"resource_hours_reserved": rec.ResourceHours(tpu=12)}
    )
    async with plane.repository.transaction() as tx:
        await tx.put_budget(
            rec.BudgetRecord(
                org_id=ORG,
                project_id=PROJECT,
                period="daily",
                period_started_at=NOW - HOUR,
                updated_by="admin",
                limit=50,
            )
        )
        await tx.put_lease(orphan)
    assert await plane.settle_orphaned_lease(ADMIN, orphan.id, reason="orphaned", expected_generation=1)
    for window, cost in (("all", 21), ("24h", 11), ("budget", 7)):
        for group, field in (("workload", "workload_id"), ("subject", "subject"), ("pool", "pool_id")):
            doc = await _read(plane, window=window, group_by=group)
            assert "unresolved-id" not in str(doc)
            assert doc["settled_cost"] == cost and doc["budget"]["spent"] == 7
            assert doc["unattributed_leases"] == 1
            assert sum(row["settled_cost"] for row in doc["groups"]) == cost
            assert sum(row["settled_cost"] for row in doc["top_contributors"]) == cost - 7
            unknown = next(row for row in doc["groups"] if row[field] is None)
            assert unknown["settled_cost"] == 7 and unknown["accelerator_hours"]["tpu"] >= 4
            if group != "pool":
                assert unknown["workloads"] == 0
    with pytest.raises(NotFoundError):
        await _read(plane, workload_id="unresolved-id")


@pytest.mark.parametrize("rate", [0, 4, None])
async def test_pending_hours_follow_landed_reservation_like_settlement(plane, rate):
    spec = rec.WorkloadDefinition(
        name="elastic",
        execution=rec.CommandExecution(command="train"),
        provider="gcp",
        required_executor="eyvan-native",
        worker_count=4,
        worker_resource_scope=rec.WorkerResourceScope.PER_WORKER,
        placement=rec.PlacementMode.ELASTIC,
        estimated_duration_seconds=3 * 3600,
        gang=rec.ResourceGang(per_replica=rec.ResourceVector(tpu=8)),
    )
    job = _job("elastic").model_copy(update={"spec": spec})
    lease = _lease(job, "landed", rate=rate or 0)
    if rate is not None:
        lease = lease.model_copy(update={"resource_hours_reserved": rec.ResourceHours(tpu=48, custom={"other": 6})})
    async with plane.repository.transaction() as tx:
        cell = await tx.get_cell(lease.cell_id)
        await tx.put_cell(cell.model_copy(update={"worker_count": 2}))
        await tx.put_workload(job)
        await tx.put_lease(lease)
    doc = await _read(plane, workload_id=job.id)
    expected = {"tpu": 16} if rate is None else {"tpu": 16, "other": 2}
    assert doc["pending_accelerator_hours"] == expected
    assert doc["groups"][0]["pending_accelerator_hours"] == doc["pending_accelerator_hours"]
    assert doc["pending_cost"] == (rate or 0)


async def test_project_ledger_separates_holds_from_charges_and_keeps_usage(plane):
    doc = await _read(plane)
    assert doc["workloads"] == 2 and doc["budget"] is None and doc["currency"] == "USD"
    assert [r["subject"] for r in doc["top_contributors"]] == ["bob", "alice"]
    assert doc["other_contributors"] == 0 and doc["settled_cost"] == 14
    assert doc["pending_cost"] == 4 and doc["reserved_cost"] == 12
    assert doc["unpriced_or_unsettled_leases"] == 2 and doc["unpriced_leases"] == 1
    assert not doc["pricing_complete"] and doc["unpriced_cost"] is None
    assert doc["accelerator_hours"] == {"tpu": 16} and doc["pending_accelerator_hours"] == {"tpu": 4}
    assert doc["warm_idle"] is None and doc["borrowing"] is None and doc["savings_vs_on_demand"] is None
    assert doc["projected_exhaustion_at"] is None
    assert sum(row["settled_cost"] for row in doc["groups"]) == doc["settled_cost"]


async def test_workload_price_comparison_includes_preempted_attempt_once(plane):
    doc = await _read(plane, workload_id="a")
    assert doc["workload"]["workload_id"] == "a" and doc["workload"]["leases"] == 2
    assert doc["pricing_complete"] and doc["workload"]["settled"] == 4 and doc["workload"]["reserved"] == 12
    assert doc["workload"]["capacity_class"] == "spot" and doc["workload"]["on_demand_hourly"] == 3
    assert doc["spot_preempted_leases"] == 1 and doc["spot_preempted_settled_cost"] == 4
    assert doc["retry_evidence"]["attempt"] == 2 and doc["retry_evidence"]["preemption_count"] == 1
    assert doc["savings_vs_on_demand"] == 8 and doc["discount_fraction"] == pytest.approx(2 / 3)
    assert "bob" not in str(doc)
    unknown = await _read(plane, workload_id="b", window="24h")
    assert unknown["settled_cost"] == 0 and unknown["savings_vs_on_demand"] is None
    assert unknown["workload"]["capacity_class"] is None and unknown["unpriced_leases"] == 1


async def test_caller_borrowing_is_context_not_a_cost_or_a_peer_share(plane):
    team = ControlPlaneService(plane.repository, governance_enabled=True)
    async with team.repository.transaction() as tx:
        await tx.put_user(
            rec.UserRecord(
                subject="alice",
                email="alice@example.org",
                created_by="root",
                guaranteed_tpu_units=1,
            )
        )
    doc = await mcp_spend.explain_spend(team, READER, McpScope(ORG, PROJECT, team_mode=True), {"workload_id": "b"})
    assert doc["borrowing"]["borrowed_tpu_units"] == 3 and not doc["borrowing"]["allocated"]
    assert doc["settled_cost"] == 10 and "alice@example.org" not in str(doc)


async def test_ambiguous_prices_and_unsettled_releases_do_not_imply_savings_or_live_burn(plane):
    async with plane.repository.transaction() as tx:
        pool = await tx.get_capacity_pool("regular")
        await tx.put_capacity_pool(pool.model_copy(update={"id": "another", "unit_prices": {"tpu": 6}}))
        lease = _lease(_job("a"), "late-release", age=5)
        await tx.put_lease(lease.model_copy(update={"state": rec.LeaseState.RELEASED}))
    doc = await _read(plane, workload_id="a")
    assert doc["savings_vs_on_demand"] is None and doc["discount_fraction"] is None
    assert doc["unknown_pending_leases"] == 1 and doc["pending_cost"] == doc["active_hourly_cost"] == 4


async def test_pool_generation_and_unallocated_idle_are_not_workload_charges(plane):
    doc = await _read(plane, ADMIN, group_by="pool")
    pools = {row["pool_id"]: row for row in doc["groups"]}
    assert pools[None]["unpriced_leases"] == 1 and pools["cheap"]["leases"] == 3
    assert doc["warm_idle"]["fleet_idle_cost"] == 4 and not doc["warm_idle"]["allocated"]
    assert doc["settled_cost"] == 14 and doc["pending_cost"] == 4
    assert (await _read(plane, group_by="pool"))["warm_idle"] is None


async def test_settlement_window_is_not_a_submission_filter_and_budget_is_authoritative(plane):
    with pytest.raises(McpToolError, match="budget"):
        await _read(plane, window="budget")
    async with plane.repository.transaction() as tx:
        await tx.put_budget(
            rec.BudgetRecord(
                org_id=ORG,
                project_id=PROJECT,
                period="daily",
                period_started_at=NOW - 6 * HOUR,
                updated_by="admin",
                spent=9,
                limit=21,
                settlement_period_id="current",
                period_opening_spent=5,
            )
        )
        await tx.put_lease(_lease(_job("b"), "previous-period", age=6, settled=5, period="previous"))
    doc = await _read(plane, window="budget", group_by="subject")
    assert doc["window_started_at"] == (NOW - 6 * HOUR).isoformat()
    assert doc["budget"]["spent"] == 9 and doc["settled_cost"] == 4
    assert sum(r["settled_cost"] for r in doc["top_contributors"]) == doc["settled_cost"]
    assert doc["projected_exhaustion_at"] == (NOW + 2 * HOUR).isoformat()
    assert (await _read(plane, window="24h"))["settled_cost"] == 8
    for window in ("7d", "30d"):
        assert (await _read(plane, window=window))["settled_cost"] == 18
    async with plane.repository.transaction() as tx:
        await tx.put_lease(_lease(_job("b"), "unpriced-active", rate=0))
    assert (await _read(plane))["projected_exhaustion_at"] is None


async def test_page_boundaries_scope_and_filters(plane):
    first = await _read(plane, group_by="subject", limit=1)
    cursor = first["next_cursor"]
    second = await _read(plane, group_by="subject", cursor=cursor)
    assert [r["subject"] for r in first["groups"] + second["groups"]] == ["bob", "alice"]
    assert second["next_cursor"] is None and second["settled_cost"] == 14
    for override in ({"group_by": "pool"}, {"window": "7d"}, {"workload_id": "a"}, {"principal": ADMIN}):
        with pytest.raises((ValueError, McpToolError), match="cursor"):
            await _read(plane, cursor=cursor, **{"group_by": "subject", **override})
    for args in ({"limit": True}, {"limit": 0}, {"group_by": "cell"}, {"window": "today"}):
        with pytest.raises(McpToolError):
            await _read(plane, **args)
    with pytest.raises(AuthorizationError):
        await mcp_spend.explain_spend(plane, READER, McpScope(ORG, "other"), {})
    with pytest.raises(NotFoundError):
        await _read(plane, ADMIN, workload_id="foreign")


async def test_size_bound_does_not_skip_rows_or_invent_prices(plane):
    async with plane.repository.transaction() as tx:
        for i in range(60):
            await tx.put_workload(_job(f"queued-{i}", f"{i}" + "x" * 245))
    seen, cursor = [], None
    while True:
        doc = await _read(plane, limit=100, cursor=cursor)
        seen.extend(row["workload_id"] for row in doc["groups"])
        if not (cursor := doc["next_cursor"]):
            break
        assert len(seen) < 62
    assert len(set(seen)) == len(seen) == 62
    empty = await _read(plane, workload_id="queued-0")
    assert empty["workload"]["leases"] == 0 and not empty["pricing_complete"]
