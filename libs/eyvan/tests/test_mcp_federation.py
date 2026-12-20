# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Direct, offline checks of the fleet-admin federation ledger projection."""

from datetime import timedelta

import pytest

from eyvan import records as rec
from eyvan.server.api.mcp_federation import federation_status
from eyvan.server.api.mcp_results import fits_result
from eyvan.server.api.mcp_routes import McpScope, McpToolError
from eyvan.server.persistence import InMemoryRepository
from eyvan.server.service import ControlPlaneService
from eyvan.server.service.errors import AuthorizationError
from eyvan.server.service.federation import BudgetGrantRecord, GrantState, PlanePeerRecord, QuotaGrantRecord

ADMIN = rec.Principal(subject="admin", grants=(rec.RoleGrant(role=rec.Role.FLEET_ADMIN),))
SCOPE = McpScope("org", "project")
PROJECT = {"org_id": "org", "project_id": "project"}
NOW = rec.utcnow()
GRANT = {
    **PROJECT,
    "home_plane_id": "home",
    "grantee_plane_id": "remote",
    "issued_at": NOW - timedelta(days=1),
    "expires_at": NOW + timedelta(hours=1),
}


@pytest.fixture
async def service():
    repo = InMemoryRepository()
    await repo.open()
    try:
        async with repo.transaction() as tx:
            await tx.put_budget(rec.BudgetRecord(**PROJECT, limit=100, spent=7, updated_by="admin"))
            await tx.put_quota(rec.QuotaRecord(**PROJECT, limits=rec.ResourceLimits(cpu=10), updated_by="admin"))
            for name in ("remote", "unrelated"):
                await tx.put_plane_peer(
                    PlanePeerRecord(
                        plane_id=name,
                        endpoint="https://hidden.example/?token=never-emit",
                        description="never-emit",
                        enabled=name != "remote",
                    )
                )
        yield ControlPlaneService(repo, plane_id="home")
    finally:
        await repo.close()


async def test_disconnected_peer_replayed_report_and_tenant_isolation(service):
    async with service.repository.transaction() as tx:
        await tx.put_budget_grant(BudgetGrantRecord(**GRANT, id="slice", amount=40))
        await tx.put_quota_grant(QuotaGrantRecord(**GRANT, id="cpu", limits=rec.ResourceLimits(cpu=3)))
        for key in PROJECT:
            other = {**GRANT, key: "sibling", "grantee_plane_id": "unrelated"}
            await tx.put_budget_grant(BudgetGrantRecord(**other, id=f"hidden-{key}", amount=99, reported_at=NOW))
            await tx.put_quota_grant(QuotaGrantRecord(**other, id=f"hidden-{key}", limits=rec.ResourceLimits(cpu=9)))
            await tx.put_lease(_lease(f"hidden-{key}", **{key: "sibling"}))
    before = await federation_status(service, ADMIN, SCOPE, {})
    assert before["configured_peers"] == 2 and before["enabled_peers"] == 1
    assert before["active_quota_grants"] == 1 and before["budget"]["stale_reports"] == 1
    assert len(before["entries"]) == 2
    for row in before["entries"]:
        assert row["peer"]["enabled"] is False and row["peer"]["health"] == "unknown"
        assert row["peer"]["last_evidence_at"] is None
        assert row["remaining"] == "unknown"
    reported = NOW - timedelta(hours=2)
    await service.record_grant_spend(grant_id="slice", reported_spend=13, now=reported)
    for replay in (13, 9):
        await service.record_grant_spend(grant_id="slice", reported_spend=replay, now=NOW)
    doc = await federation_status(service, ADMIN, SCOPE, {})
    assert not any(word in str(doc) for word in ("hidden", "sibling", "unrelated", "never-emit", "endpoint", "token"))
    assert doc["budget"]["reported_peer_spend"] == 13
    assert doc["local"]["remaining_budget"] == 53  # subtract retained 40, not the report as well
    assert doc["local"]["remaining_quota"]["cpu"] == 7
    rows = {r["id"]: r for r in doc["entries"]}
    assert rows["slice"]["remaining"] == 27 and rows["slice"]["direction"] == "outbound"
    assert rows["cpu"]["remaining"] == "unknown" and rows["cpu"]["limits"]["cpu"] == 3
    for row in rows.values():
        assert row["peer"]["last_evidence_at"] == reported.isoformat()
        assert row["peer"]["evidence_age_seconds"] >= 7200
        assert row["peer"]["health"] == "unknown"


async def test_expired_before_sweep_and_revoked_are_not_refunds(service):
    expired = {**GRANT, "expires_at": NOW - timedelta(hours=1)}
    async with service.repository.transaction() as tx:
        await tx.put_budget_grant(BudgetGrantRecord(**expired, id="late", amount=20))
        await tx.put_quota_grant(
            QuotaGrantRecord(**GRANT, id="stop", state=GrantState.REVOKED, limits=rec.ResourceLimits(cpu=4))
        )
    doc = await federation_status(service, ADMIN, SCOPE, {})
    assert doc["active_quota_grants"] == doc["budget"]["active_grants"] == 0
    rows = {r["id"]: r for r in doc["entries"]}
    assert rows["late"]["expired"] and not rows["late"]["revoked"] and rows["late"]["remaining"] == 0
    assert rows["stop"]["revoked"] and not rows["stop"]["active"]
    assert doc["local"]["remaining_budget"] == 73 and doc["local"]["remaining_quota"]["cpu"] == 6
    async with service.repository.transaction() as tx:
        assert (await tx.get_budget_grant("late")).state == GrantState.ACTIVE  # no sweep on read


def _lease(name, **changes):
    fields = {
        **PROJECT,
        "id": name,
        "workload_id": "training",
        "cell_id": "cell",
        "resources": rec.ResourceGang(per_replica=rec.ResourceVector(cpu=2)),
        "reserved_cost": 3,
        "created_at": NOW - timedelta(hours=1),
        "expires_at": NOW + timedelta(hours=1),
        "fencing_token": "never-emit",
    }
    return rec.LeaseRecord(**{**fields, **changes})


async def test_inbound_authority_local_reservations_and_settled_lease_attribution(service):
    incoming = {**GRANT, "home_plane_id": "remote", "grantee_plane_id": "home"}
    async with service.repository.transaction() as tx:
        await tx.put_budget_grant(BudgetGrantRecord(**incoming, id="received", amount=25))
        await tx.put_quota_grant(QuotaGrantRecord(**incoming, id="received", limits=rec.ResourceLimits(cpu=5)))
        capacity = rec.ResourceVector(cpu=10)
        await tx.put_cell(
            rec.CellRecord(id="cell", provider="local", region="local", capacity=capacity, allocatable=capacity)
        )
        await tx.put_workload(
            rec.WorkloadRecord(
                **PROJECT,
                id="training",
                created_by="operator",
                spec=rec.WorkloadDefinition(name="train", execution=rec.CommandExecution(command="never-emit")),
            )
        )
        await tx.put_lease(_lease("live"))
        await tx.put_lease(_lease("pending", state=rec.LeaseState.EXPIRED))
        await tx.put_lease(
            _lease("done", state=rec.LeaseState.RELEASED, settled_at=NOW, settlement_reason="never-emit", settled_cost=7)
        )
    doc = await federation_status(service, ADMIN, SCOPE, {})
    assert "never-emit" not in str(doc) and doc["budget"]["granted_away"] == 0
    local = doc["local"]
    assert local["reserved_cost"] == 3 and local["remaining_budget"] == 15
    assert local["remaining_quota"]["cpu"] == 3 and local["terminal_unsettled"] == 1
    assert local["oldest_reservation_age_seconds"] >= 3600 and local["last_settlement_at"] == NOW.isoformat()
    for row in doc["entries"]:
        if row["kind"] == "lease":
            assert row["workload_id"] == "training" and row["grant_id"] == "unknown"
            if row["id"] == "done":
                assert row["settled_cost"] == 7 and row["reservation_to_settlement_seconds"] == 3600
            else:
                assert row["settled_cost"] is None
        else:
            assert row["direction"] == "inbound" and row["remaining"] == "unknown"
    assert len(doc["entries"]) == 5


async def test_missing_ledger_and_expired_inbound_never_create_authority(service):
    empty = await federation_status(service, ADMIN, McpScope("org", "new"), {})
    assert empty["budget"] is None and empty["entries"] == []
    assert empty["local"]["remaining_budget"] == empty["local"]["remaining_quota"] == "unknown"
    incoming = {
        **GRANT,
        "home_plane_id": "remote",
        "grantee_plane_id": "home",
        "expires_at": NOW - timedelta(minutes=1),
    }
    async with service.repository.transaction() as tx:
        await tx.put_budget_grant(BudgetGrantRecord(**incoming, id="expired", amount=75))
        await tx.put_quota_grant(QuotaGrantRecord(**incoming, id="expired", limits=rec.ResourceLimits(cpu=8)))
    doc = await federation_status(service, ADMIN, SCOPE, {})
    assert doc["local"]["remaining_budget"] == doc["local"]["remaining_quota"]["cpu"] == 0
    async with service.repository.transaction() as tx:
        await tx.put_lease(_lease("orphan"))
    incomplete = await federation_status(service, ADMIN, SCOPE, {})
    assert incomplete["local"]["remaining_quota"] == "unknown"
    assert incomplete["local"]["reserved_cost"] == 3


async def test_admin_only_scoped_resumable_size_bounded_pages(service):
    project_admin = rec.Principal(subject="alice", grants=(rec.RoleGrant(**PROJECT, role=rec.Role.PROJECT_ADMIN),))
    with pytest.raises(AuthorizationError):
        await federation_status(service, project_admin, SCOPE, {})
    with pytest.raises(McpToolError):
        await federation_status(service, ADMIN, McpScope(None, None), {})
    with pytest.raises(McpToolError):
        await federation_status(service, ADMIN, SCOPE, {"limit": True})
    async with service.repository.transaction() as tx:
        for i in range(60):
            await tx.put_budget_grant(BudgetGrantRecord(**GRANT, id=f"slice-{i:03d}", amount=1))
    page = await federation_status(service, ADMIN, SCOPE, {"limit": 1})
    assert len(page["entries"]) == 1
    cursor = page["next_cursor"]
    with pytest.raises(ValueError, match="cursor"):
        await federation_status(service, ADMIN, McpScope("org", "other"), {"cursor": cursor})
    with pytest.raises(AuthorizationError):
        await federation_status(service, project_admin, SCOPE, {"cursor": cursor})
    ids = [page["entries"][0]["id"]]
    while cursor:
        page = await federation_status(service, ADMIN, SCOPE, {"cursor": cursor, "limit": 50})
        assert fits_result(page) and 0 < len(page["entries"]) < 50
        ids.extend(row["id"] for row in page["entries"])
        cursor = page["next_cursor"]
        assert len(ids) <= 60
    assert ids == [f"slice-{i:03d}" for i in range(60)]
