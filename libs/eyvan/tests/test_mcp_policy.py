# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from datetime import timedelta

import pytest
from test_mcp_server import HELLO, _client
from test_mcp_server import _isolated_home as _isolated_home

from eyvan import records as rec
from eyvan.server.api.mcp_policy import preview_policy_change
from eyvan.server.api.mcp_routes import McpScope, McpToolError
from eyvan.server.service.errors import AuthorizationError, NotFoundError

PROJECT = {"org_id": "acme", "project_id": "r"}
SCOPE = McpScope(**PROJECT, team_mode=True)
ADMIN = rec.Principal(subject="root", grants=(rec.RoleGrant(role=rec.Role.FLEET_ADMIN),))
MANAGER = rec.Principal(subject="manager", grants=(rec.RoleGrant(role=rec.Role.PROJECT_ADMIN, **PROJECT),))


def _job(name, *, project="r", state=rec.WorkloadState.PENDING, **spec):
    return rec.WorkloadRecord(
        org_id="acme",
        project_id=project,
        id=name,
        created_by="alice",
        state=state,
        spec=rec.WorkloadDefinition(**HELLO, **spec),
    )


async def test_auth_before_private_lookup_and_scope_isolation():
    svc = _client().app.state.service
    operator = rec.Principal(subject="op", grants=(rec.RoleGrant(role=rec.Role.PROJECT_OPERATOR, **PROJECT),))
    for p, scope, patch in (
        (operator, SCOPE, {"quota": {"limits": {"cpu": 3}}}),
        (MANAGER, McpScope("acme", "s"), {"changes": {"max_priority": 0}}),
        (MANAGER, SCOPE, {"team": {"subject": "unknown", "can_borrow": False}}),
    ):
        with pytest.raises(AuthorizationError):
            await preview_policy_change(svc, p, scope, patch)
    with pytest.raises(NotFoundError):
        await preview_policy_change(svc, ADMIN, SCOPE, {"team": {"subject": "unknown", "tier": "user"}})


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"changes": {}},
        {"expected_revision": 2},
        {"changes": {"max_priority": True}},
        {"changes": {"allowed_secret_references": ["private"]}},
        {"quota": {"limits": {"gpu": True}}},
        {"quota": {"principal_id": "alice", "limits": {"tpu": 0}}},
        {"quota": {"limits": {}}},
        {"budget": {"limit": -1}},
        {"budget": {"limit": float("inf")}},
        {"budget": {"spent": 0}},
        {"budget": {"limit": True}},
        {"budget": {"accelerator_hours_spent": {}}},
        {"team": {"subject": "alice"}},
        {"team": {"subject": "alice", "tier": "admin"}},
        {"team": {"subject": "alice", "role": "fleet_admin"}},
        {"team": {"subject": "alice", "invite": True}},
        {"changes": {"max_priority": 1}, "expected_revision": True},
        {"budget": {"limit": 4}, "apply": True},
    ],
)
async def test_reject_unsafe_or_empty_patches(args):
    with pytest.raises(McpToolError) as err:
        await preview_policy_change(_client().app.state.service, ADMIN, SCOPE, args)
    assert err.value.status == 400


async def test_policy_revision_regions_priority_existing_blocks_and_no_mutation():
    svc = _client().app.state.service
    policy = rec.PolicyRecord(**PROJECT, updated_by="root", revision=3, max_priority=20)
    async with svc.repository.transaction() as tx:
        await tx.put_policy(policy)
        for job in (
            _job("priority", intra_band_priority=10),
            _job("already", intra_band_priority=21, region="west"),
            _job("narrow", allowed_regions=("east", "west")),
            _job("none", allowed_regions=("south",)),
            _job("live", region="east", state=rec.WorkloadState.RUNNING),
            _job("other-project", project="s", region="east"),
            _job("done", state=rec.WorkloadState.SUCCEEDED),
        ):
            await tx.put_workload(job)
    patch = {"changes": {"max_priority": 5, "allowed_regions": ["west"]}, "expected_revision": 3}
    doc = await preview_policy_change(svc, MANAGER, SCOPE, patch)
    assert doc["changes"]["max_priority"] == {"before": 20, "after": 5}
    assert doc["current_revision"] == 3 and not doc["applied"] and doc["pending_checked"] == 4
    assert doc["newly_blocked"] == ["none", "priority"] and doc["newly_blocked_count"] == 2
    assert doc["affected_workload_count"] == 4 and "other-project" not in str(doc)
    rows = {r["workload_id"]: r for r in doc["effects"]}
    assert rows["narrow"]["after"]["eligible_regions"] == ["west"]
    assert "priority" in rows["priority"]["after"]["blocks"]
    assert doc["unresolved_conflicts"] and doc["exceptions"]
    async with svc.repository.transaction() as tx:
        assert await tx.get_policy("acme", "r") == policy
        await tx.put_policy(policy.model_copy(update={"revision": 4}))
    with pytest.raises(McpToolError) as stale:
        await preview_policy_change(svc, MANAGER, SCOPE, patch)
    assert stale.value.status == 409


async def test_denied_accelerators_block_only_exhausted_alternatives():
    svc = _client().app.state.service
    async with svc.repository.transaction() as tx:
        await tx.put_workload(_job("only", allowed_accelerator_types=("v5p-8",)))
        await tx.put_workload(_job("either", allowed_accelerator_types=("v5p-8", "v6e-4")))
        await tx.put_workload(_job("unrestricted"))
    patch = {"changes": {"denied_accelerator_types": ["v5p-8"]}}
    assert (await preview_policy_change(svc, MANAGER, SCOPE, patch))["newly_blocked"] == ["only"]
    patch["changes"]["denied_accelerator_types"].append("v6e-4")
    assert (await preview_policy_change(svc, MANAGER, SCOPE, patch))["newly_blocked"] == ["either", "only"]


async def test_team_global_usage_tier_exceptions_and_explicit_borrowing_override():
    svc = _client().app.state.service
    user = rec.UserRecord(
        subject="alice",
        email="hidden@example.org",
        password_hash="hidden",
        created_by="root",
        trusted=True,
        guaranteed_tpu_units=4,
        approval_tpu_threshold=1,
    )
    gang = rec.ResourceGang(per_replica=rec.ResourceVector(tpu=4))
    async with svc.repository.transaction() as tx:
        await tx.put_user(user)
        await tx.put_workload(_job("queued", gang=gang))
        await tx.put_workload(_job("private-job", project="s", gang=gang, state=rec.WorkloadState.RUNNING))
    args = {"team": {"subject": "alice", "tier": "user"}}
    doc = await preview_policy_change(svc, ADMIN, SCOPE, args)
    assert doc["team"]["effective_can_borrow"] == {"before": True, "after": False}
    assert doc["newly_blocked"] == ["queued"] and doc["exceptions"]
    assert set(doc["effects"][0]["after"]["blocks"]) == {"borrowing", "approval"}
    assert "private-job" not in str(doc) and "hidden" not in str(doc)
    args["team"].update(can_borrow=True, approval_tpu_threshold=4)
    assert not (await preview_policy_change(svc, ADMIN, SCOPE, args))["newly_blocked"]
    async with svc.repository.transaction() as tx:
        assert await tx.get_user("alice") == user
        assert not await tx.list_role_grants() and not await tx.list_invites()


async def test_quota_and_budget_include_live_reservations_preserve_spend_and_handle_unknown_price():
    svc = _client().app.state.service
    budget = rec.BudgetRecord(**PROJECT, updated_by="root", revision=2, limit=100, spent=60)
    quota = rec.QuotaRecord(**PROJECT, updated_by="root", limits={"gpu": 3})
    lease = rec.LeaseRecord(
        **PROJECT,
        id="busy",
        workload_id="live",
        cell_id="hidden",
        state=rec.LeaseState.ACTIVE,
        resources=rec.ResourceGang(),
        reserved_cost=30,
        fencing_token="hidden",
        expires_at=rec.utcnow() + timedelta(hours=1),
    )
    async with svc.repository.transaction() as tx:
        await tx.put_budget(budget)
        await tx.put_quota(quota)
        await tx.put_workload(_job("live", state=rec.WorkloadState.RUNNING))
        await tx.put_lease(lease)
        await tx.put_workload(_job("queued"))
    doc = await preview_policy_change(svc, MANAGER, SCOPE, {"quota": {"limits": {"cpu": 1}}, "budget": {"limit": 89}})
    assert doc["newly_blocked"] == ["queued"] and doc["unresolved_conflicts"]
    assert doc["quota"]["limits"]["after"] == {"gpu": 3, "cpu": 1}
    assert doc["budget"]["limit"] == {"before": 100, "after": 89}
    queued = next(row for row in doc["effects"] if row["workload_id"] == "queued")
    assert set(queued["after"]["blocks"]) == {"quota", "budget"}
    for patch in ({"limit": 91}, {"limit": 0, "hard_limit": False}):
        plan = await preview_policy_change(svc, MANAGER, SCOPE, {"budget": patch, "expected_revision": 2})
        assert not plan["newly_blocked"] and (plan["unknowns"] or plan["exceptions"])
    async with svc.repository.transaction() as tx:
        assert await tx.get_budget("acme", "r") == budget and await tx.get_quota("acme", "r", None) == quota
        assert await tx.get_lease("busy") == lease and not await tx.list_events()


async def test_elastic_quota_uses_landed_widths_and_rejects_incomplete_accounting():
    svc = _client().app.state.service
    gang = rec.ResourceGang(per_replica=rec.ResourceVector(tpu=1))
    live = _job(
        "live",
        state=rec.WorkloadState.RUNNING,
        provider="gcp",
        required_executor="eyvan-native",
        gang=gang,
        worker_count=4,
        worker_resource_scope="per_worker",
        placement="elastic",
    )
    async with svc.repository.transaction() as tx:
        await tx.put_workload(live)
        await tx.put_workload(_job("queued", gang=gang))
        for cid in ("hidden-a", "hidden-b"):
            await tx.put_lease(
                rec.LeaseRecord(
                    **PROJECT,
                    id=f"lease-{cid}",
                    workload_id=live.id,
                    cell_id=cid,
                    state=rec.LeaseState.ACTIVE,
                    resources=gang,
                    fencing_token="hidden",
                    expires_at=rec.utcnow() + timedelta(hours=1),
                )
            )
            await tx.put_cell(
                rec.CellRecord(
                    id=cid,
                    provider="gcp",
                    provider_project="hidden",
                    region="us-central2",
                    zone="us-central2-b",
                    capacity_backend="gcp-tpu",
                    accelerator_type="v5p-8",
                    provider_options={"node_count": 2, "node_prefix": cid},
                    worker_count=2,
                    capacity=rec.ResourceVector(tpu=2),
                    allocatable=rec.ResourceVector(tpu=2),
                )
            )
    for limit, blocked in ((5, []), (4, ["queued"])):
        doc = await preview_policy_change(svc, MANAGER, SCOPE, {"quota": {"limits": {"tpu": limit}}})
        assert doc["newly_blocked"] == blocked and not doc["unknowns"]
        assert "hidden" not in str(doc)
    async with svc.repository.transaction() as tx:
        lease = await tx.get_lease("lease-hidden-b")
    assert lease is not None
    for update in ({"cell_id": "hidden-missing"}, {"cell_generation": 2}):
        async with svc.repository.transaction() as tx:
            await tx.put_lease(lease.model_copy(update=update))
        with pytest.raises(McpToolError, match="Incomplete elastic lease accounting") as err:
            await preview_policy_change(svc, MANAGER, SCOPE, {"quota": {"limits": {"tpu": 5}}})
        assert err.value.status == 409 and "hidden" not in str(err.value)


def _priced_pool():
    # Pool ResourceLimits default omitted dimensions to zero, unlike a job's ResourceVector.
    resources = rec.ResourceVector(cpu=1, memory_gib=1, tpu=4)
    return rec.CapacityPoolRecord(
        id="pool",
        fleet_name="research",
        node_type="v6e-4",
        provider="gcp",
        provider_project="hidden",
        zone="us-east5-a",
        region="us-east5",
        agent_endpoint="https://hidden.local",
        capacity_backend="gcp-tpu",
        accelerator_type="v6e-4",
        capacity=resources,
        allocatable=resources,
        max_cells=4,
        unit_prices={"tpu": 2.0},
    )


async def _grant_plane(*, expired=False):
    svc = _client().app.state.service
    pool = _priced_pool()
    start = rec.utcnow() - timedelta(hours=2 if expired else 1)
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
        await tx.put_policy(rec.PolicyRecord(**PROJECT, updated_by="root", max_priority=20))
        await tx.put_user(
            rec.UserRecord(subject="alice", email="hidden@example.org", created_by="root", max_tpu_units=2)
        )
        await tx.put_role_grant(rec.RoleGrantRecord(subject="alice", grant=MANAGER.grants[0], granted_by="root"))
        await tx.put_local_grant(
            rec.LocalGrantRecord(
                **PROJECT,
                id="local_0000000000000001",
                issuer="root",
                subject="alice",
                fleet=pool.fleet_name,
                shape=pool.accelerator_type,
                reason="private deadline",
                starts_at=start,
                expires_at=start + timedelta(minutes=90),
                tpu_quota_delta=4,
                priority_ceiling=55,
            )
        )
        await tx.put_workload(
            _job(
                "pinned",
                required_labels={rec.POOL_LABEL: pool.id},
                intra_band_priority=50,
                gang=rec.ResourceGang(per_replica=rec.ResourceVector(tpu=4)),
            )
        )
    return svc


async def test_local_limits_follow_owner_and_simulated_baselines_without_exposing_grant():
    svc = await _grant_plane()
    async with svc.repository.transaction() as tx:
        await tx.put_workload(_job("generic", intra_band_priority=50))
        await tx.put_workload(
            _job("other", required_labels={rec.POOL_LABEL: "pool"}, intra_band_priority=50).model_copy(
                update={"created_by": "bob"}
            )
        )
    doc = await preview_policy_change(svc, MANAGER, SCOPE, {"budget": {"limit": 0}})
    assert doc["newly_blocked"] == ["pinned"]
    assert doc["unresolved_conflicts"]["priority"] == 2
    assert all(secret not in str(doc) for secret in ("private deadline", "local_0000000000000001", "hidden", "alice"))
    args = {"changes": {"max_priority": 10}, "team": {"subject": "alice", "max_tpu_units": 0}}
    doc = await preview_policy_change(svc, ADMIN, SCOPE, args)
    assert doc["unresolved_conflicts"] == {"priority": 2}
    args["team"]["guaranteed_tpu_units"] = 0
    doc = await preview_policy_change(svc, ADMIN, SCOPE, args)
    assert doc["newly_blocked"] == ["pinned"] and doc["effects"][0]["after"]["blocks"] == ["borrowing"]
    doc = await preview_policy_change(svc, ADMIN, SCOPE, {"team": {"subject": "alice", "allowed_fleets": ["east"]}})
    row = next(r for r in doc["effects"] if r["workload_id"] == "pinned")
    assert row["before"]["blocks"] == [] and set(row["after"]["blocks"]) == {"priority", "team_cap", "fleet"}


async def test_disabled_governance_ignores_local_grants():
    svc = await _grant_plane()
    svc.governance_enabled = False
    doc = await preview_policy_change(svc, MANAGER, SCOPE, {"changes": {"max_priority": 50}})
    assert doc["effects"][0]["before"]["blocks"] == ["priority"]
    assert not doc["unresolved_conflicts"]


async def test_later_granted_job_does_not_displace_earlier_baseline_job():
    svc = await _grant_plane()
    small = _job("small", gang=rec.ResourceGang(per_replica=rec.ResourceVector(tpu=2)))
    async with svc.repository.transaction() as tx:
        await tx.put_workload(small.model_copy(update={"created_at": rec.utcnow() - timedelta(minutes=5)}))
    doc = await preview_policy_change(svc, ADMIN, SCOPE, {"team": {"subject": "alice", "max_tpu_units": 1}})
    assert doc["newly_blocked"] == ["small"] and doc["unresolved_conflicts"] == {"team_cap": 1}


async def test_expired_pending_request_no_longer_consumes_team_capacity():
    svc = await _grant_plane(expired=True)
    async with svc.repository.transaction() as tx:
        await tx.put_workload(_job("small", gang=rec.ResourceGang(per_replica=rec.ResourceVector(tpu=2))))
    doc = await preview_policy_change(svc, ADMIN, SCOPE, {"team": {"subject": "alice", "max_tpu_units": 1}})
    assert doc["newly_blocked"] == ["small"]
    assert doc["unresolved_conflicts"] == {"priority": 1, "team_cap": 2}


async def test_budget_prices_and_resource_hours_scale_with_group_and_duration():
    svc = _client().app.state.service
    pool = _priced_pool()
    resources = rec.ResourceVector(cpu=1, memory_gib=1, tpu=4)
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
        await tx.put_workload(
            _job(
                "wide", gang=rec.ResourceGang(per_replica=resources), cell_group_count=2, estimated_duration_seconds=1800
            )
        )
    for budget, blocked in (
        ({"limit": 8}, False),
        ({"limit": 7.99}, True),
        ({"limit": 10, "accelerator_hour_limits": {"tpu": 3}}, True),
    ):
        doc = await preview_policy_change(svc, MANAGER, SCOPE, {"budget": budget})
        assert not doc["unknowns"] and bool(doc["newly_blocked"]) is blocked and "hidden" not in str(doc)
    async with svc.repository.transaction() as tx:
        await tx.put_capacity_pool(pool.model_copy(update={"unit_prices": {}}))
    doc = await preview_policy_change(svc, MANAGER, SCOPE, {"budget": {"limit": 100}})
    assert doc["newly_blocked"] == ["wide"] and doc["unknowns"] and doc["unresolved_conflicts"]["unpriced"]


async def test_settled_budget_alone_exceeds_limit_and_rolled_period_is_not_written():
    svc = _client().app.state.service
    budget = rec.BudgetRecord(**PROJECT, updated_by="root", limit=100, spent=80, period="daily")
    async with svc.repository.transaction() as tx:
        await tx.put_budget(budget)
    args = {"budget": {"limit": 79}}
    doc = await preview_policy_change(svc, MANAGER, SCOPE, args)
    assert doc["unresolved_conflicts"]["budget_commitments"] and not doc["newly_blocked"]
    rolled = budget.model_copy(update={"period_started_at": rec.utcnow() - timedelta(days=2)})
    async with svc.repository.transaction() as tx:
        await tx.put_budget(rolled)
    assert not (await preview_policy_change(svc, MANAGER, SCOPE, args))["unresolved_conflicts"]
    async with svc.repository.transaction() as tx:
        assert await tx.get_budget("acme", "r") == rolled


async def test_partial_hour_limit_does_not_remove_other_caps_and_large_previews_keep_counts():
    svc = _client().app.state.service
    budget = rec.BudgetRecord(**PROJECT, updated_by="root", limit=100, accelerator_hour_limits={"tpu": 0})
    async with svc.repository.transaction() as tx:
        await tx.put_budget(budget)
        for index in range(65):
            await tx.put_workload(_job(f"job-{index:02d}", gang=rec.ResourceGang(per_replica=rec.ResourceVector(tpu=1))))
    patch = {"budget": {"accelerator_hour_limits": {"gpu": 3}}}
    doc = await preview_policy_change(svc, MANAGER, SCOPE, patch)
    assert doc["unresolved_conflicts"]["budget"] == 65 and not doc["affected_workload_count"]
    patch["budget"]["accelerator_hour_limits"]["tpu"] = 1
    doc = await preview_policy_change(svc, MANAGER, SCOPE, patch)
    assert doc["affected_workload_count"] == 65 and doc["effects_truncated"]
    assert not doc["unresolved_conflicts"] and not doc["newly_blocked"]


async def test_fleet_grant_cannot_be_overridden_by_simulated_tier_or_exempt_hard_cap():
    svc = _client().app.state.service
    user = rec.UserRecord(subject="alice", email="hidden@example.org", created_by="root", approval_tpu_threshold=1)
    grant = rec.RoleGrantRecord(subject="alice", grant=rec.RoleGrant(role=rec.Role.FLEET_ADMIN), granted_by="root")
    async with svc.repository.transaction() as tx:
        await tx.put_user(user)
        await tx.put_role_grant(grant)
        await tx.put_workload(_job("job", gang=rec.ResourceGang(per_replica=rec.ResourceVector(tpu=4))))
    args = {"team": {"subject": "alice", "tier": "user", "max_tpu_units": 2}}
    doc = await preview_policy_change(svc, ADMIN, SCOPE, args)
    assert "tier" not in doc["team"] and doc["effects"][0]["after"]["blocks"] == ["team_cap"]
    assert any("fleet-admin" in e for e in doc["exceptions"])
    async with svc.repository.transaction() as tx:
        assert await tx.list_role_grants() == [grant] and await tx.get_user("alice") == user
