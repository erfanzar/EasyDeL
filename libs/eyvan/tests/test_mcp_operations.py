# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only operations under the caller's actual grants, using the in-memory plane."""

import asyncio

import pytest
from test_mcp_server import ADMIN, DEV_ALICE, HELLO, ORIGIN, PASSWORD, _bearer, _call, _client, _rpc
from test_mcp_server import _isolated_home as _isolated_home
from test_reclaim_decisions import OTHER, OWNER, REQUEST, _borrowed

from eyvan import records as rec
from eyvan.server.service._control_plane.shared import storage_scope

SCOPE = {"org_id": "acme", "project_id": "r"}
MANAGER = {**DEV_ALICE, "X-Eyvan-Roles": "project_admin"}


def _submitted(http):
    failed, doc = _call(http, "submit_workload", {"spec": {**HELLO, "intra_band_priority": 100}}, headers=DEV_ALICE)
    assert not failed, doc
    return doc["workload"]["id"]


def test_preview_reclaim_matches_team_rules_and_hides_other_users() -> None:
    http = _client(default_reclaim_grace_s=275)
    for headers in (ADMIN, DEV_ALICE):
        query = {"tpu_units": 8}
        expected = http.get("/api/v1/team/reclaim/plan", params=query, headers=headers).json()
        failed, doc = _call(http, "preview_reclaim", query, headers=headers)
        assert not failed and expected.items() <= doc.items()
        assert doc["default_grace_seconds"] == 275 and not doc["issued"]
        assert ("victims" in doc) is (headers is ADMIN)
        assert ("borrowed_by" in doc) is (headers is ADMIN)
    for bad in (0, 1000001, True, 1.5):
        failed, err = _call(http, "preview_reclaim", {"tpu_units": bad}, headers=DEV_ALICE)
        assert failed and err["status"] == 400
    failed, err = _call(_client(team_mode=False), "preview_reclaim", {"tpu_units": 2}, headers=DEV_ALICE)
    assert failed and err["status"] == 404


def test_team_capacity_distinguishes_admission_and_active_usage_and_protects_peers() -> None:
    http = _client(default_reclaim_grace_s=275)
    alice = _bearer(http, "alice")
    bob = _bearer(http, "bob", project="s")
    for subject in ("alice", "bob"):
        response = http.put(
            f"/api/v1/team/users/{subject}/rules",
            headers=ADMIN,
            json={"guaranteed_tpu_units": 8, "max_tpu_units": 32, "can_borrow": True},
        )
        assert response.is_success, response.text
    spec = {**HELLO, "gang": {"per_replica": {"tpu": 8}}, "accelerator_type": "v5p-8", "priority_band": "batch"}
    ids = [_call(http, "submit_workload", {"spec": spec}, headers=bob)[1]["workload"]["id"] for _ in range(3)]

    async def activate():
        async with http.app.state.service.repository.transaction() as tx:
            for wid in ids[:2]:
                job = await tx.get_workload(wid)
                await tx.put_workload(job.model_copy(update={"state": rec.WorkloadState.RUNNING, "remote_id": "hidden"}))

    asyncio.run(activate())
    failed, report = _call(http, "team_capacity", {}, headers=bob)
    assert not failed, report
    assert report == http.get("/api/v1/team/me/capacity", headers=bob).json()
    assert report["tpu_units_in_use_or_queued"] == 24 and report["active_tpu_units"] == 16
    assert report["borrowed_tpu_units"] == 8 and report["cap_headroom_tpu_units"] == 8
    assert report["guaranteed_tpu_units"] == 8 and report["can_borrow"]
    assert report["active_tpu_by_priority"] == {"batch": 16}
    assert _call(http, "team_capacity", {"subject": "bob"}, headers=alice)[0]
    assert _call(http, "team_capacity", {}, headers=alice)[1]["borrowed_tpu_units"] == 0
    assert _call(_client(team_mode=False), "team_capacity", {}, headers=DEV_ALICE)[1]["status"] == 404
    for accelerator, expected in (("v5p-8", True), ("v6e-8", False)):
        query = {"tpu_units": 8, "required_accelerator_type": accelerator}
        failed, preview = _call(http, "preview_reclaim", query, headers=alice)
        assert not failed and preview["allowed"] is expected, preview
        assert preview["remaining_guarantee_tpu_units"] == 8 and not preview["issued"]
        assert not any(value in str(preview) for value in [*ids, "bob", "hidden"])
        assert http.get("/api/v1/team/reclaim/plan", params=query, headers=alice).json().items() <= preview.items()
    for pools in ([], [""], [3], "pool", ["a"] * 65):
        assert _call(http, "preview_reclaim", {"tpu_units": 8, "compatible_pool_ids": pools}, headers=alice)[0]
    assert not _call(http, "preview_reclaim", {"tpu_units": 8, "compatible_pool_ids": ["elsewhere"]}, headers=alice)[1][
        "allowed"
    ]
    assert _call(http, "team_capacity", {}, headers=bob)[1] == report
    evidence = _call(http, "recovery_status", {"workload_id": ids[0]}, headers=bob)[1]
    assert evidence["reclaim"]["grace_seconds"] == 275 and evidence["reclaim"]["deadline_at"] is None
    assert not evidence["reclaim"]["checkpoint_hook_ready"] and not evidence["reclaim"]["pending"]


def test_spend_and_timeline_are_project_scoped_and_resumable() -> None:
    http = _client()
    wid = _submitted(http)
    _submitted(http)
    failed, doc = _call(http, "explain_spend", {}, headers=DEV_ALICE)
    assert not failed and doc["budget"] is None and doc["workloads"] == 2
    failed, grouped = _call(http, "explain_spend", {"window": "7d", "group_by": "pool", "limit": 2}, headers=DEV_ALICE)
    assert not failed and grouped["group_by"] == "pool" and grouped["window"] == "7d", grouped
    failed, doc = _call(http, "explain_spend", {"workload_id": wid}, headers=DEV_ALICE)
    assert not failed and doc["workload"]["workload_id"] == wid and doc["workload"]["leases"] == 0
    failed, first = _call(http, "incident_timeline", {"limit": 1}, headers=DEV_ALICE)
    assert not failed and first["events"][0]["entity_id"] == wid and "payload" not in first["events"][0]
    assert "timeline" in first
    args = {"cursor": first["next_cursor"], "limit": 1}
    failed, second = _call(http, "incident_timeline", args, headers=DEV_ALICE)
    assert not failed and second["events"][0]["sequence"] > first["events"][0]["sequence"]
    assert _call(http, "incident_timeline", {**args, "entity_id": wid}, headers=DEV_ALICE)[0]
    for name in ("explain_spend", "incident_timeline", "artifact_impact"):
        args = {"org_id": "acme", "project_id": "s"}
        if name == "artifact_impact":
            args["uri"] = "eyvan://results/other"
        failed, err = _call(http, name, args, headers=DEV_ALICE)
        assert failed and err["status"] == 403
    failed, err = _call(http, "explain_spend", {"workload_id": wid, "org_id": "acme", "project_id": "s"}, headers=ADMIN)
    assert failed and err["status"] == 404


def test_policy_preview_checks_existing_work_without_changing_admission() -> None:
    http = _client()
    wid = _submitted(http)
    args = {"changes": {"max_priority": 4}}
    assert _call(http, "preview_policy_change", args, headers=DEV_ALICE)[0]
    failed, plan = _call(http, "preview_policy_change", args, headers=MANAGER)
    assert not failed and not plan["applied"] and plan["newly_blocked"] == [wid]
    assert plan["changes"]["max_priority"] == {"before": 1000, "after": 4}
    failed, quota = _call(http, "preview_policy_change", {"quota": {"limits": {"tpu": 8}}}, headers=MANAGER)
    assert not failed and not quota["applied"] and quota["quota"], quota
    for bad in (65535, True, -1):
        assert _call(http, "preview_policy_change", {"changes": {"max_priority": bad}}, headers=MANAGER)[0]
    for name in ("org_id", "revision", "allowed_secret_references", "typo"):
        assert _call(http, "preview_policy_change", {"changes": {name: "x"}}, headers=MANAGER)[0]
    assert _submitted(http) != wid


def test_review_capacity_request_is_not_an_approval() -> None:
    http = _client()
    body = {"kind": "capacity", "summary": "More TPUs", "details": {"internal": "never-emit"}}
    failed, receipt = _call(http, "file_request", body, headers=DEV_ALICE)
    assert not failed, receipt
    args = {"request_id": receipt["id"]}
    failed, err = _call(http, "review_capacity_request", args, headers=DEV_ALICE)
    assert failed and err["status"] == 403
    failed, doc = _call(http, "review_capacity_request", args, headers=ADMIN)
    assert not failed and doc["state"] == "open" and not doc["resolved"] and "never-emit" not in str(doc)
    assert not doc["can_resolve"] and "dashboard" in doc["note"]
    assert _call(http, "list_my_requests", {}, headers=DEV_ALICE)[1][0]["state"] == "open"


@pytest.mark.parametrize("resolution", ["approved", "declined"])
def test_request_decisions_need_an_interactive_administrator(resolution) -> None:
    http = _client(public_url=ORIGIN)
    admin = _bearer(http, "boss", role="fleet_admin")
    alice = _bearer(http, "alice")
    body = {"kind": "approval", "summary": "Please review"}
    request_id = _call(http, "file_request", body, headers=alice)[1]["id"]
    path = f"/api/v1/team/requests/{request_id}/resolve"
    decision = {"resolution": resolution}
    arguments = {"method": "POST", "path": path, "body": decision}
    failed, error = _call(http, "eyvan_api_call", arguments, headers=admin)
    assert failed and error["status"] == 403
    assert http.post(path, headers=admin, json=decision).status_code == 401
    assert http.post(path, headers=ADMIN, json=decision).status_code == 401
    assert _call(http, "list_my_requests", {}, headers=alice)[1][0]["state"] == "open"
    assert http.post(path, headers=admin, json={"resolution": "withdrawn"}).status_code == 403
    assert http.post(path, headers=alice, json={"resolution": "withdrawn"}).json()["state"] == "withdrawn"

    request_id = _call(http, "file_request", body, headers=alice)[1]["id"]
    path = f"/api/v1/team/requests/{request_id}/resolve"
    for who in ("alice", "boss"):
        login = http.post("/api/v1/team/login", json={"email": f"{who}@example.com", "password": PASSWORD})
        assert login.is_success and http.cookies
        assert http.post(path, headers={"Origin": "https://elsewhere.test"}, json=decision).status_code == 403
        answer = http.post(path, headers={"Origin": ORIGIN}, json=decision)
        if who == "alice":
            assert answer.status_code == 403
            http.cookies.clear()
        else:
            assert answer.status_code == 200 and answer.json()["state"] == resolution
            assert answer.json()["resolved_by"] == "boss"


@pytest.fixture
def held_job():
    http = _client(public_url=ORIGIN)
    _bearer(http, "boss", role="fleet_admin")
    alice = _bearer(http, "alice")
    rules = http.put("/api/v1/team/users/alice/rules", headers=ADMIN, json={"approval_tpu_threshold": 0})
    assert rules.is_success, rules.text
    spec = {**HELLO, "gang": {"per_replica": {"tpu": 8}}}
    failed, submitted = _call(http, "submit_workload", {"spec": spec}, headers=alice)
    assert not failed, submitted
    wid = submitted["workload"]["id"]

    async def records(state):
        async with http.app.state.service.repository.transaction() as tx:
            [request] = await tx.list_team_requests(subject="alice", state=state)
            assert request.kind == "approval" and request.details["held_workload_id"] == wid
            job = await tx.get_workload(wid)
            return request, job

    request, job = asyncio.run(records("open"))
    assert job.state is rec.WorkloadState.PENDING and not job.schedulable
    return http, alice, request, job, records


def _login_boss(http):
    login = http.post("/api/v1/team/login", json={"email": "boss@example.com", "password": PASSWORD})
    assert login.is_success and http.cookies


@pytest.mark.parametrize("resolution", ["approved", "declined", "withdrawn"])
def test_held_job_decision_is_applied_once(held_job, resolution) -> None:
    http, alice, request, _, records = held_job
    path = f"/api/v1/team/requests/{request.id}/resolve"
    if resolution == "withdrawn":
        headers = alice
        actor = "alice"
    else:
        _login_boss(http)
        headers = {"Origin": ORIGIN}
        actor = "boss"
    decision = {"resolution": resolution}
    answer = http.post(path, headers=headers, json=decision)
    assert answer.status_code == 200, answer.text
    assert answer.json()["state"] == resolution and answer.json()["resolved_by"] == actor
    resolved, job = asyncio.run(records(resolution))
    assert resolved.id == request.id and resolved.resolved_by == actor
    if resolution == "approved":
        assert job.state is rec.WorkloadState.PENDING and job.schedulable
    else:
        assert job.state is rec.WorkloadState.CANCELLED and not job.schedulable

    assert http.post(path, headers=headers, json=decision).status_code == 409
    assert asyncio.run(records(resolution)) == (resolved, job)


@pytest.mark.parametrize("revoke", ["grant", "session"])
@pytest.mark.parametrize("resolution", ["approved", "declined"])
def test_dashboard_request_decision_rechecks_authority_before_changing_a_held_job(
    monkeypatch, revoke, resolution, held_job
) -> None:
    http, _, request, job, records = held_job
    _login_boss(http)
    service = http.app.state.service
    resolve = service.resolve_team_request

    async def revoke_before_decision(principal, *args, **kwargs):
        assert service.authorizer.allows(principal, rec.Permission.MANAGE_FLEET)
        if revoke == "session":
            [cookie] = http.cookies.values()
            await service.end_session(cookie)
        else:
            async with service.repository.transaction() as tx:
                [grant] = await tx.list_role_grants(subject="boss")
                assert await tx.delete_role_grant(grant.key)
        return await resolve(principal, *args, **kwargs)

    monkeypatch.setattr(service, "resolve_team_request", revoke_before_decision)
    path = f"/api/v1/team/requests/{request.id}/resolve"
    answer = http.post(path, headers={"Origin": ORIGIN}, json={"resolution": resolution})
    assert answer.status_code in {403, 404}
    assert asyncio.run(records("open")) == (request, job)


def test_artifact_impact_and_federation_status_do_not_expose_secrets() -> None:
    http = _client()
    wid = _submitted(http)
    uri = "eyvan://results/current"

    async def seed():
        async with http.app.state.service.repository.transaction() as tx:
            await tx.put_managed_artifact(rec.ManagedArtifactRecord(**SCOPE, uri=uri, kind="result", size_bytes=123))
            await tx.put_artifact_reference(rec.ArtifactReferenceRecord(**SCOPE, id="ref1", uri=uri, workload_id=wid))
            await tx.put_budget(rec.BudgetRecord(**SCOPE, limit=200, spent=17, updated_by="admin"))

    asyncio.run(seed())
    failed, doc = _call(http, "artifact_impact", {"uri": uri}, headers=DEV_ALICE)
    assert not failed and doc["active_workloads"] == [wid] and doc["charged_bytes"] == 123 and uri not in str(doc)
    assert doc["collectable_now"] is False
    assert "retention" in doc and "lineage" in doc and doc["estimated_reclaimable_bytes"] == 0
    assert _call(http, "federation_status", {}, headers=DEV_ALICE)[0]
    failed, doc = _call(http, "federation_status", {**SCOPE, "limit": 1}, headers=ADMIN)
    assert not failed and "entries" in doc and "local" in doc, doc
    assert not failed and doc["budget"]["local_spent"] == 17 and doc["active_quota_grants"] == 0
    assert "token" not in str(doc)


def test_fleet_preview_uses_real_pool_limits_without_changing_capacity() -> None:
    http = _client()
    resources = rec.ResourceVector(cpu=8, memory_gib=16, tpu=8)
    pool = rec.CapacityPoolRecord(
        id="a-8",
        fleet_name="research",
        node_type="v6e-8",
        provider="gcp",
        region="us-east5",
        provider_project="demo",
        zone="us-east5-b",
        accelerator_type="v6e-8",
        capacity=resources,
        allocatable=resources,
        agent_endpoint="https://hidden.local",
        min_cells=1,
        max_cells=4,
    )

    async def seed():
        async with http.app.state.service.repository.transaction() as tx:
            await tx.put_capacity_pool(pool)

    asyncio.run(seed())
    args = {"pool_id": pool.id, "max_cells": 2}
    for name, params in (("fleet_health", {}), ("preview_fleet_change", args)):
        failed, err = _call(http, name, params, headers=DEV_ALICE)
        assert failed and err["status"] == 403
    failed, plan = _call(http, "preview_fleet_change", args, headers=ADMIN)
    assert not failed and not plan["applied"] and plan["after"]["max_cells"] == 2
    assert plan["before"]["max_cells"] == 4 and "hidden.local" not in str(plan)
    failed, expansion = _call(
        http, "preview_fleet_change", {**args, "action": "expand", "max_cells": 6, "warm_cells": 3}, headers=ADMIN
    )
    assert not failed and expansion["after"]["max_cells"] == 6 and not expansion["applied"], expansion
    failed, shutdown = _call(http, "preview_fleet_change", {"pool_id": pool.id, "action": "shutdown"}, headers=ADMIN)
    assert not failed and shutdown["blocked"] and not shutdown["applied"], shutdown
    for bad in (0, True, -1, 10001):
        assert _call(http, "preview_fleet_change", {**args, "max_cells": bad}, headers=ADMIN)[0]
    failed, health = _call(http, "fleet_health", {"fleet_name": "research"}, headers=ADMIN)
    assert not failed and health["pools"][0]["max_cells"] == 4 and "hidden.local" not in str(health)
    assert "heartbeat_stale_after_s" in health and "queue_depth" in health["pools"][0]


@pytest.mark.parametrize("name", ["preview_placement", "preview_capacity_options"])
def test_placement_http_preview_never_reserves_or_submits(name):
    http = _client()
    args = {"spec": HELLO, "duration_hours": 1.5, "max_cost": 100, "limit": 2}
    failed, result = _call(http, name, args, headers=DEV_ALICE)
    assert not failed, result
    assert not result["submitted"] and not result["acquisition"]["started"]
    assert result["duration_hours"] == 1.5
    assert _call(http, "list_workloads", {}, headers=DEV_ALICE)[1]["workloads"] == []


@pytest.mark.parametrize(
    "name",
    [
        "preview_reclaim",
        "fleet_health",
        "preview_fleet_change",
        "incident_timeline",
        "review_capacity_request",
        "preview_policy_change",
        "artifact_impact",
        "explain_spend",
        "federation_status",
        "preview_placement",
        "preview_capacity_options",
    ],
)
def test_operator_tools_are_read_only(name) -> None:
    tools = _rpc(_client(), "tools/list", headers=ADMIN).json()["result"]["tools"]
    assert next(t for t in tools if t["name"] == name)["annotations"]["readOnlyHint"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("settled", [False, True])
async def test_reclaim_operation_target_returns_only_own_receipt_without_replanning(settled, monkeypatch):
    _, svc, controller, wl = await _borrowed()
    plan, _ = await svc.reclaim_borrowed(OWNER, **REQUEST)
    if settled:
        await controller.dispatch_outbox_once()

    async def forbidden(*args, **kwargs):
        pytest.fail("receipt lookup must not plan or reissue a reclaim")

    monkeypatch.setattr(svc, "plan_reclaim_for", forbidden)
    monkeypatch.setattr(svc, "reclaim_borrowed", forbidden)
    # The snapshot disallows mutation; borrower identifiers must never leave the helper.
    async with svc._read_session() as tx:
        expected = {"receipt_id": plan.receipt_id}
        assert await svc._reclaim_operation_target(tx, OWNER, REQUEST["idempotency_key"]) == expected
        assert await svc._reclaim_operation_target(tx, OWNER, REQUEST["idempotency_key"]) == expected
        assert wl.id not in str(expected) and "victims" not in expected
        assert await svc._reclaim_operation_target(tx, OTHER, REQUEST["idempotency_key"]) is None
        admin = rec.Principal(subject="admin", grants=(rec.RoleGrant(role=rec.Role.FLEET_ADMIN),))
        assert await svc._reclaim_operation_target(tx, admin, REQUEST["idempotency_key"]) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["missing_key", "wrong_type", "missing_receipt", "empty_id"])
async def test_reclaim_operation_target_hides_missing_or_incomplete_proof(damage):
    repo, svc, _, _ = await _borrowed()
    await svc.reclaim_borrowed(OWNER, **REQUEST)
    scope = storage_scope("team.reclaim", OWNER.subject)
    async with repo.transaction() as tx:
        receipt = await tx.get_idempotency(scope, "team.reclaim", REQUEST["idempotency_key"])
        changes = {"key": "lookup"}
        if damage == "wrong_type":
            changes["resource_type"] = "workload"
        elif damage == "missing_receipt":
            changes["team_reclaim"] = None
        elif damage == "empty_id":
            changes["resource_id"] = ""
        if damage != "missing_key":
            await tx.put_idempotency(receipt.model_copy(update=changes))
    async with svc._read_session() as tx:
        assert await svc._reclaim_operation_target(tx, OWNER, "lookup") is None
