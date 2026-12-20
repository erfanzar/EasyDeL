# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Research and DAG previews against the in-memory service and MCP transport."""

from datetime import timedelta

import pytest
from test_mcp_server import ADMIN, DEV_ALICE, HELLO, _call, _client

from eyvan import records as rec
from eyvan.server.api.mcp_research import preview_job_graph, research_summary
from eyvan.server.api.mcp_routes import McpScope, McpToolError
from eyvan.server.service.errors import AuthorizationError, NotFoundError
from eyvan.server.service.expansion import ExpansionLimits

pytestmark = pytest.mark.anyio
SCOPE = McpScope("acme", "r")
ALICE = rec.Principal(
    subject="alice", grants=(rec.RoleGrant(role=rec.Role.PROJECT_OPERATOR, org_id="acme", project_id="r"),)
)
PRIVATE = HELLO | {"environment": {"TOKEN": "private-value"}, "metadata": {"key": "private-info"}}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def http(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return _client(controller_enabled=False)


async def _propose(svc):
    return await svc.propose_research_plan(
        ALICE,
        org_id="acme",
        project_id="r",
        title="private-title",
        goal="private-goal",
        jobs=[{"name": "private-job", "spec": PRIVATE}],
        budget={"max_jobs": 3, "max_rounds": 2, "max_chip_hours": 5, "max_wall_seconds": 100},
    )


def _graph(*deps):
    return {"spec": {"nodes": [{"name": str(i), "template": PRIVATE, "depends_on": d} for i, d in enumerate(deps)]}}


async def test_proposal_is_owner_only_and_never_approved(http):
    svc = http.app.state.service
    plan = await _propose(svc)
    args = {"plan_id": plan.id}
    with pytest.raises(NotFoundError):
        await research_summary(svc, ALICE.model_copy(update={"subject": "bob"}), SCOPE, args)
    doc = await research_summary(svc, ALICE, McpScope(None, None), args)
    assert doc["state"] == "proposed" and doc["approval"]["required"] and not doc["approval"]["recorded"]
    assert doc["approval"]["payer"] == "project_workload_budget" and doc["approval"]["iteration_payer"] is None
    assert doc["remaining"] == {"jobs": 3, "rounds": 2, "chip_hours": 5, "wall_seconds": 100}
    assert doc["next_steps"] and "private-" not in str(doc)
    assert await svc.get_research_plan(ALICE, plan.id) == plan


@pytest.mark.parametrize("caller", [DEV_ALICE, ADMIN], ids=["owner", "fleet-admin"])
@pytest.mark.parametrize(("org", "project"), [("acme", "other"), ("other", "r")])
async def test_research_summary_respects_selected_scope(http, caller, org, project):
    plan = await _propose(http.app.state.service)
    args = {"plan_id": plan.id}
    headers = caller | {"X-Eyvan-Org": org, "X-Eyvan-Project": project}
    failed, error = _call(http, "research_summary", args, headers=headers)
    assert failed and error["status"] == 404
    assert "budget" not in error and "lineage" not in error
    headers = caller | {"X-Eyvan-Org": "acme", "X-Eyvan-Project": "r"}
    failed, doc = _call(http, "research_summary", args, headers=headers)
    assert not failed and doc["plan_id"] == plan.id


async def test_terminal_snapshot_stops_clock_and_excludes_notes_and_grants(http):
    svc = http.app.state.service
    plan = await svc.approve_research_plan(ALICE, (await _propose(svc)).id)
    start = rec.utcnow() - timedelta(hours=2)
    finished = plan.model_copy(
        update={
            "state": "finished",
            "started_at": start,
            "finished_at": start + timedelta(seconds=40),
            "submitted": (
                rec.ResearchSubmission(
                    job_index=0, round=0, submitted_at=start, workload_id="wl_missing", loss=rec.ResearchLoss(final=1.5)
                ),
            ),
            "spent": rec.ResearchSpend(chip_hours=6, jobs_submitted=1, rounds=1),
            "notes": (rec.ResearchNote(t=start, kind="note", text="private-body"),),
        }
    )
    async with svc.repository.transaction() as tx:
        await tx.put_research_plan(finished)
    doc = await research_summary(svc, ALICE, SCOPE, {"plan_id": plan.id})
    assert doc["approval"]["recorded"] and not doc["approval"]["required"]
    assert doc["remaining"] == {"jobs": 2, "rounds": 1, "chip_hours": 0, "wall_seconds": 60}
    assert doc["lineage"][0]["state"] == "unavailable" and doc["lineage"][0]["final_loss"] == 1.5
    assert "private-" not in str(doc) and "alice" not in str(doc)


@pytest.mark.parametrize(
    ("deps", "code"),
    [
        ((["1"], ["0"]), "cycle"),
        ((["private-missing"],), "unknown_dependency"),
        ((["0"],), "self_dependency"),
        (([], ["0", "0"]), "duplicate_dependency"),
    ],
)
async def test_graph_errors_are_safe(http, deps, code):
    doc = await preview_job_graph(http.app.state.service, ALICE, SCOPE, _graph(*deps))
    assert not doc["valid"] and not doc["submitted"] and doc["failure"] == code
    assert "private-" not in str(doc)


async def test_graph_scope_and_ceiling(http):
    svc = http.app.state.service
    args = _graph([], ["0"])
    with pytest.raises(AuthorizationError):
        await preview_job_graph(svc, ALICE, McpScope("acme", "other"), args)
    with pytest.raises(McpToolError) as caught:
        await preview_job_graph(svc, ALICE, SCOPE, {"spec": {"org_id": "private-org", **args["spec"]}})
    assert "private-" not in str(caught.value)
    svc.expansion_limits = ExpansionLimits(ceiling=1)
    doc = await preview_job_graph(svc, ALICE, SCOPE, args)
    assert not doc["valid"] and doc["limits"]["max_nodes"] == 1


async def test_preview_root_wave_and_no_mutation(http):
    svc = http.app.state.service
    svc.expansion_limits = ExpansionLimits(wave_size=1)
    args = _graph(["1", "2"], [], [])
    async with svc.repository.transaction() as tx:
        before = await tx.list_events()
    doc = await preview_job_graph(svc, ALICE, SCOPE, args)
    assert doc["valid"] and not doc["submitted"] and not doc["approved"]
    assert doc["order"] == [1, 2, 0] and doc["roots"] == 2 and doc["initially_eligible_roots"] == 1
    assert doc["risks"] and doc["unchecked"] and "private-" not in str(doc)
    async with svc.repository.transaction() as tx:
        assert await tx.list_events() == before and not await tx.list_workloads()


async def test_tools_via_mcp(http):
    svc = http.app.state.service
    plan = await _propose(svc)
    async with svc.repository.transaction() as tx:
        before = await tx.list_events()
    failed, summary = _call(http, "research_summary", {"plan_id": plan.id}, headers=DEV_ALICE)
    assert not failed and summary["state"] == "proposed", summary
    failed, doc = _call(http, "preview_job_graph", _graph(["1"], []), headers=DEV_ALICE)
    assert not failed and doc["valid"] and not doc["submitted"], doc
    assert doc["order"] == [1, 0] and doc["risks"] and doc["unchecked"]
    assert "private-" not in str((doc, summary))
    async with svc.repository.transaction() as tx:
        assert await tx.list_events() == before and not await tx.list_workloads()
        assert await tx.get_research_plan(plan.id) == plan


async def test_summary_pages_bind_actor_scope_plan_and_round_and_do_not_approve(http):
    svc = http.app.state.service
    plan = await svc.propose_research_plan(
        ALICE,
        org_id="acme",
        project_id="r",
        title="private-title",
        jobs=[{"name": f"private-{i}", "spec": {**PRIVATE, "name": f"job-{i}"}} for i in range(64)],
        budget={"max_jobs": 64, "max_chip_hours": 100, "max_wall_seconds": 3600},
    )
    args = {"plan_id": plan.id, "limit": 7, "round": 0}
    failed, first = _call(http, "research_summary", args, headers=DEV_ALICE)
    assert not failed and len(first["lineage"]) == 7 and first["next_cursor"]
    assert not first["approval"]["recorded"] and first["deployment_approval_required"]
    assert "private-" not in str(first)
    cursor = first["next_cursor"]
    for changed, headers in (
        ({"round": 1}, DEV_ALICE),
        ({}, ADMIN | {"X-Eyvan-Org": "acme", "X-Eyvan-Project": "r"}),
        ({"plan_id": (await _propose(svc)).id}, DEV_ALICE),
    ):
        failed, error = _call(http, "research_summary", {**args, "cursor": cursor, **changed}, headers=headers)
        assert failed and error["status"] == 400
    ids = [row["job_index"] for row in first["lineage"]]
    while cursor:
        failed, page = _call(http, "research_summary", {**args, "cursor": cursor}, headers=DEV_ALICE)
        assert not failed and "private-" not in str(page)
        ids.extend(row["job_index"] for row in page["lineage"])
        cursor = page["next_cursor"]
    assert ids == list(range(64))
    query = {"plan_id": plan.id, "section": "jobs", "limit": 12}
    failed, jobs = _call(http, "get_research_plan", query, headers=DEV_ALICE)
    assert not failed and jobs["id"] == plan.id and jobs["total"] == 64
    assert len(jobs["jobs"]) == 12 and "private-" not in str(jobs)
    more = query | {"cursor": jobs["next_cursor"], "limit": 64}
    failed, rest = _call(http, "get_research_plan", more, headers=DEV_ALICE)
    assert not failed and rest["next_cursor"] is None
    assert [row["index"] for row in jobs["jobs"] + rest["jobs"]] == ids
    for changed in ({"section": "budget"}, {"plan_id": (await _propose(svc)).id}, {"limit": False}):
        failed, error = _call(http, "get_research_plan", more | changed, headers=DEV_ALICE)
        assert failed and error["status"] == 400
    assert await svc.get_research_plan(ALICE, plan.id) == plan


async def test_commitments_reduce_rest_and_mcp_headroom_and_separate_overshoot(http):
    from eyvan.server.api.research_routes import plan_document

    svc = http.app.state.service
    plan = await _propose(svc)
    plan = plan.model_copy(
        update={
            "budget": plan.budget.model_copy(update={"max_cost_usd": 20}),
            "spent": rec.ResearchSpend(chip_hours=2, reserved_chip_hours=2.5, settled_cost_usd=3, reserved_cost_usd=5),
        }
    )
    async with svc.repository.transaction() as tx:
        await tx.put_research_plan(plan)
    doc = await research_summary(svc, ALICE, SCOPE, {"plan_id": plan.id})
    assert doc["committed"] == {"chip_hours": 4.5, "cost_usd": 8}
    assert doc["remaining"]["cost_usd"] == 12 and doc["remaining"]["chip_hours"] == 0.5
    assert doc["measured_overshoot"]["chip_hours"] == 0
    assert plan_document(plan, {})["remaining"] == {"jobs": 3, "chip_hours": 0.5, "cost_usd": 12}
    spent = plan.spent.model_copy(update={"chip_hours": 6, "price_coverage_complete": False})
    async with svc.repository.transaction() as tx:
        await tx.put_research_plan(plan.model_copy(update={"spent": spent}))
    doc = await research_summary(svc, ALICE, SCOPE, {"plan_id": plan.id})
    assert doc["remaining"]["cost_usd"] is None and doc["committed"]["cost_usd"] is None
    assert doc["measured_overshoot"]["chip_hours"] == 1


@pytest.mark.parametrize("via_mcp", [False, True])
async def test_owner_losing_project_read_can_still_stop_without_receiving_evidence(http, via_mcp):
    svc = http.app.state.service
    plan = await _propose(svc)
    headers = DEV_ALICE | {"X-Eyvan-Roles": "project_submitter"}
    path = f"/api/v1/research/plans/{plan.id}"
    assert http.get(path, headers=headers).status_code == 404
    assert http.get("/api/v1/research/plans", headers=headers).json() == {"plans": []}
    for name in ("research_summary", "get_research_plan", "approve_research_plan"):
        failed, doc = _call(http, name, {"plan_id": plan.id}, headers=headers)
        assert failed and doc["status"] == 404 and "private-" not in str(doc)
    failed, docs = _call(http, "list_research_plans", {}, headers=headers)
    assert not failed and docs == []
    if via_mcp:
        failed, receipt = _call(http, "stop_research_plan", {"plan_id": plan.id}, headers=headers)
        assert not failed
    else:
        stopped = http.post(f"{path}/stop", headers=headers)
        assert stopped.is_success
        receipt = stopped.json()
    assert receipt == {"id": plan.id, "state": "stopped"}
    assert (await svc.get_research_plan(ALICE, plan.id)).state == "stopped"


async def test_research_pages_and_sections_only_project_safe_progress(http):
    svc = http.app.state.service
    plans = [await _propose(svc) for _ in range(3)]
    query = {"state": "proposed", "limit": 2}
    failed, first = _call(http, "list_research_plans", query, headers=DEV_ALICE)
    assert not failed and first["total"] == 3 and len(first["items"]) == 2
    cont = query | {"cursor": first["next_cursor"]}
    failed, last = _call(http, "list_research_plans", cont, headers=DEV_ALICE)
    assert not failed and last["next_cursor"] is None
    assert {p["id"] for p in first["items"] + last["items"]} == {plan.id for plan in plans}
    failed, error = _call(http, "list_research_plans", cont | {"state": "running"}, headers=DEV_ALICE)
    assert failed and error["status"] == 400
    args = {"plan_id": plans[0].id}
    failed, full = _call(http, "get_research_plan", args, headers=DEV_ALICE)
    assert not failed and "jobs" in full and "budget" in full
    for section, keys in (
        ("summary", {"current_round", "iterate", "jobs_planned"}),
        ("budget", {"budget", "spent", "remaining"}),
        ("jobs", {"jobs"}),
    ):
        failed, doc = _call(http, "get_research_plan", args | {"section": section}, headers=DEV_ALICE)
        assert not failed and doc == {key: full[key] for key in keys | {"id", "state"}}
        assert "private-" not in str(doc)
    failed, error = _call(http, "get_research_plan", args | {"section": "commands"}, headers=DEV_ALICE)
    assert failed and error["status"] == 400


async def test_stale_research_reader_cannot_reuse_a_revoked_grant(http):
    svc = http.app.state.service
    plan = await _propose(svc)
    admin = rec.Principal(subject="root", grants=(rec.RoleGrant(role=rec.Role.FLEET_ADMIN),))
    record = rec.RoleGrantRecord(subject=ALICE.subject, grant=ALICE.grants[0], granted_by=admin.subject)
    await svc.issue_role_grant(admin, record, idempotency_key="read")
    scope = McpScope("acme", "r", credential_grants=())
    assert (await research_summary(svc, ALICE, scope, {"plan_id": plan.id}))["state"] == "proposed"
    assert await svc.revoke_role_grant(admin, record.key)
    with pytest.raises(NotFoundError):
        await research_summary(svc, ALICE, scope, {"plan_id": plan.id})


async def test_research_reads_and_writes_cannot_escape_selected_project(http):
    svc = http.app.state.service
    plan = await _propose(svc)
    headers = DEV_ALICE | {"X-Eyvan-Project": "another"}
    for name in ("get_research_plan", "approve_research_plan", "stop_research_plan"):
        failed, error = _call(http, name, {"plan_id": plan.id}, headers=headers)
        assert failed and error["status"] == 404
    failed, docs = _call(http, "list_research_plans", {}, headers=headers)
    assert not failed and docs == []
    for path, method in (("", "GET"), (f"/{plan.id}", "GET"), (f"/{plan.id}/approve", "POST")):
        args = {"path": f"/api/v1/research/plans{path}"}
        if method == "POST":
            args["method"] = method
        failed, error = _call(http, "eyvan_api_get" if method == "GET" else "eyvan_api_call", args, headers=headers)
        assert failed and error["status"] == 403
    assert await svc.get_research_plan(ALICE, plan.id) == plan
