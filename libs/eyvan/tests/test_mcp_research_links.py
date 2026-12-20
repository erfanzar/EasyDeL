# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Research evidence uses the same visibility and response bounds as tracking tools."""

import httpx
import pytest
from test_mcp_research import _propose
from test_mcp_server import DEV_ALICE, HELLO, _call
from test_mcp_tracking import SCOPE, _experiment
from test_mcp_tracking import tracking as tracking

from eyvan import records as rec
from eyvan.server.api import mcp_api_bridge, mcp_research


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
@pytest.mark.parametrize("case", ["visible", "hidden", "foreign"])
async def test_workflow_only_evaluation_matches_exact_lookup(tracking, case):
    http, *_ = tracking
    svc = http.app.state.service
    plan = await _propose(svc)
    workflow = rec.WorkflowRecord(
        id="wf_eval",
        name="Evaluation",
        org_id=SCOPE["org_id"],
        project_id="other" if case == "foreign" else SCOPE["project_id"],
        owner="bob" if case == "hidden" else "alice",
        mode=rec.EasyDeLWorkflowMode.EVAL,
    )
    workload = rec.WorkloadRecord(
        **SCOPE,
        id="wl_trial",
        created_by="alice",
        spec=HELLO | {"metadata": {"eyvan.workflow_id": workflow.id}},
        state=rec.WorkloadState.FAILED,
    )
    submission = rec.ResearchSubmission(job_index=0, round=0, submitted_at=rec.utcnow(), workload_id=workload.id)
    async with svc.repository.transaction() as tx:
        await tx.put_workflow(workflow)
        await tx.put_workload(workload)
        await tx.put_research_plan(plan.model_copy(update={"submitted": (submission,)}))

    args = {**SCOPE, "workload_id": workload.id}
    failed, exact = _call(http, "get_evaluation", args, headers=DEV_ALICE)
    visible = case == "visible"
    assert failed is not visible, exact
    response = http.get(f"/api/v1/research/plans/{plan.id}", headers=DEV_ALICE)
    assert response.status_code == 200
    failed, summary = _call(http, "research_summary", {"plan_id": plan.id}, headers=DEV_ALICE)
    assert not failed, summary
    assert (response.json()["jobs"][0].get("is_evaluation", False), summary["lineage"][0].get("links", [])) == (
        visible,
        [{"tool": "get_evaluation", "arguments": args}] if visible else [],
    )


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["ok", "down", "oversize", "shrink"])
async def test_trial_links_only_from_visible_page_evidence(tracking, mode, monkeypatch):
    http, runs, _, seen = tracking
    svc = http.app.state.service
    plan = await _propose(svc)
    submitted = tuple(
        rec.ResearchSubmission(job_index=i, round=int(i > 0), submitted_at=rec.utcnow(), workload_id=f"wl_{i}")
        for i in range(3)
    )
    async with svc.repository.transaction() as tx:
        for i in range(3):
            spec = HELLO | {"metadata": {"eyvan.eval_kickoff": "true"} if not i else {}}
            await tx.put_workload(
                rec.WorkloadRecord(
                    **SCOPE,
                    id=f"wl_{i}",
                    created_by="alice",
                    spec=spec,
                    state=rec.WorkloadState.FAILED,
                    failure_reason="private-diagnostics",
                )
            )
        await tx.put_research_plan(
            plan.model_copy(
                update={
                    "jobs": tuple(plan.jobs[0].model_copy(update={"round": s.round}) for s in submitted),
                    "submitted": submitted,
                    "state": "over_budget",
                    "iterate": True,
                    "stop_reason": "wall-clock budget of 100s reached",
                }
            )
        )
    response = http.get(f"/api/v1/research/plans/{plan.id}", headers=DEV_ALICE)
    assert response.status_code == 200
    assert [job.get("is_evaluation", False) for job in response.json()["jobs"]] == [True, False, False]
    assert not seen  # A plan read does not require the tracking service.
    eid = _experiment(http, group_filter=None)
    runs["hidden"]["workload_id"] = "wl_0"
    runs["a"].update(workload_id="wl_0", experiment_id=eid, attempts=1, attempt_list=[{"attempt": 1}])
    runs["b"].update(workload_id="wl_1", experiment_id="private-unknown")
    runs["empty"]["workload_id"] = "wl_2"
    runs["bad"] = {"run_id": "https://private-url", "workload_id": "wl_1"}
    runs["unlinked"] = {"run_id": "wl_1"}
    runs["b"] = runs.pop("b")  # Invalid and implicit matches precede the real non-evaluation run.
    if mode == "oversize":
        monkeypatch.setattr(mcp_api_bridge, "MAX_RESPONSE_BYTES", 5000)
        runs["a"]["config"] = {"blob": "x" * 6000}
    elif mode == "shrink":
        monkeypatch.setattr(mcp_research, "fits_result", lambda doc: len(doc["lineage"]) <= 1)
    elif mode == "down":

        def down(request):
            seen.append(request)
            return httpx.Response(503, json={"detail": "private-error"})

        http.app.state.tracking_transport = httpx.MockTransport(down)
    args = {"plan_id": plan.id, "limit": 2}
    failed, _ = _call(http, "research_summary", args, headers=DEV_ALICE | {"X-Eyvan-User": "bob"})
    assert failed and not seen
    failed, doc = _call(http, "research_summary", args, headers=DEV_ALICE)
    assert not failed and len(seen) == (3 if mode in {"ok", "shrink"} else 1), doc
    assert not any(value in str(doc) for value in ("private-", "hidden", "not-for-agents", "empty", "https://"))
    assert all(request.url.params[k] == v for request in seen for k, v in SCOPE.items())
    if mode in {"ok", "shrink"}:
        assert seen[1].url.params["workload_id"] == "wl_0" and seen[2].url.path.endswith("/runs/a")
    assert (
        doc["stop_reason"] == "wall_clock_budget" and doc["approval"]["iteration_payer"] == "configured_provider_account"
    )
    assert doc["approval"]["payer"] == "project_workload_budget" and doc["recommended_next_approval"]
    if mode == "shrink":
        assert doc["next_cursor"] and len(doc["lineage"]) == 1
        assert {link["tool"] for link in doc["lineage"][0]["links"]} == {
            "run_manifest",
            "experiment_summary",
            "get_evaluation",
        }
        return
    first, second = doc["lineage"]
    assert first["failure_category"] == "workload_failed"
    links = {link["tool"]: link["arguments"] for link in first["links"]}
    assert links.pop("get_evaluation") == {**SCOPE, "workload_id": "wl_0"}
    if mode == "ok":
        assert links == {
            "run_manifest": {**SCOPE, "run_id": "a"},
            "compare_runs": {**SCOPE, "run_ids": ["a", "b"]},
            "experiment_summary": {**SCOPE, "experiment_id": eid},
        }
        assert {link["tool"] for link in second["links"]} == {"run_manifest", "compare_runs"}
        for filters, expected in [
            ({"cursor": doc["next_cursor"], "limit": 1}, ["empty"]),
            ({"round": 1}, ["b", "empty"]),
        ]:
            seen.clear()
            failed, page = _call(http, "research_summary", args | filters, headers=DEV_ALICE)
            assert not failed and len(seen) == 3
            for row, rid in zip(page["lineage"], expected, strict=True):
                assert {link["tool"]: link["arguments"] for link in row["links"]} == {
                    "run_manifest": {**SCOPE, "run_id": rid},
                    "compare_runs": {**SCOPE, "run_ids": ["a", rid]},
                }
        del runs["a"]  # Only the private reference remains, then no reference at all.
        for _ in range(2):
            failed, page = _call(http, "research_summary", args | {"round": 1}, headers=DEV_ALICE)
            assert not failed and "hidden" not in str(page)
            assert [link["tool"] for row in page["lineage"] for link in row["links"]] == ["run_manifest"] * 2
            runs["hidden"].pop("workload_id", None)
    else:
        assert not links and not second.get("links")


@pytest.mark.anyio
@pytest.mark.parametrize("eval_index", [0, 1])
@pytest.mark.parametrize("case", ["current", "wrong_generation", "stale_attempt", "reused", "ambiguous", "saturated"])
async def test_retried_evaluation_links_require_unique_current_attempt(tracking, eval_index, case):
    http, runs, _, seen = tracking
    svc = http.app.state.service
    plan = await _propose(svc)
    ids = ("wl_eval", "wl_train") if eval_index == 0 else ("wl_train", "wl_eval")
    submitted = tuple(
        rec.ResearchSubmission(job_index=i, round=i, submitted_at=rec.utcnow(), workload_id=wid)
        for i, wid in enumerate(ids)
    )
    async with svc.repository.transaction() as tx:
        await tx.put_research_plan(
            plan.model_copy(
                update={"jobs": (plan.jobs[0], plan.jobs[0].model_copy(update={"round": 1})), "submitted": submitted}
            )
        )
        await tx.put_workload(rec.WorkloadRecord(**SCOPE, id="wl_train", created_by="alice", spec=HELLO))
        await tx.put_workload(
            rec.WorkloadRecord(
                **SCOPE,
                id="wl_eval",
                created_by="alice",
                spec=HELLO | {"metadata": {"eyvan.eval_kickoff": "true"}},
                generation=3,
                attempt=2,
            )
        )
        await tx.put_workload_topology(
            rec.WorkloadAttemptTopology.freeze(
                workload_id="wl_eval",
                generation=3,
                attempt=2,
                cells=[
                    rec.WorkloadTopologyCell(cell_id="eval", generation=1, runtime_process_count=1, global_rank_offset=0)
                ],
            )
        )
    runs["b"]["workload_id"] = "wl_train"
    runs["a"].update(workload_id="wl_eval", attempts=1, attempt_list=[{"attempt": 2}])
    if case == "wrong_generation":
        runs["a"]["generation"] = 2
    elif case == "stale_attempt":
        runs["a"]["attempt_list"] = [{"attempt": 1}]
    elif case == "reused":
        runs["a"].update(attempts=2, attempt_list=[{"attempt": 1}, {"attempt": 2}])
    elif case == "saturated":
        for i in range(500):
            runs[f"old{i}"] = runs["a"] | {"run_id": f"old{i}", "generation": 2}
    else:
        # A stale first result must not displace a unique current result, nor may recency break ties.
        runs["empty"].update(workload_id="wl_eval", attempts=1, attempt_list=[{"attempt": 2}])
        if case == "current":
            runs["a"]["generation"] = 2

    failed, doc = _call(http, "research_summary", {"plan_id": plan.id}, headers=DEV_ALICE)
    assert not failed, doc
    assert len(seen) <= 4
    rows = [{link["tool"]: link["arguments"] for link in row["links"]} for row in doc["lineage"]]
    assert rows[eval_index].pop("get_evaluation") == {**SCOPE, "workload_id": "wl_eval"}
    assert rows[1 - eval_index].pop("run_manifest") == {**SCOPE, "run_id": "b"}
    if case == "current":
        assert rows[eval_index].pop("run_manifest") == {**SCOPE, "run_id": "empty"}
        pair = ["empty", "b"] if eval_index == 0 else ["b", "empty"]
        assert rows == [{"compare_runs": {**SCOPE, "run_ids": pair}}] * 2
    else:
        assert rows == [{}, {}]
        if eval_index == 0:
            failed, page = _call(http, "research_summary", {"plan_id": plan.id, "round": 1}, headers=DEV_ALICE)
            assert not failed and [link["tool"] for link in page["lineage"][0]["links"]] == ["run_manifest"]
