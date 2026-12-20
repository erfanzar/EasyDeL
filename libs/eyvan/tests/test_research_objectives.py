# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Research decisions use only completed attempts and the owner's pinned objective."""

from datetime import timedelta

import pytest
from test_research_plans import ALICE as HEADERS
from test_research_plans import _client, _plan_body
from test_research_runner import ADMIN, ALICE, _approved, _jobs, _plan, _service, _workloads

from eyvan import records as rec
from eyvan.server.api.mcp_research import research_summary
from eyvan.server.api.mcp_routes import McpScope
from eyvan.server.api.research_routes import plan_document
from eyvan.server.service._research_helpers import ObservedResearchWorkload
from eyvan.server.service.errors import ConflictError, InputError, UnavailableError
from eyvan.server.service.research_losses import LOSS_READ_GRACE_S
from eyvan.server.service.research_results import round_scores, waiting_for_scores

pytestmark = pytest.mark.anyio
SCOPE = McpScope("acme", "r")
OBJECTIVE = {"metric": "eval_accuracy", "direction": "max", "target": 0.9, "plateau_rounds": 1, "min_delta": 0.01}


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def _provider(svc):
    return await svc.create_assistant_provider(ADMIN, name="fake", base_url="http://provider.test/v1", models=["m1"])


async def _finish(svc, wid, score, *, state=rec.WorkloadState.SUCCEEDED):
    async with svc.repository.transaction() as tx:
        workload = await tx.get_workload(wid)
        await tx.put_workload(workload.model_copy(update={"state": state, "attempt": 2}))
        for rank, attempt, metrics in [(0, 1, {"eval_accuracy": 1.0}), (1, 2, {"eval_accuracy": score})]:
            await tx.put_progress_report(
                wid, rec.UserProgressReport(rank=rank, attempt=attempt, step=42, metrics=metrics)
            )


async def test_controller_disabled_blocks_iterating_plan_before_any_write(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    http = _client()
    result = http.post("/api/v1/research/plans", headers=HEADERS, json=_plan_body(iterate=True))
    assert result.status_code == 503 and "controller" in result.json()["detail"]
    assert http.get("/api/v1/research/plans", headers=HEADERS).json() == {"plans": []}


async def test_pins_provider_and_refuses_changed_destination_before_approval_or_admission():
    svc = _service()
    with pytest.raises(UnavailableError, match="provider"):
        await _approved(svc, iterate=True)
    provider = await _provider(svc)
    args = dict(
        title="sweep", org_id="acme", project_id="r", jobs=_jobs("a"), iterate=True, budget=_plan_body()["budget"]
    )
    draft = await svc.propose_research_plan(ALICE, **args)
    assert (draft.provider_id, draft.model) == (provider.id, "m1")
    approved = await _approved(svc, iterate=True)
    await svc.update_assistant_provider(ADMIN, provider.id, base_url="http://elsewhere.test/v1")
    with pytest.raises(ConflictError, match="provider"):
        await svc.approve_research_plan(ALICE, draft.id)
    await svc.step_research_plans()
    assert (await _plan(svc, approved.id)).state == "failed"
    assert not await _workloads(svc)


@pytest.mark.parametrize(("score", "reason"), [(0.92, "target_reached"), (0.805, "plateau")])
async def test_objective_is_persisted_per_attempt_and_stops_before_third_round(score, reason):
    svc = _service()
    await _provider(svc)
    jobs = _jobs("a")
    jobs[0]["spec"]["backend_options"] = {
        "research_dataset": {"variant": "clean", "revision": "v4", "split": "valid"},
        "hyperparameters": {"learning_rate": 0.03},
    }
    plan = await _approved(svc, jobs=jobs, iterate=True, objective=OBJECTIVE)
    now = rec.utcnow()
    decisions = []

    async def iterate(current, principal, rows):
        decisions.append(current.current_round)
        spec = jobs[0]["spec"]
        opts = spec["backend_options"] | {"hyperparameters": {"learning_rate": 0.02}}
        return {"jobs": [{"name": "trial", "spec": {**spec, "name": "trial", "backend_options": opts}}]}

    for index, value in enumerate((0.8, score)):
        await svc.step_research_plans(now + timedelta(seconds=index * 30), iterate=iterate)
        current = await _plan(svc, plan.id)
        await _finish(svc, current.submitted[index].workload_id, value)
        await svc.step_research_plans(now + timedelta(seconds=index * 30 + 15), iterate=iterate)
    done = await _plan(svc, plan.id)
    assert done.state == "finished" and done.stop_reason == reason and decisions == [0]
    assert len(done.scores) == 2 and done.scores[0].value == 0.8
    assert done.scores[0].attempt == 2 and done.scores[0].rank == 1 and done.scores[0].step == 42
    assert rec.ResearchPlanRecord.model_validate_json(done.model_dump_json()) == done
    # Late reports cannot change the approved round decision.
    await _finish(svc, done.submitted[1].workload_id, 0.99)
    await svc.step_research_plans(now + timedelta(minutes=2), iterate=iterate)
    doc = await research_summary(svc, ALICE, SCOPE, {"plan_id": plan.id, "round": 1})
    assert doc["stop_reason"] == reason and doc["objective"]["direction"] == "max"
    assert len(doc["lineage"]) == 1
    trial = doc["lineage"][0]
    assert trial["score"]["value"] == score and trial["score"]["source"] == "progress_report"
    assert trial["dataset"]["revision"] == "v4" and not trial["dataset_changed"]
    assert trial["parameter_delta"] == {"learning_rate": {"from": 0.03, "to": 0.02}}
    assert doc["deployment_approval_required"] and len(await _workloads(svc)) == 2
    assert plan_document(done, {})["jobs"][1]["score"]["value"] == score


async def test_failed_or_unscored_trials_never_win_and_invalid_data_is_rejected():
    svc = _service()
    jobs = _jobs("a", "b")
    jobs[0]["spec"]["backend_options"] = {"research_dataset": {"variant": "clean"}}
    with pytest.raises(InputError, match="dataset"):
        await _approved(svc, jobs=jobs)
    plan = await _approved(svc, objective=OBJECTIVE)
    now = rec.utcnow()
    await svc.step_research_plans(now)
    left, right = (await _plan(svc, plan.id)).submitted
    await _finish(svc, left.workload_id, 0.99, state=rec.WorkloadState.FAILED)
    await _finish(svc, right.workload_id, 0.0)
    await svc.step_research_plans(now + timedelta(seconds=15))
    done = await _plan(svc, plan.id)
    assert done.state == "finished" and len(done.scores) == 1
    assert done.scores[0].job_index == 1 and done.scores[0].value == 0.0


async def test_only_finite_current_attempt_scores_end_the_grace_period():
    svc = _service()
    plan = await _approved(svc, jobs=_jobs("a"), objective=OBJECTIVE)
    await svc.step_research_plans()
    plan = await _plan(svc, plan.id)
    (workload,) = await _workloads(svc)
    now = rec.utcnow()
    workload = workload.model_copy(update={"state": rec.WorkloadState.SUCCEEDED, "attempt": 2, "updated_at": now})
    observed = {workload.id: ObservedResearchWorkload(workload, 0)}
    submissions = {0: plan.submitted[0]}
    valid = rec.UserProgressReport(rank=1, attempt=2, metrics={"eval_accuracy": 0.4}, reported_at=now)
    stale = valid.model_copy(update={"attempt": 1})
    invalid = valid.model_copy(update={"rank": 0, "metrics": {"eval_accuracy": float("inf")}})
    reports = {workload.id: [invalid, stale]}
    assert round_scores(plan, submissions, observed, reports) == ()
    assert waiting_for_scores(plan, submissions, observed, (), now)
    assert not waiting_for_scores(plan, submissions, observed, (), now + timedelta(seconds=LOSS_READ_GRACE_S))
    reports[workload.id].append(valid)
    scores = round_scores(plan, submissions, observed, reports)
    assert len(scores) == 1 and scores[0].value == 0.4
    assert not waiting_for_scores(plan, submissions, observed, scores, now)


@pytest.mark.parametrize("objective", [None, {"metric": "loss", "direction": "min"}])
async def test_cached_partial_log_is_only_a_score_for_legacy_plans(objective):
    svc = _service()
    plan = await _approved(svc, jobs=_jobs("a"), objective=objective)
    await svc.step_research_plans()
    plan = await _plan(svc, plan.id)
    (workload,) = await _workloads(svc)
    workload = workload.model_copy(update={"state": rec.WorkloadState.SUCCEEDED, "attempt": 2})
    observed = {workload.id: ObservedResearchWorkload(workload, 0)}
    partial = rec.ResearchLoss(final=0.01, last_step=10, total_steps=100)
    submissions = {0: plan.submitted[0].model_copy(update={"loss": partial})}
    report = rec.UserProgressReport(rank=0, attempt=2, metrics={"loss": 0.4})
    (score,) = round_scores(plan, submissions, observed, {workload.id: [report]})
    if objective is None:
        assert score.source == "training_log" and score.value == 0.01
    else:
        assert score.source == "progress_report" and score.value == 0.4


@pytest.mark.parametrize(("metric", "output"), [("eval_accuracy", ""), ("loss", ""), ("loss", "| 10/100 [loss=0.01]")])
async def test_late_progress_completes_only_the_missing_successful_trial(metric, output):
    svc = _service()
    objective = OBJECTIVE if metric == "eval_accuracy" else {"metric": "loss", "direction": "min"}
    plan = await _approved(svc, objective=objective)
    now = rec.utcnow()
    await svc.step_research_plans(now)
    left, right = (await _plan(svc, plan.id)).submitted
    async with svc.repository.transaction() as tx:
        for item, attempt in ((left, 2), (right, 1)):
            wl = await tx.get_workload(item.workload_id)
            await tx.put_workload(wl.model_copy(update={"state": rec.WorkloadState.SUCCEEDED, "attempt": 2}))
            await tx.put_progress_report(
                item.workload_id, rec.UserProgressReport(rank=0, attempt=attempt, metrics={metric: 0.5})
            )

    async def read_logs(wid):
        return output

    await svc.step_research_plans(now + timedelta(seconds=15), read_logs=read_logs)
    assert (await _plan(svc, plan.id)).state == "running"
    async with svc.repository.transaction() as tx:
        await tx.put_progress_report(right.workload_id, rec.UserProgressReport(rank=1, attempt=2, metrics={metric: 0.0}))
    await svc.step_research_plans(now + timedelta(seconds=30), read_logs=read_logs)
    done = await _plan(svc, plan.id)
    assert done.state == "finished" and [s.value for s in done.scores] == [0.5, 0.0]
    assert all(s.attempt == 2 and s.source == "progress_report" for s in done.scores)


@pytest.mark.parametrize("objective", [OBJECTIVE, {"metric": "loss", "direction": "min"}])
async def test_missing_objective_metric_stops_without_a_provider_decision(objective):
    svc = _service()
    await _provider(svc)
    plan = await _approved(svc, jobs=_jobs("a"), objective=objective, iterate=True)
    now = rec.utcnow()
    await svc.step_research_plans(now)
    wid = (await _plan(svc, plan.id)).submitted[0].workload_id
    async with svc.repository.transaction() as tx:
        wl = await tx.get_workload(wid)
        await tx.put_workload(wl.model_copy(update={"state": rec.WorkloadState.SUCCEEDED, "updated_at": now}))

    async def never(*args):
        pytest.fail("a plan with no score cannot expand")

    async def partial(wid):
        return "| 10/100 [loss=0.01]"

    await svc.step_research_plans(now + timedelta(seconds=LOSS_READ_GRACE_S - 1), iterate=never, read_logs=partial)
    assert (await _plan(svc, plan.id)).state == "running"
    await svc.step_research_plans(now + timedelta(seconds=LOSS_READ_GRACE_S), iterate=never, read_logs=partial)
    done = await _plan(svc, plan.id)
    assert not done.scores and done.stop_reason == "no_score" and done.state == "finished"
    if objective["metric"] == "loss":
        assert not done.submitted[0].loss or done.submitted[0].loss.final is None
    else:
        assert done.submitted[0].loss.final == 0.01
