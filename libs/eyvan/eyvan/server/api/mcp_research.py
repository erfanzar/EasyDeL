# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Owner-visible research snapshots and scoped workload DAG previews. No runner or submission calls."""

from __future__ import annotations

import math
import re
import typing as tp

from pydantic import ValidationError

from eyvan import records as rec
from eyvan.server.api.mcp_results import fits_result, page_cursor, resume_position
from eyvan.server.api.mcp_routes import _RUN_ID, McpScope, McpToolError, _integer, _Obj, _opt_str
from eyvan.server.api.mcp_tracking import _RUNS, _get, _safe
from eyvan.server.api.research_routes import plan_payers
from eyvan.server.api.schemas import DagSubmitRequest
from eyvan.server.api.tracking_proxy import fetch_enriched_runs
from eyvan.server.api.workflow_routes import _workload_tracker_run
from eyvan.server.service import dag
from eyvan.server.service._research_helpers import iteration_parameters
from eyvan.server.service.errors import AuthorizationError, InputError, NotFoundError
from eyvan.server.service.expansion import ExpansionRefused
from eyvan.server.service.research_results import commitments

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService

_MAX_PAGE_TRIALS = 20


def _dataset(job: rec.ResearchJob) -> _Obj | None:
    options = job.spec.get("backend_options")
    if not isinstance(options, dict) or "research_dataset" not in options:
        return None
    try:
        return rec.ResearchDataset.model_validate(options["research_dataset"]).model_dump(exclude_none=True)
    except ValidationError:  # Older plans can contain arbitrary backend options.
        return None


def _lineage(plan: rec.ResearchPlanRecord, workloads: dict[str, rec.WorkloadRecord], selected: int) -> list[_Obj]:
    submissions = {item.job_index: item for item in plan.submitted}
    scores = {score.job_index: score for score in plan.scores}
    baseline = iteration_parameters(plan.jobs[0].spec)
    data = _dataset(plan.jobs[0])
    rows = []
    for index, job in enumerate(plan.jobs):
        if selected >= 0 and job.round != selected:
            continue
        item = submissions.get(index)
        row: _Obj = {"job_index": index, "round": job.round, "state": "not_submitted"}
        params = iteration_parameters(job.spec)
        if params or baseline:
            row["parameter_delta"] = {
                key: {"from": baseline.get(key), "to": params.get(key)}
                for key in sorted(params.keys() | baseline.keys())
                if params.get(key) != baseline.get(key)
            }
        dataset = _dataset(job)
        if dataset or data:
            row.update(dataset=dataset, dataset_changed=dataset != data)
        if score := scores.get(index):
            row["score"] = score.model_dump(mode="json", exclude_none=True, exclude={"job_index"})
        if item is not None:
            if item.workload_id is None:
                row.update(state="submission_failed", failure_category="submission_failed")
            else:
                workload = workloads.get(item.workload_id)
                row.update(workload_id=item.workload_id, state=workload.state.value if workload else "unavailable")
                if workload and workload.state == rec.WorkloadState.FAILED:
                    row["failure_category"] = "workload_failed"
                if item.loss and item.loss.final is not None and math.isfinite(item.loss.final):
                    row["final_loss"] = item.loss.final
        rows.append(row)
    return rows


def _stop_category(plan: rec.ResearchPlanRecord) -> str | None:
    reason = plan.stop_reason or ""
    target = plan.stop_target if plan.state == "stopping" else plan.state
    if target == "over_budget":
        for prefix, category in (("chip-hour", "chip_hours"), ("wall-clock", "wall_clock"), ("cost", "cost")):
            if reason.startswith(f"{prefix} budget "):
                return f"{category}_budget"
    if target == "failed":
        if reason == "research provider or controller unavailable or changed":
            return "provider_or_controller_unavailable"
        if reason == "cost budget requires matching prices for every submitted job":
            return "pricing_unavailable"
    if target == "finished" and reason in {"no_score", "target_reached", "plateau"}:
        return reason
    return target if target in {"finished", "failed", "stopped", "over_budget"} else None


async def _evaluation_runs(
    svc: ControlPlaneService, p: rec.Principal, sc: McpScope, candidates: dict[str, set[str]]
) -> dict[str, tuple[str, str | None]]:
    if not candidates or sc.app is None or sc.settings is None:
        return {}
    org, project = sc.require()
    store = getattr(sc.app.state, "collaboration_store", None)
    matches = {}
    # One detail per possible page trial plus the off-page reference, shared
    # across evaluations. Never truncate a candidate set to fit this budget.
    remaining = _MAX_PAGE_TRIALS + 1
    for wid, listed in candidates.items():
        if not remaining:
            break
        try:
            row = await svc.get_evaluation_run(p, org_id=org, project_id=project, workload_id=wid)
            # The project page is filtered *after* the tracker limit. Only a
            # complete workload search can rule out another current candidate.
            _, _, _, visible = await fetch_enriched_runs(
                sc.app,
                sc.settings,
                svc,
                store,
                principal=p,
                org_id=org,
                project_id=project,
                workload_id=wid,
                limit=remaining + 1,
                require_complete=True,
            )
            remaining -= len(visible)
            run = await _workload_tracker_run(
                sc.app,
                sc.settings,
                svc,
                store,
                principal=p,
                org_id=org,
                project_id=project,
                workload_id=wid,
                generation=row.generation,
                visible=visible,
            )
        except (AuthorizationError, NotFoundError):
            continue
        if not run or run.get("workload_id") != wid:
            continue
        if (rid := _safe(run.get("run_id"), _RUN_ID)) and rid in listed:
            matches[wid] = (rid, _safe(run.get("experiment_id"), _RUN_ID))
    return matches


async def _page_runs(
    svc: ControlPlaneService, p: rec.Principal, sc: McpScope, ids: set[str], evaluation_ids: set[str]
) -> dict[str, tuple[str, str | None]]:
    if not ids or sc.request is None:
        return {}
    try:
        runs = (await _get(sc, _RUNS, limit=200)).get("runs")
    except McpToolError:
        return {}
    matches: dict[str, tuple[str, str | None]] = {}
    candidates: dict[str, set[str]] = {}
    if not isinstance(runs, list):
        return {}
    for run in runs[:200]:
        if not isinstance(run, dict) or run.get("workload_conflict", False) is not False:
            continue
        if not isinstance(wid := run.get("workload_id"), str) or wid not in ids:
            continue
        if (run.get("org_id", sc.org_id), run.get("project_id", sc.project_id)) != sc.require():
            continue
        if rid := _safe(run.get("run_id"), _RUN_ID):
            if wid in evaluation_ids:
                candidates.setdefault(wid, set()).add(rid)
            else:
                matches.setdefault(wid, (rid, _safe(run.get("experiment_id"), _RUN_ID)))
    matches.update(await _evaluation_runs(svc, p, sc, candidates))
    # A visible run can reference a private experiment, so check that ACL independently.
    if not any(eid for _, eid in matches.values()):
        return matches
    try:
        experiments = (await _get(sc, "/api/v1/collaboration/experiments")).get("experiments")
    except McpToolError:
        experiments = None
    visible = (
        {_safe(e.get("id"), _RUN_ID) for e in experiments[:200] if isinstance(e, dict)}
        if isinstance(experiments, list)
        else set()
    )
    return {wid: (rid, eid if eid in visible else None) for wid, (rid, eid) in matches.items()}


async def research_summary(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    plan_id = _opt_str(args, "plan_id", req=True) or ""
    if not re.fullmatch(r"rp_[0-9a-f]{16}", plan_id):
        raise McpToolError("invalid research plan ID", status=422)
    plan, workloads, evaluation_ids = await svc.research_plan_evidence(
        p, plan_id, credential_grants=sc.credential_grants
    )
    if (sc.org_id, sc.project_id) not in ((None, None), (plan.org_id, plan.project_id)):
        raise NotFoundError(f"research plan {plan_id!r} not found")
    selected = _integer(args, "round", default=-1, low=0, high=rec.MAX_RESEARCH_ROUNDS - 1)
    limit = _integer(args, "limit", default=10, low=1, high=_MAX_PAGE_TRIALS)
    context = ("research_summary", p.subject, plan.org_id, plan.project_id, plan.id, str(selected))
    position = resume_position(context, _opt_str(args, "cursor", 96))
    rows = _lineage(plan, workloads, selected)
    if position and (not position.isdecimal() or not 0 < int(position) < len(rows)):
        raise McpToolError("invalid research cursor", status=400)
    start = int(position or 0)
    accounting = commitments(plan)
    budget, spent = plan.budget, plan.spent
    elapsed = 0
    if plan.started_at:
        elapsed = max(0, math.ceil(((plan.finished_at or rec.utcnow()) - plan.started_at).total_seconds()))
    next_step = {
        "proposed": "Review jobs and limits. Only the owner with submit and operate permissions can explicitly approve.",
        "approved": "Wait for the runner to start; approval is not admission.",
        "running": "Monitor workload states, recorded losses and remaining budget.",
        "stopping": "Wait for cancellation and a terminal plan state.",
        "over_budget": "Review consumption before proposing another bounded plan.",
        "failed": "Review submission failures and workload diagnostics before retrying.",
    }.get(plan.state, "Review the recorded outcomes before planning further work.")
    result: _Obj = {
        "plan_id": plan.id,
        "state": plan.state,
        "current_round": plan.current_round,
        "iterate": plan.iterate,
        "provider_id": plan.provider_id,
        "model": plan.model,
        "objective": plan.objective.model_dump(mode="json") if plan.objective else None,
        "score_metric": plan.objective.metric if plan.objective else "loss",
        "stop_reason": _stop_category(plan),
        "recommended_next_approval": {
            "proposed": "review_plan_for_owner_approval",
            "finished": "review_results_before_separate_deployment_approval",
            "failed": "review_failures_before_new_plan_approval",
            "over_budget": "review_budget_before_new_plan_approval",
            "stopped": "review_stop_before_new_plan_approval",
        }.get(plan.state, "none_while_active"),
        "deployment_approval_required": True,
        "approval": {
            "scope": "listed trials and bounded numeric variants" if plan.iterate else "listed trials only",
            **plan_payers(plan),
            "required": plan.state == "proposed",
            "recorded": plan.approved_at is not None,
            "approved_at": plan.approved_at.isoformat() if plan.approved_at else None,
        },
        "budget": budget.model_dump(mode="json"),
        "spent": spent.model_dump(mode="json") | {"wall_seconds": elapsed},
        **accounting,
        "remaining": {
            **accounting["remaining"],
            "rounds": max(0, (budget.max_rounds or rec.MAX_RESEARCH_ROUNDS) - spent.rounds),
            "wall_seconds": max(0, budget.max_wall_seconds - elapsed),
        },
        "unplanned_job_slots": budget.max_jobs - len(plan.jobs),
        "trial_count": len(rows),
        "delta_baseline_job_index": 0,
        "related_tools": ["list_runs", "compare_runs", "experiment_summary", "run_manifest", "get_evaluation"],
        "evidence": {
            "plan_updated_at": plan.updated_at.isoformat(),
            "iteration_errors": plan.iteration_errors,
            "basis": "Recorded plan spend, submissions, losses and workload states. Chip-hours may lag live usage.",
        },
        "next_steps": [next_step],
    }
    end = min(start + limit, len(rows))
    scope = {"org_id": plan.org_id, "project_id": plan.project_id}
    page_ids = {row.get("workload_id") for row in rows[start:end]} & workloads.keys()
    # Job zero remains the reference across cursors and round filters. Resolve it
    # in the same scoped snapshot, never substituting another visible trial.
    reference = next((s.workload_id for s in reversed(plan.submitted) if s.job_index == 0), None)
    if page_ids and reference is not None and reference in workloads:
        page_ids.add(reference)
    runs = await _page_runs(svc, p, sc, page_ids, evaluation_ids) if sc.org_id else {}
    baseline = runs[reference][0] if reference is not None and reference in runs else None
    while True:
        lineage = [row.copy() for row in rows[start:end]]
        peer = next(
            (runs[wid][0] for row in lineage if (wid := row.get("workload_id")) in runs and runs[wid][0] != baseline),
            None,
        )
        for row in lineage:
            wid = row.get("workload_id")
            links = []
            if wid in page_ids and wid in evaluation_ids:
                links.append({"tool": "get_evaluation", "arguments": {**scope, "workload_id": wid}})
            if wid in runs:
                rid, eid = runs[wid]
                links.append({"tool": "run_manifest", "arguments": {**scope, "run_id": rid}})
                if baseline and peer:
                    pair = [baseline, rid if rid != baseline else peer]
                    links.append({"tool": "compare_runs", "arguments": {**scope, "run_ids": pair}})
                if eid:
                    links.append({"tool": "experiment_summary", "arguments": {**scope, "experiment_id": eid}})
            if links:
                row["links"] = links
        result.update(lineage=lineage, next_cursor=page_cursor(context, str(end)) if end < len(rows) else None)
        if fits_result(result):
            return result
        if end <= start + 1:
            if lineage and lineage[0].pop("links", None) and fits_result(result):
                return result
            raise McpToolError("research trial exceeds response limit", status=413)
        end -= 1


def _failure(error: dag.DagError) -> str:
    # The validator's prose embeds arbitrary dependency strings. Return categories only.
    message = str(error)
    for marker, code in (
        ("dependencies must name a sibling", "unknown_dependency"),
        ("names must be unique", "duplicate_node"),
        ("cannot depend on itself", "self_dependency"),
        ("repeats a dependency", "duplicate_dependency"),
        ("contains a cycle", "cycle"),
        ("nodes deep", "depth_limit"),
        ("nodes exceeds", "node_limit"),
    ):
        if marker in message:
            return code
    return "invalid_graph"


async def preview_job_graph(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    org, project = sc.require()
    svc.authorizer.require(p, rec.Permission.READ, org_id=org, project_id=project)
    spec = args.get("spec")
    if not isinstance(spec, dict) or set(spec) - {"nodes", "name_prefix", "max_fan_out"}:
        raise McpToolError("spec accepts nodes, name_prefix and max_fan_out only; pass scope separately", status=422)
    try:
        req = DagSubmitRequest.model_validate({**spec, "org_id": org, "project_id": project})
    except ValidationError:
        raise McpToolError("invalid DAG spec: check nodes (name, template, depends_on) and limits", status=422) from None
    nodes = [dag.DagNode(n.name, n.template, n.depends_on) for n in req.nodes]
    result: _Obj = {
        "org_id": org,
        "project_id": project,
        "submitted": False,
        "approved": False,
        "valid": False,
        "node_count": len(nodes),
        "edge_count": sum(len(n.depends_on) for n in nodes),
        "limits": {
            "max_nodes": svc.expansion_limits.effective_ceiling(req.max_fan_out),
            "max_depth": dag.MAX_DAG_DEPTH,
        },
        "unchecked": [
            "governance approval and caps",
            "artifact availability",
            "cost",
            "placement and provider capacity",
        ],
    }
    try:
        await svc._auth_expansion(p, org, project, (n.template for n in nodes))
        order = dag.validate(nodes, max_fan_out=req.max_fan_out)
        indexes = {node.name: i for i, node in enumerate(nodes)}
        async with svc._read_session() as tx:
            await svc._require_registered_scope(tx, org, project)
            expansion = await svc._plan_expansion(
                tx, org, project, nodes[indexes[order[0]]].template, len(nodes), req.max_fan_out, "DAG"
            )
            policy = await tx.get_policy(org, project)
            for node in nodes:
                if policy is not None:
                    allowance = await svc._local_allowance(tx, p.subject, org, project, node.template, lock=False)
                    svc._validate_workload_policy(node.template, allowance.policy(policy))
                svc._validate_secret_mounts(node.template, policy)
                if isinstance(node.template.execution, rec.CallableExecution):
                    await svc._require_team_callable(
                        tx, subject=p.subject, org_id=org, project_id=project, spec=node.template
                    )
    except dag.DagError as exc:
        return result | {"failure": _failure(exc), "next_steps": ["Correct the DAG before checking admission."]}
    except ExpansionRefused:
        return result | {"failure": "node_limit", "next_steps": ["Split the DAG to fit the expansion ceiling."]}
    except AuthorizationError:
        raise AuthorizationError("graph not authorized in this scope") from None
    except InputError:
        raise McpToolError("graph failed workload or policy checks", status=422) from None
    roots = sum(not node.depends_on for node in nodes)
    risks = ["No quota or capacity is reserved. Wave quota checks, when enabled, use only the first root's demand."]
    if roots < len(nodes):
        risks.append("All predecessors must succeed. Failed, cancelled or missing predecessors trigger cancellation.")
    if expansion.deferred:
        risks.append("Some nodes must wait for later admission waves.")
    return result | {
        "valid": True,
        "order": [indexes[name] for name in order],
        "order_basis": "zero-based input node indexes",
        "roots": roots,
        "wave_size": expansion.wave_size,
        "initially_eligible_roots": min(roots, expansion.admitted_now),
        "risks": risks,
        "next_steps": ["Preflight each workload and review approvals before a separate submission."],
    }
