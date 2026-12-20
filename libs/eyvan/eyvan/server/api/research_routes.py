# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Research-mode HTTP routes: propose, approve, inspect, and stop a budgeted research plan."""

from __future__ import annotations

import typing as tp

from fastapi import Depends, FastAPI, Request
from pydantic import Field

from eyvan.config import EyvanSettings
from eyvan.records import (
    MAX_RESEARCH_GOAL_CHARS,
    MAX_RESEARCH_JOBS,
    Principal,
    ResearchBudget,
    ResearchObjective,
    ResearchPlanRecord,
    RoleGrant,
    WorkloadRecord,
)
from eyvan.server.api._http import StrictModel, iso_or_none
from eyvan.server.api.auth import authenticated_principal, interactive_principal
from eyvan.server.service.errors import NotFoundError
from eyvan.server.service.research_results import commitments

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService

_Principal = tp.Annotated[Principal, Depends(authenticated_principal)]


async def _research_approver(request: Request) -> Principal:
    # A CLI bearer token and the same token presented by an agent are indistinguishable.
    # Keep the standalone development CLI usable on planes without a login service.
    auth = request.app.state.authenticator
    if auth.settings.team_mode or auth.verifier is not None or "Authorization" in request.headers:
        return await interactive_principal(request)
    return await authenticated_principal(request)


_Approver = tp.Annotated[Principal, Depends(_research_approver)]


class ProposeResearchBody(StrictModel):
    title: str = Field(min_length=1, max_length=200)
    goal: str = Field(default="", max_length=MAX_RESEARCH_GOAL_CHARS)
    org_id: str = Field(default="default", min_length=1, max_length=128)
    project_id: str = Field(default="default", min_length=1, max_length=128)
    jobs: list[dict[str, tp.Any]] = Field(min_length=1, max_length=MAX_RESEARCH_JOBS)
    budget: ResearchBudget
    objective: ResearchObjective | None = None
    iterate: bool = False
    provider_id: str | None = Field(default=None, max_length=32)
    model: str | None = Field(default=None, max_length=128)


class StopResearchBody(StrictModel):
    reason: str = Field(default="", max_length=2000)


_PLAN_SCALAR_FIELDS = (
    "id title subject org_id project_id state iterate provider_id model current_round stop_reason approved_by".split()
)
_PLAN_TIME_FIELDS = ("approved_at", "started_at", "finished_at", "created_at", "updated_at")


def plan_payers(plan: ResearchPlanRecord) -> dict[str, str | None]:
    """Approval grants authority to act as the owner, not to bill the owner."""
    return {
        "payer": "project_workload_budget",
        "iteration_payer": "configured_provider_account" if plan.iterate else None,
    }


def plan_summary(plan: ResearchPlanRecord) -> dict[str, tp.Any]:
    """Compact list view of one plan without job specs or notes."""
    return {
        **{f: getattr(plan, f) for f in _PLAN_SCALAR_FIELDS},
        **plan_payers(plan),
        "jobs_planned": len(plan.jobs),
        "objective": plan.objective.model_dump(mode="json") if plan.objective else None,
        **commitments(plan),
        "budget": plan.budget.model_dump(mode="json"),
        "spent": plan.spent.model_dump(mode="json"),
        **{f: iso_or_none(getattr(plan, f)) for f in _PLAN_TIME_FIELDS},
    }


def plan_document(
    plan: ResearchPlanRecord,
    workloads: tp.Mapping[str, WorkloadRecord],
    evaluation_ids: tp.AbstractSet[str] = frozenset(),
) -> dict[str, tp.Any]:
    """Full plan view with job states, remaining budget, and notes."""

    submitted = {item.job_index: item for item in plan.submitted}
    scores = {score.job_index: score.model_dump(mode="json") for score in plan.scores}
    jobs: list[dict[str, tp.Any]] = []
    for index, job in enumerate(plan.jobs):
        row: dict[str, tp.Any] = {"index": index, "name": job.name, "round": job.round, "spec": job.spec}
        item = submitted.get(index)
        if item is None:
            row["state"] = "not_submitted"
        elif item.workload_id is None:
            row.update(state="refused", error=item.error, submitted_at=iso_or_none(item.submitted_at))
        else:
            workload = workloads.get(item.workload_id)
            if item.workload_id in evaluation_ids:
                row["is_evaluation"] = True
            row.update(
                workload_id=item.workload_id,
                state=workload.state.value if workload is not None else "unknown",
                failure_reason=workload.failure_reason if workload is not None else None,
                submitted_at=iso_or_none(item.submitted_at),
            )
            if item.loss is not None:
                row["loss"] = {
                    "final": item.loss.final,
                    "last_step": item.loss.last_step,
                    "total_steps": item.loss.total_steps,
                    "points": [list(point) for point in item.loss.points],
                }
        if index in scores:
            row["score"] = scores[index]
        jobs.append(row)
    return {
        **plan_summary(plan),
        "goal": plan.goal,
        "jobs": jobs,
        "workload_ids": [item.workload_id for item in plan.submitted if item.workload_id is not None],
        "notes": [{"t": iso_or_none(note.t), "kind": note.kind, "text": note.text} for note in plan.notes],
    }


def plan_progress(
    plan: ResearchPlanRecord, workloads: tp.Mapping[str, WorkloadRecord] | None = None
) -> dict[str, tp.Any]:
    """Only structured evidence goes back to models, never jobs' commands, notes or failure text."""
    summary = plan_summary(plan)
    fields = ("id", "state", "current_round", "iterate", "jobs_planned", "budget", "spent", "remaining")
    result = {key: summary[key] for key in fields}
    if workloads is not None:
        trial_fields = ("index", "round", "state", "workload_id")
        result["jobs"] = [
            {key: row[key] for key in trial_fields if key in row} for row in plan_document(plan, workloads)["jobs"]
        ]
    return result


async def stop_plan_response(
    service: ControlPlaneService,
    principal: Principal,
    plan_id: str,
    reason: str,
    *,
    credential_grants: tp.Sequence[RoleGrant] | None,
    expected_scope: tuple[str, str] | None = None,
) -> dict[str, tp.Any]:
    """Stop is independent of permission to read the plan's research evidence."""
    stopped = await service.stop_research_plan(
        principal, plan_id, reason=reason, expected_scope=expected_scope, credential_grants=credential_grants
    )
    try:
        if expected_scope is not None:
            plan = await service.get_research_plan(principal, plan_id, credential_grants=credential_grants)
            return plan_summary(plan)
        evidence = await service.research_plan_evidence(principal, plan_id, credential_grants=credential_grants)
        return plan_document(*evidence)
    except NotFoundError:
        return {"id": stopped.id, "state": stopped.state}


def register_research_routes(app: FastAPI, *, settings: EyvanSettings, service: ControlPlaneService) -> None:
    """Mount owner-scoped research-plan routes."""

    del settings

    @app.post("/api/v1/research/plans", status_code=201, tags=["research"])
    async def propose_research_plan(body: ProposeResearchBody, principal: _Principal) -> dict[str, tp.Any]:
        """Propose a research plan; nothing runs until its owner approves it."""
        fields = {name: getattr(body, name) for name in ProposeResearchBody.model_fields}
        return plan_document(await service.propose_research_plan(principal, **fields), {})

    @app.get("/api/v1/research/plans", tags=["research"])
    async def list_research_plans(
        request: Request, principal: _Principal, state: str | None = None
    ) -> dict[str, tp.Any]:
        """List accessible research plans, oldest first."""
        plans = await service.list_research_plans(
            principal, state=state, credential_grants=request.state.credential_grants
        )
        return {"plans": [plan_summary(plan) for plan in plans]}

    @app.get("/api/v1/research/plans/{plan_id}", tags=["research"])
    async def get_research_plan(plan_id: str, request: Request, principal: _Principal) -> dict[str, tp.Any]:
        """Return one research plan with workload states, budget spend, and notes."""
        evidence = await service.research_plan_evidence(
            principal, plan_id, credential_grants=request.state.credential_grants
        )
        return plan_document(*evidence)

    @app.post("/api/v1/research/plans/{plan_id}/approve", tags=["research"])
    async def approve_research_plan(plan_id: str, request: Request, principal: _Approver) -> dict[str, tp.Any]:
        """Approve a proposed plan (owner only; interactive session on team and OIDC planes)."""
        await service.approve_research_plan(principal, plan_id, credential_grants=request.state.credential_grants)
        return await get_research_plan(plan_id, request, principal)

    @app.post("/api/v1/research/plans/{plan_id}/stop", tags=["research"])
    async def stop_research_plan(
        plan_id: str, request: Request, principal: _Principal, body: StopResearchBody | None = None
    ) -> dict[str, tp.Any]:
        """Stop a plan and cancel its running workloads."""
        return await stop_plan_response(
            service, principal, plan_id, body.reason if body else "", credential_grants=request.state.credential_grants
        )


__all__ = (
    "plan_document",
    "plan_payers",
    "plan_progress",
    "plan_summary",
    "register_research_routes",
    "stop_plan_response",
)
