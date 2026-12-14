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
    ResearchPlanRecord,
    WorkloadRecord,
)
from eyvan.server.api._http import StrictModel, iso_or_none
from eyvan.server.api.auth import authenticated_principal

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService

_Principal = tp.Annotated[Principal, Depends(authenticated_principal)]


class ProposeResearchBody(StrictModel):
    title: str = Field(min_length=1, max_length=200)
    goal: str = Field(default="", max_length=MAX_RESEARCH_GOAL_CHARS)
    org_id: str = Field(default="default", min_length=1, max_length=128)
    project_id: str = Field(default="default", min_length=1, max_length=128)
    jobs: list[dict[str, tp.Any]] = Field(min_length=1, max_length=MAX_RESEARCH_JOBS)
    budget: ResearchBudget
    iterate: bool = False
    provider_id: str | None = Field(default=None, max_length=32)
    model: str | None = Field(default=None, max_length=128)


class StopResearchBody(StrictModel):
    reason: str = Field(default="", max_length=2000)


_PLAN_SCALAR_FIELDS = (
    "id title subject org_id project_id state iterate provider_id model current_round stop_reason approved_by".split()
)
_PLAN_TIME_FIELDS = ("approved_at", "started_at", "finished_at", "created_at", "updated_at")


def plan_summary(plan: ResearchPlanRecord) -> dict[str, tp.Any]:
    """Compact list view of one plan without job specs or notes."""
    return {
        **{f: getattr(plan, f) for f in _PLAN_SCALAR_FIELDS},
        "jobs_planned": len(plan.jobs),
        "budget": plan.budget.model_dump(mode="json"),
        "spent": plan.spent.model_dump(mode="json"),
        **{f: iso_or_none(getattr(plan, f)) for f in _PLAN_TIME_FIELDS},
    }


def plan_document(plan: ResearchPlanRecord, workloads: tp.Mapping[str, WorkloadRecord]) -> dict[str, tp.Any]:
    """Full plan view with job states, remaining budget, and notes."""

    submitted = {item.job_index: item for item in plan.submitted}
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
        jobs.append(row)
    return {
        **plan_summary(plan),
        "goal": plan.goal,
        "jobs": jobs,
        "workload_ids": [item.workload_id for item in plan.submitted if item.workload_id is not None],
        "remaining": {
            "jobs": max(plan.budget.max_jobs - plan.spent.jobs_submitted, 0),
            "chip_hours": max(plan.budget.max_chip_hours - plan.spent.chip_hours, 0.0),
        },
        "notes": [{"t": iso_or_none(note.t), "kind": note.kind, "text": note.text} for note in plan.notes],
    }


def register_research_routes(app: FastAPI, *, settings: EyvanSettings, service: ControlPlaneService) -> None:
    """Mount owner-scoped research-plan routes."""

    del settings

    @app.post("/api/v1/research/plans", status_code=201, tags=["research"])
    async def propose_research_plan(body: ProposeResearchBody, principal: _Principal) -> dict[str, tp.Any]:
        """Propose a research plan; nothing runs until its owner approves it."""
        fields = {name: getattr(body, name) for name in ProposeResearchBody.model_fields}
        return plan_document(await service.propose_research_plan(principal, **fields), {})

    @app.get("/api/v1/research/plans", tags=["research"])
    async def list_research_plans(principal: _Principal, state: str | None = None) -> dict[str, tp.Any]:
        """List accessible research plans, oldest first."""
        return {"plans": [plan_summary(plan) for plan in await service.list_research_plans(principal, state=state)]}

    async def _describe(principal: Principal, plan_id: str) -> dict[str, tp.Any]:
        plan, workloads = await service.describe_research_plan(principal, plan_id)
        return plan_document(plan, workloads)

    @app.get("/api/v1/research/plans/{plan_id}", tags=["research"])
    async def get_research_plan(plan_id: str, principal: _Principal) -> dict[str, tp.Any]:
        """Return one research plan with workload states, budget spend, and notes."""
        return await _describe(principal, plan_id)

    @app.post("/api/v1/research/plans/{plan_id}/approve", tags=["research"])
    async def approve_research_plan(plan_id: str, request: Request, principal: _Principal) -> dict[str, tp.Any]:
        """Approve a proposed plan (owner only)."""
        await service.approve_research_plan(
            principal, plan_id, credential_grants=getattr(request.state, "credential_grants", None)
        )
        return await _describe(principal, plan_id)

    @app.post("/api/v1/research/plans/{plan_id}/stop", tags=["research"])
    async def stop_research_plan(
        plan_id: str, principal: _Principal, body: StopResearchBody | None = None
    ) -> dict[str, tp.Any]:
        """Stop a plan and cancel its running workloads."""
        await service.stop_research_plan(principal, plan_id, reason=body.reason if body is not None else "")
        return await _describe(principal, plan_id)


__all__ = ("plan_document", "plan_summary", "register_research_routes")
