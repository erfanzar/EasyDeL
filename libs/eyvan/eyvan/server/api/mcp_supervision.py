# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Bounded observations for the assistant and MCP. No action dispatcher or approval token."""

from __future__ import annotations

import asyncio
import json
import typing as tp
from datetime import datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from eyvan import records as rec
from eyvan._internal.identifiers import stable_id
from eyvan.server.api.mcp_incidents import incident_timeline
from eyvan.server.api.mcp_profiling import profile_summary
from eyvan.server.api.mcp_routes import McpScope, McpToolError, _Obj
from eyvan.server.api.mcp_spend import explain_spend
from eyvan.server.api.mcp_workloads import _queue, _selected_workload
from eyvan.server.service.deployment_review import live_principal
from eyvan.server.service.errors import AuthorizationError, ConflictError, InputError, UnavailableError
from eyvan.track._format import MAX_ATTEMPT

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService


class _Selector(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    workload_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
    run_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    attempt: int | None = Field(default=None, ge=0, le=MAX_ATTEMPT)


class _Target(BaseModel):
    org_id: str
    project_id: str
    workload_id: str
    generation: int


class _Profile(BaseModel):
    source: tp.Literal["producer_summary"] = "producer_summary"
    linked_to_workload: tp.Literal[False] = False
    run_id: str
    attempt: int
    available: bool
    first_step: int | None
    last_step: int | None
    total_ms: dict[str, float] | None


class _Evidence(BaseModel):
    state: rec.WorkloadState
    pending: int
    visible_pools: int | None
    incident_events: int
    incident_page_incomplete: bool
    provider_preemptions: int
    profile: _Profile | None


class _Cost(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    incremental_usd: tp.Literal[0] = 0
    pricing_complete: bool
    settled_usd: float
    pending_usd: float | None
    project_budget_exhausted: bool | None


_Review = tp.Literal["review_budget", "review_recovery", "review_queue", "review_profile", "observe"]


class SupervisoryProposal(BaseModel):
    proposal_id: str
    mode: tp.Literal["recommendation_only"] = "recommendation_only"
    affected: _Target
    recommendation: _Review
    approver: tp.Literal["project_admin"] = "project_admin"
    assumptions: tuple[str, ...]
    cost: _Cost
    evidence: _Evidence
    observed_at: datetime
    expires_at: datetime
    rollback: str = "Discard this recommendation. No resources or permissions have changed."


def _recommend(evidence: _Evidence, cost: _Cost) -> _Review:
    if cost.project_budget_exhausted:
        return "review_budget"
    if evidence.state is rec.WorkloadState.FAILED:
        return "review_recovery"
    if evidence.state is rec.WorkloadState.PENDING:
        return "review_queue"
    if evidence.profile and evidence.profile.available:
        return "review_profile"
    return "observe"


async def _check_access(svc: ControlPlaneService, principal: rec.Principal, scope: McpScope) -> tuple[str, ...] | None:
    org, project = scope.require()
    if scope.credential_grants is None:
        raise AuthorizationError("An authenticated request is required")
    async with svc._read_session() as tx:
        actor = await live_principal(tx, principal, scope.credential_grants)
        if actor.grants != principal.grants:
            raise AuthorizationError("Access changed during the review")
        svc.authorizer.require(actor, rec.Permission.READ, org_id=org, project_id=project)
        user = await tx.get_user(actor.subject)
        return user.allowed_fleets if user else None


async def supervisory_proposal(
    svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj
) -> SupervisoryProposal:
    try:
        selection = _Selector.model_validate(args)
    except ValidationError:
        raise InputError("Select one workload and optionally one run and attempt") from None
    if (selection.run_id is None) != (selection.attempt is None):
        raise InputError("Supply run_id and attempt together")
    try:
        async with asyncio.timeout(10):
            return await _observe(svc, p, sc, selection)
    except TimeoutError:
        raise UnavailableError("Proposal evidence timed out") from None
    except McpToolError as exc:
        # Do not expose tracker errors or object existence through an assistant transcript.
        if exc.status in {401, 403, 404}:
            raise AuthorizationError("Evidence is not visible in this project") from None
        if exc.status == 400:
            raise InputError("Invalid evidence selector") from None
        raise UnavailableError("Evidence is unavailable") from None


async def _observe(
    svc: ControlPlaneService, p: rec.Principal, sc: McpScope, selection: _Selector
) -> SupervisoryProposal:
    org, project = sc.require()
    allowed = await _check_access(svc, p, sc)
    observed = rec.utcnow()
    target = {"workload_id": selection.workload_id}
    job = await _selected_workload(svc, p, sc, target)
    affected = _Target(org_id=org, project_id=project, workload_id=job.id, generation=job.generation)
    queue = await _queue(svc, p, org, project)
    visible = None
    if svc.authorizer.allows(p, rec.Permission.SUBMIT, org_id=org, project_id=project):
        pools = await svc.list_capacity(p, org_id=org, project_id=project)
        visible = sum(
            pool.owner_org_id in (None, org) and (allowed is None or pool.fleet_name in allowed) for pool in pools
        )
    spend = await explain_spend(svc, p, sc, {**target, "limit": 1})
    budget = spend["budget"]
    cost = _Cost(
        pricing_complete=spend["pricing_complete"],
        settled_usd=spend["settled_cost"],
        pending_usd=None if spend["unknown_pending_leases"] else spend["pending_cost"],
        project_budget_exhausted=None if budget is None else budget["spent"] >= budget["limit"],
    )
    incidents = await incident_timeline(svc, p, sc, {"entity_type": "workload", "entity_id": job.id, "limit": 20})
    profile = None
    if selection.run_id is not None:
        # Never infer ownership or lineage from matching IDs, labels, or producer text.
        summary = await profile_summary(svc, p, sc, {"run_id": selection.run_id, "attempt": selection.attempt})
        profile = _Profile(
            run_id=selection.run_id,
            attempt=summary["attempt"],
            available=summary["available"],
            first_step=summary.get("first_step"),
            last_step=summary.get("last_step"),
            total_ms=summary.get("total_ms"),
        )
    if allowed != await _check_access(svc, p, sc) or job != await _selected_workload(svc, p, sc, target):
        raise ConflictError("Workload or fleet access changed; refresh the proposal")
    evidence = _Evidence(
        state=job.state,
        pending=queue["pending"],
        visible_pools=visible,
        incident_events=len(incidents["events"]),
        incident_page_incomplete=bool(incidents["next_cursor"] or incidents["gaps"]),
        provider_preemptions=job.preemption_count,
        profile=profile,
    )
    review = _recommend(evidence, cost)
    # Deduplicate the same review, not the volatile observation time or running charge estimate.
    identity = [p.subject, affected.model_dump(), review, selection.run_id, selection.attempt]
    return SupervisoryProposal(
        proposal_id=stable_id("proposal", json.dumps(identity, sort_keys=True)),
        affected=affected,
        recommendation=review,
        assumptions=(
            "Independent snapshots. Visible pools are not available cells; pending jobs are not a wait-time estimate.",
            "Cost is for this workload; incomplete pricing is not free capacity. The review itself launches nothing.",
            "A supplied run is separate evidence, not proof of workload lineage or device performance.",
            "Any change needs a separate authorized operation and fresh human review.",
        ),
        cost=cost,
        evidence=evidence,
        observed_at=observed,
        expires_at=observed + timedelta(minutes=10),
    )
