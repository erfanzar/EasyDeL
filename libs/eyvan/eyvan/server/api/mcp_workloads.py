# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""MCP workload views and explicitly confirmed, generation-fenced recovery requests."""

from __future__ import annotations

import math
import re
import typing as tp
import uuid

from pydantic import ValidationError

from eyvan import records as rec
from eyvan.capacity.intent import CapacityDecision, CapacityIntent
from eyvan.domain.governance import HOLD, reclaim_checkpoint_ready, reclaim_grace
from eyvan.domain.precision import PrecisionTarget
from eyvan.server.api.assistant import command_capacity_fields
from eyvan.server.api.mcp_results import redact_locations
from eyvan.server.api.mcp_routes import (
    DEFAULT_LOG_LINES,
    MAX_LOG_CHARS,
    MAX_LOG_LINES,
    McpScope,
    McpToolError,
    _integer,
    _Obj,
    _opt_str,
    _validation_text,
    redact_secrets,
)
from eyvan.server.api.mcp_workflows import _confirmed_key
from eyvan.server.api.schemas import PoolWorkloadSubmitRequest, WorkloadSubmitRequest
from eyvan.server.controller._support import redact_for_workload
from eyvan.server.local.auth import LOCAL_DEVELOPMENT_CREDENTIAL_HEADER
from eyvan.server.service._control_plane.shared import require_unreviewed_workload
from eyvan.server.service.capacity_resolution import check_overrides
from eyvan.server.service.errors import ConflictError
from eyvan.server.service.restore_evidence import summarize_restore
from eyvan.server.service.workload_progress import WorkloadProgressResolver
from eyvan.worker.agent.client import CellAgentUnavailableError

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService


def _exact_spec(spec: rec.WorkloadDefinition, capacity: CapacityIntent) -> rec.WorkloadDefinition:
    """Only fill omissions. Explicit defaults are still part of the user's request."""
    if "python" in capacity.model_fields_set or not capacity.estimated_duration_seconds:
        raise McpToolError("command capacity requires positive duration and no python runtime", status=400)
    exact = command_capacity_fields(capacity)
    for field, value in exact.items():
        if field in spec.model_fields_set and getattr(spec, field) != value:
            raise McpToolError(f"spec.{field} conflicts with capacity", status=400)
    check_overrides(spec.metadata)
    check_overrides(spec.preferred_labels)
    if (
        spec.allowed_accelerator_types
        or spec.additional_capacity_classes
        or spec.allowed_regions
        or spec.required_labels
        or spec.backend_options
        or spec.tpu_chips
        or ("gang" not in exact and spec.gang != rec.ResourceGang())
        or spec.placement != "atomic"
        or spec.provider not in (None, "gcp")
        or spec.region not in (None, capacity.zone.rpartition("-")[0])
    ):
        raise McpToolError("exact capacity cannot be combined with other placement controls", status=400)
    return rec.WorkloadDefinition.model_validate(spec.model_dump(exclude_unset=True) | exact)


def _submission(sc: McpScope, args: _Obj, *, command_only: bool = False) -> WorkloadSubmitRequest:
    org, project = sc.require()
    try:
        req = WorkloadSubmitRequest.model_validate(
            {
                "org_id": org,
                "project_id": project,
                "spec": args.get("spec"),
                "parent_workload_id": args.get("parent_workload_id"),
                "capacity": args.get("capacity"),
                "capacity_fingerprint": args.get("capacity_fingerprint"),
            }
        )
    except ValidationError as exc:
        raise McpToolError(f"invalid workload: {_validation_text(exc)}", status=422) from None
    if command_only and not isinstance(req.spec.execution, rec.CommandExecution):
        raise McpToolError("MCP accepts command workloads only", status=400)
    if req.capacity is not None:
        if "duration_hours" in args:
            raise McpToolError("use capacity.estimated_duration_seconds instead of duration_hours", status=400)
        return req.model_copy(update={"spec": _exact_spec(req.spec, req.capacity)})
    if "duration_hours" not in args:
        if req.spec.estimated_duration_seconds > 2**63 - 1:
            raise McpToolError("estimated_duration_seconds exceeds the supported duration", status=400)
        return req
    hours = args["duration_hours"]
    if type(hours) not in (int, float) or not 0 < hours <= (2**63 - 1) // 3600:
        raise McpToolError("duration_hours must be a positive finite number within the duration range", status=400)
    spec = req.spec.model_copy(update={"estimated_duration_seconds": math.ceil(hours * 3600)})
    return req.model_copy(update={"spec": spec})


async def _eligibility(
    svc: ControlPlaneService,
    p: rec.Principal,
    req: WorkloadSubmitRequest,
    operation: str,
    *,
    decision: CapacityDecision | None = None,
) -> _Obj:
    """Use submission's checks, stopping before storage, then preview the scheduler's decision."""
    org, project, spec = req.org_id, req.project_id, req.spec
    if decision is not None and decision.decision == "blocked":
        # Preserve the resolver's scoped reasons, including a project policy refusal.
        return {"approval_required": None, "placeable_now": False, "reason": "blocked"}
    async with svc._read_session() as tx:
        await svc._authorize_callable_spec(spec, org_id=org, project_id=project, tx=tx)
        await svc._require_registered_scope(tx, org, project)
        allowance = await svc._local_allowance(tx, p.subject, org, project, spec, lock=False)
        policy = await tx.get_policy(org, project)
        if policy is not None:
            svc._validate_workload_policy(spec, allowance.policy(policy))
        svc._validate_secret_mounts(spec, policy)
        if req.parent_workload_id is not None:
            parent = await svc._require_live_parent(tx, req.parent_workload_id, org, project)
            if decision is not None:
                await require_unreviewed_workload(tx, parent)
        if decision is not None and decision.decision == "would_create":
            # There is no declared target on which to simulate admission or placement.
            return {"approval_required": None, "placeable_now": False, "reason": decision.decision}
        if isinstance(spec.execution, rec.CallableExecution):
            await svc._require_team_callable(tx, subject=p.subject, org_id=org, project_id=project, spec=spec)
        verdict = await svc._governance_admission(
            tx,
            spec=spec,
            subject=p.subject,
            operation=operation,
            top_level=req.parent_workload_id is None,
            allowance=allowance,
        )
        if verdict is not None and verdict.action == HOLD:
            return {"approval_required": True, "placeable_now": False, "reason": verdict.reason}
        if svc.scheduler is None:
            return {"approval_required": False, "placeable_now": None, "reason": "scheduler not configured"}
        # Same snapshot inputs as explain_workload, plus one in-memory candidate. Never return
        # fleet-wide data, rejection details or the identities of possible preemption victims.
        workloads = [
            w for w in await tx.list_workloads() if w.state is not rec.WorkloadState.PENDING or w.preemption_id is None
        ]
        cells = [c for c in await tx.list_cells() if c.state is not rec.CellState.DELETED]
        cells = await svc._screen_supply(tx, cells)
        leases = await tx.list_leases()
        policy_context = await svc._load_policy_context(tx)
        candidate = rec.WorkloadRecord(
            id=f"preview_{uuid.uuid4().hex}",
            org_id=org,
            project_id=project,
            created_by=p.subject,
            spec=spec,
            parent_workload_id=req.parent_workload_id,
            resolved_pool_id=decision.pool_id if decision else None,
        )
        workloads, blocked = await svc._screen_local_queue(tx, [*workloads, candidate], policy_context["policies"])
        if candidate.id in blocked:
            return {"approval_required": False, "placeable_now": False, "reason": blocked[candidate.id].code.value}
    result = svc.scheduler.schedule(workloads, cells, leases=leases, **policy_context)
    placed = any(x.workload_id == candidate.id for x in result.placements)
    preempts = any(x.workload_id == candidate.id for x in result.preemptions)
    code = next((x.code.value for x in result.infeasibilities if x.workload_id == candidate.id), None)
    return {
        "approval_required": False,
        "placeable_now": placed or preempts,
        "requires_preemption": preempts,
        "reason": code or (None if placed or preempts else "not considered in this pass"),
    }


async def _queue(svc: ControlPlaneService, p: rec.Principal, org: str, project: str) -> _Obj:
    pending = await svc.list_workloads(p, org_id=org, project_id=project, state=rec.WorkloadState.PENDING)
    return {
        "org_id": org,
        "project_id": project,
        "pending": len(pending),
        "mine_pending": sum(w.created_by == p.subject for w in pending),
        "schedulable_pending": sum(w.schedulable and w.preemption_id is None for w in pending),
    }


async def queue_status(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    """Project aggregates only; pending workloads aren't a FIFO wait list."""
    org, project = sc.require()
    counts = await _queue(svc, p, org, project)
    trend = await svc.queue_trend(p, org_id=org, project_id=project)
    return counts | {"trend": trend.model_dump(mode="json"), "note": "Past admissions do not predict start times."}


async def preflight_workload(
    svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj, *, operation: str = "workload.submit"
) -> _Obj:
    req = _submission(sc, args, command_only=True)
    org, project = req.org_id, req.project_id
    for permission in (rec.Permission.SUBMIT, rec.Permission.READ):
        svc.authorizer.require(p, permission, org_id=org, project_id=project)
    precision = {}
    if "precision" in args:
        target = PrecisionTarget.model_validate(args["precision"])
        if target.accelerator_type != req.spec.accelerator_type:
            raise McpToolError("precision target must match the requested accelerator_type", status=400)
        precision = {"precision": svc.precision_matrix.lookup(org, project, target)}
    # Only the general submission path enriches preferred cells. A pool
    # command is stored with its pinned placement and its named assets as-is.
    spec = await svc.resolve_locality_preferences(req.spec) if operation == "workload.submit" else req.spec
    decision = None
    if req.capacity is not None:
        # Pin the exact declaration that produced the fingerprint, not a second discovery snapshot.
        decision, spec = await svc.resolve_capacity_spec(
            p, org_id=org, project_id=project, capacity=req.capacity, spec=spec
        )
        enabled = {decision.pool_id} if decision.decision == "reuse" and decision.pool_id else set()
    else:
        enabled = {pool.id for pool in await svc.list_capacity(p, org_id=org, project_id=project)}
    eligibility = await _eligibility(svc, p, req.model_copy(update={"spec": spec}), operation, decision=decision)
    estimate = await svc.estimate_workload(p, org_id=org, project_id=project, spec=spec)
    candidates = [item for item in estimate.candidates if item.pool_id in enabled]
    quota = await svc.get_quota(p, org_id=org, project_id=project, principal_id=p.subject)
    uncertainties = [
        "Snapshot only: policy, quota, budget, queue and live capacity can change before admission.",
        "Pool matches are pricing candidates, not a reservation or a prediction of provider supply.",
    ]
    if decision is not None and decision.decision == "would_create":
        uncertainties.append("Prospective rate only. No pool exists yet; admission and approval are checked on submit.")
    if (decision is None and not candidates) or (decision is not None and decision.estimated_cost_usd is None):
        uncertainties.append("No matching enabled pool rate; cost is unknown.")
    if any(item.price_source is None for item in candidates):
        uncertainties.append("Unpriced candidates have unknown cost, not free capacity.")
    if spec.named_assets and not spec.preferred_cells:
        uncertainties.append("No locality preference resolved for the named assets.")
    source = "estimated_duration_seconds" if "estimated_duration_seconds" in spec.model_fields_set else "schema_default"
    capacity: _Obj = {"matching_pools": len(candidates), "cells_requested": spec.cell_group_count}
    basis = "Declared pool rates for one attempt, duration rounded up to seconds; excludes retries."
    if decision is not None:
        source = "capacity.estimated_duration_seconds"
        capacity.update(decision.model_dump(mode="json", exclude={"python"}))
        basis = "Capacity review in USD for the requested workers and duration; excludes retries."
    rows = []
    for item in candidates[:10]:
        row = item.model_dump(mode="json")
        if item.price_source is None:
            row.update(hourly_cost=None, estimated_cost=None)
        row["budget_blocked"] = item.pool_id in estimate.budget_blocked_pool_ids if item.price_source else None
        rows.append(row)
    return {
        "submitted": False,
        "org_id": org,
        "project_id": project,
        "eligibility": eligibility,
        **precision,
        "estimate": {
            **estimate.model_dump(mode="json", exclude={"candidates", "budget_blocked_pool_ids", "unpriced_pool_ids"}),
            "candidates": rows,
            "truncated": len(candidates) > len(rows),
        },
        "cost_assumptions": {
            "duration_source": "duration_hours" if "duration_hours" in args else source,
            "duration_hours": spec.estimated_duration_seconds / 3600,
            "basis": basis,
        },
        "capacity": capacity,
        **({"capacity_fingerprint": decision.fingerprint} if decision is not None else {}),
        "queue": await _queue(svc, p, org, project),
        "quota": {
            "unlimited": quota.unlimited,
            "limits": {
                entry.scope: entry.quota.model_dump(mode="json", include={"limits", "constrained_resources"})
                for entry in quota.scopes
                if entry.quota
            },
            "team_resource_caps": await svc.team_tpu_cap(p),
        },
        "locality": {"named_asset_count": len(spec.named_assets), "preferred_cell_count": len(spec.preferred_cells)},
        "uncertainties": uncertainties,
    }


async def _recovery(svc: ControlPlaneService, wl: rec.WorkloadRecord) -> _Obj:
    # The controller can pass a checkpoint URI to a new attempt. Neither the URI nor
    # progress on that attempt is a receipt from the application that it restored state.
    recorded = bool(wl.checkpoint_uri)
    budgets = (
        ("failure", wl.failure_count, wl.spec.max_failure_retries),
        ("capacity_loss", *wl.loss_retry_budget(provider_preempted=False)),
        ("preemption", *wl.loss_retry_budget(provider_preempted=True)),
    )
    default_fields = ("max_retries", "max_failure_retries", "max_preemption_retries", "checkpointable")
    async with svc._read_session() as tx:
        checkpoint_blocker = await svc._checkpoint_blocker(tx, wl)
        topology = await tx.get_workload_topology(wl.id, wl.attempt)
        reports = await tx.list_progress_reports(wl.id) if topology and topology.restore_uri_digests else []
        restore = summarize_restore(wl, topology, reports)
    try:
        debit = svc._manual_retry_budget_update(wl, "fresh")
    except ConflictError as exc:
        retry_blocker = str(exc)
        debit = {}
    else:
        retry_blocker = None
    return {
        "workload_id": wl.id,
        **wl.model_dump(
            mode="json",
            include={"state", "attempt", "generation", "failure_count", "capacity_loss_count", "preemption_count"},
        ),
        **wl.spec.model_dump(
            mode="json",
            include={"checkpointable", "max_retries", "max_failure_retries", "max_preemption_retries", "reclaim_policy"},
        ),
        "defaults": {
            "workload_spec": {k: rec.WorkloadDefinition.model_fields[k].default for k in default_fields},
            "pool_submission": {k: PoolWorkloadSubmitRequest.model_fields[k].default for k in default_fields},
        },
        "retry_budgets": {
            cause: {"used": used, "ceiling": limit, "remaining": max(0, limit - used)} for cause, used, limit in budgets
        },
        "shared_spot_retry_budget": wl.training_output is not None,
        "checkpoint_eligible": checkpoint_blocker is None,
        "checkpoint_blocker": checkpoint_blocker,
        "supported_retry_modes": ["fresh"] if debit else [],
        "fresh_retry_blocker": retry_blocker,
        "manual_retry_counter": next(iter(debit), None),
        "eligibility_note": "Snapshot only; operations require OPERATE and retry rechecks governance.",
        "resume_supported": False,
        "preemption_pending": wl.preemption_id is not None,
        "reclaim": {
            "pending": wl.state in {rec.WorkloadState.CHECKPOINTING, rec.WorkloadState.CANCELLING}
            and wl.reclaim_deadline_at is not None,
            "deadline_at": wl.reclaim_deadline_at.isoformat() if wl.reclaim_deadline_at else None,
            "grace_seconds": reclaim_grace(wl.spec, svc.default_reclaim_grace_s),
            "checkpoint_hook_ready": reclaim_checkpoint_ready(wl.spec),
            "estimated_save_seconds": None,
            "priority_band": wl.spec.priority_band.value,
        },
        "checkpoint_recorded": recorded,
        "restart_attempt": wl.attempt > 1,
        "dispatch_recorded": bool(wl.remote_id),
        "resume_confirmed": False,
        "application_restore": restore,
        "evidence": [
            f"Workload record: attempt {wl.attempt}, generation {wl.generation}.",
            "Checkpoint URI recorded." if recorded else "No checkpoint URI recorded.",
            "Application reports describe the dispatched hint, not independent verification of checkpoint contents.",
        ],
    }


async def _selected_workload(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> rec.WorkloadRecord:
    selected = sc.require()
    wl = await svc.get_workload(p, _opt_str(args, "workload_id", 96, req=True) or "")
    if (wl.org_id, wl.project_id) != selected:
        raise McpToolError("Workload not found in the selected project", status=404)
    return wl


async def recovery_status(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    return await _recovery(svc, await _selected_workload(svc, p, sc, args))


def _recovery_inputs(args: _Obj) -> tuple[str, int, str]:
    wid = _opt_str(args, "workload_id", 96, req=True) or ""
    generation = args.get("expected_generation")
    if type(generation) is not int or generation < 1:
        raise McpToolError("expected_generation must be a positive integer", status=400)
    return wid, generation, _confirmed_key(args)


async def checkpoint_workload(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    wid, generation, key = _recovery_inputs(args)
    _, replayed = await svc.checkpoint_workload(
        p, wid, idempotency_key=key, expected_generation=generation, expected_scope=sc.require()
    )
    # Receipts describe the accepted transition, never a later snapshot returned on replay.
    return {
        "workload_id": wid,
        "generation": generation,
        "checkpoint_requested": True,
        "replayed": replayed,
        "note": "Request accepted, not evidence that a checkpoint was saved.",
    }


async def retry_workload(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    wid, generation, key = _recovery_inputs(args)
    mode = args.get("mode")
    if mode not in ("fresh", "resume"):
        raise McpToolError("mode must be fresh or resume", status=400)
    _, replayed = await svc.retry_workload(
        p, wid, idempotency_key=key, expected_generation=generation, expected_scope=sc.require(), mode=mode
    )
    # The fingerprint binds the source generation and mode; manual requeue advances exactly once.
    return {
        "workload_id": wid,
        "generation": generation + 1,
        "mode": mode,
        "requeued": True,
        "replayed": replayed,
        "note": "Requeued without a control-plane checkpoint hint. Application behavior is not verified.",
    }


_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
_CREDENTIAL = re.compile(r"""(?i)((?:password|token|secret|api[_-]?key|authorization|cookie)["']?\s*[:=]\s*)[^\r\n]+""")


def _sanitize(wl: rec.WorkloadRecord, sc: McpScope, text: str) -> str:
    headers = sc.request.headers if sc.request else {}
    auth = headers.get("authorization", "")
    known = (
        auth,
        auth.partition(" ")[2],
        headers.get(LOCAL_DEVELOPMENT_CREDENTIAL_HEADER),
        sc.settings.tracker_token if sc.settings else None,
        wl.checkpoint_uri,
        wl.spec.checkpoint_output_uri,
    )
    safe = redact_secrets(redact_for_workload(wl, redact_locations(_CONTROL.sub("", text))), (s for s in known if s))
    return _CREDENTIAL.sub(r"\1<redacted>", safe)


async def _logs(wl: rec.WorkloadRecord, sc: McpScope, tail: int) -> _Obj:
    controller = getattr(sc.app.state, "controller", None) if sc.app else None
    if wl.spec.secret_mounts:
        return {"available": False, "reason": "logs suppressed for secret mounts"}
    if controller is None:
        return {"available": False, "reason": "no log service"}
    try:
        output = await controller.workload_logs(wl.id)
    except CellAgentUnavailableError:
        return {"available": False, "reason": "cell agent unreachable"}
    if (
        not output
        or output.startswith("[eyvan] this workload has not been dispatched")
        or (output.startswith("[eyvan]") and "no archived output was recoverable" in output)
    ):
        return {"available": False, "reason": "no live or archived output available"}
    # Redact before slicing so clipping can't reveal a token suffix. Reserve room for
    # the other fields and JSON escaping even for a single very long log line.
    safe = _sanitize(wl, sc, output)
    lines = safe.splitlines()
    shown = "\n".join(lines[-tail:])
    limit = min(MAX_LOG_CHARS, 4000)
    return {"available": True, "text": shown[-limit:], "truncated": len(lines) > tail or len(shown) > limit}


async def diagnose_workload(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    wl = await _selected_workload(svc, p, sc, args)
    tail = _integer(args, "tail", default=DEFAULT_LOG_LINES, low=1, high=MAX_LOG_LINES)
    progress = await WorkloadProgressResolver(svc, svc.repository).resolve(p, wl.id)
    spend = await svc.workload_cost(p, wl.id)
    reason = progress.failure_reason or progress.scheduling_reason or progress.autoscale_block_reason
    scheduler = None
    if svc.scheduler is not None and wl.state == rec.WorkloadState.PENDING and wl.schedulable:
        explanation = await svc.explain_workload(p, wl.id)
        scheduler = explanation.model_dump(mode="json", include={"placeable", "code", "considered_cell_count"})
        reason = reason or explanation.code or ("placeable now" if explanation.placeable else None)
    reports = sorted(progress.user_progress, key=lambda report: report.reported_at, reverse=True)
    return {
        "workload_id": wl.id,
        "state": wl.state.value,
        "reason": _sanitize(wl, sc, str(reason or progress.phase.value))[:512],
        "scheduler": scheduler,
        "progress": {
            "phase": progress.phase.value,
            "capacity": progress.capacity.model_dump(mode="json", exclude={"phases"}),
            "retry": progress.retry.model_dump(mode="json", exclude={"diagnostic"}) if progress.retry else None,
            "user_progress": [
                report.model_dump(mode="json", include={"rank", "attempt", "step", "total", "reported_at"})
                for report in reports[:8]
            ],
            "reports_total": len(reports),
        },
        "spend": spend.model_dump(mode="json"),
        "recovery": await _recovery(svc, wl),
        "logs": await _logs(wl, sc, tail),
    }
