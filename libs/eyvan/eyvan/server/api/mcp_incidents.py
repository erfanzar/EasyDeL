# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only project incident evidence and managed storage impact. No provider I/O."""

from __future__ import annotations

import math
import re
import typing as tp
from datetime import UTC, datetime
from ipaddress import ip_address

from eyvan import records as rec
from eyvan.artifacts import managed
from eyvan.server.api.mcp_results import REDACTED, _sanitize, fits_result, page_cursor, resume_position
from eyvan.server.api.mcp_routes import McpScope, McpToolError, _integer, _Obj, _opt_str
from eyvan.server.local.auth import LOCAL_DEVELOPMENT_CREDENTIAL_HEADER
from eyvan.server.service._control_plane.artifact_collection import _within_retention_or_held
from eyvan.server.service._control_plane.watches import _anchor, _position, _signals
from eyvan.server.service._training_output import manifest_uri
from eyvan.server.service.errors import AuthorizationError, ConflictError, NotFoundError

if tp.TYPE_CHECKING:
    from eyvan.server.persistence.base import RepositorySession
    from eyvan.server.service import ControlPlaneService


# Audit headers can also contain arbitrary strings. Neither a signed URL, a host
# address nor an artifact path is an identifier to pass back to a model.
_ID = re.compile(r"[a-zA-Z0-9_:-]{1,256}")
_ACTION = re.compile(r"[a-zA-Z0-9_.-]{1,128}")
_RELATED_GAPS = {
    "workload_snapshot_unavailable",
    "unpriced_lease",
    "watch_limit",
    "watch_anchor_unavailable",
    "related_evidence_truncated",
    "provider_time_unavailable",
}


def _identifier(value: str, pattern: re.Pattern[str] = _ID) -> str:
    if not pattern.fullmatch(value):
        return REDACTED
    try:
        ip_address(value)
    except ValueError:
        return value
    return REDACTED


def _safe_result(sc: McpScope, doc: _Obj) -> _Obj:
    # Apply the same redaction to direct handler results as to MCP transport
    # results, including malformed legacy identifiers and personal signals.
    headers = sc.request.headers if sc.request else {}
    settings = sc.settings
    known = (
        headers.get("authorization", "").partition(" ")[2],
        headers.get(LOCAL_DEVELOPMENT_CREDENTIAL_HEADER),
        settings.tracker_token if settings else None,
        settings.agent_shared_secret if settings else None,
        settings.artifact_token_key if settings else None,
        settings.native_worker_root_secret if settings else None,
    )
    safe = _sanitize(doc, tuple(value for value in known if value and len(value) >= 8))
    if not isinstance(safe, dict) or not fits_result(safe):
        raise McpToolError("Redacted result exceeds the MCP limit.", status=413)
    return safe


async def _visible(
    svc: ControlPlaneService, tx: RepositorySession, p: rec.Principal, scope: dict[str, str], event: rec.AuditEvent
) -> bool:
    target, eid = event.entity_type, event.entity_id
    try:
        if target == "workflow":
            await svc._wf_load_visible(tx, p, eid, **scope)
        elif target == "research_plan":
            obj = svc._visible_research_plan(p, await tx.get_research_plan(eid), eid)
            return (obj.org_id, obj.project_id) == (event.org_id, event.project_id)
        elif target == "inference_deployment":
            dep = await svc._inf_load_deployment(tx, p, eid)
            return (dep.org_id, dep.project_id) == (event.org_id, event.project_id)
        elif target == "webhook":
            return svc.authorizer.allows(p, rec.Permission.MANAGE_PROJECT, **scope)
        elif target == "team_request":
            request = await tx.get_team_request(eid)
            return (
                request is not None
                and (request.org_id, request.project_id) == (event.org_id, event.project_id)
                and (request.subject == p.subject or svc._is_fleet_admin(p))
            )
        elif target in {"cell", "capacity_pool", "provider"}:
            return svc.authorizer.allows(p, rec.Permission.MANAGE_FLEET)
        else:
            # Never turn personal watches, conversations, or new target types into
            # a project-wide lookup just because an audit row has a project ID.
            return target in {"workload", "lease", "artifact", "budget", "quota", "policy", "project", "preemption"}
    except (NotFoundError, AuthorizationError):
        return False
    return True


async def _audit_page(
    svc: ControlPlaneService,
    tx: RepositorySession,
    p: rec.Principal,
    scope: dict[str, str],
    entity_type: str | None,
    entity_id: str | None,
    after: int,
    limit: int,
    gaps: set[str],
) -> list[rec.AuditEvent]:
    # Look ahead to the next *visible* event. Never expose a hidden target's
    # existence via the cursor, a skip count or a different empty-page response.
    visible: list[rec.AuditEvent] = []
    access: dict[tuple[str, str], bool] = {}
    position = max(after - 1, 0)
    while True:
        batch = await tx.list_events(
            **scope, after_sequence=position, entity_type=entity_type, entity_id=entity_id, limit=128
        )
        for event in batch:
            target = event.entity_type, event.entity_id
            if target not in access:
                access[target] = await _visible(svc, tx, p, scope, event)
            if not access[target]:
                continue
            if event.sequence == after:
                gaps.discard("cursor_anchor_unavailable")
                continue
            visible.append(event)
            if len(visible) > limit:
                return visible
        if len(batch) < 128:
            return visible
        position = batch[-1].sequence


def _time(at: datetime) -> str:
    return at.astimezone(UTC).isoformat(timespec="microseconds") if at.tzinfo else at.isoformat(timespec="microseconds")


def _audit_row(event: rec.AuditEvent, gaps: set[str]) -> tuple[_Obj, _Obj]:
    row = event.model_dump(mode="json", exclude={"org_id", "project_id", "payload"})
    for key in ("id", "actor", "entity_id", "previous_state", "new_state"):
        if row[key] is not None:
            row[key] = _identifier(row[key])
    if event.entity_type == "artifact":
        row["entity_id"] = REDACTED
    action = row["action"] = _identifier(event.action, _ACTION)
    if event.timestamp.tzinfo is None:
        gaps.add("missing_timezone")
    entry: _Obj = {"kind": "audit", "sequence": event.sequence, "timestamp": _time(event.timestamp), "action": action}
    data = event.payload
    if event.entity_type == "workload":
        attempt = data.get("attempt")
        if type(attempt) is int and 0 <= attempt < 2**63:
            entry["attempt"] = attempt
        else:
            gaps.add("missing_attempt")
        if action.startswith(("workload.admi", "workload.schedul", "workload.leased", "workload.group_placed")):
            entry["kind"] = "scheduling"
        elif "checkpoint" in action:
            entry["kind"] = "checkpoint"
            if isinstance(data.get("checkpoint_recorded"), bool):
                entry["checkpoint_recorded"] = data["checkpoint_recorded"]
            elif data.get("checkpoint_uri"):
                entry["checkpoint_recorded"] = True
        elif data.get("provider_preempted") is True or action.startswith("workload.provider_"):
            entry["kind"] = "provider"
            entry["provider_preempted"] = data.get("provider_preempted") is True
        elif "retry" in action or "recovery" in action or action == "workload.dispatched":
            entry["kind"] = "attempt"
    elif event.entity_type in {"cell", "provider", "capacity_pool"}:
        entry["kind"] = "provider"
    elif event.entity_type == "budget" or action == "lease.settled":
        entry["kind"] = "cost"
        for key in ("cost_increment", "settled_cost", "spent", "limit", "threshold"):
            amount = data.get(key)
            if (type(amount) is int and abs(amount) < 2**63) or (isinstance(amount, float) and math.isfinite(amount)):
                entry[key] = amount
    return row, entry


async def _related(
    tx: RepositorySession,
    p: rec.Principal,
    scope: dict[str, str],
    events: list[rec.AuditEvent],
    gaps: set[str],
    exact_workload: str | None,
) -> list[_Obj]:
    related: list[_Obj] = []
    generations: dict[str, int] = {}
    cells: dict[str, rec.CellRecord] = {}
    targets = {e.entity_id for e in events if e.entity_type == "workload"}
    if exact_workload:
        targets.add(exact_workload)
    for wid in sorted(targets):
        work = await tx.get_workload(wid)
        if work is None or (work.org_id, work.project_id) != (scope["org_id"], scope["project_id"]):
            gaps.add("workload_snapshot_unavailable")
            continue
        generations[wid] = work.generation
        base = {"workload_id": _identifier(wid), "sequence": None}
        if topology := await tx.get_workload_topology(wid, work.attempt):
            related.append(
                {
                    **base,
                    "kind": "attempt",
                    "source": "frozen_topology",
                    "timestamp": _time(topology.frozen_at),
                    "attempt": topology.attempt,
                    "generation": topology.generation,
                    "total_rank_count": topology.total_rank_count,
                }
            )
        related.append(
            {
                **base,
                "kind": "attempt",
                "timestamp": _time(work.updated_at),
                "source": "workload_snapshot",
                "attempt": work.attempt,
                "generation": work.generation,
                "state": work.state.value,
                "checkpoint_recorded": bool(work.checkpoint_uri),
                "schedulable": work.schedulable,
                "autoscale_block_reason": work.autoscale_block_reason.value if work.autoscale_block_reason else None,
            }
        )
        # A cell is fleet-scoped and can be reused. Correlate only current
        # autoscale ownership, never a historical lease's bare cell ID.
        for cell in await tx.list_cells_for_autoscale_request(wid):
            cells[cell.id] = cell
            if cell.provider_phase is not None:
                if not cell.provider_phase_started_at:
                    gaps.add("provider_time_unavailable")
                related.append(
                    {
                        **base,
                        "kind": "provider",
                        "source": "capacity_snapshot",
                        "timestamp": _time(cell.provider_phase_started_at or cell.updated_at),
                        "provider_phase": cell.provider_phase.value,
                    }
                )
        leases = await tx.list_leases(**scope, workload_id=wid)
        for lease in leases:
            cost = {**base, "kind": "cost", "lease_id": _identifier(lease.id), "generation": lease.generation}
            related.append({**cost, "timestamp": _time(lease.created_at), "reserved_cost": lease.reserved_cost})
            if lease.settled_at is not None:
                related.append({**cost, "timestamp": _time(lease.settled_at), "settled_cost": lease.settled_cost})
            if not lease.hourly_cost:
                gaps.add("unpriced_lease")
    if not generations:
        return related
    commands = await tx.list_outbox_for_aggregates("workload", generations)
    if cells:
        commands.extend(
            await tx.list_outbox_for_aggregates(
                "cell", {cid: cell.generation for cid, cell in cells.items()}, topic="capacity.apply"
            )
        )
    for cmd in commands:
        provider = cmd.aggregate_type == "cell"
        owner = cells[cmd.aggregate_id].autoscale_request_workload_id if provider else cmd.aggregate_id
        if not owner:
            continue
        related.append(
            {
                "kind": "provider" if provider else "outbox",
                "source": "outbox",
                "sequence": None,
                "timestamp": _time(cmd.updated_at),
                "created_at": _time(cmd.created_at),
                "workload_id": _identifier(owner),
                "id": _identifier(cmd.id),
                "generation": cmd.generation,
                "topic": cmd.topic
                if cmd.topic
                in {
                    "workload.dispatch",
                    "workload.checkpoint",
                    "workload.cancel",
                    "workload.preempt",
                    "workload.reclaim",
                    "capacity.apply",
                }
                else REDACTED,
                "state": cmd.state.value,
                "attempts": cmd.attempts,
                "failure_code": cmd.failure_code.value if cmd.failure_code else None,
            }
        )
    # Match the subscriber's inbox against this page's exact committed events,
    # not a new scan of the first page of alerts. Never return delivery targets.
    watches = await tx.list_personal_watches(subject=p.subject, **scope, now=rec.utcnow(), limit=21)
    if len(watches) > 20:
        gaps.add("watch_limit")
    for watch in watches[:20]:
        if watch.workload_id not in generations:
            continue
        try:
            await _anchor(tx, watch, None)
        except ConflictError:
            gaps.add("watch_anchor_unavailable")
            continue
        for event in events:
            if (event.entity_type, event.entity_id) != ("workload", watch.workload_id):
                continue
            if event.sequence > watch.source_sequence and (signals := _signals(watch, event)):
                related.append(
                    {
                        "kind": "alert",
                        "timestamp": _time(event.timestamp),
                        "sequence": event.sequence,
                        "alert_id": _position(watch.id, event),
                        "signals": signals,
                    }
                )
    return related


async def incident_timeline(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    org, project = sc.require()
    scope = {"org_id": org, "project_id": project}
    svc.authorizer.require(p, rec.Permission.READ, **scope)
    entity_type = _opt_str(args, "entity_type", 64)
    entity_id = _opt_str(args, "entity_id", 256)
    context = ("events", p.subject, org, project, entity_type or "", entity_id or "")
    after = resume_position(context, _opt_str(args, "cursor")) or "0"
    if not after.isascii() or not after.isdecimal() or int(after) > 2**63 - 1:
        raise McpToolError("invalid sequence", status=400)
    limit = _integer(args, "limit", default=25, low=1, high=100)
    gaps = {"cursor_anchor_unavailable"} if int(after) else set()
    rows: list[_Obj] = []
    timeline: list[_Obj] = []
    doc: _Obj = {
        **scope,
        "events": rows,
        "timeline": timeline,
        "next_cursor": None,
        "basis": "Audit sequence pages; timeline sorted by recorded time within this page. Sequence jumps can mean "
        "scope, filters or retention, not necessarily loss. Unsequenced snapshots may repeat: leases are not additive "
        "to audit costs; outbox is current generation only. Provider history and application restore are not verified.",
    }
    async with svc._read_session() as tx:
        events = await _audit_page(svc, tx, p, scope, entity_type, entity_id, int(after), limit, gaps)
        if not events:
            gaps.add("no_visible_events")
        previous = int(after)
        for i, event in enumerate(events[:limit], 1):
            candidate = gaps.copy()
            if previous and event.sequence != previous + 1:
                candidate.add("non_contiguous_sequence")
            row, entry = _audit_row(event, candidate)
            cursor = page_cursor(context, str(event.sequence)) if i < len(events) else None
            if not fits_result(
                {
                    **doc,
                    "events": [*rows, row],
                    "timeline": [*timeline, entry],
                    "next_cursor": cursor,
                    "gaps": sorted(candidate | _RELATED_GAPS),
                }
            ):
                if not rows:
                    raise McpToolError("Event exceeds the MCP limit; inspect it in the REST API.", status=413)
                break
            doc["next_cursor"] = cursor
            previous, gaps = event.sequence, candidate
            rows.append(row)
            timeline.append(entry)
        exact = entity_id if entity_type == "workload" else None
        extra = await _related(tx, p, scope, events[: len(rows)], gaps, exact)
    doc["gaps"] = sorted(gaps | {"related_evidence_truncated"})
    for item in extra:
        timeline.append(item)
        if not fits_result(doc):
            timeline.pop()
            gaps.add("related_evidence_truncated")
            break
    doc["gaps"] = sorted(gaps)
    timeline.sort(key=lambda i: (i["timestamp"], i["sequence"] or 2**63, i["kind"], i.get("id", "")))
    return _safe_result(sc, doc)


def _role(work: rec.WorkloadRecord, uri: str) -> str:
    execution = work.spec.execution
    if isinstance(execution, rec.CallableExecution):
        if execution.result_uri == uri:
            return "result"
        if execution.artifact_uri == uri:
            return "callable"
        if execution.workspace_uri == uri:
            return "workspace"
    if work.spec.workspace and work.spec.workspace.uri == uri:
        return "workspace"
    if work.training_output and manifest_uri(work.training_output) == uri:
        return "training_manifest"
    if work.checkpoint_uri == uri:
        return "checkpoint"
    return "reference_only"


def _retention(sc: McpScope, record: rec.ManagedArtifactRecord, now: datetime) -> _Obj:
    settings = sc.settings
    if settings is None:
        return {"seconds": None, "status": "unknown"}
    seconds = settings.artifact_retention_s
    if seconds and record.kind == managed.ManagedArtifactKind.LOGS.value:
        seconds = settings.log_retention_s
    status = "disabled"
    if seconds:
        protected = _within_retention_or_held(record, now, seconds, {})
        status = "protected" if protected else "elapsed"
    return {"seconds": seconds, "status": status, "dry_run": not settings.artifact_destructive_collection_enabled}


_RECOVERY = {
    rec.ManagedArtifactState.ACTIVE: "Verify the exact indexed version and digest before considering reuse.",
    rec.ManagedArtifactState.PENDING_UPLOAD: "Review pending upload evidence with lifecycle recovery.",
    rec.ManagedArtifactState.QUARANTINED: "Reconcile the index against exact physical metadata before reuse.",
    rec.ManagedArtifactState.DELETING: "Review the durable deletion claim and provider outcome with an operator.",
    rec.ManagedArtifactState.DELETED: "Tombstone only; consult matching backups or regenerate from source.",
}


async def artifact_impact(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    org, project = sc.require()
    scope = {"org_id": org, "project_id": project}
    uri = _opt_str(args, "uri", 512, req=True) or ""
    if any(c in uri for c in "?#@"):
        raise McpToolError("use an indexed artifact URI, not a credential or signed URL", status=400)
    svc.authorizer.require(p, rec.Permission.READ, **scope)
    active: set[str] = set()
    lineage: list[_Obj] = []
    async with svc._read_session() as tx:
        record = await tx.get_managed_artifact(**scope, uri=uri)
        if record is None:
            raise NotFoundError("artifact not indexed in this project")
        refs = await tx.list_artifact_references(**scope, uri=uri)
        inventory = {
            "artifact_count": await tx.count_managed_artifacts(**scope),
            "stored_bytes": await tx.sum_managed_artifact_bytes(**scope),
            "quota_bytes": await svc._artifact_quota(tx, **scope),
            "physical_verified": False,
        }
        for ref in sorted(refs, key=lambda r: (r.released_at is not None, r.workload_id)):
            if ref.released_at is not None and len(lineage) >= 50:
                break
            work = await tx.get_workload(ref.workload_id)
            if not work or (work.org_id, work.project_id) != (org, project):
                continue
            if ref.released_at is None:
                active.add(work.id)
            if len(lineage) >= 50:
                continue
            lineage.append(
                {
                    "workload_id": _identifier(work.id),
                    "role": _role(work, uri),
                    "released": ref.released_at is not None,
                    "referenced_at": _time(ref.created_at),
                    "released_at": _time(ref.released_at) if ref.released_at else None,
                }
            )
    now = rec.utcnow()
    retention = _retention(sc, record, now)
    live = any(r.released_at is None for r in refs)
    estimate: int | None = 0
    if record.collectable_at(now, has_live_reference=live):
        if retention["status"] == "unknown":
            estimate = None
        elif retention["status"] == "elapsed":
            estimate = record.charged_bytes
    store = svc.artifact_store
    backend = "unknown"
    if isinstance(store, managed.LocalManagedArtifactStore):
        backend = "local"
    elif isinstance(store, managed.GCSManagedArtifactStore):
        backend = "gcs"
    doc: _Obj = {
        **scope,
        **record.model_dump(mode="json", include={"kind", "state", "record_generation", "superseded_at"}),
        "charged_bytes": record.charged_bytes,
        "inventory": inventory,
        "lineage": lineage,
        "lineage_incomplete": len(lineage) != len(refs),
        "successor_recorded": bool(record.superseded_by_uri),
        "active_workloads": [_identifier(wid) for wid in sorted(active)[:50]],
        "active_workload_count": len(active),
        "released_references": sum(ref.released_at is not None for ref in refs),
        "held": bool(record.hold and record.hold.active_at(now)),
        "hold_expires_at": _time(record.hold.expires_at) if record.hold and record.hold.expires_at else None,
        "retention": retention,
        "recovery_options": [_RECOVERY[record.state]],
        "locality": {"backend": backend, "region": None},
        "collectable_now": False,
        "estimated_reclaimable_bytes": estimate,
        "basis": "Scoped index and references only. Estimate is a logical upper bound, not a deletion claim. "
        "External references, physical bytes, region and recovery availability have not been verified.",
    }
    while not fits_result(doc):
        if not lineage:
            raise McpToolError("Artifact metadata exceeds the MCP limit.", status=413)
        lineage.pop()
        doc["lineage_incomplete"] = True
    return _safe_result(sc, doc)
