# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only project placement and provider comparisons, never provisioning or qualifying hardware."""

from __future__ import annotations

import math
import typing as tp
import uuid

from eyvan import records as rec
from eyvan.server.api.mcp_results import fits_result, page_cursor, page_revision, resume_position
from eyvan.server.api.mcp_routes import McpScope, McpToolError, _integer, _Obj, _opt_str
from eyvan.server.api.mcp_workloads import _eligibility, _submission
from eyvan.server.service.errors import NotFoundError
from eyvan.server.service.placement_preview import capacity_options
from eyvan.server.service.subjobs import JobTreeError

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService


def _placement(sc: McpScope, spec: rec.WorkloadDefinition) -> _Obj:
    policy = sc.settings.gang_initialization_policy() if sc.settings else None
    return {
        "placement": spec.placement.value,
        "workers": spec.worker_count,
        "cells_requested": spec.cell_group_count,
        "gang_replicas": spec.gang.replicas,
        "gang_initialization": {
            "initialization_timeout_s": policy.initialization_timeout_s,
            "heartbeat_timeout_s": policy.heartbeat_timeout_s,
            "fatal": policy.fatal,
        }
        if policy
        else None,
        "in_place_subdivision": "unsupported",
        "online_training_resize": "unsupported",
        "basis": (
            "Gang placement is all-or-nothing. Shared chips stay on one host. Independent TPU slices require "
            "separate supply; elastic placement assembles workers at admission, not during training."
        ),
    }


async def _preview(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj, *, placement: bool) -> _Obj:
    req = _submission(sc, args)
    org, project = req.org_id, req.project_id
    for permission in (rec.Permission.SUBMIT, rec.Permission.READ):
        svc.authorizer.require(p, permission, org_id=org, project_id=project)
    limit = _integer(args, "limit", default=10, low=1, high=50)
    maximum = args.get("max_cost")
    if "max_cost" in args and (type(maximum) not in (int, float) or not 0 <= maximum < math.inf):
        raise McpToolError("max_cost must be a non-negative finite number", status=400)
    tool = "preview_placement" if placement else "preview_capacity_options"
    context = (tool, p.subject, org, project, req.model_dump_json(), str(maximum))
    anchor = resume_position(context, _opt_str(args, "cursor", 256))
    settings = sc.settings
    ttl = settings.cell_heartbeat_persist_interval_s + settings.cell_reconcile_interval_s if settings else None
    try:
        spec = await svc.resolve_locality_preferences(req.spec)
        eligibility = await _eligibility(svc, p, req.model_copy(update={"spec": spec}), "workload.submit")
        job = rec.WorkloadRecord(
            id=f"preview_{uuid.uuid4().hex}",
            org_id=org,
            project_id=project,
            created_by=p.subject,
            spec=spec,
            parent_workload_id=req.parent_workload_id,
        )
        now = rec.utcnow()
        options, excluded = await capacity_options(
            svc, job, max_cost=maximum, stale_after_s=ttl, eligibility=eligibility, now=now
        )
    except (JobTreeError, NotFoundError):
        # The submission tree diagnostic can include the parent project's name.
        raise McpToolError("Workload reference unavailable in this project", status=404) from None
    except (TypeError, ValueError):
        # MCP otherwise renders scheduler diagnostics, including foreign lease/workload IDs, as argument errors.
        raise McpToolError("Placement snapshot unavailable; retry the preview.", status=503) from None
    # Price changes can move unseen pools ahead of an anchor that is still present.
    revision = page_revision((row["pool_id"], row["estimated_cost"]) for row in options)
    start = 0
    if anchor:
        version, _, position = anchor.partition(".")
        if version != revision or not position.isdecimal() or not 0 < int(position) < len(options):
            raise McpToolError("Capacity changed; restart from the first page.", status=409)
        start = int(position)
    rows: list[dict[str, object]] = []
    doc: _Obj = {
        "org_id": org,
        "project_id": project,
        "submitted": False,
        "observed_at": now.isoformat(),
        "heartbeat_stale_after_s": ttl,
        "eligibility": eligibility,
        "acquisition": {
            "started": False,
            "fleet_race_width": settings.capacity_race_width if settings else None,
            "inference_race": "separate_deployment_policy",
        },
        "recovery": {
            "reclaim_policy": spec.reclaim_policy,
            "max_preemption_retries": spec.max_preemption_retries,
            "checkpointable": spec.checkpointable,
        },
        "duration_hours": spec.estimated_duration_seconds / 3600,
        "max_cost": maximum,
        "basis": (
            "Pool templates sorted by declared whole-cell cost for one attempt, not a reservation or hardware "
            "qualification. For a mixed placement, placement_share rows price each contribution; eligibility "
            "shows the aggregate cost. Ceilings exclude unknown prices. Warm idle is unleased fresh supply. "
            "Provisioning observations are not an ETA. Spot can be interrupted. Null means unknown; no retry, "
            "transfer or idle costs added to estimates. Adjusted cost and requeued fraction describe matching "
            "single-cell project successes over 24h, including settled preemptions, not forecasts. "
            "Fleet racing concerns eligible alternates, not inference deployments."
        ),
        "options": rows,
        "total": len(options),
        "excluded": excluded,
        "next_cursor": None,
    }
    if placement:
        doc["placement"] = _placement(sc, spec)
    for i, row in enumerate(options[start : start + limit], start + 1):
        cursor = page_cursor(context, f"{revision}.{i}") if i < len(options) else None
        if not fits_result({**doc, "options": [*rows, row], "next_cursor": cursor}):
            if not rows:
                raise McpToolError("Capacity summary exceeds the MCP result limit", status=413)
            break
        rows.append(row)
        doc["next_cursor"] = cursor
    return doc


async def preview_placement(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    return await _preview(svc, p, sc, args, placement=True)


async def preview_capacity_options(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    return await _preview(svc, p, sc, args, placement=False)
