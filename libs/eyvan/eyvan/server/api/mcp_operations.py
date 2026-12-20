# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Project and fleet decision tools. Reclaims enqueue work through team governance."""

from __future__ import annotations

import typing as tp

from eyvan.records import Permission, Principal
from eyvan.server.api.mcp_results import fits_result
from eyvan.server.api.mcp_routes import McpScope, McpToolError, _integer, _Obj, _opt_str
from eyvan.server.api.team_routes import ReclaimBody, capacity_snapshot, issue_team_reclaim, reclaim_preview
from eyvan.server.service.errors import InputError, NotFoundError

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService


async def team_capacity(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    if not sc.team_mode:
        raise McpToolError("team mode is not enabled", status=404)
    return await capacity_snapshot(svc, p)


async def preview_reclaim(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    if not sc.team_mode:
        raise McpToolError("team mode is not enabled", status=404)
    units = _integer(args, "tpu_units", default=1, low=1, high=1_000_000)
    preview = await reclaim_preview(
        svc,
        p,
        units,
        compatible_pool_ids=args.get("compatible_pool_ids"),
        required_accelerator_type=_opt_str(args, "required_accelerator_type", 128),
    )
    return {**preview, "tpu_units": units}


async def request_reclaim(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    if not sc.team_mode:
        raise McpToolError("team mode is not enabled", status=404)
    if args.get("confirm") is not True:
        raise McpToolError("Review preview_reclaim and pass confirm=true to request checkpoint and requeue", status=400)
    key = _opt_str(args, "idempotency_key", 160, req=True) or ""
    body = ReclaimBody(
        tpu_units=args["tpu_units"],
        reason=_opt_str(args, "reason", 400, req=True) or "",
        preview_id=_opt_str(args, "preview_id", 64, req=True),
        compatible_pool_ids=args.get("compatible_pool_ids"),
        required_accelerator_type=_opt_str(args, "required_accelerator_type", 128),
    )
    return await issue_team_reclaim(svc, p, body, key)


async def review_capacity_request(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    if not sc.team_mode:
        raise McpToolError("team mode is not enabled", status=404)
    svc.authorizer.require(p, Permission.MANAGE_FLEET)
    rid = _opt_str(args, "request_id", req=True)
    requests = await svc.list_team_requests(p)
    row = next((r for r in requests if r.id == rid and r.kind == "capacity"), None)
    if row is None:
        raise NotFoundError("capacity request not found")
    # Free text and arbitrary user-supplied details are not trustworthy scheduler inputs.
    return {
        **row.model_dump(mode="json", exclude={"details", "resolution_note", "summary"}),
        "untrusted_summary": row.summary,
        "resolved": False,
        "can_resolve": False,
        "note": "Only a fleet admin in the dashboard can decide. Approval does not allocate or reclaim hardware.",
    }


async def preview_fleet_change(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    from eyvan.server.service.fleet_preview import fleet_preview

    svc.authorizer.require(p, Permission.MANAGE_FLEET)
    pool_id = _opt_str(args, "pool_id", 192, req=True) or ""
    action = _opt_str(args, "action", 16) or "apply"
    cell_id = _opt_str(args, "cell_id", 96, req=action == "drain")
    fields = {"min_cells", "max_cells", "warm_cells"}.intersection(args)
    if action not in {"apply", "expand", "disable", "drain", "shutdown"} or (cell_id and action != "drain"):
        raise McpToolError("Only drain accepts a cell_id; specify a valid pool action", status=400)
    if bool(fields) != (action in {"apply", "expand"}) or any(args[k] is None for k in fields):
        raise McpToolError("Specify pool targets only for apply or expand", status=400)
    changes = {k: _integer(args, k, default=0, low=0, high=10_000) for k in fields}
    async with svc._read_session() as tx:
        try:
            doc = await fleet_preview(tx, pool_id, action, cell_id, changes)
        except InputError as exc:
            raise McpToolError(str(exc), status=400) from exc
    if not fits_result(doc):
        raise McpToolError("Preview exceeds the MCP limit; inspect the pool via REST", status=413)
    return doc
