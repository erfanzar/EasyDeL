# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Bounded, scope-bound pages over the same archive the dashboard reads."""

from __future__ import annotations

import typing as tp

from eyvan.records import Permission, Principal
from eyvan.server.api.mcp_results import fits_result, page_cursor, resume_position
from eyvan.server.api.mcp_routes import McpScope, McpToolError, _integer, _Obj, _opt_str
from eyvan.server.service.device_history import device_window
from eyvan.server.service.errors import NotFoundError

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService


async def device_metrics(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    org, project = sc.require()
    svc.authorizer.require(p, Permission.READ, org_id=org, project_id=project)
    wid = _opt_str(args, "workload_id", 96, req=True) or ""
    wl = await svc.get_workload(p, wid)
    if (wl.org_id, wl.project_id) != (org, project):
        raise NotFoundError("workload not found in this project")
    attempt = _integer(args, "attempt", default=wl.attempt, low=1, high=2**31 - 1)
    window = _integer(args, "window_s", default=300, low=60, high=600)
    points = _integer(args, "points", default=6, low=1, high=10)
    end = _opt_str(args, "end_at", 64)
    context = ("device_metrics", p.subject, org, project, wid, str(attempt), str(window), str(points), end or "")
    offset = 0
    if pos := resume_position(context, _opt_str(args, "cursor", 160)):
        raw, _, end = pos.partition("|")
        if not raw.isascii() or not raw.isdecimal() or not end:
            raise McpToolError("invalid device page", status=400)
        offset = int(raw)
    doc = await device_window(svc, wl, attempt=attempt, window_s=window, points=points, offset=offset, end_at=end)
    nxt = doc.pop("next_offset")
    doc["next_cursor"] = page_cursor(context, f"{nxt}|{doc['as_of']}") if nxt is not None else None
    if not fits_result(doc):
        raise McpToolError("Device page exceeds the MCP limit; request fewer points.", status=413)
    return doc
