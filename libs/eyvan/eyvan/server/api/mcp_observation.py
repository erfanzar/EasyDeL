# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Workload summaries and resumable pages over the existing authorized reads."""

from __future__ import annotations

import typing as tp

from eyvan import records as rec
from eyvan.server.api.assistant import MAX_LISTED_WORKLOADS, _pick
from eyvan.server.api.mcp_results import MAX_RESULT_CHARS, fits_result, page_cursor, resume_position
from eyvan.server.api.mcp_routes import (
    DEFAULT_LOG_LINES,
    MAX_LOG_CHARS,
    MAX_LOG_LINES,
    McpScope,
    McpToolError,
    _integer,
    _Obj,
    _opt_str,
)
from eyvan.server.api.mcp_workloads import _sanitize, _selected_workload
from eyvan.worker.agent.client import CellAgentUnavailableError

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService


async def list_workloads(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    org, project = sc.require()
    state = _opt_str(args, "state")
    limit = _integer(args, "limit", default=MAX_LISTED_WORKLOADS, low=1, high=100)
    context = ("workloads", p.subject, org, project, state or "")
    anchor = resume_position(context, _opt_str(args, "cursor"))
    workloads = await svc.list_workloads(
        p, org_id=org, project_id=project, state=rec.WorkloadState(state) if state else None
    )
    workloads.sort(key=lambda w: (w.created_at, w.id), reverse=True)
    start = 0
    if anchor:
        start = next((i + 1 for i, w in enumerate(workloads) if w.id == anchor), 0)
        if not start:
            raise McpToolError("List changed; restart from the first page.", status=409)
    rows: list[_Obj] = []
    page: _Obj = {"total": len(workloads), "workloads": rows, "next_cursor": None}
    for i, wl in enumerate(workloads[start : start + limit], start + 1):
        rows.append({**_pick(wl, "id state created_by created_at"), **_pick(wl.spec, "name accelerator_type")})
        page["next_cursor"] = page_cursor(context, wl.id) if i < len(workloads) else None
        if not fits_result(page):
            rows.pop()
            if not rows:
                raise McpToolError("Workload summary exceeds the MCP limit; use the REST API.", status=413)
            page["next_cursor"] = page_cursor(context, rows[-1]["id"])
            break
    return page


_SECTIONS = {
    "summary": "name accelerator_type",
    "resources": "name gang accelerator_type capacity_class provider region cell_group_count worker_count placement",
    "recovery": "name checkpointable checkpoint_grace_seconds reclaim_policy max_retries max_failure_retries "
    "max_preemption_retries",
}
_SECTIONS["full"] = " ".join(_SECTIONS.values()) + (
    " priority_band intra_band_priority required_executor estimated_duration_seconds tpu_chips worker_resource_scope"
)


async def get_workload(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    section = _opt_str(args, "section") or "full"
    wl = await _selected_workload(svc, p, sc, args)
    if section not in _SECTIONS:
        raise McpToolError("section must be full, summary, resources or recovery", status=400)
    doc = _pick(wl, "id state org_id project_id created_by created_at updated_at attempt generation parent_workload_id")
    doc["spec"] = wl.spec.model_dump(mode="json", include=set(_SECTIONS[section].split()))
    if section == "full":
        # A workload view is not a reusable launch spec. Do not copy arbitrary
        # commands, environment, hook, worker addresses or callback capabilities.
        doc.update(_pick(wl, "failure_count capacity_loss_count preemption_count schedulable depends_on"))
        doc.update(checkpoint_recorded=bool(wl.checkpoint_uri), execution_kind=wl.spec.execution.kind)
        if len(wl.model_dump_json()) > MAX_RESULT_CHARS:
            doc.update(truncated=True, next_action="Use the authenticated REST API for the original record.")
    return doc


async def get_workload_logs(svc: ControlPlaneService, p: rec.Principal, sc: McpScope, args: _Obj) -> _Obj:
    wl = await _selected_workload(svc, p, sc, args)
    wid = wl.id
    if (ctrl := getattr(sc.app.state, "controller", None) if sc.app else None) is None:
        raise McpToolError("this plane serves no workload logs", status=503)
    meta = {"workload_id": wl.id, "state": wl.state}
    if "cursor" in args or "limit" in args:
        if "tail" in args:
            raise McpToolError("Choose a tail or a cursor page, not both.", status=400)
        context = ("logs", p.subject, wl.org_id, wl.project_id, wl.id)
        after = resume_position(context, _opt_str(args, "cursor", MAX_RESULT_CHARS))
        limit = _integer(args, "limit", default=DEFAULT_LOG_LINES, low=1, high=1000)
        while True:
            try:
                page = await ctrl.workload_log_page(wid, after=after, limit=limit)
            except CellAgentUnavailableError:
                return {**meta, "unavailable": True, "records": [], "next_cursor": None}
            for row in page["records"]:
                if isinstance(row.get("message"), str):
                    row["message"] = _sanitize(wl, sc, row["message"])
            cursor = page.get("next_cursor")
            page["next_cursor"] = page_cursor(context, cursor) if cursor and not page.get("unavailable") else None
            if fits_result({**meta, **page}):
                return {**meta, **page}
            # Never slice a page while returning the controller's end-of-page cursor.
            if limit == 1:
                raise McpToolError("Log record or cursor too large; use the CLI or REST log-page endpoint.", status=413)
            limit //= 2
    tail = _integer(args, "tail", default=DEFAULT_LOG_LINES, low=1, high=MAX_LOG_LINES)
    try:
        text = await ctrl.workload_logs(wid)
    except CellAgentUnavailableError:
        text = "cell agent unreachable; live output unavailable. Check archived output once the run settles."
        meta["unavailable"] = True
    lines = _sanitize(wl, sc, str(text)).splitlines()
    shown = "\n".join(lines[-tail:])
    return {
        **meta,
        "total_lines": len(lines),
        "lines_shown": min(tail, len(lines)),
        "truncated": len(shown) > MAX_LOG_CHARS or len(lines) > tail,
        "logs": shown[-MAX_LOG_CHARS:],
    }
