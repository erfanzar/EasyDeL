# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scoped, bounded discovery and canonical ID validation for evaluation tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

from eyvan.assistant_knowledge import get_full_catalog
from eyvan.records import Permission, Principal
from eyvan.server.api.mcp_results import fits_result, page_cursor, resume_position
from eyvan.server.api.mcp_routes import McpScope, McpToolError, _integer, _Obj, _opt_str

if TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService


_FIELDS = (
    "id",
    "display_name",
    "aliases",
    "category",
    "description",
    "dataset",
    "runner",
    "grader",
    "primary_metric",
    "requires_code_execution",
    "requires_docker",
    "default_agent",
    "num_items",
    "default_k",
)
_METADATA = ("task_version", "dependencies", "metric_direction", "data_access", "supported_modes", "prerequisites")


def _entries() -> list[_Obj]:
    entries = get_full_catalog().get("benchmarks")
    if (
        not isinstance(entries, list)
        or not entries
        or not all(isinstance(e, dict) and isinstance(e.get("id"), str) and e["id"].strip() for e in entries)
    ):
        raise McpToolError("Benchmark catalog is unavailable or malformed", status=503)
    return entries


def validate_benchmarks(benchmarks: list[str]) -> None:
    """Only canonical catalog IDs can be submitted; aliases are for discovery."""
    known = {entry["id"] for entry in _entries()}
    if any(task not in known for task in benchmarks):
        raise McpToolError("Unknown benchmark ID; use list_benchmarks to select canonical IDs", status=400)


def _row(entry: _Obj) -> _Obj:
    # The catalog identifies execution backends as runners. A dataset path does
    # not establish access, nor is the catalog revision a per-task version.
    row = {key: entry[key] for key in _FIELDS if key in entry}
    row["backend"] = entry.get("backend") or entry.get("runner") or "unknown"
    for key in _METADATA:
        row[key] = entry[key] if entry.get(key) is not None else "unknown"
    return row


async def list_benchmarks(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    org, project = sc.require()
    svc.authorizer.require(p, Permission.READ, org_id=org, project_id=project)
    search = (_opt_str(args, "search") or "").casefold()
    backend = (_opt_str(args, "backend") or "").casefold()
    limit = _integer(args, "limit", default=10, low=1, high=50)
    context = ("list_benchmarks", p.subject, org, project, search, backend)
    after = resume_position(context, _opt_str(args, "cursor")) or "0"
    matches = []
    for entry in _entries():
        row = _row(entry)
        if backend and backend != row["backend"].casefold():
            continue
        if search:
            fields = [row.get(key) for key in ("id", "display_name", "category", "description", "dataset")]
            fields.extend(row.get("aliases") or [])
            if not any(isinstance(value, str) and search in value.casefold() for value in fields):
                continue
        matches.append(row)

    if not after.isascii() or not after.isdecimal() or int(after) > len(matches):
        raise McpToolError("Invalid benchmark cursor", status=400)
    start = int(after)
    rows: list[_Obj] = []
    page: _Obj = {"benchmarks": rows, "total": len(matches), "next_cursor": None}
    for index, row in enumerate(matches[start : start + limit], start + 1):
        cursor = page_cursor(context, str(index)) if index < len(matches) else None
        if not fits_result({**page, "benchmarks": [*rows, row], "next_cursor": cursor}):
            if not rows:
                raise McpToolError("Benchmark entry exceeds the MCP result limit", status=413)
            break
        rows.append(row)
        page["next_cursor"] = cursor
    return page
