# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Bounded MCP views of the authenticated tracking and collaboration routes."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import typing as tp
from dataclasses import replace

from eyvan.assistant_knowledge.security import SECRET_TOKEN_PREFIXES
from eyvan.records import Principal
from eyvan.server.api import mcp_api_bridge
from eyvan.server.api._http import finite_number
from eyvan.server.api.collab_routes import _run_metric
from eyvan.server.api.mcp_results import fits_result, page_cursor, page_revision, redact_secrets, resume_position
from eyvan.server.api.mcp_routes import (
    _METRIC_KEY,
    _RUN_ID,
    MAX_RESULT_CHARS,
    McpScope,
    McpToolError,
    _integer,
    _Obj,
    _opt_str,
)
from eyvan.server.api.tracking_proxy import _run_keys, require_project_member
from eyvan.server.service.errors import AuthorizationError, NotFoundError
from eyvan.track._format import FINISH_STATUSES, MAX_ATTEMPT, MAX_RANK

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService

_RUNS = "/api/v1/tracking/runs"
_RUN_SOURCE_LIMIT = 1000
_MAX_SCOPE_PROBES = 32
_CONCURRENT_SCOPE_PROBES = 4
# Do not flatten arbitrary config, env, notes or tracker diagnostics into model context.
_SETTINGS = (
    "lr learning_rate weight_decay dropout seed batch_size total_batch_size gradient_accumulation_steps max_steps epochs"
).split()


async def _get(sc: McpScope, path: str, **query: object) -> _Obj:
    if sc.request is None:
        raise McpToolError("tracking tools require the MCP HTTP endpoint", status=503)
    try:
        response = await mcp_api_bridge.dispatch(
            sc.request,
            method="GET",
            curated_read=True,
            path=path,
            query=query,
            default_scope=sc.require(),
            dev_auth=bool(sc.settings and sc.settings.dev_auth_enabled),
        )
    except mcp_api_bridge.ApiBridgeError as exc:
        # Upstream error detail can contain arbitrary tracker data, including credentials.
        message = "Tracking is not configured or unavailable" if exc.status == 503 else "Tracking request failed"
        raise McpToolError(message, status=exc.status, kind=exc.kind) from None
    if not isinstance(data := response["body"], dict):
        raise McpToolError("Invalid tracking response", status=502)
    return data


def _listed_runs(data: _Obj) -> list[_Obj]:
    return [r for r in data.get("runs", []) if isinstance(r, dict) and isinstance(r.get("run_id"), str)]


async def _other_scopes(svc: ControlPlaneService, p: Principal, sc: McpScope, path: str, **query: object) -> list[_Obj]:
    """Name the caller's other projects in which ``path`` finds a visible run.

    A job may choose its own tracking project, so a workload and its run need not share one.
    Every probe uses the authorized route: a hidden run or foreign project is never named.
    """
    here = sc.require()
    async with svc._read_session() as tx:
        registered = [project.key for project in await tx.list_projects()]
    scopes = []
    for scope in dict.fromkeys((*sc.candidates, *registered)):
        if scope == here:
            continue
        try:
            require_project_member(svc, p, org_id=scope[0], project_id=scope[1])
        except AuthorizationError:
            continue
        scopes.append(scope)
    scopes = sorted(scopes, key=lambda scope: (scope[0] != here[0], scope))[:_MAX_SCOPE_PROBES]
    slots = asyncio.Semaphore(_CONCURRENT_SCOPE_PROBES)

    async def tracked(scope: tuple[str, str]) -> bool:
        try:
            async with slots:
                data = await _get(replace(sc, org_id=scope[0], project_id=scope[1]), path, **query)
        except McpToolError:
            return False
        return bool(_listed_runs(data) if path == _RUNS else data.get("run_id"))

    found = await asyncio.gather(*(tracked(scope) for scope in scopes))
    return [{"org_id": o, "project_id": pr} for (o, pr), hit in zip(scopes, found, strict=True) if hit]


def _mapping(value: object) -> _Obj:
    return value if isinstance(value, dict) else {}


def _config_diff(runs: dict[str, _Obj]) -> list[_Obj]:
    result = []
    for group in ("", "train", "training", "optimizer"):
        for key in _SETTINGS:
            values = {}
            for rid, run in runs.items():
                config = _mapping(run.get("config"))
                section = _mapping(config.get(group)) if group else config
                values[rid] = finite_number(section.get(key))
            if len(set(values.values())) > 1:
                result.append({"key": f"{group}.{key}" if group else key, "values": values})
    return result


def _metadata(run: _Obj, key: str, item: _Obj) -> _Obj:
    summary = _mapping(run.get("summary"))
    meta = _mapping(_mapping(run.get("metric_metadata", summary.get("metric_metadata"))).get(key))
    result = {}
    for field in ("unit", "version", "direction"):
        fallback = _mapping(run.get(f"metric_{field}s")).get(key)
        value = meta.get(field, meta.get("goal", fallback) if field == "direction" else fallback)
        if field in item and value is not None and value != item[field]:
            return {"conflict": True}
        result[field] = item.get(field, value)
    return result


def _compatibility(metadata: list[_Obj], goal: str | None = None) -> tuple[bool, str | None]:
    """Use explicit metadata only. A unit/version on just one side is not a match."""
    units, versions, directions = set(), set(), set()
    if goal:
        directions.add(goal)
    for meta in metadata:
        if meta.get("conflict"):
            return False, None
        for field, values in (("unit", units), ("version", versions)):
            value = meta.get(field)
            if value is not None and type(value) not in (str, int):
                return False, None
            values.add(value)
        direction = meta.get("direction")
        if direction is not None:
            if direction not in ("min", "max"):
                return False, None
            directions.add(direction)
    if len(units) > 1 or len(versions) > 1 or len(directions) > 1:
        return False, None
    return True, next(iter(directions), None)


def _stats(item: _Obj, snapshot: float | None, x: str, points: int) -> _Obj:
    # The tracker returns [x, mean, min, max]. A bucket's x is its start,
    # not necessarily the step of its extremum or of the latest observation.
    raw = item.get("points") or []
    down = bool(item.get("downsampled")) or (finite_number(item.get("total")) or 0) > len(raw)
    series = []
    extrema: dict[str, tuple[float, float | None]] = {}
    for pt in raw:
        if not isinstance(pt, list) or len(pt) < 2:
            continue
        axis, mean = finite_number(pt[0]), finite_number(pt[1])
        if axis is None or mean is None:
            continue
        lo = finite_number(pt[2]) if len(pt) >= 3 else mean
        hi = finite_number(pt[3]) if len(pt) >= 4 else mean
        series.append([axis, mean, lo, hi])
        step = axis if x == "step" and not down else None
        if lo is not None and ("min" not in extrema or lo < extrema["min"][0]):
            extrema["min"] = lo, step
        if hi is not None and ("max" not in extrema or hi > extrema["max"][0]):
            extrema["max"] = hi, step
    steps = x == "step" and not down and bool(series)
    return {
        "first": series[0][1] if series and not down else None,
        "first_step": series[0][0] if steps else None,
        "latest": series[-1][1] if series and not down else snapshot,
        "latest_step": series[-1][0] if steps else None,
        "extrema": extrema,
        "downsampled": down,
        "finite_points": len(series),
        "series": _sample(series, points),
    }


def _sample(series: list, limit: int) -> list:
    if len(series) <= limit:
        return series
    if limit <= 1:
        return series[-1:] if limit else []
    return [series[i * (len(series) - 1) // (limit - 1)] for i in range(limit)]


def _run_fields(run: _Obj, fields: list[str]) -> _Obj:
    row = {k: run.get(k) for k in fields}
    if run.get("workload_conflict", False) is not False:
        row.update(workload_id=None, workload_conflict=True)
    return row


async def list_runs(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    org, project = sc.require()
    require_project_member(svc, p, org_id=org, project_id=project)
    status = _opt_str(args, "status", 32)
    wid = _opt_str(args, "workload_id", 128)
    if wid and not _RUN_ID.fullmatch(wid):
        raise McpToolError("invalid workload_id", status=400)
    limit = _integer(args, "limit", default=50, low=1, high=200)
    # The proxy scales its upstream search horizon with limit, before applying visibility.
    query = {"workload_id": wid, "status": status, "limit": _RUN_SOURCE_LIMIT}
    runs = _listed_runs(await _get(sc, _RUNS, **query))
    context = ("runs", p.subject, org, project, status or "", wid or "", page_revision(r["run_id"] for r in runs))
    start = _page_start(context, _opt_str(args, "cursor"), len(runs))
    fields = "run_id name group status workload_id attempts last_step updated_at keys_count".split()
    rows: list[_Obj] = []
    page: _Obj = {
        "org_id": org,
        "project_id": project,
        "runs": rows,
        "next_cursor": None,
        "source_limit": _RUN_SOURCE_LIMIT,
    }
    for i, run in enumerate(runs[start : start + limit], start + 1):
        row = _run_fields(run, fields)
        cursor = page_cursor(context, str(i)) if i < len(runs) else None
        if not fits_result({**page, "runs": [*rows, row], "next_cursor": cursor}):
            if not rows:
                raise McpToolError("Run summary exceeds the MCP limit; use the REST API.", status=413)
            break
        rows.append(row)
        page["next_cursor"] = cursor
    if wid and not runs:
        if others := await _other_scopes(svc, p, sc, _RUNS, **query):
            page["tracked_in"] = others
    return page


def _page_start(context: tuple[str, ...], cursor: str | None, count: int) -> int:
    position = resume_position(context, cursor)
    if position and (not position.isdecimal() or not 0 < int(position) < count):
        raise McpToolError("Invalid cursor; restart from the first page.", status=400)
    return int(position or 0)


async def _run_detail(
    svc: ControlPlaneService, p: Principal, sc: McpScope, rid: str, *, allow_mixed: bool = False
) -> _Obj:
    org, project = sc.require()
    path = f"{_RUNS}/{rid}"
    try:
        detail = await _get(sc, path)
    except McpToolError as exc:
        if exc.status != 404 or not (others := await _other_scopes(svc, p, sc, path)):
            raise
        names = ", ".join(f"{s['org_id']}/{s['project_id']}" for s in others)
        message = f"This run is not tracked in {org}/{project}. Pass org_id and project_id for: {names}"
        raise McpToolError(message, status=404, kind=exc.kind) from None
    if detail.get("run_id") != rid or (detail.get("org_id", org), detail.get("project_id", project)) != (org, project):
        raise McpToolError("Unexpected tracking run", status=502)
    if not allow_mixed and detail.get("workload_conflict", False) is not False:
        raise McpToolError("Conflicting workload identities; inspect the run with get_run_metrics.", status=409)
    return detail


async def _recheck_binding(
    svc: ControlPlaneService, p: Principal, sc: McpScope, run: _Obj, *, allow_mixed: bool = False
) -> _Obj:
    # Series and samples have no atomic workload binding. Reauthorize after
    # reading them and never upgrade an already ambiguous snapshot to a match.
    current = await _run_detail(svc, p, sc, run["run_id"], allow_mixed=allow_mixed)
    if current.get("workload_id") != run.get("workload_id") or current.get("workload_conflict", False) is not False:
        if not allow_mixed:
            raise McpToolError("Workload identity changed while reading metrics; retry the comparison.", status=409)
        return {**run, "workload_id": None, "workload_conflict": True}
    return run


# Reject whole identifiers/refs rather than returning a redacted but apparently usable path.
_TOKEN_COMPONENT = re.compile(r"(?:^|[._/+-])(?:" + "|".join(map(re.escape, SECRET_TOKEN_PREFIXES)) + ")", re.I)
_SENSITIVE = re.compile(
    r"password|passwd|secret|credential|api[_-]?key|private[_-]?key|access[_-]?key|authorization|cookie|"
    r"(?:^|[._/-])(?:env(?:ironment)?|token|auth|signature|bearer|eyv|ghp|hf|sk)(?:[._/-]|$)",
    re.I,
)
_LABEL = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]{0,95}")
_CONFIG_ID = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_./+-]{0,255}")
_SHA256 = re.compile(r"[a-f0-9]{64}")
_REVISION = re.compile(r"[a-fA-F0-9]{7,64}")
_DIGEST = re.compile(r"sha256:[a-f0-9]{64}")
_OUTPUT_REF = re.compile(r"(?:gs|s3|eyvan)://[a-zA-Z0-9._-]+/[a-zA-Z0-9_./-]{1,160}")


def _safe(value: object, pattern: re.Pattern[str] = _LABEL) -> str | None:
    if isinstance(value, str) and len(value) <= 256 and pattern.fullmatch(value):
        if not _SENSITIVE.search(value) and not _TOKEN_COMPONENT.search(value) and redact_secrets(value) == value:
            return value
    return None


def _count(value: object) -> int | None:
    return value if type(value) is int and 0 <= value < 2**64 else None


def _config_hash(config: _Obj) -> str | None:
    """Fingerprint the effective tracker config, not the workload environment or a workflow draft."""

    def clean(value: object) -> object:
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if _safe(k, _CONFIG_ID)}
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, str):
            # Omit arbitrary free text, credentials, commands and signed URLs even under unfamiliar keys.
            return _safe(value, _CONFIG_ID) or _safe(value, _OUTPUT_REF) or _safe(value, _DIGEST)
        return value

    if not (redacted := clean(config)):
        return None
    raw = json.dumps(redacted, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "sha256:" + hashlib.sha256(raw.encode()).hexdigest()


async def _workload_evidence(svc: ControlPlaneService, p: Principal, sc: McpScope, result: _Obj, latest: _Obj) -> None:
    """The tracker link is not authority to inspect a workload or a private workflow."""
    wid = result["workload_id"]
    if not wid:
        return
    try:
        wl = await svc.get_workload(p, wid)
    except (AuthorizationError, NotFoundError):
        return
    if (wl.org_id, wl.project_id) != sc.require():
        return
    if workspace := wl.spec.resolved_workspace():
        result["workspace_sha256"] = workspace.sha256
    if wl.spec.execution.kind == "callable":
        result["callable_sha256"] = wl.spec.execution.sha256
    result["workload_attempt"] = wl.attempt
    spend = await svc.workload_cost(p, wid)
    if spend.leases:
        result["cost"] = {
            "basis": "workload leases across attempts",
            "currency": "USD",
            **spend.model_dump(mode="json", include={"settled", "reserved", "priced", "leases"}),
        }
    # Tracker attempt zero is valid, but workload topologies are one-based.
    attempt = _count(latest.get("attempt"))
    async with svc._read_session() as tx:
        topo = None
        if attempt is not None and 0 < attempt <= MAX_ATTEMPT:
            topo = await tx.get_workload_topology(wid, attempt)
        launch = await tx.get_workflow_launch_by_workload(wid)
    # Requeue can advance generation without advancing attempt. Once the counters
    # diverge, require a frozen topology or an explicit generation to bind current refs.
    generation = _count(latest.get("generation", topo.generation if topo else attempt))
    if topo and generation == topo.generation:
        result["topology"] = topo.model_dump(
            mode="json", include={"attempt", "generation", "total_rank_count", "digest"}
        )
        result["topology"]["cell_count"] = len(topo.cells)
    if attempt == wl.attempt and generation == wl.generation and (topo is None or topo.generation == generation):
        if wl.spec.execution.kind == "callable":
            result["declared_result_ref"] = _safe(wl.spec.execution.result_uri, _OUTPUT_REF)
        if wl.checkpoint_uri:
            result["checkpoint"]["workload_ref"] = _safe(wl.checkpoint_uri, _OUTPUT_REF)
    if launch and (launch.org_id, launch.project_id) == sc.require():
        try:
            await svc.get_workflow_revision(
                p, launch.workflow_id, launch.workflow_version, org_id=wl.org_id, project_id=wl.project_id
            )
        except (AuthorizationError, NotFoundError):
            return
        result["launch_package_revision"] = _safe(launch.resolved_commit, _REVISION)
        result["package_revision"] = result["package_revision"] or result["launch_package_revision"]


def _protect_checkpoint_refs(result: _Obj) -> None:
    """Keep references comparable within a project, never usable as restore addresses or receipts."""
    checkpoint = result["checkpoint"]
    roots = set()
    for key in ("last_ref", "saved_ref", "workload_ref"):
        if location := checkpoint.get(key):
            roots.add(location.rstrip("/"))
            payload = json.dumps([result["org_id"], result["project_id"], location]).encode()
            checkpoint[key] = "checkpoint:" + hashlib.sha256(payload).hexdigest()
    # A tracker can also list the same tree (or one of its shards) as an output.
    result["output_refs"] = [
        ref for ref in result["output_refs"] if not any(ref == root or ref.startswith(root + "/") for root in roots)
    ]


async def run_manifest(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    """Only project recorded fields. Neither a checkpoint nor a new attempt proves restore."""
    org, project = sc.require()
    require_project_member(svc, p, org_id=org, project_id=project)
    rid = _opt_str(args, "run_id", 128, req=True) or ""
    if not _RUN_ID.fullmatch(rid) or _TOKEN_COMPONENT.search(rid):
        raise McpToolError("invalid run_id", status=400)
    run = await _run_detail(svc, p, sc, rid)
    config, summary = _mapping(run.get("config")), _mapping(run.get("summary"))
    train = _mapping(config.get("train", config.get("training")))
    data = _mapping(config.get("data", config.get("dataset")))
    runtime = _mapping(config.get("runtime"))
    cursor = summary.get("data_cursor", data.get("cursor", config.get("data_cursor")))
    version = data.get("version", config.get("dataset_version"))
    image = config.get("image_digest", runtime.get("image_digest", config.get("image")))
    attempts = run.get("attempt_list")
    attempts = attempts if isinstance(attempts, list) else []
    refs = summary.get("output_refs")
    refs = refs if isinstance(refs, list) else []
    result: _Obj = {
        "schema_version": 1,
        "org_id": org,
        "project_id": project,
        "run_id": rid,
        "workload_id": _safe(run.get("workload_id")),
        "code_revision": _safe(config.get("git_commit", config.get("code_revision")), _REVISION),
        "workspace_sha256": _safe(config.get("workspace_sha256"), _SHA256),
        "package_revision": _safe(config.get("package_revision", config.get("easydel_commit")), _REVISION),
        "image_digest": _safe(image.rsplit("@", 1)[-1], _DIGEST) if isinstance(image, str) else None,
        "config_hash": _config_hash(config),
        "config_hash_source": "redacted tracker config",
        "seed": _count(config.get("seed", train.get("seed"))),
        "precision": _safe(config.get("precision", train.get("precision", config.get("dtype")))),
        "data": {
            "version": _safe(version) or _count(version),
            "split": _safe(data.get("split", config.get("dataset_split"))),
            "cursor": _safe(cursor) or _count(cursor),
        },
        "runtime": {
            k: _safe(runtime.get(k, config.get(k))) for k in ("runtime_version", "driver_version", "compiler_version")
        },
        "topology": None,
        "attempts": _count(run.get("attempts")),
        "attempt_list": [
            {
                "attempt": row["attempt"],
                "first_step": _count(row.get("first_step")),
                "last_step": _count(row.get("last_step")),
                "status": row.get("status") if row.get("status") in FINISH_STATUSES else None,
            }
            for row in attempts[-16:]
            if isinstance(row, dict) and _count(row.get("attempt")) is not None
        ],
        "checkpoint": {
            "last_checkpoint_step": _count(summary.get("last_checkpoint_step")),
            "checkpoints_saved": _count(summary.get("checkpoints_saved")),
            "last_ref": _safe(summary.get("last_checkpoint_path"), _OUTPUT_REF),
            "saved_ref": _safe(summary.get("checkpoint_path"), _OUTPUT_REF),
        },
        "latest_metrics": {},
        "cost": None,
        "output_refs": [ref for ref in refs[:8] if _safe(ref, _OUTPUT_REF)],
        "truncated": len(attempts) > 16 or len(refs) > 8,
    }
    for key, value in _mapping(run.get("latest_metrics")).items():
        if len(result["latest_metrics"]) == 32:
            result["truncated"] = True
            break
        if _safe(key, _METRIC_KEY) and (number := finite_number(value)) is not None:
            result["latest_metrics"][key] = number
    # Never promote an older row if the tracker's last attempt is malformed.
    await _workload_evidence(svc, p, sc, result, _mapping(attempts[-1]) if attempts else {})
    _protect_checkpoint_refs(result)
    required = (
        "package_revision image_digest config_hash seed precision topology attempt_list latest_metrics output_refs"
    )
    missing = [k for k in required.split() if result[k] in (None, {}, [])]
    if not (result["workspace_sha256"] or result["code_revision"] or result.get("callable_sha256")):
        missing.append("code_revision_or_workspace")
    for section in ("data", "runtime"):
        missing.extend(f"{section}.{k}" for k, v in result[section].items() if v is None)
    checkpoint = result["checkpoint"]
    if checkpoint["last_checkpoint_step"] is None and not any(checkpoint.values()):
        missing.append("checkpoint")
    if not result["cost"] or not result["cost"]["priced"]:
        missing.append("cost")
    result.update(missing_fields=missing, complete=not missing and not result["truncated"])
    if not fits_result(result):
        raise McpToolError("Run manifest exceeds the MCP limit", status=413)
    return result


def _valid_sample(row: object) -> bool:
    if not isinstance(row, list) or len(row) != 5:
        return False
    attempt, rank, step, timestamp, value = row
    return (
        type(attempt) is int
        and 0 <= attempt <= MAX_ATTEMPT
        and type(rank) is int
        and 0 <= rank <= MAX_RANK
        and type(step) is int
        and 0 <= step < 2**63
        and finite_number(timestamp) is not None
        and (value is None or finite_number(value) is not None)
    )


async def _raw_metrics(svc: ControlPlaneService, p: Principal, sc: McpScope, rid: str, key: str, args: _Obj) -> _Obj:
    limit = _integer(args, "limit", default=50, low=1, high=100)
    context = ("samples", p.subject, *sc.require(), rid, key)
    position = resume_position(context, _opt_str(args, "cursor"))
    expected, _, start = position.partition(".")
    if position and not (
        _SHA256.fullmatch(expected) and start.isascii() and start.isdecimal() and 0 < int(start) < 2**53
    ):
        raise McpToolError("Invalid raw metrics cursor", status=400)
    offset = int(start or 0)
    detail = await _run_detail(svc, p, sc, rid, allow_mixed=True)
    data = await _get(sc, f"{_RUNS}/{rid}/samples", key=key, offset=offset, limit=limit)
    samples, more, revision = data.get("samples"), data.get("has_more"), data.get("revision")
    if not (
        data.get("run_id") == rid
        and data.get("key") == key
        and _count(data.get("offset")) == offset
        and isinstance(revision, str)
        and _SHA256.fullmatch(revision)
        and type(more) is bool
        and isinstance(samples, list)
        and len(samples) <= limit
        and (not more or len(samples) == limit)
        and all(_valid_sample(row) for row in samples)
    ):
        raise McpToolError("Invalid raw metrics page", status=502)
    if expected and (expected != revision or not samples):
        raise McpToolError("Tracker segments changed; restart from the first page.", status=409)
    detail = await _recheck_binding(svc, p, sc, detail, allow_mixed=True)
    result: _Obj = {
        "run": _run_fields(detail, ["run_id", "workload_id", "status"]),
        "key": key,
        "point_format": "[attempt, rank, step, time, value]",
        "downsampled": False,
        "samples": samples,
    }
    # A smaller wire page must not advance past the rows it omitted.
    while True:
        end = offset + len(samples)
        result["next_cursor"] = page_cursor(context, f"{revision}.{end}") if more else None
        if fits_result(result):
            return result
        if len(samples) <= 1:
            raise McpToolError("Sample exceeds the MCP limit", status=413)
        del samples[len(samples) // 2 :]
        more = True


async def get_run_metrics(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    org, project = sc.require()
    require_project_member(svc, p, org_id=org, project_id=project)
    rid = _opt_str(args, "run_id", 128, req=True) or ""
    points = _integer(args, "points", default=50, low=1, high=1000)
    x, keys = _opt_str(args, "x", 128) or "step", args.get("keys")
    if not _RUN_ID.fullmatch(rid) or not _safe(x, _METRIC_KEY):
        raise McpToolError("invalid run_id or x axis", status=400)
    if keys is not None and not (
        isinstance(keys, list) and 1 <= len(keys) <= 16 and all(_safe(k, _METRIC_KEY) for k in keys)
    ):
        raise McpToolError("keys must be a list of 1 to 16 metric names", status=400)
    raw = args.get("raw", False)
    if type(raw) is not bool:
        raise McpToolError("raw must be a boolean", status=400)
    if raw:
        if not keys or len(keys) != 1 or "points" in args or "x" in args:
            raise McpToolError("raw requires exactly one key and no points or x", status=400)
        return await _raw_metrics(svc, p, sc, rid, keys[0], args)
    if "limit" in args or "cursor" in args:
        raise McpToolError("limit and cursor require raw=true", status=400)
    detail = await _run_detail(svc, p, sc, rid, allow_mixed=True)
    available = [k for k in detail.get("keys", ()) if _safe(k, _METRIC_KEY)]
    selected = keys or available[:8]
    data: _Obj = {}
    if selected:
        data = await _get(sc, f"{_RUNS}/{rid}/series", x=x, points=points, key=selected)
        detail = await _recheck_binding(svc, p, sc, detail, allow_mixed=True)
    rows = []
    for item in data.get("series", []):
        if not isinstance(item, dict) or item.get("key") not in selected:
            continue
        samples = item.get("points") or []
        if not isinstance(samples, list) or not all(isinstance(pt, list) and 2 <= len(pt) <= 4 for pt in samples):
            raise McpToolError("Invalid metric series", status=502)
        rows.append(
            {
                "key": item["key"],
                "points": [[finite_number(n) for n in pt] for pt in samples],
                "downsampled": item.get("downsampled") is True,
                **{k: _count(item.get(k)) for k in ("rank", "total", "nonfinite")},
            }
        )
    run_fields = "run_id name status workload_id attempts last_step updated_at".split()
    result: _Obj = {
        "run": _run_fields(detail, run_fields),
        "available_keys": available[:100],
        "x": x,
        "series": rows,
        "point_format": "[x, mean, min, max]",
    }
    # Producer summaries are arbitrary JSON, not a trusted set of metrics.
    summary = _mapping(detail.get("summary"))
    result["run"]["summary"] = {k: v for k in selected if (v := finite_number(summary.get(k))) is not None}
    while not fits_result(result):
        if result["run"].pop("summary", None):
            result["summary_omitted"] = True
        elif points > 1:
            points //= 2
            for row in rows:
                row["points"] = _sample(row["points"] or [], points)
            result["series_truncated"] = True
        elif result["available_keys"]:
            result["available_keys"] = []
            result["keys_omitted"] = True
        else:
            raise McpToolError("Metrics exceed the MCP limit; select fewer keys.", status=413)
    return result


async def compare_runs(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    """Compare authorized runs; raw deltas are latest minus the selected baseline."""
    org, project = sc.require()
    require_project_member(svc, p, org_id=org, project_id=project)
    ids, keys = args.get("run_ids"), args.get("keys")
    for values, name, pattern, maximum in ((ids, "run_ids", _RUN_ID, 12), (keys, "keys", _METRIC_KEY, 32)):
        if name == "keys" and values is None:
            continue
        if (
            not isinstance(values, list)
            or not 1 <= len(values) <= maximum
            or not all(
                _safe(s, pattern) if name == "keys" else isinstance(s, str) and pattern.fullmatch(s) for s in values
            )
        ):
            raise McpToolError(f"{name} must be a list of 1 to {maximum} valid names", status=400)
    baseline = _opt_str(args, "baseline", 128) or ids[0]
    if baseline not in ids:
        raise McpToolError("baseline must be a run_id in run_ids", status=400)
    points = _integer(args, "points", default=300, low=1, high=2000)
    x = _opt_str(args, "x", 128) or "step"
    if not _safe(x, _METRIC_KEY):
        raise McpToolError("invalid x axis", status=400)

    # Authorize every run before reading series. The individual series route retains
    # downsampling flags that the aggregate /tracking/compare projection drops.
    runs = {rid: await _run_detail(svc, p, sc, rid) for rid in dict.fromkeys(ids)}
    if keys is None:
        available = [{k for k in _run_keys(run) if _safe(k, _METRIC_KEY)} for run in runs.values()]
        keys = sorted(set.intersection(*available) or set.union(*available))[:12]
    metrics: dict[str, _Obj] = {key: {"metadata": [], "values": {}} for key in keys}
    # Bound memory before accumulating the full 12 x 32 matrix. Every point
    # still participates in the statistics; only display samples are thinned.
    limit = min(points, MAX_RESULT_CHARS // (16 * len(runs) * max(1, len(metrics))))
    truncated = False
    for rid, run in runs.items():
        if not metrics:
            break
        data = await _get(sc, f"{_RUNS}/{rid}/series", key=list(metrics), points=points, x=x)
        series = {s["key"]: s for s in data.get("series", []) if isinstance(s, dict) and isinstance(s.get("key"), str)}
        for key, metric in metrics.items():
            item = series.get(key, {})
            metric["metadata"].append(_metadata(run, key, item))
            stat = _stats(item, _run_metric(run, key), x, limit)
            metric["values"][rid] = stat
            truncated |= stat["finite_points"] > len(stat["series"])
    if metrics:
        for run in runs.values():
            await _recheck_binding(svc, p, sc, run)
    for metric in metrics.values():
        metric["comparable"], metric["direction"] = _compatibility(metric.pop("metadata"))
        rows = metric["values"]
        metric["coverage"] = sum(v["latest"] is not None for v in rows.values())
        base = rows[baseline]["latest"]
        for row in rows.values():
            row["best"], row["best_step"] = row.pop("extrema").get(metric["direction"], (None, None))
            valid = metric["comparable"] and row["latest"] is not None and base is not None
            row["delta_vs_baseline"] = finite_number(row["latest"] - base) if valid else None
    result: _Obj = {
        "org_id": org,
        "project_id": project,
        "run_ids": list(runs),
        "baseline": baseline,
        "config_diff": _config_diff(runs),
        "metrics": metrics,
        "x": x,
        "point_format": "[x,mean,min,max]",
        "series_truncated": truncated,
        "omitted_metrics": 0,
    }
    # Keep the MCP JSON parseable: thin display data before dropping any summaries.
    while not fits_result(result):
        if limit:
            limit //= 2
            for metric in metrics.values():
                for row in metric["values"].values():
                    row["series"] = _sample(row["series"], limit)
            result["series_truncated"] = True
        elif result["config_diff"]:
            result["config_diff"].pop()
            result["config_truncated"] = True
        else:
            metrics.popitem()
            result["omitted_metrics"] += 1
    return result


async def experiment_summary(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    """Page the official leaderboard, excluding hidden baselines and unrankable scores."""
    org, project = sc.require()
    require_project_member(svc, p, org_id=org, project_id=project)
    eid = _opt_str(args, "experiment_id", 128, req=True) or ""
    metric = _opt_str(args, "metric", 128)
    limit = _integer(args, "limit", default=20, low=1, high=100)
    cursor = _opt_str(args, "cursor")
    if not _RUN_ID.fullmatch(eid) or (metric and not _safe(metric, _METRIC_KEY)):
        raise McpToolError("invalid experiment_id or metric", status=400)
    if cursor and not re.fullmatch(r"[a-f0-9]{24}\.[1-9][0-9]{0,5}", cursor):
        raise McpToolError("invalid cursor", status=400)
    board = await _get(sc, f"/api/v1/collaboration/experiments/{eid}/leaderboard")
    configured = _safe(board.get("metric_key"), _METRIC_KEY)
    key = metric or configured
    # The leaderboard computes speedrun ordering and ACLs but omits metric
    # metadata. Intersect with the authorized experiment listing before ranking.
    runs = {}
    if board["tracker_available"] and board["entries"]:
        listing = await _get(sc, _RUNS, experiment_id=eid, limit=500)
        runs = {run["run_id"]: run for run in listing["runs"] if isinstance(run.get("run_id"), str)}
    rows = [r for r in board["entries"] if r["run_id"] in runs and _RUN_ID.fullmatch(r["run_id"])]
    comparable = False
    mixed = {rid for rid, run in runs.items() if run.get("workload_conflict", False) is not False}
    if key and key == configured and not mixed:
        scored = [runs[r["run_id"]] for r in rows if finite_number(r["best_value"]) is not None]
        comparable, _ = _compatibility([_metadata(run, key, {}) for run in scored], board["goal"])
        comparable &= bool(scored)
    if not comparable:
        rows.sort(key=lambda r: r["run_id"])
    visible = {r["run_id"] for r in rows}
    baseline = board.get("baseline_run_id")
    revision = page_revision((r["run_id"], r["run_id"] in mixed) for r in rows)
    context = ("experiment", p.subject, org, project, eid, key or "", str(comparable), revision)
    start = _page_start(context, cursor, len(rows))
    result: _Obj = {
        "org_id": org,
        "project_id": project,
        "experiment_id": eid,
        "metric": key,
        "rules": {
            "metric_key": configured,
            "goal": board["goal"],
            "target_value": finite_number(board["target_value"]) if configured else None,
            "baseline_run_id": baseline if baseline in visible else None,
        },
        "tracker_available": board["tracker_available"],
        "comparable": comparable,
        "activity": {
            "run_count": len(rows),
            "running_count": sum(r["status"] == "running" for r in rows),
            "notes_count": board["notes_count"],
            "last_run_update": max(
                (v for r in rows if (v := finite_number(r.get("updated_at"))) is not None), default=None
            ),
        },
        "runs": [],
        "leaderboard": [],
        "next_cursor": None,
    }
    rank = 0
    for index, row in enumerate(rows[: start + limit]):
        rid = row["run_id"]
        best = finite_number(row["best_value"]) if comparable else None
        rank += int(best is not None)
        if index < start:
            continue
        latest = _run_metric(runs[rid], key) if key and rid not in mixed else None
        if key and key == configured and latest is None and rid not in mixed:
            latest = finite_number(row["latest_value"])
        status = row["status"] if row["status"] in (*FINISH_STATUSES, "running") else "unknown"
        result["runs"].append({"run_id": rid, "status": status, "latest": latest, "notes_count": row["notes_count"]})
        if best is not None:
            result["leaderboard"].append(
                {
                    "run_id": rid,
                    "rank": rank,
                    "best": best,
                    "reached_target": row["reached_target"],
                    "steps_to_target": row["steps_to_target"],
                    "time_to_target_s": row["time_to_target_s"],
                    "delta_vs_baseline": row["delta_vs_baseline"] if baseline in visible else None,
                }
            )
        result["next_cursor"] = page_cursor(context, str(index + 1)) if index + 1 < len(rows) else None
        if not fits_result(result):
            if index == start:
                raise McpToolError("Experiment row exceeds the MCP limit", status=413)
            result["runs"].pop()
            if best is not None:
                result["leaderboard"].pop()
            result["next_cursor"] = page_cursor(context, str(index))
            break
    return result
