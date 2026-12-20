# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Authenticated, scope- and visibility-authorized reads and comparisons from the run tracker."""

from __future__ import annotations

import asyncio
import json
import math
import typing as tp
from contextlib import asynccontextmanager
from urllib.parse import unquote

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import Field

from eyvan.config import EyvanSettings
from eyvan.records import Permission, Principal
from eyvan.server.api._http import SafePathId, ScopeQuery, StrictModel, fast_json_response, finite_number
from eyvan.server.api.auth import authenticated_principal
from eyvan.server.local.daemon import LocalDaemonError
from eyvan.server.local.tracker import LocalTrackerError, read_tracker_record, read_tracker_token
from eyvan.server.service import ControlPlaneService
from eyvan.server.service.collaboration import CollaborationStore, can_view
from eyvan.server.service.errors import AuthorizationError
from eyvan.track._format import MEDIA_TYPES, validate_run_id
from eyvan.track._rich import MAX_BLOB_BYTES

if tp.TYPE_CHECKING:
    import httpx

_BLOB_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; sandbox",
    "Cache-Control": "private, no-store",
    "Content-Disposition": "inline",
}
_Sha256 = tp.Annotated[str, Path(pattern=r"^[0-9a-f]{64}$")]
_ItemId = tp.Annotated[str, Path(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,191}$")]
_Principal = tp.Annotated[Principal, Depends(authenticated_principal)]

_UNCONFIGURED = "Run tracking is not configured; run `eyvan track up --local` or set EYVAN_TRACKER_URL."
_PRIVATE_RUN = "You do not have permission to view this run."
_TIMEOUT_DETAIL = "Run tracker timed out before responding; check `eyvan track status` or retry shortly."
_UNREACHABLE_DETAIL = "Run tracker is unreachable; check `eyvan track status` or restart with `eyvan track up --local`."
_BAD_JSON_DETAIL = "Run tracker returned an invalid JSON response; check `eyvan track status` or its logs."

_RUN_FILTERS = frozenset(("org_id", "project_id", "owner", "visibility", "experiment_id", "group", "status"))
_ACTIVE_WL_STATES = frozenset(("pending", "admitted", "leased", "dispatching", "running", "checkpointing", "cancelling"))
_NON_TERMINAL_STATUSES = frozenset(("", "unknown", "running"))
_WL_TERMINAL_MAP = {"succeeded": "finished", "failed": "failed", "cancelled": "aborted"}
_SCALAR_TYPES = (str, int, bool, type(None))


def reconcile_run_status(tracker_status: tp.Any, workload_state: str | None) -> str | None:
    """Reconcile a non-terminal tracker status against the authoritative control-plane workload state."""
    raw = tracker_status.strip().lower() if isinstance(tracker_status, str) else ""
    fallback = tracker_status if isinstance(tracker_status, str) else None
    if raw not in _NON_TERMINAL_STATUSES or not isinstance(workload_state, str) or not workload_state.strip():
        return fallback
    wl = workload_state.strip().lower()
    return "running" if wl in _ACTIVE_WL_STATES else _WL_TERMINAL_MAP.get(wl, fallback)


class RunCompareRequest(StrictModel):
    org_id: str = Field(min_length=1, max_length=128, pattern=r"\S")
    project_id: str = Field(min_length=1, max_length=128, pattern=r"\S")
    run_ids: list[str] = Field(min_length=1, max_length=12)
    keys: list[str] = Field(default_factory=list, max_length=32)
    x: str = Field(default="step", min_length=1, max_length=128)
    points: int = Field(default=300, ge=1, le=2000)


def sanitize_json_value(value: tp.Any, *, _isfinite: tp.Callable[[float], bool] = math.isfinite) -> tp.Any:
    """Recursively replace non-finite floats (NaN / +-Inf) with ``None`` for strict JSON output."""
    t = type(value)
    if t in _SCALAR_TYPES:
        return value
    if t is float:
        return value if _isfinite(value) else None
    if t is dict:
        out_d: dict[tp.Any, tp.Any] | None = None
        for k, v in value.items():
            vt = type(v)
            sv = v if vt in _SCALAR_TYPES else ((v if _isfinite(v) else None) if vt is float else sanitize_json_value(v))
            if sv is not v:
                if out_d is None:
                    out_d = dict(value)
                out_d[k] = sv
        return value if out_d is None else out_d
    if t is list:
        out_l: list[tp.Any] | None = None
        for idx, item in enumerate(value):
            it = type(item)
            si = (
                item
                if it in _SCALAR_TYPES
                else ((item if _isfinite(item) else None) if it is float else sanitize_json_value(item))
            )
            if si is not item:
                if out_l is None:
                    out_l = list(value)
                out_l[idx] = si
        return value if out_l is None else out_l
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return value if _isfinite(value) else None
    if isinstance(value, dict):
        return {k: sanitize_json_value(v) for k, v in value.items()}
    return [sanitize_json_value(i) for i in value] if isinstance(value, (list, tuple)) else value


def _require_perms(
    service: ControlPlaneService,
    principal: Principal,
    org_id: str,
    project_id: str,
    perms: tuple[Permission, ...],
    label: str,
) -> None:
    authz = service.authorizer
    if authz.allows(principal, Permission.MANAGE_FLEET) or any(
        authz.allows(principal, p, org_id=org_id, project_id=project_id) for p in perms
    ):
        return
    raise AuthorizationError(f"{principal.subject!r} lacks {label} access for {org_id}/{project_id}")


def require_project_member(service: ControlPlaneService, principal: Principal, *, org_id: str, project_id: str) -> None:
    _require_perms(
        service,
        principal,
        org_id,
        project_id,
        (Permission.READ, Permission.SUBMIT, Permission.MANAGE_PROJECT),
        "project",
    )


def require_project_writer(service: ControlPlaneService, principal: Principal, *, org_id: str, project_id: str) -> None:
    _require_perms(service, principal, org_id, project_id, (Permission.SUBMIT, Permission.MANAGE_PROJECT), "write")


def is_project_admin(service: ControlPlaneService, principal: Principal, *, org_id: str, project_id: str) -> bool:
    return bool(
        service.authorizer.allows(principal, Permission.MANAGE_FLEET)
        or service.authorizer.allows(principal, Permission.MANAGE_PROJECT, org_id=org_id, project_id=project_id)
    )


def _can_view_doc(subject: str, doc: tp.Mapping[str, tp.Any], *, is_admin: bool) -> bool:
    return can_view(
        subject, owner=doc["owner"], visibility=doc["visibility"], shared_with=doc["shared_with"], is_admin=is_admin
    )


def resolve_tracker_credentials(settings: EyvanSettings) -> tuple[str, str | None]:
    """Resolve the upstream tracker URL and bearer token, or raise HTTP 503."""
    url, token = settings.tracker_url, settings.tracker_token
    if url is None:
        try:
            if (rec := read_tracker_record()) is not None:
                url, token = rec.url, read_tracker_token(rec)
        except (OSError, ValueError, LocalDaemonError, LocalTrackerError):
            raise HTTPException(status_code=503, detail=_UNCONFIGURED) from None
    if url is None:
        raise HTTPException(status_code=503, detail=_UNCONFIGURED)
    return url, token


async def resolve_workload_metadata(
    service: ControlPlaneService, workload_ids: tp.Sequence[str], *, org_id: str, project_id: str
) -> dict[str, tuple[str | None, str | None]]:
    """Resolve ``{workload_id: (created_by, state)}`` within ``(org_id, project_id)``."""
    unique = list(dict.fromkeys(w for w in workload_ids if isinstance(w, str) and w))
    if not unique:
        return {}
    out: dict[str, tuple[str | None, str | None]] = {}
    try:
        async with service.repository.transaction() as tx:
            for wid in unique:
                rec = await tx.get_workload(wid)
                if rec is not None and rec.org_id == org_id and rec.project_id == project_id:
                    st = getattr(rec, "state", None)
                    out[wid] = (rec.created_by or None, str(st.value if hasattr(st, "value") else st) if st else None)
    except Exception:
        return out
    return out


async def resolve_run_workload_owner(
    service: ControlPlaneService, *, org_id: str, project_id: str, run_id: str, workload_id: str | None = None
) -> str | None:
    cands = [c for c in (workload_id, run_id) if isinstance(c, str) and c]
    meta = await resolve_workload_metadata(service, cands, org_id=org_id, project_id=project_id)
    return (
        meta[workload_id] if isinstance(workload_id, str) and workload_id in meta else meta.get(run_id, (None, None))
    )[0]


def run_matches_experiment(run: tp.Mapping[str, tp.Any], exp: tp.Mapping[str, tp.Any]) -> bool:
    """Return whether ``run`` belongs to ``exp`` via explicit link, launch label, group, or tags."""
    if run.get("experiment_id") == exp["id"]:
        return True
    if exp.get("group_filter") and run.get("group") == exp["group_filter"]:
        return True
    if (tags := exp.get("tag_filter")) and set(tags) <= set(run.get("tags") or ()):
        return True
    raw_exp = run.get("experiment")
    return isinstance(raw_exp, str) and raw_exp.strip() in {exp["id"], exp["name"]}


def enrich_run_record(
    run: dict[str, tp.Any],
    overlay: dict[str, tp.Any] | None,
    *,
    workload_owner: str | None = None,
    workload_state: str | None = None,
    notes_count: int = 0,
    resolved_experiment_id: str | None = None,
) -> dict[str, tp.Any]:
    """Merge a tracker run summary/detail dict with its durable collaboration overlay."""
    m = run.copy()
    src = overlay if overlay is not None else m
    m["owner"] = (overlay.get("owner") if overlay is not None else None) or m.get("owner") or workload_owner or None
    m["visibility"] = src.get("visibility") or "team"
    m["shared_with"] = list(src.get("shared_with") or ())
    m["experiment_id"] = src.get("experiment_id") or resolved_experiment_id
    m["pinned"] = bool(src.get("pinned", False))
    m["notes_count"] = notes_count
    if (reconciled := reconcile_run_status(m.get("status"), workload_state)) is not None:
        m["status"] = reconciled
    return m


def _load_collab_snapshot(
    store: CollaborationStore, org_id: str, project_id: str
) -> tuple[dict[str, dict[str, tp.Any]], dict[str, int]]:
    return store.list_run_overlays(org_id, project_id), store.count_notes_by_target(org_id, project_id, "run")


async def enrich_runs_snapshot(
    runs: list[tp.Any],
    *,
    service: ControlPlaneService,
    store: CollaborationStore | None,
    principal: Principal,
    org_id: str,
    project_id: str,
    owner: str | None = None,
    visibility: str | None = None,
    experiment_id: str | None = None,
    group: str | None = None,
    status: str | None = None,
    preloaded_collab: tuple[dict[str, dict[str, tp.Any]], dict[str, int]] | None = None,
) -> tuple[dict[str, dict[str, tp.Any]], list[dict[str, tp.Any]]]:
    """Enrich runs with overlays, workload metadata, and note counts; return ``(all_by_id, visible_filtered)``."""
    if preloaded_collab is not None:
        overlays, note_counts = preloaded_collab
    elif store is not None:
        overlays, note_counts = await asyncio.to_thread(_load_collab_snapshot, store, org_id, project_id)
    else:
        overlays, note_counts = {}, {}

    lookup_wls: list[str] = []
    needs_exp = experiment_id is not None
    # Older trackers omit the scope. Never enrich or expose a row that
    # explicitly contradicts it, including to project administrators.
    dict_runs = [
        item
        for item in runs
        if isinstance(item, dict)
        and (item.get("org_id", org_id), item.get("project_id", project_id)) == (org_id, project_id)
    ]
    for item in dict_runs:
        rid = item.get("run_id") if isinstance(item.get("run_id"), str) else None
        ov = overlays.get(rid) if rid else None
        if not needs_exp and not (ov and ov.get("experiment_id")) and item.get("experiment"):
            needs_exp = True
        raw_st = item.get("status")
        if (
            not ((ov and ov.get("owner")) or item.get("owner"))
            or not isinstance(raw_st, str)
            or raw_st.strip().lower() in _NON_TERMINAL_STATUSES
        ):
            lookup_wls.extend(c for c in (item.get("workload_id"), rid) if isinstance(c, str) and c)

    wl_meta = (
        await resolve_workload_metadata(service, lookup_wls, org_id=org_id, project_id=project_id) if lookup_wls else {}
    )
    admin = is_project_admin(service, principal, org_id=org_id, project_id=project_id)
    exp_by_label: dict[str, str] = {}
    target_exp: dict[str, tp.Any] | None = None
    if needs_exp and store is not None:
        exps = await asyncio.to_thread(store.list_experiments, org_id, project_id)
        vis_exps = exps if admin else [e for e in exps if _can_view_doc(principal.subject, e, is_admin=False)]
        for e in vis_exps:
            eid = str(e["id"])
            exp_by_label.setdefault(eid, eid)
            if isinstance(nm := e.get("name"), str):
                exp_by_label.setdefault(nm, eid)
        target_exp = next((e for e in vis_exps if e["id"] == experiment_id), None)
    norm_status = status.strip().lower() if isinstance(status, str) and status.strip() else None

    all_enriched: dict[str, dict[str, tp.Any]] = {}
    visible: list[dict[str, tp.Any]] = []
    for item in dict_runs:
        rid = item.get("run_id") if isinstance(item.get("run_id"), str) else None
        wid = item.get("workload_id") if isinstance(item.get("workload_id"), str) else None
        ov = overlays.get(rid) if rid else None
        wl_info = (wl_meta.get(wid) if wid else None) or (wl_meta.get(rid) if rid else None)
        raw_e = item.get("experiment")
        res_exp = (
            exp_by_label.get(raw_e.strip())
            if (exp_by_label and not (ov and ov.get("experiment_id")) and isinstance(raw_e, str) and raw_e.strip())
            else None
        )
        enr = enrich_run_record(
            item,
            ov,
            workload_owner=wl_info[0] if wl_info else None,
            workload_state=wl_info[1] if wl_info else None,
            notes_count=note_counts.get(rid, 0) if rid else 0,
            resolved_experiment_id=res_exp,
        )
        if rid:
            all_enriched[rid] = enr
        if not admin and not _can_view_doc(principal.subject, enr, is_admin=False):
            continue
        if (owner is not None and enr.get("owner") != owner) or (
            visibility is not None and enr.get("visibility") != visibility
        ):
            continue
        if (
            experiment_id is not None
            and enr.get("experiment_id") != experiment_id
            and not (target_exp and run_matches_experiment(enr, target_exp))
        ):
            continue
        if group is not None and enr.get("group") != group:
            continue
        if norm_status is not None and (
            not isinstance(rs := enr.get("status"), str) or rs.strip().lower() != norm_status
        ):
            continue
        visible.append(enr)
    return all_enriched, visible


async def enrich_and_filter_runs(runs: list[tp.Any], **kwargs: tp.Any) -> list[dict[str, tp.Any]]:
    return (await enrich_runs_snapshot(runs, **kwargs))[1]


@asynccontextmanager
async def _tracker_client(
    app: FastAPI, *, transport: httpx.AsyncBaseTransport | None = None, client: httpx.AsyncClient | None = None
) -> tp.AsyncIterator[httpx.AsyncClient]:
    import httpx as _httpx

    try:
        if client is not None:
            yield client
            return
        if (sel := getattr(app.state, "tracking_transport", transport)) is not None:
            async with _httpx.AsyncClient(transport=sel, timeout=30.0, trust_env=False, follow_redirects=False) as owned:
                yield owned
            return
        existing = getattr(app.state, "tracking_http_client", None)
        if not (isinstance(existing, _httpx.AsyncClient) and not existing.is_closed):
            existing = _httpx.AsyncClient(
                timeout=30.0,
                trust_env=False,
                follow_redirects=False,
                limits=_httpx.Limits(max_connections=64, max_keepalive_connections=32),
            )
            app.state.tracking_http_client = existing
        yield existing
    except _httpx.TimeoutException:
        raise HTTPException(status_code=502, detail=_TIMEOUT_DETAIL) from None
    except _httpx.HTTPError:
        raise HTTPException(status_code=502, detail=_UNREACHABLE_DETAIL) from None


def _parse_json(response: httpx.Response) -> tp.Any:
    try:
        return json.loads(response.content)
    except ValueError:
        raise HTTPException(status_code=502, detail=_BAD_JSON_DETAIL) from None


def _extract_run_acl(meta: tp.Mapping[str, tp.Any]) -> tuple[str | None, str, tp.Sequence[str], str | None]:
    owner = meta["owner"] if isinstance(meta.get("owner"), str) and meta["owner"] else None
    raw_vis = meta.get("visibility")
    vis = raw_vis.strip().lower() if isinstance(raw_vis, str) and raw_vis.strip() else "team"
    shared = list(meta["shared_with"]) if isinstance(meta.get("shared_with"), list) else ()
    wid = meta["workload_id"] if isinstance(meta.get("workload_id"), str) and meta["workload_id"] else None
    return owner, vis, shared, wid


async def _tracker_raw_get(
    app: FastAPI,
    settings: EyvanSettings,
    path: str,
    params: tp.Sequence[tuple[str, str | int]],
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    client: httpx.AsyncClient | None = None,
) -> httpx.Response:
    url, token = resolve_tracker_credentials(settings)
    hdrs = {"Authorization": f"Bearer {token}"} if token else {}
    async with _tracker_client(app, transport=transport, client=client) as cli:
        return await cli.get(f"{url.rstrip('/')}{path}", params=list(params), headers=hdrs)


async def fetch_tracker_run_metadata(
    app: FastAPI,
    settings: EyvanSettings,
    *,
    org_id: str,
    project_id: str,
    run_id: str,
    transport: httpx.AsyncBaseTransport | None = None,
    client: httpx.AsyncClient | None = None,
    allow_unconfigured: bool = False,
    allow_non_json_media_mock: bool = False,
) -> tuple[int | None, dict[str, tp.Any] | None]:
    """Fetch ``GET /api/v1/tracking/runs/{run_id}`` metadata from the configured tracker."""
    try:
        resp = await _tracker_raw_get(
            app,
            settings,
            f"/api/v1/tracking/runs/{run_id}",
            [("org_id", org_id), ("project_id", project_id)],
            transport=transport,
            client=client,
        )
    except HTTPException as exc:
        if exc.status_code == 503 and allow_unconfigured:
            return None, None
        raise
    if resp.status_code == 404:
        return 404, None
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail="Run tracker returned an error while verifying run visibility.")
    if (
        allow_non_json_media_mock
        and resp.headers.get("content-type", "").split(";", 1)[0].strip().lower() in MEDIA_TYPES
    ):
        return 200, None
    if not isinstance(payload := _parse_json(resp), dict):
        raise HTTPException(
            status_code=502, detail="Run tracker returned an unexpected response while verifying run visibility."
        )
    return 200, payload


async def authorize_run_access(
    *,
    app: FastAPI,
    settings: EyvanSettings,
    service: ControlPlaneService,
    store: CollaborationStore | None,
    principal: Principal,
    org_id: str,
    project_id: str,
    run_id: str,
    overlay: dict[str, tp.Any] | None = None,
    overlay_loaded: bool = False,
    tracker_headers: tp.Mapping[str, str] | None = None,
    tracker_run: dict[str, tp.Any] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    client: httpx.AsyncClient | None = None,
    allow_unconfigured_tracker: bool = False,
    allow_missing_tracker_run: bool = False,
    allow_non_json_media_mock: bool = False,
    detail: str = _PRIVATE_RUN,
) -> dict[str, tp.Any] | None:
    """Enforce run visibility across collaboration overlays, tracker metadata, and workload ownership."""
    admin = is_project_admin(service, principal, org_id=org_id, project_id=project_id)
    if not overlay_loaded and store is not None:
        overlay = await asyncio.to_thread(store.get_run_overlay, org_id, project_id, run_id)
    if overlay is not None:
        if not _can_view_doc(principal.subject, overlay, is_admin=admin):
            raise HTTPException(status_code=403, detail=detail)
        return overlay
    if admin:
        return None
    if tracker_run is not None:
        if "run_id" not in tracker_run:
            return None
        owner, vis, shared, wid = _extract_run_acl(tracker_run)
    elif tracker_headers is not None and tracker_headers.get("X-Eyvan-Run-Visibility") is not None:
        vis = (tracker_headers.get("X-Eyvan-Run-Visibility") or "").strip().lower() or "team"
        owner = unquote(tracker_headers.get("X-Eyvan-Run-Owner") or "") or None
        wid, shared = (unquote(tracker_headers.get("X-Eyvan-Workload-Id") or "") or None), ()
    else:
        code, meta = await fetch_tracker_run_metadata(
            app,
            settings,
            org_id=org_id,
            project_id=project_id,
            run_id=run_id,
            transport=transport,
            client=client,
            allow_unconfigured=allow_unconfigured_tracker,
            allow_non_json_media_mock=allow_non_json_media_mock,
        )
        if code is None or (code == 404 and allow_missing_tracker_run):
            return None
        if code == 404:
            raise HTTPException(status_code=403, detail=detail)
        if meta is None or "run_id" not in meta:
            return None
        owner, vis, shared, wid = _extract_run_acl(meta)
    owner = owner or await resolve_run_workload_owner(
        service, org_id=org_id, project_id=project_id, run_id=run_id, workload_id=wid
    )
    if not can_view(principal.subject, owner=owner, visibility=vis, shared_with=shared, is_admin=False):
        raise HTTPException(status_code=403, detail=detail)
    return None


async def tracker_get_json(
    app: FastAPI,
    settings: EyvanSettings,
    path: str,
    params: tp.Sequence[tuple[str, str | int]],
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[int, tp.Any]:
    resp = await _tracker_raw_get(app, settings, path, params, transport=transport, client=client)
    return resp.status_code, _parse_json(resp)


class TruncatedRunPage(Exception):
    """The tracker returned a full page without a continuation token."""


async def fetch_enriched_runs(
    app: FastAPI,
    settings: EyvanSettings,
    service: ControlPlaneService,
    store: CollaborationStore | None,
    *,
    principal: Principal,
    org_id: str,
    project_id: str,
    limit: int = 500,
    workload_id: str | None = None,
    require_complete: bool | tp.Literal["raise"] = False,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[bool, bool, dict[str, dict[str, tp.Any]], list[dict[str, tp.Any]]]:
    """Fetch and enrich tracker runs for one scope; returns ``(ok, unavailable, all_by_id, visible)``."""
    params: list[tuple[str, str | int]] = [("org_id", org_id), ("project_id", project_id), ("limit", limit)]
    if workload_id is not None:
        params.append(("workload_id", workload_id))
    try:
        code, payload = await tracker_get_json(
            app,
            settings,
            "/api/v1/tracking/runs",
            params,
            transport=transport,
        )
    except HTTPException as exc:
        if exc.status_code in {502, 503}:
            return False, exc.status_code == 502, {}, []
        raise
    if code != 200 or not isinstance(payload, dict) or not isinstance(payload.get("runs"), list):
        return False, True, {}, []
    runs = payload["runs"]
    if require_complete and len(runs) >= limit:
        # This endpoint has no continuation token. Availability does not prove a
        # unique workload binding when another candidate may be outside the page.
        if require_complete == "raise":
            raise TruncatedRunPage
        return False, True, {}, []
    if workload_id is not None:
        # Older trackers may ignore the query. An explicit binding always wins over a run ID.
        runs = [
            run
            for run in runs
            if isinstance(run, dict)
            and (run.get("workload_id") or run.get("run_id")) == workload_id
            and (run.get("org_id", org_id), run.get("project_id", project_id)) == (org_id, project_id)
        ]
    all_enr, vis = await enrich_runs_snapshot(
        runs, service=service, store=store, principal=principal, org_id=org_id, project_id=project_id
    )
    return True, False, all_enr, vis


async def fetch_visible_workload_run(
    app: FastAPI,
    settings: EyvanSettings,
    service: ControlPlaneService,
    store: CollaborationStore | None,
    *,
    principal: Principal,
    org_id: str,
    project_id: str,
    workload_id: str,
    run_id: str,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, tp.Any] | None:
    """Read attempt evidence without trusting list identity or carrying its stale ACL forward."""
    try:
        validate_run_id(run_id)
    except ValueError:
        return None
    try:
        _, run = await fetch_tracker_run_metadata(
            app, settings, org_id=org_id, project_id=project_id, run_id=run_id, transport=transport
        )
    except HTTPException as exc:
        if exc.status_code in {502, 503}:
            return None
        raise
    if (
        run is None
        or run.get("run_id") != run_id
        or (run.get("workload_id") or run_id) != workload_id
        or (run.get("org_id", org_id), run.get("project_id", project_id)) != (org_id, project_id)
    ):
        return None
    visible = await enrich_and_filter_runs(
        [run], service=service, store=store, principal=principal, org_id=org_id, project_id=project_id
    )
    return visible[0] if visible else None


def _flatten_config(config: tp.Any, prefix: str = "", depth: int = 0) -> dict[str, tp.Any]:
    if not isinstance(config, dict) or depth >= 16:
        return {}
    out: dict[str, tp.Any] = {}
    for k, v in config.items():
        fk = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict) and v and depth + 1 < 16:
            out.update(_flatten_config(v, fk, depth + 1))
        else:
            out[fk] = v
    return out


def _run_keys(run: dict[str, tp.Any]) -> list[str]:
    if isinstance(raw := run.get("keys"), list) and all(isinstance(k, str) for k in raw):
        return list(raw)
    return sorted(str(k) for k in latest) if isinstance(latest := run.get("latest_metrics"), dict) else []


def _build_compare_summaries(
    run_ids: list[str],
    runs: list[dict[str, tp.Any]],
    selected_keys: list[str],
    all_keys: list[str],
    series_by_key: dict[str, dict[str, dict[str, list[tp.Any]]]],
    x_axis: str,
) -> tuple[list[dict[str, tp.Any]], list[dict[str, tp.Any]]]:
    flats = {rid: sanitize_json_value(_flatten_config(r.get("config"))) for rid, r in zip(run_ids, runs, strict=True)}
    config_diff = sorted(
        (
            {
                "key": k,
                "values": {rid: flats[rid].get(k) for rid in run_ids},
                "differs": len(
                    {(k in flats[rid], json.dumps(flats[rid].get(k), sort_keys=True, default=str)) for rid in run_ids}
                )
                > 1,
            }
            for k in {ck for f in flats.values() for ck in f}
        ),
        key=lambda e: (not e["differs"], e["key"]),
    )

    def _run_stat(rid: str, run: dict[str, tp.Any], key: str) -> dict[str, tp.Any]:
        fy, fmin, fmax, last_x = [], [], [], None
        if ser := series_by_key.get(key, {}).get(rid):
            xs, ys, mins, maxs = ser["x"], ser["y"], ser["min"], ser["max"]
            for i, ry in enumerate(ys):
                if (vy := finite_number(ry)) is not None:
                    fy.append(vy)
                    last_x = xs[i] if i < len(xs) else last_x
                if (vmn := finite_number(mins[i]) if i < len(mins) else vy) is not None:
                    fmin.append(vmn)
                if (vmx := finite_number(maxs[i]) if i < len(maxs) else vy) is not None:
                    fmax.append(vmx)
        if fy:
            return {
                "latest": fy[-1],
                "min": min(fmin or fy),
                "max": max(fmax or fy),
                "last_step": last_x if x_axis == "step" else run.get("last_step"),
            }
        fb = next(
            (
                v
                for f in ("latest_metrics", "summary")
                if isinstance(b := run.get(f), dict) and (v := finite_number(b.get(key))) is not None
            ),
            None,
        )
        return {"latest": fb, "min": fb, "max": fb, "last_step": run.get("last_step") if fb is not None else None}

    metric_summary = [
        {"key": key, "values": {rid: _run_stat(rid, run, key) for rid, run in zip(run_ids, runs, strict=True)}}
        for key in (selected_keys or all_keys[:12])
    ]
    return config_diff, metric_summary


def register_tracking_routes(
    app: FastAPI,
    *,
    settings: EyvanSettings,
    service: ControlPlaneService,
    collaboration_store: CollaborationStore | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """Register the tracker proxy and multi-run compare endpoints."""

    def _store(request: Request) -> CollaborationStore | None:
        return collaboration_store or getattr(request.app.state, "collaboration_store", None)

    async def upstream(
        request: Request,
        *,
        principal: Principal,
        org_id: str | None = None,
        project_id: str | None = None,
        run_id: str | None = None,
        blob: bool = False,
        skip_post_auth: bool = False,
        already_authorized: bool = False,
        is_admin: bool | None = None,
        strip_params: frozenset[str] = frozenset(("org_id", "project_id")),
        extra_params: tp.Sequence[tuple[str, str | int]] = (),
    ) -> httpx.Response:
        import httpx as _httpx

        no, np = (
            (org_id.strip() if org_id is not None else None),
            (project_id.strip() if project_id is not None else None),
        )
        overlay, admin, store = None, bool(is_admin), _store(request)
        if no is not None and np is not None:
            if not already_authorized:
                require_project_member(service, principal, org_id=no, project_id=np)
            if is_admin is None:
                admin = is_project_admin(service, principal, org_id=no, project_id=np)
            if run_id is not None and store is not None:
                overlay = await asyncio.to_thread(store.get_run_overlay, no, np, run_id)
                if overlay is not None and not _can_view_doc(principal.subject, overlay, is_admin=admin):
                    raise HTTPException(status_code=403, detail=_PRIVATE_RUN)
        url, token = resolve_tracker_credentials(settings)
        params: list[tuple[str, str | int]] = [
            (k, v) for k, v in request.query_params.multi_items() if k not in strip_params
        ]
        if no is not None and np is not None:
            params.extend((("org_id", no), ("project_id", np)))
        params.extend(extra_params)
        hdrs = {"Authorization": f"Bearer {token}"} if token else {}
        needs_post_auth = (
            not skip_post_auth
            and run_id is not None
            and no is not None
            and np is not None
            and overlay is None
            and not admin
        )

        async def _post_auth(cli: httpx.AsyncClient, **kw: tp.Any) -> None:
            assert no is not None and np is not None and run_id is not None
            await authorize_run_access(
                app=app,
                settings=settings,
                service=service,
                store=store,
                principal=principal,
                org_id=no,
                project_id=np,
                run_id=run_id,
                overlay_loaded=True,
                client=cli,
                **kw,
            )

        target = f"{url.rstrip('/')}{request.url.path}"
        async with _tracker_client(request.app, transport=transport) as cli:
            if not blob:
                resp = await cli.get(target, params=params, headers=hdrs)
                if needs_post_auth and resp.status_code == 200:
                    await _post_auth(cli, tracker_headers=resp.headers)
                return resp
            had_hdrs = False
            async with cli.stream("GET", target, params=params, headers=hdrs) as resp:
                if (
                    needs_post_auth
                    and resp.status_code == 200
                    and resp.headers.get("X-Eyvan-Run-Visibility") is not None
                ):
                    had_hdrs = True
                    await _post_auth(cli, tracker_headers=resp.headers)
                cl_raw = resp.headers.get("content-length", "")
                if cl_raw.isdigit() and int(cl_raw) > MAX_BLOB_BYTES:
                    raise HTTPException(status_code=502, detail="Tracker returned an oversized blob.")
                ct = resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if resp.status_code == 200 and ct not in MEDIA_TYPES:
                    raise HTTPException(
                        status_code=502, detail="Tracker returned a media type the plane will not serve."
                    )
                buf = bytearray()
                async for chunk in resp.aiter_bytes():
                    if len(buf) + len(chunk) > MAX_BLOB_BYTES:
                        raise HTTPException(status_code=502, detail="Tracker returned an oversized blob.")
                    buf.extend(chunk)
                blob_resp = _httpx.Response(resp.status_code, content=bytes(buf), headers={"Content-Type": ct})
            if needs_post_auth and blob_resp.status_code == 200 and not had_hdrs:
                await _post_auth(cli, allow_non_json_media_mock=True)
            return blob_resp

    async def forward(
        request: Request,
        *,
        principal: Principal,
        org_id: str | None = None,
        project_id: str | None = None,
        run_id: str | None = None,
    ) -> JSONResponse:
        resp = await upstream(request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id)
        return JSONResponse(status_code=resp.status_code, content=_parse_json(resp))

    @app.get("/api/v1/tracking/health", tags=["tracking"])
    async def tracking_health(request: Request, principal: _Principal) -> JSONResponse:
        return await forward(request, principal=principal)

    @app.get("/api/v1/tracking/runs", tags=["tracking"])
    async def tracking_runs(
        request: Request,
        principal: _Principal,
        org_id: ScopeQuery,
        project_id: ScopeQuery,
        owner: str | None = Query(default=None, max_length=128),
        visibility: str | None = Query(default=None, max_length=32),
        experiment_id: str | None = Query(default=None, max_length=128),
        group: str | None = Query(default=None, max_length=256),
        status: str | None = Query(default=None, max_length=32),
        workload_id: str | None = Query(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"),
        limit: int | None = Query(default=None, ge=1, le=1000),
    ) -> Response:
        no, np = org_id.strip(), project_id.strip()
        require_project_member(service, principal, org_id=no, project_id=np)
        admin = is_project_admin(service, principal, org_id=no, project_id=np)
        filters = (owner, visibility, experiment_id, group, status, workload_id)
        has_filter = not admin or any(v is not None for v in filters)
        req_limit = limit if limit is not None else 200
        resp = await upstream(
            request,
            principal=principal,
            org_id=no,
            project_id=np,
            already_authorized=True,
            is_admin=admin,
            strip_params=_RUN_FILTERS | ({"limit"} if has_filter else set()),
            extra_params=[("limit", min(max(req_limit * 4, 200), 1000))] if has_filter else (),
        )
        payload = _parse_json(resp)
        if resp.status_code == 200 and isinstance(payload, dict) and isinstance(payload.get("runs"), list):
            runs = payload["runs"]
            if workload_id is not None:
                # Forward the filter before the tracker's cutoff, but older trackers
                # can ignore it. A run name alone is not proof of a workload link.
                runs = [
                    run
                    for run in runs
                    if isinstance(run, dict)
                    and run.get("workload_id") == workload_id
                    and run.get("workload_conflict", False) is False
                ]
            filtered = await enrich_and_filter_runs(
                runs,
                service=service,
                store=_store(request),
                principal=principal,
                org_id=no,
                project_id=np,
                owner=owner,
                visibility=visibility,
                experiment_id=experiment_id,
                group=group,
                status=status,
            )
            return fast_json_response({**payload, "runs": filtered[:req_limit] if has_filter else filtered})
        return fast_json_response(payload, status_code=resp.status_code)

    @app.post("/api/v1/tracking/compare", tags=["tracking"])
    async def tracking_compare(request: Request, body: RunCompareRequest, principal: _Principal) -> Response:
        no, np = body.org_id.strip(), body.project_id.strip()
        require_project_member(service, principal, org_id=no, project_id=np)
        try:
            deduped = list(dict.fromkeys(validate_run_id(r) for r in body.run_ids))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        store, admin = _store(request), is_project_admin(service, principal, org_id=no, project_id=np)
        collab = await asyncio.to_thread(_load_collab_snapshot, store, no, np) if store else ({}, {})
        if any(
            (ov := collab[0].get(rid)) is not None and not _can_view_doc(principal.subject, ov, is_admin=admin)
            for rid in deduped
        ):
            raise HTTPException(status_code=403, detail=_PRIVATE_RUN)
        resolve_tracker_credentials(settings)
        scope_p: list[tuple[str, str | int]] = [("org_id", no), ("project_id", np)]
        warnings: list[str] = []

        async with _tracker_client(request.app, transport=transport) as cli:
            details = await asyncio.gather(
                *(tracker_get_json(app, settings, f"/api/v1/tracking/runs/{r}", scope_p, client=cli) for r in deduped)
            )
            raw_runs: list[dict[str, tp.Any]] = []
            for rid, (code, payload) in zip(deduped, details, strict=True):
                if code == 404:
                    raise HTTPException(status_code=404, detail=f"Tracking run {rid!r} not found")
                if code != 200 or not isinstance(payload, dict):
                    detail = payload.get("detail") if isinstance(payload, dict) else "Tracker returned an error"
                    raise HTTPException(status_code=code if 400 <= code < 600 else 502, detail=detail)
                raw_runs.append(payload)

            all_by_id, visible = await enrich_runs_snapshot(
                raw_runs,
                service=service,
                store=store,
                principal=principal,
                org_id=no,
                project_id=np,
                preloaded_collab=collab,
            )
            if len(visible) < len(deduped):
                raise HTTPException(status_code=403, detail=_PRIVATE_RUN)
            enriched = [all_by_id[rid] for rid in deduped]
            key_sets = [set(_run_keys(r)) for r in enriched]
            all_keys = sorted(set().union(*key_sets)) if key_sets else []
            common_keys = sorted(set.intersection(*key_sets)) if key_sets else []
            selected = (
                list(dict.fromkeys(k for k in body.keys if isinstance(k, str) and k))[:32]
                if body.keys
                else (common_keys or all_keys)[:12]
            )
            series_by_key: dict[str, dict[str, dict[str, list[tp.Any]]]] = {k: {} for k in selected}
            if selected:

                async def _fetch_ser(rid: str, rkeys: set[str]) -> tuple[str, list[tp.Any], str | None, bool]:
                    klist = [k for k in selected if not rkeys or k in rkeys]
                    if not klist:
                        return rid, [], None, False
                    params = [*scope_p, ("x", body.x), ("points", body.points), *(("key", k) for k in klist)]
                    try:
                        code, data = await tracker_get_json(
                            app, settings, f"/api/v1/tracking/runs/{rid}/series", params, client=cli
                        )
                    except HTTPException as exc:
                        return rid, [], f"Series fetch failed for run {rid!r}: {exc.detail}", True
                    if code == 200 and isinstance(data, dict) and isinstance(data.get("series"), list):
                        return rid, data["series"], None, True
                    err = (
                        data["detail"]
                        if isinstance(data, dict) and isinstance(data.get("detail"), str)
                        else f"HTTP {code}"
                    )
                    return rid, [], f"Series fetch failed for run {rid!r}: {err}", True

                results = await asyncio.gather(*(_fetch_ser(r, ks) for r, ks in zip(deduped, key_sets, strict=True)))
                attempted = sum(int(att) for _, _, _, att in results)
                failed = sum(int(w is not None) for _, _, w, _ in results)
                for rid, slist, warn, _ in results:
                    if warn is not None:
                        warnings.append(warn)
                    for item in slist:
                        if isinstance(item, dict) and isinstance(item.get("key"), str):
                            pts = [pt for pt in (item.get("points") or ()) if isinstance(pt, list) and len(pt) >= 2]
                            series_by_key.setdefault(item["key"], {})[rid] = {
                                "x": [p[0] for p in pts],
                                "y": [p[1] for p in pts],
                                "min": [p[2] if len(p) >= 3 else p[1] for p in pts],
                                "max": [p[3] if len(p) >= 4 else p[1] for p in pts],
                            }
                if attempted > 0 and failed == attempted:
                    raise HTTPException(
                        status_code=502, detail="Run tracker failed to return series for all requested runs."
                    )

        config_diff, metric_summary = _build_compare_summaries(
            deduped, enriched, selected, all_keys, series_by_key, body.x
        )
        return fast_json_response(
            sanitize_json_value(
                {
                    "org_id": no,
                    "project_id": np,
                    "x": body.x,
                    "runs": enriched,
                    "common_keys": common_keys,
                    "all_keys": all_keys,
                    "selected_keys": selected,
                    "series_by_key": series_by_key,
                    "config_diff": config_diff,
                    "metric_summary": metric_summary,
                    "warnings": warnings,
                }
            )
        )

    @app.get("/api/v1/tracking/runs/{run_id}", tags=["tracking"])
    async def tracking_run(
        request: Request, principal: _Principal, run_id: SafePathId, org_id: ScopeQuery, project_id: ScopeQuery
    ) -> Response:
        no, np = org_id.strip(), project_id.strip()
        resp = await upstream(request, principal=principal, org_id=no, project_id=np, run_id=run_id, skip_post_auth=True)
        payload = _parse_json(resp)
        if resp.status_code == 200 and isinstance(payload, dict) and "run_id" in payload:
            if payload["run_id"] != run_id or (payload.get("org_id", no), payload.get("project_id", np)) != (no, np):
                raise HTTPException(status_code=502, detail="Tracker returned an unexpected run.")
            _, visible = await enrich_runs_snapshot(
                [payload], service=service, store=_store(request), principal=principal, org_id=no, project_id=np
            )
            if not visible:
                raise HTTPException(status_code=403, detail=_PRIVATE_RUN)
            return fast_json_response(visible[0])
        return fast_json_response(payload, status_code=resp.status_code)

    async def _fwd_run(
        request: Request, principal: _Principal, run_id: SafePathId, org_id: ScopeQuery, project_id: ScopeQuery
    ) -> JSONResponse:
        return await forward(request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id)

    _RUN_FWD_ROUTES = (
        "series:tracking_series samples:tracking_samples histograms:tracking_histograms episodes:tracking_episodes "
        "episodes/curve:tracking_episode_curve episodes/breakdown:tracking_episode_breakdown "
        "rollouts:tracking_rollouts completions:tracking_completions completions/stats:tracking_completion_stats "
        "tables:tracking_tables media:tracking_media"
    ).split()
    for entry in _RUN_FWD_ROUTES:
        suffix, name = entry.split(":")
        app.add_api_route(
            f"/api/v1/tracking/runs/{{run_id}}/{suffix}", _fwd_run, methods=["GET"], name=name, tags=["tracking"]
        )

    @app.get("/api/v1/tracking/runs/{run_id}/rollouts/{rollout_id}", tags=["tracking"])
    async def tracking_rollout(
        request: Request,
        principal: _Principal,
        run_id: SafePathId,
        rollout_id: _ItemId,
        org_id: ScopeQuery,
        project_id: ScopeQuery,
    ) -> JSONResponse:
        del rollout_id
        return await forward(request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id)

    @app.get("/api/v1/tracking/runs/{run_id}/completions/{completion_id}", tags=["tracking"])
    async def tracking_completion(
        request: Request,
        principal: _Principal,
        run_id: SafePathId,
        completion_id: _ItemId,
        org_id: ScopeQuery,
        project_id: ScopeQuery,
    ) -> JSONResponse:
        del completion_id
        return await forward(request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id)

    @app.get("/api/v1/tracking/runs/{run_id}/blobs/{sha256}", tags=["tracking"], response_model=None)
    async def tracking_blob(
        request: Request,
        principal: _Principal,
        run_id: SafePathId,
        sha256: _Sha256,
        org_id: ScopeQuery,
        project_id: ScopeQuery,
    ) -> Response:
        del sha256
        resp = await upstream(
            request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id, blob=True
        )
        if resp.status_code != 200:
            try:
                payload = json.loads(resp.content)
            except ValueError:
                payload = {"detail": "Tracker refused the blob request"}
            return JSONResponse(status_code=resp.status_code, content=payload)
        return Response(content=resp.content, media_type=resp.headers["content-type"], headers=dict(_BLOB_HEADERS))
