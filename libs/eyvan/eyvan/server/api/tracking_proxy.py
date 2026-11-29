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
from urllib.parse import unquote

import httpx
from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from eyvan.config import EyvanSettings
from eyvan.records import Permission, Principal
from eyvan.server.api.auth import authenticated_principal
from eyvan.server.local.daemon import LocalDaemonError
from eyvan.server.local.tracker import LocalTrackerError, read_tracker_record, read_tracker_token
from eyvan.server.service import ControlPlaneService
from eyvan.server.service.collaboration import CollaborationStore, can_view
from eyvan.server.service.errors import AuthorizationError
from eyvan.track._format import MEDIA_TYPES, validate_run_id
from eyvan.track._rich import MAX_BLOB_BYTES

#: Headers on every proxied blob: inert, never sniffed, sandboxed if opened directly.
_BLOB_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; sandbox",
    "Cache-Control": "private, no-store",
    "Content-Disposition": "inline",
}
_Sha256 = tp.Annotated[str, Path(pattern=r"^[0-9a-f]{64}$")]
_ItemId = tp.Annotated[str, Path(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,191}$")]

_UNCONFIGURED = "Run tracking is not configured; run `eyvan track up --local` or set EYVAN_TRACKER_URL."
_PRIVATE_RUN_DETAIL = "You do not have permission to view this run."
_RunId = tp.Annotated[str, Path(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")]
_ScopeId = tp.Annotated[str, Query(min_length=1, max_length=128, pattern=r"\S")]
_Principal = tp.Annotated[Principal, Depends(authenticated_principal)]

_CONTROL_PLANE_RUN_FILTERS = frozenset(
    {"org_id", "project_id", "owner", "visibility", "experiment_id", "group", "status"}
)
_MAX_FLATTEN_DEPTH = 16

_ACTIVE_WORKLOAD_STATES = frozenset(
    {"pending", "admitted", "leased", "dispatching", "running", "checkpointing", "cancelling"}
)
_NON_TERMINAL_RUN_STATUSES = frozenset({"", "unknown", "running"})
_WORKLOAD_TERMINAL_TO_RUN_STATUS: dict[str, str] = {
    "succeeded": "finished",
    "failed": "failed",
    "cancelled": "aborted",
}


def reconcile_run_status(tracker_status: tp.Any, workload_state: str | None) -> str | None:
    """Reconcile a non-terminal tracker status against the authoritative control-plane workload state.

    Long RL rollouts, XLA compilations, or checkpoint saves can pause metric logging past the
    tracker's 300s liveness window, causing an actively running workload's tracked run to report
    ``"unknown"``. Conversely, workloads killed or cancelled without flushing a terminal tracker
    ``finish`` record remain ``"unknown"`` (or briefly ``"running"``) after exit. Explicit
    terminal statuses written by the run itself are always preserved.
    """

    raw = tracker_status.strip().lower() if isinstance(tracker_status, str) else ""
    if raw not in _NON_TERMINAL_RUN_STATUSES:
        return tracker_status if isinstance(tracker_status, str) else None
    if not isinstance(workload_state, str) or not workload_state.strip():
        return tracker_status if isinstance(tracker_status, str) else None
    norm_wl = workload_state.strip().lower()
    if norm_wl in _ACTIVE_WORKLOAD_STATES:
        return "running"
    mapped_terminal = _WORKLOAD_TERMINAL_TO_RUN_STATUS.get(norm_wl)
    if mapped_terminal is not None:
        return mapped_terminal
    return tracker_status if isinstance(tracker_status, str) else None


class RunCompareRequest(BaseModel):
    """Request payload for ``POST /api/v1/tracking/compare``."""

    model_config = ConfigDict(extra="forbid")

    org_id: str = Field(min_length=1, max_length=128, pattern=r"\S")
    project_id: str = Field(min_length=1, max_length=128, pattern=r"\S")
    run_ids: list[str] = Field(min_length=1, max_length=12)
    keys: list[str] = Field(default_factory=list, max_length=32)
    x: str = Field(default="step", min_length=1, max_length=128)
    points: int = Field(default=300, ge=1, le=2000)


def sanitize_json_value(value: tp.Any) -> tp.Any:
    """Recursively replace non-finite floats (NaN / ±Inf) with ``None`` for strict JSON output."""

    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_json_value(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_json_value(item) for item in value]
    return value


def require_project_member(
    service: ControlPlaneService,
    principal: Principal,
    *,
    org_id: str,
    project_id: str,
) -> None:
    """Require ``READ``, ``SUBMIT``, ``MANAGE_PROJECT``, or ``MANAGE_FLEET`` access on ``(org_id, project_id)``."""

    if (
        service.authorizer.allows(principal, Permission.READ, org_id=org_id, project_id=project_id)
        or service.authorizer.allows(principal, Permission.SUBMIT, org_id=org_id, project_id=project_id)
        or service.authorizer.allows(principal, Permission.MANAGE_PROJECT, org_id=org_id, project_id=project_id)
        or service.authorizer.allows(principal, Permission.MANAGE_FLEET)
    ):
        return
    raise AuthorizationError(f"{principal.subject!r} lacks project access for {org_id}/{project_id}")


def require_project_writer(
    service: ControlPlaneService,
    principal: Principal,
    *,
    org_id: str,
    project_id: str,
) -> None:
    """Require ``SUBMIT``, ``MANAGE_PROJECT``, or ``MANAGE_FLEET`` permission to mutate project collaboration state."""

    if (
        service.authorizer.allows(principal, Permission.SUBMIT, org_id=org_id, project_id=project_id)
        or service.authorizer.allows(principal, Permission.MANAGE_PROJECT, org_id=org_id, project_id=project_id)
        or service.authorizer.allows(principal, Permission.MANAGE_FLEET)
    ):
        return
    raise AuthorizationError(f"{principal.subject!r} lacks write access for {org_id}/{project_id}")


def is_project_admin(
    service: ControlPlaneService,
    principal: Principal,
    *,
    org_id: str,
    project_id: str,
) -> bool:
    """Return whether ``principal`` holds fleet or project management authority."""

    return bool(
        service.authorizer.allows(principal, Permission.MANAGE_FLEET)
        or service.authorizer.allows(principal, Permission.MANAGE_PROJECT, org_id=org_id, project_id=project_id)
    )


def resolve_tracker_credentials(settings: EyvanSettings) -> tuple[str, str | None]:
    """Resolve the upstream tracker URL and bearer token, or raise HTTP 503."""

    url, token = settings.tracker_url, settings.tracker_token
    if url is None:
        try:
            record = read_tracker_record()
            if record is not None:
                url, token = record.url, read_tracker_token(record)
        except (OSError, ValueError, LocalDaemonError, LocalTrackerError):
            raise HTTPException(status_code=503, detail=_UNCONFIGURED) from None
    if url is None:
        raise HTTPException(status_code=503, detail=_UNCONFIGURED)
    return url, token


async def resolve_workload_metadata(
    service: ControlPlaneService,
    workload_ids: tp.Sequence[str],
    *,
    org_id: str,
    project_id: str,
) -> dict[str, tuple[str | None, str | None]]:
    """Resolve ``{workload_id: (created_by, state)}`` within ``(org_id, project_id)``."""

    unique_ids = list(dict.fromkeys(wid for wid in workload_ids if isinstance(wid, str) and wid))
    if not unique_ids:
        return {}
    resolved: dict[str, tuple[str | None, str | None]] = {}
    try:
        async with service.repository.transaction() as tx:
            for workload_id in unique_ids:
                record = await tx.get_workload(workload_id)
                if record is not None and record.org_id == org_id and record.project_id == project_id:
                    raw_state = getattr(record, "state", None)
                    state_str = str(raw_state.value if hasattr(raw_state, "value") else raw_state) if raw_state else None
                    resolved[workload_id] = (record.created_by or None, state_str)
    except Exception:
        return resolved
    return resolved


async def resolve_workload_owners(
    service: ControlPlaneService,
    workload_ids: tp.Sequence[str],
    *,
    org_id: str,
    project_id: str,
) -> dict[str, str]:
    """Resolve ``{workload_id: created_by}`` for runs missing an explicit owner."""

    meta = await resolve_workload_metadata(service, workload_ids, org_id=org_id, project_id=project_id)
    return {wid: owner for wid, (owner, _state) in meta.items() if owner}


async def resolve_run_workload_info(
    service: ControlPlaneService,
    *,
    org_id: str,
    project_id: str,
    run_id: str,
    workload_id: str | None = None,
) -> tuple[str | None, str | None]:
    """Resolve ``(created_by, state)`` matching either ``workload_id`` or ``run_id``."""

    candidates: list[str] = []
    if isinstance(workload_id, str) and workload_id:
        candidates.append(workload_id)
    if run_id and run_id not in candidates:
        candidates.append(run_id)
    meta = await resolve_workload_metadata(service, candidates, org_id=org_id, project_id=project_id)
    if isinstance(workload_id, str) and workload_id in meta:
        return meta[workload_id]
    return meta.get(run_id, (None, None))


async def resolve_run_workload_owner(
    service: ControlPlaneService,
    *,
    org_id: str,
    project_id: str,
    run_id: str,
    workload_id: str | None = None,
) -> str | None:
    """Resolve workload ``created_by`` matching either ``workload_id`` or ``run_id``."""

    owner, _state = await resolve_run_workload_info(
        service,
        org_id=org_id,
        project_id=project_id,
        run_id=run_id,
        workload_id=workload_id,
    )
    return owner


def run_matches_experiment(run: tp.Mapping[str, tp.Any], exp: tp.Mapping[str, tp.Any]) -> bool:
    """Return whether ``run`` belongs to ``exp`` via explicit link, launch label, group, or tags."""

    if run.get("experiment_id") == exp["id"]:
        return True
    if exp.get("group_filter") and run.get("group") == exp["group_filter"]:
        return True
    tag_filter = exp.get("tag_filter") or []
    if tag_filter:
        run_tags = set(run.get("tags") or [])
        if set(tag_filter) <= run_tags:
            return True
    raw_exp = run.get("experiment")
    if isinstance(raw_exp, str) and raw_exp.strip():
        label = raw_exp.strip()
        if label == exp["id"] or label == exp["name"]:
            return True
    return False


async def _visible_experiments_for_principal(
    store: CollaborationStore | None,
    *,
    org_id: str,
    project_id: str,
    principal: Principal,
    is_admin: bool,
) -> list[dict[str, tp.Any]]:
    """Return experiments in ``(org_id, project_id)`` that ``principal`` is authorized to view."""

    if store is None:
        return []
    experiments = await asyncio.to_thread(store.list_experiments, org_id, project_id)
    return [
        exp
        for exp in experiments
        if can_view(
            principal.subject,
            owner=exp["owner"],
            visibility=exp["visibility"],
            shared_with=exp["shared_with"],
            is_admin=is_admin,
        )
    ]


def _resolve_experiment_id_for_run(
    run: tp.Mapping[str, tp.Any],
    visible_experiments: tp.Sequence[tp.Mapping[str, tp.Any]],
) -> str | None:
    """Resolve a run's launch-time ``experiment`` label (ID or name) against visible experiments."""

    raw_exp = run.get("experiment")
    if not isinstance(raw_exp, str) or not raw_exp.strip():
        return None
    label = raw_exp.strip()
    for exp in visible_experiments:
        if exp.get("id") == label:
            return str(exp["id"])
    for exp in visible_experiments:
        if exp.get("name") == label:
            return str(exp["id"])
    return None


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

    merged = dict(run)
    overlay_owner = overlay.get("owner") if overlay is not None else None
    merged_owner = overlay_owner or merged.get("owner") or workload_owner or None
    merged_visibility = overlay["visibility"] if overlay is not None else (merged.get("visibility") or "team")
    merged_shared = list(overlay["shared_with"]) if overlay is not None else list(merged.get("shared_with") or [])
    explicit_experiment_id = overlay.get("experiment_id") if overlay is not None else merged.get("experiment_id")
    merged_experiment_id = explicit_experiment_id or resolved_experiment_id
    merged_pinned = bool(overlay["pinned"]) if overlay is not None else bool(merged.get("pinned", False))
    reconciled_status = reconcile_run_status(merged.get("status"), workload_state)

    merged["owner"] = merged_owner
    merged["visibility"] = merged_visibility
    merged["shared_with"] = merged_shared
    merged["experiment_id"] = merged_experiment_id
    merged["pinned"] = merged_pinned
    merged["notes_count"] = notes_count
    if reconciled_status is not None:
        merged["status"] = reconciled_status
    return merged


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
) -> tuple[dict[str, dict[str, tp.Any]], list[dict[str, tp.Any]]]:
    """Enrich every run and return ``(all_enriched_by_run_id, visible_filtered_runs)``."""

    overlays = await asyncio.to_thread(store.list_run_overlays, org_id, project_id) if store is not None else {}
    note_counts = (
        await asyncio.to_thread(store.count_notes_by_target, org_id, project_id, "run") if store is not None else {}
    )
    lookup_workloads: list[str] = []
    needs_experiment_lookup = experiment_id is not None
    for item in runs:
        if not isinstance(item, dict):
            continue
        rid = item.get("run_id")
        overlay = overlays.get(rid) if isinstance(rid, str) else None
        if not needs_experiment_lookup and not (overlay and overlay.get("experiment_id")) and item.get("experiment"):
            needs_experiment_lookup = True
        has_owner = bool((overlay and overlay.get("owner")) or item.get("owner"))
        raw_status = item.get("status")
        needs_status_reconcile = (
            not isinstance(raw_status, str) or raw_status.strip().lower() in _NON_TERMINAL_RUN_STATUSES
        )
        if not has_owner or needs_status_reconcile:
            wid = item.get("workload_id")
            if isinstance(wid, str) and wid:
                lookup_workloads.append(wid)
            if isinstance(rid, str) and rid:
                lookup_workloads.append(rid)
    workload_meta = await resolve_workload_metadata(service, lookup_workloads, org_id=org_id, project_id=project_id)
    admin = is_project_admin(service, principal, org_id=org_id, project_id=project_id)
    visible_experiments = (
        await _visible_experiments_for_principal(
            store, org_id=org_id, project_id=project_id, principal=principal, is_admin=admin
        )
        if needs_experiment_lookup
        else []
    )
    visible_experiments_by_id = {exp["id"]: exp for exp in visible_experiments}
    target_experiment = visible_experiments_by_id.get(experiment_id) if experiment_id is not None else None
    norm_status_filter = status.strip().lower() if isinstance(status, str) and status.strip() else None

    all_enriched: dict[str, dict[str, tp.Any]] = {}
    visible: list[dict[str, tp.Any]] = []
    for item in runs:
        if not isinstance(item, dict):
            continue
        rid = item.get("run_id")
        overlay = overlays.get(rid) if isinstance(rid, str) else None
        wid = item.get("workload_id")
        wl_info = (workload_meta.get(wid) if isinstance(wid, str) else None) or (
            workload_meta.get(rid) if isinstance(rid, str) else None
        )
        wl_owner = wl_info[0] if wl_info is not None else None
        wl_state = wl_info[1] if wl_info is not None else None
        resolved_exp_id = (
            _resolve_experiment_id_for_run(item, visible_experiments)
            if not (overlay and overlay.get("experiment_id"))
            else None
        )
        enriched = enrich_run_record(
            item,
            overlay,
            workload_owner=wl_owner,
            workload_state=wl_state,
            notes_count=note_counts.get(rid, 0) if isinstance(rid, str) else 0,
            resolved_experiment_id=resolved_exp_id,
        )
        if isinstance(rid, str):
            all_enriched[rid] = enriched
        if not can_view(
            principal.subject,
            owner=enriched["owner"],
            visibility=enriched["visibility"],
            shared_with=enriched["shared_with"],
            is_admin=admin,
        ):
            continue
        if owner is not None and enriched.get("owner") != owner:
            continue
        if visibility is not None and enriched.get("visibility") != visibility:
            continue
        if experiment_id is not None:
            matched_exp = enriched.get("experiment_id") == experiment_id or (
                target_experiment is not None and run_matches_experiment(enriched, target_experiment)
            )
            if not matched_exp:
                continue
        if group is not None and enriched.get("group") != group:
            continue
        if norm_status_filter is not None:
            run_status = enriched.get("status")
            if not isinstance(run_status, str) or run_status.strip().lower() != norm_status_filter:
                continue
        visible.append(enriched)
    return all_enriched, visible


async def enrich_and_filter_runs(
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
) -> list[dict[str, tp.Any]]:
    """Merge runs with overlays, workload owners/state, and note counts, then apply RBAC and filters."""

    _, visible = await enrich_runs_snapshot(
        runs,
        service=service,
        store=store,
        principal=principal,
        org_id=org_id,
        project_id=project_id,
        owner=owner,
        visibility=visibility,
        experiment_id=experiment_id,
        group=group,
        status=status,
    )
    return visible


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
        url, token = resolve_tracker_credentials(settings)
    except HTTPException as exc:
        if exc.status_code == 503 and allow_unconfigured:
            return None, None
        raise
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    target = f"{url.rstrip('/')}/api/v1/tracking/runs/{run_id}"
    params = [("org_id", org_id), ("project_id", project_id)]
    try:
        if client is not None:
            response = await client.get(target, params=params, headers=headers)
        else:
            selected_transport = getattr(app.state, "tracking_transport", transport)
            async with httpx.AsyncClient(
                transport=selected_transport, timeout=30.0, trust_env=False, follow_redirects=False
            ) as owned_client:
                response = await owned_client.get(target, params=params, headers=headers)
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=502,
            detail="Run tracker timed out before responding; check `eyvan track status` or retry shortly.",
        ) from None
    except httpx.HTTPError:
        raise HTTPException(
            status_code=502,
            detail="Run tracker is unreachable; check `eyvan track status` or restart with `eyvan track up --local`.",
        ) from None
    if response.status_code == 404:
        return 404, None
    if response.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail="Run tracker returned an error while verifying run visibility.",
        )
    content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if allow_non_json_media_mock and content_type in MEDIA_TYPES:
        return 200, None
    try:
        payload = response.json()
    except ValueError:
        raise HTTPException(
            status_code=502,
            detail="Run tracker returned an invalid JSON response; check `eyvan track status` or its logs.",
        ) from None
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=502,
            detail="Run tracker returned an unexpected response while verifying run visibility.",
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
    detail: str = _PRIVATE_RUN_DETAIL,
) -> dict[str, tp.Any] | None:
    """Enforce run visibility across collaboration overlays, tracker metadata, and workload ownership.

    Checks durable collaboration overlays first (pre-network fast reject). When no overlay
    exists and the caller is not a project/fleet admin, verifies tracker-declared
    ``owner``/``visibility``/``workload_id`` via response headers or ``GET /runs/{run_id}``
    plus workload ``created_by`` resolution on both ``run_id`` and ``workload_id``.
    """

    admin = is_project_admin(service, principal, org_id=org_id, project_id=project_id)
    if not overlay_loaded and store is not None:
        overlay = await asyncio.to_thread(store.get_run_overlay, org_id, project_id, run_id)
    if overlay is not None:
        if not can_view(
            principal.subject,
            owner=overlay["owner"],
            visibility=overlay["visibility"],
            shared_with=overlay["shared_with"],
            is_admin=admin,
        ):
            raise HTTPException(status_code=403, detail=detail)
        return overlay
    if admin:
        return None

    owner: str | None = None
    visibility = "team"
    shared_with: tp.Sequence[str] = ()
    workload_id: str | None = None

    if tracker_run is not None:
        if "run_id" not in tracker_run:
            return None
        raw_owner = tracker_run.get("owner")
        owner = raw_owner if isinstance(raw_owner, str) and raw_owner else None
        raw_vis = tracker_run.get("visibility")
        visibility = raw_vis.strip().lower() if isinstance(raw_vis, str) and raw_vis.strip() else "team"
        raw_shared = tracker_run.get("shared_with")
        shared_with = list(raw_shared) if isinstance(raw_shared, list) else ()
        raw_wid = tracker_run.get("workload_id")
        workload_id = raw_wid if isinstance(raw_wid, str) and raw_wid else None
    elif tracker_headers is not None and tracker_headers.get("X-Eyvan-Run-Visibility") is not None:
        raw_vis = tracker_headers.get("X-Eyvan-Run-Visibility") or ""
        visibility = raw_vis.strip().lower() or "team"
        raw_owner = unquote(tracker_headers.get("X-Eyvan-Run-Owner") or "")
        owner = raw_owner or None
        raw_wid = unquote(tracker_headers.get("X-Eyvan-Workload-Id") or "")
        workload_id = raw_wid or None
    else:
        status_code, meta = await fetch_tracker_run_metadata(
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
        if status_code is None:
            return None
        if status_code == 404:
            if allow_missing_tracker_run:
                return None
            raise HTTPException(status_code=403, detail=detail)
        if meta is None or "run_id" not in meta:
            return None
        raw_owner = meta.get("owner")
        owner = raw_owner if isinstance(raw_owner, str) and raw_owner else None
        raw_vis = meta.get("visibility")
        visibility = raw_vis.strip().lower() if isinstance(raw_vis, str) and raw_vis.strip() else "team"
        raw_shared = meta.get("shared_with")
        shared_with = list(raw_shared) if isinstance(raw_shared, list) else ()
        raw_wid = meta.get("workload_id")
        workload_id = raw_wid if isinstance(raw_wid, str) and raw_wid else None

    if not owner:
        owner = await resolve_run_workload_owner(
            service,
            org_id=org_id,
            project_id=project_id,
            run_id=run_id,
            workload_id=workload_id,
        )

    if not can_view(
        principal.subject,
        owner=owner,
        visibility=visibility,
        shared_with=shared_with,
        is_admin=False,
    ):
        raise HTTPException(status_code=403, detail=detail)
    return None


def _shared_tracking_client(app: FastAPI) -> httpx.AsyncClient:
    """Return a lazily initialized pooled HTTP client for loopback/upstream tracker calls."""

    existing = getattr(app.state, "tracking_http_client", None)
    if isinstance(existing, httpx.AsyncClient) and not existing.is_closed:
        return existing
    pooled = httpx.AsyncClient(
        timeout=30.0,
        trust_env=False,
        follow_redirects=False,
        limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
    )
    app.state.tracking_http_client = pooled
    return pooled


async def tracker_get_json(
    app: FastAPI,
    settings: EyvanSettings,
    path: str,
    params: tp.Sequence[tuple[str, str | int]],
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[int, tp.Any]:
    """Issue a GET request to the configured tracker and return ``(status_code, json_payload)``."""

    url, token = resolve_tracker_credentials(settings)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    target = f"{url.rstrip('/')}{path}"
    try:
        if client is not None:
            response = await client.get(target, params=list(params), headers=headers)
        else:
            selected_transport = getattr(app.state, "tracking_transport", transport)
            if selected_transport is None:
                response = await _shared_tracking_client(app).get(target, params=list(params), headers=headers)
            else:
                async with httpx.AsyncClient(
                    transport=selected_transport, timeout=30.0, trust_env=False, follow_redirects=False
                ) as owned_client:
                    response = await owned_client.get(target, params=list(params), headers=headers)
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=502,
            detail="Run tracker timed out before responding; check `eyvan track status` or retry shortly.",
        ) from None
    except httpx.HTTPError:
        raise HTTPException(
            status_code=502,
            detail="Run tracker is unreachable; check `eyvan track status` or restart with `eyvan track up --local`.",
        ) from None
    try:
        payload = response.json()
    except ValueError:
        raise HTTPException(
            status_code=502,
            detail="Run tracker returned an invalid JSON response; check `eyvan track status` or its logs.",
        ) from None
    return response.status_code, payload


def _flatten_config(config: tp.Any, prefix: str = "", depth: int = 0) -> dict[str, tp.Any]:
    """Flatten nested config mappings into dot-separated keys."""

    if not isinstance(config, dict) or depth >= _MAX_FLATTEN_DEPTH:
        return {}
    out: dict[str, tp.Any] = {}
    for key, value in config.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict) and value and depth + 1 < _MAX_FLATTEN_DEPTH:
            out.update(_flatten_config(value, prefix=full_key, depth=depth + 1))
        else:
            out[full_key] = value
    return out


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _run_keys_list(run: dict[str, tp.Any]) -> list[str]:
    raw_keys = run.get("keys")
    if isinstance(raw_keys, list) and all(isinstance(k, str) for k in raw_keys):
        return list(raw_keys)
    latest = run.get("latest_metrics")
    if isinstance(latest, dict):
        return sorted(str(k) for k in latest)
    return []


def register_tracking_routes(
    app: FastAPI,
    *,
    settings: EyvanSettings,
    service: ControlPlaneService,
    collaboration_store: CollaborationStore | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """Register the tracker proxy and multi-run compare endpoint.

    ``app.state.tracking_transport`` can supply an HTTP transport for isolated
    tests after the main application factory has run. Neither seam changes
    authentication or scope/visibility authorization. Upstream redirects are
    never followed with the bearer token.
    """

    def _store(request: Request) -> CollaborationStore | None:
        return collaboration_store or getattr(request.app.state, "collaboration_store", None)

    async def _enforce_overlay_access(
        request: Request,
        *,
        principal: Principal,
        org_id: str,
        project_id: str,
        run_id: str,
    ) -> dict[str, tp.Any] | None:
        store = _store(request)
        if store is None:
            return None
        overlay = await asyncio.to_thread(store.get_run_overlay, org_id, project_id, run_id)
        if overlay is not None:
            admin = is_project_admin(service, principal, org_id=org_id, project_id=project_id)
            if not can_view(
                principal.subject,
                owner=overlay["owner"],
                visibility=overlay["visibility"],
                shared_with=overlay["shared_with"],
                is_admin=admin,
            ):
                raise HTTPException(status_code=403, detail=_PRIVATE_RUN_DETAIL)
        return overlay

    async def upstream(
        request: Request,
        *,
        principal: Principal,
        org_id: str | None = None,
        project_id: str | None = None,
        run_id: str | None = None,
        blob: bool = False,
        skip_post_auth: bool = False,
        strip_params: frozenset[str] = frozenset({"org_id", "project_id"}),
        extra_params: tp.Sequence[tuple[str, str | int]] = (),
    ) -> httpx.Response:
        norm_org = org_id.strip() if org_id is not None else None
        norm_project = project_id.strip() if project_id is not None else None
        overlay: dict[str, tp.Any] | None = None
        admin = False
        if norm_org is not None and norm_project is not None:
            require_project_member(service, principal, org_id=norm_org, project_id=norm_project)
            admin = is_project_admin(service, principal, org_id=norm_org, project_id=norm_project)
            if run_id is not None:
                overlay = await _enforce_overlay_access(
                    request, principal=principal, org_id=norm_org, project_id=norm_project, run_id=run_id
                )
        url, token = resolve_tracker_credentials(settings)
        # Keep repeated metric keys, but bind the forwarded scope to exactly the
        # values we authorized, regardless of duplicate org/project parameters.
        params: list[tuple[str, str | int]] = [
            (key, value) for key, value in request.query_params.multi_items() if key not in strip_params
        ]
        if norm_org is not None and norm_project is not None:
            params.extend((("org_id", norm_org), ("project_id", norm_project)))
        if extra_params:
            params.extend(extra_params)
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        selected_transport = getattr(request.app.state, "tracking_transport", transport)
        store = _store(request)
        needs_post_auth = (
            not skip_post_auth
            and run_id is not None
            and norm_org is not None
            and norm_project is not None
            and overlay is None
            and not admin
        )
        try:
            if selected_transport is None:
                client = _shared_tracking_client(request.app)
                owns_client = False
            else:
                client = httpx.AsyncClient(
                    transport=selected_transport, timeout=30.0, trust_env=False, follow_redirects=False
                )
                owns_client = True
            try:
                target = f"{url.rstrip('/')}{request.url.path}"
                if not blob:
                    response = await client.get(target, params=params, headers=headers)
                    if needs_post_auth and response.status_code == 200:
                        assert norm_org is not None and norm_project is not None and run_id is not None
                        await authorize_run_access(
                            app=app,
                            settings=settings,
                            service=service,
                            store=store,
                            principal=principal,
                            org_id=norm_org,
                            project_id=norm_project,
                            run_id=run_id,
                            overlay=None,
                            overlay_loaded=True,
                            tracker_headers=response.headers,
                            transport=selected_transport,
                            client=client,
                        )
                    return response

                had_access_headers = False
                async with client.stream("GET", target, params=params, headers=headers) as response:
                    if (
                        needs_post_auth
                        and response.status_code == 200
                        and response.headers.get("X-Eyvan-Run-Visibility") is not None
                    ):
                        assert norm_org is not None and norm_project is not None and run_id is not None
                        had_access_headers = True
                        await authorize_run_access(
                            app=app,
                            settings=settings,
                            service=service,
                            store=store,
                            principal=principal,
                            org_id=norm_org,
                            project_id=norm_project,
                            run_id=run_id,
                            overlay=None,
                            overlay_loaded=True,
                            tracker_headers=response.headers,
                            transport=selected_transport,
                            client=client,
                        )
                    try:
                        content_length = int(response.headers.get("content-length", ""))
                    except ValueError:
                        content_length = None
                    if content_length is not None and content_length > MAX_BLOB_BYTES:
                        raise HTTPException(status_code=502, detail="Tracker returned an oversized blob.")
                    content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                    if response.status_code == 200 and content_type not in MEDIA_TYPES:
                        raise HTTPException(
                            status_code=502, detail="Tracker returned a media type the plane will not serve."
                        )
                    content = bytearray()
                    async for chunk in response.aiter_bytes():
                        if len(content) + len(chunk) > MAX_BLOB_BYTES:
                            raise HTTPException(status_code=502, detail="Tracker returned an oversized blob.")
                        content.extend(chunk)
                    blob_response = httpx.Response(
                        response.status_code, content=bytes(content), headers={"Content-Type": content_type}
                    )
                if needs_post_auth and blob_response.status_code == 200 and not had_access_headers:
                    assert norm_org is not None and norm_project is not None and run_id is not None
                    await authorize_run_access(
                        app=app,
                        settings=settings,
                        service=service,
                        store=store,
                        principal=principal,
                        org_id=norm_org,
                        project_id=norm_project,
                        run_id=run_id,
                        overlay=None,
                        overlay_loaded=True,
                        transport=selected_transport,
                        client=client,
                        allow_non_json_media_mock=True,
                    )
                return blob_response
            finally:
                if owns_client:
                    await client.aclose()
        except httpx.TimeoutException:
            raise HTTPException(
                status_code=502,
                detail="Run tracker timed out before responding; check `eyvan track status` or retry shortly.",
            ) from None
        except httpx.HTTPError:
            raise HTTPException(
                status_code=502,
                detail=(
                    "Run tracker is unreachable; check `eyvan track status` or restart with `eyvan track up --local`."
                ),
            ) from None

    async def forward(
        request: Request,
        *,
        principal: Principal,
        org_id: str | None = None,
        project_id: str | None = None,
        run_id: str | None = None,
    ) -> JSONResponse:
        response = await upstream(request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id)
        try:
            payload = response.json()
        except ValueError:
            raise HTTPException(
                status_code=502,
                detail="Run tracker returned an invalid JSON response; check `eyvan track status` or its logs.",
            ) from None
        return JSONResponse(status_code=response.status_code, content=payload)

    async def forward_blob(
        request: Request, *, principal: Principal, org_id: str, project_id: str, run_id: str
    ) -> Response:
        response = await upstream(
            request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id, blob=True
        )
        if response.status_code != 200:
            try:
                payload = response.json()
            except ValueError:
                payload = {"detail": "Tracker refused the blob request"}
            return JSONResponse(status_code=response.status_code, content=payload)
        return Response(
            content=response.content, media_type=response.headers["content-type"], headers=dict(_BLOB_HEADERS)
        )

    @app.get("/api/v1/tracking/health", tags=["tracking"])
    async def tracking_health(request: Request, principal: _Principal) -> JSONResponse:
        """Read tracker readiness without granting access to any run's data."""

        return await forward(request, principal=principal)

    @app.get("/api/v1/tracking/runs", tags=["tracking"])
    async def tracking_runs(
        request: Request,
        principal: _Principal,
        org_id: _ScopeId,
        project_id: _ScopeId,
        owner: str | None = Query(default=None, max_length=128),
        visibility: str | None = Query(default=None, max_length=32),
        experiment_id: str | None = Query(default=None, max_length=128),
        group: str | None = Query(default=None, max_length=256),
        status: str | None = Query(default=None, max_length=32),
        limit: int | None = Query(default=None, ge=1, le=1000),
    ) -> JSONResponse:
        """List runs visible to a project member, enriched with collaboration metadata."""

        norm_org = org_id.strip()
        norm_project = project_id.strip()
        require_project_member(service, principal, org_id=norm_org, project_id=norm_project)
        admin = is_project_admin(service, principal, org_id=norm_org, project_id=norm_project)
        has_post_filter = any(v is not None for v in (owner, visibility, experiment_id, group, status)) or not admin
        requested_limit = limit if limit is not None else 200
        strip = _CONTROL_PLANE_RUN_FILTERS | ({"limit"} if has_post_filter else set())
        overfetch_limit = min(max(requested_limit * 4, 200), 1000)
        extra: list[tuple[str, str | int]] = [("limit", overfetch_limit)] if has_post_filter else []
        response = await upstream(
            request,
            principal=principal,
            org_id=norm_org,
            project_id=norm_project,
            strip_params=strip,
            extra_params=extra,
        )
        try:
            payload = response.json()
        except ValueError:
            raise HTTPException(
                status_code=502,
                detail="Run tracker returned an invalid JSON response; check `eyvan track status` or its logs.",
            ) from None
        if response.status_code == 200 and isinstance(payload, dict) and isinstance(payload.get("runs"), list):
            filtered = await enrich_and_filter_runs(
                payload["runs"],
                service=service,
                store=_store(request),
                principal=principal,
                org_id=norm_org,
                project_id=norm_project,
                owner=owner,
                visibility=visibility,
                experiment_id=experiment_id,
                group=group,
                status=status,
            )
            if has_post_filter:
                filtered = filtered[:requested_limit]
            return JSONResponse(status_code=200, content={**payload, "runs": filtered})
        return JSONResponse(status_code=response.status_code, content=payload)

    @app.post("/api/v1/tracking/compare", tags=["tracking"])
    async def tracking_compare(
        request: Request,
        body: RunCompareRequest,
        principal: _Principal,
    ) -> JSONResponse:
        """Compare multiple visible runs: aligned metric series, summary stats, and hyperparameter diff."""

        norm_org = body.org_id.strip()
        norm_project = body.project_id.strip()
        require_project_member(service, principal, org_id=norm_org, project_id=norm_project)
        deduped_ids: list[str] = []
        seen_ids: set[str] = set()
        for raw_id in body.run_ids:
            try:
                valid = validate_run_id(raw_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from None
            if valid not in seen_ids:
                seen_ids.add(valid)
                deduped_ids.append(valid)

        store = _store(request)
        admin = is_project_admin(service, principal, org_id=norm_org, project_id=norm_project)
        all_overlays = (
            await asyncio.to_thread(store.list_run_overlays, norm_org, norm_project) if store is not None else {}
        )
        overlays: dict[str, dict[str, tp.Any] | None] = {}
        for rid in deduped_ids:
            overlay = all_overlays.get(rid)
            overlays[rid] = overlay
            if overlay is not None and not can_view(
                principal.subject,
                owner=overlay["owner"],
                visibility=overlay["visibility"],
                shared_with=overlay["shared_with"],
                is_admin=admin,
            ):
                raise HTTPException(status_code=403, detail=_PRIVATE_RUN_DETAIL)

        resolve_tracker_credentials(settings)
        selected_transport = getattr(request.app.state, "tracking_transport", transport)
        scope_params: list[tuple[str, str | int]] = [("org_id", norm_org), ("project_id", norm_project)]
        warnings: list[str] = []

        async with httpx.AsyncClient(
            transport=selected_transport, timeout=30.0, trust_env=False, follow_redirects=False
        ) as client:
            detail_responses = await asyncio.gather(
                *(
                    tracker_get_json(
                        app,
                        settings,
                        f"/api/v1/tracking/runs/{rid}",
                        scope_params,
                        client=client,
                    )
                    for rid in deduped_ids
                )
            )

            raw_runs: list[dict[str, tp.Any]] = []
            missing_workloads: list[str] = []
            for rid, (status_code, payload) in zip(deduped_ids, detail_responses, strict=True):
                if status_code == 404:
                    raise HTTPException(status_code=404, detail=f"Tracking run {rid!r} not found")
                if status_code != 200 or not isinstance(payload, dict):
                    detail = payload.get("detail") if isinstance(payload, dict) else "Tracker returned an error"
                    raise HTTPException(status_code=status_code if 400 <= status_code < 600 else 502, detail=detail)
                raw_runs.append(payload)
                overlay = overlays.get(rid)
                has_owner = bool((overlay and overlay.get("owner")) or payload.get("owner"))
                raw_status = payload.get("status")
                needs_status_reconcile = (
                    not isinstance(raw_status, str) or raw_status.strip().lower() in _NON_TERMINAL_RUN_STATUSES
                )
                if not has_owner or needs_status_reconcile:
                    wid = payload.get("workload_id")
                    if isinstance(wid, str) and wid:
                        missing_workloads.append(wid)
                    missing_workloads.append(rid)

            workload_meta = await resolve_workload_metadata(
                service, missing_workloads, org_id=norm_org, project_id=norm_project
            )
            note_counts = (
                await asyncio.to_thread(store.count_notes_by_target, norm_org, norm_project, "run")
                if store is not None
                else {}
            )
            needs_exp_lookup = any(
                not (overlays.get(rid) and overlays[rid].get("experiment_id")) and raw_run.get("experiment")  # type: ignore[union-attr]
                for rid, raw_run in zip(deduped_ids, raw_runs, strict=True)
            )
            visible_experiments = (
                await _visible_experiments_for_principal(
                    store, org_id=norm_org, project_id=norm_project, principal=principal, is_admin=admin
                )
                if needs_exp_lookup
                else []
            )

            enriched_runs: list[dict[str, tp.Any]] = []
            for rid, raw_run in zip(deduped_ids, raw_runs, strict=True):
                wid = raw_run.get("workload_id")
                wl_info = (workload_meta.get(wid) if isinstance(wid, str) else None) or workload_meta.get(rid)
                wl_owner = wl_info[0] if wl_info is not None else None
                wl_state = wl_info[1] if wl_info is not None else None
                overlay = overlays.get(rid)
                resolved_exp_id = (
                    _resolve_experiment_id_for_run(raw_run, visible_experiments)
                    if not (overlay and overlay.get("experiment_id"))
                    else None
                )
                enriched = enrich_run_record(
                    raw_run,
                    overlay,
                    workload_owner=wl_owner,
                    workload_state=wl_state,
                    notes_count=note_counts.get(rid, 0),
                    resolved_experiment_id=resolved_exp_id,
                )
                if not can_view(
                    principal.subject,
                    owner=enriched["owner"],
                    visibility=enriched["visibility"],
                    shared_with=enriched["shared_with"],
                    is_admin=admin,
                ):
                    raise HTTPException(status_code=403, detail=_PRIVATE_RUN_DETAIL)
                enriched_runs.append(enriched)

            key_sets = [set(_run_keys_list(run)) for run in enriched_runs]
            all_keys = sorted(set().union(*key_sets)) if key_sets else []
            common_keys = sorted(set.intersection(*key_sets)) if key_sets else []
            if body.keys:
                selected_keys = list(dict.fromkeys(k for k in body.keys if isinstance(k, str) and k))[:32]
            else:
                selected_keys = common_keys[:12] if common_keys else all_keys[:12]

            series_by_key: dict[str, dict[str, dict[str, list[tp.Any]]]] = {k: {} for k in selected_keys}
            if selected_keys:

                async def _fetch_run_series(
                    rid: str, run_keys: set[str]
                ) -> tuple[str, list[tp.Any], str | None, bool, bool]:
                    keys_for_run = [k for k in selected_keys if not run_keys or k in run_keys]
                    if not keys_for_run:
                        return rid, [], None, False, False
                    params: list[tuple[str, str | int]] = [
                        ("org_id", norm_org),
                        ("project_id", norm_project),
                        ("x", body.x),
                        ("points", body.points),
                        *(("key", k) for k in keys_for_run),
                    ]
                    try:
                        code, data = await tracker_get_json(
                            app,
                            settings,
                            f"/api/v1/tracking/runs/{rid}/series",
                            params,
                            client=client,
                        )
                    except HTTPException as exc:
                        return rid, [], f"Series fetch failed for run {rid!r}: {exc.detail}", True, True
                    if code == 200 and isinstance(data, dict) and isinstance(data.get("series"), list):
                        return rid, data["series"], None, True, False
                    err_detail = (
                        data.get("detail")
                        if isinstance(data, dict) and isinstance(data.get("detail"), str)
                        else f"HTTP {code}"
                    )
                    return rid, [], f"Series fetch failed for run {rid!r}: {err_detail}", True, True

                series_results = await asyncio.gather(
                    *(_fetch_run_series(rid, run_keys) for rid, run_keys in zip(deduped_ids, key_sets, strict=True))
                )
                attempted_runs = 0
                failed_runs = 0
                for rid, series_list, warn, attempted, failed in series_results:
                    if attempted:
                        attempted_runs += 1
                    if failed:
                        failed_runs += 1
                    if warn is not None:
                        warnings.append(warn)
                    for item in series_list:
                        if not isinstance(item, dict) or not isinstance(item.get("key"), str):
                            continue
                        key = item["key"]
                        xs: list[tp.Any] = []
                        ys: list[tp.Any] = []
                        mins: list[tp.Any] = []
                        maxs: list[tp.Any] = []
                        for point in item.get("points") or []:
                            if not isinstance(point, list) or len(point) < 2:
                                continue
                            xs.append(point[0])
                            ys.append(point[1])
                            mins.append(point[2] if len(point) >= 3 else point[1])
                            maxs.append(point[3] if len(point) >= 4 else point[1])
                        series_by_key.setdefault(key, {})[rid] = {
                            "x": xs,
                            "y": ys,
                            "min": mins,
                            "max": maxs,
                        }
                if attempted_runs > 0 and failed_runs == attempted_runs:
                    raise HTTPException(
                        status_code=502,
                        detail="Run tracker failed to return series for all requested runs.",
                    )

        # Config diff table (flattened dot-separated keys, differing keys first).
        flat_configs = {
            rid: sanitize_json_value(_flatten_config(run.get("config")))
            for rid, run in zip(deduped_ids, enriched_runs, strict=True)
        }
        all_config_keys = sorted({key for flat in flat_configs.values() for key in flat})
        config_diff: list[dict[str, tp.Any]] = []
        for cfg_key in all_config_keys:
            values = {rid: flat_configs[rid].get(cfg_key) for rid in deduped_ids}
            signatures = {
                (cfg_key in flat_configs[rid], json.dumps(flat_configs[rid].get(cfg_key), sort_keys=True, default=str))
                for rid in deduped_ids
            }
            config_diff.append({"key": cfg_key, "values": values, "differs": len(signatures) > 1})
        config_diff.sort(key=lambda entry: (not entry["differs"], entry["key"]))

        # Metric summary table across selected keys.
        summary_keys = selected_keys if selected_keys else all_keys[:12]
        metric_summary: list[dict[str, tp.Any]] = []
        for key in summary_keys:
            per_run: dict[str, dict[str, tp.Any]] = {}
            for rid, run in zip(deduped_ids, enriched_runs, strict=True):
                series = series_by_key.get(key, {}).get(rid)
                finite_y: list[float] = []
                finite_min: list[float] = []
                finite_max: list[float] = []
                last_x: tp.Any = None
                if series:
                    xs = series["x"]
                    ys = series["y"]
                    mins = series["min"]
                    maxs = series["max"]
                    for idx, raw_y in enumerate(ys):
                        val_y = _finite_number(raw_y)
                        val_mn = _finite_number(mins[idx]) if idx < len(mins) else val_y
                        val_mx = _finite_number(maxs[idx]) if idx < len(maxs) else val_y
                        if val_y is not None:
                            finite_y.append(val_y)
                            last_x = xs[idx] if idx < len(xs) else last_x
                        if val_mn is not None:
                            finite_min.append(val_mn)
                        if val_mx is not None:
                            finite_max.append(val_mx)
                if finite_y:
                    per_run[rid] = {
                        "latest": finite_y[-1],
                        "min": min(finite_min) if finite_min else min(finite_y),
                        "max": max(finite_max) if finite_max else max(finite_y),
                        "last_step": last_x if body.x == "step" else run.get("last_step"),
                    }
                else:
                    fallback = None
                    latest_map = run.get("latest_metrics")
                    if isinstance(latest_map, dict):
                        fallback = _finite_number(latest_map.get(key))
                    if fallback is None and isinstance(run.get("summary"), dict):
                        fallback = _finite_number(run["summary"].get(key))
                    if fallback is not None:
                        per_run[rid] = {
                            "latest": fallback,
                            "min": fallback,
                            "max": fallback,
                            "last_step": run.get("last_step"),
                        }
                    else:
                        per_run[rid] = {"latest": None, "min": None, "max": None, "last_step": None}
            metric_summary.append({"key": key, "values": per_run})

        return JSONResponse(
            status_code=200,
            content=sanitize_json_value(
                {
                    "org_id": norm_org,
                    "project_id": norm_project,
                    "x": body.x,
                    "runs": enriched_runs,
                    "common_keys": common_keys,
                    "all_keys": all_keys,
                    "selected_keys": selected_keys,
                    "series_by_key": series_by_key,
                    "config_diff": config_diff,
                    "metric_summary": metric_summary,
                    "warnings": warnings,
                }
            ),
        )

    @app.get("/api/v1/tracking/runs/{run_id}", tags=["tracking"])
    async def tracking_run(
        request: Request, principal: _Principal, run_id: _RunId, org_id: _ScopeId, project_id: _ScopeId
    ) -> JSONResponse:
        """Read one run's metadata through its authorized scope and visibility policy."""

        norm_org = org_id.strip()
        norm_project = project_id.strip()
        response = await upstream(
            request,
            principal=principal,
            org_id=norm_org,
            project_id=norm_project,
            run_id=run_id,
            skip_post_auth=True,
        )
        try:
            payload = response.json()
        except ValueError:
            raise HTTPException(
                status_code=502,
                detail="Run tracker returned an invalid JSON response; check `eyvan track status` or its logs.",
            ) from None
        if response.status_code == 200 and isinstance(payload, dict) and "run_id" in payload:
            store = _store(request)
            overlay = (
                await asyncio.to_thread(store.get_run_overlay, norm_org, norm_project, run_id)
                if store is not None
                else None
            )
            wl_owner: str | None = None
            wl_state: str | None = None
            has_owner = bool((overlay and overlay.get("owner")) or payload.get("owner"))
            raw_status = payload.get("status")
            needs_status_reconcile = (
                not isinstance(raw_status, str) or raw_status.strip().lower() in _NON_TERMINAL_RUN_STATUSES
            )
            wid = payload.get("workload_id")
            if not has_owner or needs_status_reconcile:
                wl_owner, wl_state = await resolve_run_workload_info(
                    service,
                    org_id=norm_org,
                    project_id=norm_project,
                    run_id=run_id,
                    workload_id=wid if isinstance(wid, str) else None,
                )
            note_counts = (
                await asyncio.to_thread(store.count_notes_by_target, norm_org, norm_project, "run")
                if store is not None
                else {}
            )
            admin = is_project_admin(service, principal, org_id=norm_org, project_id=norm_project)
            resolved_exp_id: str | None = None
            if not (overlay and overlay.get("experiment_id")) and payload.get("experiment"):
                visible_experiments = await _visible_experiments_for_principal(
                    store, org_id=norm_org, project_id=norm_project, principal=principal, is_admin=admin
                )
                resolved_exp_id = _resolve_experiment_id_for_run(payload, visible_experiments)
            enriched = enrich_run_record(
                payload,
                overlay,
                workload_owner=wl_owner,
                workload_state=wl_state,
                notes_count=note_counts.get(run_id, 0),
                resolved_experiment_id=resolved_exp_id,
            )
            if not can_view(
                principal.subject,
                owner=enriched["owner"],
                visibility=enriched["visibility"],
                shared_with=enriched["shared_with"],
                is_admin=admin,
            ):
                raise HTTPException(status_code=403, detail=_PRIVATE_RUN_DETAIL)
            return JSONResponse(status_code=200, content=enriched)
        return JSONResponse(status_code=response.status_code, content=payload)

    @app.get("/api/v1/tracking/runs/{run_id}/series", tags=["tracking"])
    async def tracking_series(
        request: Request, principal: _Principal, run_id: _RunId, org_id: _ScopeId, project_id: _ScopeId
    ) -> JSONResponse:
        """Read run series, retaining repeated key query parameters."""

        return await forward(request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id)

    @app.get("/api/v1/tracking/runs/{run_id}/histograms", tags=["tracking"])
    async def tracking_histograms(
        request: Request, principal: _Principal, run_id: _RunId, org_id: _ScopeId, project_id: _ScopeId
    ) -> JSONResponse:
        """Read one histogram key as columns over a common bin grid."""

        return await forward(request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id)

    @app.get("/api/v1/tracking/runs/{run_id}/episodes", tags=["tracking"])
    async def tracking_episodes(
        request: Request, principal: _Principal, run_id: _RunId, org_id: _ScopeId, project_id: _ScopeId
    ) -> JSONResponse:
        """List a run's RL episodes, newest first."""

        return await forward(request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id)

    @app.get("/api/v1/tracking/runs/{run_id}/episodes/curve", tags=["tracking"])
    async def tracking_episode_curve(
        request: Request, principal: _Principal, run_id: _RunId, org_id: _ScopeId, project_id: _ScopeId
    ) -> JSONResponse:
        """Read bucketed episode return or length with percentile bands."""

        return await forward(request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id)

    @app.get("/api/v1/tracking/runs/{run_id}/episodes/breakdown", tags=["tracking"])
    async def tracking_episode_breakdown(
        request: Request, principal: _Principal, run_id: _RunId, org_id: _ScopeId, project_id: _ScopeId
    ) -> JSONResponse:
        """Read per-actor, per-env, actor-lag and eval-by-checkpoint aggregates."""

        return await forward(request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id)

    @app.get("/api/v1/tracking/runs/{run_id}/rollouts", tags=["tracking"])
    async def tracking_rollouts(
        request: Request, principal: _Principal, run_id: _RunId, org_id: _ScopeId, project_id: _ScopeId
    ) -> JSONResponse:
        """List a run's sampled rollouts, newest first."""

        return await forward(request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id)

    @app.get("/api/v1/tracking/runs/{run_id}/rollouts/{rollout_id}", tags=["tracking"])
    async def tracking_rollout(
        request: Request,
        principal: _Principal,
        run_id: _RunId,
        rollout_id: _ItemId,
        org_id: _ScopeId,
        project_id: _ScopeId,
    ) -> JSONResponse:
        """Read one rollout's per-step tracks, actions and video reference."""

        return await forward(request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id)

    @app.get("/api/v1/tracking/runs/{run_id}/completions", tags=["tracking"])
    async def tracking_completions(
        request: Request, principal: _Principal, run_id: _RunId, org_id: _ScopeId, project_id: _ScopeId
    ) -> JSONResponse:
        """List a run's LLM-RL completion groups."""

        return await forward(request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id)

    # Registered before the {completion_id} route: "stats" also matches its pattern.
    @app.get("/api/v1/tracking/runs/{run_id}/completions/stats", tags=["tracking"])
    async def tracking_completion_stats(
        request: Request, principal: _Principal, run_id: _RunId, org_id: _ScopeId, project_id: _ScopeId
    ) -> JSONResponse:
        """Read per-step completion aggregates (reward, zero-variance share, tokens)."""

        return await forward(request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id)

    @app.get("/api/v1/tracking/runs/{run_id}/completions/{completion_id}", tags=["tracking"])
    async def tracking_completion(
        request: Request,
        principal: _Principal,
        run_id: _RunId,
        completion_id: _ItemId,
        org_id: _ScopeId,
        project_id: _ScopeId,
    ) -> JSONResponse:
        """Read one completion group with every response."""

        return await forward(request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id)

    @app.get("/api/v1/tracking/runs/{run_id}/tables", tags=["tracking"])
    async def tracking_tables(
        request: Request, principal: _Principal, run_id: _RunId, org_id: _ScopeId, project_id: _ScopeId
    ) -> JSONResponse:
        """List table keys, or read the latest table for one key."""

        return await forward(request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id)

    @app.get("/api/v1/tracking/runs/{run_id}/media", tags=["tracking"])
    async def tracking_media(
        request: Request, principal: _Principal, run_id: _RunId, org_id: _ScopeId, project_id: _ScopeId
    ) -> JSONResponse:
        """List a run's logged media, newest first."""

        return await forward(request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id)

    @app.get("/api/v1/tracking/runs/{run_id}/blobs/{sha256}", tags=["tracking"], response_model=None)
    async def tracking_blob(
        request: Request,
        principal: _Principal,
        run_id: _RunId,
        sha256: _Sha256,
        org_id: _ScopeId,
        project_id: _ScopeId,
    ) -> Response:
        """Stream one referenced media blob as inert, sandboxed bytes."""

        return await forward_blob(request, principal=principal, org_id=org_id, project_id=project_id, run_id=run_id)
