# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Collaborative runs, experiments/speedruns, team notes, activity feed, and storage region check routes."""

from __future__ import annotations

import asyncio
import math
import typing as tp

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from pydantic import Field

from eyvan.config import EyvanSettings
from eyvan.records import Principal
from eyvan.server.api._http import SafePathId, ScopeQuery, StrictModel, fast_json_response, finite_number
from eyvan.server.api.auth import authenticated_principal
from eyvan.server.api.tracking_proxy import (
    _tracker_client,
    authorize_run_access,
    fetch_enriched_runs,
    fetch_tracker_run_metadata,
    is_project_admin,
    require_project_member,
    require_project_writer,
    resolve_run_workload_owner,
    resolve_tracker_credentials,
    run_matches_experiment,
    sanitize_json_value,
    tracker_get_json,
)
from eyvan.server.service import ControlPlaneService
from eyvan.server.service._workflow_helpers import has_any_active_permission
from eyvan.server.service.collaboration import _UNSET, VALID_NOTE_TARGETS, CollaborationStore, can_manage, can_view
from eyvan.server.service.errors import AuthorizationError

if tp.TYPE_CHECKING:
    import httpx

_Principal = tp.Annotated[Principal, Depends(authenticated_principal)]
_LEADERBOARD_CONCURRENCY = 16
_VISIBILITY = tp.Literal["private", "shared", "team"]
_EXP_UPDATE_FIELDS = (
    "name subject kind description metric_key goal target_value group_filter tag_filter "
    "visibility shared_with pinned_baseline_run_id"
).split()
_EXP_NON_NULL = frozenset("name kind goal visibility tag_filter shared_with".split())
_LB_PASS_FIELDS = ("owner", "last_step", "duration_s", "started_at", "updated_at")
_LAZY_STORAGE = frozenset(
    "check_gcs_uri_locality default_gcp_token_provider detect_gcp_context extract_bucket_from_gcs_http_url "
    "extract_bucket_from_gcs_uri resolve_bucket_location validate_bucket_name validate_region zone_to_region".split()
)


def require_any_active_permission(service: ControlPlaneService, principal: Principal) -> None:
    """Require that ``principal`` holds at least one active Eyvan permission globally or in some scope."""
    if not has_any_active_permission(service.authorizer, principal):
        raise AuthorizationError(f"{principal.subject!r} holds no active Eyvan permissions")


class RunSharingUpdateRequest(StrictModel):
    visibility: _VISIBILITY | None = None
    shared_with: list[str] | None = Field(default=None, max_length=64)
    experiment_id: str | None = Field(default=None, max_length=128)
    pinned: bool | None = None
    owner: str | None = Field(default=None, max_length=128)


class _ExperimentCommon(StrictModel):
    metric_key: str | None = Field(default=None, max_length=128)
    target_value: float | None = None
    group_filter: str | None = Field(default=None, max_length=256)
    pinned_baseline_run_id: str | None = Field(default=None, max_length=128)


class ExperimentCreateRequest(_ExperimentCommon):
    org_id: str = Field(min_length=1, max_length=128, pattern=r"\S")
    project_id: str = Field(min_length=1, max_length=128, pattern=r"\S")
    name: str = Field(min_length=1, max_length=160, pattern=r"\S")
    subject: str = Field(default="", max_length=120)
    kind: tp.Literal["experiment", "speedrun"] = "experiment"
    description: str = Field(default="", max_length=4000)
    goal: tp.Literal["min", "max"] = "min"
    tag_filter: list[str] = Field(default_factory=list, max_length=32)
    visibility: _VISIBILITY = "team"
    shared_with: list[str] = Field(default_factory=list, max_length=64)


class ExperimentUpdateRequest(_ExperimentCommon):
    name: str | None = Field(default=None, max_length=160)
    subject: str | None = Field(default=None, max_length=120)
    kind: tp.Literal["experiment", "speedrun"] | None = None
    description: str | None = Field(default=None, max_length=4000)
    goal: tp.Literal["min", "max"] | None = None
    tag_filter: list[str] | None = Field(default=None, max_length=32)
    visibility: _VISIBILITY | None = None
    shared_with: list[str] | None = Field(default=None, max_length=64)


class NoteCreateRequest(StrictModel):
    org_id: str = Field(min_length=1, max_length=128, pattern=r"\S")
    project_id: str = Field(min_length=1, max_length=128, pattern=r"\S")
    target_type: tp.Literal["run", "experiment"]
    target_id: str = Field(min_length=1, max_length=128, pattern=r"\S")
    body: str = Field(min_length=1, max_length=4000, pattern=r"\S")
    metric_ref: str | None = Field(default=None, max_length=128)
    step_ref: int | None = Field(default=None, ge=0)


class StorageCheckRegionRequest(StrictModel):
    uri: str = Field(min_length=1, max_length=2048, pattern=r"\S")
    region: str | None = Field(default=None, max_length=128)
    strict: bool = False
    allowed_buckets: list[str] = Field(default_factory=list, max_length=64)


def _can_view_rec(principal: Principal, rec: tp.Mapping[str, tp.Any], *, admin: bool) -> bool:
    return admin or can_view(
        principal.subject,
        owner=rec.get("owner"),
        visibility=rec.get("visibility") or "team",
        shared_with=rec.get("shared_with") or (),
        is_admin=False,
    )


def _run_metric(run: dict[str, tp.Any], metric_key: str) -> float | None:
    return next(
        (
            v
            for f in ("latest_metrics", "summary")
            if isinstance(b := run.get(f), dict) and (v := finite_number(b.get(metric_key))) is not None
        ),
        None,
    )


def _hit_target(v: float, goal: str, target: float) -> bool:
    return v <= target if goal == "min" else v >= target


def _better(cand: float, cur: float, goal: str) -> bool:
    return cand < cur if goal == "min" else cand > cur


def _point_cand(pt: tp.Any, goal: str) -> tuple[float | None, float | None, float | None]:
    if not isinstance(pt, list) or len(pt) < 2:
        return None, None, None
    x_val, y_mean = finite_number(pt[0]), finite_number(pt[1])
    idx = 2 if goal == "min" else 3
    y_ext = finite_number(pt[idx]) if len(pt) > idx else y_mean
    return x_val, y_mean, y_ext if y_ext is not None else y_mean


def _analyze_series(
    step_pts: list[tp.Any],
    time_pts: list[tp.Any],
    *,
    goal: str,
    target: float | None,
    started_at: float | None,
    duration_s: float | None,
) -> tuple[float | None, float | None, bool, int | None, float | None]:
    best = latest = steps_hit = time_hit = None
    reached = False
    for pt in step_pts:
        x_val, y_mean, cand = _point_cand(pt, goal)
        if y_mean is not None:
            latest = y_mean
        if cand is None:
            continue
        if best is None or _better(cand, best, goal):
            best = cand
        if target is not None and not reached and _hit_target(cand, goal, target):
            reached, steps_hit = True, int(x_val) if x_val is not None else None
    if reached and target is not None:
        first_t = hit_t = None
        for pt in time_pts:
            t_val, _, cand = _point_cand(pt, goal)
            if t_val is not None and first_t is None:
                first_t = t_val
            if cand is not None and _hit_target(cand, goal, target):
                hit_t = t_val
                break
        if hit_t is not None:
            if started_at is not None and hit_t >= started_at:
                time_hit = round(hit_t - started_at, 3)
            elif first_t is not None:
                time_hit = round(max(0.0, hit_t - first_t), 3)
        if time_hit is None:
            time_hit = duration_s
    return best, latest, reached, steps_hit, time_hit


def __getattr__(name: str) -> tp.Any:
    if name in _LAZY_STORAGE:
        import eyvan.storage as _storage

        globals()[name] = val = getattr(_storage, name)
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _sattr(name: str) -> tp.Any:
    return globals()[name] if name in globals() else __getattr__(name)


def _norm_region_or_zone(raw: str) -> str:
    if not (cleaned := raw.strip()):
        raise ValueError("region must be non-empty")
    try:
        return str(_sattr("validate_region")(cleaned))
    except ValueError:
        return str(_sattr("zone_to_region")(cleaned))


def register_collaboration_routes(
    app: FastAPI,
    *,
    settings: EyvanSettings,
    service: ControlPlaneService,
    store: CollaborationStore,
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """Register collaborative runs, experiments/speedruns, team notes, feed, and region-check routes."""

    def _scope(org_id: str, project_id: str, principal: Principal, *, write: bool = False) -> tuple[str, str, bool]:
        no, np = org_id.strip(), project_id.strip()
        (require_project_writer if write else require_project_member)(service, principal, org_id=no, project_id=np)
        return no, np, is_project_admin(service, principal, org_id=no, project_id=np)

    async def _auth_run(principal: Principal, org_id: str, project_id: str, run_id: str, **kw: tp.Any) -> tp.Any:
        return await authorize_run_access(
            app=app,
            settings=settings,
            service=service,
            store=store,
            principal=principal,
            org_id=org_id,
            project_id=project_id,
            run_id=run_id,
            allow_unconfigured_tracker=True,
            allow_missing_tracker_run=True,
            **kw,
        )

    async def _require_exp(
        org_id: str,
        project_id: str,
        exp_id: str,
        principal: Principal,
        *,
        manage: bool = False,
        forbid_detail: str = "You do not have permission to view this experiment.",
    ) -> tuple[dict[str, tp.Any], bool]:
        if (exp := await asyncio.to_thread(store.get_experiment, org_id, project_id, exp_id)) is None:
            raise HTTPException(status_code=404, detail=f"Experiment {exp_id!r} not found")
        admin = is_project_admin(service, principal, org_id=org_id, project_id=project_id)
        if not (
            can_manage(principal.subject, owner=exp["owner"], is_admin=admin)
            if manage
            else _can_view_rec(principal, exp, admin=admin)
        ):
            raise HTTPException(status_code=403, detail=forbid_detail)
        return exp, admin

    async def _exp_notes(org_id: str, project_id: str, exp_id: str) -> int:
        return (await asyncio.to_thread(store.count_notes_by_target, org_id, project_id, "experiment")).get(exp_id, 0)

    async def _fetch_runs(
        *, principal: Principal, org_id: str, project_id: str, limit: int = 500
    ) -> tuple[bool, bool, dict[str, dict[str, tp.Any]], list[dict[str, tp.Any]]]:
        return await fetch_enriched_runs(
            app,
            settings,
            service,
            store,
            principal=principal,
            org_id=org_id,
            project_id=project_id,
            limit=limit,
            transport=transport,
        )

    async def _filter_notes(
        notes: list[dict[str, tp.Any]],
        *,
        principal: Principal,
        admin: bool,
        org_id: str,
        project_id: str,
        overlays: dict[str, dict[str, tp.Any]],
        exps: dict[str, dict[str, tp.Any]],
        runs_by_id: dict[str, dict[str, tp.Any]] | None = None,
        tracker_unavail: bool = False,
        limit: int | None = None,
    ) -> list[dict[str, tp.Any]]:
        if admin:
            return notes[:limit] if limit is not None else notes
        unverified = list(
            dict.fromkeys(
                n["target_id"]
                for n in notes
                if n["target_type"] == "run"
                and n["target_id"] not in overlays
                and (runs_by_id is None or n["target_id"] not in runs_by_id)
            )
        )
        allowed: dict[str, bool] = {}
        if unverified:
            if tracker_unavail:
                allowed = dict.fromkeys(unverified, False)
            else:
                sem = asyncio.Semaphore(_LEADERBOARD_CONCURRENCY)
                async with _tracker_client(app, transport=transport) as cli:

                    async def _chk(rid: str) -> tuple[str, bool]:
                        async with sem:
                            try:
                                await _auth_run(principal, org_id, project_id, rid, overlay_loaded=True, client=cli)
                                return rid, True
                            except HTTPException:
                                return rid, False

                    allowed = dict(await asyncio.gather(*(_chk(rid) for rid in unverified)))

        visible: list[dict[str, tp.Any]] = []
        for note in notes:
            ttype, tid = note["target_type"], note["target_id"]
            if ttype == "experiment":
                if (exp := exps.get(tid)) is not None and not _can_view_rec(principal, exp, admin=False):
                    continue
            elif ttype == "run":
                rec = overlays.get(tid) or (runs_by_id.get(tid) if runs_by_id is not None else None)
                if (rec is not None and not _can_view_rec(principal, rec, admin=False)) or (
                    rec is None and not allowed.get(tid, False)
                ):
                    continue
            visible.append(note)
            if limit is not None and len(visible) >= limit:
                break
        return visible

    @app.patch("/api/v1/collaboration/runs/{run_id}", tags=["collaboration"])
    async def update_run_sharing(
        run_id: SafePathId,
        body: RunSharingUpdateRequest,
        principal: _Principal,
        org_id: ScopeQuery,
        project_id: ScopeQuery,
    ) -> Response:
        no, np, admin = _scope(org_id, project_id, principal, write=True)
        existing = await asyncio.to_thread(store.get_run_overlay, no, np, run_id)
        owner = existing["owner"] if existing is not None else None
        if not owner:
            tracker_wid: str | None = None
            code, meta = await fetch_tracker_run_metadata(
                app, settings, org_id=no, project_id=np, run_id=run_id, transport=transport, allow_unconfigured=True
            )
            if code == 200 and isinstance(meta, dict) and "run_id" in meta:
                owner = o.strip() if isinstance(o := meta.get("owner"), str) and o.strip() else None
                tracker_wid = w.strip() if isinstance(w := meta.get("workload_id"), str) and w.strip() else None
            if not owner:
                owner = await resolve_run_workload_owner(
                    service, org_id=no, project_id=np, run_id=run_id, workload_id=tracker_wid
                )
        if not can_manage(principal.subject, owner=owner, is_admin=admin):
            raise HTTPException(
                status_code=403, detail="Only the run owner or a project/fleet admin can update run sharing."
            )

        fields = body.model_fields_set
        owner_arg: tp.Any = _UNSET if existing is not None else owner
        if "owner" in fields:
            if not admin and (
                (owner and body.owner != owner) or (body.owner is not None and body.owner != principal.subject)
            ):
                msg = (
                    "Only a project or fleet admin can reassign run ownership."
                    if (owner and body.owner != owner)
                    else "Only a project or fleet admin can assign a run to another owner."
                )
                raise HTTPException(status_code=403, detail=msg)
            owner_arg = body.owner
        exp_arg: tp.Any = _UNSET
        if "experiment_id" in fields:
            if body.experiment_id is not None:
                await _require_exp(
                    no,
                    np,
                    body.experiment_id,
                    principal,
                    forbid_detail="You do not have permission to link runs to this experiment.",
                )
            exp_arg = body.experiment_id
        upd_kw = {
            f: getattr(body, f) if (f in fields and getattr(body, f) is not None) else _UNSET
            for f in ("visibility", "shared_with", "pinned")
        }
        return fast_json_response(
            await asyncio.to_thread(
                store.upsert_run_overlay,
                no,
                np,
                run_id,
                updated_by=principal.subject,
                owner=owner_arg,
                experiment_id=exp_arg,
                **upd_kw,
            )
        )

    @app.get("/api/v1/collaboration/experiments", tags=["collaboration"])
    async def list_experiments(
        principal: _Principal,
        org_id: ScopeQuery,
        project_id: ScopeQuery,
        kind: str | None = Query(default=None, max_length=32),
        subject: str | None = Query(default=None, max_length=120),
        visibility: str | None = Query(default=None, max_length=32),
    ) -> Response:
        no, np, admin = _scope(org_id, project_id, principal)
        rows, counts = await asyncio.to_thread(
            lambda: (
                store.list_experiments(no, np, kind=kind, subject=subject, visibility=visibility),
                store.count_notes_by_target(no, np, "experiment"),
            )
        )
        return fast_json_response(
            {
                "experiments": [
                    {**e, "notes_count": counts.get(e["id"], 0)}
                    for e in rows
                    if _can_view_rec(principal, e, admin=admin)
                ]
            }
        )

    @app.post("/api/v1/collaboration/experiments", status_code=201, tags=["collaboration"])
    async def create_experiment(body: ExperimentCreateRequest, principal: _Principal) -> Response:
        no, np, _ = _scope(body.org_id, body.project_id, principal, write=True)
        created = await asyncio.to_thread(
            store.create_experiment, no, np, owner=principal.subject, **body.model_dump(exclude={"org_id", "project_id"})
        )
        return fast_json_response({**created, "notes_count": 0}, status_code=201)

    @app.get("/api/v1/collaboration/experiments/{exp_id}", tags=["collaboration"])
    async def get_experiment(
        exp_id: SafePathId, principal: _Principal, org_id: ScopeQuery, project_id: ScopeQuery
    ) -> Response:
        no, np, _ = _scope(org_id, project_id, principal)
        exp, _ = await _require_exp(no, np, exp_id, principal)
        return fast_json_response({**exp, "notes_count": await _exp_notes(no, np, exp_id)})

    @app.patch("/api/v1/collaboration/experiments/{exp_id}", tags=["collaboration"])
    async def update_experiment(
        exp_id: SafePathId,
        body: ExperimentUpdateRequest,
        principal: _Principal,
        org_id: ScopeQuery,
        project_id: ScopeQuery,
    ) -> Response:
        no, np, _ = _scope(org_id, project_id, principal, write=True)
        await _require_exp(
            no,
            np,
            exp_id,
            principal,
            manage=True,
            forbid_detail="Only the experiment owner or a project/fleet admin can update it.",
        )
        kwargs = {
            f: val
            for f in _EXP_UPDATE_FIELDS
            if f in body.model_fields_set and not ((val := getattr(body, f)) is None and f in _EXP_NON_NULL)
        }
        if (updated := await asyncio.to_thread(store.update_experiment, no, np, exp_id, **kwargs)) is None:
            raise HTTPException(status_code=404, detail=f"Experiment {exp_id!r} not found")
        return fast_json_response({**updated, "notes_count": await _exp_notes(no, np, exp_id)})

    @app.delete("/api/v1/collaboration/experiments/{exp_id}", status_code=204, tags=["collaboration"])
    async def delete_experiment(
        exp_id: SafePathId, principal: _Principal, org_id: ScopeQuery, project_id: ScopeQuery
    ) -> Response:
        no, np, _ = _scope(org_id, project_id, principal, write=True)
        await _require_exp(
            no,
            np,
            exp_id,
            principal,
            manage=True,
            forbid_detail="Only the experiment owner or a project/fleet admin can delete it.",
        )
        await asyncio.to_thread(store.delete_experiment, no, np, exp_id)
        return Response(status_code=204)

    @app.get("/api/v1/collaboration/experiments/{exp_id}/leaderboard", tags=["collaboration"])
    async def experiment_leaderboard(
        request: Request, exp_id: SafePathId, principal: _Principal, org_id: ScopeQuery, project_id: ScopeQuery
    ) -> Response:
        no, np, _ = _scope(org_id, project_id, principal)
        exp, _ = await _require_exp(no, np, exp_id, principal)
        notes_count = await _exp_notes(no, np, exp_id)
        tracker_ok, _, _, visible_runs = await _fetch_runs(principal=principal, org_id=no, project_id=np)
        matched = [run for run in visible_runs if run_matches_experiment(run, exp)]
        mkey, goal, target = exp.get("metric_key"), exp["goal"], exp.get("target_value")

        async def _lb_series(
            matched: list[dict[str, tp.Any]], no: str, np: str, mkey: str, target: float | None
        ) -> list[tuple[list[tp.Any], list[tp.Any]]]:
            sem = asyncio.Semaphore(_LEADERBOARD_CONCURRENCY)
            try:
                resolve_tracker_credentials(settings)
                async with _tracker_client(app, transport=transport) as cli:

                    async def _axis(rid: str, axis: str) -> list[tp.Any]:
                        try:
                            code, data = await tracker_get_json(
                                app,
                                settings,
                                f"/api/v1/tracking/runs/{rid}/series",
                                [("org_id", no), ("project_id", np), ("key", mkey), ("x", axis), ("points", 1000)],
                                client=cli,
                            )
                            if (
                                code == 200
                                and isinstance(data, dict)
                                and isinstance(ser := data.get("series"), list)
                                and ser
                                and isinstance(ser[0], dict)
                            ):
                                return list(ser[0].get("points") or [])
                        except HTTPException:
                            pass
                        return []

                    async def _pair(run: dict[str, tp.Any]) -> tuple[list[tp.Any], list[tp.Any]]:
                        async with sem:
                            step_pts = await _axis(run["run_id"], "step")
                            return step_pts, (
                                await _axis(run["run_id"], "time") if target is not None and step_pts else []
                            )

                    return list(await asyncio.gather(*(_pair(r) for r in matched)))
            except HTTPException:
                return [([], []) for _ in matched]

        series_pairs = (
            await _lb_series(matched, no, np, mkey, target)
            if (matched and mkey and tracker_ok)
            else [([], []) for _ in matched]
        )

        raw_entries: list[dict[str, tp.Any]] = []
        for run, (step_pts, time_pts) in zip(matched, series_pairs, strict=True):
            best = latest = steps_hit = time_hit = None
            reached = False
            if mkey:
                started_at, dur = finite_number(run.get("started_at")), finite_number(run.get("duration_s"))
                if step_pts:
                    best, latest, reached, steps_hit, time_hit = _analyze_series(
                        step_pts, time_pts, goal=goal, target=target, started_at=started_at, duration_s=dur
                    )
                if best is None and (snap := _run_metric(run, mkey)) is not None:
                    best = latest = snap
                    if target is not None and _hit_target(snap, goal, target):
                        reached, time_hit = True, dur
                        if isinstance(ls := run.get("last_step"), int) and not isinstance(ls, bool):
                            steps_hit = ls
            raw_entries.append(
                {
                    **{k: run.get(k) for k in _LB_PASS_FIELDS},
                    "run_id": run["run_id"],
                    "name": run.get("name") or run["run_id"],
                    "status": run.get("status", "unknown"),
                    "visibility": run.get("visibility", "team"),
                    "pinned": bool(run.get("pinned", False)),
                    "best_value": best,
                    "latest_value": latest,
                    "reached_target": reached,
                    "steps_to_target": steps_hit,
                    "time_to_target_s": time_hit,
                    "notes_count": run.get("notes_count", 0),
                    "latest_metrics": run.get("latest_metrics") or {},
                }
            )

        def _sort_key(e: dict[str, tp.Any]) -> tuple[tp.Any, ...]:
            bv, uv = finite_number(e["best_value"]), finite_number(e.get("updated_at"))
            mk = (1, 0.0) if bv is None else (0, bv if goal == "min" else -bv)
            tail = (*mk, -uv if uv is not None else math.inf, e["run_id"])
            if target is None:
                return tail
            tf, sf = finite_number(e.get("time_to_target_s")), finite_number(e.get("steps_to_target"))
            return (
                0 if e["reached_target"] else 1,
                tf is None,
                tf if tf is not None else math.inf,
                sf is None,
                sf if sf is not None else math.inf,
                *tail,
            )

        raw_entries.sort(key=_sort_key)
        base_id = exp.get("pinned_baseline_run_id") or next((e["run_id"] for e in raw_entries if e["pinned"]), None)
        base_val = next((finite_number(e["best_value"]) for e in raw_entries if e["run_id"] == base_id), None)
        entries, by_owner = [], {}
        for rank, entry in enumerate(raw_entries, start=1):
            bv = finite_number(entry["best_value"])
            delta = round(bv - base_val, 6) if bv is not None and base_val is not None else None
            row = {
                **entry,
                "rank": rank,
                "is_record": rank == 1 and bv is not None,
                "is_baseline": entry["run_id"] == base_id,
                "delta_vs_baseline": delta,
            }
            entries.append(row)
            by_owner.setdefault(entry["owner"] or "unassigned", []).append(row)

        def _owner_row(ok: str, grp: list[dict[str, tp.Any]]) -> dict[str, tp.Any]:
            bvs = [v for e in grp if (v := finite_number(e["best_value"])) is not None]
            return {
                "owner": ok,
                "run_count": len(grp),
                "best_value": (min(bvs) if goal == "min" else max(bvs)) if bvs else None,
                "reached_target_count": sum(1 for e in grp if e["reached_target"]),
                "running_count": sum(1 for e in grp if e["status"] == "running"),
            }

        breakdown = [
            _owner_row(ok, grp)
            for ok, grp in sorted(by_owner.items(), key=lambda kv: (min(e["rank"] for e in kv[1]), kv[0]))
        ]
        return fast_json_response(
            sanitize_json_value(
                {
                    "experiment": {**exp, "notes_count": notes_count},
                    "metric_key": mkey,
                    "goal": goal,
                    "target_value": target,
                    "baseline_run_id": base_id,
                    "baseline_value": base_val,
                    "tracker_available": tracker_ok,
                    "entries": entries,
                    "researcher_breakdown": breakdown,
                    "notes_count": notes_count,
                }
            )
        )

    @app.get("/api/v1/collaboration/notes", tags=["collaboration"])
    async def list_notes(
        principal: _Principal,
        org_id: ScopeQuery,
        project_id: ScopeQuery,
        target_type: str | None = Query(default=None, max_length=32),
        target_id: str | None = Query(default=None, max_length=128),
        limit: int = Query(default=200, ge=1, le=1000),
    ) -> Response:
        no, np, admin = _scope(org_id, project_id, principal)
        norm_type = target_type.strip().lower() if target_type is not None else None
        if norm_type is not None and norm_type not in VALID_NOTE_TARGETS:
            raise HTTPException(status_code=422, detail='target_type must be "run" or "experiment"')
        norm_tid = target_id.strip() if target_id is not None else None
        if target_id is not None:
            if not norm_tid:
                raise HTTPException(status_code=422, detail="target_id must not be blank")
            if norm_type is None:
                raise HTTPException(status_code=422, detail="target_type is required when target_id is specified")

        if norm_type == "experiment" and norm_tid is not None:
            if (
                exp := await asyncio.to_thread(store.get_experiment, no, np, norm_tid)
            ) is not None and not _can_view_rec(principal, exp, admin=admin):
                raise HTTPException(
                    status_code=403, detail="You do not have permission to view notes for this experiment."
                )
        elif norm_type == "run" and norm_tid is not None:
            await _auth_run(
                principal,
                no,
                np,
                norm_tid,
                transport=transport,
                detail="You do not have permission to view notes for this run.",
            )

        notes = await asyncio.to_thread(
            store.list_notes,
            no,
            np,
            target_type=norm_type,
            target_id=norm_tid,
            limit=limit if admin else min(limit * 3, 1000),
        )
        if not admin:
            overlays, exp_rows = await asyncio.to_thread(
                lambda: (store.list_run_overlays(no, np), store.list_experiments(no, np))
            )
            notes = await _filter_notes(
                notes,
                principal=principal,
                admin=False,
                org_id=no,
                project_id=np,
                overlays=overlays,
                exps={e["id"]: e for e in exp_rows},
                limit=limit,
            )
        return fast_json_response({"notes": notes})

    @app.post("/api/v1/collaboration/notes", status_code=201, tags=["collaboration"])
    async def create_note(body: NoteCreateRequest, principal: _Principal) -> Response:
        no, np, _ = _scope(body.org_id, body.project_id, principal, write=True)
        tid = body.target_id.strip()
        if body.target_type == "experiment":
            await _require_exp(
                no, np, tid, principal, forbid_detail="You do not have permission to comment on this experiment."
            )
        else:
            await _auth_run(
                principal, no, np, tid, transport=transport, detail="You do not have permission to comment on this run."
            )
        return fast_json_response(
            await asyncio.to_thread(
                store.create_note,
                no,
                np,
                target_type=body.target_type,
                target_id=tid,
                author=principal.subject,
                body=body.body,
                metric_ref=body.metric_ref,
                step_ref=body.step_ref,
            ),
            status_code=201,
        )

    @app.delete("/api/v1/collaboration/notes/{note_id}", status_code=204, tags=["collaboration"])
    async def delete_note(
        note_id: SafePathId, principal: _Principal, org_id: ScopeQuery, project_id: ScopeQuery
    ) -> Response:
        no, np, admin = _scope(org_id, project_id, principal, write=True)
        if (note := await asyncio.to_thread(store.get_note, no, np, note_id)) is None:
            raise HTTPException(status_code=404, detail=f"Note {note_id!r} not found")
        if not admin and note["author"] != principal.subject:
            raise HTTPException(
                status_code=403, detail="Only the note author or a project/fleet admin can delete this note."
            )
        await asyncio.to_thread(store.delete_note, no, np, note_id)
        return Response(status_code=204)

    @app.get("/api/v1/collaboration/feed", tags=["collaboration"])
    async def collaboration_feed(
        request: Request,
        principal: _Principal,
        org_id: ScopeQuery,
        project_id: ScopeQuery,
        limit: int = Query(default=30, ge=1, le=200),
    ) -> Response:
        del request
        no, np, admin = _scope(org_id, project_id, principal)
        tracker_ok, tracker_unavail, all_runs, vis_runs = await _fetch_runs(
            principal=principal, org_id=no, project_id=np
        )
        exp_rows, exp_counts, overlays, raw_notes = await asyncio.to_thread(
            lambda: (
                store.list_experiments(no, np),
                store.count_notes_by_target(no, np, "experiment"),
                store.list_run_overlays(no, np),
                store.list_notes(no, np, limit=min(limit * 3, 500)),
            )
        )
        enriched_exps = []
        for exp in exp_rows:
            if not _can_view_rec(principal, exp, admin=admin):
                continue
            matched = [r for r in vis_runs if run_matches_experiment(r, exp)]
            l_id = l_owner = l_val = None
            if mkey := exp.get("metric_key"):
                for r in matched:
                    if (v := _run_metric(r, mkey)) is not None and (l_val is None or _better(v, l_val, exp["goal"])):
                        l_val, l_id, l_owner = v, r["run_id"], r.get("owner")
            enriched_exps.append(
                {
                    **exp,
                    "notes_count": exp_counts.get(exp["id"], 0),
                    "run_count": len(matched),
                    "running_count": sum(1 for r in matched if r.get("status") == "running"),
                    "leader_run_id": l_id,
                    "leader_owner": l_owner,
                    "leader_value": l_val,
                }
            )
        recent_notes = await _filter_notes(
            raw_notes,
            principal=principal,
            admin=admin,
            org_id=no,
            project_id=np,
            overlays=overlays,
            exps={e["id"]: e for e in exp_rows},
            runs_by_id=all_runs,
            tracker_unavail=tracker_unavail,
            limit=limit,
        )
        rmap: dict[str, dict[str, tp.Any]] = {}
        for run in vis_runs:
            okey = run.get("owner") or "unassigned"
            ent = rmap.setdefault(
                okey, {"owner": okey, "total_runs": 0, "running_runs": 0, "shared_runs": 0, "last_active_at": None}
            )
            ent["total_runs"] += 1
            ent["running_runs"] += int(run.get("status") == "running")
            ent["shared_runs"] += int(run.get("visibility") in {"shared", "team"})
            if (upd := finite_number(run.get("updated_at"))) is not None and (
                ent["last_active_at"] is None or upd > ent["last_active_at"]
            ):
                ent["last_active_at"] = upd
        researchers = sorted(
            rmap.values(),
            key=lambda r: (
                -r["running_runs"],
                -(r["last_active_at"] if r["last_active_at"] is not None else -math.inf),
                r["owner"],
            ),
        )
        return fast_json_response(
            sanitize_json_value(
                {
                    "org_id": no,
                    "project_id": np,
                    "tracker_available": tracker_ok,
                    "active_runs": [r for r in vis_runs if r.get("status") == "running"][:limit],
                    "recent_runs": vis_runs[:limit],
                    "experiments": enriched_exps,
                    "recent_notes": recent_notes,
                    "researchers": researchers,
                }
            )
        )

    @app.post("/api/v1/storage/check-region", tags=["storage"])
    async def check_storage_region(request: Request, body: StorageCheckRegionRequest, principal: _Principal) -> Response:
        require_any_active_permission(service, principal)
        bucket = _sattr("extract_bucket_from_gcs_uri")(body.uri) or _sattr("extract_bucket_from_gcs_http_url")(body.uri)
        if bucket is None:
            raise HTTPException(status_code=400, detail=f"expected a gs:// URI or GCS URL, got {body.uri!r}")
        v_bucket = _sattr("validate_bucket_name")
        try:
            allowlist = tuple(dict.fromkeys(v_bucket(i) for i in body.allowed_buckets if i.strip()))
            if body.region is not None and body.region.strip():
                host_region = _norm_region_or_zone(body.region)
            else:
                ctx = await asyncio.to_thread(
                    _sattr("detect_gcp_context"), config_path=getattr(request.app.state, "storage_config_path", None)
                )
                if not ctx.region:
                    raise HTTPException(
                        status_code=400,
                        detail="No target region provided and no active GCP/TPU region detected; pass `region`.",
                    )
                host_region = _norm_region_or_zone(ctx.region)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

        resolver = getattr(request.app.state, "storage_location_resolver", None) or (
            lambda b: _sattr("resolve_bucket_location")(b, token_provider=_sattr("default_gcp_token_provider")())
        )
        res = await asyncio.to_thread(
            _sattr("check_gcs_uri_locality"),
            body.uri,
            host_region=host_region,
            operation="check",
            allowed_buckets=allowlist,
            allow_multiregion=not body.strict,
            location_resolver=resolver,
            on_unknown="allow",
        )
        return fast_json_response(
            {
                **{
                    k: getattr(res, k)
                    for k in ("uri", "bucket", "host_region", "bucket_location", "location_type", "allowed", "reason")
                },
                "allowlisted": bucket in set(allowlist),
            }
        )


__all__ = (
    "ExperimentCreateRequest",
    "ExperimentUpdateRequest",
    "NoteCreateRequest",
    "RunSharingUpdateRequest",
    "StorageCheckRegionRequest",
    "register_collaboration_routes",
)
