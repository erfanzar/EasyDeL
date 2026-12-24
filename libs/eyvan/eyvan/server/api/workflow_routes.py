# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""FastAPI routes for EasyDeL schema discovery, validation, rendering, and saved workflows."""

from __future__ import annotations

import asyncio
import typing as tp
from collections.abc import Sequence

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from pydantic import Field

from eyvan.config import EyvanSettings
from eyvan.records import (
    EasyDeLWorkflowMode,
    Principal,
    PriorityBand,
    TpuChipRequest,
    TrainingOutputApproval,
    WorkflowVisibility,
)
from eyvan.server.api._http import (
    OptIdempotencyHeader,
    OptScopeQuery,
    SafePathId,
    StrictModel,
    finite_number,
    model_fields,
)
from eyvan.server.api.auth import DEFAULT_DEVELOPMENT_SCOPE, authenticated_principal
from eyvan.server.api.tracking_proxy import (
    TruncatedRunPage,
    fetch_enriched_runs,
    fetch_visible_workload_run,
    sanitize_json_value,
)
from eyvan.server.service._workflow_helpers import (
    _UNSET,
    EvaluationRunRow,
    WorkflowLaunchEnrichment,
    has_any_active_permission,
)
from eyvan.server.service.collaboration import CollaborationStore
from eyvan.server.service.errors import AuthorizationError, InputError, NotFoundError
from eyvan.track._format import MAX_ATTEMPT

if tp.TYPE_CHECKING:
    import httpx

    from eyvan.server.service.control_plane import ControlPlaneService

_Principal = tp.Annotated[Principal, Depends(authenticated_principal)]
_EVALUATION_LIST_TRACKER_BUDGET = 128
_EVALUATION_LIST_TIMEOUT_S = 5.0
_SCORE_FALLBACK_KEYS: tuple[str, ...] = ("avg_at_k", "pass_rate", "pass_at_k", "acc_norm", "acc", "exact_match")
_WF_UPDATE_UNSET_FIELDS: tuple[str, ...] = tuple(
    "name description mode tags visibility shared_with archived elarge_config elarge_yaml "
    "runtime hardware tracking environment secret_mounts labels".split()
)


def _dump(model: tp.Any) -> dict[str, tp.Any]:
    return tp.cast(dict[str, tp.Any], model.model_dump(mode="json"))


class _ScopedBody(StrictModel):
    org_id: str | None = Field(default=None, min_length=1, max_length=128)
    project_id: str | None = Field(default=None, min_length=1, max_length=128)


class EasyDeLValidateRequest(_ScopedBody):
    """Request body for ``POST /api/v1/easydel/validate``."""

    elarge_config: dict[str, tp.Any] | None = None
    elarge_yaml: str | None = Field(default=None, max_length=262_144)
    runtime: dict[str, tp.Any] | None = None
    hardware: dict[str, tp.Any] | None = None
    environment: dict[str, str] | None = None
    secret_mounts: dict[str, str] | None = None


class EasyDeLRenderRequest(EasyDeLValidateRequest):
    """Request body for ``POST /api/v1/easydel/render``."""

    tracking: dict[str, tp.Any] | None = None
    workflow_meta: dict[str, tp.Any] | None = None
    resolve_refs: bool = False


class _WorkflowMutableBase(EasyDeLValidateRequest):
    mode: EasyDeLWorkflowMode | None = None
    tracking: dict[str, tp.Any] | None = None
    labels: dict[str, str] | None = None
    change_note: str = Field(default="", max_length=512)


class WorkflowCreateRequest(_WorkflowMutableBase):
    """Request body for ``POST /api/v1/workflows``."""

    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=4000)
    tags: list[str] = Field(default_factory=list, max_length=32)
    visibility: WorkflowVisibility = WorkflowVisibility.PRIVATE
    shared_with: list[str] = Field(default_factory=list, max_length=64)


class WorkflowUpdateRequest(_WorkflowMutableBase):
    """Request body for ``PATCH /api/v1/workflows/{workflow_id}``."""

    expected_version: int | None = Field(default=None, ge=1)
    name: str | None = Field(default=None, min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=4000)
    tags: list[str] | None = Field(default=None, max_length=32)
    visibility: WorkflowVisibility | None = None
    shared_with: list[str] | None = Field(default=None, max_length=64)
    archived: bool | None = None
    re_resolve_refs: bool = False


class WorkflowForkRequest(_ScopedBody):
    """Request body for ``POST /api/v1/workflows/{workflow_id}/fork``."""

    target_org_id: str | None = Field(default=None, min_length=1, max_length=128)
    target_project_id: str | None = Field(default=None, min_length=1, max_length=128)
    source_version: int | None = Field(default=None, ge=1)
    name: str | None = Field(default=None, min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=4000)
    visibility: WorkflowVisibility | None = None
    preserve_allowed_secret_mounts: bool = False


class _PlacementOverrideBody(_ScopedBody):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    fleet: str | None = Field(default=None, min_length=1, max_length=128)
    shape: str | None = Field(default=None, min_length=1, max_length=128)
    pods: int | None = Field(default=None, ge=1, le=256)
    zone: str | None = Field(default=None, min_length=1, max_length=128)
    tpu_chips: TpuChipRequest | None = None
    priority_band: PriorityBand | None = None
    estimated_duration_seconds: int | None = Field(default=None, ge=60)
    experiment_id: str | None = Field(default=None, max_length=128)
    secret_mounts_override: dict[str, str] | None = None


class WorkflowLaunchRequest(_PlacementOverrideBody):
    """Request body for ``POST /api/v1/workflows/{workflow_id}/launch``."""

    version: int | None = Field(default=None, ge=1)
    config_overrides: dict[str, tp.Any] | None = None
    hook_inputs_overrides: dict[str, dict[str, tp.Any]] | None = None
    ref_override: str | None = Field(default=None, min_length=1, max_length=128)


class EvalLiveEndpointRequest(StrictModel):
    """Live eSurge / OpenAI-compatible endpoint target for evaluation kickoff."""

    openai_url: str = Field(min_length=1, max_length=512)
    anthropic_url: str | None = Field(default=None, min_length=1, max_length=512)
    served_model: str = Field(min_length=1, max_length=256)
    api_key_secret_mount: str | None = Field(default=None, min_length=1, max_length=256)


class EvalOptionsRequest(StrictModel):
    """Optional evaluation execution parameters forwarded to ``eLargeModel.eval()``."""

    max_tokens: int | None = Field(default=None, ge=1, le=2_097_152)
    reasoning_effort: str | None = Field(default=None, min_length=1, max_length=64)
    k: int | None = Field(default=None, ge=1, le=256)
    temperature: float | None = Field(default=None, ge=0.0, le=5.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    concurrency: int | None = Field(default=None, ge=1, le=1024)
    agent: str | None = Field(default=None, min_length=1, max_length=128)
    claude_max_output_tokens: int | None = Field(default=None, ge=1, le=2_097_152)
    max_retries: int | None = Field(default=None, ge=0, le=100)
    num_fewshot: int | None = Field(default=None, ge=0, le=100)
    limit: int | None = Field(default=None, ge=1, le=1_000_000)
    output_dir: str | None = Field(default=None, min_length=1, max_length=512)


class EvalKickoffRequest(_PlacementOverrideBody):
    """Request body for ``POST /api/v1/workflows/eval-kickoff``."""

    inference_workflow_id: str | None = Field(default=None, min_length=1, max_length=64)
    inference_version: int | None = Field(default=None, ge=1)
    training_output: TrainingOutputApproval | None = None
    live_endpoint: EvalLiveEndpointRequest | None = None
    benchmarks: list[str] = Field(min_length=1, max_length=64)
    eval_options: EvalOptionsRequest | None = None
    runtime: dict[str, tp.Any] | None = None
    run_group: str | None = Field(default=None, max_length=128)
    run_tags: list[str] | None = Field(default=None, max_length=32)
    save_as_workflow: bool = False
    visibility: WorkflowVisibility = WorkflowVisibility.PRIVATE


def _etag_matches(if_none_match: str | None, etag_value: str) -> bool:
    if not if_none_match:
        return False
    quoted = f'"{etag_value}"'
    return any(c.strip() in {"*", quoted, etag_value, f"W/{quoted}"} for c in if_none_match.split(","))


def _run_identity(run: dict[str, tp.Any] | None) -> tuple[str | None, str | None]:
    if run is None:
        return None, None
    rid, st = run.get("run_id"), run.get("status")
    return (rid if isinstance(rid, str) and rid else None), (st if isinstance(st, str) and st else None)


_EVAL_COPY_FIELDS = tuple(
    "workload_id name state submitted_by fleet shape pods spend_usd duration_seconds "
    "inference_workflow_id inference_workflow_name workflow_id model".split()
)
_LAUNCH_COPY_FIELDS = ("workload_state", "workload_spend_usd", "workload_duration_seconds", "workload_cell_id")
_SUMMARY_COPY_FIELDS = (
    "latest_workload_state",
    "latest_workload_id",
    "has_extensions",
    "packages_count",
    "hooks_count",
    "can_manage",
)


def _launch_payload(row: WorkflowLaunchEnrichment, runs: tp.Mapping[str, dict[str, tp.Any]]) -> dict[str, tp.Any]:
    run = runs.get(row.launch.workload_id)
    run_id, run_status = _run_identity(run)
    tracker_metrics: dict[str, tp.Any] | None = None
    if run is not None:
        raw = run.get("latest_metrics") or run.get("summary")
        tracker_metrics = tp.cast(dict[str, tp.Any], sanitize_json_value(raw)) if isinstance(raw, dict) else {}
    return {
        "launch": row.launch.model_dump(mode="json"),
        **{f: getattr(row, f) for f in _LAUNCH_COPY_FIELDS},
        "tracker_run_id": run_id,
        "tracker_run_status": run_status,
        "tracker_metrics": tracker_metrics,
    }


def _primary_metric_by_benchmark() -> dict[str, str]:
    from eyvan.assistant_knowledge import get_full_catalog

    raw = get_full_catalog().get("benchmarks")
    if not isinstance(raw, list):
        return {}
    return {
        e["id"]: e["primary_metric"]
        for e in raw
        if isinstance(e, dict)
        and isinstance(e.get("id"), str)
        and e["id"]
        and isinstance(e.get("primary_metric"), str)
        and e["primary_metric"]
    }


def _extract_eval_live_metrics(
    raw_metrics: tp.Mapping[str, tp.Any], *, primary_metric_by_bench: tp.Mapping[str, str]
) -> dict[str, dict[str, int | float | str | None]]:
    grouped: dict[str, dict[str, int | float | str | None]] = {}
    for key, raw_val in raw_metrics.items():
        if not isinstance(key, str) or not key.startswith("eval/"):
            continue
        bench, sep, metric = key[5:].partition("/")
        if not (sep and bench and metric):
            continue
        val: int | float | str | None = (
            None
            if isinstance(raw_val, bool)
            else (raw_val if isinstance(raw_val, (int, float, str)) or raw_val is None else str(raw_val))
        )
        grouped.setdefault(bench, {})[metric] = val
    for bench, metrics in grouped.items():
        if "tok_per_s" not in metrics and "agg_tok_per_s" in metrics:
            metrics["tok_per_s"] = metrics["agg_tok_per_s"]
        if metrics.get("score") is None:
            primary = primary_metric_by_bench.get(bench)
            cands = (primary, *_SCORE_FALLBACK_KEYS) if primary else _SCORE_FALLBACK_KEYS
            for cand in cands:
                if isinstance(cval := metrics.get(cand), (int, float)) and not isinstance(cval, bool):
                    metrics["score"] = cval
                    break
    return grouped


def _evaluation_summary_payload(
    row: EvaluationRunRow, runs: tp.Mapping[str, dict[str, tp.Any]], *, primary_metric_by_bench: tp.Mapping[str, str]
) -> dict[str, tp.Any]:
    run = runs.get(row.workload_id)
    run_id, run_status = _run_identity(run)
    merged: dict[str, tp.Any] = {}
    if run is not None:
        for field in ("summary", "latest_metrics"):
            if isinstance(block := run.get(field), dict):
                merged.update(block)
    raw_metrics = tp.cast(dict[str, tp.Any], sanitize_json_value(merged)) if merged else {}
    live_metrics = _extract_eval_live_metrics(raw_metrics, primary_metric_by_bench=primary_metric_by_bench)
    return {
        **{f: getattr(row, f) for f in _EVAL_COPY_FIELDS},
        "created_at": row.created_at.isoformat(),
        "benchmarks": list(row.benchmarks) if row.benchmarks else sorted(live_metrics.keys()),
        "tracker_run_id": run_id,
        "tracker_run_status": run_status,
        "live_metrics": live_metrics,
        "raw_metrics": raw_metrics,
    }


async def _workload_tracker_run(
    app: FastAPI,
    settings: EyvanSettings,
    service: ControlPlaneService,
    store: CollaborationStore | None,
    *,
    principal: Principal,
    org_id: str,
    project_id: str,
    workload_id: str,
    generation: int,
    visible: Sequence[dict[str, tp.Any]],
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, tp.Any] | None:
    """Bind a unique, single-attempt tracker aggregate to this workload generation.

    The producer emits EYVAN_ATTEMPT, not generation. Both summary and latest_metrics
    aggregate across attempts, so even the latest attempt's topology cannot make a
    reused run's scores current. A fresh run's sole attempt needs a frozen topology
    after retry; only generation one's legacy attempt-one binding needs no topology.
    """
    candidates = [
        run
        for run in visible
        if (run.get("workload_id") or run.get("run_id")) == workload_id
        and (run.get("org_id", org_id), run.get("project_id", project_id)) == (org_id, project_id)
    ]
    if not candidates:
        return None
    try:
        workload = await service.get_workload(principal, workload_id, for_status=True)
    except (AuthorizationError, NotFoundError):
        return None
    if (workload.org_id, workload.project_id, workload.generation) != (org_id, project_id, generation):
        return None
    matched = []
    for candidate in candidates:
        rid = candidate.get("run_id")
        if not isinstance(rid, str) or not rid or candidate.get("workload_conflict", False) is not False:
            return None
        run = await fetch_visible_workload_run(
            app,
            settings,
            service,
            store,
            principal=principal,
            org_id=org_id,
            project_id=project_id,
            workload_id=workload_id,
            run_id=rid,
            transport=transport,
        )
        # An unreadable candidate leaves uniqueness unproven, not permission to pick another.
        if run is None or run.get("workload_conflict", False) is not False:
            return None
        attempts = run.get("attempt_list")
        if (
            type(run.get("attempts")) is not int
            or not isinstance(attempts, list)
            or not attempts
            or len(attempts) != run["attempts"]
        ):
            return None
        numbers = set()
        for entry in attempts:
            number = entry.get("attempt") if isinstance(entry, dict) else None
            if type(number) is not int or not 1 <= number <= MAX_ATTEMPT or number in numbers:
                return None
            numbers.add(number)
        if len(numbers) > 1:
            # Only a complete history strictly before the active attempt can be
            # ruled out. Never use a mixed aggregate, even alongside a fresh run.
            if max(numbers) < workload.attempt:
                continue
            return None
        attempt = attempts[0]["attempt"]
        # Do not let an explicit conflicting annotation fall back to the legacy path.
        if any(
            "generation" in source and (type(source["generation"]) is not int or source["generation"] != generation)
            for source in (run, attempts[0])
        ):
            continue
        async with service._read_session() as tx:
            topology = await tx.get_workload_topology(workload_id, attempt)
        if topology is not None and topology.generation != generation:
            continue
        legacy = generation == 1 and attempt == 1 and workload.attempt in (0, 1)
        if not legacy and not (
            topology is not None and attempt == workload.attempt and run.get("workload_id") == workload_id
        ):
            continue
        matched.append(run)
    return matched[0] if len(matched) == 1 else None


async def _workload_list_enrichment(
    app: FastAPI,
    settings: EyvanSettings,
    service: ControlPlaneService,
    store: CollaborationStore | None,
    *,
    principal: Principal,
    org_id: str,
    project_id: str,
    generations: tp.Mapping[str, int],
    transport: httpx.AsyncBaseTransport | None,
) -> tuple[dict[str, dict[str, tp.Any]], set[str]]:
    """Bound the entire page's sequential list and detail requests, never sampling candidates."""
    runs: dict[str, dict[str, object]] = {}
    unavailable = set(generations)
    if not generations:
        return runs, unavailable
    remaining = _EVALUATION_LIST_TRACKER_BUDGET

    async def snapshot(workload_id: str | None = None):
        nonlocal remaining
        remaining -= 1
        return await fetch_enriched_runs(
            app,
            settings,
            service,
            store,
            principal=principal,
            org_id=org_id,
            project_id=project_id,
            workload_id=workload_id,
            limit=32 if workload_id else 500,
            require_complete=True if workload_id else "raise",
            transport=transport,
        )

    try:
        async with asyncio.timeout(_EVALUATION_LIST_TIMEOUT_S):
            try:
                ok, _, _, project_runs = await snapshot()
                if not ok:
                    return runs, unavailable
            except TruncatedRunPage:
                project_runs = None
            for wid, generation in generations.items():
                if project_runs is None:
                    if remaining <= 0:
                        break
                    ok, _, _, candidates = await snapshot(wid)
                    if not ok:
                        continue
                else:
                    candidates = [r for r in project_runs if (r.get("workload_id") or r.get("run_id")) == wid]
                if len(candidates) > remaining:
                    continue
                remaining -= len(candidates)
                run = await _workload_tracker_run(
                    app,
                    settings,
                    service,
                    store,
                    principal=principal,
                    org_id=org_id,
                    project_id=project_id,
                    workload_id=wid,
                    generation=generation,
                    visible=candidates,
                    transport=transport,
                )
                if run is not None:
                    runs[wid] = run
                unavailable.discard(wid)
    except TimeoutError:
        # Preserve completed rows; unfinished rows retain the explicit unavailable marker.
        pass
    return runs, unavailable


async def evaluation_detail(
    app: FastAPI,
    settings: EyvanSettings,
    service: ControlPlaneService,
    store: CollaborationStore | None,
    *,
    principal: Principal,
    org_id: str,
    project_id: str,
    workload_id: str,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, tp.Any]:
    """Resolve authoritative status before optional, visibility-filtered tracker enrichment."""
    row = await service.get_evaluation_run(principal, org_id=org_id, project_id=project_id, workload_id=workload_id)
    ok, unavailable, _, visible = await fetch_enriched_runs(
        app,
        settings,
        service,
        store,
        principal=principal,
        org_id=org_id,
        project_id=project_id,
        workload_id=workload_id,
        require_complete=True,
        transport=transport,
    )
    run = await _workload_tracker_run(
        app,
        settings,
        service,
        store,
        principal=principal,
        org_id=org_id,
        project_id=project_id,
        workload_id=workload_id,
        generation=row.generation,
        visible=visible,
        transport=transport,
    )
    runs = {workload_id: run} if run else {}
    result = _evaluation_summary_payload(row, runs, primary_metric_by_bench=_primary_metric_by_benchmark())
    result["tracker"] = "available" if ok else ("unavailable" if unavailable else "unconfigured")
    result["launch_id"] = row.launch_id
    result["generation"] = row.generation
    result["inference_version"] = row.inference_version
    result["missing_benchmarks"] = [
        bench
        for bench in result["benchmarks"]
        if finite_number(result["live_metrics"].get(bench, {}).get("score")) is None
    ]
    return result


def register_workflow_routes(
    app: FastAPI,
    *,
    settings: EyvanSettings,
    service: ControlPlaneService,
    collaboration_store: CollaborationStore | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """Mount all ``/api/v1/easydel/*``, ``/api/v1/workflows/*``, and ``/api/v1/evaluations`` HTTP routes."""

    def _collab_store(request: Request) -> CollaborationStore | None:
        return collaboration_store or getattr(request.app.state, "collaboration_store", None)

    def _require_any_permission(principal: Principal) -> None:
        if not has_any_active_permission(service.authorizer, principal):
            raise AuthorizationError(f"{principal.subject!r} holds no active Eyvan permissions")

    def _apply_replay(response: Response, replayed: bool) -> None:
        if replayed:
            response.status_code = status.HTTP_200_OK
            response.headers["Idempotent-Replay"] = "true"

    async def _serialize_launches(
        request: Request, *, principal: Principal, org_id: str, project_id: str, rows: Sequence[WorkflowLaunchEnrichment]
    ) -> list[dict[str, tp.Any]]:
        if not rows:
            return []
        runs, _ = await _workload_list_enrichment(
            app,
            settings,
            service,
            _collab_store(request),
            principal=principal,
            org_id=org_id,
            project_id=project_id,
            generations={r.launch.workload_id: r.workload_generation for r in rows if r.workload_generation is not None},
            transport=transport,
        )
        return [_launch_payload(row, runs) for row in rows]

    @app.get("/api/v1/easydel/catalog", tags=["easydel", "workflows"])
    async def get_easydel_catalog(request: Request, response: Response, principal: _Principal) -> tp.Any:
        from eyvan.assistant_knowledge import catalog_sha256, get_full_catalog

        _require_any_permission(principal)
        etag = catalog_sha256()
        hdrs = {"ETag": f'"{etag}"', "Cache-Control": "private, max-age=300"}
        if _etag_matches(request.headers.get("If-None-Match"), etag):
            return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers=hdrs)
        response.headers.update(hdrs)
        return get_full_catalog()

    @app.get("/api/v1/easydel/trainers/{trainer_id}", tags=["easydel", "workflows"])
    async def get_easydel_trainer(trainer_id: str, principal: _Principal) -> dict[str, tp.Any]:
        from eyvan.assistant_knowledge import UnknownTrainerError, get_trainer_schema

        _require_any_permission(principal)
        try:
            return get_trainer_schema(trainer_id)
        except UnknownTrainerError as exc:
            raise NotFoundError(str(exc)) from exc

    @app.post("/api/v1/easydel/validate", tags=["easydel", "workflows"])
    async def validate_easydel_config(body: EasyDeLValidateRequest, principal: _Principal) -> dict[str, tp.Any]:
        return await service.validate_easydel_workflow(principal, **model_fields(body))

    @app.post("/api/v1/easydel/render", tags=["easydel", "workflows"])
    async def render_easydel_config(body: EasyDeLRenderRequest, principal: _Principal) -> dict[str, tp.Any]:
        return await service.render_easydel_workflow(principal, **model_fields(body))

    @app.get("/api/v1/workflows", tags=["workflows"])
    async def list_workflows(
        principal: _Principal,
        org_id: OptScopeQuery = None,
        project_id: OptScopeQuery = None,
        scope: tp.Literal["all", "mine", "shared", "team"] = Query(default="all"),
        mode: str | None = Query(default=None, max_length=64),
        trainer_type: str | None = Query(default=None, max_length=96),
        tag: str | None = Query(default=None, max_length=64),
        owner: str | None = Query(default=None, max_length=256),
        forked_from_id: str | None = Query(default=None, max_length=32),
        include_archived: bool = Query(default=False),
        q: str | None = Query(default=None, max_length=256),
        limit: int = Query(default=50, ge=1, le=200),
        cursor: str | None = Query(default=None, max_length=256),
    ) -> dict[str, tp.Any]:
        items, total, next_cursor = await service.list_workflows(
            principal,
            org_id=org_id,
            project_id=project_id,
            scope=scope,
            mode=mode,
            trainer_type=trainer_type,
            tag=tag,
            owner=owner,
            forked_from_id=forked_from_id,
            include_archived=include_archived,
            q=q,
            limit=limit,
            cursor=cursor,
        )
        return {
            "items": [
                {**item.workflow.model_dump(mode="json"), **{f: getattr(item, f) for f in _SUMMARY_COPY_FIELDS}}
                for item in items
            ],
            "total": total,
            "next_cursor": next_cursor,
        }

    @app.post("/api/v1/workflows", status_code=status.HTTP_201_CREATED, tags=["workflows"])
    async def create_workflow(body: WorkflowCreateRequest, principal: _Principal) -> dict[str, tp.Any]:
        kw = model_fields(body)
        kw["org_id"], kw["project_id"] = (
            body.org_id or DEFAULT_DEVELOPMENT_SCOPE,
            body.project_id or DEFAULT_DEVELOPMENT_SCOPE,
        )
        wf, rev = await service.create_workflow(principal, **kw)
        return {"workflow": _dump(wf), "revision": _dump(rev)}

    @app.post("/api/v1/workflows/eval-kickoff/preview", tags=["evaluations", "workflows"])
    async def preview_evaluation(
        body: EvalKickoffRequest,
        response: Response,
        principal: _Principal,
        review_id: tp.Annotated[str | None, Header(alias="X-Eyvan-Review-Id", pattern="^[a-f0-9]{32}$")] = None,
    ) -> dict[str, object]:
        """Screen one scoped REST kickoff; never echo endpoint, credentials, config or command."""
        from eyvan.server.api.mcp_routes import McpToolError
        from eyvan.server.api.mcp_workflows import evaluation_preflight

        try:
            # REST kickoff supports custom tasks and project-authorized local endpoints.
            report = await evaluation_preflight(service, principal, body, require_approved_endpoint=False)
        except McpToolError as exc:
            raise HTTPException(exc.status or 400, "Invalid evaluation preflight request") from None
        except AuthorizationError:
            raise AuthorizationError("Evaluation preflight is not permitted") from None
        except InputError:
            raise InputError("Invalid evaluation inputs or policy constraints") from None
        response.headers["Cache-Control"] = "no-store"
        return {**report, "org_id": body.org_id, "project_id": body.project_id, "review_id": review_id}

    @app.post("/api/v1/workflows/eval-kickoff", status_code=status.HTTP_201_CREATED, tags=["evaluations", "workflows"])
    async def kickoff_evaluation(
        body: EvalKickoffRequest, response: Response, principal: _Principal, idempotency_key: OptIdempotencyHeader = None
    ) -> dict[str, tp.Any]:
        kw = model_fields(body)
        if body.inference_workflow_id is None:
            kw["org_id"], kw["project_id"] = (
                body.org_id or DEFAULT_DEVELOPMENT_SCOPE,
                body.project_id or DEFAULT_DEVELOPMENT_SCOPE,
            )
        kw["live_endpoint"] = (
            body.live_endpoint.model_dump(exclude_none=True) if body.live_endpoint is not None else None
        )
        kw["eval_options"] = body.eval_options.model_dump(exclude_none=True) if body.eval_options is not None else None
        wl, wf, launch, eval_cfg, benches, replayed = await service.kickoff_evaluation(
            principal, idempotency_key=idempotency_key, **kw
        )
        _apply_replay(response, replayed)
        return {
            "workload": _dump(wl),
            "workflow": _dump(wf) if wf is not None else None,
            "launch": _dump(launch) if launch is not None else None,
            "eval_config": eval_cfg,
            "benchmarks": benches,
        }

    @app.get("/api/v1/evaluations", tags=["evaluations"])
    async def list_evaluations(
        request: Request,
        principal: _Principal,
        org_id: OptScopeQuery = None,
        project_id: OptScopeQuery = None,
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, tp.Any]:
        r_org, r_proj = org_id or DEFAULT_DEVELOPMENT_SCOPE, project_id or DEFAULT_DEVELOPMENT_SCOPE
        rows, total = await service.list_evaluation_runs(principal, org_id=r_org, project_id=r_proj, limit=limit)
        runs, unavailable = await _workload_list_enrichment(
            app,
            settings,
            service,
            _collab_store(request),
            principal=principal,
            org_id=r_org,
            project_id=r_proj,
            generations={row.workload_id: row.generation for row in rows},
            transport=transport,
        )
        primary = _primary_metric_by_benchmark()
        items = []
        for row in rows:
            item = _evaluation_summary_payload(row, runs, primary_metric_by_bench=primary)
            if row.workload_id in unavailable:
                item["tracker"] = "unavailable"
            items.append(item)
        return {"items": items, "total": total}

    @app.get("/api/v1/evaluations/{workload_id}", tags=["evaluations"])
    async def get_evaluation(
        workload_id: SafePathId,
        request: Request,
        principal: _Principal,
        org_id: OptScopeQuery = None,
        project_id: OptScopeQuery = None,
    ) -> dict[str, tp.Any]:
        return await evaluation_detail(
            app,
            settings,
            service,
            _collab_store(request),
            principal=principal,
            org_id=org_id or DEFAULT_DEVELOPMENT_SCOPE,
            project_id=project_id or DEFAULT_DEVELOPMENT_SCOPE,
            workload_id=workload_id,
            transport=transport,
        )

    @app.get("/api/v1/workflows/{workflow_id}", tags=["workflows"])
    async def get_workflow(
        workflow_id: str,
        request: Request,
        principal: _Principal,
        org_id: OptScopeQuery = None,
        project_id: OptScopeQuery = None,
    ) -> dict[str, tp.Any]:
        d = await service.get_workflow_detail(principal, workflow_id, org_id=org_id, project_id=project_id)
        launches = await _serialize_launches(
            request,
            principal=principal,
            org_id=d.workflow.org_id,
            project_id=d.workflow.project_id,
            rows=d.recent_launches,
        )
        return {
            "workflow": _dump(d.workflow),
            "latest_revision": _dump(d.latest_revision),
            "can_manage": d.can_manage,
            "fork_parent": d.fork_parent,
            "forks": d.forks,
            "recent_launches": launches,
        }

    @app.patch("/api/v1/workflows/{workflow_id}", tags=["workflows"])
    async def update_workflow(workflow_id: str, body: WorkflowUpdateRequest, principal: _Principal) -> dict[str, tp.Any]:
        provided = body.model_fields_set
        updates: dict[str, tp.Any] = {f: getattr(body, f) if f in provided else _UNSET for f in _WF_UPDATE_UNSET_FIELDS}
        wf, rev, created = await service.update_workflow(
            principal,
            workflow_id,
            org_id=body.org_id,
            project_id=body.project_id,
            expected_version=body.expected_version,
            change_note=body.change_note,
            re_resolve_refs=body.re_resolve_refs,
            **updates,
        )
        return {"workflow": _dump(wf), "revision": _dump(rev), "created_new_revision": created}

    @app.delete("/api/v1/workflows/{workflow_id}", tags=["workflows"])
    async def delete_workflow(
        workflow_id: str,
        principal: _Principal,
        org_id: OptScopeQuery = None,
        project_id: OptScopeQuery = None,
        hard: bool = Query(default=False),
    ) -> dict[str, tp.Any]:
        deleted_id, archived, deleted = await service.delete_workflow(
            principal, workflow_id, org_id=org_id, project_id=project_id, hard=hard
        )
        return {"workflow_id": deleted_id, "archived": archived, "deleted": deleted}

    @app.get("/api/v1/workflows/{workflow_id}/revisions", tags=["workflows"])
    async def list_workflow_revisions(
        workflow_id: str, principal: _Principal, org_id: OptScopeQuery = None, project_id: OptScopeQuery = None
    ) -> dict[str, tp.Any]:
        wf, revs = await service.list_workflow_revisions(principal, workflow_id, org_id=org_id, project_id=project_id)
        return {
            "workflow_id": wf.id,
            "revisions": [
                {
                    "version": rev.version,
                    "author": rev.author,
                    "change_note": rev.change_note,
                    "content_sha256": rev.content_sha256,
                    "created_at": rev.created_at.isoformat(),
                    "packages_count": len(rev.runtime.extra_packages),
                    "hooks_count": len(rev.runtime.python_hooks),
                }
                for rev in revs
            ],
        }

    @app.get("/api/v1/workflows/{workflow_id}/revisions/{version}", tags=["workflows"])
    async def get_workflow_revision(
        workflow_id: str,
        version: int,
        principal: _Principal,
        org_id: OptScopeQuery = None,
        project_id: OptScopeQuery = None,
    ) -> dict[str, tp.Any]:
        wf, rev = await service.get_workflow_revision(
            principal, workflow_id, version, org_id=org_id, project_id=project_id
        )
        return {"workflow_id": wf.id, "revision": _dump(rev)}

    @app.get("/api/v1/workflows/{workflow_id}/diff", tags=["workflows"])
    async def diff_workflow(
        workflow_id: str,
        principal: _Principal,
        org_id: OptScopeQuery = None,
        project_id: OptScopeQuery = None,
        from_version: int | None = Query(default=None, ge=1),
        to_version: int | None = Query(default=None, ge=1),
        against: str | None = Query(default=None, max_length=32),
    ) -> dict[str, tp.Any]:
        return await service.diff_workflow(
            principal,
            workflow_id,
            org_id=org_id,
            project_id=project_id,
            from_version=from_version,
            to_version=to_version,
            against=against,
        )

    @app.post("/api/v1/workflows/{workflow_id}/fork", status_code=status.HTTP_201_CREATED, tags=["workflows"])
    async def fork_workflow(
        workflow_id: str, principal: _Principal, body: WorkflowForkRequest | None = None
    ) -> dict[str, tp.Any]:
        wf, rev = await service.fork_workflow(principal, workflow_id, **model_fields(body or WorkflowForkRequest()))
        return {"workflow": _dump(wf), "revision": _dump(rev)}

    @app.post("/api/v1/workflows/{workflow_id}/launch", status_code=status.HTTP_201_CREATED, tags=["workflows"])
    async def launch_workflow(
        workflow_id: str,
        response: Response,
        principal: _Principal,
        body: WorkflowLaunchRequest | None = None,
        idempotency_key: OptIdempotencyHeader = None,
    ) -> dict[str, tp.Any]:
        launch, wl, replayed = await service.launch_workflow(
            principal, workflow_id, idempotency_key=idempotency_key, **model_fields(body or WorkflowLaunchRequest())
        )
        _apply_replay(response, replayed)
        return {"launch": _dump(launch), "workload": _dump(wl)}

    @app.get("/api/v1/workflows/{workflow_id}/launches", tags=["workflows"])
    async def list_workflow_launches(
        workflow_id: str,
        request: Request,
        principal: _Principal,
        org_id: OptScopeQuery = None,
        project_id: OptScopeQuery = None,
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, tp.Any]:
        wf, rows = await service.list_workflow_launches(
            principal, workflow_id, org_id=org_id, project_id=project_id, limit=limit
        )
        return {
            "workflow_id": wf.id,
            "launches": await _serialize_launches(
                request, principal=principal, org_id=wf.org_id, project_id=wf.project_id, rows=rows
            ),
        }


__all__ = (
    "EasyDeLRenderRequest",
    "EasyDeLValidateRequest",
    "EvalKickoffRequest",
    "EvalLiveEndpointRequest",
    "EvalOptionsRequest",
    "WorkflowCreateRequest",
    "WorkflowForkRequest",
    "WorkflowLaunchRequest",
    "WorkflowUpdateRequest",
    "register_workflow_routes",
)
