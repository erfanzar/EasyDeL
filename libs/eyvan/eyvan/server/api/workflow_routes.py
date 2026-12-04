# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""FastAPI routes for EasyDeL schema discovery, validation, rendering, and saved workflows."""

from __future__ import annotations

import typing as tp
from collections.abc import Sequence

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field

from eyvan.assistant_knowledge import (
    UnknownTrainerError,
    catalog_sha256,
    get_full_catalog,
    get_trainer_schema,
)
from eyvan.config import EyvanSettings
from eyvan.records import (
    EasyDeLWorkflowMode,
    Principal,
    PriorityBand,
    TpuChipRequest,
    WorkflowVisibility,
)
from eyvan.sdk.contexts import DEFAULT_ORG_ID, DEFAULT_PROJECT_ID
from eyvan.server.api.auth import authenticated_principal
from eyvan.server.api.tracking_proxy import (
    enrich_runs_snapshot,
    sanitize_json_value,
    tracker_get_json,
)
from eyvan.server.service._workflow_helpers import (
    _UNSET,
    EvaluationRunRow,
    WorkflowLaunchEnrichment,
    WorkflowSummaryItem,
    has_any_active_permission,
)
from eyvan.server.service.collaboration import CollaborationStore
from eyvan.server.service.errors import AuthorizationError, NotFoundError

if tp.TYPE_CHECKING:
    from eyvan.server.service.control_plane import ControlPlaneService

#: Module-level dependency alias required for postponed annotations in FastAPI.
_Principal = tp.Annotated[Principal, Depends(authenticated_principal)]


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EasyDeLValidateRequest(_Body):
    """Request body for ``POST /api/v1/easydel/validate``."""

    org_id: str | None = Field(default=None, min_length=1, max_length=128)
    project_id: str | None = Field(default=None, min_length=1, max_length=128)
    elarge_config: dict[str, tp.Any] | None = None
    elarge_yaml: str | None = Field(default=None, max_length=262_144)
    runtime: dict[str, tp.Any] | None = None
    hardware: dict[str, tp.Any] | None = None
    environment: dict[str, str] | None = None
    secret_mounts: dict[str, str] | None = None


class EasyDeLRenderRequest(_Body):
    """Request body for ``POST /api/v1/easydel/render``."""

    org_id: str | None = Field(default=None, min_length=1, max_length=128)
    project_id: str | None = Field(default=None, min_length=1, max_length=128)
    elarge_config: dict[str, tp.Any] | None = None
    elarge_yaml: str | None = Field(default=None, max_length=262_144)
    runtime: dict[str, tp.Any] | None = None
    hardware: dict[str, tp.Any] | None = None
    tracking: dict[str, tp.Any] | None = None
    environment: dict[str, str] | None = None
    secret_mounts: dict[str, str] | None = None
    workflow_meta: dict[str, tp.Any] | None = None
    resolve_refs: bool = False


class WorkflowCreateRequest(_Body):
    """Request body for ``POST /api/v1/workflows``."""

    org_id: str | None = Field(default=None, min_length=1, max_length=128)
    project_id: str | None = Field(default=None, min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=4000)
    mode: EasyDeLWorkflowMode | None = None
    tags: list[str] = Field(default_factory=list, max_length=32)
    visibility: WorkflowVisibility = WorkflowVisibility.PRIVATE
    shared_with: list[str] = Field(default_factory=list, max_length=64)
    elarge_config: dict[str, tp.Any] | None = None
    elarge_yaml: str | None = Field(default=None, max_length=262_144)
    runtime: dict[str, tp.Any] | None = None
    hardware: dict[str, tp.Any] | None = None
    tracking: dict[str, tp.Any] | None = None
    environment: dict[str, str] | None = None
    secret_mounts: dict[str, str] | None = None
    labels: dict[str, str] | None = None
    change_note: str = Field(default="", max_length=512)


class WorkflowUpdateRequest(_Body):
    """Request body for ``PATCH /api/v1/workflows/{workflow_id}``."""

    org_id: str | None = Field(default=None, min_length=1, max_length=128)
    project_id: str | None = Field(default=None, min_length=1, max_length=128)
    expected_version: int | None = Field(default=None, ge=1)
    name: str | None = Field(default=None, min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=4000)
    mode: EasyDeLWorkflowMode | None = None
    tags: list[str] | None = Field(default=None, max_length=32)
    visibility: WorkflowVisibility | None = None
    shared_with: list[str] | None = Field(default=None, max_length=64)
    archived: bool | None = None
    elarge_config: dict[str, tp.Any] | None = None
    elarge_yaml: str | None = Field(default=None, max_length=262_144)
    runtime: dict[str, tp.Any] | None = None
    hardware: dict[str, tp.Any] | None = None
    tracking: dict[str, tp.Any] | None = None
    environment: dict[str, str] | None = None
    secret_mounts: dict[str, str] | None = None
    labels: dict[str, str] | None = None
    change_note: str = Field(default="", max_length=512)
    re_resolve_refs: bool = False


class WorkflowForkRequest(_Body):
    """Request body for ``POST /api/v1/workflows/{workflow_id}/fork``."""

    org_id: str | None = Field(default=None, min_length=1, max_length=128)
    project_id: str | None = Field(default=None, min_length=1, max_length=128)
    target_org_id: str | None = Field(default=None, min_length=1, max_length=128)
    target_project_id: str | None = Field(default=None, min_length=1, max_length=128)
    source_version: int | None = Field(default=None, ge=1)
    name: str | None = Field(default=None, min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=4000)
    visibility: WorkflowVisibility | None = None
    preserve_allowed_secret_mounts: bool = False


class WorkflowLaunchRequest(_Body):
    """Request body for ``POST /api/v1/workflows/{workflow_id}/launch``."""

    org_id: str | None = Field(default=None, min_length=1, max_length=128)
    project_id: str | None = Field(default=None, min_length=1, max_length=128)
    version: int | None = Field(default=None, ge=1)
    name: str | None = Field(default=None, min_length=1, max_length=200)
    fleet: str | None = Field(default=None, min_length=1, max_length=128)
    shape: str | None = Field(default=None, min_length=1, max_length=128)
    pods: int | None = Field(default=None, ge=1, le=256)
    zone: str | None = Field(default=None, min_length=1, max_length=128)
    tpu_chips: TpuChipRequest | None = None
    priority_band: PriorityBand | None = None
    estimated_duration_seconds: int | None = Field(default=None, ge=60)
    experiment_id: str | None = Field(default=None, max_length=128)
    config_overrides: dict[str, tp.Any] | None = None
    hook_inputs_overrides: dict[str, dict[str, tp.Any]] | None = None
    ref_override: str | None = Field(default=None, min_length=1, max_length=128)
    secret_mounts_override: dict[str, str] | None = None


class EvalLiveEndpointRequest(_Body):
    """Live eSurge / OpenAI-compatible endpoint target for evaluation kickoff."""

    openai_url: str = Field(min_length=1, max_length=512)
    anthropic_url: str | None = Field(default=None, min_length=1, max_length=512)
    served_model: str = Field(min_length=1, max_length=256)
    api_key_secret_mount: str | None = Field(default=None, min_length=1, max_length=256)


class EvalOptionsRequest(_Body):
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


class EvalKickoffRequest(_Body):
    """Request body for ``POST /api/v1/workflows/eval-kickoff``."""

    org_id: str | None = Field(default=None, min_length=1, max_length=128)
    project_id: str | None = Field(default=None, min_length=1, max_length=128)
    name: str | None = Field(default=None, min_length=1, max_length=200)
    inference_workflow_id: str | None = Field(default=None, min_length=1, max_length=64)
    inference_version: int | None = Field(default=None, ge=1)
    live_endpoint: EvalLiveEndpointRequest | None = None
    benchmarks: list[str] = Field(min_length=1, max_length=64)
    eval_options: EvalOptionsRequest | None = None
    fleet: str | None = Field(default=None, min_length=1, max_length=128)
    shape: str | None = Field(default=None, min_length=1, max_length=128)
    pods: int | None = Field(default=None, ge=1, le=256)
    zone: str | None = Field(default=None, min_length=1, max_length=128)
    tpu_chips: TpuChipRequest | None = None
    priority_band: PriorityBand | None = None
    estimated_duration_seconds: int | None = Field(default=None, ge=60)
    runtime: dict[str, tp.Any] | None = None
    experiment_id: str | None = Field(default=None, max_length=128)
    run_group: str | None = Field(default=None, max_length=128)
    run_tags: list[str] | None = Field(default=None, max_length=32)
    save_as_workflow: bool = False
    visibility: WorkflowVisibility = WorkflowVisibility.PRIVATE
    secret_mounts_override: dict[str, str] | None = None


def _summary_payload(item: WorkflowSummaryItem) -> dict[str, tp.Any]:
    return {
        **item.workflow.model_dump(mode="json"),
        "latest_workload_state": item.latest_workload_state,
        "latest_workload_id": item.latest_workload_id,
        "has_extensions": item.has_extensions,
        "packages_count": item.packages_count,
        "hooks_count": item.hooks_count,
        "can_manage": item.can_manage,
    }


def _etag_matches(if_none_match: str | None, etag_value: str) -> bool:
    if not if_none_match:
        return False
    quoted = f'"{etag_value}"'
    for candidate in if_none_match.split(","):
        cleaned = candidate.strip()
        if cleaned == "*" or cleaned == quoted or cleaned == etag_value or cleaned == f"W/{quoted}":
            return True
    return False


async def _fetch_tracker_runs_by_workload(
    app: FastAPI,
    settings: EyvanSettings,
    service: ControlPlaneService,
    store: CollaborationStore | None,
    *,
    principal: Principal,
    org_id: str,
    project_id: str,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, dict[str, tp.Any]]:
    """Best-effort lookup of visible ``eyvan-tracker`` runs keyed by ``workload_id``."""

    try:
        status_code, payload = await tracker_get_json(
            app,
            settings,
            "/api/v1/tracking/runs",
            [("org_id", org_id), ("project_id", project_id), ("limit", 500)],
            transport=transport,
        )
    except HTTPException as exc:
        if exc.status_code in {502, 503}:
            return {}
        raise
    if status_code != 200 or not isinstance(payload, dict) or not isinstance(payload.get("runs"), list):
        return {}

    _, visible = await enrich_runs_snapshot(
        payload["runs"],
        service=service,
        store=store,
        principal=principal,
        org_id=org_id,
        project_id=project_id,
    )
    by_workload: dict[str, dict[str, tp.Any]] = {}
    for run in visible:
        wid = run.get("workload_id")
        if isinstance(wid, str) and wid and wid not in by_workload:
            by_workload[wid] = run
        rid = run.get("run_id")
        if isinstance(rid, str) and rid and rid not in by_workload:
            by_workload[rid] = run
    return by_workload


def _launch_payload(
    row: WorkflowLaunchEnrichment,
    runs_by_workload: tp.Mapping[str, dict[str, tp.Any]],
) -> dict[str, tp.Any]:
    run = runs_by_workload.get(row.launch.workload_id)
    tracker_run_id: str | None = None
    tracker_run_status: str | None = None
    tracker_metrics: dict[str, tp.Any] | None = None
    if run is not None:
        raw_id = run.get("run_id")
        tracker_run_id = str(raw_id) if isinstance(raw_id, str) and raw_id else None
        raw_status = run.get("status")
        tracker_run_status = str(raw_status) if isinstance(raw_status, str) and raw_status else None
        raw_metrics = run.get("latest_metrics")
        if not isinstance(raw_metrics, dict) or not raw_metrics:
            raw_metrics = run.get("summary")
        if isinstance(raw_metrics, dict):
            tracker_metrics = tp.cast(dict[str, tp.Any], sanitize_json_value(raw_metrics))
        else:
            tracker_metrics = {}
    return {
        "launch": row.launch.model_dump(mode="json"),
        "workload_state": row.workload_state,
        "workload_spend_usd": row.workload_spend_usd,
        "workload_duration_seconds": row.workload_duration_seconds,
        "workload_cell_id": row.workload_cell_id,
        "tracker_run_id": tracker_run_id,
        "tracker_run_status": tracker_run_status,
        "tracker_metrics": tracker_metrics,
    }


_SCORE_FALLBACK_KEYS: tuple[str, ...] = (
    "avg_at_k",
    "pass_rate",
    "pass_at_k",
    "acc_norm",
    "acc",
    "exact_match",
)


def _primary_metric_by_benchmark() -> dict[str, str]:
    catalog = get_full_catalog()
    raw_benchmarks = catalog.get("benchmarks")
    mapping: dict[str, str] = {}
    if isinstance(raw_benchmarks, list):
        for entry in raw_benchmarks:
            if not isinstance(entry, dict):
                continue
            bench_id = entry.get("id")
            primary = entry.get("primary_metric")
            if isinstance(bench_id, str) and isinstance(primary, str) and bench_id and primary:
                mapping[bench_id] = primary
    return mapping


def _extract_eval_live_metrics(
    raw_metrics: tp.Mapping[str, tp.Any],
    *,
    primary_metric_by_bench: tp.Mapping[str, str],
) -> dict[str, dict[str, int | float | str | None]]:
    """Group ``eval/<bench>/<metric>`` tracker entries by benchmark ID."""

    grouped: dict[str, dict[str, int | float | str | None]] = {}
    for key, raw_val in raw_metrics.items():
        if not isinstance(key, str) or not key.startswith("eval/"):
            continue
        rest = key[5:]
        bench, sep, metric = rest.partition("/")
        if not sep or not bench or not metric:
            continue
        if isinstance(raw_val, bool):
            val: int | float | str | None = None
        elif isinstance(raw_val, (int, float, str)) or raw_val is None:
            val = raw_val
        else:
            val = str(raw_val)
        grouped.setdefault(bench, {})[metric] = val

    for bench, metrics in grouped.items():
        if "tok_per_s" not in metrics and "agg_tok_per_s" in metrics:
            metrics["tok_per_s"] = metrics["agg_tok_per_s"]
        if "score" not in metrics or metrics["score"] is None:
            candidates: list[str] = []
            primary = primary_metric_by_bench.get(bench)
            if primary:
                candidates.append(primary)
            candidates.extend(_SCORE_FALLBACK_KEYS)
            for candidate in candidates:
                cval = metrics.get(candidate)
                if isinstance(cval, (int, float)) and not isinstance(cval, bool):
                    metrics["score"] = cval
                    break
    return grouped


def _evaluation_summary_payload(
    row: EvaluationRunRow,
    runs_by_workload: tp.Mapping[str, dict[str, tp.Any]],
    *,
    primary_metric_by_bench: tp.Mapping[str, str],
) -> dict[str, tp.Any]:
    run = runs_by_workload.get(row.workload_id)
    tracker_run_id: str | None = None
    tracker_run_status: str | None = None
    raw_metrics: dict[str, tp.Any] = {}
    if run is not None:
        raw_id = run.get("run_id")
        tracker_run_id = str(raw_id) if isinstance(raw_id, str) and raw_id else None
        raw_status = run.get("status")
        tracker_run_status = str(raw_status) if isinstance(raw_status, str) and raw_status else None
        merged: dict[str, tp.Any] = {}
        summary_block = run.get("summary")
        if isinstance(summary_block, dict):
            merged.update(summary_block)
        latest_block = run.get("latest_metrics")
        if isinstance(latest_block, dict):
            merged.update(latest_block)
        if merged:
            raw_metrics = tp.cast(dict[str, tp.Any], sanitize_json_value(merged))

    live_metrics = _extract_eval_live_metrics(raw_metrics, primary_metric_by_bench=primary_metric_by_bench)
    benchmarks = list(row.benchmarks) if row.benchmarks else sorted(live_metrics.keys())
    return {
        "workload_id": row.workload_id,
        "name": row.name,
        "state": row.state,
        "submitted_by": row.submitted_by,
        "fleet": row.fleet,
        "shape": row.shape,
        "pods": row.pods,
        "created_at": row.created_at.isoformat(),
        "spend_usd": row.spend_usd,
        "duration_seconds": row.duration_seconds,
        "inference_workflow_id": row.inference_workflow_id,
        "inference_workflow_name": row.inference_workflow_name,
        "workflow_id": row.workflow_id,
        "benchmarks": benchmarks,
        "tracker_run_id": tracker_run_id,
        "tracker_run_status": tracker_run_status,
        "live_metrics": live_metrics,
        "raw_metrics": raw_metrics,
    }


def register_workflow_routes(
    app: FastAPI,
    *,
    settings: EyvanSettings,
    service: ControlPlaneService,
    collaboration_store: CollaborationStore | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """Mount all ``/api/v1/easydel/*`` and ``/api/v1/workflows/*`` HTTP routes."""

    def _collab_store(request: Request) -> CollaborationStore | None:
        return collaboration_store or getattr(request.app.state, "collaboration_store", None)

    async def _serialize_launches(
        request: Request,
        *,
        principal: Principal,
        org_id: str,
        project_id: str,
        rows: Sequence[WorkflowLaunchEnrichment],
    ) -> list[dict[str, tp.Any]]:
        if not rows:
            return []
        runs_by_workload = await _fetch_tracker_runs_by_workload(
            app,
            settings,
            service,
            _collab_store(request),
            principal=principal,
            org_id=org_id,
            project_id=project_id,
            transport=transport,
        )
        return [_launch_payload(row, runs_by_workload) for row in rows]

    # --------------------------------------------------------------- EasyDeL static catalog & dry-run

    @app.get("/api/v1/easydel/catalog", tags=["easydel", "workflows"])
    async def get_easydel_catalog(
        request: Request,
        response: Response,
        principal: _Principal,
    ) -> tp.Any:
        """Return the complete static EasyDeL eLarge & trainer catalog with SHA-256 ETag."""

        if not has_any_active_permission(service.authorizer, principal):
            raise AuthorizationError(f"{principal.subject!r} holds no active Eyvan permissions")
        etag = catalog_sha256()
        quoted_etag = f'"{etag}"'
        if _etag_matches(request.headers.get("If-None-Match"), etag):
            return Response(
                status_code=status.HTTP_304_NOT_MODIFIED,
                headers={"ETag": quoted_etag, "Cache-Control": "private, max-age=300"},
            )
        response.headers["ETag"] = quoted_etag
        response.headers["Cache-Control"] = "private, max-age=300"
        return get_full_catalog()

    @app.get("/api/v1/easydel/trainers/{trainer_id}", tags=["easydel", "workflows"])
    async def get_easydel_trainer(trainer_id: str, principal: _Principal) -> dict[str, tp.Any]:
        """Return the complete untruncated field and constraint schema for one EasyDeL trainer."""

        if not has_any_active_permission(service.authorizer, principal):
            raise AuthorizationError(f"{principal.subject!r} holds no active Eyvan permissions")
        try:
            return get_trainer_schema(trainer_id)
        except UnknownTrainerError as exc:
            raise NotFoundError(str(exc)) from exc

    @app.post("/api/v1/easydel/validate", tags=["easydel", "workflows"])
    async def validate_easydel_config(
        body: EasyDeLValidateRequest,
        principal: _Principal,
    ) -> dict[str, tp.Any]:
        """Validate an EasyDeL eLarge configuration, runtime extensions, sharding, and secrets."""

        return await service.validate_easydel_workflow(
            principal,
            org_id=body.org_id,
            project_id=body.project_id,
            elarge_config=body.elarge_config,
            elarge_yaml=body.elarge_yaml,
            runtime=body.runtime,
            hardware=body.hardware,
            environment=body.environment,
            secret_mounts=body.secret_mounts,
        )

    @app.post("/api/v1/easydel/render", tags=["easydel", "workflows"])
    async def render_easydel_config(
        body: EasyDeLRenderRequest,
        principal: _Principal,
    ) -> dict[str, tp.Any]:
        """Dry-run render an EasyDeL workflow into YAML, launcher Python, and shell command."""

        return await service.render_easydel_workflow(
            principal,
            org_id=body.org_id,
            project_id=body.project_id,
            elarge_config=body.elarge_config,
            elarge_yaml=body.elarge_yaml,
            runtime=body.runtime,
            hardware=body.hardware,
            tracking=body.tracking,
            environment=body.environment,
            secret_mounts=body.secret_mounts,
            workflow_meta=body.workflow_meta,
            resolve_refs=body.resolve_refs,
        )

    # --------------------------------------------------------------- Workflows CRUD, diff, fork & launch

    @app.get("/api/v1/workflows", tags=["workflows"])
    async def list_workflows(
        principal: _Principal,
        org_id: str | None = Query(default=None, min_length=1, max_length=128),
        project_id: str | None = Query(default=None, min_length=1, max_length=128),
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
        """List saved EasyDeL workflows visible to the authenticated principal."""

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
            "items": [_summary_payload(item) for item in items],
            "total": total,
            "next_cursor": next_cursor,
        }

    @app.post("/api/v1/workflows", status_code=status.HTTP_201_CREATED, tags=["workflows"])
    async def create_workflow(
        body: WorkflowCreateRequest,
        principal: _Principal,
    ) -> dict[str, tp.Any]:
        """Validate and create a new saved EasyDeL workflow with immutable revision 1."""

        workflow, revision = await service.create_workflow(
            principal,
            org_id=body.org_id or DEFAULT_ORG_ID,
            project_id=body.project_id or DEFAULT_PROJECT_ID,
            name=body.name,
            description=body.description,
            mode=body.mode,
            tags=body.tags,
            visibility=body.visibility,
            shared_with=body.shared_with,
            elarge_config=body.elarge_config,
            elarge_yaml=body.elarge_yaml,
            runtime=body.runtime,
            hardware=body.hardware,
            tracking=body.tracking,
            environment=body.environment,
            secret_mounts=body.secret_mounts,
            labels=body.labels,
            change_note=body.change_note,
        )
        return {
            "workflow": workflow.model_dump(mode="json"),
            "revision": revision.model_dump(mode="json"),
        }

    @app.post("/api/v1/workflows/eval-kickoff", status_code=status.HTTP_201_CREATED, tags=["evaluations", "workflows"])
    async def kickoff_evaluation(
        body: EvalKickoffRequest,
        response: Response,
        principal: _Principal,
        idempotency_key: tp.Annotated[
            str | None, Header(alias="Idempotency-Key", min_length=1, max_length=200)
        ] = None,
    ) -> dict[str, tp.Any]:
        """Launch an EasyDeL evaluation workload from a saved inference workflow or live endpoint."""

        resolved_org = body.org_id if body.inference_workflow_id is not None else (body.org_id or DEFAULT_ORG_ID)
        resolved_project = (
            body.project_id if body.inference_workflow_id is not None else (body.project_id or DEFAULT_PROJECT_ID)
        )
        workload, saved_workflow, saved_launch, eval_config, benchmarks, replayed = await service.kickoff_evaluation(
            principal,
            org_id=resolved_org,
            project_id=resolved_project,
            name=body.name,
            inference_workflow_id=body.inference_workflow_id,
            inference_version=body.inference_version,
            live_endpoint=(
                body.live_endpoint.model_dump(exclude_none=True) if body.live_endpoint is not None else None
            ),
            benchmarks=body.benchmarks,
            eval_options=(
                body.eval_options.model_dump(exclude_none=True) if body.eval_options is not None else None
            ),
            fleet=body.fleet,
            shape=body.shape,
            pods=body.pods,
            zone=body.zone,
            tpu_chips=body.tpu_chips,
            priority_band=body.priority_band,
            estimated_duration_seconds=body.estimated_duration_seconds,
            runtime=body.runtime,
            experiment_id=body.experiment_id,
            run_group=body.run_group,
            run_tags=body.run_tags,
            save_as_workflow=body.save_as_workflow,
            visibility=body.visibility,
            secret_mounts_override=body.secret_mounts_override,
            idempotency_key=idempotency_key,
        )
        if replayed:
            response.status_code = status.HTTP_200_OK
            response.headers["Idempotent-Replay"] = "true"
        return {
            "workload": workload.model_dump(mode="json"),
            "workflow": saved_workflow.model_dump(mode="json") if saved_workflow is not None else None,
            "launch": saved_launch.model_dump(mode="json") if saved_launch is not None else None,
            "eval_config": eval_config,
            "benchmarks": benchmarks,
        }

    @app.get("/api/v1/evaluations", tags=["evaluations"])
    async def list_evaluations(
        request: Request,
        principal: _Principal,
        org_id: str | None = Query(default=None, min_length=1, max_length=128),
        project_id: str | None = Query(default=None, min_length=1, max_length=128),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, tp.Any]:
        """List evaluation runs enriched with live per-benchmark metrics from eyvan-tracker."""

        resolved_org = org_id or DEFAULT_ORG_ID
        resolved_project = project_id or DEFAULT_PROJECT_ID
        rows, total = await service.list_evaluation_runs(
            principal,
            org_id=resolved_org,
            project_id=resolved_project,
            limit=limit,
        )
        runs_by_workload = (
            await _fetch_tracker_runs_by_workload(
                app,
                settings,
                service,
                _collab_store(request),
                principal=principal,
                org_id=resolved_org,
                project_id=resolved_project,
                transport=transport,
            )
            if rows
            else {}
        )
        primary_metric_by_bench = _primary_metric_by_benchmark()
        return {
            "items": [
                _evaluation_summary_payload(
                    row,
                    runs_by_workload,
                    primary_metric_by_bench=primary_metric_by_bench,
                )
                for row in rows
            ],
            "total": total,
        }

    @app.get("/api/v1/workflows/{workflow_id}", tags=["workflows"])
    async def get_workflow(
        workflow_id: str,
        request: Request,
        principal: _Principal,
        org_id: str | None = Query(default=None, min_length=1, max_length=128),
        project_id: str | None = Query(default=None, min_length=1, max_length=128),
    ) -> dict[str, tp.Any]:
        """Fetch one visible workflow with its latest revision, lineage, and recent launches."""

        detail = await service.get_workflow_detail(
            principal,
            workflow_id,
            org_id=org_id,
            project_id=project_id,
        )
        recent_launches = await _serialize_launches(
            request,
            principal=principal,
            org_id=detail.workflow.org_id,
            project_id=detail.workflow.project_id,
            rows=detail.recent_launches,
        )
        return {
            "workflow": detail.workflow.model_dump(mode="json"),
            "latest_revision": detail.latest_revision.model_dump(mode="json"),
            "can_manage": detail.can_manage,
            "fork_parent": detail.fork_parent,
            "forks": detail.forks,
            "recent_launches": recent_launches,
        }

    @app.patch("/api/v1/workflows/{workflow_id}", tags=["workflows"])
    async def update_workflow(
        workflow_id: str,
        body: WorkflowUpdateRequest,
        principal: _Principal,
    ) -> dict[str, tp.Any]:
        """Update workflow metadata/sharing in place or append a validated new revision."""

        provided = body.model_fields_set

        def _arg(field_name: str) -> tp.Any:
            return getattr(body, field_name) if field_name in provided else _UNSET

        workflow, revision, created_new_revision = await service.update_workflow(
            principal,
            workflow_id,
            org_id=body.org_id,
            project_id=body.project_id,
            expected_version=body.expected_version,
            name=_arg("name"),
            description=_arg("description"),
            mode=_arg("mode"),
            tags=_arg("tags"),
            visibility=_arg("visibility"),
            shared_with=_arg("shared_with"),
            archived=_arg("archived"),
            elarge_config=_arg("elarge_config"),
            elarge_yaml=_arg("elarge_yaml"),
            runtime=_arg("runtime"),
            hardware=_arg("hardware"),
            tracking=_arg("tracking"),
            environment=_arg("environment"),
            secret_mounts=_arg("secret_mounts"),
            labels=_arg("labels"),
            change_note=body.change_note,
            re_resolve_refs=body.re_resolve_refs,
        )
        return {
            "workflow": workflow.model_dump(mode="json"),
            "revision": revision.model_dump(mode="json"),
            "created_new_revision": created_new_revision,
        }

    @app.delete("/api/v1/workflows/{workflow_id}", tags=["workflows"])
    async def delete_workflow(
        workflow_id: str,
        principal: _Principal,
        org_id: str | None = Query(default=None, min_length=1, max_length=128),
        project_id: str | None = Query(default=None, min_length=1, max_length=128),
        hard: bool = Query(default=False),
    ) -> dict[str, tp.Any]:
        """Soft-archive a workflow by default, or hard-delete when ``hard=true`` and unlaunched."""

        deleted_id, archived, deleted = await service.delete_workflow(
            principal,
            workflow_id,
            org_id=org_id,
            project_id=project_id,
            hard=hard,
        )
        return {
            "workflow_id": deleted_id,
            "archived": archived,
            "deleted": deleted,
        }

    @app.get("/api/v1/workflows/{workflow_id}/revisions", tags=["workflows"])
    async def list_workflow_revisions(
        workflow_id: str,
        principal: _Principal,
        org_id: str | None = Query(default=None, min_length=1, max_length=128),
        project_id: str | None = Query(default=None, min_length=1, max_length=128),
    ) -> dict[str, tp.Any]:
        """List immutable revision metadata entries for one visible workflow."""

        workflow, revisions = await service.list_workflow_revisions(
            principal,
            workflow_id,
            org_id=org_id,
            project_id=project_id,
        )
        return {
            "workflow_id": workflow.id,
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
                for rev in revisions
            ],
        }

    @app.get("/api/v1/workflows/{workflow_id}/revisions/{version}", tags=["workflows"])
    async def get_workflow_revision(
        workflow_id: str,
        version: int,
        principal: _Principal,
        org_id: str | None = Query(default=None, min_length=1, max_length=128),
        project_id: str | None = Query(default=None, min_length=1, max_length=128),
    ) -> dict[str, tp.Any]:
        """Fetch the complete immutable snapshot for one workflow revision."""

        workflow, revision = await service.get_workflow_revision(
            principal,
            workflow_id,
            version,
            org_id=org_id,
            project_id=project_id,
        )
        return {
            "workflow_id": workflow.id,
            "revision": revision.model_dump(mode="json"),
        }

    @app.get("/api/v1/workflows/{workflow_id}/diff", tags=["workflows"])
    async def diff_workflow(
        workflow_id: str,
        principal: _Principal,
        org_id: str | None = Query(default=None, min_length=1, max_length=128),
        project_id: str | None = Query(default=None, min_length=1, max_length=128),
        from_version: int | None = Query(default=None, ge=1),
        to_version: int | None = Query(default=None, ge=1),
        against: str | None = Query(default=None, max_length=32),
    ) -> dict[str, tp.Any]:
        """Compute structured semantic diff and unified YAML diff across revisions or fork parent."""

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
        workflow_id: str,
        principal: _Principal,
        body: WorkflowForkRequest | None = None,
    ) -> dict[str, tp.Any]:
        """Fork one visible workflow revision into a new workflow owned by the caller."""

        req = body or WorkflowForkRequest()
        workflow, revision = await service.fork_workflow(
            principal,
            workflow_id,
            org_id=req.org_id,
            project_id=req.project_id,
            target_org_id=req.target_org_id,
            target_project_id=req.target_project_id,
            source_version=req.source_version,
            name=req.name,
            description=req.description,
            visibility=req.visibility,
            preserve_allowed_secret_mounts=req.preserve_allowed_secret_mounts,
        )
        return {
            "workflow": workflow.model_dump(mode="json"),
            "revision": revision.model_dump(mode="json"),
        }

    @app.post("/api/v1/workflows/{workflow_id}/launch", status_code=status.HTTP_201_CREATED, tags=["workflows"])
    async def launch_workflow(
        workflow_id: str,
        response: Response,
        principal: _Principal,
        body: WorkflowLaunchRequest | None = None,
        idempotency_key: tp.Annotated[
            str | None, Header(alias="Idempotency-Key", min_length=1, max_length=200)
        ] = None,
    ) -> dict[str, tp.Any]:
        """Launch or rerun a workflow revision under the launcher's Principal and policy."""

        req = body or WorkflowLaunchRequest()
        launch, workload, replayed = await service.launch_workflow(
            principal,
            workflow_id,
            org_id=req.org_id,
            project_id=req.project_id,
            version=req.version,
            name=req.name,
            fleet=req.fleet,
            shape=req.shape,
            pods=req.pods,
            zone=req.zone,
            tpu_chips=req.tpu_chips,
            priority_band=req.priority_band,
            estimated_duration_seconds=req.estimated_duration_seconds,
            experiment_id=req.experiment_id,
            config_overrides=req.config_overrides,
            hook_inputs_overrides=req.hook_inputs_overrides,
            ref_override=req.ref_override,
            secret_mounts_override=req.secret_mounts_override,
            idempotency_key=idempotency_key,
        )
        if replayed:
            response.status_code = status.HTTP_200_OK
            response.headers["Idempotent-Replay"] = "true"
        return {
            "launch": launch.model_dump(mode="json"),
            "workload": workload.model_dump(mode="json"),
        }

    @app.get("/api/v1/workflows/{workflow_id}/launches", tags=["workflows"])
    async def list_workflow_launches(
        workflow_id: str,
        request: Request,
        principal: _Principal,
        org_id: str | None = Query(default=None, min_length=1, max_length=128),
        project_id: str | None = Query(default=None, min_length=1, max_length=128),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, tp.Any]:
        """List launch history for one visible workflow joined with workload and tracker runs."""

        workflow, rows = await service.list_workflow_launches(
            principal,
            workflow_id,
            org_id=org_id,
            project_id=project_id,
            limit=limit,
        )
        launches = await _serialize_launches(
            request,
            principal=principal,
            org_id=workflow.org_id,
            project_id=workflow.project_id,
            rows=rows,
        )
        return {
            "workflow_id": workflow.id,
            "launches": launches,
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
