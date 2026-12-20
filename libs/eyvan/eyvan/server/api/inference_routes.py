# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""FastAPI routes for Eyvan managed inference management, worker callbacks, and unified OpenAI/Anthropic routing."""

from __future__ import annotations

import json
import statistics
import time
import typing as tp

from fastapi import Depends, FastAPI, Header, Query, Request, Response, status
from fastapi.responses import JSONResponse

from eyvan.config import EyvanSettings
from eyvan.records import (
    HostInterruptionNotice,
    InferenceDecisionRecord,
    InferenceDeploymentRecord,
    InferenceDeploymentState,
    InferenceReplicaRecord,
    InferenceReplicaState,
    InferenceRouterPolicy,
    Principal,
    utcnow,
)
from eyvan.server.api._http import extract_bearer_token, fast_json_response, model_fields, verify_workload_capability
from eyvan.server.api.auth import authenticated_principal, interactive_principal
from eyvan.server.api.inference_proxy import InferenceRouterRuntime, _format_error_response
from eyvan.server.api.inference_schemas import (
    DeploymentApprovalRequest,
    InferenceApiKeyResponse,
    InferenceApiKeyRotateRequest,
    InferenceDeploymentCreateRequest,
    InferenceDeploymentCreateResponse,
    InferenceDeploymentDetailResponse,
    InferenceDeploymentListItem,
    InferenceDeploymentResponse,
    InferenceDeploymentScaleRequest,
    InferenceDeploymentUpdateRequest,
    InferenceFleetAggregate,
    InferenceReplicaDrainRequest,
    InferenceReplicaInterruptionRequest,
    InferenceTelemetryPoint,
    LifecycleApprovalRequest,
)
from eyvan.server.service._inference_helpers import can_manage_inference_deployment, can_view_inference_deployment
from eyvan.server.service.errors import ConflictError

if tp.TYPE_CHECKING:
    from eyvan.server.service.control_plane import ControlPlaneService

_Principal = tp.Annotated[Principal, Depends(authenticated_principal)]
_Interactive = tp.Annotated[Principal, Depends(interactive_principal)]
_WorkloadToken = tp.Annotated[str, Header(alias="X-Eyvan-Workload-Token", min_length=1)]
_STATE_TO_FIELD = {
    InferenceReplicaState.READY: "ready_replicas",
    InferenceReplicaState.WARMING: "warming_replicas",
    InferenceReplicaState.PROVISIONING: "provisioning_replicas",
    InferenceReplicaState.PREEMPTION_WARN: "preemption_warn_replicas",
    InferenceReplicaState.DRAINING: "draining_replicas",
}
_PROXY_ENDPOINTS: tuple[tuple[str, str, str], ...] = (
    ("/v1/chat/completions", "openai", "proxy_chat_completions"),
    ("/v1/completions", "openai", "proxy_completions"),
    ("/v1/responses", "openai", "proxy_responses"),
    ("/v1/messages", "anthropic", "proxy_anthropic_messages"),
    ("/v1/messages/count_tokens", "anthropic", "proxy_anthropic_count_tokens"),
)


_METRIC_PAIRS = (
    ("kv_cache_utilization", "mean_kv_utilization"),
    ("engine_cache_hit_rate", "mean_prefix_hit_rate"),
    ("ttft_ms_ewma", "mean_ttft_ms"),
    ("tpot_ms_ewma", "mean_tpot_ms"),
)


def _compute_fleet_aggregate(replicas: tp.Sequence[InferenceReplicaRecord]) -> InferenceFleetAggregate:
    counts = dict.fromkeys(_STATE_TO_FIELD.values(), 0)
    running = waiting = 0
    tps = 0.0
    buckets: dict[str, list[float]] = {out_k: [] for _, out_k in _METRIC_PAIRS}
    for r in replicas:
        if (field := _STATE_TO_FIELD.get(r.state)) is None:
            continue
        counts[field] += 1
        t = r.telemetry
        running += t.running_requests
        waiting += t.waiting_requests
        if t.tokens_per_second is not None:
            tps += t.tokens_per_second
        for attr, out_k in _METRIC_PAIRS:
            if (v := getattr(t, attr)) is not None:
                buckets[out_k].append(v)
    return InferenceFleetAggregate(
        **counts,
        total_running_requests=running,
        total_waiting_requests=waiting,
        total_tokens_per_second=round(tps, 2),
        **{k: statistics.fmean(vals) if vals else None for k, vals in buckets.items()},
    )


def _extract_presented_api_key(request: Request) -> str | None:
    return extract_bearer_token(request) or (request.headers.get("x-api-key", "").strip() or None)


async def _management_principal(request: Request) -> Principal:
    # As for research approval, only a standalone development plane may use dev headers.
    auth = request.app.state.authenticator
    if auth.settings.team_mode or auth.verifier is not None or "Authorization" in request.headers:
        return await interactive_principal(request)
    return await authenticated_principal(request)


_Manager = tp.Annotated[Principal, Depends(_management_principal)]


def register_inference_routes(
    app: FastAPI, *, settings: EyvanSettings, service: ControlPlaneService, router_runtime: InferenceRouterRuntime
) -> None:
    """Mount management, worker-token, and unified ``/inference/v1`` OpenAI/Anthropic routes."""
    del settings

    async def _verify_workload_token(request: Request, workload_id: str, token: str):
        return await verify_workload_capability(
            service.repository,
            getattr(request.app.state, "workload_capability", None),
            workload_id,
            token,
            missing_msg="workload capability signing is not configured on this plane",
            invalid_msg="invalid workload capability token",
        )

    async def _authenticate_data_plane(
        request: Request, *, deployment_ref: str | None, requested_model: str | None, api_format: str
    ) -> tuple[InferenceDeploymentRecord | None, list[InferenceDeploymentRecord], JSONResponse | None]:
        def _fail(
            sc: int, msg: str, et: str, visible: list[InferenceDeploymentRecord] | None = None
        ) -> tuple[None, list[InferenceDeploymentRecord], JSONResponse]:
            return (
                None,
                visible or [],
                _format_error_response(status_code=sc, message=msg, api_format=api_format, error_type=et),
            )

        if (presented := _extract_presented_api_key(request)) and (
            key_dep := await service.resolve_inference_deployment_by_api_key(presented)
        ) is not None:
            if deployment_ref and deployment_ref not in {key_dep.id, key_dep.slug}:
                return _fail(403, "this API key is scoped to a different inference deployment", "authentication_error")
            if (
                requested_model
                and not key_dep.engine_spec.matches_model(requested_model)
                and requested_model != key_dep.slug
            ):
                return _fail(
                    404,
                    f"model {requested_model!r} is not served by deployment {key_dep.slug!r} "
                    f"(serves {key_dep.engine_spec.effective_served_name!r})",
                    "invalid_request_error",
                )
            return key_dep, [key_dep], None

        try:
            principal = await authenticated_principal(request)
        except Exception:
            return _fail(401, "invalid or missing API key", "authentication_error")

        if deployment_ref:
            dep = await service.resolve_inference_deployment_for_routing(deployment_ref=deployment_ref)
            if dep is None or not can_view_inference_deployment(service.authorizer, principal, dep):
                return _fail(404, f"inference deployment {deployment_ref!r} was not found", "not_found_error")
            return dep, [dep], None

        routable = [
            d
            for d in await service.list_routable_inference_deployments()
            if can_view_inference_deployment(service.authorizer, principal, d)
        ]
        if requested_model is None:
            return (routable[0] if len(routable) == 1 else None), routable, None
        matches = [d for d in routable if d.engine_spec.matches_model(requested_model) or d.slug == requested_model]
        if len(matches) == 1:
            return matches[0], routable, None
        if matches:
            return _fail(
                400, "ambiguous model; use /inference/<deployment_id>/v1/...", "invalid_request_error", routable
            )
        return _fail(
            404, f"no active inference deployment serves model {requested_model!r}", "not_found_error", routable
        )

    _P = "/api/v1/inference/deployments"

    @app.post("/api/v1/inference/deployment-approvals", status_code=201, tags=["inference"])
    async def approve_inference_deployment(
        body: DeploymentApprovalRequest, request: Request, response: Response, principal: _Interactive
    ) -> dict[str, object]:
        if body.expected_subject != principal.subject:
            raise ConflictError("Reviewer changed; refresh the dashboard before approving")
        response.headers["Cache-Control"] = "no-store"
        return await service.approve_inference_deployment(
            principal, body, credential_grants=request.state.credential_grants
        )

    @app.post("/api/v1/inference/lifecycle-approvals", status_code=201, tags=["inference"])
    async def approve_deployment_change(
        body: LifecycleApprovalRequest, request: Request, response: Response, principal: _Interactive
    ) -> dict[str, object]:
        if body.expected_subject != principal.subject:
            raise ConflictError("Reviewer changed; refresh the dashboard before approving")
        response.headers["Cache-Control"] = "no-store"
        return await service.approve_deployment_change(
            principal, body, credential_grants=request.state.credential_grants
        )

    @app.post(_P, response_model=InferenceDeploymentCreateResponse, status_code=201, tags=["inference"])
    async def create_inference_deployment(
        body: InferenceDeploymentCreateRequest, response: Response, principal: _Manager
    ) -> InferenceDeploymentCreateResponse:
        kw = model_fields(body)
        kw["router_policy"] = InferenceRouterPolicy.model_validate(body.router_policy) if body.router_policy else None
        dep, plaintext, replayed = await service.create_inference_deployment(principal, **kw)
        response.headers["Cache-Control"] = "no-store"
        if replayed:
            response.status_code = status.HTTP_200_OK
        return InferenceDeploymentCreateResponse(
            deployment=InferenceDeploymentResponse.from_record(dep, can_manage=True),
            api_key=plaintext,
            replayed=replayed,
            deployment_endpoint_path=f"/inference/{dep.slug}/v1",
        )

    @app.get(_P, response_model=list[InferenceDeploymentListItem], tags=["inference"])
    async def list_inference_deployments(
        principal: _Principal,
        org_id: str | None = Query(default=None),
        project_id: str | None = Query(default=None),
        state: InferenceDeploymentState | None = Query(default=None),
    ) -> list[InferenceDeploymentListItem]:
        deps = await service.list_inference_deployments(principal, org_id=org_id, project_id=project_id, state=state)
        items = []
        async with service._read_session() as tx:
            for d in deps:
                can_manage = can_manage_inference_deployment(service.authorizer, principal, d)
                items.append(
                    InferenceDeploymentListItem(
                        deployment=InferenceDeploymentResponse.from_record(d, can_manage=can_manage),
                        summary=_compute_fleet_aggregate(await tx.list_inference_replicas(d.id)),
                        deployment_endpoint_path=f"/inference/{d.slug}/v1",
                        can_manage=can_manage,
                    )
                )
        return items

    @app.get(f"{_P}/{{deployment_id}}", response_model=InferenceDeploymentDetailResponse, tags=["inference"])
    async def get_inference_deployment(
        deployment_id: str, principal: _Principal, decisions_limit: int = Query(default=50, ge=1, le=200)
    ) -> InferenceDeploymentDetailResponse:
        detail = await service.get_inference_deployment_detail(principal, deployment_id, decisions_limit=decisions_limit)
        hist = service.get_inference_telemetry_history(detail.deployment.id)
        return InferenceDeploymentDetailResponse(
            deployment=InferenceDeploymentResponse.from_record(detail.deployment, can_manage=detail.can_manage),
            summary=_compute_fleet_aggregate(detail.replicas),
            replicas=[
                r
                if detail.can_manage
                else r.model_copy(
                    update={
                        "endpoint_url": None,
                        "metrics_url": None,
                        "telemetry": r.telemetry.model_copy(update={"last_probe_error": None}),
                    }
                )
                for r in detail.replicas
            ],
            decisions=list(detail.decisions),
            telemetry_history=[InferenceTelemetryPoint.model_validate(item) for item in hist],
            deployment_endpoint_path=f"/inference/{detail.deployment.slug}/v1",
            can_manage=detail.can_manage,
        )

    @app.patch(f"{_P}/{{deployment_id}}", response_model=InferenceDeploymentResponse, tags=["inference"])
    async def update_inference_deployment(
        deployment_id: str, body: InferenceDeploymentUpdateRequest, principal: _Manager
    ) -> InferenceDeploymentRecord:
        kw = {k: v for k, v in model_fields(body).items() if v is not None}
        if "router_policy" in kw:
            kw["router_policy"] = InferenceRouterPolicy.model_validate(kw["router_policy"])
        return await service.update_inference_deployment(principal, deployment_id, **kw)

    @app.post(f"{_P}/{{deployment_id}}/scale", response_model=InferenceDeploymentResponse, tags=["inference"])
    async def scale_inference_deployment(
        deployment_id: str, body: InferenceDeploymentScaleRequest, principal: _Manager
    ) -> InferenceDeploymentRecord:
        return await service.scale_inference_deployment(principal, deployment_id, **model_fields(body))

    @app.post(f"{_P}/{{deployment_id}}/pause", response_model=InferenceDeploymentResponse, tags=["inference"])
    async def pause_inference_deployment(deployment_id: str, principal: _Manager) -> InferenceDeploymentRecord:
        return await service.pause_inference_deployment(principal, deployment_id)

    @app.post(f"{_P}/{{deployment_id}}/resume", response_model=InferenceDeploymentResponse, tags=["inference"])
    async def resume_inference_deployment(deployment_id: str, principal: _Manager) -> InferenceDeploymentRecord:
        return await service.resume_inference_deployment(principal, deployment_id)

    @app.delete(f"{_P}/{{deployment_id}}", status_code=204, tags=["inference"])
    async def delete_inference_deployment(deployment_id: str, principal: _Manager) -> Response:
        await service.delete_inference_deployment(principal, deployment_id)
        router_runtime.invalidate_deployment(deployment_id)
        return Response(status_code=204)

    def _key_resp(
        dep: InferenceDeploymentRecord, plaintext: str, prefix: str, response: Response
    ) -> InferenceApiKeyResponse:
        response.headers["Cache-Control"] = "no-store"
        return InferenceApiKeyResponse(
            deployment_id=dep.id, api_key=plaintext, api_key_prefix=prefix, rotated_at=dep.api_key_rotated_at
        )

    @app.post(f"{_P}/{{deployment_id}}/api-key/reveal", response_model=InferenceApiKeyResponse, tags=["inference"])
    async def reveal_inference_api_key(
        deployment_id: str, response: Response, principal: _Manager
    ) -> InferenceApiKeyResponse:
        dep = await service.get_inference_deployment(principal, deployment_id)
        plaintext, prefix = await service.reveal_inference_api_key(principal, deployment_id)
        return _key_resp(dep, plaintext, prefix, response)

    @app.post(f"{_P}/{{deployment_id}}/api-key/rotate", response_model=InferenceApiKeyResponse, tags=["inference"])
    async def rotate_inference_api_key(
        deployment_id: str, body: InferenceApiKeyRotateRequest, response: Response, principal: _Manager
    ) -> InferenceApiKeyResponse:
        dep, plaintext = await service.rotate_inference_api_key(principal, deployment_id, new_api_key=body.api_key)
        return _key_resp(dep, plaintext, dep.api_key_prefix, response)

    @app.post(
        f"{_P}/{{deployment_id}}/replicas/{{replica_id}}/drain",
        response_model=InferenceReplicaRecord,
        tags=["inference"],
    )
    async def drain_inference_replica(
        deployment_id: str, replica_id: str, body: InferenceReplicaDrainRequest, principal: _Manager
    ) -> InferenceReplicaRecord:
        updated = await service.drain_inference_replica(principal, deployment_id, replica_id, reason=body.reason)
        router_runtime.invalidate_replica(deployment_id, replica_id)
        return updated

    @app.get(f"{_P}/{{deployment_id}}/decisions", response_model=list[InferenceDecisionRecord], tags=["inference"])
    async def list_inference_decisions(
        deployment_id: str, principal: _Principal, limit: int = Query(default=50, ge=1, le=200)
    ) -> list[InferenceDecisionRecord]:
        return await service.list_inference_decisions(principal, deployment_id, limit=limit)

    @app.get("/api/v1/inference/replicas/{workload_id}/runtime-config", tags=["inference"], include_in_schema=False)
    async def replica_runtime_config(
        workload_id: str, request: Request, response: Response, token: _WorkloadToken
    ) -> dict[str, tp.Any]:
        wl = await _verify_workload_token(request, workload_id, token)
        response.headers["Cache-Control"] = "no-store"
        return await service.get_replica_runtime_config(workload=wl)

    @app.post(
        "/api/v1/inference/replicas/{workload_id}/interruption",
        response_model=InferenceReplicaRecord,
        tags=["inference"],
        include_in_schema=False,
    )
    async def replica_interruption_notice(
        workload_id: str, body: InferenceReplicaInterruptionRequest, request: Request, token: _WorkloadToken
    ) -> InferenceReplicaRecord:
        wl = await _verify_workload_token(request, workload_id, token)
        notice = HostInterruptionNotice(
            kind=body.kind,
            source=body.source,
            detected_at=body.detected_at or utcnow(),
            deadline_at=body.deadline_at,
            notice_window_s=body.notice_window_s,
            detail=body.detail,
        )
        return await service.record_replica_interruption(
            replica_id=wl.id, notice=notice, expected_workload_generation=wl.generation
        )

    async def _handle_models(request: Request, *, deployment_ref: str | None) -> Response:
        _, visible, err = await _authenticate_data_plane(
            request, deployment_ref=deployment_ref, requested_model=None, api_format="openai"
        )
        if err is not None:
            return err
        now_ts, out, seen = int(time.time()), [], set()
        for dep in visible:
            for mid in (dep.engine_spec.effective_served_name, *dep.engine_spec.model_aliases):
                if mid not in seen:
                    seen.add(mid)
                    out.append(
                        {
                            "id": mid,
                            "object": "model",
                            "created": int(dep.created_at.timestamp()) if dep.created_at else now_ts,
                            "owned_by": f"eyvan:{dep.org_id}/{dep.project_id}",
                            "eyvan_deployment_id": dep.id,
                            "eyvan_deployment_slug": dep.slug,
                            "eyvan_engine": dep.engine_spec.engine.value,
                        }
                    )
        return fast_json_response({"object": "list", "data": out})

    async def _handle_proxy(
        request: Request, *, deployment_ref: str | None, upstream_path: str, api_format: str
    ) -> Response:
        body_bytes = await request.body()
        body_json: dict[str, tp.Any] | None = None
        if body_bytes:
            try:
                decoded = json.loads(body_bytes)
                if isinstance(decoded, dict):
                    body_json = decoded
            except (UnicodeDecodeError, json.JSONDecodeError):
                return _format_error_response(
                    status_code=400,
                    message="request body must be valid JSON",
                    api_format=api_format,
                    error_type="invalid_request_error",
                )
        raw_model = body_json.get("model") if body_json else None
        req_model = raw_model.strip() or None if isinstance(raw_model, str) else None
        dep, _, err = await _authenticate_data_plane(
            request, deployment_ref=deployment_ref, requested_model=req_model, api_format=api_format
        )
        if err is not None:
            return err
        if dep is None:
            return _format_error_response(
                status_code=400,
                message="specify a 'model' matching an active inference deployment or target /inference/<slug>/v1/...",
                api_format=api_format,
                error_type="invalid_request_error",
            )
        return await router_runtime.route_and_proxy(
            request,
            deployment=dep,
            upstream_path=upstream_path,
            api_format=api_format,
            body_bytes=body_bytes,
            body_json=body_json,
        )

    async def _models_u(request: Request) -> Response:
        return await _handle_models(request, deployment_ref=None)

    async def _models_s(deployment_ref: str, request: Request) -> Response:
        return await _handle_models(request, deployment_ref=deployment_ref)

    app.add_api_route(
        "/inference/v1/models",
        _models_u,
        methods=["GET"],
        name="list_inference_models_unified",
        tags=["inference-proxy"],
    )
    app.add_api_route(
        "/inference/{deployment_ref}/v1/models",
        _models_s,
        methods=["GET"],
        name="list_inference_models_scoped",
        tags=["inference-proxy"],
    )

    for _upath, _fmt, _name in _PROXY_ENDPOINTS:

        def _reg(up: str = _upath, fmt: str = _fmt, base: str = _name) -> None:
            async def _u(request: Request) -> Response:
                return await _handle_proxy(request, deployment_ref=None, upstream_path=up, api_format=fmt)

            async def _s(deployment_ref: str, request: Request) -> Response:
                return await _handle_proxy(request, deployment_ref=deployment_ref, upstream_path=up, api_format=fmt)

            app.add_api_route(f"/inference{up}", _u, methods=["POST"], name=f"{base}_unified", tags=["inference-proxy"])
            app.add_api_route(
                f"/inference/{{deployment_ref}}{up}",
                _s,
                methods=["POST"],
                name=f"{base}_scoped",
                tags=["inference-proxy"],
            )

        _reg()


__all__ = ("register_inference_routes",)
