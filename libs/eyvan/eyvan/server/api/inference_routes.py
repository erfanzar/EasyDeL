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

from eyvan.artifacts.workload_capability import InvalidCapabilityToken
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
from eyvan.server.api.auth import authenticated_principal
from eyvan.server.api.inference_proxy import InferenceRouterRuntime, _format_error_response
from eyvan.server.api.inference_schemas import (
    InferenceApiKeyResponse,
    InferenceApiKeyRotateRequest,
    InferenceDeploymentCreateRequest,
    InferenceDeploymentCreateResponse,
    InferenceDeploymentDetailResponse,
    InferenceDeploymentListItem,
    InferenceDeploymentScaleRequest,
    InferenceDeploymentUpdateRequest,
    InferenceFleetAggregate,
    InferenceReplicaDrainRequest,
    InferenceReplicaInterruptionRequest,
    InferenceTelemetryPoint,
)
from eyvan.server.service._inference_helpers import can_manage_inference_deployment, can_view_inference_deployment
from eyvan.server.service.errors import AuthorizationError, ConflictError, NotFoundError

if tp.TYPE_CHECKING:
    from eyvan.server.service.control_plane import ControlPlaneService

_Principal = tp.Annotated[Principal, Depends(authenticated_principal)]


def _compute_fleet_aggregate(replicas: tp.Sequence[InferenceReplicaRecord]) -> InferenceFleetAggregate:
    ready = warming = provisioning = warn = draining = 0
    running_total = waiting_total = 0
    tps_total = 0.0
    kv_vals: list[float] = []
    hit_vals: list[float] = []
    ttft_vals: list[float] = []
    tpot_vals: list[float] = []

    for r in replicas:
        if r.state is InferenceReplicaState.READY:
            ready += 1
        elif r.state is InferenceReplicaState.WARMING:
            warming += 1
        elif r.state is InferenceReplicaState.PROVISIONING:
            provisioning += 1
        elif r.state is InferenceReplicaState.PREEMPTION_WARN:
            warn += 1
        elif r.state is InferenceReplicaState.DRAINING:
            draining += 1
        elif r.state in {InferenceReplicaState.REPLACING, InferenceReplicaState.TERMINATED}:
            continue

        t = r.telemetry
        running_total += t.running_requests
        waiting_total += t.waiting_requests
        if t.tokens_per_second is not None:
            tps_total += t.tokens_per_second
        if t.kv_cache_utilization is not None:
            kv_vals.append(t.kv_cache_utilization)
        if t.engine_cache_hit_rate is not None:
            hit_vals.append(t.engine_cache_hit_rate)
        if t.ttft_ms_ewma is not None:
            ttft_vals.append(t.ttft_ms_ewma)
        if t.tpot_ms_ewma is not None:
            tpot_vals.append(t.tpot_ms_ewma)

    return InferenceFleetAggregate(
        ready_replicas=ready,
        warming_replicas=warming,
        provisioning_replicas=provisioning,
        preemption_warn_replicas=warn,
        draining_replicas=draining,
        total_running_requests=running_total,
        total_waiting_requests=waiting_total,
        mean_kv_utilization=statistics.fmean(kv_vals) if kv_vals else None,
        total_tokens_per_second=round(tps_total, 2),
        mean_prefix_hit_rate=statistics.fmean(hit_vals) if hit_vals else None,
        mean_ttft_ms=statistics.fmean(ttft_vals) if ttft_vals else None,
        mean_tpot_ms=statistics.fmean(tpot_vals) if tpot_vals else None,
    )


def _extract_presented_api_key(request: Request) -> str | None:
    auth = request.headers.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        if token:
            return token
    x_api_key = request.headers.get("x-api-key", "").strip()
    return x_api_key or None


def register_inference_routes(
    app: FastAPI,
    *,
    settings: EyvanSettings,
    service: ControlPlaneService,
    router_runtime: InferenceRouterRuntime,
) -> None:
    """Mount management, worker-token, and unified ``/inference/v1`` OpenAI/Anthropic routes."""

    del settings

    async def _verify_workload_token(request: Request, workload_id: str, token: str):
        signer = getattr(request.app.state, "workload_capability", None)
        if signer is None:
            raise ConflictError("workload capability signing is not configured on this plane")
        async with service.repository.transaction() as tx:
            workload = await tx.get_workload(workload_id)
        if workload is None:
            raise NotFoundError(f"workload {workload_id!r} was not found")
        try:
            signer.verify(token, workload_id=workload_id, generation=workload.generation)
        except InvalidCapabilityToken as exc:
            raise AuthorizationError("invalid workload capability token") from exc
        return workload

    async def _authenticate_data_plane(
        request: Request,
        *,
        deployment_ref: str | None,
        requested_model: str | None,
        api_format: str,
    ) -> tuple[InferenceDeploymentRecord | None, list[InferenceDeploymentRecord], JSONResponse | None]:
        """Authenticate an inference client via shared deployment API key OR Eyvan principal."""

        presented_key = _extract_presented_api_key(request)
        if presented_key:
            key_deployment = await service.resolve_inference_deployment_by_api_key(presented_key)
            if key_deployment is not None:
                if deployment_ref and deployment_ref not in {key_deployment.id, key_deployment.slug}:
                    return (
                        None,
                        [],
                        _format_error_response(
                            status_code=403,
                            message="this API key is scoped to a different inference deployment",
                            api_format=api_format,
                            error_type="authentication_error",
                        ),
                    )
                if requested_model and not key_deployment.engine_spec.matches_model(requested_model):
                    # Still allow if caller passed deployment slug as model name.
                    if requested_model != key_deployment.slug:
                        return (
                            None,
                            [],
                            _format_error_response(
                                status_code=404,
                                message=(
                                    f"model {requested_model!r} is not served by deployment {key_deployment.slug!r} "
                                    f"(serves {key_deployment.engine_spec.effective_served_name!r})"
                                ),
                                api_format=api_format,
                                error_type="invalid_request_error",
                            ),
                        )
                return key_deployment, [key_deployment], None

        # Fall back to standard Eyvan principal auth (dashboard sessions, Eyvan API tokens, loopback dev auth).
        try:
            principal = await authenticated_principal(request)
        except Exception:
            return (
                None,
                [],
                _format_error_response(
                    status_code=401,
                    message="invalid or missing API key",
                    api_format=api_format,
                    error_type="authentication_error",
                ),
            )

        if deployment_ref:
            dep = await service.resolve_inference_deployment_for_routing(deployment_ref=deployment_ref)
            if dep is None or not can_view_inference_deployment(service.authorizer, principal, dep):
                return (
                    None,
                    [],
                    _format_error_response(
                        status_code=404,
                        message=f"inference deployment {deployment_ref!r} was not found",
                        api_format=api_format,
                        error_type="not_found_error",
                    ),
                )
            return dep, [dep], None

        routable = [
            d
            for d in await service.list_routable_inference_deployments()
            if can_view_inference_deployment(service.authorizer, principal, d)
        ]
        if requested_model is None:
            chosen = routable[0] if len(routable) == 1 else None
            return chosen, routable, None

        for dep in routable:
            if dep.engine_spec.matches_model(requested_model) or dep.slug == requested_model:
                return dep, routable, None
        return (
            None,
            routable,
            _format_error_response(
                status_code=404,
                message=f"no active inference deployment serves model {requested_model!r}",
                api_format=api_format,
                error_type="not_found_error",
            ),
        )

    # ------------------------------------------------------------------ Control-plane Management REST API

    @app.post(
        "/api/v1/inference/deployments",
        response_model=InferenceDeploymentCreateResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["inference"],
    )
    async def create_inference_deployment(
        body: InferenceDeploymentCreateRequest,
        response: Response,
        principal: _Principal,
    ) -> InferenceDeploymentCreateResponse:
        router_policy = InferenceRouterPolicy.model_validate(body.router_policy) if body.router_policy else None
        deployment, plaintext_key, replayed = await service.create_inference_deployment(
            principal,
            org_id=body.org_id,
            project_id=body.project_id,
            slug=body.slug,
            name=body.name,
            description=body.description,
            engine_spec=body.engine_spec,
            capacity_policy=body.capacity_policy,
            drain_policy=body.drain_policy,
            autoscale_policy=body.autoscale_policy,
            router_policy=router_policy,
            api_key=body.api_key,
            idempotency_key=body.idempotency_key,
        )
        response.headers["Cache-Control"] = "no-store"
        if replayed:
            response.status_code = status.HTTP_200_OK
        return InferenceDeploymentCreateResponse(
            deployment=deployment,
            api_key=plaintext_key,
            replayed=replayed,
            deployment_endpoint_path=f"/inference/{deployment.slug}/v1",
        )

    @app.get(
        "/api/v1/inference/deployments",
        response_model=list[InferenceDeploymentListItem],
        tags=["inference"],
    )
    async def list_inference_deployments(
        principal: _Principal,
        org_id: str | None = Query(default=None),
        project_id: str | None = Query(default=None),
        state: InferenceDeploymentState | None = Query(default=None),
    ) -> list[InferenceDeploymentListItem]:
        deployments = await service.list_inference_deployments(
            principal, org_id=org_id, project_id=project_id, state=state
        )
        items: list[InferenceDeploymentListItem] = []
        async with service._read_session() as tx:
            for dep in deployments:
                replicas = await tx.list_inference_replicas(dep.id)
                items.append(
                    InferenceDeploymentListItem(
                        deployment=dep,
                        summary=_compute_fleet_aggregate(replicas),
                        deployment_endpoint_path=f"/inference/{dep.slug}/v1",
                        can_manage=can_manage_inference_deployment(service.authorizer, principal, dep),
                    )
                )
        return items

    @app.get(
        "/api/v1/inference/deployments/{deployment_id}",
        response_model=InferenceDeploymentDetailResponse,
        tags=["inference"],
    )
    async def get_inference_deployment(
        deployment_id: str,
        principal: _Principal,
        decisions_limit: int = Query(default=50, ge=1, le=200),
    ) -> InferenceDeploymentDetailResponse:
        detail = await service.get_inference_deployment_detail(principal, deployment_id, decisions_limit=decisions_limit)
        raw_history = service.get_inference_telemetry_history(detail.deployment.id)
        return InferenceDeploymentDetailResponse(
            deployment=detail.deployment,
            summary=_compute_fleet_aggregate(detail.replicas),
            replicas=list(detail.replicas),
            decisions=list(detail.decisions),
            telemetry_history=[InferenceTelemetryPoint.model_validate(item) for item in raw_history],
            deployment_endpoint_path=f"/inference/{detail.deployment.slug}/v1",
            can_manage=detail.can_manage,
        )

    @app.patch(
        "/api/v1/inference/deployments/{deployment_id}",
        response_model=InferenceDeploymentRecord,
        tags=["inference"],
    )
    async def update_inference_deployment(
        deployment_id: str,
        body: InferenceDeploymentUpdateRequest,
        principal: _Principal,
    ) -> InferenceDeploymentRecord:
        kwargs: dict[str, tp.Any] = {}
        if body.name is not None:
            kwargs["name"] = body.name
        if body.description is not None:
            kwargs["description"] = body.description
        if body.engine_spec is not None:
            kwargs["engine_spec"] = body.engine_spec
        if body.capacity_policy is not None:
            kwargs["capacity_policy"] = body.capacity_policy
        if body.drain_policy is not None:
            kwargs["drain_policy"] = body.drain_policy
        if body.autoscale_policy is not None:
            kwargs["autoscale_policy"] = body.autoscale_policy
        if body.router_policy is not None:
            kwargs["router_policy"] = InferenceRouterPolicy.model_validate(body.router_policy)
        return await service.update_inference_deployment(principal, deployment_id, **kwargs)

    @app.post(
        "/api/v1/inference/deployments/{deployment_id}/scale",
        response_model=InferenceDeploymentRecord,
        tags=["inference"],
    )
    async def scale_inference_deployment(
        deployment_id: str,
        body: InferenceDeploymentScaleRequest,
        principal: _Principal,
    ) -> InferenceDeploymentRecord:
        return await service.scale_inference_deployment(
            principal,
            deployment_id,
            desired_replicas=body.desired_replicas,
            min_replicas=body.min_replicas,
            max_replicas=body.max_replicas,
        )

    @app.post(
        "/api/v1/inference/deployments/{deployment_id}/pause",
        response_model=InferenceDeploymentRecord,
        tags=["inference"],
    )
    async def pause_inference_deployment(
        deployment_id: str,
        principal: _Principal,
    ) -> InferenceDeploymentRecord:
        return await service.pause_inference_deployment(principal, deployment_id)

    @app.post(
        "/api/v1/inference/deployments/{deployment_id}/resume",
        response_model=InferenceDeploymentRecord,
        tags=["inference"],
    )
    async def resume_inference_deployment(
        deployment_id: str,
        principal: _Principal,
    ) -> InferenceDeploymentRecord:
        return await service.resume_inference_deployment(principal, deployment_id)

    @app.delete(
        "/api/v1/inference/deployments/{deployment_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        tags=["inference"],
    )
    async def delete_inference_deployment(
        deployment_id: str,
        principal: _Principal,
    ) -> Response:
        await service.delete_inference_deployment(principal, deployment_id)
        router_runtime.invalidate_deployment(deployment_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @app.post(
        "/api/v1/inference/deployments/{deployment_id}/api-key/reveal",
        response_model=InferenceApiKeyResponse,
        tags=["inference"],
    )
    async def reveal_inference_api_key(
        deployment_id: str,
        response: Response,
        principal: _Principal,
    ) -> InferenceApiKeyResponse:
        dep = await service.get_inference_deployment(principal, deployment_id)
        plaintext, prefix = await service.reveal_inference_api_key(principal, deployment_id)
        response.headers["Cache-Control"] = "no-store"
        return InferenceApiKeyResponse(
            deployment_id=dep.id,
            api_key=plaintext,
            api_key_prefix=prefix,
            rotated_at=dep.api_key_rotated_at,
        )

    @app.post(
        "/api/v1/inference/deployments/{deployment_id}/api-key/rotate",
        response_model=InferenceApiKeyResponse,
        tags=["inference"],
    )
    async def rotate_inference_api_key(
        deployment_id: str,
        body: InferenceApiKeyRotateRequest,
        response: Response,
        principal: _Principal,
    ) -> InferenceApiKeyResponse:
        updated, plaintext = await service.rotate_inference_api_key(principal, deployment_id, new_api_key=body.api_key)
        response.headers["Cache-Control"] = "no-store"
        return InferenceApiKeyResponse(
            deployment_id=updated.id,
            api_key=plaintext,
            api_key_prefix=updated.api_key_prefix,
            rotated_at=updated.api_key_rotated_at,
        )

    @app.post(
        "/api/v1/inference/deployments/{deployment_id}/replicas/{replica_id}/drain",
        response_model=InferenceReplicaRecord,
        tags=["inference"],
    )
    async def drain_inference_replica(
        deployment_id: str,
        replica_id: str,
        body: InferenceReplicaDrainRequest,
        principal: _Principal,
    ) -> InferenceReplicaRecord:
        updated = await service.drain_inference_replica(principal, deployment_id, replica_id, reason=body.reason)
        router_runtime.invalidate_replica(deployment_id, replica_id)
        return updated

    @app.get(
        "/api/v1/inference/deployments/{deployment_id}/decisions",
        response_model=list[InferenceDecisionRecord],
        tags=["inference"],
    )
    async def list_inference_decisions(
        deployment_id: str,
        principal: _Principal,
        limit: int = Query(default=50, ge=1, le=200),
    ) -> list[InferenceDecisionRecord]:
        return await service.list_inference_decisions(principal, deployment_id, limit=limit)

    # ------------------------------------------------------------------ Worker-Token Internal Callbacks

    @app.get(
        "/api/v1/inference/replicas/{workload_id}/runtime-config",
        tags=["inference"],
        include_in_schema=False,
    )
    async def replica_runtime_config(
        workload_id: str,
        request: Request,
        response: Response,
        token: tp.Annotated[str, Header(alias="X-Eyvan-Workload-Token", min_length=1)],
    ) -> dict[str, tp.Any]:
        workload = await _verify_workload_token(request, workload_id, token)
        response.headers["Cache-Control"] = "no-store"
        return await service.get_replica_runtime_config(workload=workload)

    @app.post(
        "/api/v1/inference/replicas/{workload_id}/interruption",
        response_model=InferenceReplicaRecord,
        tags=["inference"],
        include_in_schema=False,
    )
    async def replica_interruption_notice(
        workload_id: str,
        body: InferenceReplicaInterruptionRequest,
        request: Request,
        token: tp.Annotated[str, Header(alias="X-Eyvan-Workload-Token", min_length=1)],
    ) -> InferenceReplicaRecord:
        workload = await _verify_workload_token(request, workload_id, token)
        notice = HostInterruptionNotice(
            kind=body.kind,
            source=body.source,
            detected_at=body.detected_at or utcnow(),
            deadline_at=body.deadline_at,
            notice_window_s=body.notice_window_s,
            detail=body.detail,
        )
        return await service.record_replica_interruption(
            replica_id=workload.id,
            notice=notice,
            expected_workload_generation=workload.generation,
        )

    # ------------------------------------------------------------------ Unified OpenAI & Anthropic Data Plane

    async def _handle_models(request: Request, *, deployment_ref: str | None) -> Response:
        _, visible, err = await _authenticate_data_plane(
            request,
            deployment_ref=deployment_ref,
            requested_model=None,
            api_format="openai",
        )
        if err is not None:
            return err
        created_ts = int(time.time())
        models_out: list[dict[str, tp.Any]] = []
        seen: set[str] = set()
        for dep in visible:
            names = [dep.engine_spec.effective_served_name, *dep.engine_spec.model_aliases]
            for model_id in names:
                if model_id in seen:
                    continue
                seen.add(model_id)
                models_out.append(
                    {
                        "id": model_id,
                        "object": "model",
                        "created": int(dep.created_at.timestamp()) if dep.created_at else created_ts,
                        "owned_by": f"eyvan:{dep.org_id}/{dep.project_id}",
                        "eyvan_deployment_id": dep.id,
                        "eyvan_deployment_slug": dep.slug,
                        "eyvan_engine": dep.engine_spec.engine.value,
                    }
                )
        return JSONResponse({"object": "list", "data": models_out})

    async def _handle_proxy(
        request: Request,
        *,
        deployment_ref: str | None,
        upstream_path: str,
        api_format: str,
    ) -> Response:
        body_bytes = await request.body()
        body_json: dict[str, tp.Any] | None = None
        if body_bytes:
            try:
                decoded = json.loads(body_bytes.decode("utf-8"))
                if isinstance(decoded, dict):
                    body_json = decoded
            except (UnicodeDecodeError, json.JSONDecodeError):
                return _format_error_response(
                    status_code=400,
                    message="request body must be valid JSON",
                    api_format=api_format,
                    error_type="invalid_request_error",
                )

        requested_model: str | None = None
        if body_json and isinstance(body_json.get("model"), str):
            requested_model = body_json["model"].strip() or None

        dep, _, err = await _authenticate_data_plane(
            request,
            deployment_ref=deployment_ref,
            requested_model=requested_model,
            api_format=api_format,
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

    @app.get("/inference/v1/models", tags=["inference-proxy"])
    async def list_inference_models_unified(request: Request) -> Response:
        return await _handle_models(request, deployment_ref=None)

    @app.get("/inference/{deployment_ref}/v1/models", tags=["inference-proxy"])
    async def list_inference_models_scoped(deployment_ref: str, request: Request) -> Response:
        return await _handle_models(request, deployment_ref=deployment_ref)

    @app.post("/inference/v1/chat/completions", tags=["inference-proxy"])
    async def proxy_chat_completions_unified(request: Request) -> Response:
        return await _handle_proxy(
            request, deployment_ref=None, upstream_path="/v1/chat/completions", api_format="openai"
        )

    @app.post("/inference/{deployment_ref}/v1/chat/completions", tags=["inference-proxy"])
    async def proxy_chat_completions_scoped(deployment_ref: str, request: Request) -> Response:
        return await _handle_proxy(
            request, deployment_ref=deployment_ref, upstream_path="/v1/chat/completions", api_format="openai"
        )

    @app.post("/inference/v1/completions", tags=["inference-proxy"])
    async def proxy_completions_unified(request: Request) -> Response:
        return await _handle_proxy(request, deployment_ref=None, upstream_path="/v1/completions", api_format="openai")

    @app.post("/inference/{deployment_ref}/v1/completions", tags=["inference-proxy"])
    async def proxy_completions_scoped(deployment_ref: str, request: Request) -> Response:
        return await _handle_proxy(
            request, deployment_ref=deployment_ref, upstream_path="/v1/completions", api_format="openai"
        )

    @app.post("/inference/v1/responses", tags=["inference-proxy"])
    async def proxy_responses_unified(request: Request) -> Response:
        return await _handle_proxy(request, deployment_ref=None, upstream_path="/v1/responses", api_format="openai")

    @app.post("/inference/{deployment_ref}/v1/responses", tags=["inference-proxy"])
    async def proxy_responses_scoped(deployment_ref: str, request: Request) -> Response:
        return await _handle_proxy(
            request, deployment_ref=deployment_ref, upstream_path="/v1/responses", api_format="openai"
        )

    @app.post("/inference/v1/messages", tags=["inference-proxy"])
    async def proxy_anthropic_messages_unified(request: Request) -> Response:
        return await _handle_proxy(request, deployment_ref=None, upstream_path="/v1/messages", api_format="anthropic")

    @app.post("/inference/{deployment_ref}/v1/messages", tags=["inference-proxy"])
    async def proxy_anthropic_messages_scoped(deployment_ref: str, request: Request) -> Response:
        return await _handle_proxy(
            request, deployment_ref=deployment_ref, upstream_path="/v1/messages", api_format="anthropic"
        )

    @app.post("/inference/v1/messages/count_tokens", tags=["inference-proxy"])
    async def proxy_anthropic_count_tokens_unified(request: Request) -> Response:
        return await _handle_proxy(
            request, deployment_ref=None, upstream_path="/v1/messages/count_tokens", api_format="anthropic"
        )

    @app.post("/inference/{deployment_ref}/v1/messages/count_tokens", tags=["inference-proxy"])
    async def proxy_anthropic_count_tokens_scoped(deployment_ref: str, request: Request) -> Response:
        return await _handle_proxy(
            request, deployment_ref=deployment_ref, upstream_path="/v1/messages/count_tokens", api_format="anthropic"
        )


__all__ = ("register_inference_routes",)
