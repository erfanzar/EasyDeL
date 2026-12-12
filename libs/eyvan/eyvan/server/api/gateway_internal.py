# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Internal control-plane HTTP contract consumed by the standalone Rust ``eyvan-gateway``.

Exposes three constant-time bearer-authenticated internal endpoints:
- ``GET /api/v1/internal/gateway/snapshot?since_revision=N``: routable
  deployments, client API key SHA-256 verifiers, decrypted upstream bearer
  keys (``Cache-Control: no-store``), router policies, and per-replica
  telemetry with pinned cell head IPs.
- ``POST /api/v1/internal/gateway/deployments/{deployment_id}/wake``: atomically
  wakes a ``SCALED_TO_ZERO`` deployment so the gateway can hold cold requests.
- ``POST /api/v1/internal/gateway/activity``: ingests batched per-deployment
  activity timestamps and per-replica TTFT/in-flight telemetry rollups.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import math
import typing as tp
from datetime import UTC, datetime

from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from eyvan.records import InferenceReplicaState, utcnow
from eyvan.server.api.inference_proxy import InferenceRouterRuntime
from eyvan.server.service.errors import NotFoundError, UnavailableError

if tp.TYPE_CHECKING:
    from eyvan.server.service.control_plane import ControlPlaneService

logger = logging.getLogger(__name__)

_NO_STORE_HEADERS: dict[str, str] = {"Cache-Control": "no-store"}
_EVICTABLE_REPLICA_STATES = frozenset(
    {
        InferenceReplicaState.DRAINING,
        InferenceReplicaState.REPLACING,
        InferenceReplicaState.TERMINATED,
    }
)


class GatewayDeploymentActivityItem(BaseModel):
    """Per-deployment batched activity rollup submitted by ``eyvan-gateway``."""

    model_config = ConfigDict(extra="forbid")

    deployment_id: str = Field(min_length=1, max_length=64)
    last_request_epoch_ms: int | None = Field(default=None, ge=0)
    request_count: int = Field(default=0, ge=0)
    error_count: int = Field(default=0, ge=0)
    prefix_hit_sum: float = Field(default=0.0, ge=0.0)


class GatewayReplicaActivityItem(BaseModel):
    """Per-replica batched telemetry rollup submitted by ``eyvan-gateway``."""

    model_config = ConfigDict(extra="forbid")

    deployment_id: str = Field(min_length=1, max_length=64)
    replica_id: str = Field(min_length=1, max_length=96)
    inflight: int = Field(default=0, ge=0)
    ttft_ms_ewma: float | None = Field(default=None, ge=0.0)
    request_count: int = Field(default=0, ge=0)
    error_count: int = Field(default=0, ge=0)


class GatewayActivityBatchRequest(BaseModel):
    """Batched activity flush body for ``POST /api/v1/internal/gateway/activity``."""

    model_config = ConfigDict(extra="forbid")

    gateway_id: str = Field(min_length=1, max_length=128)
    reported_at_epoch_ms: int | None = Field(default=None, ge=0)
    deployments: list[GatewayDeploymentActivityItem] = Field(default_factory=list, max_length=1000)
    replicas: list[GatewayReplicaActivityItem] = Field(default_factory=list, max_length=4096)


class GatewayWakeResponse(BaseModel):
    """Response body for ``POST /api/v1/internal/gateway/deployments/{id}/wake``."""

    model_config = ConfigDict(extra="forbid")

    deployment_id: str
    state: str
    desired_replicas: int
    updated_at: str


class GatewayActivityAckResponse(BaseModel):
    """Response body for ``POST /api/v1/internal/gateway/activity``."""

    model_config = ConfigDict(extra="forbid")

    accepted_deployments: int
    accepted_replicas: int


def _extract_bearer_token(request: Request) -> str | None:
    auth = request.headers.get("authorization", "").strip()
    if len(auth) < 7 or auth[:7].lower() != "bearer ":
        return None
    token = auth[7:].strip()
    return token or None


def _verify_internal_token(request: Request, expected_token: str) -> None:
    """Enforce constant-time bearer authentication on internal gateway routes."""

    if not expected_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="gateway internal token is not configured",
            headers=_NO_STORE_HEADERS,
        )
    presented = _extract_bearer_token(request)
    if not presented or not hmac.compare_digest(presented.encode("utf-8"), expected_token.encode("utf-8")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid or missing gateway internal bearer token",
            headers=_NO_STORE_HEADERS,
        )


def _epoch_ms_to_utc(epoch_ms: int | None) -> datetime:
    now = utcnow()
    if epoch_ms is None or epoch_ms <= 0:
        return now
    try:
        candidate = datetime.fromtimestamp(epoch_ms / 1000.0, tz=UTC)
    except (OverflowError, OSError, ValueError):
        return now
    # Guard against wildly skewed clock values from misconfigured hosts.
    if (candidate - now).total_seconds() > 300.0 or (now - candidate).total_seconds() > 86_400.0:
        return now
    return candidate


def register_gateway_internal_routes(
    app: FastAPI,
    *,
    service: ControlPlaneService,
    router_runtime: InferenceRouterRuntime | None,
    internal_token: str,
) -> None:
    """Mount internal control-plane snapshot, wake, and activity routes for ``eyvan-gateway``.

    Args:
        app: FastAPI application instance.
        service: Control-plane service backing managed inference deployments.
        router_runtime: Optional in-process Python router runtime kept synchronized
            with replica/deployment invalidations and TTFT hints.
        internal_token: Shared secret verified in constant time via ``Authorization: Bearer``.
    """

    expected_token = internal_token.strip()
    snapshot_lock = asyncio.Lock()
    revision_state: dict[str, tp.Any] = {
        "revision": 0,
        "fingerprint": None,
        # Bounded by currently routable deployments and their live replicas; pruned every snapshot.
        "known_replicas": {},
    }

    async def _build_snapshot_deployments() -> list[dict[str, tp.Any]]:
        routable = await service.list_routable_inference_deployments()
        routable_sorted = sorted(routable, key=lambda d: d.id)
        deployments_out: list[dict[str, tp.Any]] = []
        live_map: dict[str, set[str]] = {}

        for dep in routable_sorted:
            snap = await service.get_inference_routing_snapshot(dep.id)
            if snap is None:
                continue
            try:
                upstream_key = await service.open_inference_deployment_key_internal(dep.id)
            except (NotFoundError, UnavailableError):
                logger.warning("skipping deployment %s in gateway snapshot: unable to open sealed API key", dep.id)
                continue

            cur_dep = snap.deployment
            replicas_sorted = sorted(snap.replicas, key=lambda r: r.replica_id)
            replicas_out: list[dict[str, tp.Any]] = []
            active_replica_ids: set[str] = set()

            for rep in replicas_sorted:
                pinned_ip = snap.cell_head_ips.get(rep.cell_id) if rep.cell_id else None
                tel = rep.telemetry
                if rep.state not in _EVICTABLE_REPLICA_STATES:
                    active_replica_ids.add(rep.replica_id)
                replicas_out.append(
                    {
                        "replica_id": rep.replica_id,
                        "state": rep.state.value,
                        "endpoint_url": rep.endpoint_url,
                        "cell_id": rep.cell_id,
                        "pinned_cell_ip": pinned_ip,
                        "telemetry": {
                            "running_requests": tel.running_requests,
                            "waiting_requests": tel.waiting_requests,
                            "kv_cache_utilization": tel.kv_cache_utilization,
                            "ttft_ms_ewma": tel.ttft_ms_ewma,
                            "max_generation_slots": tel.max_generation_slots,
                        },
                    }
                )

            live_map[cur_dep.id] = active_replica_ids
            rp = cur_dep.router_policy
            deployments_out.append(
                {
                    "id": cur_dep.id,
                    "slug": cur_dep.slug,
                    "name": cur_dep.name,
                    "org_id": cur_dep.org_id,
                    "project_id": cur_dep.project_id,
                    "state": cur_dep.state.value,
                    "desired_replicas": cur_dep.desired_replicas,
                    "revision": cur_dep.revision,
                    "created_at_epoch": int(cur_dep.created_at.timestamp()) if cur_dep.created_at else None,
                    "api_key_sha256": cur_dep.api_key_sha256,
                    "upstream_api_key": upstream_key,
                    "engine": cur_dep.engine_spec.engine.value,
                    "model": cur_dep.engine_spec.model,
                    "served_model_name": cur_dep.engine_spec.served_model_name,
                    "effective_served_name": cur_dep.engine_spec.effective_served_name,
                    "model_aliases": list(cur_dep.engine_spec.model_aliases),
                    "max_num_seqs": cur_dep.engine_spec.max_num_seqs,
                    "cold_start_hold_timeout_s": cur_dep.autoscale_policy.cold_start_hold_timeout_s,
                    "router_policy": {
                        "prefix_chunk_chars": rp.prefix_chunk_chars,
                        "prefix_ttl_s": float(rp.prefix_ttl_s),
                        "prefix_max_entries": rp.prefix_max_entries,
                        "weight_prefix_hit": rp.weight_prefix_hit,
                        "weight_load": rp.weight_load,
                        "weight_kv_pressure": rp.weight_kv_pressure,
                        "weight_ttft": rp.weight_ttft,
                        "kv_soft_limit": rp.kv_soft_limit,
                        "preemption_warn_penalty": rp.preemption_warn_penalty,
                        "max_connect_retries": rp.max_connect_retries,
                        "request_timeout_s": rp.request_timeout_s,
                    },
                    "replicas": replicas_out,
                }
            )

        # Prune vanished deployments/replicas from the in-process router runtime and local tracking map.
        prev_map: dict[str, set[str]] = revision_state["known_replicas"]
        if router_runtime is not None:
            for old_dep_id, old_rids in prev_map.items():
                if old_dep_id not in live_map:
                    router_runtime.invalidate_deployment(old_dep_id)
                    for old_rid in old_rids:
                        router_runtime.invalidate_replica(old_dep_id, old_rid)
                else:
                    current_rids = live_map[old_dep_id]
                    for vanished_rid in old_rids - current_rids:
                        router_runtime.invalidate_replica(old_dep_id, vanished_rid)
        revision_state["known_replicas"] = live_map
        return deployments_out

    @app.get(
        "/api/v1/internal/gateway/snapshot",
        tags=["inference-gateway-internal"],
        include_in_schema=False,
    )
    async def gateway_snapshot(
        request: Request,
        since_revision: int | None = Query(default=None, ge=0),
    ) -> Response:
        _verify_internal_token(request, expected_token)
        async with snapshot_lock:
            deployments_out = await _build_snapshot_deployments()
            canonical_bytes = json.dumps(deployments_out, sort_keys=True, separators=(",", ":")).encode("utf-8")
            fingerprint = hashlib.sha256(canonical_bytes).hexdigest()

            if revision_state["fingerprint"] != fingerprint:
                revision_state["revision"] += 1
                revision_state["fingerprint"] = fingerprint

            current_rev = int(revision_state["revision"])
            headers = {
                **_NO_STORE_HEADERS,
                "X-Eyvan-Gateway-Revision": str(current_rev),
            }
            if since_revision is not None and since_revision == current_rev:
                return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers=headers)

            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content={
                    "revision": current_rev,
                    "unchanged": False,
                    "generated_at": utcnow().isoformat(),
                    "deployments": deployments_out,
                },
                headers=headers,
            )

    @app.post(
        "/api/v1/internal/gateway/deployments/{deployment_id}/wake",
        response_model=GatewayWakeResponse,
        tags=["inference-gateway-internal"],
        include_in_schema=False,
    )
    async def gateway_wake_deployment(
        deployment_id: str,
        request: Request,
        response: Response,
    ) -> GatewayWakeResponse:
        _verify_internal_token(request, expected_token)
        response.headers["Cache-Control"] = "no-store"
        try:
            dep = await service.wake_inference_deployment_from_zero(deployment_id)
        except NotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
                headers=_NO_STORE_HEADERS,
            ) from exc
        return GatewayWakeResponse(
            deployment_id=dep.id,
            state=dep.state.value,
            desired_replicas=dep.desired_replicas,
            updated_at=dep.updated_at.isoformat(),
        )

    @app.post(
        "/api/v1/internal/gateway/activity",
        response_model=GatewayActivityAckResponse,
        tags=["inference-gateway-internal"],
        include_in_schema=False,
    )
    async def gateway_report_activity(
        body: GatewayActivityBatchRequest,
        request: Request,
        response: Response,
    ) -> GatewayActivityAckResponse:
        _verify_internal_token(request, expected_token)
        response.headers["Cache-Control"] = "no-store"

        accepted_deployments = 0
        for item in body.deployments:
            ts = _epoch_ms_to_utc(item.last_request_epoch_ms)
            try:
                await service.touch_inference_deployment_request(item.deployment_id, now=ts)
                accepted_deployments += 1
            except Exception:
                logger.debug(
                    "gateway activity touch failed for deployment %s",
                    item.deployment_id,
                    exc_info=True,
                )

        accepted_replicas = 0
        known_replicas: dict[str, set[str]] = revision_state["known_replicas"]
        for rep_item in body.replicas:
            active_for_dep = known_replicas.get(rep_item.deployment_id)
            if active_for_dep is None or rep_item.replica_id not in active_for_dep:
                continue
            accepted_replicas += 1
            if (
                router_runtime is not None
                and rep_item.ttft_ms_ewma is not None
                and math.isfinite(rep_item.ttft_ms_ewma)
                and rep_item.ttft_ms_ewma > 0.0
            ):
                router_runtime._record_ttft(rep_item.replica_id, rep_item.ttft_ms_ewma)

        return GatewayActivityAckResponse(
            accepted_deployments=accepted_deployments,
            accepted_replicas=accepted_replicas,
        )


__all__ = (
    "GatewayActivityAckResponse",
    "GatewayActivityBatchRequest",
    "GatewayDeploymentActivityItem",
    "GatewayReplicaActivityItem",
    "GatewayWakeResponse",
    "register_gateway_internal_routes",
)
