# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Internal control-plane HTTP contract consumed by the standalone Rust ``eyvan-gateway``."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import math
import typing as tp
from datetime import UTC, datetime

from fastapi import FastAPI, HTTPException, Query, Request, Response
from pydantic import Field

from eyvan.records import InferenceReplicaState, utcnow
from eyvan.server.api._http import StrictModel, extract_bearer_token, fast_json_response
from eyvan.server.api.inference_proxy import InferenceRouterRuntime
from eyvan.server.service.errors import NotFoundError, UnavailableError

if tp.TYPE_CHECKING:
    from eyvan.server.service.control_plane import ControlPlaneService

logger = logging.getLogger(__name__)

_NO_STORE: dict[str, str] = {"Cache-Control": "no-store"}
_EVICTABLE_STATES = frozenset(
    {InferenceReplicaState.DRAINING, InferenceReplicaState.REPLACING, InferenceReplicaState.TERMINATED}
)
_TEL_FIELDS = ("running_requests", "waiting_requests", "kv_cache_utilization", "ttft_ms_ewma", "max_generation_slots")
_RP_FIELDS = (
    "prefix_chunk_chars prefix_max_entries weight_prefix_hit weight_load weight_kv_pressure "
    "weight_ttft kv_soft_limit preemption_warn_penalty max_connect_retries request_timeout_s"
).split()
_DEP_FIELDS = ("id", "slug", "name", "org_id", "project_id", "desired_replicas", "revision", "api_key_sha256")
_ES_FIELDS = ("model", "served_model_name", "effective_served_name", "max_num_seqs")


class GatewayDeploymentActivityItem(StrictModel):
    deployment_id: str = Field(min_length=1, max_length=64)
    last_request_epoch_ms: int | None = Field(default=None, ge=0)
    request_count: int = Field(default=0, ge=0)
    error_count: int = Field(default=0, ge=0)
    prefix_hit_sum: float = Field(default=0.0, ge=0.0)


class GatewayReplicaActivityItem(StrictModel):
    deployment_id: str = Field(min_length=1, max_length=64)
    replica_id: str = Field(min_length=1, max_length=96)
    inflight: int = Field(default=0, ge=0)
    ttft_ms_ewma: float | None = Field(default=None, ge=0.0)
    request_count: int = Field(default=0, ge=0)
    error_count: int = Field(default=0, ge=0)


class GatewayActivityBatchRequest(StrictModel):
    gateway_id: str = Field(min_length=1, max_length=128)
    reported_at_epoch_ms: int | None = Field(default=None, ge=0)
    deployments: list[GatewayDeploymentActivityItem] = Field(default_factory=list, max_length=1000)
    replicas: list[GatewayReplicaActivityItem] = Field(default_factory=list, max_length=4096)


class GatewayWakeResponse(StrictModel):
    deployment_id: str
    state: str
    desired_replicas: int
    updated_at: str


class GatewayActivityAckResponse(StrictModel):
    accepted_deployments: int
    accepted_replicas: int


def _verify_internal_token(request: Request, expected: str) -> None:
    if not expected:
        raise HTTPException(status_code=401, detail="gateway internal token is not configured", headers=_NO_STORE)
    presented = extract_bearer_token(request)
    if not presented or not hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(
            status_code=401, detail="invalid or missing gateway internal bearer token", headers=_NO_STORE
        )


def _epoch_ms_to_utc(epoch_ms: int | None) -> datetime:
    now = utcnow()
    if epoch_ms is None or epoch_ms <= 0:
        return now
    try:
        cand = datetime.fromtimestamp(epoch_ms / 1000.0, tz=UTC)
    except (OverflowError, OSError, ValueError):
        return now
    return now if ((cand - now).total_seconds() > 300.0 or (now - cand).total_seconds() > 86_400.0) else cand


def register_gateway_internal_routes(
    app: FastAPI, *, service: ControlPlaneService, router_runtime: InferenceRouterRuntime | None, internal_token: str
) -> None:
    """Mount internal control-plane snapshot, wake, and activity routes for ``eyvan-gateway``."""
    expected_token = internal_token.strip()
    snapshot_lock = asyncio.Lock()
    state: dict[str, tp.Any] = {"revision": 0, "fingerprint": None, "known_replicas": {}}

    async def _build_snapshot_deployments() -> list[dict[str, tp.Any]]:
        out: list[dict[str, tp.Any]] = []
        live_map: dict[str, set[str]] = {}
        for dep in sorted(await service.list_routable_inference_deployments(), key=lambda d: d.id):
            if (snap := await service.get_inference_routing_snapshot(dep.id)) is None:
                continue
            try:
                upstream_key = await service.open_inference_deployment_key_internal(dep.id)
            except (NotFoundError, UnavailableError):
                logger.warning("skipping deployment %s in gateway snapshot: unable to open sealed API key", dep.id)
                continue
            cur = snap.deployment
            reps = sorted(snap.replicas, key=lambda r: r.replica_id)
            live_map[cur.id] = {r.replica_id for r in reps if r.state not in _EVICTABLE_STATES}
            rp, es = cur.router_policy, cur.engine_spec
            out.append(
                {
                    **{f: getattr(cur, f) for f in _DEP_FIELDS},
                    "state": cur.state.value,
                    "created_at_epoch": int(cur.created_at.timestamp()) if cur.created_at else None,
                    "upstream_api_key": upstream_key,
                    "engine": es.engine.value,
                    **{f: getattr(es, f) for f in _ES_FIELDS},
                    "model_aliases": list(es.model_aliases),
                    "cold_start_hold_timeout_s": cur.autoscale_policy.cold_start_hold_timeout_s,
                    "router_policy": {"prefix_ttl_s": float(rp.prefix_ttl_s), **{f: getattr(rp, f) for f in _RP_FIELDS}},
                    "replicas": [
                        {
                            "replica_id": r.replica_id,
                            "state": r.state.value,
                            "endpoint_url": r.endpoint_url,
                            "cell_id": r.cell_id,
                            "pinned_cell_ip": snap.cell_head_ips.get(r.cell_id) if r.cell_id else None,
                            "telemetry": {f: getattr(r.telemetry, f) for f in _TEL_FIELDS},
                        }
                        for r in reps
                    ],
                }
            )

        if router_runtime is not None:
            for old_dep, old_rids in state["known_replicas"].items():
                if old_dep not in live_map:
                    router_runtime.invalidate_deployment(old_dep)
                    for rid in old_rids:
                        router_runtime.invalidate_replica(old_dep, rid)
                else:
                    for rid in old_rids - live_map[old_dep]:
                        router_runtime.invalidate_replica(old_dep, rid)
        state["known_replicas"] = live_map
        return out

    _TAG = ["inference-gateway-internal"]

    @app.get("/api/v1/internal/gateway/snapshot", tags=_TAG, include_in_schema=False)
    async def gateway_snapshot(request: Request, since_revision: int | None = Query(default=None, ge=0)) -> Response:
        _verify_internal_token(request, expected_token)
        async with snapshot_lock:
            deps = await _build_snapshot_deployments()
            fp = hashlib.sha256(json.dumps(deps, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            if state["fingerprint"] != fp:
                state["revision"], state["fingerprint"] = state["revision"] + 1, fp
            rev = int(state["revision"])
            hdrs = {**_NO_STORE, "X-Eyvan-Gateway-Revision": str(rev)}
            if since_revision == rev:
                return Response(status_code=304, headers=hdrs)
            return fast_json_response(
                {"revision": rev, "unchanged": False, "generated_at": utcnow().isoformat(), "deployments": deps},
                headers=hdrs,
            )

    @app.post(
        "/api/v1/internal/gateway/deployments/{deployment_id}/wake",
        response_model=GatewayWakeResponse,
        tags=_TAG,
        include_in_schema=False,
    )
    async def gateway_wake_deployment(deployment_id: str, request: Request, response: Response) -> GatewayWakeResponse:
        _verify_internal_token(request, expected_token)
        response.headers["Cache-Control"] = "no-store"
        try:
            dep = await service.wake_inference_deployment_from_zero(deployment_id)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc), headers=_NO_STORE) from exc
        return GatewayWakeResponse(
            deployment_id=dep.id,
            state=dep.state.value,
            desired_replicas=dep.desired_replicas,
            updated_at=dep.updated_at.isoformat(),
        )

    @app.post(
        "/api/v1/internal/gateway/activity",
        response_model=GatewayActivityAckResponse,
        tags=_TAG,
        include_in_schema=False,
    )
    async def gateway_report_activity(
        body: GatewayActivityBatchRequest, request: Request, response: Response
    ) -> GatewayActivityAckResponse:
        _verify_internal_token(request, expected_token)
        response.headers["Cache-Control"] = "no-store"
        acc_deps = acc_reps = 0
        for item in body.deployments:
            try:
                await service.touch_inference_deployment_request(
                    item.deployment_id, now=_epoch_ms_to_utc(item.last_request_epoch_ms)
                )
                acc_deps += 1
            except Exception:
                logger.debug("gateway activity touch failed for deployment %s", item.deployment_id, exc_info=True)
        known: dict[str, set[str]] = state["known_replicas"]
        for r in body.replicas:
            if r.replica_id not in (known.get(r.deployment_id) or ()):
                continue
            acc_reps += 1
            if (
                router_runtime is not None
                and r.ttft_ms_ewma is not None
                and math.isfinite(r.ttft_ms_ewma)
                and r.ttft_ms_ewma > 0.0
            ):
                router_runtime._record_ttft(r.replica_id, r.ttft_ms_ewma)
        return GatewayActivityAckResponse(accepted_deployments=acc_deps, accepted_replicas=acc_reps)


__all__ = (
    "GatewayActivityAckResponse",
    "GatewayActivityBatchRequest",
    "GatewayDeploymentActivityItem",
    "GatewayReplicaActivityItem",
    "GatewayWakeResponse",
    "register_gateway_internal_routes",
)
