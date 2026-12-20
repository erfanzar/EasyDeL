# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Authenticated personal workload watches and alert receipts."""

from __future__ import annotations

import typing as tp

from fastapi import Depends, FastAPI, Query, Response
from pydantic import Field

from eyvan.records import Principal, WatchDestinationId
from eyvan.server.api._http import IdempotencyHeader, SafePathId, ScopedApiModel, ScopeQuery
from eyvan.server.api.auth import authenticated_principal

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService

_Principal = tp.Annotated[Principal, Depends(authenticated_principal)]


class WatchRequest(ScopedApiModel):
    workload_id: str = Field(min_length=1, max_length=96)
    event_types: tuple[str, ...] = Field(default=(), max_length=32)
    ttl_seconds: int = Field(default=604800, strict=True, ge=1, le=2592000)
    destination_id: WatchDestinationId = "inbox"


class DeliveryRequest(ScopedApiModel):
    action: tp.Literal["mute", "unmute", "retry"]


def register_watch_routes(app: FastAPI, *, service: ControlPlaneService) -> None:
    @app.get("/api/v1/watches", tags=["watches"])
    async def list_watches(
        principal: _Principal,
        org_id: ScopeQuery,
        project_id: ScopeQuery,
        workload_id: tp.Annotated[str | None, Query(min_length=1, max_length=96)] = None,
        cursor: tp.Annotated[str | None, Query(max_length=96)] = None,
        limit: tp.Annotated[int, Query(ge=1, le=20)] = 20,
    ) -> dict[str, object]:
        return await service.list_watches(
            principal, org_id=org_id, project_id=project_id, workload_id=workload_id, cursor=cursor, limit=limit
        )

    @app.post("/api/v1/watches/{watch_id}/delivery", tags=["watches"])
    async def set_watch_delivery(
        body: DeliveryRequest, principal: _Principal, watch_id: SafePathId
    ) -> dict[str, object]:
        return await service.set_watch_delivery(principal, watch_id=watch_id, **body.model_dump())

    @app.post("/api/v1/watches", tags=["watches"], status_code=201)
    async def watch_workload(
        body: WatchRequest, principal: _Principal, idempotency_key: IdempotencyHeader, response: Response
    ) -> dict[str, object]:
        receipt = await service.watch_workload(principal, idempotency_key=idempotency_key, **body.model_dump())
        if receipt["replayed"]:
            response.status_code = 200
        return receipt

    @app.get("/api/v1/alerts", tags=["watches"])
    async def list_alerts(
        principal: _Principal,
        org_id: ScopeQuery,
        project_id: ScopeQuery,
        watch_id: tp.Annotated[str, Query(min_length=1, max_length=96)],
        cursor: tp.Annotated[str | None, Query(max_length=96)] = None,
        limit: tp.Annotated[int, Query(ge=1, le=20)] = 20,
    ) -> dict[str, object]:
        return await service.list_alerts(
            principal, org_id=org_id, project_id=project_id, watch_id=watch_id, cursor=cursor, limit=limit
        )

    @app.post("/api/v1/alerts/{alert_id}/ack", tags=["watches"])
    async def acknowledge_alert(
        principal: _Principal, org_id: ScopeQuery, project_id: ScopeQuery, alert_id: SafePathId
    ) -> dict[str, object]:
        return await service.acknowledge_alert(principal, org_id=org_id, project_id=project_id, alert_id=alert_id)

    @app.delete("/api/v1/watches/{watch_id}", tags=["watches"])
    async def unwatch_workload(
        principal: _Principal, org_id: ScopeQuery, project_id: ScopeQuery, watch_id: SafePathId
    ) -> dict[str, object]:
        return await service.unwatch_workload(principal, org_id=org_id, project_id=project_id, watch_id=watch_id)
