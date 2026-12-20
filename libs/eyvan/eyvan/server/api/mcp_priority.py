# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared HTTP and MCP inputs for reviewing and applying workload priority changes."""

from __future__ import annotations

import re
import typing as tp

from fastapi import Depends, FastAPI, Response
from pydantic import AwareDatetime, Field, field_validator

from eyvan.records import Principal
from eyvan.server.api._http import ApiModel, IdempotencyHeader, SafePathId
from eyvan.server.api.auth import authenticated_principal

if tp.TYPE_CHECKING:
    from eyvan.server.api.mcp_routes import McpScope
    from eyvan.server.service import ControlPlaneService

_Principal = tp.Annotated[Principal, Depends(authenticated_principal)]
_WorkloadId = tp.Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")]


class PriorityProposal(ApiModel):
    band: tp.Literal["batch", "interactive", "production", "debug", "short"]
    intra_band_priority: int = Field(strict=True, ge=0, le=1000)
    reason: str = Field(min_length=1, max_length=512, pattern=r"\S")
    expires_at: AwareDatetime | None = Field(
        default=None,
        description=(
            "Future ISO 8601 timestamp with timezone. Required except for batch. "
            "Expiry and submitted runtime estimate must each fit the band limit: "
            "debug 15 minutes, short 30 minutes, interactive 1 hour. "
            "Production and batch expiry: at most 7 days. Production also requires fleet management permission."
        ),
    )

    @field_validator("expires_at", mode="before")
    @classmethod
    def _timestamp(cls, value: object) -> object:
        # AwareDatetime would also accept Unix seconds, including numeric strings.
        if value is not None and (
            not isinstance(value, str)
            or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|[+-]\d\d:\d\d)", value)
        ):
            raise ValueError("expires_at must be an ISO 8601 timestamp with an explicit timezone")
        return value


class PriorityChange(PriorityProposal):
    expected_generation: int = Field(strict=True, ge=1)
    expected_revision: int = Field(strict=True, ge=0)
    confirm: tp.Literal[True]

    @field_validator("confirm", mode="before")
    @classmethod
    def _confirmed(cls, value: object) -> object:
        if value is not True:
            raise ValueError("Explicit confirm=true is required")
        return value


class PreviewPriorityTool(PriorityProposal):
    workload_id: _WorkloadId


class ReprioritizeTool(PriorityChange):
    workload_id: _WorkloadId
    idempotency_key: str = Field(min_length=1, max_length=200)


async def preview_priority_change(
    svc: ControlPlaneService, p: Principal, sc: McpScope, args: dict[str, object]
) -> dict[str, object]:
    proposal = PreviewPriorityTool.model_validate(args)
    return await svc.preview_priority_change(p, expected_scope=sc.require(), **proposal.model_dump())


async def reprioritize_workload(
    svc: ControlPlaneService, p: Principal, sc: McpScope, args: dict[str, object]
) -> dict[str, object]:
    from eyvan.server.api.mcp_workflows import _confirmed_key

    key = _confirmed_key(args)
    change = ReprioritizeTool.model_validate(args)
    return await svc.reprioritize_workload(
        p, expected_scope=sc.require(), idempotency_key=key, **change.model_dump(exclude={"confirm", "idempotency_key"})
    )


def register_priority_routes(app: FastAPI, *, service: ControlPlaneService) -> None:
    @app.post("/api/v1/workloads/{workload_id}/priority/preview", tags=["workloads"])
    async def preview_priority_change(
        workload_id: SafePathId, body: PriorityProposal, principal: _Principal
    ) -> dict[str, object]:
        return await service.preview_priority_change(principal, workload_id, **body.model_dump())

    @app.post("/api/v1/workloads/{workload_id}/priority", tags=["workloads"])
    async def reprioritize_workload(
        workload_id: SafePathId,
        body: PriorityChange,
        principal: _Principal,
        idempotency_key: IdempotencyHeader,
        response: Response,
    ) -> dict[str, object]:
        receipt = await service.reprioritize_workload(
            principal, workload_id, idempotency_key=idempotency_key, **body.model_dump(exclude={"confirm"})
        )
        if receipt["replayed"]:
            response.headers["Idempotent-Replay"] = "true"
        return receipt
