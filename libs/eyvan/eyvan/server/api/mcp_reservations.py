# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only reservation tools. Scope is resolved by the MCP transport alone."""

from __future__ import annotations

import typing as tp

from pydantic import Field

from eyvan.server.api._http import StrictModel
from eyvan.server.api.team_routes import CALENDAR_MAX_LIMIT, CALENDAR_MAX_OFFSET, ReservationSpec, public_reservation

if tp.TYPE_CHECKING:
    from eyvan.records import Principal
    from eyvan.server.api.mcp_routes import McpScope
    from eyvan.server.service import ControlPlaneService


class _CalendarPage(StrictModel):
    offset: int = Field(default=0, strict=True, ge=0, le=CALENDAR_MAX_OFFSET)
    limit: int = Field(default=25, strict=True, ge=1, le=CALENDAR_MAX_LIMIT)


async def preview_reservation(
    svc: ControlPlaneService, principal: Principal, sc: McpScope, args: dict[str, object]
) -> dict[str, object]:
    org_id, project_id = sc.require()
    spec = ReservationSpec.model_validate(args)
    return public_reservation(
        await svc.preview_reservation(principal, org_id=org_id, project_id=project_id, **spec.model_dump())
    )


async def queue_calendar(
    svc: ControlPlaneService, principal: Principal, sc: McpScope, args: dict[str, object]
) -> dict[str, object]:
    org_id, project_id = sc.require()
    page = _CalendarPage.model_validate(args)
    return public_reservation(
        await svc.queue_calendar(principal, org_id=org_id, project_id=project_id, offset=page.offset, limit=page.limit)
    )
