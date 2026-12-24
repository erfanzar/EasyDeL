# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fleet-admin-only attachment bridge for a local loopback development plane."""

from __future__ import annotations

import asyncio
import subprocess
import typing as tp
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi import Path as ApiPath
from pydantic import BaseModel, ConfigDict, Field

from eyvan.capacity.providers.gcp.tpu_discovery import DiscoveryIndex, refresh_in_background
from eyvan.capacity.providers.gcp.tpu_nodes import GCLOUD_ACCOUNT_PATTERN
from eyvan.config import EyvanSettings
from eyvan.records import CapacityPoolRecord, CellRecord, CellState, Permission, Principal, utcnow
from eyvan.server.api.auth import authenticated_principal
from eyvan.server.api.server_bind import ServerBindPolicy
from eyvan.server.local.attach_job import JOB_ID_PATTERN, AttachmentJobs, AttachmentRequest, run_plan
from eyvan.server.service import ControlPlaneService

_Principal = tp.Annotated[Principal, Depends(authenticated_principal)]
_JobId = tp.Annotated[str, ApiPath(pattern=JOB_ID_PATTERN)]


class DiscoverySelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled_accounts: list[tp.Annotated[str, Field(pattern=GCLOUD_ACCOUNT_PATTERN)]] = Field(max_length=256)


def _discovery_index(request: Request) -> DiscoveryIndex:
    state = request.app.state
    if getattr(state, "discovery_index", None) is None:
        state.discovery_index = DiscoveryIndex()
    return state.discovery_index


async def require_discovery_account(request: Request, account: str, project: str) -> None:
    """After loopback/admin checks, only accept pairs seen by that enabled login."""
    snapshot = await asyncio.to_thread(_discovery_index(request).load)
    if snapshot is None or not any(
        a.enabled and not a.error and a.account == account and project in a.projects for a in snapshot.accounts
    ):
        raise HTTPException(status_code=403, detail="Choose an enabled account and one of its discovered projects.")


def _fleet_cell_states(
    pools: tp.Sequence[CapacityPoolRecord], cells: tp.Sequence[CellRecord]
) -> dict[str, dict[str, tp.Any]]:
    """Return each connected fleet's live cell state and recent backoff summary."""

    from eyvan.capacity.acquisition_backoff import pool_acquisition_backoffs

    now = utcnow()
    pool_fleet = {pool.id: pool.fleet_name for pool in pools}
    backoffs = pool_acquisition_backoffs(pools, (cell for cell in cells if cell.pool_id in pool_fleet), now)
    by_fleet: dict[str, list[CellRecord]] = {fleet: [] for fleet in pool_fleet.values()}
    for cell in cells:
        if (fleet := pool_fleet.get(cell.pool_id or "")) is not None and cell.state is not CellState.DELETED:
            by_fleet[fleet].append(cell)
    states: dict[str, dict[str, tp.Any]] = {}
    for fleet, live in by_fleet.items():
        streaks = [s for pid, s in backoffs.items() if pool_fleet.get(pid) == fleet and s.recent(now)]
        streak = min(streaks, key=lambda s: s.next_attempt_at) if streaks else None
        if any(cell.state is CellState.READY for cell in live):
            state = "ready"
        elif streak is not None and not any(
            cell.state is CellState.REGISTERING and not cell.availability.consecutive_failures for cell in live
        ):
            state = "failing"
        else:
            state = "connecting" if live else "waiting"
        fail = streak if state == "failing" else None
        states[fleet] = {
            "cell_state": state,
            "last_error": fail.last_error if fail is not None else None,
            "next_attempt_at": fail.next_attempt_at.isoformat() if fail is not None else None,
        }
    return states


def _summary(plan: dict[str, tp.Any]) -> dict[str, tp.Any]:
    """Extract display facts from the CLI's fleet YAML without inventing defaults."""

    import yaml

    hosts = len(plan.get("endpoints", []))
    try:
        fleet = yaml.safe_load(plan.get("fleet_yaml", ""))
        pool = next(iter(fleet.get("pools", {}).values()), {})
        return {
            "shape": pool.get("accelerator_type"),
            "hosts": hosts,
            "capacity_class": fleet.get("capacity_class"),
            "endpoint_mode": pool.get("provider_options", {}).get("endpoint_mode"),
        }
    except (yaml.YAMLError, AttributeError, TypeError):
        return {"shape": None, "hosts": hosts, "capacity_class": None, "endpoint_mode": None}


def is_loopback_development(server_bind: ServerBindPolicy, settings: EyvanSettings) -> bool:
    """Return whether this plane supports local attachments."""

    return server_bind.is_loopback and settings.dev_auth_enabled


def register_attachment_routes(
    app: FastAPI, *, settings: EyvanSettings, service: ControlPlaneService, server_bind: ServerBindPolicy
) -> None:
    """Register local attachment routes, guarded before any disk or subprocess I/O."""

    def authorize(principal: Principal) -> None:
        service.authorizer.require(principal, Permission.MANAGE_FLEET)
        if not is_loopback_development(server_bind, settings):
            raise HTTPException(
                status_code=403,
                detail=(
                    "Attachments require a local loopback development plane. Run `eyvan up` on this machine, "
                    "or use `eyvan gcp connect` on the plane's host."
                ),
            )

    def plane_url(request: Request) -> str:
        server = request.scope.get("server")
        if server is None:
            raise HTTPException(status_code=503, detail="Cannot resolve the local plane's listening port.")
        host = f"[{server_bind.host}]" if ":" in server_bind.host else server_bind.host
        return f"{'https' if settings.tls_enabled else 'http'}://{host}:{server[1]}"

    def jobs(request: Request) -> AttachmentJobs:
        directory: Path | None = getattr(request.app.state, "attachments_directory", None)
        return AttachmentJobs(directory)

    async def payload(request: Request, body: AttachmentRequest, principal: Principal) -> dict[str, tp.Any]:
        if body.account is not None and body.project is not None:
            await require_discovery_account(request, body.account, body.project)
        return {"request": body.model_dump(), "url": plane_url(request), "user": principal.subject}

    @app.post("/api/v1/attachments/plan", tags=["attachments"])
    async def attachment_plan(request: Request, body: AttachmentRequest, principal: _Principal) -> dict[str, tp.Any]:
        """Preview an existing TPU/SSH attachment without mutating the host or fleet."""
        authorize(principal)
        try:
            plan = await asyncio.to_thread(run_plan, await payload(request, body, principal))
        except subprocess.TimeoutExpired:
            raise HTTPException(
                status_code=504, detail="Attachment preview timed out after 120 seconds; check SSH access."
            ) from None
        except (OSError, ValueError) as error:
            detail = str(error) if isinstance(error, ValueError) else "Could not start the local attachment CLI."
            raise HTTPException(status_code=502, detail=detail) from None
        return {**plan, "summary": _summary(plan)}

    @app.post("/api/v1/attachments", status_code=202, tags=["attachments"])
    async def start_attachment(request: Request, body: AttachmentRequest, principal: _Principal) -> dict[str, tp.Any]:
        """Start a durable detached CLI job that survives local plane redeployment."""
        authorize(principal)
        return await asyncio.to_thread(jobs(request).start, await payload(request, body, principal))

    @app.get("/api/v1/attachments", tags=["attachments"])
    async def recent_attachments(request: Request, principal: _Principal) -> dict[str, tp.Any]:
        """List recent local attachment jobs with their progress and terminal result."""
        authorize(principal)
        return {"jobs": await asyncio.to_thread(jobs(request).recent, url=plane_url(request))}

    @app.put("/api/v1/attachments/discovery-accounts", tags=["attachments"])
    async def select_discovery_accounts(
        request: Request, body: DiscoverySelection, principal: _Principal
    ) -> DiscoverySelection:
        """Choose which signed-in accounts Eyvan scans, without changing gcloud's active account."""
        authorize(principal)
        index = _discovery_index(request)
        try:
            await asyncio.to_thread(index.set_enabled_accounts, body.enabled_accounts)
        except ValueError:
            raise HTTPException(status_code=422, detail="Select only signed-in accounts, without duplicates.") from None
        if getattr(request.app.state, "discovery_refresh", True):
            await asyncio.to_thread(refresh_in_background, index, max_age_s=-1)
        return body

    @app.get("/api/v1/attachments/discovered", tags=["attachments"])
    async def discovered_tpus(request: Request, principal: _Principal) -> dict[str, tp.Any]:
        """List discovered TPU VMs with their live connected fleet cell state."""
        authorize(principal)
        index = _discovery_index(request)
        snapshot = await asyncio.to_thread(index.load)
        if getattr(request.app.state, "discovery_refresh", True):
            await asyncio.to_thread(refresh_in_background, index)
        pools = [pool for pool in await service.list_capacity_pools(principal) if pool.enabled]
        if snapshot is None:
            return {"discovered_at": None, "tpus": [], "skipped": {}, "projects": []}
        states = _fleet_cell_states(pools, await service.list_cells(principal))
        document = snapshot.as_document()
        if not snapshot.discovered_at:
            document["discovered_at"] = None
        _EMPTY = {"cell_state": None, "last_error": None, "next_attempt_at": None}
        for tpu in document["tpus"]:
            state = states.get(tpu["fleet"])
            tpu.update(connected=state is not None, **(state if state is not None else _EMPTY))
        document.pop("version", None)
        return document

    @app.get("/api/v1/attachments/{attachment_id}", tags=["attachments"])
    async def get_attachment(request: Request, attachment_id: _JobId, principal: _Principal) -> dict[str, tp.Any]:
        """Read durable attachment job progress."""
        authorize(principal)
        try:
            return await asyncio.to_thread(jobs(request).get, attachment_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Attachment job not found on this machine.") from None
