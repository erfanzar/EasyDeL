# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""FastAPI transport for the Eyvan cell agent."""

from __future__ import annotations

import inspect
import logging
import typing as tp
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from eyvan._internal.build_identity import build_identity
from eyvan._internal.json_types import JsonObject
from eyvan._internal.trace_context import remote_trace_parent
from eyvan.capacity.drivers.base import (
    CapacityProviderError,
    DriverBusyError,
    StaleMutationError,
    UnsupportedCapabilityError,
)
from eyvan.config import EyvanSettings
from eyvan.worker.agent.models import (
    AgentBuild,
    CapacityProviderFailure,
    ExecRequest,
    MutationConflictCode,
)
from eyvan.worker.agent.service import CellAgentService
from eyvan.worker.runtime._runtime_common import agent_build_from_identity, verify_bearer_credential

logger = logging.getLogger(__name__)


def _json_error_handler(status_code: int, code: str) -> tp.Callable[[Request, Exception], tp.Awaitable[JSONResponse]]:
    async def handler(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=status_code, content={"detail": str(exc), "code": code})

    return handler


def create_agent_app(
    service: CellAgentService | None = None,
    settings: EyvanSettings | None = None,
    *,
    allow_unauthenticated: bool = False,
) -> FastAPI:
    """Create the authenticated cell-agent API."""
    build_identity()
    settings = settings or EyvanSettings.from_env()
    if settings.agent_shared_secret is None:
        if not allow_unauthenticated:
            raise ValueError(
                "EYVAN_AGENT_SHARED_SECRET is required to start the cell agent; pass "
                "--allow-unauthenticated or set EYVAN_AGENT_ALLOW_UNAUTHENTICATED=1 to run "
                "without authentication for local development"
            )
        logger.warning(
            "EYVAN_AGENT_SHARED_SECRET is not set and unauthenticated access was explicitly allowed: "
            "every cell-agent endpoint (capacity apply, workload submit, release) is reachable "
            "WITHOUT credentials — do not use this outside local development"
        )
    service = service or CellAgentService(settings=settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> tp.AsyncIterator[None]:
        try:
            yield
        finally:
            if callable(close := getattr(service, "close", None)):
                close()

    app = FastAPI(title="Eyvan Cell Agent", version="1.0.0", docs_url=None, redoc_url=None, lifespan=lifespan)

    def authenticate_credentials(authorization: str | None = Header(default=None)) -> None:
        verify_bearer_credential(authorization, settings.agent_shared_secret, detail="invalid cell-agent credential")

    async def authenticate(
        request: Request, _authenticated: None = Depends(authenticate_credentials)
    ) -> tp.AsyncIterator[None]:
        with remote_trace_parent(request.headers.get("traceparent"), enabled=settings.correlation_enabled):
            yield

    auth = [Depends(authenticate)]
    for exc_type, status_code, code in (
        (StaleMutationError, 409, MutationConflictCode.STALE_MUTATION.value),
        (DriverBusyError, 409, MutationConflictCode.DRIVER_BUSY.value),
        (UnsupportedCapabilityError, 501, "unsupported_capability"),
        (ValueError, 400, "invalid_configuration"),
    ):
        app.add_exception_handler(exc_type, _json_error_handler(status_code, code))

    @app.exception_handler(CapacityProviderError)
    async def capacity_provider_error_handler(_request: Request, exc: CapacityProviderError) -> JSONResponse:
        return JSONResponse(
            status_code=502,
            content=CapacityProviderFailure(detail=exc.diagnostic, code=exc.code).model_dump(mode="json"),
        )

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/v1/build", dependencies=auth)
    def build() -> AgentBuild:
        return agent_build_from_identity()

    @app.post("/api/v1/cells/{cell_id}/workloads/{remote_id}/exec", dependencies=auth, response_model=None)
    def exec_in_workload(cell_id: str, remote_id: str, body: ExecRequest) -> JsonObject:
        kwargs: dict[str, tp.Any] = {"timeout_s": body.timeout_s}
        if body.runtime_rank is not None:
            kwargs["runtime_rank"] = body.runtime_rank
        return service.exec_in_workload(cell_id, remote_id, body.command, **kwargs)

    def _bind(name: str) -> tp.Callable[..., tp.Any]:
        target = getattr(CellAgentService, name)
        hints = tp.get_type_hints(target)
        sig = inspect.signature(target)
        params = [p.replace(annotation=hints.get(p.name, p.annotation)) for p in list(sig.parameters.values())[1:]]

        def endpoint(*args: tp.Any, **kwargs: tp.Any) -> tp.Any:
            return getattr(service, name)(*args, **kwargs)

        endpoint.__name__ = name
        endpoint.__annotations__ = {k: v for k, v in hints.items() if k != "self"}
        endpoint.__signature__ = sig.replace(  # type: ignore[attr-defined]
            parameters=params, return_annotation=hints.get("return", sig.return_annotation)
        )
        return endpoint

    c = "/api/v1/cells/{cell_id}"
    w = f"{c}/workloads/{{remote_id}}"
    gc = "/api/v1/cells/{coordinator_cell_id}"
    g = f"{gc}/workload-gangs/{{workload_id}}/{{remote_id}}"
    routes: tuple[tuple[str, str, str, dict[str, tp.Any]], ...] = (
        ("GET", "/api/v1/capabilities", "capabilities", {}),
        ("GET", "/api/v1/cells", "inventory", {}),
        ("GET", f"{c}/worker-builds", "worker_builds", {}),
        ("GET", c, "observe", {"response_model_exclude_none": True}),
        ("POST", f"{c}/reconcile", "reconcile", {"response_model_exclude_none": True}),
        ("PUT", f"{c}/capacity", "apply_capacity", {"response_model_exclude_none": True}),
        ("POST", f"{c}/drain", "drain", {"response_model_exclude_none": True}),
        ("DELETE", c, "release", {"response_model_exclude_none": True}),
        ("POST", f"{c}/ingress-ports", "ensure_cell_ingress_ports", {}),
        ("POST", f"{c}/stage-actions", "stage_asset", {}),
        ("POST", f"{c}/workloads", "submit", {}),
        ("POST", f"{gc}/workload-gangs", "submit_gang", {}),
        ("GET", w, "workload", {}),
        ("POST", f"{w}/stop", "stop", {}),
        ("POST", f"{w}/retire", "retire", {}),
        ("POST", f"{w}/checkpoint", "checkpoint", {}),
        ("POST", f"{w}/reclaim-notice", "reclaim_notice", {}),
        ("GET", f"{w}/logs", "logs", {"response_class": PlainTextResponse}),
        ("GET", f"{w}/log-page", "log_page", {"response_model": None}),
        ("GET", f"{w}/process-status", "process_status", {"response_model": None}),
        ("GET", g, "gang_workload", {}),
        ("POST", f"{g}/stop", "stop_gang", {}),
        ("POST", f"{g}/retire", "retire_gang", {}),
        ("POST", f"{g}/reclaim-notice", "reclaim_notice_gang", {}),
        ("GET", f"{g}/logs", "gang_logs", {"response_class": PlainTextResponse}),
    )
    for method, path, attr, extra in routes:
        app.add_api_route(path, _bind(attr), methods=[method], dependencies=auth, **extra)
    return app
