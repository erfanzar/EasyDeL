# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""FastAPI transport for the Eyvan control-plane service."""

from __future__ import annotations

import argparse
import asyncio
import collections
import hmac
import importlib
import inspect
import ipaddress
import json
import logging
import os
import re
import secrets
import sys
import threading
import time
import typing as tp
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from starlette.types import Receive, Scope, Send
from starlette.websockets import WebSocketClose

from eyvan._internal.client_version import CLIENT_VERSION_HEADER, is_client_supported, stale_client_message
from eyvan._internal.correlation import canonical_correlation_id
from eyvan._internal.json_types import JsonObject, model_json
from eyvan.server.api._http import (
    IdempotencyHeader,
    fast_json_response,
    list_adapter,
    model_fields,
    verify_workload_capability,
)
from eyvan.server.api.sse import KEEPALIVE_FRAME, sse_frame, sse_response

if tp.TYPE_CHECKING:
    from prometheus_client import CollectorRegistry
    from sqlalchemy.ext.asyncio import AsyncEngine

    import eyvan.records as _rec
    import eyvan.server.api.schemas as _sch
    from eyvan._internal.observability import EyvanMetrics
    from eyvan._internal.platform import EyvanPlatformConfig
    from eyvan.artifacts.transfers import ManagedArtifactAccess
    from eyvan.capacity.autoscale.service import TpuQuotaDiscovery
    from eyvan.capacity.providers.gcp.quota_discovery import TpuQuotaAvailability
    from eyvan.config import EyvanSettings
    from eyvan.server.api.auth import TokenVerifier, authenticated_principal
    from eyvan.server.api.server_bind import ServerBindPolicy
    from eyvan.server.api.server_startup import ServerStartupSettings
    from eyvan.server.persistence.base import Repository
    from eyvan.server.service.collaboration import CollaborationStore
    from eyvan.server.service.control_plane import ControlPlaneService
    from eyvan.soak_evidence import SoakEvidenceStore

    _Principal = tp.Annotated[_rec.Principal, Depends(authenticated_principal)]

logger = logging.getLogger(__name__)

UNMATCHED_ROUTE_LABEL = "<unmatched>"
EXPANSION_ADMISSION_HEADER = "Eyvan-Expansion-Admission"
CORRELATION_HEADER = "X-Eyvan-Correlation-ID"
_AUDIT_STREAM_LOOKBACK = 256
_LOG_STREAM_POLL_S = 1.0
_AUDIT_STREAM_DEDUPE_LIMIT = 4096
ASSISTANT_SAVE_DRAIN_S = 30.0
TPU_QUOTA_CACHE_TTL_S = 120.0
TPU_QUOTA_READ_DEADLINE_S = 25.0

_ScopeParam = tp.Annotated[str, Query(min_length=1, max_length=128)]
_ArtifactToken = tp.Annotated[str, Header(alias="X-Eyvan-Artifact-Token", min_length=1)]
_WorkloadToken = tp.Annotated[str, Header(alias="X-Eyvan-Workload-Token", min_length=1)]
_SecretToken = tp.Annotated[str, Header(alias="X-Eyvan-Secret-Token", min_length=1)]
_PATH_PARAM_RE = re.compile(r"\{(\w+)\}")
_SUBMIT_OWNER_FIELDS = frozenset(
    "id org_id project_id created_by spec state attempt generation created_at updated_at failure_reason "
    "scheduling_reason".split()
)
_LEGACY_SCOPED_ARTIFACTS = frozenset(
    (("POST", "/api/v1/artifacts/holds"), ("DELETE", "/api/v1/artifacts/holds"), ("GET", "/api/v1/artifacts/references"))
)
_COMMON_SEC_HDRS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
)
_SEC_HDR_NAMES = frozenset((b"content-security-policy", *(k for k, _ in _COMMON_SEC_HDRS)))
_CSP_BASE = (
    b"font-src 'self' https://fonts.gstatic.com; connect-src 'self'; "
    b"object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
)
_DASHBOARD_SEC_HDRS: tuple[tuple[bytes, bytes], ...] = (
    (
        b"content-security-policy",
        b"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        b"img-src 'self' data: blob:; media-src 'self' blob:; " + _CSP_BASE,
    ),
    *_COMMON_SEC_HDRS,
)
_DOCS_SEC_HDRS: tuple[tuple[bytes, bytes], ...] = (
    (
        b"content-security-policy",
        b"default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
        b"style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://fonts.googleapis.com; "
        b"img-src 'self' data: https://fastapi.tiangolo.com; " + _CSP_BASE,
    ),
    *_COMMON_SEC_HDRS,
)

# PEP 562 lazy module exports keep `import eyvan.server.api.app` minimal and preserve all monkeypatch seams.
_LAZY_IMPORTS: dict[str, tuple[str, str | None]] = {
    "uvicorn": ("uvicorn", None),
    "create_async_engine": ("sqlalchemy.ext.asyncio", "create_async_engine"),
    "SqlAlchemyRepository": ("eyvan.server.persistence.sqlalchemy", "SqlAlchemyRepository"),
    "ArtifactTokenSigner": ("eyvan.artifacts.managed", "ArtifactTokenSigner"),
    "authenticated_principal": ("eyvan.server.api.auth", "authenticated_principal"),
    "build_identity": ("eyvan._internal.build_identity", "build_identity"),
    "load_platform_config": ("eyvan._internal.platform", "load_platform_config"),
    "read_secret": ("eyvan.secrets", "read_secret"),
}
_HYDRATED = False


def __getattr__(name: str) -> tp.Any:
    spec = _LAZY_IMPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(spec[0])
    val = mod if spec[1] is None else getattr(mod, spec[1])
    globals()[name] = val
    return val


def _attr(name: str) -> tp.Any:
    """Resolve a module global (respecting test monkeypatches) or lazily import it."""
    return globals()[name] if name in globals() else __getattr__(name)


def _hydrate_route_types() -> tp.Any:
    """Populate module globals needed by FastAPI to evaluate postponed route annotations."""
    global _HYDRATED
    ns = globals()
    if _HYDRATED:
        return ns["_Principal"]
    import eyvan.records as rec_mod
    import eyvan.server.api.schemas as sch_mod

    ns.setdefault("_rec", rec_mod)
    ns.setdefault("_sch", sch_mod)
    ns.setdefault("_Principal", tp.Annotated[rec_mod.Principal, Depends(_attr("authenticated_principal"))])
    _HYDRATED = True
    return ns["_Principal"]


class SecretRotationRequest(BaseModel):
    """Body of the signed-credential rotation route (kept materialless for wire compatibility)."""

    overlap_s: float | None = Field(default=None, ge=0)


NO_DASHBOARD_PAGE = (
    '<!doctype html><meta charset="utf-8"><title>Eyvan control plane</title>'
    '<meta name="viewport" content="width=device-width,initial-scale=1"><style>'
    ":root{color-scheme:light dark}"
    "body{margin:0;min-height:100vh;display:grid;place-items:center;"
    "font:16px/1.6 ui-sans-serif,system-ui,-apple-system,sans-serif}"
    "main{max-width:34rem;padding:2rem}h1{font-size:1.1rem;font-weight:600;margin:0 0 .25rem;letter-spacing:.01em}"
    "p{margin:0 0 1rem;opacity:.75}"
    "code{font:.875rem ui-monospace,SFMono-Regular,Menlo,monospace;padding:.1rem .35rem;"
    "border-radius:.25rem;background:color-mix(in srgb,currentColor 8%,transparent)}"
    "ul{margin:0;padding:0;list-style:none;display:grid;gap:.6rem}li{display:grid;gap:.15rem}"
    "span{font-size:.875rem;opacity:.6}</style><main><h1>Eyvan control plane</h1>"
    "<p>This plane serves the API. It is not hosting the dashboard bundle.</p><ul>"
    "<li><code>eyvan dashboard-dev</code><span>run the UI against this plane from a source checkout</span></li>"
    "<li><code>/healthz</code><span>whether this plane is up</span></li>"
    "<li><code>/docs</code><span>the API this plane does serve</span></li></ul></main>\n"
)


def dashboard_bundle() -> Path | None:
    """Return the dashboard bundle directory this plane should serve, if present."""
    if configured := os.environ.get("EYVAN_DASHBOARD_DIR"):
        return directory if (directory := Path(configured)).is_dir() else None
    here = Path(__file__).resolve()
    return next(
        (
            d
            for d in (here.parents[3] / "dashboard/dist", here.parents[2] / "_dashboard")
            if (d / "index.html").is_file()
        ),
        None,
    )


class DashboardRoot:
    """Serve whichever dashboard bundle exists when a request arrives.

    The bundle is looked up per request, not once at startup: a plane started
    before `npm run build` (or before a head stages its bundle) serves the UI as
    soon as it appears, and falls back to `NO_DASHBOARD_PAGE` if it goes away,
    without a restart either way.
    """

    def __init__(self) -> None:
        self._static: tuple[Path, StaticFiles] | None = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (directory := dashboard_bundle()) is not None:
            if self._static is None or self._static[0] != directory:
                self._static = (directory, StaticFiles(directory=directory, html=True))
            await self._static[1](scope, receive, send)
            return
        if scope["type"] != "http":
            await WebSocketClose()(scope, receive, send)
            return
        # Same order as StaticFiles, so a plane answers alike with or without a bundle.
        if scope["method"] not in ("GET", "HEAD"):
            raise HTTPException(status_code=405)
        if scope["path"].removeprefix(scope.get("root_path", "")) not in ("", "/"):
            raise HTTPException(status_code=404)
        await HTMLResponse(NO_DASHBOARD_PAGE)(scope, receive, send)


@dataclass(frozen=True, slots=True)
class _TpuQuotaReading:
    capacity_class: _rec.CapacityClass
    refreshed_at: datetime
    rows: tuple[TpuQuotaAvailability, ...] = ()
    failure: str | None = None
    cached: bool = False


def _norm_opt_str(value: str | None) -> str | None:
    return stripped if isinstance(value, str) and (stripped := value.strip()) else None


def _accepts_quota_account(discovery: TpuQuotaDiscovery) -> bool:
    params = inspect.signature(discovery.discover).parameters
    return "account" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _read_tpu_quota(
    discovery: TpuQuotaDiscovery,
    *,
    project: str,
    zones: tuple[str, ...],
    capacity_class: _rec.CapacityClass,
    account: str | None = None,
) -> _TpuQuotaReading:
    from eyvan.capacity.providers.gcp.quota_discovery import GcloudQuotaError
    from eyvan.records import CapacityClass, utcnow

    kw: dict[str, tp.Any] = {"project": project, "zones": zones, "preemptible": capacity_class is CapacityClass.SPOT}
    if account is not None and _accepts_quota_account(discovery):
        kw["account"] = account
    try:
        return _TpuQuotaReading(capacity_class, utcnow(), rows=tuple(discovery.discover(**kw)))
    except (GcloudQuotaError, OSError, ValueError) as exc:
        return _TpuQuotaReading(capacity_class, utcnow(), failure=str(exc))


class TpuQuotaCache:
    """Single-flight, age-stating cache over read-only provider quota discovery."""

    _MAX_ENTRIES = 256

    def __init__(self, *, ttl_s: float = TPU_QUOTA_CACHE_TTL_S, deadline_s: float = TPU_QUOTA_READ_DEADLINE_S):
        if ttl_s < 0:
            raise ValueError("ttl_s must not be negative")
        if deadline_s <= 0:
            raise ValueError("deadline_s must be positive")
        self.ttl_s, self.deadline_s = ttl_s, deadline_s
        self._readings: collections.OrderedDict[tp.Any, _TpuQuotaReading] = collections.OrderedDict()
        self._inflight: dict[tp.Any, asyncio.Task[_TpuQuotaReading]] = {}
        self._lock = asyncio.Lock()

    async def read(
        self,
        *,
        discovery: TpuQuotaDiscovery,
        project: str,
        zones: tuple[str, ...],
        capacity_class: _rec.CapacityClass,
        refresh: bool = False,
        account: str | None = None,
    ) -> _TpuQuotaReading:
        from eyvan.records import utcnow

        norm_acct = _norm_opt_str(account)
        key = (project, zones, capacity_class, norm_acct)
        async with self._lock:
            reading = self._readings.get(key)
            if reading is not None and not refresh and (utcnow() - reading.refreshed_at).total_seconds() < self.ttl_s:
                return replace(reading, cached=True)
            task = self._inflight.get(key)
            if task is None or task.done():
                task = asyncio.create_task(self._refresh(key, discovery, project, zones, capacity_class, norm_acct))
                self._inflight[key] = task
        try:
            return await asyncio.wait_for(asyncio.shield(task), self.deadline_s)
        except TimeoutError:
            if reading is not None:
                return replace(reading, cached=True)
            return _TpuQuotaReading(
                capacity_class,
                utcnow(),
                failure=(
                    f"provider quota discovery for {project!r} did not answer within "
                    f"{self.deadline_s:.0f}s; it is still running and a later read will report it"
                ),
            )

    async def _refresh(
        self,
        key: tp.Any,
        discovery: TpuQuotaDiscovery,
        project: str,
        zones: tuple[str, ...],
        capacity_class: _rec.CapacityClass,
        account: str | None,
    ) -> _TpuQuotaReading:
        try:
            reading = await asyncio.to_thread(
                _read_tpu_quota, discovery, project=project, zones=zones, capacity_class=capacity_class, account=account
            )
            async with self._lock:
                self._readings[key] = reading
                self._readings.move_to_end(key)
                while len(self._readings) > self._MAX_ENTRIES:
                    self._readings.popitem(last=False)
            return reading
        finally:
            async with self._lock:
                if self._inflight.get(key) is asyncio.current_task():
                    self._inflight.pop(key, None)


class _EyvanControlPlaneMiddleware:
    """Single pure-ASGI middleware for client-version enforcement, /v1/ rewrite, metrics, and HTML CSP."""

    def __init__(self, app: tp.Any, *, fastapi_app: FastAPI, settings: EyvanSettings, metrics: EyvanMetrics) -> None:
        self.app, self._fastapi_app = app, fastapi_app
        self._min_client_version = settings.min_client_version
        self._client_version_hdr = CLIENT_VERSION_HEADER.lower().encode("latin-1")
        self._api_requests = metrics.api_requests
        self._counters: dict[tuple[str, str], tp.Any] = {}
        self._doc_endpoints: frozenset[tp.Any] | None = None

    def _get_doc_endpoints(self) -> frozenset[tp.Any]:
        if self._doc_endpoints is None:
            app = self._fastapi_app
            doc_paths = {app.docs_url, app.redoc_url, app.swagger_ui_oauth2_redirect_url}
            self._doc_endpoints = frozenset(
                r.endpoint
                for r in app.routes
                if getattr(r, "name", None) in {"swagger_ui_html", "redoc_html", "swagger_ui_redirect"}
                and getattr(r, "path", None) in doc_paths
            )
        return self._doc_endpoints

    def _inc(self, scope: dict[str, tp.Any], result: str) -> None:
        path = getattr(scope.get("route"), "path", None)
        key = (path if isinstance(path, str) else UNMATCHED_ROUTE_LABEL, result)
        if (counter := self._counters.get(key)) is None:
            counter = self._api_requests.labels(operation=key[0], result=result)
            if len(self._counters) < 2048:
                self._counters[key] = counter
        counter.inc()

    async def __call__(self, scope: dict[str, tp.Any], receive: tp.Any, send: tp.Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path: str = scope["path"]
        if (minimum := self._min_client_version) and path.startswith(("/api/v1/", "/v1/")):
            reported = next(
                (v.decode("latin-1") for n, v in scope.get("headers", ()) if n.lower() == self._client_version_hdr),
                None,
            )
            if not is_client_supported(reported, minimum):
                body = json.dumps(
                    {
                        "detail": stale_client_message(reported, minimum),
                        "code": "client_too_old",
                        "context": {"client_version": reported, "minimum_client_version": minimum},
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                hdrs = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode("ascii"))]
                await send({"type": "http.response.start", "status": 426, "headers": hdrs})
                await send({"type": "http.response.body", "body": body})
                return
        if path.startswith("/v1/"):
            scope["path"] = "/api" + path
        status_code = 500

        async def send_wrapper(message: dict[str, tp.Any]) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                raw_hdrs = message.get("headers", ())
                if any(n.lower() == b"content-type" and v.startswith(b"text/html") for n, v in raw_hdrs):
                    extra = _DOCS_SEC_HDRS if scope.get("endpoint") in self._get_doc_endpoints() else _DASHBOARD_SEC_HDRS
                    message = {
                        **message,
                        "headers": [h for h in raw_hdrs if h[0].lower() not in _SEC_HDR_NAMES] + list(extra),
                    }
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            self._inc(scope, "error")
            raise
        self._inc(scope, str(status_code))


def _clean_validation_errors(errors: tp.Sequence[tp.Mapping[str, tp.Any]]) -> list[dict[str, tp.Any]]:
    return [{k: v for k, v in err.items() if k not in {"input", "ctx"}} for err in errors]


def _artifact_token_key(settings: EyvanSettings) -> bytes:
    """Resolve an explicit key, a stable local key, or an ephemeral in-memory development key."""
    from eyvan.config import RepositoryBackend
    from eyvan.server.api.server_startup import NON_LOCAL_REPOSITORY_REQUIRES_ARTIFACT_TOKEN_KEY

    if settings.artifact_token_key is not None:
        return settings.artifact_token_key.encode()
    if settings.repository_backend is RepositoryBackend.LOCAL:
        from eyvan.server.local.profile import LocalArtifactTokenKeyStore

        return LocalArtifactTokenKeyStore(settings.local_artifact_token_key_path).load_or_create()
    if settings.repository_backend is RepositoryBackend.MEMORY:
        logger.warning(
            "EYVAN_ARTIFACT_TOKEN_KEY is not set; managed-artifact tokens minted by this in-memory "
            "development process stop verifying as soon as it exits"
        )
        return secrets.token_bytes(32)
    raise ValueError(NON_LOCAL_REPOSITORY_REQUIRES_ARTIFACT_TOKEN_KEY)


def create_app(
    *,
    settings: EyvanSettings | None = None,
    repository: Repository | None = None,
    service: ControlPlaneService | None = None,
    verifier: TokenVerifier | None = None,
    metrics: EyvanMetrics | None = None,
    metrics_registry: CollectorRegistry | None = None,
    artifact_access: ManagedArtifactAccess | None = None,
    server_bind: ServerBindPolicy | None = None,
    automatic_loopback_auth: bool = False,
    platform_config: EyvanPlatformConfig | None = None,
    soak_evidence: SoakEvidenceStore | None = None,
    quota_discovery: TpuQuotaDiscovery | None = None,
    server_startup: ServerStartupSettings | None = None,
    collaboration_store: CollaborationStore | None = None,
    use_legacy_json_store: bool = False,
    executor_max_workers: int | None = None,
    openapi_cache_ttl_s: float = 300.0,
    gateway_internal_token: str | None = None,
) -> FastAPI:
    """Build the Eyvan control-plane FastAPI application."""

    principal_ann = _hydrate_route_types()

    from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, generate_latest

    import eyvan.artifacts.managed as _art
    import eyvan.records as _rec
    import eyvan.server.api.schemas as _sch
    import eyvan.server.service.errors as _err
    import eyvan.server.service.federation as _fed
    import eyvan.soak_contract as _soak
    from eyvan._internal.observability import EyvanMetrics
    from eyvan.artifacts._capability_tokens import InvalidCapabilityToken
    from eyvan.artifacts.secret_capability import SecretCapabilitySigner
    from eyvan.artifacts.transfers import ManagedArtifactAccess, progress_report_uri
    from eyvan.artifacts.workload_capability import WorkloadCapabilitySigner
    from eyvan.capacity.intent import CapacityDecision
    from eyvan.config import RepositoryBackend
    from eyvan.identity.assistant_keys import AssistantKeySealer
    from eyvan.identity.inference_keys import InferenceKeySealer
    from eyvan.identity.rotation import CredentialRotationBlocked, RotatingCredential
    from eyvan.secrets import MAX_SECRET_BYTES, SecretUnavailable
    from eyvan.server.api.attachments import is_loopback_development
    from eyvan.server.api.auth import DEFAULT_DEVELOPMENT_SCOPE, OIDCTokenVerifier, RequestAuthenticator
    from eyvan.server.api.dashboard_sessions import DashboardSessionStore
    from eyvan.server.api.inference_proxy import InferenceRouterRuntime, _ConditionalGZipMiddleware
    from eyvan.server.api.research_runner import ResearchRunner
    from eyvan.server.api.server_bind import ServerBindPolicy, loopback_unrestricted_callables
    from eyvan.server.api.server_startup import DevelopmentAuthMode, ServerStartupSettings
    from eyvan.server.controller import EyvanController
    from eyvan.server.introspection import allocations_as_json, thread_stacks_as_json
    from eyvan.server.invariants import Invariant, Violation, check_fleet, snapshot_fleet
    from eyvan.server.local.auth import LocalDevelopmentCredentialStore
    from eyvan.server.local.daemon import DEFAULT_LOCAL_CELL_AGENT_URL
    from eyvan.server.persistence.base import ReadOnlyQueryUnsupported, TransientRepositoryError
    from eyvan.server.persistence.memory import InMemoryRepository
    from eyvan.server.service import control_plane as _cp
    from eyvan.server.service.callable_trust import CallableProjectTrustPolicy
    from eyvan.server.service.collaboration import CollaborationStore
    from eyvan.server.service.credential_rotation import SECRET_CAPABILITY_CREDENTIAL, CredentialRotationService
    from eyvan.server.service.dag import DagNode
    from eyvan.server.service.expansion import ExpansionLimits
    from eyvan.server.service.groups import GroupRole
    from eyvan.server.service.scheduling import CoreSchedulingService
    from eyvan.server.service.services import ServicePolicy, service_policy
    from eyvan.server.service.workload_progress import WorkloadProgressResolver
    from eyvan.soak_evidence import MAX_EVIDENCE_BODY_BYTES, ExternalEvidenceSample, SoakEvidenceStore
    from eyvan.storage import StorageError, select_preferred_gcp_project, storage_status
    from eyvan.worker.agent.client import CellAgentUnavailableError, CellAgentUnsupportedCapabilityError

    _attr("build_identity")()
    if server_startup is not None:
        if settings is not None or automatic_loopback_auth:
            raise ValueError("server_startup already carries the settings; pass one or the other")
        if server_bind is not None and server_bind != server_startup.bind:
            raise ValueError("server_bind must match the bind server_startup was validated for")
        server_bind = server_startup.bind
    server_bind = server_bind or ServerBindPolicy.from_host("127.0.0.1")
    quota_cache = TpuQuotaCache(ttl_s=TPU_QUOTA_CACHE_TTL_S, deadline_s=TPU_QUOTA_READ_DEADLINE_S)
    resolved_quota_discoveries: dict[str | None, TpuQuotaDiscovery] = {}

    def resolve_quota_discovery(account: str | None = None) -> TpuQuotaDiscovery:
        if quota_discovery is not None:
            return quota_discovery
        norm = _norm_opt_str(account)
        if (inst := resolved_quota_discoveries.get(norm)) is None:
            from eyvan.capacity.providers.gcp.quota_discovery import GcpTpuQuotaDiscovery

            if len(resolved_quota_discoveries) >= 64:
                resolved_quota_discoveries.pop(next(iter(resolved_quota_discoveries)))
            inst = resolved_quota_discoveries[norm] = GcpTpuQuotaDiscovery(account=norm)
        return inst

    if automatic_loopback_auth:
        if settings is None:
            raise ValueError("automatic loopback authentication requires explicit local daemon settings")
        if not server_bind.is_loopback or not settings.dev_auth_enabled:
            raise ValueError("automatic loopback authentication requires a development-authenticated loopback bind")
        startup = ServerStartupSettings(
            bind=server_bind, settings=settings, development_auth_mode=DevelopmentAuthMode.LOOPBACK_DEFAULT
        )
    elif server_startup is not None:
        startup = server_startup
    else:
        startup = (
            ServerStartupSettings.from_settings(server_bind, settings)
            if settings is not None
            else ServerStartupSettings.from_environment(server_bind)
        )
    settings = startup.settings
    local_dev_cred = (
        LocalDevelopmentCredentialStore().load_or_create()
        if startup.development_auth_mode is DevelopmentAuthMode.LOOPBACK_DEFAULT
        else None
    )
    platform = platform_config or _attr("load_platform_config")(settings.platform_config_path)
    loopback_development = is_loopback_development(server_bind, settings)
    if platform.default_agent_endpoint is None and loopback_development:
        platform = replace(platform, default_agent_endpoint=DEFAULT_LOCAL_CELL_AGENT_URL)
    if executor_max_workers is not None:
        if (
            isinstance(executor_max_workers, bool)
            or not isinstance(executor_max_workers, int)
            or executor_max_workers < 1
        ):
            raise ValueError("executor_max_workers must be a positive integer")
        resolved_workers = executor_max_workers
    else:
        resolved_workers = min(8, max(4, os.cpu_count() or 4))
    if isinstance(openapi_cache_ttl_s, bool) or openapi_cache_ttl_s < 0:
        raise ValueError("openapi_cache_ttl_s must be non-negative")
    raw_gw = gateway_internal_token if gateway_internal_token is not None else settings.gateway_internal_token
    resolved_gw_token: str | None = None
    if raw_gw is not None and not (resolved_gw_token := raw_gw.strip()):
        raise ValueError("gateway_internal_token must be non-empty when provided")

    engine: AsyncEngine | None = None
    if repository is None:
        if settings.repository_backend is RepositoryBackend.MEMORY:
            repository = InMemoryRepository()
        elif settings.repository_backend is RepositoryBackend.LOCAL:
            if use_legacy_json_store:
                from eyvan.server.persistence.local import LocalJsonRepository

                repository = LocalJsonRepository(settings.local_state_path)
            else:
                from eyvan.server.persistence.sqlalchemy import create_sqlite_async_engine
                from eyvan.server.persistence.sqlite_migration import LocalSqliteRepository, resolve_local_sqlite_paths

                engine = create_sqlite_async_engine(resolve_local_sqlite_paths(settings.local_state_path)[0])
                repository = LocalSqliteRepository(settings.local_state_path, engine=engine)
        elif settings.repository_backend is RepositoryBackend.POSTGRES:
            engine = _attr("create_async_engine")(settings.database_url, pool_pre_ping=True)
            repository = _attr("SqlAlchemyRepository")(engine)
        else:
            raise ValueError("unsupported Eyvan repository backend")
    if service is None:
        automatic_capacity = None
        if (profile := platform.automatic_capacity) is not None:
            from eyvan.capacity.automatic import AutomaticCapacity

            automatic_capacity = AutomaticCapacity(profile, resolve_quota_discovery(profile.provider_account))
        if loopback_unrestricted_callables(server_bind, settings):
            callable_trust = CallableProjectTrustPolicy.allow_all()
        else:
            trusted = set(settings.trusted_callable_projects)
            if loopback_development:
                trusted.add(f"{DEFAULT_DEVELOPMENT_SCOPE}/{DEFAULT_DEVELOPMENT_SCOPE}")
            callable_trust = CallableProjectTrustPolicy.from_projects(trusted)
        service = _cp.ControlPlaneService(
            repository,
            callable_trust=callable_trust,
            scheduler=CoreSchedulingService(),
            plane_id=settings.plane_id,
            correlation_enabled=settings.correlation_enabled,
            governance_enabled=settings.team_mode,
            reservations_enabled=settings.reservations_enabled,
            automatic_capacity=automatic_capacity,
            expansion_limits=ExpansionLimits(
                ceiling=settings.max_expansion_children, wave_size=settings.expansion_wave_size
            ),
        )
    if verifier is None and settings.oidc_issuer:
        verifier = OIDCTokenVerifier(
            issuer=settings.oidc_issuer, audience=settings.oidc_audience, jwks_url=settings.oidc_jwks_url
        )
    registry = metrics_registry or CollectorRegistry(auto_describe=True)
    metrics = metrics or EyvanMetrics(registry=registry)
    soak_evidence = soak_evidence or SoakEvidenceStore(max_age_s=settings.soak_evidence_max_age_s)
    if settings.secret_token_ttl_s <= 0:
        raise ValueError("EYVAN_SECRET_TOKEN_TTL_S must be positive")
    token_key = _artifact_token_key(settings)
    for attr_name, sealer_cls in (("assistant_sealer", AssistantKeySealer), ("inference_sealer", InferenceKeySealer)):
        if getattr(service, attr_name, None) is None:
            setattr(service, attr_name, sealer_cls(token_key))
    service.default_reclaim_grace_s = settings.default_reclaim_grace_s
    service.research_controller_enabled = settings.controller_enabled
    workload_capability = WorkloadCapabilitySigner(token_key)
    secret_capability_credential = RotatingCredential(token_key)
    secret_capability = SecretCapabilitySigner(secret_capability_credential, ttl_seconds=settings.secret_token_ttl_s)
    credential_rotation = CredentialRotationService(repository)
    if artifact_access is None:
        if settings.artifact_token_ttl_s <= 0:
            raise ValueError("EYVAN_ARTIFACT_TOKEN_TTL_S must be positive")
        artifact_access = ManagedArtifactAccess(
            store=_art.managed_artifact_store_from_uri(settings.artifact_store_uri),
            signer=_attr("ArtifactTokenSigner")(
                token_key,
                default_ttl_seconds=settings.artifact_token_ttl_s,
                max_ttl_seconds=settings.artifact_token_ttl_s,
                clock_skew_seconds=30,
            ),
            public_url=settings.public_url,
            token_ttl_seconds=settings.artifact_token_ttl_s,
        )
    for attr_name, label, iface in (
        ("inventory_store", "inventory", _art.ManagedArtifactInventoryStore),
        ("artifact_store", "lifecycle", _art.ManagedArtifactVersionedStore),
    ):
        cur = getattr(service, attr_name)
        if cur is not None and cur is not artifact_access.store:
            raise ValueError(f"the service {label} and transfer API must use the same managed artifact store")
        if cur is None and isinstance(artifact_access.store, iface):
            setattr(service, attr_name, artifact_access.store)

    leader: tp.Any = None
    if engine is not None and getattr(getattr(engine, "dialect", None), "name", None) != "sqlite":
        from eyvan.server.persistence.leader import PostgresAdvisoryLeader

        leader = PostgresAdvisoryLeader(engine)
    inference_router = InferenceRouterRuntime(service, allow_loopback_upstreams=server_bind.is_loopback)
    controller = EyvanController(
        repository,
        service,
        settings=settings,
        leader=leader,
        metrics=metrics,
        artifact_access=artifact_access,
        workload_capability=workload_capability,
        secret_capability=secret_capability,
        on_inference_replica_draining=inference_router.invalidate_replica,
    )
    workload_progress = WorkloadProgressResolver(service, repository)
    if collaboration_store is None:
        collab_path: str | Path = (
            ":memory:"
            if isinstance(repository, InMemoryRepository) or settings.repository_backend is RepositoryBackend.MEMORY
            else Path(settings.local_state_path).expanduser().parent / "collaboration.sqlite3"
        )
        collaboration_store = CollaborationStore(collab_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        loop = asyncio.get_running_loop()
        prev_exec = getattr(loop, "_default_executor", None)
        io_exec = ThreadPoolExecutor(max_workers=resolved_workers, thread_name_prefix="eyvan-io")
        loop.set_default_executor(io_exec)
        _app.state.io_executor = io_exec

        async def _teardown() -> None:
            await inference_router.close()
            await controller.close()
            collaboration_store.close()
            await repository.close()
            if engine is not None:
                await engine.dispose()
            if callable(clear_oa := getattr(_app.state, "clear_openapi_cache", None)):
                clear_oa()
            if getattr(loop, "_default_executor", None) is io_exec:
                if prev_exec is not None:
                    loop.set_default_executor(prev_exec)
                else:
                    loop._default_executor = None  # type: ignore[attr-defined]
            io_exec.shutdown(wait=True, cancel_futures=False)
            _app.state.io_executor = None

        try:
            if engine is not None and settings.auto_create_schema:
                from eyvan.server.persistence.sqlalchemy import create_schema
                from eyvan.server.persistence.sqlite_migration import LocalSqliteRepository

                if not isinstance(repository, LocalSqliteRepository):
                    await create_schema(engine)
            await repository.open()
            if await credential_rotation.current(SECRET_CAPABILITY_CREDENTIAL) is not None:
                raise CredentialRotationBlocked(
                    "secret credential rotation history cannot be recovered without protected shared "
                    "credential versions; operator recovery is required before this replica can start"
                )
        except BaseException:
            await _teardown()
            raise
        stop = asyncio.Event()
        _app.state.research_runner = ResearchRunner(
            service, app=_app, leader=controller.leader, read_logs=controller.workload_logs
        )
        bg_tasks = (
            [
                asyncio.create_task(controller.run(stop), name="eyvan-controller"),
                asyncio.create_task(_app.state.research_runner.run(stop), name="eyvan-research"),
            ]
            if settings.controller_enabled
            else []
        )
        if startup.development_auth_mode is DevelopmentAuthMode.LOOPBACK_DEFAULT:
            logger.info(
                "Eyvan loopback development auth enabled; owner credential and local identity headers are required"
            )
        elif startup.development_auth_mode is DevelopmentAuthMode.DISABLED and server_bind.is_loopback:
            logger.warning(
                "Eyvan loopback development auth is disabled; local CLI and SDK identity headers will be rejected"
            )
        if bg_tasks:
            logger.info("Eyvan controller mode=active; workload scheduling and capacity reconciliation are active")
        else:
            logger.warning(
                "Eyvan controller mode=api_only; this process will serve the API "
                "without reconciling workloads or capacity"
            )
        try:
            yield
        finally:
            stop.set()
            for bg in reversed(bg_tasks):
                await bg
            if pending := set(getattr(_app.state, "assistant_pending_saves", ()) or ()):
                _, unfinished = await asyncio.wait(pending, timeout=ASSISTANT_SAVE_DRAIN_S)
                if unfinished:
                    logger.warning("%d assistant save(s) did not finish before shutdown", len(unfinished))
            if (tc := getattr(_app.state, "tracking_http_client", None)) is not None:
                await tc.aclose()
                _app.state.tracking_http_client = None
            await _teardown()

    app = FastAPI(title="Eyvan Fleet API", version="1.0.0", lifespan=lifespan)
    _openapi_expires_at = 0.0
    _default_openapi = app.openapi

    def _clear_openapi_cache() -> None:
        nonlocal _openapi_expires_at
        app.openapi_schema = None
        _openapi_expires_at = 0.0

    def _deferred_openapi() -> dict[str, tp.Any]:
        nonlocal _openapi_expires_at
        if openapi_cache_ttl_s <= 0:
            app.openapi_schema = None
            schema = _default_openapi()
            app.openapi_schema = None
            return schema
        now_mono = time.monotonic()
        if app.openapi_schema is not None and now_mono >= _openapi_expires_at:
            app.openapi_schema = None
        schema = _default_openapi()
        _openapi_expires_at = now_mono + openapi_cache_ttl_s
        return schema

    app.openapi = _deferred_openapi  # type: ignore[method-assign]
    app.state.clear_openapi_cache = _clear_openapi_cache
    app.add_middleware(_ConditionalGZipMiddleware, minimum_size=1024)
    app.add_middleware(_EyvanControlPlaneMiddleware, fastapi_app=app, settings=settings, metrics=metrics)

    dashboard_sessions = DashboardSessionStore(
        session_ttl_s=settings.dashboard_session_ttl_s, transaction_ttl_s=settings.dashboard_auth_transaction_ttl_s
    )
    authenticator = RequestAuthenticator(
        settings, verifier=verifier, local_development_credential=local_dev_cred, dashboard_sessions=dashboard_sessions
    )
    _state_items = {
        "service": service,
        "inference_router": inference_router,
        "dashboard_sessions": dashboard_sessions,
        "authenticator": authenticator,
        "collaboration_store": collaboration_store,
        "grant_resolver": service.active_grants_for,
        "workload_capability": workload_capability,
        "secret_capability": secret_capability,
        "secret_capability_credential": secret_capability_credential,
        "credential_rotation": credential_rotation,
        "metrics": metrics,
        "metrics_registry": registry,
        "controller": controller,
        "artifact_access": artifact_access,
        "platform": platform,
        "server_startup": startup,
    }
    app.state._state.update(_state_items)

    _b = {"settings": settings, "service": service}
    _bc = {**_b, "collaboration_store": collaboration_store}
    _subrouters: list[tuple[str, str, dict[str, tp.Any]]] = [
        ("dashboard_sessions", "register_dashboard_auth_routes", {"settings": settings, "store": dashboard_sessions}),
        ("tracking_proxy", "register_tracking_routes", _bc),
        ("collab_routes", "register_collaboration_routes", {**_b, "store": collaboration_store}),
        ("attachments", "register_attachment_routes", {**_b, "server_bind": server_bind}),
        ("team_routes", "register_team_routes", _b),
        ("mcp_priority", "register_priority_routes", {"service": service}),
        ("watch_routes", "register_watch_routes", {"service": service}),
        ("assistant", "register_assistant_routes", _b),
        ("research_routes", "register_research_routes", _b),
        ("workflow_routes", "register_workflow_routes", _bc),
        ("inference_routes", "register_inference_routes", {**_b, "router_runtime": inference_router}),
    ]
    if resolved_gw_token is not None:
        _gw = {"service": service, "router_runtime": inference_router, "internal_token": resolved_gw_token}
        _subrouters.append(("gateway_internal", "register_gateway_internal_routes", _gw))
    _subrouters.append(("mcp_routes", "register_mcp_routes", _b))
    for _mod_name, _fn_name, _kw in _subrouters:
        getattr(importlib.import_module(f"eyvan.server.api.{_mod_name}"), _fn_name)(app, **_kw)

    # ── Exception handlers ─────────────────────────────────────────────────

    _SVC_STATUS = (
        (_err.AuthorizationError, 403),
        (_err.NotFoundError, 404),
        (_err.ConflictError, 409),
        (_err.UnavailableError, 503),
    )
    _STRUCTURED_SVC_ERRS: tuple[tuple[type[Exception], type[BaseModel], type[BaseModel]], ...] = (
        (
            _err.NoMatchingCapacityPoolError,
            _sch.NoMatchingCapacityPoolErrorResponse,
            _sch.NoMatchingCapacityPoolErrorContext,
        ),
        (
            _err.CapacityClassUnavailableError,
            _sch.CapacityClassUnavailableErrorResponse,
            _sch.CapacityClassUnavailableErrorContext,
        ),
    )

    @app.exception_handler(_err.EyvanServiceError)
    async def handle_service_error(_req: Request, exc: _err.EyvanServiceError) -> JSONResponse:
        code = next((s for cls, s in _SVC_STATUS if isinstance(exc, cls)), 400)
        lvl = logging.INFO if isinstance(exc, (_err.AuthorizationError, _err.NotFoundError)) else logging.WARNING
        logger.log(lvl, "Eyvan API error (%s): %s", type(exc).__name__, exc)
        for cls, resp_cls, ctx_cls in _STRUCTURED_SVC_ERRS:
            if isinstance(exc, cls):
                ctx = ctx_cls(**{f: getattr(exc, f) for f in ctx_cls.model_fields})
                return JSONResponse(status_code=code, content=model_json(resp_cls(detail=str(exc), context=ctx)))
        return JSONResponse(status_code=code, content={"detail": str(exc)})

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        path = request.scope["path"]
        if path.startswith("/v1/"):
            path = "/api" + path
        missing = {str(e["loc"][-1]) for e in exc.errors() if e.get("type") == "missing" and e.get("loc")}
        if (request.method, path) in _LEGACY_SCOPED_ARTIFACTS and missing & {"org_id", "project_id"}:
            return JSONResponse(
                status_code=426,
                headers={"X-Eyvan-Required-Client-Feature": "scoped-artifact-identity"},
                content={
                    "detail": (
                        "artifact hold, release, and reference requests now require explicit org_id and project_id; "
                        "upgrade the Eyvan client or resend the request with both scope fields"
                    ),
                    "code": "artifact_scope_required",
                    "context": {"required_fields": ["org_id", "project_id"]},
                },
            )
        return JSONResponse(status_code=422, content={"detail": _clean_validation_errors(exc.errors())})

    @app.exception_handler(ValidationError)
    async def handle_model_validation_error(_req: Request, exc: ValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": _clean_validation_errors(exc.errors())})

    def _make_err(
        st: int, det: str | None, code: str | None, ra: str | None, lvl: int | None, msg: str | None
    ) -> tp.Any:
        hdrs = {"Retry-After": ra} if ra else None

        async def _h(_req: Request, exc: Exception) -> JSONResponse:
            if lvl is not None and msg is not None:
                logger.log(lvl, msg, exc) if "%s" in msg else logger.log(lvl, msg)
            body: dict[str, tp.Any] = {"detail": det if det is not None else str(exc)}
            if code is not None:
                body["code"] = code
            return JSONResponse(status_code=st, headers=hdrs, content=body)

        return _h

    _w, _i = logging.WARNING, logging.INFO
    _INV_MSG = "managed artifact inventory was inconclusive; no metadata was changed"
    _CA_MSG = (
        "The cell agent could not be reached right now; check cell health on the Fleet page or retry in a few seconds."
    )
    _MAIE, _CAUE = _art.ManagedArtifactInventoryError, CellAgentUnsupportedCapabilityError
    for _exc_t, _st, _det, _code, _ra, _lvl, _msg in (
        (SecretUnavailable, 503, "secret mount could not be resolved", None, "5", _w, "Eyvan secret resolution failed"),
        (
            _MAIE,
            503,
            _INV_MSG,
            "artifact_inventory_inconclusive",
            None,
            _w,
            "Managed artifact inventory was inconclusive: %s",
        ),
        (TransientRepositoryError, 503, None, None, "1", None, None),
        (_CAUE, 501, None, "unsupported_capability", None, _i, "Eyvan API operation unsupported by cell backend: %s"),
        (CellAgentUnavailableError, 503, _CA_MSG, "cell_agent_unavailable", "5", _w, "Eyvan cell agent unreachable: %s"),
        (StorageError, 503, None, "storage_unavailable", None, _w, "Eyvan storage configuration error: %s"),
    ):
        app.add_exception_handler(_exc_t, _make_err(_st, _det, _code, _ra, _lvl, _msg))

    # ── Shared route & response helpers ────────────────────────────────────

    _health_ok_bytes = _sch.HealthResponse(controller=startup.controller_mode).model_dump_json(by_alias=True).encode()
    _health_unavail_bytes = (
        _sch.HealthResponse(status="unavailable", controller=startup.controller_mode)
        .model_dump_json(by_alias=True)
        .encode()
    )

    def _headers_for(
        *, replayed: bool = False, correlation_id: str | None = None, extra: dict[str, str] | None = None
    ) -> dict[str, str] | None:
        hdrs: dict[str, str] = dict(extra) if extra else {}
        if replayed:
            hdrs["Idempotent-Replay"] = "true"
        if settings.correlation_enabled and correlation_id is not None:
            hdrs[CORRELATION_HEADER] = canonical_correlation_id(correlation_id)
        return hdrs or None

    def _model_resp(
        payload: tp.Any,
        *,
        list_of: type[tp.Any] | None = None,
        status_code: int = 200,
        replayed: bool = False,
        replay_status: int | None = None,
        correlation_id: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> Response:
        code = replay_status if (replayed and replay_status is not None) else status_code
        return fast_json_response(
            payload,
            status_code=code,
            headers=_headers_for(replayed=replayed, correlation_id=correlation_id, extra=extra_headers),
            adapter=list_adapter(list_of) if list_of is not None else None,
        )

    async def _expansion_headers(principal: _rec.Principal, coordinator_id: str, *, children: int) -> dict[str, str]:
        admission = await service.get_expansion_admission(principal, coordinator_id)
        return {
            EXPANSION_ADMISSION_HEADER: admission.describe()
            if admission
            else f"admitted {children} children immediately"
        }

    _P = inspect.Parameter.POSITIONAL_OR_KEYWORD
    _P_PRINC = inspect.Parameter("principal", _P, annotation=principal_ann)
    _P_IDEMP = inspect.Parameter("idempotency_key", _P, annotation=IdempotencyHeader)

    _TAG_PREFIXES = tuple(
        item.split(":")
        for item in (
            "process/:system capacity/:capacity usage:capacity artifacts:artifacts workloads:workloads "
            "preemptions/:workloads cells:cells capacity-pools:fleets fleets:fleets leases:leases "
            "governance/:governance webhooks:governance policies:governance budgets:governance quotas:governance "
            "grants:tenancy organizations:tenancy federation/:federation events:events fleet/events:events"
        ).split()
    )

    def _route(
        method: str,
        sub: str,
        call: tp.Any,
        rm: tp.Any = None,
        *,
        tag: str = "",
        name: str | None = None,
        q: tp.Sequence[tuple[tp.Any, ...]] = (),
        body: type[BaseModel] | None = None,
        idemp: bool = False,
        pair: bool = False,
        admin: bool = False,
        status: int = 200,
        replay: int | None = None,
        corr: str | None = None,
        doc: str | None = None,
        to_rec: int = 0,
        extra: dict[str, tp.Any] | None = None,
        responses: dict[int | str, dict[str, tp.Any]] | None = None,
    ) -> None:
        path = f"/api/v1/{sub}"
        resolved_tag = tag or next((t for pfx, t in _TAG_PREFIXES if sub.startswith(pfx)), "system")
        pnames = tuple(_PATH_PARAM_RE.findall(path))
        params = [inspect.Parameter(p, _P, annotation=str) for p in pnames]
        params.extend(inspect.Parameter(s[0], _P, annotation=s[1]) for s in q if len(s) == 2)
        if body is not None:
            params.append(inspect.Parameter("request", _P, annotation=body))
        if idemp:
            params.append(_P_IDEMP)
        params.append(_P_PRINC)
        params.extend(inspect.Parameter(s[0], _P, annotation=s[1], default=s[2]) for s in q if len(s) == 3)
        arg_lo = tp.get_args(rm)[0] if tp.get_origin(rm) is list else None
        adapter = list_adapter(arg_lo) if isinstance(arg_lo, type) and issubclass(arg_lo, BaseModel) else None
        sig_pr = inspect.signature(call).parameters.get("principal")
        kw_pr = sig_pr is not None and sig_pr.kind is inspect.Parameter.KEYWORD_ONLY
        owner, meth = getattr(call, "__self__", None), getattr(call, "__name__", None)

        async def _ep(**kw: tp.Any) -> Response:
            fn = getattr(owner, meth) if (owner is not None and meth is not None) else call
            pr = kw.pop("principal")
            if admin:
                service.authorizer.require(pr, _rec.Permission.MANAGE_FLEET)
            if to_rec == 3:
                res = fn(pr, *(kw.pop(p) for p in pnames), kw.pop("request"), **kw)
            elif to_rec:
                req = kw.pop("request")
                rec = req.to_record(*(kw.pop(p) for p in pnames)) if to_rec == 2 else req.to_record()
                res = fn(pr, rec, **kw)
            else:
                if body is not None:
                    kw.update(model_fields(kw.pop("request")))
                if extra:
                    kw.update(extra)
                res = fn(principal=pr, **kw) if kw_pr else fn(pr, **kw)
            if inspect.isawaitable(res):
                res = await res
            if status == 204:
                return Response(status_code=204, headers=_headers_for(replayed=bool(res)) if idemp else None)
            rep = False
            if pair:
                res, rep = res
            cid = getattr(res, corr) if corr else None
            code = replay if (rep and replay is not None) else status
            return fast_json_response(
                res, status_code=code, headers=_headers_for(replayed=rep, correlation_id=cid), adapter=adapter
            )

        _ep.__name__ = name or getattr(call, "__name__", "route")
        _ep.__doc__ = (inspect.getdoc(call) or "").split("\n\n")[0] if doc is None else doc
        _ep.__signature__ = inspect.Signature(params, return_annotation=Response)
        app.add_api_route(
            path, _ep, methods=[method], tags=[resolved_tag], response_model=rm, status_code=status, responses=responses
        )

    def _get(sub: str, call: tp.Any, rm: tp.Any = None, **kw: tp.Any) -> None:
        _route("GET", sub, call, rm, **kw)

    def _post(sub: str, call: tp.Any, rm: tp.Any = None, **kw: tp.Any) -> None:
        _route("POST", sub, call, rm, **kw)

    def _put(sub: str, call: tp.Any, rm: tp.Any = None, **kw: tp.Any) -> None:
        _route("PUT", sub, call, rm, **kw)

    def _act(method: str, sub: str, call: tp.Any, rm: tp.Any = None, **kw: tp.Any) -> None:
        _route(method, sub, call, rm, idemp=True, pair=True, **kw)

    def _sub(sub: str, call: tp.Any, body: type[BaseModel], **kw: tp.Any) -> None:
        _act("POST", sub, call, _rec.WorkloadRecord, tag="workloads", body=body, status=201, replay=200, corr="id", **kw)

    def _del(sub: str, call: tp.Any, rm: tp.Any = None, **kw: tp.Any) -> None:
        _route("DELETE", sub, call, rm, **kw)

    # ── Declarative pass-through routes ────────────────────────────────────

    _Q_ORG = (("org_id", str),)
    _Q_SCOPE = (("org_id", str), ("project_id", str))
    _Q_STRICT = (("org_id", _ScopeParam), ("project_id", _ScopeParam))
    _Q_QUOTA = (("org_id", str), ("project_id", str | None, None), ("principal_id", str | None, None))
    _Q_GRANTS = (("org_id", str | None, None), ("project_id", str | None, None), ("include_inactive", bool, False))
    _Q_EVENTS = (
        ("after_sequence", tp.Annotated[int, Query(ge=0)], 0),
        ("entity_type", str | None, None),
        ("entity_id", str | None, None),
        ("newest_first", bool, False),
        ("limit", tp.Annotated[int, Query(ge=1, le=1000)], 100),
    )
    _Q_TREND = (
        *_Q_SCOPE,
        (
            "window_s",
            tp.Annotated[float, Query(ge=_cp.QUEUE_TREND_MIN_WINDOW_S, le=_cp.QUEUE_TREND_MAX_WINDOW_S)],
            86_400.0,
        ),
        ("buckets", tp.Annotated[int, Query(ge=1, le=_cp.QUEUE_TREND_MAX_BUCKETS)], 24),
    )
    _Q_INV = (*_Q_SCOPE, ("cursor", str | None, None), ("limit", tp.Annotated[int, Query(ge=1, le=1000)], 100))
    _Q_COLL = (
        *_Q_SCOPE,
        ("dry_run", bool, True),
        ("grace_period_s", float, _cp.DEFAULT_ARTIFACT_GRACE_PERIOD_S),
        ("limit", int, 500),
    )
    _Q_ARTS = (*_Q_SCOPE, ("kind", str | None, None), ("limit", int, 1000))
    _Q_REFS = (*_Q_SCOPE, ("uri", str), ("active_only", bool, False))
    _Q_COST = (("on_demand_hourly", tp.Annotated[float | None, Query(ge=0)], None),)
    _Q_LOGS = (("after", str, ""), ("limit", tp.Annotated[int, Query(ge=1, le=1000)], 200))
    _Q_LEASES = (("org_id", str | None, None), ("project_id", str | None, None), ("workload_id", str | None, None))
    _Q_WL_LIST = (*_Q_SCOPE, ("state", tp.Annotated[_rec.WorkloadState | None, Query()], None))
    _Q_RGRANTS = (("subject", str | None, None), ("org_id", str | None, None))
    _Q_CASC = (("cascade", tp.Annotated[bool, Query()], True),)
    _Q_FORCE = (("force", tp.Annotated[bool, Query()], False),)
    _Q_CAP = (
        *_Q_STRICT,
        ("accelerator_type", tp.Annotated[str | None, Query(min_length=1, max_length=128)], None),
        ("capacity_class", tp.Annotated[_rec.CapacityClass | None, Query()], None),
        (
            "legacy_only",
            tp.Annotated[bool, Query(description="Exclude pools requiring a reviewed capacity intent.")],
            False,
        ),
    )
    _Q_REV = (("subject", str), ("role", str), ("org_id", str, ""), ("project_id", str, ""))
    _CALLABLE_404 = {
        404: {
            "model": _sch.NoMatchingCapacityPoolErrorResponse,
            "description": "The selected fleet has no compatible pool for the requested accelerator type.",
        }
    }

    def _build_ep(_p: _rec.Principal) -> tp.Any:
        ident = _attr("build_identity")()
        return _sch.BuildResponse(
            **{k: getattr(ident, k) for k in _sch.BuildResponse.model_fields if k != "controller"},
            controller=startup.controller_mode,
        )

    async def _gov_summary(p: _rec.Principal) -> tp.Any:
        return _sch.GovernanceSummaryResponse.model_validate(await service.governance_summary(p))

    async def _wl_proc(p: _rec.Principal, workload_id: str) -> JsonObject:
        await service.get_workload(p, workload_id)
        return await controller.workload_process_status(workload_id)

    async def _wl_log_page(p: _rec.Principal, workload_id: str, after: str, limit: int) -> JsonObject:
        await service.get_workload(p, workload_id)
        return await controller.workload_log_page(workload_id, after=after, limit=limit)

    async def _wl_exec(
        p: _rec.Principal, workload_id: str, command: list[str], timeout_s: float, rank: int | None
    ) -> JsonObject:
        wl = await service.get_workload(p, workload_id)
        service.authorizer.require(p, _rec.Permission.OPERATE, org_id=wl.org_id, project_id=wl.project_id)
        return await controller.workload_exec(workload_id, command, timeout_s=timeout_s, rank=rank)

    async def _wl_kick(p: _rec.Principal, workload_id: str) -> _rec.WorkloadRecord:
        res = await service.settle_preempted_workload(
            p,
            workload_id,
            scheduling_reason=f"kicked by {p.subject}; waiting to resume",
            action="workload.kicked",
            provider_preempted=True,
        )
        return res[0]

    async def _managed_svc(p: _rec.Principal, workload_id: str) -> tuple[_rec.WorkloadRecord, ServicePolicy]:
        rec = await service.get_workload(p, workload_id)
        pol = None if rec.coordination_kind is not _rec.CoordinationKind.SERVICE else service_policy(rec.spec.metadata)
        if pol is None:
            raise _err.NotFoundError(f"workload {workload_id!r} is not a managed service")
        return rec, pol

    async def _svc_health(p: _rec.Principal, workload_id: str) -> _sch.ServiceHealthResponse:
        rec, pol = await _managed_svc(p, workload_id)
        return _sch.ServiceHealthResponse.build(
            service=rec, policy=pol, replicas=await service.service_health(p, workload_id)
        )

    async def _svc_dec(p: _rec.Principal, workload_id: str, limit: int) -> list[_rec.ServiceDecisionRecord]:
        await _managed_svc(p, workload_id)
        return await service.service_decisions(p, workload_id, limit=limit)

    async def _fleet_stat(p: _rec.Principal, fleet_name: str) -> _sch.FleetStatusResponse:
        pools = await service.list_capacity_pools(p, fleet_name=fleet_name)
        if not pools:
            raise _err.NotFoundError(f"fleet {fleet_name!r} was not found")
        pool_ids = {pl.id for pl in pools}
        return _sch.FleetStatusResponse(
            name=fleet_name, pools=pools, cells=[cl for cl in await service.list_cells(p) if cl.pool_id in pool_ids]
        )

    _CAP_FIELDS = ("capacity_class", "region", "zone", "min_cells", "max_cells", "enabled")

    async def _list_cap(p: _rec.Principal, **kw: tp.Any) -> _sch.CapacityResponse:
        return _sch.CapacityResponse(
            pools=[
                _sch.CapacityPoolResponse(
                    fleet=pl.fleet_name,
                    pool=pl.id,
                    accelerator_type=pl.accelerator_type or pl.node_type,
                    **{k: getattr(pl, k) for k in _CAP_FIELDS},
                )
                for pl in await service.list_capacity(p, **kw)
            ]
        )

    async def _test_webhook(p: _rec.Principal, webhook_id: str) -> _sch.WebhookTestResponse:
        error = await controller.test_webhook(p, webhook_id)
        return _sch.WebhookTestResponse(delivered=error is None, error=error)

    async def _revoke_grant(p: _rec.Principal, subject: str, role: str, org_id: str, project_id: str) -> None:
        if not await service.revoke_role_grant(p, (subject, role, org_id, project_id)):
            raise _err.NotFoundError(f"no grant of {role!r} to {subject!r} in scope {org_id}/{project_id}")

    async def _reconcile(_p: _rec.Principal) -> dict[str, int]:
        if (res := await controller.reconcile_if_leader()) is None:
            raise _err.ConflictError("this replica does not hold scheduler leadership")
        return {
            "placements": len(res.placements),
            "preemptions": len(res.preemptions),
            "infeasibilities": len(res.infeasibilities),
        }

    def _rotate_secret(_p: _rec.Principal, overlap_s: float | None = None) -> tp.NoReturn:
        del overlap_s
        raise _err.UnavailableError(
            "secret credential rotation is unavailable until protected shared credential distribution "
            "and startup recovery are implemented; no signing material or rotation ledger was changed"
        )

    s, c, r, m, f = service, controller, _rec, _sch, _fed
    _W, _CC, _FF = r.WorkloadRecord, "autoscale_request_workload_id", m.PreemptionForceFinalizeRequest
    _WH_EX = {"allow_private_targets": settings.webhook_allow_private_targets}
    _Q_SD = (("limit", tp.Annotated[int, Query(ge=1, le=500)], 50),)
    _Q_POOL = (("fleet_name", str | None, None),)
    _Q_BILL = (("pool_id", str | None, None),)

    # System & capacity
    _get("build", _build_ep, m.BuildResponse, name="build")
    _post(
        "secrets/rotate",
        _rotate_secret,
        r.CredentialRotationRecord,
        body=SecretRotationRequest,
        name="rotate_secret_credential",
        admin=True,
    )
    _post("system/reconcile", _reconcile, admin=True, name="reconcile_once")
    _get("process/stacks", lambda _p: thread_stacks_as_json(), name="process_stacks", admin=True)
    _get("process/allocations", lambda _p: allocations_as_json(), name="process_allocations", admin=True)
    _get("capacity", _list_cap, m.CapacityResponse, tag="capacity", name="list_capacity", q=_Q_CAP)
    _post(
        "capacity/resolve",
        lambda p, **kw: s.resolve_capacity(p, **kw),
        CapacityDecision,
        body=m.CapacityResolveRequest,
        name="resolve_capacity",
        doc="Preview one exact TPU request without declaring a pool, submitting work or acquiring hardware.",
    )
    _get("capacity/availability", s.capacity_availability, r.CapacityAvailability, q=_Q_STRICT)
    _get("capacity/carbon", s.carbon_report, r.CarbonReport)
    _get("capacity/launch-latency", s.launch_latency_report, r.LaunchLatencyReport, name="launch_latency")
    _get("capacity/warmth", s.warmth_report, r.WarmthReport)
    _get("capacity/orphans", lambda _p: c.capacity_orphans(), name="capacity_orphans", admin=True)
    _get("capacity/builds", lambda _p: c.fleet_builds(), name="capacity_builds", admin=True)
    _get("capacity/queue-trend", s.queue_trend, r.QueueTrend, q=_Q_TREND)
    _get("usage", s.project_usage, r.ProjectUsageReport, q=(*_Q_SCOPE, ("since", datetime | None, None)))
    _get("capacity/billing", s.cell_billing_report, r.CellBillingReport, q=_Q_BILL)

    _AIR, _MA, _REIDX = r.ArtifactInventoryReport, r.ManagedArtifactRecord, m.ArtifactInventoryReindexRequest
    _get("artifacts", s.list_managed_artifacts, list[_MA], q=_Q_ARTS)
    _get("artifacts/inventory", s.inventory_managed_artifacts, _AIR, q=_Q_INV)
    _post(
        "artifacts/inventory/reindex", s.inventory_managed_artifacts, _AIR, body=_REIDX, extra={"reindex_missing": True}
    )
    _get("artifacts/collectable", s.collectable_artifacts, list[_MA], q=_Q_SCOPE)
    _post("artifacts/collect", s.collect_artifacts_once, _cp.ArtifactCollection, name="collect_artifacts", q=_Q_COLL)
    _post("artifacts/holds", s.hold_artifact, _MA, body=m.ArtifactHoldRequest)
    _del("artifacts/holds", s.release_artifact_hold, _MA, q=(*_Q_SCOPE, ("uri", str)))
    _get("artifacts/usage", s.artifact_usage, r.ArtifactUsage, q=(*_Q_ORG, ("project_id", str | None, None)))
    _get("artifacts/references", s.artifact_references, list[r.ArtifactReferenceRecord], q=_Q_REFS)

    # Workloads
    _sub("workloads", s.submit_workload, m.WorkloadSubmitRequest)
    _post("workloads/estimate", s.estimate_workload, r.WorkloadEstimate, body=m.WorkloadEstimateRequest)
    _sub("fleets/{fleet_name}/node-types/{node_type}/workloads", s.submit_pool_workload, m.PoolWorkloadSubmitRequest)
    _sub("fleets/{fleet_name}/callables", s.submit_pool_callable, m.PoolCallableSubmitRequest, responses=_CALLABLE_404)
    _get("workloads", s.list_workloads, list[_W], q=_Q_WL_LIST)
    _get("workloads/{workload_id}/children", s.list_child_workloads, list[_W])
    _get("workloads/{workload_id}/progress", workload_progress.resolve, r.WorkloadProgress, name="get_workload_progress")
    _get("workloads/{workload_id}/explain", s.explain_workload, r.WorkloadExplanation)
    _get(
        "workloads/{workload_id}/endpoints",
        lambda p, workload_id: service.service_endpoints(p, workload_id),
        name="service_endpoints",
        doc="List the replicas of a service that are currently able to serve.",
    )
    _get("workloads/{workload_id}/service-health", _svc_health, m.ServiceHealthResponse, name="get_service_health")
    _get("workloads/{workload_id}/service-decisions", _svc_dec, list[r.ServiceDecisionRecord], q=_Q_SD)
    _get("workloads/{workload_id}/process-status", _wl_proc, name="workload_process_status")
    _get("workloads/{workload_id}/cost", s.workload_cost, r.WorkloadSpendRecord, q=_Q_COST)
    _get("workloads/{workload_id}/log-page", _wl_log_page, name="workload_log_page", q=_Q_LOGS)
    _post("workloads/{workload_id}/exec", _wl_exec, body=m.WorkloadExecRequest, name="workload_exec")
    _post("workloads/{workload_id}/kick", _wl_kick, _W, name="kick_workload", corr="id")
    _act("POST", "workloads/{workload_id}/checkpoint", s.checkpoint_workload, _W, corr="id")
    _act("POST", "workloads/{workload_id}/retry", s.retry_workload, _W, corr="id")
    _act("POST", "workloads/{workload_id}/cancel", s.cancel_workload, _W, corr="id", q=_Q_CASC)
    _act("POST", "workloads/{workload_id}/force-finalize", s.force_finalize_stuck_workload, _W, body=_FF, corr="id")
    _act("POST", "preemptions/{command_id}/force-finalize", s.force_finalize_preemption, _W, body=_FF, corr="id")

    # Cells, capacity pools, fleets, leases
    _CP = r.CapacityPoolRecord
    _get("cells", s.list_cells, list[r.CellRecord])
    _act("POST", "cells", s.upsert_cell, r.CellRecord, body=m.CellUpsertRequest, to_rec=1, corr=_CC)
    _get("cells/{cell_id}", s.get_cell, r.CellRecord, corr=_CC)
    _act("POST", "cells/{cell_id}/drain", c.drain_cell, r.CellRecord, corr=_CC)
    _act("DELETE", "cells/{cell_id}", c.delete_cell, r.CellRecord, corr=_CC, q=_Q_FORCE)
    _get("capacity-pools", s.list_capacity_pools, list[_CP], q=_Q_POOL)
    _get("capacity-pools/{pool_id}", s.get_capacity_pool, _CP)
    _act("DELETE", "capacity-pools/{pool_id}", c.disable_capacity_pool, _CP)
    _get("fleets", s.list_submit_fleets, list[str], q=_Q_STRICT)
    _get("fleets/{fleet_name}", _fleet_stat, m.FleetStatusResponse, name="fleet_status")
    _act("DELETE", "fleets/{fleet_name}", c.disable_fleet, list[_CP])
    _get("fleets/{fleet_name}/init-script", s.get_fleet_init_script)
    _act("PUT", "fleets/{fleet_name}/init-script", c.set_fleet_init_script, body=m.FleetInitScriptRequest)
    _get("leases", s.list_leases, list[r.LeaseRecord], q=_Q_LEASES)
    _get("leases/{lease_id}", s.get_lease, r.LeaseRecord, corr="workload_id")

    # Governance, tenancy, federation, events
    _RG = r.RoleGrantRecord
    _get("governance/summary", _gov_summary, m.GovernanceSummaryResponse, name="get_governance_summary")
    _post("webhooks", s.create_webhook, r.WebhookRecord, body=m.WebhookCreateRequest, status=201, extra=_WH_EX)
    _get("webhooks", s.list_webhooks, list[r.WebhookRecord], q=_Q_STRICT)
    _del("webhooks/{webhook_id}", s.delete_webhook, r.WebhookRecord)
    _post(
        "webhooks/{webhook_id}/test",
        _test_webhook,
        m.WebhookTestResponse,
        name="test_webhook",
        doc="Send one signed test event now. It never counts toward pausing the webhook.",
    )
    _get("policies", s.list_policies, list[r.PolicyRecord], q=_Q_ORG)
    _get("policies/{org_id}/{project_id}", s.get_policy, r.PolicyRecord)
    _act("PUT", "policies/{org_id}/{project_id}", s.put_policy, r.PolicyRecord, body=m.PolicyPutRequest, to_rec=2)
    _get("budgets", s.list_budgets, list[r.BudgetRecord], q=_Q_ORG)
    _get("budgets/{org_id}/{project_id}", s.get_budget, r.BudgetRecord)
    _act("PUT", "budgets/{org_id}/{project_id}", s.put_budget, r.BudgetRecord, body=m.BudgetPutRequest, to_rec=2)
    _get("budgets/{org_id}/{project_id}/status", s.budget_status, r.BudgetStatus)
    _post("budgets/{org_id}/{project_id}/roll", s.roll_budget_period, r.BudgetRecord)
    _act("PUT", "quotas", s.put_quota, r.QuotaRecord, body=m.QuotaPutRequest, to_rec=1)
    _del("quotas", s.delete_quota, idemp=True, status=204, q=_Q_QUOTA)
    _get("quotas", s.list_quotas, list[r.QuotaRecord], q=_Q_QUOTA)
    _get("quotas/current", s.get_quota, r.EffectiveQuota, q=_Q_QUOTA)
    _act("POST", "grants", s.issue_role_grant, _RG, body=m.RoleGrantIssueRequest, status=201, replay=200, to_rec=1)
    _del("grants", _revoke_grant, name="revoke_role_grant", status=204, q=_Q_REV)
    _get("grants", s.list_role_grants, list[_RG], q=_Q_RGRANTS)
    _get("organizations", s.list_organizations, list[r.OrganizationRecord])
    _get("organizations/{org_id}", s.get_organization, r.OrganizationRecord)
    _get("organizations/{org_id}/projects", s.list_projects, list[r.ProjectRecord])
    _get("federation/peers", s.list_plane_peers, list[f.PlanePeerRecord])
    _put("federation/peers/{plane_id}", s.put_plane_peer, f.PlanePeerRecord, body=m.PlanePeerPutRequest)
    _BG, _QG = f.BudgetGrantRecord, f.QuotaGrantRecord
    _BGI, _QGI = m.BudgetGrantIssueRequest, m.QuotaGrantIssueRequest
    _post("federation/budget-grants", s.issue_budget_grant, _BG, body=_BGI, idemp=True, status=201)
    _get("federation/budget-grants", s.list_budget_grants, list[_BG], q=_Q_GRANTS)
    _del("federation/budget-grants/{grant_id}", s.revoke_budget_grant, _BG)
    _post("federation/quota-grants", s.issue_quota_grant, _QG, body=_QGI, idemp=True, status=201)
    _get("federation/quota-grants", s.list_quota_grants, list[_QG], q=_Q_GRANTS)
    _del("federation/quota-grants/{grant_id}", s.revoke_quota_grant, _QG)
    _get("events", s.list_events, list[r.AuditEvent], q=(*_Q_SCOPE, *_Q_EVENTS))
    _get("fleet/events", s.list_fleet_events, list[r.AuditEvent], q=_Q_EVENTS)

    # ── Custom system, observability, quota, and storage routes ────────────

    @app.get("/healthz", response_model=_sch.HealthResponse, tags=["system"])
    @app.get("/api/v1/health", response_model=_sch.HealthResponse, tags=["system"])
    async def health() -> Response:
        """Liveness probe: answers without touching the database."""
        return Response(content=_health_ok_bytes, media_type="application/json")

    @app.get("/readyz", response_model=_sch.HealthResponse, tags=["system"], include_in_schema=False)
    async def readiness() -> Response:
        """Readiness probe: confirms this replica can reach its repository."""
        try:
            await repository.ping()
        except Exception as exc:
            logger.warning("Eyvan readiness probe failed: %s", exc)
            return Response(content=_health_unavail_bytes, status_code=503, media_type="application/json")
        return Response(content=_health_ok_bytes, media_type="application/json")

    @app.post("/api/v1/query", response_model=_sch.ReadOnlyQueryResponse, tags=["system"])
    async def readonly_query(principal: _Principal, request: _sch.ReadOnlyQueryRequest) -> Response:
        """Execute one read-only SQL statement against the control-plane database."""
        try:
            res = await service.run_readonly_query(
                principal, request.statement, limit=request.limit, timeout_ms=settings.readonly_query_timeout_ms
            )
        except ReadOnlyQueryUnsupported as error:
            raise HTTPException(status_code=501, detail=str(error)) from error
        except Exception as error:
            if "sqlalchemy.exc" in sys.modules:
                from sqlalchemy.exc import DBAPIError

                if isinstance(error, DBAPIError):
                    raise HTTPException(status_code=400, detail=str(error.orig or error)) from error
            raise
        return _model_resp(_sch.ReadOnlyQueryResponse(columns=res.columns, rows=res.rows, truncated=res.truncated))

    @app.get("/api/v1/session", response_model=_sch.SessionResponse, tags=["system"])
    async def session_authority(
        principal: _Principal,
        org_id: tp.Annotated[str | None, Query(min_length=1, max_length=128)] = None,
        project_id: tp.Annotated[str | None, Query(min_length=1, max_length=128)] = None,
    ) -> Response:
        """Return the caller's effective authority across all resolved grants and scopes."""
        if (org_id is None) != (project_id is None):
            raise _err.InputError("session scope requires both org_id and project_id")
        authz = service.authorizer
        candidates: dict[tuple[str, str], _rec.ProjectRecord | None] = {
            (g.org_id, g.project_id): None for g in principal.grants if g.org_id is not None and g.project_id is not None
        }
        async with repository.transaction() as tx:
            orgs = {o.id: o for o in await tx.list_organizations()}
            reg_projects = await tx.list_projects()
        for proj in reg_projects:
            if authz.permissions(principal, org_id=proj.org_id, project_id=proj.id):
                candidates[proj.key] = proj
        if org_id and project_id and authz.permissions(principal, org_id=org_id, project_id=project_id):
            candidates.setdefault((org_id, project_id), None)

        scopes: list[_sch.EffectiveProjectScope] = []
        for (so, sp), proj in sorted(candidates.items()):
            if not (perms := authz.permissions(principal, org_id=so, project_id=sp)):
                continue
            roles = tuple(
                sorted(
                    {
                        g.role
                        for g in principal.grants
                        if g.role is _rec.Role.FLEET_ADMIN
                        or (g.org_id == so and (g.role is _rec.Role.ORG_ADMIN or g.project_id == sp))
                    },
                    key=lambda r: r.value,
                )
            )
            org = orgs.get(so)
            scopes.append(
                _sch.EffectiveProjectScope(
                    org_id=so,
                    project_id=sp,
                    display_name="" if proj is None else proj.display_name,
                    registered=proj is not None,
                    enabled=(org is None or org.enabled) and (proj is None or proj.enabled),
                    accepts_new_work=(org is None or (org.enabled and proj is not None and proj.enabled)),
                    roles=roles,
                    permissions=perms,
                )
            )
        return _model_resp(
            _sch.SessionResponse(
                subject=principal.subject,
                display_name=principal.display_name,
                grants=principal.grants,
                global_permissions=authz.permissions(principal),
                scopes=tuple(scopes),
            )
        )

    @app.get("/api/v1/capacity/quota", response_model=_sch.TpuQuotaSnapshot, tags=["capacity"])
    async def tpu_quota_snapshot(
        request: Request,
        principal: _Principal,
        project: tp.Annotated[str | None, Query(min_length=1, max_length=128)] = None,
        account: tp.Annotated[str | None, Query(min_length=1, max_length=320)] = None,
        zone: tp.Annotated[list[str] | None, Query()] = None,
        refresh: bool = False,
    ) -> Response:
        """Report provider TPU quota, live usage, and free balance per zone and type."""
        if account is not None:
            service.authorizer.require(principal, _rec.Permission.MANAGE_FLEET)
            if not loopback_development:
                raise HTTPException(status_code=403, detail="Account selection requires a loopback development plane.")
            account = account.strip()
            project = (project or "").strip()
            if not account or not project:
                raise HTTPException(status_code=422, detail="Quota selection requires a nonempty account and project.")
            from eyvan.server.api.attachments import require_discovery_account

            # Recheck access even on cache hits: an account may have been disabled.
            await require_discovery_account(request, account, project)

        pools = await service.list_capacity_pools(principal)
        gcp = [p for p in pools if p.provider == "gcp" and p.provider_project and p.provider_project.strip()]
        projects = sorted({p.provider_project for p in gcp})
        selected: str | None = (project or "").strip() or (
            await asyncio.to_thread(select_preferred_gcp_project, projects)
            if len(projects) > 1
            else (projects[0] if projects else None)
        )
        if selected is None:
            return _model_resp(
                _sch.TpuQuotaSnapshot(
                    observed_at=_rec.utcnow(),
                    project=None,
                    available_projects=projects,
                    status=_sch.TpuQuotaStatus.UNCONFIGURED,
                    ttl_s=TPU_QUOTA_CACHE_TTL_S,
                )
            )
        zones = tuple(sorted({v.strip() for v in (zone or []) if v.strip()}))
        acct = account or next(
            (a for p in gcp if p.provider_project == selected and (a := _norm_opt_str(p.provider_account))), None
        )
        disc = resolve_quota_discovery(account=acct)
        if account is not None and not _accepts_quota_account(disc):
            raise HTTPException(status_code=503, detail="The quota provider does not support account selection.")
        readings = list(
            await asyncio.gather(
                *(
                    quota_cache.read(
                        discovery=disc, project=selected, zones=zones, capacity_class=cc, refresh=refresh, account=acct
                    )
                    for cc in (_rec.CapacityClass.SPOT, _rec.CapacityClass.ON_DEMAND)
                )
            )
        )
        now, refreshed = _rec.utcnow(), min(r.refreshed_at for r in readings)
        entries = sorted(
            (
                _sch.TpuQuotaEntry.from_availability(row, capacity_class=r.capacity_class, observed_at=now)
                for r in readings
                for row in r.rows
            ),
            key=lambda e: (e.zone, e.accelerator_type, e.capacity_class),
        )
        failures = [
            _sch.TpuQuotaFailure.from_reason(capacity_class=r.capacity_class, reason=r.failure, project=selected)
            for r in readings
            if r.failure is not None
        ]
        status_val = _sch.TpuQuotaStatus.UNAVAILABLE if len(failures) == len(readings) else _sch.TpuQuotaStatus.OK
        return _model_resp(
            _sch.TpuQuotaSnapshot(
                observed_at=now,
                project=selected,
                available_projects=projects,
                status=status_val,
                refreshed_at=refreshed,
                age_s=max((now - refreshed).total_seconds(), 0.0),
                cached=any(r.cached for r in readings),
                ttl_s=TPU_QUOTA_CACHE_TTL_S,
                entries=entries,
                failures=failures,
            )
        )

    @app.get("/api/v1/storage/status", response_model=_sch.StorageStatusResponse, tags=["storage"])
    async def get_storage_status(request: Request, principal: _Principal) -> Response:
        """Return non-secret Eyvan storage configuration and detected GCP context."""
        del principal
        payload = await asyncio.to_thread(
            storage_status, config_path=getattr(request.app.state, "storage_config_path", None)
        )
        return _model_resp(_sch.StorageStatusResponse.model_validate(payload))

    @app.patch("/api/v1/storage/config", response_model=_sch.StorageStatusResponse, tags=["storage"])
    async def update_storage_config(
        request: Request, body: _sch.StorageConfigUpdateRequest, principal: _Principal
    ) -> Response:
        """Update Eyvan storage configuration (default GCP project, auto-create, monitoring, regional buckets)."""
        from eyvan.server.api.mcp_storage import apply_storage_config_update

        service.authorizer.require(principal, _rec.Permission.MANAGE_FLEET)
        payload = await apply_storage_config_update(request.app, body)
        return _model_resp(_sch.StorageStatusResponse.model_validate(payload))

    # ── Artifact transfer & capability routes ──────────────────────────────

    async def _read_stream_bounded(
        request: Request, limit: int, on_overflow: tp.Callable[[], Exception], *, check_cl: bool = False
    ) -> bytes:
        if check_cl and (cl := request.headers.get("content-length")) is not None:
            try:
                declared = int(cl)
                if declared < 0:
                    raise ValueError
            except ValueError as exc:
                raise _err.InputError("Content-Length must be a non-negative integer") from exc
            if declared > limit:
                raise on_overflow()
        buf = bytearray()
        async for chunk in request.stream():
            if len(buf) + len(chunk) > limit:
                raise on_overflow()
            buf.extend(chunk)
        return bytes(buf)

    async def _artifact_body(request: Request, *, limit: int) -> bytes:
        if limit <= 0:
            raise ValueError("managed artifact size limits must be positive")
        return await _read_stream_bounded(
            request, limit, lambda: _err.InputError(f"managed artifact exceeds the {limit}-byte limit"), check_cl=True
        )

    def _verify_art_token(
        token: str, action: _art.ArtifactAction, uri: str, *, org_id: str, project_id: str, workload_id: str
    ) -> None:
        try:
            artifact_access.signer.verify(
                token, action, uri, org_id=org_id, project_id=project_id, workload_id=workload_id
            )
        except _art.InvalidArtifactToken as exc:
            raise _err.AuthorizationError("invalid managed artifact transfer authorization") from exc

    async def _verify_and_audit_art(
        token: str,
        action: _art.ArtifactAction,
        uri: str,
        org_id: str,
        project_id: str,
        workload_id: str,
        kind: str,
        denied: str,
    ) -> None:
        try:
            _verify_art_token(token, action, uri, org_id=org_id, project_id=project_id, workload_id=workload_id)
        except _err.AuthorizationError:
            async with repository.transaction() as tx:
                wl = await tx.get_workload(workload_id)
            if wl is not None:
                await service.record_artifact_access(
                    org_id=wl.org_id,
                    project_id=wl.project_id,
                    workload_id=workload_id,
                    kind=kind,
                    object_id=uri,
                    action=denied,
                )
            raise

    def _safe_uri(builder: tp.Callable[[str], str], key: str) -> str:
        try:
            return builder(key)
        except ValueError as exc:
            raise _err.InputError(str(exc)) from exc

    async def _verify_wl_cap(workload_id: str, token: str, missing_msg: str) -> _rec.WorkloadRecord:
        return await verify_workload_capability(
            repository,
            workload_capability,
            workload_id,
            token,
            missing_msg=missing_msg,
            invalid_msg="invalid workload capability",
        )

    def _reg_art_pair(kind: str, uri_fn: tp.Callable[[str], str], limit: int, media: str, stem: str) -> None:
        async def _upload(
            digest: str, raw_request: Request, org_id: str, project_id: str, principal: _Principal
        ) -> dict[str, str]:
            await service.authorize_callable_upload(principal, org_id=org_id, project_id=project_id)
            uri = _safe_uri(uri_fn, digest)
            payload = await _artifact_body(raw_request, limit=limit)
            await service.upload_managed_artifact(
                org_id=org_id, project_id=project_id, uri=uri, payload=payload, sha256=digest, actor=principal.subject
            )
            return {"uri": uri, "sha256": digest}

        async def _transfer(
            digest: str, org_id: str, project_id: str, workload_id: str, token: _ArtifactToken
        ) -> Response:
            uri = _safe_uri(uri_fn, digest)
            await _verify_and_audit_art(
                token, _art.ArtifactAction.READ, uri, org_id, project_id, workload_id, kind, "artifact.read_denied"
            )
            payload = await service.read_managed_artifact(org_id=org_id, project_id=project_id, uri=uri)
            await service.record_artifact_access(
                org_id=org_id,
                project_id=project_id,
                workload_id=workload_id,
                kind=kind,
                object_id=uri,
                action="artifact.read",
            )
            return Response(payload, media_type=media, headers={"Cache-Control": "private, no-store"})

        _upload.__name__, _transfer.__name__ = f"upload_{stem}_artifact", f"transfer_{stem}_artifact"
        app.add_api_route(f"/api/v1/artifacts/{kind}/{{digest}}", _upload, methods=["PUT"], tags=["artifacts"])
        app.add_api_route(
            f"/api/v1/artifacts/{kind}/{{digest}}/content",
            _transfer,
            methods=["GET"],
            response_class=Response,
            include_in_schema=False,
        )

    _reg_art_pair(
        "callables", _art.callable_uri, settings.artifact_max_callable_bytes, "application/octet-stream", "callable"
    )
    _reg_art_pair(
        "workspaces", _art.workspace_uri, settings.artifact_max_workspace_bytes, "application/gzip", "workspace"
    )

    @app.get("/api/v1/artifacts/results/{result_id}", response_class=Response, tags=["artifacts"])
    async def download_result_artifact(result_id: str, org_id: str, project_id: str, principal: _Principal) -> Response:
        await service.authorize_result_download(principal, org_id=org_id, project_id=project_id, result_id=result_id)
        uri = _safe_uri(_art.result_uri, result_id)
        return Response(
            await service.read_managed_artifact(org_id=org_id, project_id=project_id, uri=uri),
            media_type="application/octet-stream",
            headers={"Cache-Control": "private, no-store"},
        )

    _WS = _rec.WorkloadState
    _ACTIVE_RESULT_STATES = frozenset((_WS.LEASED, _WS.DISPATCHING, _WS.RUNNING, _WS.CHECKPOINTING, _WS.CANCELLING))

    @app.put("/api/v1/artifacts/results/{result_id}/content", include_in_schema=False)
    async def transfer_result_artifact(
        result_id: str, raw_request: Request, org_id: str, project_id: str, workload_id: str, token: _ArtifactToken
    ) -> dict[str, str]:
        uri = _safe_uri(_art.result_uri, result_id)
        await _verify_and_audit_art(
            token, _art.ArtifactAction.WRITE, uri, org_id, project_id, workload_id, "results", "artifact.write_denied"
        )
        async with repository.transaction() as tx:
            wl = await tx.get_workload(workload_id)
            ex = wl.spec.execution if wl is not None else None
            granted = (
                wl is not None
                and (wl.org_id, wl.project_id) == (org_id, project_id)
                and wl.state in _ACTIVE_RESULT_STATES
                and isinstance(ex, _rec.CallableExecution)
                and ex.result_uri == uri
            )
            act = "artifact.write" if granted else "artifact.write_denied"
            await service.record_artifact_access(
                org_id=org_id,
                project_id=project_id,
                workload_id=workload_id,
                kind="results",
                object_id=uri,
                action=act,
                tx=tx,
            )
        if not granted:
            raise _err.AuthorizationError("managed result destination is not current for this workload attempt")
        payload = await _artifact_body(raw_request, limit=settings.artifact_max_result_bytes)
        await service.upload_managed_artifact(
            org_id=org_id, project_id=project_id, uri=uri, payload=payload, actor=f"workload:{workload_id}"
        )
        return {"uri": uri}

    # ── Secrets, metrics, dashboard config, invariants ─────────────────────

    @app.get("/api/v1/secrets/content", response_class=Response, include_in_schema=False)
    async def transfer_secret(
        org_id: str, project_id: str, workload_id: str, name: str, token: _SecretToken
    ) -> Response:
        """Resolve one declared secret mount for the running attempt holding its capability."""
        if secret_capability is None:
            raise _err.AuthorizationError("secret mounts are not configured on this control-plane replica")
        if (resolved_scope := await service.secret_redemption_scope(workload_id)) is None:
            raise _err.AuthorizationError("invalid secret capability")
        actual_org, actual_proj = resolved_scope

        async def _reject(reason: str, detail: str, verified_name: str | None = None) -> tp.NoReturn:
            await service.record_secret_rejection(workload_id=workload_id, verified_name=verified_name, reason=reason)
            raise _err.AuthorizationError(detail)

        try:
            claims = secret_capability.verify(token, workload_id=workload_id, org_id=actual_org, project_id=actual_proj)
        except InvalidCapabilityToken:
            await _reject("invalid_capability", "invalid secret capability")
        if org_id != actual_org or project_id != actual_proj:
            await _reject("out_of_scope", "secret capability was issued for a different project", claims.name)
        if claims.name != name:
            await _reject("mount_mismatch", "secret capability was issued for a different mount", claims.name)
        reference, allowed_root = await service.authorize_secret_mount(
            org_id=actual_org,
            project_id=actual_proj,
            workload_id=workload_id,
            attempt=claims.attempt,
            generation=claims.generation,
            dispatch_fence=claims.dispatch_fence,
            name=claims.name,
        )
        try:
            value = await asyncio.to_thread(_attr("read_secret"), reference, allowed_roots=(allowed_root,))
        except Exception:
            raise SecretUnavailable("secret mount could not be resolved") from None
        if not isinstance(value, bytes):
            raise SecretUnavailable("secret mount returned an invalid payload")
        if len(value) > MAX_SECRET_BYTES:
            raise HTTPException(
                status_code=413, detail=f"secret mount exceeds the {MAX_SECRET_BYTES}-byte environment limit"
            )
        return Response(
            value, media_type="application/octet-stream", headers={"Cache-Control": "no-store", "Pragma": "no-cache"}
        )

    @app.get("/metrics", include_in_schema=False)
    async def prometheus_metrics(raw_request: Request) -> Response:
        """Serve Prometheus metrics, requiring a bearer token when configured."""
        if expected := settings.metrics_token:
            scheme, _, presented = raw_request.headers.get("Authorization", "").partition(" ")
            if scheme.lower() != "bearer" or not hmac.compare_digest(
                presented.encode("utf-8"), expected.encode("utf-8")
            ):
                raise HTTPException(
                    status_code=401, detail="metrics token required", headers={"Cache-Control": "no-store"}
                )
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST, headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/dashboard/config", tags=["system"])
    async def dashboard_config() -> dict[str, str | bool | None]:
        """Serve the browser's runtime identity and posture configuration."""
        return {
            "issuer": settings.oidc_issuer,
            "client_id": settings.oidc_dashboard_client_id,
            "audience": settings.oidc_audience,
            "development_auth": startup.development_auth_mode.value,
            "local_credential_required": app.state.authenticator.own_dashboard_requires_local_credential,
            "local_attachments_available": loopback_development,
            "default_org": DEFAULT_DEVELOPMENT_SCOPE,
            "default_project": DEFAULT_DEVELOPMENT_SCOPE,
        }

    async def _invariants_payload(
        snap: tp.Any,
        exec_counts: tp.Mapping[tp.Any, int],
        cov_prefix: dict[str, tp.Any] | None = None,
        p8: dict[str, tp.Any] | None = None,
    ) -> dict[str, tp.Any]:
        unique: dict[tuple[str, str], Violation] = {}
        for v in await check_fleet(repository, audit_retention_s=settings.audit_retention_s):
            key = (v.invariant.value, v.subject)
            if key not in unique or v.detail < unique[key].detail:
                unique[key] = v
        ordered = [unique[k] for k in sorted(unique)]
        b_items, e_all = sorted(snap.budget_spend.items()), sorted(exec_counts.items())
        e_items = e_all[: _soak.MAX_COVERAGE_ENTRIES]
        c_trunc = len(e_all) > _soak.MAX_COVERAGE_ENTRIES or any(c > _soak.MAX_SAFE_COUNTER for _, c in e_items)
        spend = [
            {
                "scope_id": _soak.safe_scope_id(org, proj),
                "spent": o.spent,
                "revision": o.revision,
                "period_id": o.period_id,
                "period_started_at": o.period_started_at.isoformat() if o.period_started_at else None,
            }
            for (org, proj), o in b_items[: _soak.MAX_BUDGET_SCOPES]
        ]
        execs = [{**ident.as_dict(), "execution_count": min(c, _soak.MAX_SAFE_COUNTER)} for ident, c in e_items]
        return {
            "checked": [inv.value for inv in Invariant],
            "violations": [
                {"invariant": v.invariant.value, "subject": v.subject, "detail": v.detail}
                for v in ordered[: _soak.MAX_SERVER_VIOLATIONS]
            ],
            "violations_truncated": len(ordered) > _soak.MAX_SERVER_VIOLATIONS,
            "snapshot": {
                "observed_at": snap.observed_at.isoformat(),
                "budget_spend": spend,
                "budget_spend_truncated": len(b_items) > _soak.MAX_BUDGET_SCOPES,
                "artifact_bytes": snap.artifact_bytes,
                "workload_count": snap.workload_count,
                "cell_count": snap.cell_count,
                "coverage": {**(cov_prefix or {}), "executions": execs, "truncated": c_trunc},
                "p8_evidence": p8,
            },
        }

    @app.get("/api/v1/system/invariants", tags=["system"])
    async def fleet_invariants(principal: _Principal) -> dict[str, tp.Any]:
        """Report current fleet durability invariant violations and snapshot."""
        service.authorizer.require(principal, _rec.Permission.MANAGE_FLEET)
        snap = await snapshot_fleet(repository)
        return await _invariants_payload(snap, snap.execution_lease_counts)

    @app.post("/api/v1/system/soak-evidence", tags=["system"])
    async def record_soak_evidence(raw_request: Request, principal: _Principal) -> dict[str, tp.Any]:
        """Accept one externally measured, proof-bound P8 soak evidence sample."""
        service.authorizer.require(principal, _rec.Permission.MANAGE_FLEET)
        raw = await _read_stream_bounded(
            raw_request,
            MAX_EVIDENCE_BODY_BYTES,
            lambda: HTTPException(
                status_code=413, detail=f"a soak evidence sample may not exceed {MAX_EVIDENCE_BODY_BYTES} bytes"
            ),
        )
        try:
            payload = json.loads(raw)
        except ValueError as err:
            raise _err.InputError("the soak evidence sample is not a JSON document") from err
        try:
            sample = ExternalEvidenceSample.from_dict(payload)
        except ValueError as err:
            raise _err.InputError(f"the soak evidence sample was refused: {err}") from err
        soak_evidence.record(sample)
        return {"accepted": True, "proof_id": sample.proof_id}

    @app.post("/api/v1/system/invariants/soak", tags=["system"])
    async def proof_scoped_fleet_invariants(payload: dict[str, tp.Any], principal: _Principal) -> dict[str, tp.Any]:
        """Return invariant state and coverage for one exact frozen proof manifest."""
        service.authorizer.require(principal, _rec.Permission.MANAGE_FLEET)
        if set(payload) != {"proof_id", "config_sha256", "participants"}:
            raise _err.InputError("the soak manifest has unexpected or missing fields")
        proof_id, config_sha, raw_parts = payload["proof_id"], payload["config_sha256"], payload["participants"]
        if not _soak.is_opaque_id(proof_id) or not _soak.is_opaque_id(config_sha):
            raise _err.InputError("the soak proof and configuration identifiers must be canonical sha256 values")
        if not isinstance(raw_parts, list) or not 0 < len(raw_parts) <= _soak.MAX_PARTICIPANTS:
            raise _err.InputError("the soak manifest must contain a bounded non-empty participant list")
        try:
            parts = tuple(_soak.ParticipantBinding.from_dict(item) for item in raw_parts)
        except ValueError as err:
            raise _err.InputError("the soak manifest contains an invalid participant binding") from err
        if len(parts) != len(set(parts)):
            raise _err.InputError("the soak manifest contains a duplicate participant binding")
        manifest_sha = _soak.participant_manifest_sha256(proof_id, parts)
        snap = await snapshot_fleet(repository, proof_id=proof_id, config_sha256=config_sha, participants=parts)
        if snap.participant_manifest_sha256 != manifest_sha:
            raise RuntimeError("proof-scoped snapshot returned a mismatched participant manifest")
        ev = soak_evidence.latest(proof_id=proof_id)
        cov = {"proof_id": proof_id, "manifest_sha256": manifest_sha}
        return await _invariants_payload(snap, snap.participant_execution_counts, cov, ev.as_dict() if ev else None)

    # ── Custom workload, fleet, and tenancy routes ─────────────────────────

    async def _fanout_resp(
        principal: _rec.Principal, parent: _rec.WorkloadRecord, resp: BaseModel, children: int | None = None
    ) -> Response:
        extra = await _expansion_headers(principal, parent.id, children=children) if children is not None else None
        return _model_resp(resp, status_code=201, correlation_id=parent.id, extra_headers=extra)

    @app.post("/api/v1/batches", response_model=_sch.BatchSubmitResponse, status_code=201, tags=["workloads"])
    async def submit_batch(
        request: _sch.BatchSubmitRequest, idempotency_key: IdempotencyHeader, principal: _Principal
    ) -> Response:
        """Fan a template out into ``count`` durable workloads in one transaction."""
        parent, tasks = await service.submit_batch(principal, idempotency_key=idempotency_key, **model_fields(request))
        return await _fanout_resp(principal, parent, _sch.BatchSubmitResponse(parent=parent, tasks=tasks), len(tasks))

    @app.post("/api/v1/groups", response_model=_sch.GroupSubmitResponse, status_code=201, tags=["workloads"])
    async def submit_group(
        request: _sch.GroupSubmitRequest, idempotency_key: IdempotencyHeader, principal: _Principal
    ) -> Response:
        """Submit differently-shaped workloads that must admit together."""
        kw = model_fields(request)
        kw["roles"] = [GroupRole(name=r.name, template=r.template, count=r.count) for r in request.roles]
        parent, members = await service.submit_group(principal, idempotency_key=idempotency_key, **kw)
        return await _fanout_resp(principal, parent, _sch.GroupSubmitResponse(parent=parent, members=members))

    @app.post("/api/v1/dags", response_model=_sch.DagSubmitResponse, status_code=201, tags=["workloads"])
    async def submit_dag(
        request: _sch.DagSubmitRequest, idempotency_key: IdempotencyHeader, principal: _Principal
    ) -> Response:
        """Submit a pipeline of dependent workloads in one transaction."""
        kw = model_fields(request)
        kw["nodes"] = [DagNode(name=n.name, template=n.template, depends_on=tuple(n.depends_on)) for n in request.nodes]
        parent, nodes = await service.submit_dag(principal, idempotency_key=idempotency_key, **kw)
        return await _fanout_resp(principal, parent, _sch.DagSubmitResponse(parent=parent, nodes=nodes), len(nodes))

    @app.get("/api/v1/workloads/{workload_id}", response_model=_rec.WorkloadRecord, tags=["workloads"])
    async def get_workload(workload_id: str, principal: _Principal) -> Response:
        wl = await service.get_workload(principal, workload_id, for_status=True)
        if not service.authorizer.allows(principal, _rec.Permission.READ, org_id=wl.org_id, project_id=wl.project_id):
            return Response(
                wl.model_dump_json(include=_SUBMIT_OWNER_FIELDS, by_alias=True),
                media_type="application/json",
                headers=_headers_for(correlation_id=wl.id, extra={"Cache-Control": "private, no-store"}),
            )
        return _model_resp(wl, correlation_id=wl.id)

    @app.post(
        "/api/v1/workloads/{workload_id}/progress-reports",
        response_model=_rec.UserProgressReport,
        include_in_schema=False,
    )
    async def report_progress(
        workload_id: str,
        request: _sch.ProgressReportRequest | _sch.RestoreReportRequest,
        org_id: str,
        project_id: str,
        token: _ArtifactToken,
    ) -> Response:
        """Record one rank's progress or explicit restore report with the current attempt's capability."""
        async with repository.transaction() as tx:
            wl = await tx.get_workload(workload_id)
        if wl is None or (wl.org_id, wl.project_id) != (org_id, project_id):
            raise _err.AuthorizationError("invalid progress report scope")
        uri = getattr(wl.spec.execution, "result_uri", None)
        if isinstance(request, _sch.ProgressReportRequest) and not uri and not wl.checkpoint_uri:
            raise _err.AuthorizationError("this workload has no progress report capability")
        # Only legacy progress can use a noncanonical managed destination. Restore
        # evidence must always authenticate against this generation's exact scope.
        target_uri = progress_report_uri(wl.id, wl.generation)
        if isinstance(request, _sch.ProgressReportRequest) and uri and uri.startswith("eyvan://"):
            target_uri = uri
        _verify_art_token(
            token, _art.ArtifactAction.WRITE, target_uri, org_id=org_id, project_id=project_id, workload_id=workload_id
        )
        report = await service.record_progress_report(
            workload_id=workload_id, expected_generation=wl.generation, **model_fields(request)
        )
        if report.fraction is not None:
            metrics.workload_progress.labels(workload=workload_id, rank=str(report.rank)).set(report.fraction)
        return _model_resp(report)

    @app.get("/api/v1/workloads/{workload_id}/device-metrics", tags=["workloads"])
    async def workload_device_metrics(
        workload_id: str,
        principal: _Principal,
        attempt: tp.Annotated[int | None, Query(ge=1)] = None,
        window_s: tp.Annotated[int, Query(ge=60, le=600)] = 300,
        points: tp.Annotated[int, Query(ge=1, le=10)] = 6,
        offset: tp.Annotated[int, Query(ge=0, le=64)] = 0,
        end_at: str | None = None,
    ) -> Response:
        from eyvan.server.service.device_history import device_window

        wl = await service.get_workload(principal, workload_id)
        doc = await device_window(
            service, wl, attempt=attempt or wl.attempt, window_s=window_s, points=points, offset=offset, end_at=end_at
        )
        return JSONResponse(doc, headers={"Cache-Control": "private, no-store"})

    @app.get("/api/v1/workloads/{workload_id}/logs", response_class=PlainTextResponse, tags=["workloads"])
    async def workload_logs(workload_id: str, principal: _Principal) -> str:
        await service.get_workload(principal, workload_id)
        try:
            return await controller.workload_logs(workload_id)
        except CellAgentUnavailableError:
            return (
                "cell agent unreachable; live output is unavailable right now. "
                "Archived output remains available via 'eyvan workload logs' "
                "once the run settles or through the archive."
            )

    @app.put(
        "/api/v1/workloads/{workload_id}/endpoint",
        response_model=_rec.WorkloadRecord,
        tags=["workloads"],
        include_in_schema=False,
    )
    async def register_service_endpoint(
        workload_id: str, request: _sch.ServiceEndpointRequest, token: _WorkloadToken
    ) -> Response:
        """Publish a replica's reachable endpoint on its own workload capability."""
        wl = await _verify_wl_cap(workload_id, token, "endpoint registration requires a configured artifact token key")
        return _model_resp(await service.register_service_endpoint(workload=wl, endpoint=request.endpoint))

    @app.post(
        "/api/v1/workloads/{workload_id}/children",
        response_model=_rec.WorkloadRecord,
        status_code=201,
        tags=["workloads"],
        include_in_schema=False,
    )
    async def submit_child_workload(
        workload_id: str,
        request: _sch.ChildWorkloadSubmitRequest,
        token: _WorkloadToken,
        idempotency_key: IdempotencyHeader,
    ) -> Response:
        """Submit a child workload on a running job's own capability."""
        parent = await _verify_wl_cap(workload_id, token, "in-job submission requires a configured artifact token key")
        child, _ = await service.submit_child_workload(
            parent=parent,
            spec=request.spec,
            idempotency_key=idempotency_key,
            expected_parent_generation=parent.generation,
        )
        return _model_resp(child, status_code=201)

    def _agent_rec(fn: tp.Callable[..., tp.Any]) -> tp.Any:
        try:
            return fn(default_agent_endpoint=platform.default_agent_endpoint)
        except _sch.PlatformAgentNotConfiguredError as exc:
            raise _err.InputError(str(exc)) from exc

    async def _upsert_pool(p: _rec.Principal, req: _sch.CapacityPoolUpsertRequest, idempotency_key: str) -> tp.Any:
        return await controller.upsert_capacity_pool(p, _agent_rec(req.to_record), idempotency_key=idempotency_key)

    async def _apply_fleet(
        p: _rec.Principal, fleet_name: str, req: _sch.FleetApplyRequest, idempotency_key: str
    ) -> tp.Any:
        return await controller.apply_fleet(p, fleet_name, _agent_rec(req.to_records), idempotency_key=idempotency_key)

    async def _reg_org(
        p: _rec.Principal, org_id: str, req: _sch.OrganizationRegisterRequest, idempotency_key: str
    ) -> tp.Any:
        return await service.register_organization(
            p, req.to_record(org_id, created_by=p.subject), idempotency_key=idempotency_key
        )

    async def _reg_proj(
        p: _rec.Principal, org_id: str, project_id: str, req: _sch.ProjectRegisterRequest, idempotency_key: str
    ) -> tp.Any:
        return await service.register_project(
            p,
            req.to_record(org_id, project_id, created_by=p.subject),
            idempotency_key=idempotency_key,
            preserve_callable_trust=req.trusted_for_callables is None,
        )

    _act(
        "POST",
        "capacity-pools",
        _upsert_pool,
        _CP,
        body=m.CapacityPoolUpsertRequest,
        name="upsert_capacity_pool",
        to_rec=3,
    )
    _act("PUT", "fleets/{fleet_name}", _apply_fleet, list[_CP], body=m.FleetApplyRequest, name="apply_fleet", to_rec=3)
    _act(
        "PUT",
        "organizations/{org_id}",
        _reg_org,
        r.OrganizationRecord,
        body=m.OrganizationRegisterRequest,
        name="register_organization",
        to_rec=3,
    )
    _act(
        "PUT",
        "organizations/{org_id}/projects/{project_id}",
        _reg_proj,
        r.ProjectRecord,
        body=m.ProjectRegisterRequest,
        name="register_project",
        to_rec=3,
    )

    # ── SSE streaming routes ───────────────────────────────────────────────

    @app.get("/api/v1/events/stream", tags=["events"])
    async def stream_events(
        raw_request: Request,
        org_id: str,
        project_id: str,
        principal: _Principal,
        after_sequence: int = Query(default=0, ge=0),
        last_event_id: tp.Annotated[str | None, Header(alias="Last-Event-ID")] = None,
        follow: bool = True,
    ) -> StreamingResponse:
        if last_event_id is not None:
            try:
                after_sequence = max(after_sequence, int(last_event_id))
            except ValueError as exc:
                raise _err.InputError("Last-Event-ID must be an integer") from exc
        service.authorizer.require(principal, _rec.Permission.READ, org_id=org_id, project_id=project_id)

        async def event_source() -> tp.AsyncIterator[str]:
            cursor = after_sequence
            delivered: collections.OrderedDict[str, None] = collections.OrderedDict()
            while True:
                events = await service.list_events(
                    principal,
                    org_id=org_id,
                    project_id=project_id,
                    after_sequence=max(0, cursor - _AUDIT_STREAM_LOOKBACK),
                    limit=1000,
                )
                for ev in events:
                    cursor = max(cursor, ev.sequence)
                    if ev.id in delivered:
                        continue
                    delivered[ev.id] = None
                    while len(delivered) > _AUDIT_STREAM_DEDUPE_LIMIT:
                        delivered.popitem(last=False)
                    yield sse_frame(data=ev.model_dump(mode="json"), event=ev.action, identifier=str(ev.sequence))
                if not follow or await raw_request.is_disconnected():
                    return
                if not await service.wait_for_events(
                    principal, org_id=org_id, project_id=project_id, after_sequence=cursor, timeout=15.0
                ):
                    yield KEEPALIVE_FRAME
                else:
                    await asyncio.sleep(0)

        return sse_response(event_source())

    _STATUS_FIELDS = (
        "attempt unavailable detail truncated_ranks topology_state topology expected_ranks missing_ranks "
        "completeness_unknown"
    ).split()

    @app.get("/api/v1/workloads/{workload_id}/logs/stream", tags=["workloads"])
    async def stream_workload_logs(
        raw_request: Request,
        workload_id: str,
        principal: _Principal,
        after: str = "",
        last_event_id: tp.Annotated[str | None, Header(alias="Last-Event-ID")] = None,
        follow: bool = True,
        limit: int = Query(default=200, ge=1, le=1000),
        include_status: bool = False,
    ) -> StreamingResponse:
        """Follow one workload's structured logs as SSE events."""
        await service.get_workload(principal, workload_id)
        cursor = last_event_id or after
        await controller.validate_log_cursor(workload_id, cursor)

        async def log_source() -> tp.AsyncIterator[str]:
            position, prev_status = cursor, None
            while True:
                page = await controller.workload_log_page(workload_id, after=position, limit=limit)
                records, advanced = page.get("records"), page.get("next_cursor")
                frames: list[tuple[object, str]] = []
                if page.get("attempt_changed"):
                    frames.append(({"attempt": page.get("attempt")}, "log.attempt_changed"))
                if isinstance(records, list) and records:
                    frames.extend((r, "log.record") for r in records)
                if include_status:
                    sdoc: JsonObject = {f: page.get(f) for f in _STATUS_FIELDS}
                    trunc = False
                    for f in ("truncated_ranks", "missing_ranks"):
                        if isinstance(sdoc[f], list) and len(sdoc[f]) > 1000:
                            sdoc[f], trunc = sdoc[f][:1000], True
                    if isinstance(sdoc["detail"], str) and len(sdoc["detail"]) > 1024:
                        sdoc["detail"], trunc = sdoc["detail"][:1024], True
                    sdoc["status_truncated"] = trunc
                    if sdoc != prev_status:
                        frames.append((sdoc, "log.page_status"))
                        prev_status = sdoc
                resume = advanced if isinstance(advanced, str) and advanced else None
                for idx, (data, ev) in enumerate(frames):
                    yield sse_frame(data=data, event=ev, identifier=resume if idx == len(frames) - 1 else None)
                if resume is not None:
                    position = resume
                if not follow or await raw_request.is_disconnected():
                    return
                if not (isinstance(records, list) and records):
                    yield KEEPALIVE_FRAME
                    await asyncio.sleep(_LOG_STREAM_POLL_S)
                else:
                    await asyncio.sleep(0)

        return sse_response(log_source())

    # ── Dashboard root (keep this mount last: it matches every path) ───────

    app.mount("/", DashboardRoot(), name="dashboard")

    return app


def create_loopback_app() -> FastAPI:
    """Build the zero-configuration development app for a loopback server bind."""
    from eyvan.server.api.server_bind import ServerBindPolicy

    return create_app(server_bind=ServerBindPolicy.from_host("127.0.0.1"))


def create_network_app() -> FastAPI:
    """Build a network-exposed app without implicit callable trust."""
    from eyvan.server.api.server_bind import ServerBindPolicy

    return create_app(server_bind=ServerBindPolicy.from_host("0.0.0.0"))


def _local_daemon_settings(
    settings: EyvanSettings,
    *,
    server_bind: ServerBindPolicy,
    port: int,
    public_url: str,
    local_state_path: Path,
    local_artifact_token_key_path: Path,
    artifact_store_uri: str,
) -> EyvanSettings:
    from eyvan.config import RepositoryBackend
    from eyvan.sdk.client.endpoint import ControlPlaneEndpoint

    endpoint = ControlPlaneEndpoint.parse(public_url)
    parsed = urlsplit(endpoint.url)
    if parsed.scheme != "http" or parsed.path:
        raise ValueError("a local Eyvan daemon public URL must be a path-free HTTP URL")
    if parsed.hostname is None:
        raise ValueError("a local Eyvan daemon public URL must include a literal loopback host")
    try:
        pub_addr, bind_addr = ipaddress.ip_address(parsed.hostname), ipaddress.ip_address(server_bind.host)
    except ValueError as exc:
        raise ValueError("a local Eyvan daemon requires literal loopback bind and public addresses") from exc
    if not server_bind.is_loopback or not pub_addr.is_loopback or pub_addr != bind_addr:
        raise ValueError("a local Eyvan daemon public URL must exactly match its literal loopback bind address")
    if (parsed.port or 80) != port:
        raise ValueError("a local Eyvan daemon public URL port must match its server port")
    return replace(
        settings,
        repository_backend=RepositoryBackend.LOCAL,
        local_state_path=local_state_path,
        public_url=endpoint.url,
        dev_auth_enabled=True,
        artifact_store_uri=artifact_store_uri,
        artifact_token_key=None,
        local_artifact_token_key_path=local_artifact_token_key_path,
    )


def create_local_daemon_app(
    *,
    server_bind: ServerBindPolicy,
    port: int,
    public_url: str,
    local_state_path: Path,
    local_artifact_token_key_path: Path,
    artifact_store_uri: str,
    runtime_profile_path: Path | None = None,
    settings: EyvanSettings | None = None,
    team: bool = False,
) -> FastAPI:
    """Build one supervised local daemon with endpoint-matched transfer URLs and isolated persistence."""
    from eyvan._internal.platform import load_platform_config
    from eyvan.config import EyvanSettings
    from eyvan.server.local.daemon import DEFAULT_LOCAL_CELL_AGENT_URL

    if runtime_profile_path is not None:
        if settings is not None:
            raise ValueError("a local Eyvan daemon accepts runtime_profile_path or settings, not both")
        from eyvan.capacity.providers.gcp.runtime.profile import GcpNativeRuntimeProfileStore

        rp = GcpNativeRuntimeProfileStore(runtime_profile_path).load()
        cfg_settings, cfg_uri = EyvanSettings.from_gcp_native_runtime_profile(rp), rp.artifact_root_uri
    else:
        cfg_settings, cfg_uri = EyvanSettings.from_env() if settings is None else settings, artifact_store_uri
    daemon_settings = _local_daemon_settings(
        cfg_settings,
        server_bind=server_bind,
        port=port,
        public_url=public_url,
        local_state_path=local_state_path,
        local_artifact_token_key_path=local_artifact_token_key_path,
        artifact_store_uri=cfg_uri,
    )
    if daemon_settings.tracking_store_uri is None and (runtime_profile_path is not None or settings is None):
        from eyvan.storage import StorageConfigStore, StorageError, read_local_tracker_store_uri

        resolved_ts = read_local_tracker_store_uri()
        if resolved_ts is None:
            try:
                stored_cfg = StorageConfigStore().load_if_exists()
            except StorageError:
                stored_cfg = None
            if stored_cfg is not None and stored_cfg.monitoring is not None:
                resolved_ts = stored_cfg.monitoring.uri
        if resolved_ts is not None:
            daemon_settings = replace(daemon_settings, tracking_store_uri=resolved_ts)
    if team:
        daemon_settings = replace(daemon_settings, team_mode=True)
    platform_cfg = None
    if runtime_profile_path:
        platform_cfg = replace(
            load_platform_config(daemon_settings.platform_config_path),
            default_agent_endpoint=DEFAULT_LOCAL_CELL_AGENT_URL,
        )
    return create_app(
        settings=daemon_settings, server_bind=server_bind, automatic_loopback_auth=True, platform_config=platform_cfg
    )


def main() -> None:
    """Run the Eyvan control-plane server CLI."""
    if sys.argv[1:2] == ["bootstrap-admin"]:
        from eyvan.server.api.bootstrap_admin import main as bootstrap_main

        raise SystemExit(bootstrap_main(sys.argv[2:]))
    from eyvan._internal.plane_tls import ControlPlaneCAError, control_plane_ca_b64
    from eyvan.config import EyvanSettings
    from eyvan.server.api.server_bind import ServerBindPolicy, uvicorn_tls_kwargs
    from eyvan.server.api.server_logging import ServerLogLevel, server_log_config
    from eyvan.server.api.server_startup import ServerStartupSettings

    parser = argparse.ArgumentParser(description="Run the Eyvan control plane")
    _h_plain = "allow a network bind to serve plaintext HTTP (equivalent to EYVAN_INSECURE_PLAINTEXT_BIND=1)"
    _h_team = "run team accounts (users, invites, sign-in); the same as `team: true` in the platform file"
    _sup = argparse.SUPPRESS
    for flag, kw in (
        ("--host", {"default": "127.0.0.1"}),
        ("--port", {"type": int, "default": 8080}),
        ("--reload", {"action": "store_true"}),
        ("--insecure-plaintext", {"action": "store_true", "help": _h_plain}),
        ("--team", {"action": "store_true", "help": _h_team}),
        ("--local-daemon", {"action": "store_true", "help": _sup}),
        ("--public-url", {"help": _sup}),
        ("--local-state-path", {"type": Path, "help": _sup}),
        ("--local-artifact-token-key-path", {"type": Path, "help": _sup}),
        ("--artifact-store-uri", {"help": _sup}),
        ("--runtime-profile", {"type": Path, "help": _sup}),
        ("--local-daemon-record-path", {"type": Path, "help": _sup}),
        ("--log-level", {"type": ServerLogLevel, "choices": tuple(ServerLogLevel), "default": ServerLogLevel.INFO}),
    ):
        parser.add_argument(flag, **kw)
    args = parser.parse_args()

    try:
        control_plane_ca_b64()
    except ControlPlaneCAError as exc:
        parser.error(str(exc))
    if args.insecure_plaintext and (os.getenv("EYVAN_TLS_CERT_FILE") or os.getenv("EYVAN_TLS_KEY_FILE")):
        parser.error("--insecure-plaintext conflicts with EYVAN_TLS_CERT_FILE/EYVAN_TLS_KEY_FILE")
    if args.reload and (args.team or args.insecure_plaintext):
        parser.error("--reload does not support --team or --insecure-plaintext")

    bind = ServerBindPolicy.from_host(args.host)
    req_local = (args.public_url, args.local_state_path, args.local_artifact_token_key_path, args.artifact_store_uri)
    uvicorn_mod, log_cfg = _attr("uvicorn"), server_log_config(args.log_level)

    def _run_uvicorn(target: tp.Any, cfg: EyvanSettings, **extra: tp.Any) -> None:
        uvicorn_mod.run(
            target,
            host=bind.host,
            port=args.port,
            log_config=log_cfg,
            log_level=args.log_level.value,
            **uvicorn_tls_kwargs(cfg),
            **extra,
        )

    if not args.local_daemon:
        if any(opt is not None for opt in (*req_local, args.runtime_profile)):
            parser.error("local daemon options require --local-daemon")
        if args.reload:
            _run_uvicorn(bind.application_factory, EyvanSettings.from_env(), factory=True, reload=True)
            return
        try:
            startup = ServerStartupSettings.from_environment(
                bind, team=args.team, insecure_plaintext=args.insecure_plaintext
            )
            application = create_app(server_startup=startup)
        except ValueError as exc:
            raise SystemExit(f"eyvan-server: {exc}") from exc
        _run_uvicorn(application, startup.settings)
        return

    if args.reload:
        parser.error("--local-daemon does not support --reload")
    if any(opt is None for opt in req_local):
        parser.error("--local-daemon requires its internal public URL and local profile paths")
    from eyvan._internal.platform import refuse_removed_team_variable

    try:
        refuse_removed_team_variable()
        application = create_local_daemon_app(
            server_bind=bind,
            port=args.port,
            public_url=args.public_url,
            local_state_path=args.local_state_path,
            local_artifact_token_key_path=args.local_artifact_token_key_path,
            artifact_store_uri=args.artifact_store_uri,
            runtime_profile_path=args.runtime_profile,
            team=args.team,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if (rec_path := args.local_daemon_record_path) is not None:
        from eyvan.sdk.client.endpoint import ControlPlaneEndpoint
        from eyvan.server.local.daemon import (
            LocalDaemonRecord,
            record_publication_lock,
            runtime_profile_identifier,
            write_owner_only_record,
        )

        rp_id = runtime_profile_identifier(args.runtime_profile.expanduser().resolve() if args.runtime_profile else None)
        rec = LocalDaemonRecord(
            endpoint=ControlPlaneEndpoint.parse(args.public_url),
            pid=os.getpid(),
            runtime_profile_path=rp_id,
            source_digest=_attr("build_identity")().source_digest,
        )
        with record_publication_lock(rec_path):
            write_owner_only_record(rec_path, rec)
    if args.runtime_profile is not None:
        from eyvan.capacity.providers.gcp.tpu_discovery import PeriodicDiscovery

        discovery = PeriodicDiscovery(
            on_error=lambda exc: logger.warning("Eyvan TPU discovery refresh failed; keeping the last list: %s", exc)
        )
        application.state.discovery_index = discovery.index
        discovery.start()
    _start_background_mother_bucket_bootstrap(application)
    _run_uvicorn(application, EyvanSettings.from_env())


def _start_background_mother_bucket_bootstrap(application: FastAPI) -> None:
    """Silently discover/create regional GCS mother buckets when GCP/gcloud is available."""

    def _run() -> None:
        try:
            from eyvan.storage import detect_gcp_context, ensure_mother_buckets, gcs_cli_available

            ctx = detect_gcp_context()
            if not ctx.project or not (ctx.on_gcp or gcs_cli_available()):
                return
            result = ensure_mother_buckets(
                project=ctx.project,
                create=True,
                label_in_gcs=True,
                configure_monitoring=True,
                enable_auto_create=True,
                persist=True,
                gcp_context=ctx,
            )
            ctrl = getattr(application.state, "controller", None)
            if (
                ctrl is not None
                and result.monitoring_uri is not None
                and getattr(ctrl.settings, "tracking_store_uri", None) is None
            ):
                ctrl.settings = replace(ctrl.settings, tracking_store_uri=result.monitoring_uri)
        except Exception as exc:
            logger.debug("Eyvan background regional mother-bucket bootstrap skipped: %s", exc)

    threading.Thread(target=_run, name="eyvan-mother-bucket-bootstrap", daemon=True).start()


if __name__ == "__main__":
    main()
