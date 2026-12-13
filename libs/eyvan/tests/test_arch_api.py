# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Targeted regression, security, memory-bound, and cold-start tests for refactored API modules."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from eyvan.config import EyvanSettings, RepositoryBackend
from eyvan.records import CapacityClass, CellRecord, CellState, ResourceLimits
from eyvan.server.api._http import (
    extract_bearer_token,
    fast_json_response,
    finite_number,
    list_adapter,
    normalized_origin,
)
from eyvan.server.api.app import UNMATCHED_ROUTE_LABEL, TpuQuotaCache, create_app
from eyvan.server.api.dashboard_sessions import DashboardSessionStore
from eyvan.server.api.inference_proxy import InferenceRouterRuntime
from eyvan.server.api.tracking_proxy import sanitize_json_value


def test_cold_import_app_defers_heavy_subsystems() -> None:
    """Importing ``eyvan.server.api.app`` must not pull pygments, httpx, uvicorn, sqlalchemy, or knowledge."""
    code = (
        "import json, sys\n"
        "import eyvan.server.api.app\n"
        "blocked = ['pygments', 'httpx', 'uvicorn', 'sqlalchemy', 'eyvan.config', 'eyvan.assistant_knowledge']\n"
        "print(json.dumps({m: (m in sys.modules) for m in blocked}))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    loaded = json.loads(proc.stdout.strip())
    assert loaded == {k: False for k in loaded}, f"unexpected eager imports: {loaded}"


def test_http_primitives_edge_cases() -> None:
    assert normalized_origin("https://example.com:443/path?x=1") == "https://example.com"
    assert normalized_origin("http://192.0.2.10:80/api") == "http://192.0.2.10"
    assert normalized_origin("https://[2001:db8::1]:8443/ui", strict=True) == "https://[2001:db8::1]:8443"
    assert normalized_origin("ftp://example.com") is None
    assert normalized_origin("https://example.com/path?query=1", strict=True) is None
    assert normalized_origin("https://example.com/\x00bad", strict=True) is None

    req = SimpleNamespace(headers={"authorization": "Bearer  tok-123  "})
    assert extract_bearer_token(req) == "tok-123"  # type: ignore[arg-type]
    assert extract_bearer_token(SimpleNamespace(headers={"authorization": "Basic abc"})) is None  # type: ignore[arg-type]
    assert extract_bearer_token(SimpleNamespace(headers={"authorization": "Bearer   "})) is None  # type: ignore[arg-type]

    assert finite_number(42) == 42.0
    assert finite_number(3.5) == 3.5
    assert finite_number(True) is None
    assert finite_number(float("nan")) is None
    assert finite_number(float("inf")) is None
    assert finite_number(2**10000) is None
    assert finite_number("123") is None


def test_fast_json_response_matches_pydantic_output() -> None:
    cell = CellRecord(
        id="cell-1",
        provider="local",
        region="us-central1",
        capacity=ResourceLimits(cpu=4, memory_gib=16),
        allocatable=ResourceLimits(cpu=4, memory_gib=16),
        state=CellState.READY,
    )
    single = fast_json_response(cell)
    assert json.loads(single.body) == cell.model_dump(mode="json", by_alias=True)

    many = fast_json_response([cell], adapter=list_adapter(CellRecord))
    assert json.loads(many.body) == [cell.model_dump(mode="json", by_alias=True)]


def test_control_plane_middleware_v1_rewrite_version_gate_csp_and_bounded_metrics() -> None:
    app = create_app(
        settings=EyvanSettings(repository_backend=RepositoryBackend.MEMORY, min_client_version="2.0.0"),
    )
    with TestClient(app) as client:
        # Healthz bypasses min_client_version; /v1/health rewrites to /api/v1/health and enforces version.
        assert client.get("/healthz").status_code == 200
        stale = client.get("/v1/health", headers={"X-Eyvan-Client-Version": "1.0.0"})
        assert stale.status_code == 426
        assert stale.json()["code"] == "client_too_old"

        ok = client.get("/v1/health", headers={"X-Eyvan-Client-Version": "2.1.0"})
        assert ok.status_code == 200
        assert ok.json()["status"] == "ok"
        assert "content-security-policy" not in ok.headers

        # Docs HTML receives Swagger CSP, not dashboard CSP.
        docs = client.get("/docs")
        assert docs.status_code == 200
        assert "cdn.jsdelivr.net" in docs.headers["content-security-policy"]
        assert docs.headers["x-frame-options"] == "DENY"

        # Unknown paths map to UNMATCHED_ROUTE_LABEL so Prometheus label cardinality stays bounded.
        for idx in range(25):
            assert client.get(f"/no-such-route-{idx}").status_code == 404
        metrics_text = client.get("/metrics").text
        assert f'operation="{UNMATCHED_ROUTE_LABEL}"' in metrics_text
        assert "/no-such-route-0" not in metrics_text


def test_dashboard_session_store_bounds_and_expires_cleanly() -> None:
    store = DashboardSessionStore(session_ttl_s=60, transaction_ttl_s=60)
    tok = store.create_session(access_token="access-a", id_token="id-a", expires_in=60)
    assert store.resolve(tok) is not None
    # Simulate expiry and verify resolve() prunes the dead entry immediately.
    store._sessions[tok].expires_at = time.monotonic() - 1.0
    assert store.resolve(tok) is None
    assert tok not in store._sessions

    # Fill to capacity and assert bounded rejection (503) instead of unbounded growth.
    for i in range(store._MAX_ENTRIES):
        store.create_session(access_token=f"a-{i}", id_token=None, expires_in=60)
    with pytest.raises(HTTPException) as exc_info:
        store.create_session(access_token="overflow", id_token=None, expires_in=60)
    assert exc_info.value.status_code == 503
    assert len(store._sessions) == store._MAX_ENTRIES


def test_sanitize_json_value_copy_on_write_and_non_mutation() -> None:
    clean = {"a": 1, "b": [2.5, "ok", True, None], "c": {"nested": 0.0}}
    assert sanitize_json_value(clean) is clean

    dirty = {"ok": 1.5, "nan": float("nan"), "nested": [{"inf": math.inf, "ninf": -math.inf}, (1, float("nan"))]}
    sanitized = sanitize_json_value(dirty)
    assert sanitized is not dirty
    assert sanitized == {"ok": 1.5, "nan": None, "nested": [{"inf": None, "ninf": None}, [1, None]]}
    # Original object must remain untouched.
    assert math.isnan(dirty["nan"])
    assert math.isinf(dirty["nested"][0]["inf"])


@pytest.mark.asyncio
async def test_inference_router_runtime_bounds_and_clears_state_on_invalidation_and_close() -> None:
    rt = InferenceRouterRuntime(
        service=SimpleNamespace(),  # type: ignore[arg-type]
        max_tracked_deployments=4,
        max_tracked_replicas=4,
        touch_debounce_s=0.0,
    )
    for idx in range(10):
        rt._record_ttft(f"rep-{idx}", 12.5 + idx)
    assert len(rt._router_ttft_ms) == 4
    assert list(rt._router_ttft_ms.keys()) == ["rep-6", "rep-7", "rep-8", "rep-9"]

    rt._deployment_replicas["dep-1"] = {"rep-6", "rep-7"}
    rt.invalidate_replica("dep-1", "rep-6")
    assert "rep-6" not in rt._router_ttft_ms
    assert "rep-6" not in rt._deployment_replicas["dep-1"]

    rt.invalidate_deployment("dep-1")
    assert "dep-1" not in rt._deployment_replicas
    assert "rep-7" not in rt._router_ttft_ms

    await rt.close()
    assert not rt._router_ttft_ms
    assert not rt._snapshot_cache
    assert not rt._opened_key_cache


def test_create_app_keeps_knowledge_catalog_and_heavy_assistants_lazy() -> None:
    """Building the FastAPI app must keep the EasyDeL JSON catalog and optional assistant/MCP engines unloaded."""
    code = (
        "import json, sys\n"
        "from eyvan.server.api.app import create_app\n"
        "create_app()\n"
        "from eyvan.assistant_knowledge import is_catalog_loaded\n"
        "print(json.dumps({\n"
        "    'catalog_loaded': is_catalog_loaded(),\n"
        "    'claude_code': 'eyvan.server.api.assistant_claude_code' in sys.modules,\n"
        "    'mcp_bridge': 'eyvan.server.api.mcp_api_bridge' in sys.modules,\n"
        "}))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    state = json.loads(proc.stdout.strip())
    assert state == {"catalog_loaded": False, "claude_code": False, "mcp_bridge": False}


@pytest.mark.asyncio
async def test_tpu_quota_cache_bounds_entries_and_prunes_inflight() -> None:
    cache = TpuQuotaCache(ttl_s=60.0, deadline_s=5.0)
    cache._MAX_ENTRIES = 4
    disc = SimpleNamespace(discover=lambda **_kw: ())
    for idx in range(10):
        reading = await cache.read(
            discovery=disc,  # type: ignore[arg-type]
            project=f"proj-{idx}",
            zones=("us-central1-a",),
            capacity_class=CapacityClass.SPOT,
        )
        assert reading.failure is None
    assert len(cache._readings) == 4
    assert not cache._inflight


def test_workload_endpoints_route_adapts_service_id() -> None:
    """``GET /api/v1/workloads/{workload_id}/endpoints`` must forward ``workload_id`` to ``service_endpoints``."""
    settings = EyvanSettings(
        repository_backend=RepositoryBackend.MEMORY, dev_auth_enabled=False, bootstrap_token="test-admin"
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        headers = {"Authorization": "Bearer test-admin", "Idempotency-Key": "ep-1"}
        created = client.post(
            "/api/v1/workloads",
            headers=headers,
            json={
                "org_id": "acme",
                "project_id": "ml",
                "spec": {"name": "svc-ep", "execution": {"kind": "command", "command": "true"}},
            },
        )
        assert created.status_code == 201, created.text
        wl_id = created.json()["id"]
        resp = client.get(f"/api/v1/workloads/{wl_id}/endpoints", headers=headers)
        assert resp.status_code == 200, resp.text
        assert resp.json() == []
        missing = client.get("/api/v1/workloads/wl_does_not_exist/endpoints", headers=headers)
        assert missing.status_code == 404


@pytest.mark.asyncio
async def test_session_cookie_csrf_fails_closed_on_malformed_public_url_and_duplicate_origin() -> None:
    """Cookie writes must fail closed when ``public_url`` is malformed or duplicate ``Origin`` headers are sent."""
    from starlette.requests import Request

    from eyvan.records import Principal
    from eyvan.server.api.auth import SESSION_COOKIE, RequestAuthenticator

    class _FakeVerifier:
        async def verify(self, token: str) -> Principal:
            return Principal(subject=f"sub:{token}")

    sessions = DashboardSessionStore(session_ttl_s=60, transaction_ttl_s=60)
    tok = sessions.create_session(access_token="ok-access", id_token=None, expires_in=60)

    def _req(headers: list[tuple[bytes, bytes]], method: str = "POST") -> Request:
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "https",
            "path": "/api/v1/workloads",
            "raw_path": b"/api/v1/workloads",
            "query_string": b"",
            "headers": [(b"cookie", f"{SESSION_COOKIE}={tok}".encode()), *headers],
            "server": ("dash.example.com", 443),
            "client": ("192.0.2.10", 12345),
        }
        return Request(scope)

    # 1. Malformed public_url + missing Origin must refuse with 403 (never fail open).
    bad_settings = EyvanSettings(public_url="not-a-valid-origin", dev_auth_enabled=False)
    bad_auth = RequestAuthenticator(bad_settings, verifier=_FakeVerifier(), dashboard_sessions=sessions)  # type: ignore[arg-type]
    with pytest.raises(HTTPException) as malformed_exc:
        await bad_auth.authenticate(_req([]))
    assert malformed_exc.value.status_code == 403

    # 2. Duplicate Origin headers (even matching) must refuse with 403.
    good_settings = EyvanSettings(public_url="https://dash.example.com", dev_auth_enabled=False)
    good_auth = RequestAuthenticator(good_settings, verifier=_FakeVerifier(), dashboard_sessions=sessions)  # type: ignore[arg-type]
    with pytest.raises(HTTPException) as dup_exc:
        await good_auth.authenticate(
            _req([(b"origin", b"https://dash.example.com"), (b"origin", b"https://dash.example.com")])
        )
    assert dup_exc.value.status_code == 403

    with pytest.raises(HTTPException) as mixed_exc:
        await good_auth.authenticate(
            _req([(b"origin", b"https://dash.example.com"), (b"origin", b"https://evil.example.com")])
        )
    assert mixed_exc.value.status_code == 403

    # 3. Single matching Origin succeeds and verifies the session access token.
    principal = await good_auth.authenticate(_req([(b"origin", b"https://dash.example.com")]))
    assert principal.subject == "sub:ok-access"
