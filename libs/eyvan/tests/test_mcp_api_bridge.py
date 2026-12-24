# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Generic MCP API tools: the plane's own routes, dispatched in process, as the caller.

Proves: a viewer token gets the route's own 403 where a submitter succeeds;
another tenant is refused; every denylisted route, the MCP endpoint itself and
unknown/uncatalogued paths are refused before dispatch; the forwarded request
carries no cookies, Origin or fetch metadata, keeps the original client
address and cannot be mistaken for the plane's own dashboard; the listing is
filtered and bounded; annotations describe what each tool does.
"""

from __future__ import annotations

import asyncio
import json
import typing as tp
from dataclasses import replace

import pytest
from fastapi import Depends, FastAPI, Header, Request, Response
from starlette.testclient import TestClient

from eyvan.config import EyvanSettings
from eyvan.records import Principal
from eyvan.server.api import mcp_api_bridge, mcp_routes
from eyvan.server.api.app import create_app
from eyvan.server.api.auth import authenticated_principal

ORIGIN = "http://127.0.0.1:8080"
ADMIN = {"X-Eyvan-User": "root", "X-Eyvan-Roles": "fleet_admin"}
PASSWORD = "correct horse battery"  # pragma: allowlist secret
ACCEPT = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
HELLO = {"name": "hello", "execution": {"kind": "command", "command": "echo hi"}}


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))


def _client(**settings: tp.Any) -> TestClient:
    settings.setdefault("dev_auth_enabled", True)
    configured = EyvanSettings(team_mode=True, artifact_token_key="k" * 32, **settings)
    return TestClient(create_app(settings=configured), base_url=ORIGIN)


def _bearer(
    http: TestClient,
    subject: str,
    *,
    project: str = "r",
    role: str = "project_operator",
    admin: dict[str, str] = ADMIN,
) -> dict[str, str]:
    created = http.post(
        "/api/v1/team/invites",
        json={
            "email": f"{subject}@example.com",
            "subject": subject,
            "role": role,
            "org_id": "acme",
            "project_id": project,
        },
        headers=admin,
    )
    assert created.status_code == 201, created.text
    accepted = http.post("/api/v1/team/invites/accept", json={"token": created.json()["token"], "password": PASSWORD})
    assert accepted.status_code == 200, accepted.text
    http.cookies.clear()
    login = http.post(
        "/api/v1/team/login", json={"email": f"{subject}@example.com", "password": PASSWORD, "token_name": "mcp"}
    )
    assert login.status_code == 200, login.text
    return {"Authorization": f"Bearer {login.json()['token']}"}


def _call(http: TestClient, name: str, arguments: dict[str, tp.Any], *, headers: dict[str, str]) -> tuple[bool, tp.Any]:
    response = http.post(
        "/api/v1/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}},
        headers={**ACCEPT, "MCP-Protocol-Version": "2025-06-18", **headers},
    )
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    return result["isError"], json.loads(result["content"][0]["text"])


def _submit(http: TestClient, headers: dict[str, str], **extra: tp.Any) -> tuple[bool, tp.Any]:
    return _call(
        http,
        "eyvan_api_call",
        {"method": "POST", "path": "/api/v1/workloads", "body": {"org_id": "acme", "project_id": "r", "spec": HELLO}}
        | extra,
        headers=headers,
    )


def test_a_viewer_gets_the_routes_own_403_where_a_submitter_succeeds() -> None:
    http = _client()
    viewer = _bearer(http, "vera", role="project_viewer")
    submitter = _bearer(http, "sam", role="project_submitter")

    failed, refused = _submit(http, viewer)
    assert failed and refused["status"] == 403, refused
    assert http.get("/api/v1/workloads", params={"org_id": "acme", "project_id": "r"}, headers=ADMIN).json() == []

    failed, created = _submit(http, submitter, idempotency_key="sub-1")
    assert not failed, created
    assert created["status"] == 201 and created["idempotency_key"] == "sub-1"
    assert created["replayed"] is False
    workload = created["body"]
    assert workload["created_by"] == "sam"
    stored = http.get(f"/api/v1/workloads/{workload['id']}", headers=ADMIN).json()
    assert stored["created_by"] == "sam" and (stored["org_id"], stored["project_id"]) == ("acme", "r")

    # The route's own idempotency: the same key replays, it does not duplicate.
    failed, again = _submit(http, submitter, idempotency_key="sub-1")
    assert not failed and again["replayed"] is True and again["body"]["id"] == workload["id"]
    # Without a key the bridge supplies a fresh one and reports it.
    failed, fresh = _submit(http, submitter)
    assert not failed and fresh["idempotency_key"].startswith("mcp-") and fresh["body"]["id"] != workload["id"]

    # The viewer may read what the REST API lets them read; org/project default to their scope.
    failed, listed = _call(http, "eyvan_api_get", {"path": "/api/v1/workloads"}, headers=viewer)
    assert not failed and listed["status"] == 200
    assert {item["id"] for item in listed["body"]} == {workload["id"], fresh["body"]["id"]}
    failed, cancel = _call(
        http, "eyvan_api_call", {"method": "POST", "path": f"/api/v1/workloads/{workload['id']}/cancel"}, headers=viewer
    )
    assert failed and cancel["status"] == 403
    assert http.get(f"/api/v1/workloads/{workload['id']}", headers=ADMIN).json()["state"] == "pending"

    # Validation failures come back with the route's status and detail.
    failed, invalid = _call(
        http,
        "eyvan_api_call",
        {"method": "POST", "path": "/api/v1/workloads", "body": {"org_id": "acme", "project_id": "r", "spec": {}}},
        headers=submitter,
    )
    assert failed and invalid["status"] == 422 and "spec" in invalid["error"]


def test_query_scope_never_combines_explicit_and_inherited_values() -> None:
    http = _client()
    alice = _bearer(http, "alice")
    for query in ({"org_id": "acme"}, {"project_id": "r"}, {"org_id": "acme", "project_id": None}):
        failed, error = _bridge(http, "GET", "/api/v1/workloads", alice, query=query)
        assert failed and error["status"] == 400
        assert "org_id" in error["error"] and "project_id" in error["error"]


def test_org_only_filters_do_not_inherit_a_project() -> None:
    app = FastAPI(dependencies=[Depends(authenticated_principal)])
    app.dependency_overrides[authenticated_principal] = lambda: None

    @app.get("/api/v1/orgs")
    async def organizations(request: Request, org_id: str) -> dict:
        return dict(request.query_params)

    @app.get("/api/v1/usage")
    async def usage(request: Request, org_id: str, project_id: str | None = None) -> dict:
        return dict(request.query_params)

    request = Request({"type": "http", "app": app, "headers": []})
    explicit = {"org_id": "explicit"}
    defaults = {"org_id": "default-org", "project_id": "default-project"}
    for path, query, expected in (
        ("/api/v1/orgs", explicit, explicit),
        ("/api/v1/usage", explicit, explicit),
        # Null and empty-list values are omitted, so both defaults still apply.
        ("/api/v1/usage", {"org_id": None, "project_id": []}, defaults),
    ):
        result = asyncio.run(
            mcp_api_bridge.dispatch(
                request,
                method="GET",
                path=path,
                dev_auth=False,
                query=query,
                default_scope=("default-org", "default-project"),
            )
        )
        assert result["body"] == expected


def test_another_tenant_is_refused_by_the_route() -> None:
    http = _client()
    alice = _bearer(http, "alice")
    bob = _bearer(http, "bob", project="other")
    failed, created = _submit(http, alice)
    assert not failed
    workload_id = created["body"]["id"]

    failed, read = _call(http, "eyvan_api_get", {"path": f"/api/v1/workloads/{workload_id}"}, headers=bob)
    assert failed and read["status"] == 403
    failed, listing = _call(
        http, "eyvan_api_get", {"path": "/api/v1/workloads", "query": {"org_id": "acme", "project_id": "r"}}, headers=bob
    )
    assert failed and listing["status"] == 403
    failed, cancel = _call(
        http, "eyvan_api_call", {"method": "POST", "path": f"/api/v1/workloads/{workload_id}/cancel"}, headers=bob
    )
    assert failed and cancel["status"] == 403
    failed, own = _call(http, "eyvan_api_get", {"path": "/api/v1/workloads"}, headers=bob)
    assert not failed and own["body"] == []  # bob's default scope is acme/other
    assert http.get(f"/api/v1/workloads/{workload_id}", headers=ADMIN).json()["state"] == "pending"


DENIED: tp.Final = (
    ("POST", "/api/v1/mcp"),
    ("POST", "/api/v1/team/login"),
    ("POST", "/api/v1/team/logout"),
    ("POST", "/api/v1/team/invites/accept"),
    ("POST", "/api/v1/team/invites/preview"),
    ("GET", "/api/v1/team/status"),
    ("GET", "/api/v1/team/tokens"),
    ("POST", "/api/v1/team/tokens"),
    ("DELETE", "/api/v1/team/tokens/tok_0123456789abcdef"),  # pragma: allowlist secret
    ("GET", "/api/v1/dashboard/auth/login"),
    ("POST", "/api/v1/dashboard/auth/logout"),
    ("GET", "/api/v1/dashboard/config"),
    ("POST", "/api/v1/assistant/oauth/openrouter/start"),
    ("GET", "/api/v1/assistant/oauth/openrouter/callback/state"),
    ("POST", "/api/v1/assistant/claude-code/login"),
    ("GET", "/api/v1/events/stream"),
    ("GET", "/api/v1/workloads/wl_x/logs/stream"),
    ("POST", "/api/v1/assistant/chat/stream"),
    ("GET", "/api/v1/workloads/wl_x/logs"),
    ("GET", "/api/v1/artifacts/results/res_x"),
    ("PUT", "/api/v1/artifacts/callables/abc"),
    ("PUT", "/api/v1/artifacts/workspaces/abc"),
    ("GET", "/api/v1/tracking/runs/run-1/blobs/abc"),
    ("GET", "/api/v1/collaboration/feed"),
    ("GET", "/api/v1/evaluations"),
    ("GET", "/api/v1/evaluations/wl_x"),
    ("GET", "/api/v1/workflows/wf_x"),
    ("GET", "/api/v1/workflows/wf_x/launches"),
    ("PUT", "/api/v1/artifacts/results/res_x/content"),
    ("GET", "/api/v1/artifacts/callables/abc/content"),
    ("GET", "/api/v1/artifacts/workspaces/abc/content"),
    ("GET", "/api/v1/secrets/content"),
    ("POST", "/api/v1/workloads/wl_x/progress-reports"),
    ("PUT", "/api/v1/workloads/wl_x/endpoint"),
    ("POST", "/api/v1/workloads/wl_x/children"),
    ("GET", "/api/v1/attachments"),
    ("POST", "/api/v1/attachments"),
    ("POST", "/api/v1/attachments/plan"),
    ("GET", "/api/v1/attachments/discovered"),
    ("PUT", "/api/v1/attachments/discovery-accounts"),
    ("GET", "/api/v1/attachments/att_x"),
    ("POST", "/api/v1/query"),
    ("POST", "/api/v1/secrets/rotate"),
    ("PUT", "/api/v1/team/users/alice/rules"),
    ("PUT", "/api/v1/federation/peers/peer-1"),
    ("POST", "/api/v1/federation/budget-grants"),
    ("POST", "/api/v1/federation/quota-grants"),
    ("GET", "/metrics"),
    ("GET", "/healthz"),
    ("GET", "/readyz"),
)


def _bridge(http: TestClient, method: str, path: str, headers: dict[str, str], **extra: tp.Any) -> tuple[bool, tp.Any]:
    if method == "GET":
        return _call(http, "eyvan_api_get", {"path": path, **extra}, headers=headers)
    return _call(http, "eyvan_api_call", {"method": method, "path": path, **extra}, headers=headers)


@pytest.mark.parametrize("method,path", DENIED)
def test_every_denylisted_route_is_refused_before_dispatch(method: str, path: str) -> None:
    http = _client()
    alice = _bearer(http, "alice")
    tokens_before = http.get("/api/v1/team/tokens", headers=alice).json()["tokens"]
    extra = {} if method == "GET" else {"body": {"name": "x"}}
    failed, refused = _bridge(http, method, path, alice, **extra)
    assert failed and refused["status"] == 403, refused
    assert "refused" in refused["error"]
    assert http.get("/api/v1/team/tokens", headers=alice).json()["tokens"] == tokens_before


def test_a_fleet_admin_token_cannot_create_accounts_or_grant_authority_through_the_bridge() -> None:
    http = _client()
    # A real team fleet admin with a personal bearer token.
    root = _bearer(http, "boss", role="fleet_admin")
    users_before = http.get("/api/v1/team/users", headers=ADMIN).json()
    invites_before = http.get("/api/v1/team/invites", headers=ADMIN).json()

    failed, invite = _call(
        http,
        "eyvan_api_call",
        {
            "method": "POST",
            "path": "/api/v1/team/invites",
            "body": {"email": "mallory@example.com", "subject": "mallory", "role": "fleet_admin"},
        },
        headers=root,
    )
    assert failed and invite["status"] == 403 and "account creation" in invite["error"], invite
    assert http.get("/api/v1/team/invites", headers=ADMIN).json() == invites_before
    assert http.get("/api/v1/team/users", headers=ADMIN).json() == users_before

    # Listing invites stays available (the denial is per method).
    failed, listed = _call(http, "eyvan_api_get", {"path": "/api/v1/team/invites"}, headers=root)
    assert not failed and listed["status"] == 200

    denied = (
        ("POST", "/api/v1/grants", {"subject": "mallory", "grant": {"role": "fleet_admin"}}),
        ("PUT", "/api/v1/team/users/boss/tier", {"tier": "admin"}),
        ("POST", "/api/v1/team/users/boss/enable", None),
    )
    for method, path, body in denied:
        arguments: dict[str, tp.Any] = {"method": method, "path": path}
        if body is not None:
            arguments["body"] = body
        failed, refused = _call(http, "eyvan_api_call", arguments, headers=root)
        assert failed and refused["status"] == 403 and "refused" in refused["error"], (path, refused)
    assert all(grant["subject"] != "mallory" for grant in http.get("/api/v1/grants", headers=ADMIN).json())

    failed, catalogue = _call(http, "eyvan_api_operations", {"search": "/api/v1/team/invites"}, headers=root)
    assert not failed
    listed_ops = {(item["method"], item["path"]) for item in catalogue["operations"]}
    assert ("GET", "/api/v1/team/invites") in listed_ops and ("POST", "/api/v1/team/invites") not in listed_ops


def test_no_result_echoes_the_callers_token() -> None:
    http = _client()
    alice = _bearer(http, "alice")
    raw = alice["Authorization"].removeprefix("Bearer ")
    _install_echo_route(http)
    # The echo route returns the Authorization header it received; the result must not carry it.
    response = http.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "eyvan_api_get", "arguments": {"path": "/api/v1/zz-test-echo"}},
        },
        headers={**ACCEPT, **alice},
    )
    assert response.status_code == 200
    assert raw not in response.text and raw[:20] not in response.text
    echoed = json.loads(response.json()["result"]["content"][0]["text"])
    assert echoed["body"]["subject"] == "alice"
    assert "redacted" in echoed["body"]["headers"]["authorization"]

    # Error paths too: arguments echoed back in an error never carry the token.
    for arguments in ({"path": f"/api/v1/{raw}"}, {"path": "/api/v1/workloads", "query": {raw[:60]: 1}}):
        reply = http.post(
            "/api/v1/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "eyvan_api_get", "arguments": arguments},
            },
            headers={**ACCEPT, **alice},
        )
        assert reply.status_code == 200 and raw not in reply.text and raw[:20] not in reply.text

    assert mcp_routes.redact_secrets("x Bearer abcdefghij y", ["Bearer abcdefghij"]) == "x <redacted> y"
    assert "eyv_" + "z" * 43 not in mcp_routes.redact_secrets("t=eyv_" + "z" * 43)


def test_bridge_never_returns_launch_material_or_unfiltered_log_pages() -> None:
    http = _client()
    alice = _bearer(http, "alice")
    spec = {"name": "trial", "execution": {"kind": "command", "command": "echo private-command"}}
    body = {"org_id": "acme", "project_id": "r", "spec": spec}
    failed, created = _bridge(http, "POST", "/api/v1/workloads", alice, body=body)
    assert not failed, created
    wid = created["body"]["id"]
    for path in ("/api/v1/workloads", f"/api/v1/workloads/{wid}"):
        reply = http.post(
            "/api/v1/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "eyvan_api_get", "arguments": {"path": path}},
            },
            headers={**ACCEPT, "MCP-Protocol-Version": "2025-06-18", **alice},
        )
        result = reply.json()["result"]
        assert not result["isError"] and wid in json.dumps(result["structuredContent"])
        assert "private-command" not in reply.text and "private-command" not in json.dumps(created)
    failed, error = _bridge(http, "GET", f"/api/v1/workloads/{wid}/log-page", alice)
    assert failed and error["status"] == 403


def test_explanation_requires_a_matching_selected_project_even_as_admin() -> None:
    http = _client()
    failed, created = _submit(http, ADMIN)
    assert not failed, created
    args = {"workload_id": created["body"]["id"], "org_id": "acme", "project_id": "r"}
    failed, result = _call(http, "explain_workload", args, headers=ADMIN)
    assert not failed, result
    failed, result = _call(http, "explain_workload", args | {"project_id": "elsewhere"}, headers=ADMIN)
    assert failed and result["status"] == 404


def test_nested_signed_locations_are_redacted_independently_of_field_name() -> None:
    for value in ("https://media.example.test/file?sig=private-marker", "https://bob:private-marker@host.example.test"):
        doc = {"unexpected": [{"detail": "failed: " + value}], "ref": "gs://example/checkpoint"}
        text = mcp_routes.bounded_text(doc)
        assert "private-marker" not in text and "gs://example/checkpoint" in text


def test_listing_children_is_bridged_while_submitting_one_is_not() -> None:
    http = _client()
    alice = _bearer(http, "alice")
    failed, created = _submit(http, alice)
    assert not failed, created
    workload_id = created["body"]["id"]
    failed, children = _bridge(http, "GET", f"/api/v1/workloads/{workload_id}/children", alice)
    assert not failed and children["status"] == 200 and children["body"] == [], children
    failed, refused = _bridge(http, "POST", f"/api/v1/workloads/{workload_id}/children", alice, body={"spec": HELLO})
    assert failed and refused["status"] == 403 and "refused" in refused["error"]


def test_a_failed_write_returns_the_key_sent_without_promising_a_replay() -> None:
    http = _client()
    alice = _bearer(http, "alice")
    failed, invalid = _call(
        http,
        "eyvan_api_call",
        {"method": "POST", "path": "/api/v1/workloads", "body": {"org_id": "acme", "project_id": "r", "spec": {}}},
        headers=alice,
    )
    assert failed and invalid["status"] == 422
    assert invalid["idempotency_key"].startswith("mcp-") and "safe" not in invalid["error"]
    failed, chosen = _call(
        http,
        "eyvan_api_call",
        {
            "method": "POST",
            "path": "/api/v1/workloads/wl_missing/cancel",
            "idempotency_key": "agent-key-1",
        },
        headers=alice,
    )
    assert failed and chosen["status"] in {403, 404} and chosen["idempotency_key"] == "agent-key-1"


def test_a_write_that_times_out_keeps_running_and_reports_its_key(monkeypatch) -> None:
    http = _client()
    app = http.app
    finished: list[str] = []

    async def slow(
        principal: tp.Annotated[Principal, Depends(authenticated_principal)],
        idempotency_key: tp.Annotated[str, Header(alias="Idempotency-Key")],
    ) -> dict:
        await asyncio.sleep(0.3)
        finished.append(idempotency_key)
        return {"ok": True}

    app.add_api_route("/api/v1/zz-test-slow", slow, methods=["POST"], tags=["test"])  # type: ignore[attr-defined]
    app.router.routes.insert(0, app.router.routes.pop())  # type: ignore[attr-defined]
    monkeypatch.setattr(mcp_api_bridge, "DISPATCH_TIMEOUT_S", 0.05)
    scope = {
        "type": "http",
        "app": app,
        "method": "POST",
        "path": "/api/v1/mcp",
        "headers": [(b"x-eyvan-user", b"root"), (b"x-eyvan-roles", b"fleet_admin")],
        "client": ("203.0.113.9", 4242),
    }

    async def run() -> mcp_api_bridge.ApiBridgeError:
        with pytest.raises(mcp_api_bridge.ApiBridgeError) as caught:
            await mcp_api_bridge.dispatch(Request(scope), method="POST", path="/api/v1/zz-test-slow", dev_auth=True)
        await asyncio.sleep(0.6)  # the route was not cancelled: it finishes on its own
        return caught.value

    error = asyncio.run(run())
    assert error.status == 504
    assert error.idempotency_key is not None and error.idempotency_key.startswith("mcp-")
    assert "unknown" in error.message and "safe" not in error.message
    assert "eyvan_api_get" in error.message and "same" in error.message
    assert finished == [error.idempotency_key]


@pytest.mark.parametrize("keyed", [True, False])
@pytest.mark.parametrize(
    "content,media,status,expected",
    [
        (b"not json", "text/plain", 201, 415),
        (b"{broken", "application/json", 200, 502),
        (b"NaN", "application/json", 200, 502),
        (b"", "application/json", 200, 502),
        (b"x" * 100, "application/json", 201, 413),
        (b'{"detail":"private"}', "application/json", 500, 500),
    ],
)
def test_uncertain_writes_keep_only_the_sent_key_and_explain_reconciliation(
    monkeypatch, keyed, content, media, status, expected
) -> None:
    app = FastAPI()
    app.dependency_overrides[authenticated_principal] = lambda: None
    received = []

    async def write(request: Request) -> Response:
        received.append(request.headers.get("Idempotency-Key"))
        headers = {"Idempotent-Replay": "true"} if keyed and status == 201 else {}
        return Response(content, status_code=status, media_type=media, headers=headers)

    async def with_key(idempotency_key: tp.Annotated[str, Header(alias="Idempotency-Key")]) -> None:
        pass

    deps = [Depends(authenticated_principal)]
    if keyed:
        deps.append(Depends(with_key))
    app.add_api_route("/api/v1/change", write, methods=["POST"], dependencies=deps)
    monkeypatch.setattr(mcp_api_bridge, "MAX_RESPONSE_BYTES", 64)
    request = Request({"type": "http", "app": app, "headers": []})
    with pytest.raises(mcp_api_bridge.ApiBridgeError) as raised:
        asyncio.run(
            mcp_api_bridge.dispatch(
                request, method="POST", path="/api/v1/change", dev_auth=False, idempotency_key="chosen-1"
            )
        )
    err = raised.value
    assert received == [err.idempotency_key] == (["chosen-1"] if keyed else [None])
    assert err.status == expected and err.kind == "WriteOutcomeUnknown"
    assert err.replayed is (True if keyed and status == 201 else None)
    assert "unknown" in err.message and "eyvan_api_get" in err.message
    assert "safe" not in err.message and "private" not in err.message
    assert ("same" in err.message) if keyed else ("do not retry" in err.message.lower())


def test_unkeyed_timeout_ignores_unsent_key_and_never_advises_retry(monkeypatch) -> None:
    app = FastAPI(dependencies=[Depends(authenticated_principal)])
    app.dependency_overrides[authenticated_principal] = lambda: None

    @app.post("/api/v1/change")
    async def write() -> None:
        await asyncio.sleep(1)

    monkeypatch.setattr(mcp_api_bridge, "DISPATCH_TIMEOUT_S", 0.01)
    request = Request({"type": "http", "app": app, "headers": []})
    with pytest.raises(mcp_api_bridge.ApiBridgeError) as raised:
        asyncio.run(
            mcp_api_bridge.dispatch(request, method="POST", path="/api/v1/change", dev_auth=False, idempotency_key="x")
        )
    error = raised.value
    assert error.status == 504 and error.idempotency_key is None
    assert "do not retry" in error.message and "eyvan_api_get" in error.message and "safe" not in error.message


def test_write_replay_from_body_and_no_content_header() -> None:
    app = FastAPI(dependencies=[Depends(authenticated_principal)])
    app.dependency_overrides[authenticated_principal] = lambda: None

    @app.post("/api/v1/reclaim")
    async def reclaim(idempotency_key: tp.Annotated[str, Header(alias="Idempotency-Key")]) -> dict:
        return {"replayed": True, "received": idempotency_key}

    @app.delete("/api/v1/reclaim")
    async def delete(idempotency_key: tp.Annotated[str, Header(alias="Idempotency-Key")]) -> Response:
        return Response(status_code=204, headers={"Idempotent-Replay": "true"})

    request = Request({"type": "http", "app": app, "headers": []})
    result = asyncio.run(mcp_api_bridge.dispatch(request, method="POST", path="/api/v1/reclaim", dev_auth=False))
    assert result["replayed"] is True and result["idempotency_key"] == result["body"]["received"]
    result = asyncio.run(mcp_api_bridge.dispatch(request, method="DELETE", path="/api/v1/reclaim", dev_auth=False))
    assert result["replayed"] is True and result["body"] is None


def test_the_denylist_and_catalogue_agree_with_the_app() -> None:
    app = _client().app
    catalogued = mcp_api_bridge.catalogue(app).operations
    assert len(catalogued) > 100  # the user-facing API, not a hand-picked handful
    assert all(mcp_api_bridge.denial_reason(item.path) is None for item in catalogued)
    assert all(item.path.startswith("/api/v1/") for item in catalogued)
    templates = {getattr(route, "path", None) for route in app.router.routes}
    # Every denylisted template is a real route (a renamed route must not silently drop out of the list).
    missing = [path for path in mcp_api_bridge.DENIED_PATHS if path not in templates]
    assert missing == [], missing
    routed = {
        (method, getattr(route, "path", None))
        for route in app.router.routes
        for method in (getattr(route, "methods", None) or ())
    }
    missing_ops = [key for key in mcp_api_bridge.DENIED_OPERATIONS if key not in routed]
    assert missing_ops == [], missing_ops
    for prefix, _reason in mcp_api_bridge.DENIED_PREFIXES:
        assert any(
            isinstance(path, str) and (path == prefix.rstrip("/") or path.startswith(prefix)) for path in templates
        ), prefix
    assert not any(item.path.startswith("/api/v1/attachments") for item in catalogued)
    assert all(mcp_api_bridge.denial_reason(item.path, item.method) is None for item in catalogued)
    assert ("POST", "/api/v1/workloads") in {(item.method, item.path) for item in catalogued}
    assert ("POST", "/api/v1/workloads/{workload_id}/cancel") in {(item.method, item.path) for item in catalogued}


def test_recursion_unknown_and_malformed_paths_are_refused() -> None:
    http = _client()
    alice = _bearer(http, "alice")
    frame = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    failed, recursion = _bridge(http, "POST", "/api/v1/mcp", alice, body=frame)
    assert failed and recursion["status"] == 403 and "recursion" in recursion["error"]
    failed, recursion_get = _bridge(http, "GET", "/api/v1/mcp", alice)
    assert failed and recursion_get["status"] == 403

    failed, unknown = _bridge(http, "GET", "/api/v1/not-a-route", alice)
    assert failed and unknown["status"] == 404
    failed, wrong_method = _bridge(http, "GET", "/api/v1/workloads/wl_x/cancel", alice)
    assert failed and wrong_method["status"] == 405
    for path in (
        "/api/v1/workloads/../team/tokens",
        "/api/v1/workloads?org_id=acme",
        "/api/v1/team/%74okens",
        "/api/v1/workloads/",
        "/api/v1//workloads",
        "api/v1/workloads",
    ):
        failed, malformed = _bridge(http, "GET", path, alice)
        assert failed and malformed["status"] in {400, 403}, (path, malformed)
    failed, method = _call(http, "eyvan_api_call", {"method": "GET", "path": "/api/v1/workloads"}, headers=alice)
    assert failed and method["status"] == 400
    failed, extra = _call(http, "eyvan_api_get", {"path": "/api/v1/workloads", "body": {}}, headers=alice)
    assert failed and "body" in extra["error"]


def _install_echo_route(http: TestClient) -> None:
    async def echo(request: Request, principal: tp.Annotated[Principal, Depends(authenticated_principal)]) -> dict:
        client = request.client
        return {
            "subject": principal.subject,
            "headers": {name.lower(): value for name, value in request.headers.items()},
            "cookies": dict(request.cookies),
            "client": None if client is None else [client.host, client.port],
        }

    app = http.app
    app.add_api_route("/api/v1/zz-test-echo", echo, methods=["GET"], tags=["test"])  # type: ignore[attr-defined]
    # Ahead of a mounted dashboard bundle, which would otherwise answer first.
    app.router.routes.insert(0, app.router.routes.pop())  # type: ignore[attr-defined]


def test_the_forwarded_request_carries_only_the_callers_credentials() -> None:
    http = _client()
    alice = _bearer(http, "alice")
    _install_echo_route(http)
    noisy = {
        **alice,
        "Cookie": "eyvan_team_session=eyv_" + "c" * 43 + "; other=1",
        "Origin": ORIGIN,
        "Sec-Fetch-Site": "same-origin",
        "Sec-Fetch-Mode": "cors",
        "X-Forwarded-For": "127.0.0.1",
        "X-Eyvan-Artifact-Token": "capability",
    }
    failed, echoed = _bridge(http, "GET", "/api/v1/zz-test-echo", noisy)
    assert not failed, echoed
    body = echoed["body"]
    assert body["subject"] == "alice"
    assert body["cookies"] == {} and "cookie" not in body["headers"]
    for name in ("origin", "sec-fetch-site", "sec-fetch-mode", "x-forwarded-for", "x-eyvan-artifact-token"):
        assert name not in body["headers"], name
    # Forwarded (the route authenticated alice) but never echoed back to the agent.
    assert body["headers"]["authorization"] == "<redacted>"
    assert body["headers"]["host"] == "eyvan-mcp-bridge.invalid"  # never a loopback literal
    assert body["client"] == ["testclient", 50000]  # the original peer, not the transport's 127.0.0.1


def test_forwarded_headers_unit() -> None:
    scope = {
        "type": "http",
        "headers": [
            (b"authorization", b"Bearer t"),
            (b"cookie", b"a=b"),
            (b"origin", b"http://127.0.0.1:8080"),
            (b"x-eyvan-org", b"acme"),
            (b"x-eyvan-user", b"root"),
            (b"x-eyvan-roles", b"fleet_admin"),
            (b"x-eyvan-local-credential", b"secret"),
            (b"host", b"127.0.0.1:8080"),
        ],
    }
    request = Request(scope)
    assert mcp_api_bridge.forwarded_headers(request, dev_auth=False) == {
        "Authorization": "Bearer t",
        "X-Eyvan-Org": "acme",
    }
    assert mcp_api_bridge.forwarded_headers(request, dev_auth=True) == {
        "Authorization": "Bearer t",
        "X-Eyvan-Org": "acme",
        "X-Eyvan-User": "root",
        "X-Eyvan-Roles": "fleet_admin",
        "X-Eyvan-Local-Credential": "secret",
    }


def test_a_cookie_session_is_not_turned_into_a_forwarded_identity() -> None:
    origin = "https://plane.example.test"
    settings = EyvanSettings(team_mode=True, dev_auth_enabled=False, public_url=origin, bootstrap_token="b" * 40)
    http = TestClient(create_app(settings=settings), base_url=origin)
    bootstrap = {"Authorization": "Bearer " + "b" * 40}
    created = http.post(
        "/api/v1/team/invites",
        json={
            "email": "alice@example.com",
            "subject": "alice",
            "role": "project_operator",
            "org_id": "acme",
            "project_id": "r",
        },
        headers=bootstrap,
    )
    assert created.status_code == 201, created.text
    accepted = http.post("/api/v1/team/invites/accept", json={"token": created.json()["token"], "password": PASSWORD})
    assert accepted.status_code == 200 and http.cookies  # signed in by cookie only
    failed, refused = _call(http, "eyvan_api_get", {"path": "/api/v1/team/me"}, headers={"Origin": origin})
    assert failed and refused["status"] == 401 and "Bearer" in refused["error"]


def test_tools_are_listed_with_truthful_annotations() -> None:
    http = _client()
    alice = _bearer(http, "alice")
    listed = http.post(
        "/api/v1/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, headers={**ACCEPT, **alice}
    ).json()["result"]["tools"]
    by_name = {tool["name"]: tool for tool in listed}
    assert by_name["eyvan_api_operations"]["annotations"]["readOnlyHint"] is True
    assert by_name["eyvan_api_get"]["annotations"]["readOnlyHint"] is True
    assert by_name["eyvan_api_get"]["annotations"]["destructiveHint"] is False
    assert by_name["eyvan_api_call"]["annotations"]["readOnlyHint"] is False
    assert by_name["eyvan_api_call"]["annotations"]["destructiveHint"] is True
    assert by_name["eyvan_api_call"]["inputSchema"]["properties"]["method"]["enum"] == ["POST", "PUT", "PATCH", "DELETE"]
    assert by_name["eyvan_api_call"]["inputSchema"]["required"] == ["method", "path"]
    # The curated tools stay.
    for curated in ("submit_workload", "cancel_workload", "list_fleets", "get_run_metrics", "draft_easydel_launch"):
        assert curated in by_name


def test_the_operation_listing_is_filtered_and_bounded() -> None:
    http = _client()
    alice = _bearer(http, "alice")
    failed, everything = _call(http, "eyvan_api_operations", {}, headers=alice)
    assert not failed and everything["total"] > 100
    assert everything["shown"] == everything["total"]  # compact form fits whole
    assert all(isinstance(item, str) for item in everything["operations"])
    assert not any("/team/tokens" in item or item.endswith(" /api/v1/mcp") for item in everything["operations"])
    assert "workloads" in everything["areas"]

    failed, first = _call(http, "eyvan_api_operations", {"limit": 2}, headers=alice)
    assert not failed and first["operations"] == everything["operations"][:2]
    args = {"limit": 2, "cursor": first["next_cursor"]}
    failed, second = _call(http, "eyvan_api_operations", args, headers=alice)
    assert not failed and second["operations"] == everything["operations"][2:4]
    failed, error = _call(http, "eyvan_api_operations", {**args, "search": "cancel"}, headers=alice)
    assert failed and error["status"] == 400 and "cursor" in error["error"]

    failed, area = _call(http, "eyvan_api_operations", {"area": "governance"}, headers=alice)
    assert not failed and area["total"] > 0
    assert all(item["area"] == "governance" for item in area["operations"])

    failed, found = _call(http, "eyvan_api_operations", {"search": "cancel"}, headers=alice)
    assert not failed
    cancel = next(item for item in found["operations"] if item["path"] == "/api/v1/workloads/{workload_id}/cancel")
    assert cancel["method"] == "POST" and cancel["tool"] == "eyvan_api_call" and cancel["destructive"] is True
    assert {"name": "workload_id", "in": "path"}.items() <= cancel["parameters"][0].items()

    failed, submit = _call(
        http, "eyvan_api_operations", {"search": "/api/v1/workloads", "area": "workloads"}, headers=alice
    )
    assert not failed and all(item["area"] == "workloads" for item in submit["operations"])
    post = next(item for item in submit["operations"] if (item["method"], item["path"]) == ("POST", "/api/v1/workloads"))
    assert post["idempotency_key"] == "required" and "spec" in json.dumps(post["body_schema"])
    failed, tokens = _call(http, "eyvan_api_operations", {"search": "tokens"}, headers=alice)
    assert not failed and not any("/team/tokens" in item["path"] for item in tokens["operations"])

    # Every area listing fits a tool result without being cut.
    for name in everything["areas"]:
        text = mcp_routes.bounded_text(mcp_api_bridge.list_operations(http.app, area=name))
        assert "truncated" not in text and len(text) <= mcp_routes.MAX_RESULT_CHARS, name
    described = mcp_api_bridge.list_operations(http.app, search="/api/v1/workloads/{workload_id}/cancel")
    assert described["total"] == 1
    assert described["operations"][0]["path"] == "/api/v1/workloads/{workload_id}/cancel"
    assert isinstance(described["operations"][0], dict)  # a narrow match is described in full


def test_operations_pages_bind_filters_and_catalogue_without_losing_rows() -> None:
    app = _client().app
    expected = [op.compact() for op in mcp_api_bridge.catalogue(app).operations]
    page = mcp_api_bridge.list_operations(app, limit=7)
    first_cursor = page["next_cursor"]
    seen = []
    while True:
        assert page["total"] == len(expected) and 0 < page["shown"] == len(page["operations"]) <= 7
        seen.extend(page["operations"])
        if not (cursor := page.get("next_cursor")):
            break
        assert len(cursor) <= 128 and len(seen) < len(expected)
        page = mcp_api_bridge.list_operations(app, cursor=cursor, limit=7)
    assert seen == expected
    changed = first_cursor[:-1] + ("0" if first_cursor[-1] != "0" else "1")
    for bad in ["", "x" * 2000, True, 1, first_cursor + "z", changed]:
        with pytest.raises(mcp_api_bridge.ApiBridgeError, match="cursor") as raised:
            mcp_api_bridge.list_operations(app, cursor=bad)
        assert raised.value.status == 400
    for limit in [True, 1.2, "5", -1, 0, 1000000]:
        with pytest.raises(mcp_api_bridge.ApiBridgeError, match="limit"):
            mcp_api_bridge.list_operations(app, limit=limit)
    for filters in [{"search": "/api/v1/"}, {"area": "workloads"}]:
        with pytest.raises(mcp_api_bridge.ApiBridgeError, match="cursor"):
            mcp_api_bridge.list_operations(app, cursor=first_cursor, **filters)
    old = mcp_api_bridge.catalogue(app)
    app.state.mcp_api_catalogue = replace(old, operations=old.operations[1:])
    with pytest.raises(mcp_api_bridge.ApiBridgeError, match="stale"):
        mcp_api_bridge.list_operations(app, cursor=first_cursor)


def test_oversized_schemas_do_not_stall_paging_or_drop_operations() -> None:
    app = _client().app
    old = mcp_api_bridge.catalogue(app)
    huge = "x" * (mcp_api_bridge.LISTING_BUDGET_CHARS + 1)
    first = replace(old.operations[0], parameters=({"schema": huge},), body_schema={"default": huge})
    ops = (first, replace(old.operations[1], body_schema={"default": huge}), old.operations[2])
    app.state.mcp_api_catalogue = replace(old, operations=ops)
    cursor = None
    for op in ops:
        page = mcp_api_bridge.list_operations(app, limit=1, cursor=cursor)
        assert page["shown"] == 1 and len(json.dumps(page)) < mcp_routes.MAX_RESULT_CHARS
        [item] = page["operations"]
        assert (item["method"], item["path"]) == (op.method, op.path)
        cursor = page.get("next_cursor")
    assert cursor is None


def _detail_app() -> FastAPI:
    app = FastAPI(dependencies=[Depends(authenticated_principal)])

    @app.post("/api/v1/details/{item_id}", tags=["details"], description="Detailed operation.")
    def detail(item_id: str, body: dict, count: int = 1) -> dict:
        return body

    @app.get("/api/v1/details/{item_id}", tags=["details"])
    def read(item_id: str) -> dict:
        return {}

    @app.post("/api/v1/team/tokens")
    def denied() -> dict:
        return {}

    @app.get("/api/v1/hidden", include_in_schema=False)
    def hidden() -> dict:
        return {}

    return app


def test_detail_lookup_is_exact_catalogued_and_sectioned() -> None:
    app = _detail_app()
    path = "/api/v1/details/{item_id}"
    full = mcp_api_bridge.list_operations(app, method="pOsT", path=path)
    assert full["total"] == full["shown"] == 1 and full["next_cursor"] is None
    [item] = full["operations"]
    assert item["method"] == "POST" and item["body_required"] is True
    assert {p["name"] for p in item["parameters"]} == {"item_id", "count"}
    assert mcp_api_bridge.list_operations(app, method="POST", path=path, section="all") == full
    base = {"method", "path", "area", "tool", "read_only", "destructive"}
    for section, present, absent in (
        ("summary", {"summary", "description"}, {"parameters", "body_schema", "body_required"}),
        ("parameters", {"parameters"}, {"summary", "description", "body_schema", "body_required"}),
        ("body", {"body_schema", "body_required"}, {"summary", "description", "parameters"}),
    ):
        [part] = mcp_api_bridge.list_operations(app, method="post", path=path, section=section)["operations"]
        assert base | present <= part.keys() and not absent & part.keys()
    for unknown in (
        "/api/v1/details/123",
        path + "/",
        "/api/v1/DETAILS/{item_id}",
        "/api/v1/team/tokens",
        "/api/v1/hidden",
        "/does-not-exist",
    ):
        result = mcp_api_bridge.list_operations(app, path=unknown)
        assert result["operations"] == [] and result["total"] == 0
    assert mcp_api_bridge.list_operations(app, method="DELETE", path=path)["total"] == 0
    assert mcp_api_bridge.list_operations(app, path=path)["total"] == 2
    assert mcp_api_bridge.list_operations(app, method="GET")["total"] == 1
    assert mcp_api_bridge.list_operations(app, method="POST", path=path, area="other")["total"] == 0


@pytest.mark.parametrize(
    "field,bad",
    [
        ("method", ""),
        ("method", "GET POST"),
        ("method", "CONNECT"),
        ("method", " GET "),
        ("method", True),
        pytest.param("method", "x" * 20000, id="method-too-long"),
        ("section", ""),
        ("section", "ALL"),
        ("section", "unknown"),
        ("section", False),
        pytest.param("section", "x" * 20000, id="section-too-long"),
    ],
)
def test_detail_filters_reject_invalid_values_with_bounded_errors(field: str, bad: object) -> None:
    with pytest.raises(mcp_api_bridge.ApiBridgeError, match=field) as raised:
        mcp_api_bridge.list_operations(_detail_app(), **{field: bad})
    assert raised.value.status == 400 and len(raised.value.message) < 200


def test_detail_cursor_binds_new_filters_and_sections_without_gaps() -> None:
    app = _detail_app()
    old = mcp_api_bridge.catalogue(app)
    source = next(op for op in old.operations if op.method == "POST")
    ops = tuple(replace(source, path=f"/api/v1/details/{i:03d}") for i in range(32))
    app.state.mcp_api_catalogue = replace(old, operations=ops)
    page = mcp_api_bridge.list_operations(app, method="post", section="parameters", limit=1)
    first_cursor = page["next_cursor"]
    for filters in (
        {"method": "GET", "section": "parameters"},
        {"section": "parameters"},
        {"method": "POST", "section": "body"},
        {"method": "POST"},
        {"method": "POST", "section": "parameters", "path": ops[0].path},
    ):
        with pytest.raises(mcp_api_bridge.ApiBridgeError, match="cursor"):
            mcp_api_bridge.list_operations(app, cursor=first_cursor, **filters)
    seen = []
    while True:
        assert 0 < page["shown"] <= 7
        seen.extend(item["path"] for item in page["operations"])
        if not page["next_cursor"]:
            break
        page = mcp_api_bridge.list_operations(
            app,
            method="POST",
            section="parameters",
            cursor=page["next_cursor"],
            limit=7,
        )
    assert seen == [op.path for op in ops]


def test_schema_constraints_and_reference_siblings_are_preserved() -> None:
    schema = {"$ref": "#/components/schemas/Body", "maxProperties": 3}
    target = {
        "type": "object",
        "required": ["name"],
        "additionalProperties": False,
        "properties": {
            "name": {"type": "string", "minLength": 2, "maxLength": 12, "pattern": "^[a-z]+$", "enum": ["aa", "bb"]},
            "count": {"type": "integer", "minimum": 1, "maximum": 4},
        },
    }
    bounded = mcp_api_bridge._bounded_schema(schema, {"Body": target})
    assert bounded == {**target, "maxProperties": 3}


@pytest.mark.parametrize(
    "schema,comps",
    [
        ({"$ref": "#/components/schemas/Missing"}, {}),
        ({"$ref": "https://example.invalid/schema"}, {}),
        (
            {"$ref": "#/components/schemas/Loop"},
            {"Loop": {"properties": {"child": {"$ref": "#/components/schemas/Loop"}}}},
        ),
    ],
)
def test_partial_references_are_flagged_in_schema_and_document(schema: dict, comps: dict) -> None:
    app = _detail_app()
    old = mcp_api_bridge.catalogue(app)
    bounded = mcp_api_bridge._bounded_schema(schema, comps)
    assert bounded["x-eyvan-partial"] is True
    source = next(op for op in old.operations if op.method == "POST")
    app.state.mcp_api_catalogue = replace(old, operations=(replace(source, body_schema=bounded),))
    [item] = mcp_api_bridge.list_operations(app, section="body")["operations"]
    assert item["schema_partial"] is True


def test_oversized_body_preserves_required_names_and_flags_reduction() -> None:
    required = [f"field_{i}" for i in range(70)]
    target = {
        "type": "object",
        "required": required,
        "properties": {name: {"type": "string", "enum": ["x" * 5000]} for name in required},
    }
    bounded = mcp_api_bridge._bounded_schema({"$ref": "#/components/schemas/Big"}, {"Big": target})
    assert bounded["required"] == required and bounded["x-eyvan-partial"] is True
    assert mcp_api_bridge._jlen(bounded) <= mcp_api_bridge.MAX_SCHEMA_CHARS
    app = _detail_app()
    old = mcp_api_bridge.catalogue(app)
    source = next(op for op in old.operations if op.method == "POST")
    oversized = replace(source, body_schema=target)
    app.state.mcp_api_catalogue = replace(old, operations=(oversized,))
    [item] = mcp_api_bridge.list_operations(app, method="POST", path=source.path)["operations"]
    assert item["schema_partial"] is True
    assert item["body_schema"]["required"] == required
    assert mcp_api_bridge._jlen(item) <= mcp_api_bridge.LISTING_BUDGET_CHARS


def test_required_parameter_names_survive_listing_reduction() -> None:
    app = _detail_app()
    old = mcp_api_bridge.catalogue(app)
    source = next(op for op in old.operations if op.method == "POST")
    params = tuple(
        {"name": f"p_{i}", "in": "query", "required": True, "schema": {"type": "string", "enum": ["x" * 15000]}}
        for i in range(40)
    )
    app.state.mcp_api_catalogue = replace(old, operations=(replace(source, parameters=params),))
    [item] = mcp_api_bridge.list_operations(app, section="parameters")["operations"]
    assert item["schema_partial"] is True
    assert [p["name"] for p in item["parameters"] if p["required"]] == [p["name"] for p in params]
    assert mcp_api_bridge._jlen(item) <= mcp_api_bridge.LISTING_BUDGET_CHARS


def test_schema_reduction_removes_annotations_before_validation_constraints() -> None:
    schema = {
        "type": "object",
        "description": "x" * 10000,
        "required": ["name"],
        "additionalProperties": False,
        "properties": {"name": {"type": "string", "minLength": 2, "pattern": "^[a-z]+$"}},
    }
    bounded = mcp_api_bridge._bounded_schema(schema, {})
    assert bounded == {k: v for k, v in schema.items() if k != "description"} | {"x-eyvan-partial": True}


def test_reference_sibling_conflicts_are_conjunctive_and_literal_constraints_unchanged() -> None:
    literal = {"title": "keep", "$ref": "#/components/schemas/NotAReference"}
    schema = {"$ref": "#/components/schemas/Scalar", "minimum": 5, "enum": [literal]}
    bounded = mcp_api_bridge._bounded_schema(schema, {"Scalar": {"type": "integer", "minimum": 1}})
    assert bounded == {"allOf": [{"type": "integer", "minimum": 1}, {"minimum": 5, "enum": [literal]}]}


def test_schema_depth_limit_marks_partial_and_retains_nested_required_names() -> None:
    comps = {
        f"Level{i}": {
            "type": "object",
            "required": [f"child{i}"],
            "properties": {f"child{i}": {"$ref": f"#/components/schemas/Level{i + 1}"}},
        }
        for i in range(10)
    }
    bounded = mcp_api_bridge._bounded_schema({"$ref": "#/components/schemas/Level0"}, comps)
    assert bounded["x-eyvan-partial"] is True
    assert bounded["required"] == ["child0"]
    assert bounded["properties"]["child0"]["required"] == ["child1"]


def test_omitted_body_and_unrepresentable_required_names_are_explicit() -> None:
    app = _detail_app()
    old = mcp_api_bridge.catalogue(app)
    source = next(op for op in old.operations if op.method == "POST")
    body = {"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}}}
    doc = replace(source, body_schema=body).document(with_body=False)
    assert doc["schema_partial"] is True and doc["body_schema"]["required"] == ["name"]
    huge = replace(source, body_schema={"type": "object", "required": ["name" * 4000]})
    app.state.mcp_api_catalogue = replace(old, operations=(huge,))
    with pytest.raises(mcp_api_bridge.ApiBridgeError) as raised:
        mcp_api_bridge.list_operations(app, section="body")
    assert raised.value.status == 413 and len(raised.value.message) < 200
    assert mcp_api_bridge.list_operations(app, section="summary")["shown"] == 1


def test_non_json_body_is_not_silently_reported_as_absent() -> None:
    app = _detail_app()
    schema = app.openapi()
    schema["paths"]["/api/v1/details/{item_id}"]["post"]["requestBody"] = {
        "required": True,
        "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
    }
    [item] = mcp_api_bridge.list_operations(
        app,
        method="POST",
        path="/api/v1/details/{item_id}",
        section="body",
    )["operations"]
    assert item["body_required"] is True and item["schema_partial"] is True
    assert item["body_schema"]["x-eyvan-partial"] is True


def test_detail_pages_split_on_budget_without_omitting_bodies_or_rows() -> None:
    app = _detail_app()
    old = mcp_api_bridge.catalogue(app)
    source = next(op for op in old.operations if op.method == "POST")
    body = {"type": "string", "enum": ["x" * 2400]}
    ops = tuple(replace(source, path=f"/api/v1/details/{i:03d}", body_schema=body) for i in range(32))
    app.state.mcp_api_catalogue = replace(old, operations=ops)
    seen = []
    cursor = None
    while True:
        page = mcp_api_bridge.list_operations(app, method="POST", section="all", limit=200, cursor=cursor)
        assert 0 < page["shown"] < 10
        assert mcp_api_bridge._jlen(page["operations"]) <= mcp_api_bridge.LISTING_BUDGET_CHARS
        for item in page["operations"]:
            assert item["body_schema"] == body and "schema_partial" not in item
            seen.append(item["path"])
        cursor = page["next_cursor"]
        if cursor is None:
            break
        assert len(seen) < len(ops)
    assert seen == [op.path for op in ops]


def test_parameter_reference_partial_flag_is_scoped_to_the_requested_section() -> None:
    app = _detail_app()
    schema = app.openapi()
    schema["paths"]["/api/v1/details/{item_id}"]["post"]["parameters"][0]["schema"] = {
        "$ref": "#/components/schemas/Missing",
    }
    [item] = mcp_api_bridge.list_operations(app, method="POST", section="parameters")["operations"]
    assert item["schema_partial"] is True
    assert item["parameters"][0]["schema"]["x-eyvan-partial"] is True
    [summary] = mcp_api_bridge.list_operations(app, method="POST", section="summary")["operations"]
    assert "schema_partial" not in summary


def test_detail_lookup_never_exposes_unauthenticated_routes() -> None:
    app = FastAPI()

    @app.get("/api/v1/public", summary="Private catalogue metadata")
    def public() -> dict:
        return {}

    result = mcp_api_bridge.list_operations(app, method="GET", path="/api/v1/public", section="all")
    assert result["operations"] == [] and "Private catalogue metadata" not in json.dumps(result)


def test_referenced_path_items_preserve_discovery_and_dispatch() -> None:
    app = _detail_app()
    schema = app.openapi()
    path = "/api/v1/details/{item_id}"
    target = schema["paths"][path]
    target["parameters"] = [{"name": "scope", "in": "query", "required": True, "schema": {"type": "string"}}]
    schema["components"]["pathItems"] = {"Alias": {"$ref": "#/components/pathItems/Details"}, "Details": target}
    schema["paths"][path] = {"$ref": "#/components/pathItems/Alias"}
    [item] = mcp_api_bridge.list_operations(app, method="POST", section="parameters")["operations"]
    assert {p["name"] for p in item["parameters"] if p["required"]} == {"item_id", "scope"}
    assert "schema_partial" not in item
    op = mcp_api_bridge.resolve(app, "POST", "/api/v1/details/example")
    assert op.query_names == {"count", "scope"} and op.path == path
    assert mcp_api_bridge.resolve(app, "GET", "/api/v1/details/example").query_names == {"scope"}


@pytest.mark.parametrize("reference", ["#/components/pathItems/Loop", "https://example.invalid/pathItems/Details"])
def test_unresolved_path_items_cannot_supply_dispatch_parameters(reference: str) -> None:
    app = _detail_app()
    schema = app.openapi()
    schema["components"]["pathItems"] = {"Loop": {"$ref": "#/components/pathItems/Loop"}}
    schema["paths"]["/api/v1/details/{item_id}"] = {
        "$ref": reference,
        "post": {"parameters": [{"name": "unresolved", "in": "query"}]},
    }
    assert mcp_api_bridge.list_operations(app, method="POST")["operations"] == []
    with pytest.raises(mcp_api_bridge.ApiBridgeError, match="not available"):
        mcp_api_bridge.resolve(app, "POST", "/api/v1/details/example")


def test_inherited_parameters_resolve_local_references_and_operation_overrides() -> None:
    app = _detail_app()
    schema = app.openapi()
    path = schema["paths"]["/api/v1/details/{item_id}"]
    schema["components"]["parameters"] = {
        "Scope/~": {"name": "scope", "in": "query", "required": True, "schema": {"type": "string"}},
        "Alias": {"$ref": "#/components/parameters/Scope~1~0"},
        "Key": {"name": "Idempotency-Key", "in": "header", "required": True, "schema": {"type": "string"}},
        "Count": {"name": "count", "in": "query", "required": False, "schema": {"type": "integer"}},
    }
    path["post"]["parameters"] = [
        p for p in path["post"]["parameters"] if (p["in"], p["name"]) != ("query", "count")
    ] + [{"$ref": "#/components/parameters/Count"}]
    path["parameters"] = [
        {"$ref": "#/components/parameters/Alias"},
        {"name": "count", "in": "query", "required": True, "schema": {"type": "integer", "minimum": 5}},
        {"name": "item_id", "in": "query", "required": True, "schema": {"type": "string"}},
        {"$ref": "#/components/parameters/Key"},
    ]
    [item] = mcp_api_bridge.list_operations(app, method="POST", section="parameters")["operations"]
    params = {(p["in"], p["name"]): p for p in item["parameters"]}
    assert params[("query", "scope")]["required"] is True
    assert params[("query", "item_id")]["required"] is True
    assert params[("path", "item_id")]["required"] is True
    assert params[("query", "count")]["required"] is False
    assert "minimum" not in params[("query", "count")]["schema"]
    assert len(params) == len(item["parameters"]) == 4
    assert item["idempotency_key"] == "required" and "schema_partial" not in item
    op = next(op for op in mcp_api_bridge.catalogue(app).operations if op.method == "POST")
    assert op.query_names == {"count", "scope", "item_id"}


@pytest.mark.parametrize("inherited", [False, True])
@pytest.mark.parametrize(
    "reference",
    [
        "#/components/parameters/Missing",
        "#/components/parameters/Loop",
        "#/components/parameters/Deep0",
        "#/components/parameters/Bad~2Escape",
        "#/components/schemas/NotAParameter",
        "https://example.invalid/parameters/Scope",
    ],
)
def test_unresolved_parameter_objects_are_explicit_and_never_allowlisted(reference: str, inherited: bool) -> None:
    app = _detail_app()
    schema = app.openapi()
    schema["components"]["parameters"] = {
        "Loop": {"$ref": "#/components/parameters/Loop"},
        **{f"Deep{i}": {"$ref": f"#/components/parameters/Deep{i + 1}"} for i in range(40)},
        "Bad~2Escape": {"name": "unsafe", "in": "query", "schema": {}},
    }
    schema["components"]["schemas"]["NotAParameter"] = {"name": "unsafe", "in": "query", "schema": {}}
    path = schema["paths"]["/api/v1/details/{item_id}"]
    owner = path if inherited else path["post"]
    owner.setdefault("parameters", []).append({"$ref": reference, "name": "unsafe", "in": "query", "required": True})
    [item] = mcp_api_bridge.list_operations(app, method="POST", section="parameters")["operations"]
    assert item["schema_partial"] is True
    assert "unsafe" not in {p["name"] for p in item.get("parameters", [])}
    op = next(op for op in mcp_api_bridge.catalogue(app).operations if op.method == "POST")
    assert op.query_names == {"count"}
    [summary] = mcp_api_bridge.list_operations(app, method="POST", section="summary")["operations"]
    assert "schema_partial" not in summary


def test_document_only_sensitive_headers_and_cookies_never_enter_bridge_allowlists() -> None:
    app = _detail_app()
    schema = app.openapi()
    schema["components"]["parameters"] = {
        "Secret": {"name": "Authorization", "in": "header", "required": True, "schema": {"type": "string"}},
    }
    schema["paths"]["/api/v1/details/{item_id}"]["parameters"] = [
        {"$ref": "#/components/parameters/Secret"},
        {"name": "session", "in": "cookie", "required": True, "schema": {"type": "string"}},
    ]
    [item] = mcp_api_bridge.list_operations(app, method="POST", section="parameters")["operations"]
    assert item["schema_partial"] is True
    assert {p["name"] for p in item["parameters"]} == {"item_id", "count"}
    op = next(op for op in mcp_api_bridge.catalogue(app).operations if op.method == "POST")
    assert op.query_names == {"count"} and op.idempotency is None


@pytest.mark.parametrize("resolved", [False, True])
@pytest.mark.parametrize(
    "reference",
    ["#/components/requestBodies/Body", "#/components/requestBodies/Missing", "https://example.invalid/body"],
)
def test_request_body_object_references_are_resolved_or_flagged(resolved: bool, reference: str) -> None:
    app = _detail_app()
    schema = app.openapi()
    schema["components"]["requestBodies"] = {
        "Body": {
            "required": True,
            "content": {"application/json": {"schema": {"type": "object", "required": ["name"]}}},
        }
        if resolved
        else {"$ref": "#/components/requestBodies/Body"},
    }
    schema["paths"]["/api/v1/details/{item_id}"]["post"]["requestBody"] = {
        "$ref": reference,
    }
    [item] = mcp_api_bridge.list_operations(app, method="POST", section="body")["operations"]
    if resolved and reference == "#/components/requestBodies/Body":
        assert item["body_required"] is True and item["body_schema"]["required"] == ["name"]
        assert "schema_partial" not in item
    else:
        assert item["schema_partial"] is True and item["body_schema"]["x-eyvan-partial"] is True


def test_operations_cursor_is_bound_to_caller_context() -> None:
    app = _detail_app()
    context = ("alice", "acme", "project", "policy-1")
    first = mcp_api_bridge.list_operations(app, limit=1, cursor_context=context)
    cursor = first["next_cursor"]
    assert cursor is not None
    next_page = mcp_api_bridge.list_operations(app, limit=2, cursor=cursor, cursor_context=context)
    assert next_page["shown"] == 1 and next_page["next_cursor"] is None
    for changed in ((), ("bob", *context[1:]), (*context[:-1], "policy-2"), tuple(reversed(context))):
        with pytest.raises(mcp_api_bridge.ApiBridgeError, match="cursor") as raised:
            mcp_api_bridge.list_operations(app, cursor=cursor, cursor_context=changed)
        assert raised.value.kind == "InvalidCursor"
