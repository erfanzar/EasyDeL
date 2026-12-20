# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reservation transport fences, independent of scheduler and persistence."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from test_local_grant_api import team as team
from test_mcp_server import ADMIN, ORIGIN, PASSWORD, _call, _client, _rpc
from test_mcp_server import _isolated_home as _isolated_home

from eyvan.server.api.mcp_api_bridge import denial_reason
from eyvan.server.api.mcp_routes import TOOLS, McpScope, McpToolError

PATH = "/api/v1/team/reservations"
CANCEL = f"{PATH}/book_1/cancel"
HEADERS = {"Origin": ORIGIN, "Idempotency-Key": "review-1"}
SCOPE = {"org_id": "acme", "project_id": "r"}
SPEC = {
    "workload_id": "job",
    "expected_generation": 1,
    "pool_id": "west/spot",
    "cell_ids": ["c1", "c2"],
    "starts_at": "2031-01-01T10:00:00Z",
    "ends_at": "2031-01-01T11:00:00Z",
    "deadline": "2031-01-01T10:10:00Z",
    "grace_seconds": 600,
    "reason": "private justification",
}
REVIEW = {**SCOPE, "confirm": True, "expected_subject": "admin"}
CREATE = {**REVIEW, **SPEC, "expected_template_fingerprint": "template"}
WRITES = ((PATH, CREATE, "create_reservation"), (CANCEL, {**REVIEW, "expected_revision": 1}, "cancel_reservation"))


@pytest.fixture
def api(team, monkeypatch):
    http, _, _ = team
    service = http.app.state.service
    for name in ("preview_reservation", "queue_calendar", "create_reservation", "cancel_reservation"):
        result = {"items": [{"id": "book_1", "reason": SPEC["reason"]}]}
        if name in {"create_reservation", "cancel_reservation"}:
            result["replayed"] = True
        monkeypatch.setattr(service, name, AsyncMock(return_value=result), raising=False)
    return *team, service


def test_rest_reservation_contract(api):
    http, alice, admin, service = api
    result = http.get(PATH, params=SCOPE, headers=alice)
    assert result.json() == {"items": [{"id": "book_1"}]}
    assert service.queue_calendar.await_args.kwargs == {**SCOPE, "offset": 0, "limit": 25}
    result = http.post(f"{PATH}/preview", json={**SCOPE, **SPEC}, headers=admin)
    assert result.is_success and SPEC["reason"] not in result.text
    fields = service.preview_reservation.await_args.kwargs
    assert fields["starts_at"] == datetime(2031, 1, 1, 10, tzinfo=UTC)
    assert fields["cell_ids"] == ("c1", "c2") and fields["reason"] == SPEC["reason"]
    assert fields["cold_start_seconds"] == 0 and fields["best_effort"] is False
    for path, body, name in WRITES:
        result = http.post(path, json=body, headers=HEADERS)
        assert result.json() == {"items": [{"id": "book_1"}], "replayed": True}
        call = getattr(service, name).await_args
        assert call.args[0].subject == "admin"
        expected = (
            {**fields, "expected_template_fingerprint": "template"}
            if path == PATH
            else {**SCOPE, "reservation_id": "book_1", "expected_revision": 1}
        )
        assert call.kwargs == {
            **expected,
            "expected_subject": "admin",
            "credential_grants": (),
            "idempotency_key": "review-1",
        }


def test_no_unreviewed_or_noninteractive_writes(api):
    http, alice, admin, service = api
    for path, body, _ in WRITES:
        for auth in (admin, alice, ADMIN):
            assert http.post(path, json=body, headers={**HEADERS, **auth}).status_code == 401
        for origin in ({}, {"Origin": "https://elsewhere.invalid"}):
            assert http.post(path, json=body, headers={**origin, "Idempotency-Key": "k"}).status_code == 403
        assert http.post(path, json=body, headers={"Origin": ORIGIN}).status_code == 422
        assert http.post(path, json=body, headers={**HEADERS, "Idempotency-Key": " "}).status_code == 400
        assert http.post(path, json={**body, "expected_subject": "alice"}, headers=HEADERS).status_code == 403
        fence = "expected_template_fingerprint" if path == PATH else "expected_revision"
        for key in ("confirm", "expected_subject", fence):
            assert http.post(path, json={k: v for k, v in body.items() if k != key}, headers=HEADERS).status_code == 422
        for value in (False, 1, "true", None):
            assert http.post(path, json={**body, "confirm": value}, headers=HEADERS).status_code == 422
        assert http.post(path, json={**body, "credential_grants": []}, headers=HEADERS).status_code == 422
    http.cookies.clear()
    assert http.post("/api/v1/team/login", json={"email": "alice@example.com", "password": PASSWORD}).is_success
    for path, body, _ in WRITES:
        assert http.post(path, json={**body, "expected_subject": "alice"}, headers=HEADERS).status_code == 403
    service.create_reservation.assert_not_awaited()
    service.cancel_reservation.assert_not_awaited()


def test_strict_reservation_inputs(api):
    http, _, admin, service = api
    for patch in (
        {"starts_at": 0},
        {"deadline": "2031-01-01T10:05:00"},
        {"ends_at": "2031-01-01T11:00:00+01:00"},
        {"grace_seconds": True},
        {"best_effort": 1},
        {"expected_generation": "1"},
        {"cell_ids": [" "]},
        {"cell_ids": ["c", "c"]},
        {"owner": "admin"},
        {"reason": " "},
        {"cold_start_seconds": -1},
    ):
        preview = {**SCOPE, **SPEC, **patch}
        response = http.post(f"{PATH}/preview", json=preview, headers=admin)
        assert response.status_code == 422 and SPEC["reason"] not in response.text
        assert http.post(PATH, json={**CREATE, **patch}, headers=HEADERS).status_code == 422
        failed, doc = _call(http, "preview_reservation", preview, headers=admin)
        assert failed and doc["status"] == 400 and SPEC["reason"] not in str(doc)
    for value in (True, 0, "1"):
        assert http.post(CANCEL, json={**REVIEW, "expected_revision": value}, headers=HEADERS).status_code == 422
    for patch in ({"offset": -1}, {"offset": 10**12}, {"limit": 0}, {"limit": 101}, {"project_id": ""}):
        assert http.get(PATH, params={**SCOPE, **patch}, headers=admin).status_code == 422
        assert _call(http, "queue_calendar", {**SCOPE, **patch}, headers=admin)[1]["status"] == 400
    assert _call(http, "queue_calendar", {**SCOPE, "limit": True}, headers=admin)[1]["status"] == 400
    for name in ("preview_reservation", "queue_calendar", "create_reservation", "cancel_reservation"):
        getattr(service, name).assert_not_awaited()


def test_scoped_read_only_tools_and_no_bridge(api):
    http, alice, admin, service = api
    http.cookies.clear()
    tools = _rpc(http, "tools/list", {}, headers=admin).json()["result"]["tools"]
    names = {t["name"] for t in tools if "reserv" in t["name"] or t["name"] == "queue_calendar"}
    assert names == {"preview_reservation", "queue_calendar"}
    for name, args in (("preview_reservation", SPEC), ("queue_calendar", {"offset": 5, "limit": 10})):
        assert TOOLS[name].scoped and TOOLS[name].annotations["readOnlyHint"]
        failed, doc = _call(http, name, args, headers=alice)
        assert not failed and doc == {"items": [{"id": "book_1"}]}
        assert SCOPE.items() <= getattr(service, name).await_args.kwargs.items()
        assert _call(http, name, {**args, "confirm": True}, headers=admin)[1]["status"] == 400
    assert service.queue_calendar.await_args.kwargs == {**SCOPE, "offset": 5, "limit": 10}
    for method, template in (
        ("GET", PATH),
        ("POST", PATH),
        ("POST", f"{PATH}/preview"),
        ("POST", f"{PATH}/{{reservation_id}}/cancel"),
    ):
        assert denial_reason(template, method)
        args = {"path": template.replace("{reservation_id}", "book_1")}
        if method == "POST":
            args.update(method=method, body=CREATE)
        failed, doc = _call(http, "eyvan_api_get" if method == "GET" else "eyvan_api_call", args, headers=admin)
        assert failed and doc["status"] == 403 and SPEC["reason"] not in str(doc)
    service.create_reservation.assert_not_awaited()
    service.cancel_reservation.assert_not_awaited()


@pytest.mark.anyio
async def test_handlers_require_scope_and_reject_spoofing():
    for name, args in (("preview_reservation", SPEC), ("queue_calendar", {})):
        handler = TOOLS[name].handler
        with pytest.raises(McpToolError):
            await handler(None, None, McpScope(None, None), args)
        with pytest.raises((McpToolError, ValueError)):
            await handler(None, None, McpScope("acme", "r"), {**args, "org_id": "elsewhere"})


def test_team_mode_required():
    http = _client(team_mode=False)
    assert http.get(PATH, params=SCOPE, headers=ADMIN).status_code == 404
    assert http.post(f"{PATH}/preview", json={**SCOPE, **SPEC}, headers=ADMIN).status_code == 404
    for path, body, _ in WRITES:
        assert http.post(path, json=body, headers=HEADERS).status_code == 404
