# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Priority review, scoped mutation and receipt recovery over the two user transports."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest
from test_mcp_server import ADMIN, DEV_ALICE, HELLO, _call, _client, _rpc

from eyvan.records import utcnow
from eyvan.server.api import mcp_api_bridge as bridge

PREVIEW = "preview_priority_change"
WRITE = "reprioritize_workload"
CHANGE = {"band": "batch", "intra_band_priority": 1, "reason": "private-priority-rationale"}
REVIEWED = CHANGE | {"expected_generation": 1, "expected_revision": 0, "confirm": True}
KEY = "priority-review-42"
MANAGER = DEV_ALICE | {"X-Eyvan-Roles": "project_admin"}
HEADERS = MANAGER | {"Idempotency-Key": KEY}
PATH = "/api/v1/workloads/{workload_id}/priority"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return _client()


@pytest.fixture
def target(client):
    spec = HELLO | {
        "execution": {"kind": "command", "command": "echo private-command"},
        "estimated_duration_seconds": 60,
    }
    failed, receipt = _call(client, "submit_workload", {"spec": spec}, headers=DEV_ALICE)
    assert not failed, receipt
    return {"workload_id": receipt["workload"]["id"]}


def test_scoped_tools_listed_and_bridge_cannot_replace_review(client):
    tools = {t["name"]: t for t in _rpc(client, "tools/list", headers=ADMIN).json()["result"]["tools"]}
    assert tools[PREVIEW]["annotations"]["readOnlyHint"]
    assert not tools[WRITE]["annotations"]["readOnlyHint"]
    assert tools[WRITE]["annotations"]["idempotentHint"]
    schema = tools[WRITE]["inputSchema"]
    assert set(schema["required"]) == {*REVIEWED, "idempotency_key", "workload_id"}
    assert {"org_id", "project_id", "expires_at"} <= schema["properties"].keys()
    operations = {(op.method, op.path) for op in bridge.catalogue(client.app).operations}
    for path, tool in ((PATH, WRITE), (PATH + "/preview", PREVIEW)):
        assert ("POST", path) not in operations
        with pytest.raises(bridge.ApiBridgeError, match=tool) as denied:
            bridge.resolve(client.app, "POST", path.format(workload_id="w"))
        assert denied.value.status == 403


def test_preview_preserves_user_bands_and_server_policy(client, target):
    expiry = (utcnow() + timedelta(minutes=5)).isoformat().replace("+00:00", "Z")
    scoped_admin = ADMIN | {"X-Eyvan-Org": "acme", "X-Eyvan-Project": "r"}
    for band in ("batch", "interactive", "production", "debug", "short"):
        proposal = target | CHANGE | {"band": band, "expires_at": expiry, "intra_band_priority": 1000}
        failed, preview = _call(client, PREVIEW, proposal, headers=scoped_admin)
        assert not failed, preview
        assert preview["proposed"] == {"band": band, "intra_band_priority": 1000}
        assert preview["revision"] == 0
    failed, error = _call(client, PREVIEW, target | CHANGE | {"band": "production"}, headers=MANAGER)
    assert failed and error["status"] == 403
    production = target | REVIEWED | {"band": "production", "idempotency_key": KEY}
    failed, error = _call(client, WRITE, production, headers=MANAGER)
    assert failed and error["status"] == 403
    for band in ("interactive", "production"):
        failed, error = _call(client, WRITE, production | {"band": band}, headers=scoped_admin)
        assert failed and error["status"] == 400, error
    production["expires_at"] = expiry
    failed, error = _call(client, WRITE, production, headers=MANAGER)
    assert failed and error["status"] == 403
    failed, receipt = _call(client, WRITE, production, headers=scoped_admin)
    assert not failed and receipt["band"] == "production" and receipt["replayed"] is False, receipt


def test_preview_and_confirmed_receipt_across_transports(client, target):
    path = PATH.format(**target)
    expiry = (utcnow() + timedelta(minutes=10)).isoformat()
    proposal = CHANGE | {"expires_at": expiry}
    failed, preview = _call(client, PREVIEW, target | proposal, headers=MANAGER)
    assert not failed, preview
    assert (preview["generation"], preview["revision"]) == (1, 0)
    assert preview["proposed"] == {"band": "batch", "intra_band_priority": 1}
    assert preview["current"] != preview["proposed"] and preview["expires_at"]
    assert client.post(path + "/preview", headers=MANAGER, json=proposal).json() == preview
    body = REVIEWED | proposal
    response = client.post(path, headers=HEADERS, json=body)
    assert response.status_code == 200, response.text
    receipt = response.json()
    assert receipt["status"] == "applied" and not receipt["replayed"] and receipt["revision"] == 1
    assert receipt["expires_at"] == preview["expires_at"]
    args = target | body | {"idempotency_key": KEY}
    assert _call(client, WRITE, args, headers=MANAGER) == (False, receipt | {"replayed": True})
    replay = client.post(path, headers=HEADERS, json=body)
    assert replay.headers["Idempotent-Replay"] == "true" and replay.json() == receipt | {"replayed": True}
    assert client.post(path, headers=HEADERS | {"Idempotency-Key": "stale"}, json=body).status_code == 409
    for document in (preview, receipt):
        assert "private-" not in json.dumps(document)
        assert not {"workload", "spec", "reason", "idempotency_key"}.intersection(document)


def test_selected_scope_even_for_admin_and_rest_authorization(client, target):
    other = ADMIN | {"X-Eyvan-Org": "acme", "X-Eyvan-Project": "other"}
    for name, body in ((PREVIEW, CHANGE), (WRITE, REVIEWED | {"idempotency_key": KEY})):
        failed, detail = _call(client, name, target | body, headers=other)
        assert failed and detail["status"] in {403, 404}, detail
    path = PATH.format(**target)
    assert client.post(path, json=REVIEWED, headers={"Idempotency-Key": KEY}).status_code == 401
    assert client.post(path, json=REVIEWED, headers=HEADERS | {"X-Eyvan-Roles": "project_viewer"}).status_code == 403
    assert client.post(path, json=REVIEWED, headers=HEADERS | {"X-Eyvan-Project": "other"}).status_code in {403, 404}
    assert client.post(path + "/preview", json=CHANGE, headers=DEV_ALICE).status_code == 403
    assert client.post(path + "/preview", json=CHANGE, headers=MANAGER).json()["revision"] == 0


def test_confirmation_key_fences_and_strict_inputs(client):
    path = PATH.format(workload_id="w")
    args = {"workload_id": "w", "idempotency_key": KEY, **REVIEWED}
    for field in args:
        failed, detail = _call(client, WRITE, {k: v for k, v in args.items() if k != field}, headers=DEV_ALICE)
        assert failed and detail["status"] == 400, (field, detail)
    assert client.post(path, json=REVIEWED, headers=DEV_ALICE).status_code == 422
    for bad in (
        {"confirm": 1},
        {"confirm": "true"},
        {"confirm": False},
        {"expected_generation": True},
        {"expected_generation": 0},
        {"expected_revision": False},
        {"expected_revision": -1},
        {"band": "urgent"},
        {"intra_band_priority": True},
        {"intra_band_priority": "1"},
        {"intra_band_priority": -1},
        {"intra_band_priority": 1001},
        {"reason": " "},
        {"reason": "x" * 513},
        {"expires_at": "2031-02-01T10:00:00"},
        {"expires_at": 1999999999},
        {"expires_at": "1999999999"},
    ):
        failed, detail = _call(client, WRITE, args | bad, headers=DEV_ALICE)
        assert failed and detail["status"] == 400, (bad, detail)
        response = client.post(path, json=REVIEWED | bad, headers=HEADERS)
        assert response.status_code == 422, (bad, response.text)
        assert "private-" not in response.text
    for key in (" ", "token=private-value"):
        failed, detail = _call(client, WRITE, args | {"idempotency_key": key}, headers=DEV_ALICE)
        assert failed and detail["status"] == 400 and "private-" not in json.dumps(detail)


def test_lost_reply_is_ambiguous_and_recoverable(client, target, monkeypatch):
    service = client.app.state.service
    original = service.reprioritize_workload

    async def lost_reply(*args, **kwargs):
        await original(*args, **kwargs)
        raise TimeoutError("private-detail")

    args = target | REVIEWED | {"idempotency_key": KEY}
    with monkeypatch.context() as patch:
        patch.setattr(service, "reprioritize_workload", lost_reply)
        failed, detail = _call(client, WRITE, args, headers=MANAGER)
    assert failed and detail["type"] == "WriteOutcomeUnknown" and detail["idempotency_key"] == KEY
    assert "private-" not in json.dumps(detail)
    failed, receipt = _call(client, WRITE, args, headers=MANAGER)
    assert not failed and receipt["replayed"] and receipt["revision"] == 1, receipt
