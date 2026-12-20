# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""A human decides on one deployment snapshot. MCP can only deliver that decision."""

import asyncio
import json
from datetime import timedelta

import pytest
from test_mcp_deployments import BROWSER, DEPLOYMENTS, REVIEWER, _approve, _create, _supply
from test_mcp_deployments import serving as serving
from test_mcp_server import _call, _rpc

from eyvan import records as rec
from eyvan.server.service._control_plane import shared

APPROVE = "/api/v1/inference/lifecycle-approvals"


@pytest.fixture
def active(serving):
    http, token, spec = serving
    result = _create(http, token, _approve(http, spec))
    return http, token, result["deployment_id"]


def _change(active, action, **kwargs):
    http, token, did = active
    dep = http.get(f"{DEPLOYMENTS}/{did}", headers=token).json()["deployment"]
    return {
        "deployment_id": did,
        "action": action,
        "revision": dep["revision"],
        "updated_at": dep["updated_at"],
        **kwargs,
    }


def _decision(active, action, **kwargs):
    http, token, _ = active
    change = _change(active, action, **kwargs)
    body = REVIEWER | change
    assert http.post(APPROVE, headers=token | BROWSER, json=body).status_code == 401
    failed, result = _call(http, "eyvan_api_call", {"method": "POST", "path": APPROVE, "body": body}, headers=token)
    assert failed and result["status"] == 403
    response = http.post(APPROVE, headers=BROWSER, json=body)
    assert response.status_code == 201, response.text
    assert response.headers["cache-control"] == "no-store"
    return {"change": change, "approval_id": response.json()["approval_id"], "idempotency_key": f"safe-{action}"}


def _apply(active, args, expected=None):
    http, token, _ = active
    response = _rpc(
        http,
        "tools/call",
        {"name": "apply_deployment_change", "arguments": args},
        headers={**token, "MCP-Protocol-Version": "2025-06-18"},
    ).json()["result"]
    data = json.loads(response["content"][0]["text"])
    assert data == response["structuredContent"]
    assert not any(word in json.dumps(response) for word in ("api_key", "never-echo", "secret_mounts"))
    assert response["isError"] is (expected is not None), data
    if expected:
        assert data["status"] == expected, data
    return data


def test_approved_scale_exact_once_no_direct_override(active):
    http, token, did = active
    args = _decision(active, "scale", desired_replicas=2)
    path = f"{DEPLOYMENTS}/{did}"
    assert http.post(f"{path}/scale", headers=BROWSER, json={"desired_replicas": 2}).status_code == 409
    assert http.patch(path, headers=BROWSER, json={"name": "edited"}).status_code == 409
    assert http.delete(path, headers=BROWSER).status_code == 409
    assert http.post(f"{path}/pause", headers=BROWSER).status_code == 409
    _apply(active, args | {"change": args["change"] | {"desired_replicas": 1}}, 409)
    _apply(active, args | {"confirm": True}, 400)
    _apply(active, args | {"org_id": "acme", "project_id": "other"}, 403)
    data = _apply(active, args)
    assert not data["replayed"] and data["desired_replicas"] == 2 and data["deployment_id"] == did
    assert _apply(active, args) == data | {"replayed": True}
    _apply(active, args | {"idempotency_key": "another"}, 409)
    assert len(http.get(f"{path}/decisions", headers=token).json()) == 1
    assert http.post(APPROVE, headers=BROWSER, json=REVIEWER | args["change"]).status_code == 409
    body = REVIEWER | _change(active, "scale", desired_replicas=3)
    rejected = http.post(APPROVE, headers=BROWSER, json=body)
    assert rejected.status_code == 400 and "approved bounds" in rejected.json()["detail"]
    assert len(http.get(f"{path}/decisions", headers=token).json()) == 1


def test_review_expiry_reprice_and_revision_drift(active, monkeypatch):
    http, _, did = active
    args = _decision(active, "scale", desired_replicas=2)
    now = shared.utcnow()
    with monkeypatch.context() as patch:
        patch.setattr(shared, "utcnow", lambda: now + timedelta(hours=1))
        _apply(active, args, 409)
    _supply(http, 1.5)
    _apply(active, args, 409)
    _supply(http)
    assert http.post(f"{DEPLOYMENTS}/{did}/api-key/rotate", headers=BROWSER, json={}).status_code == 200
    _apply(active, args, 409)


def test_create_receipt_is_immutable_after_pause_and_retirement(serving):
    http, token, spec = serving
    args = _approve(http, spec)
    created = _create(http, token, args)
    active = (http, token, created["deployment_id"])
    stale = REVIEWER | _change(active, "pause") | {"expected_subject": "bob"}
    assert http.post(APPROVE, headers=BROWSER, json=stale).status_code == 409
    for action in ("pause", "retire"):
        _apply(active, _decision(active, action))
        assert _create(http, token, args) == created | {"replayed": True}
    assert http.get(DEPLOYMENTS, headers=token).json() == []


def test_pause_resume_then_retire_only_when_settled(active):
    http, token, did = active
    assert http.post(APPROVE, headers=BROWSER, json=REVIEWER | _change(active, "retire")).status_code == 409
    stale = _decision(active, "scale", desired_replicas=2)
    paused = _apply(active, _decision(active, "pause"))
    assert paused["state"] == "paused" and "resume" in paused["rollback"]
    assert _apply(active, _decision(active, "resume"))["state"] == "active"
    _apply(active, stale, 409)
    _apply(active, _decision(active, "pause") | {"idempotency_key": "pause-again"})
    args = _decision(active, "retire")
    result = _apply(active, args)
    assert result["state"] == "deleted" and result["rollback"] is None
    assert http.get(DEPLOYMENTS, headers=token).json() == []
    assert _apply(active, args) == result | {"replayed": True}
    _apply(active, args | {"idempotency_key": "new"}, 409)
    assert http.post(f"{DEPLOYMENTS}/{did}/api-key/reveal", headers=BROWSER).status_code == 404


def test_drain_targets_exact_generation_and_does_not_cancel_in_flight(active):
    http, _, did = active
    service = http.app.state.service
    rep = asyncio.run(service.spawn_inference_replica(did))
    rid = rep.replica_id
    asyncio.run(service.apply_inference_replica_update(rid, state=rec.InferenceReplicaState.READY))
    args = _decision(active, "drain", replica_id=rid)
    asyncio.run(service.apply_inference_replica_update(rid, cell_id="new-cell"))
    _apply(active, args, 409)
    args = _decision(active, "drain", replica_id=rid)
    before = asyncio.run(service.get_inference_routing_snapshot(did)).deployment
    outcome = _apply(active, args)
    assert outcome["replica_id"] == rid and outcome["action"] == "drain"
    assert _apply(active, args)["replayed"]
    snapshot = asyncio.run(service.get_inference_routing_snapshot(did))
    assert snapshot.replicas[0].state == rec.InferenceReplicaState.DRAINING
    assert snapshot.replicas[0].drain_deadline_at is not None
    assert asyncio.run(service.spawn_inference_replica(did, expected_deployment=before)) is None
    _apply(active, _decision(active, "pause"))
    assert http.post(APPROVE, headers=BROWSER, json=REVIEWER | _change(active, "retire")).status_code == 409


def test_old_controller_tick_cannot_undo_pause(active):
    http, _, did = active
    service = http.app.state.service
    before = asyncio.run(service.get_inference_routing_snapshot(did)).deployment
    _apply(active, _decision(active, "pause"))
    result = asyncio.run(
        service.commit_inference_decision(
            did,
            expected_deployment=before,
            desired_replicas=2,
            deployment_state=rec.InferenceDeploymentState.ACTIVE,
            from_replicas=1,
            to_replicas=2,
            kind=rec.InferenceDecisionKind.SCALE_OUT,
            reason="stale",
        )
    )
    assert result is None
    assert (
        asyncio.run(service.get_inference_routing_snapshot(did)).deployment.state == rec.InferenceDeploymentState.PAUSED
    )
