# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Local grants: team reads, interactive writes and scoped MCP previews."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from test_mcp_server import ADMIN, ORIGIN, PASSWORD, _bearer, _call, _client, _rpc
from test_mcp_server import _isolated_home as _isolated_home

from eyvan import records as rec
from eyvan.server.api.mcp_api_bridge import denial_reason

PATH = "/api/v1/team/local-grants"
SCOPE = {"org_id": "acme", "project_id": "r"}
ISSUE = {"Origin": ORIGIN, "Idempotency-Key": "issue-1"}
REVOKE = {"Origin": ORIGIN, "Idempotency-Key": "revoke-1"}
REVISION = {"expected_subject": "admin", "expected_revision": 1}


@pytest.fixture
def spec():
    start = datetime.now(UTC) + timedelta(minutes=5)
    return {
        **SCOPE,
        "subject": "alice",
        "fleet": "west",
        "shape": "v6e-8",
        "reason": "private justification",
        "starts_at": start.isoformat(),
        "expires_at": (start + timedelta(hours=2)).isoformat(),
        "tpu_quota_delta": 8,
    }


@pytest.fixture
def team():
    http = _client()
    alice = _bearer(http, "alice")
    rules = http.put("/api/v1/team/users/alice/rules", json={"max_tpu_units": 16}, headers=ADMIN)
    assert rules.is_success, rules.text

    async def seed_pool():
        async with http.app.state.service.repository.transaction() as tx:
            await tx.put_capacity_pool(
                rec.CapacityPoolRecord(
                    id="west/spot",
                    fleet_name="west",
                    node_type="spot",
                    accelerator_type="v6e-8",
                    provider="gcp",
                    provider_project="acme",
                    zone="us-west1-a",
                    region="us-west1",
                    capacity={"tpu": 8},
                    allocatable={"tpu": 8},
                    executor="eyvan-native",
                    agent_endpoint="http://agent:8090",
                )
            )

    asyncio.run(seed_pool())
    invite = http.post(
        "/api/v1/team/invites",
        json={"subject": "admin", "email": "admin@example.com", "tier": "admin"},
        headers=ADMIN,
    )
    assert invite.status_code == 201, invite.text
    accepted = http.post("/api/v1/team/invites/accept", json={"token": invite.json()["token"], "password": PASSWORD})
    assert accepted.is_success, accepted.text
    token = http.post("/api/v1/team/tokens", json={"name": "test"}, headers={"Origin": ORIGIN})
    assert token.is_success, token.text
    return http, alice, {"Authorization": f"Bearer {token.json()['token']}"}


def test_interactive_issue_revoke_and_subject_isolation(team, spec):
    http, alice, admin = team
    query = {"subject": "alice"}
    preview = http.post(f"{PATH}/preview", json=spec, headers=admin)
    assert preview.status_code == 200, preview.text
    assert preview.json()["effective"]["max_tpu_units"] == 24
    assert preview.json()["at_expiry"]["max_tpu_units"] == 16
    assert http.post(f"{PATH}/preview", json=spec, headers=alice).status_code == 403
    assert http.get(PATH, params=query, headers=admin).json() == {"grants": []}

    body = {"spec": spec, "expected_subject": "admin"}
    issued = http.post(PATH, json=body, headers=ISSUE)
    assert issued.status_code == 200, issued.text
    grant = issued.json()["grant"]
    assert issued.json() == {"grant": grant, "replayed": False}
    assert grant["issuer"] == "admin" and grant["revision"] == 1 and grant["reason"] == spec["reason"]
    assert http.post(PATH, json=body, headers=ISSUE).json() == {"grant": grant, "replayed": True}
    changed = {**body, "spec": {**spec, "reason": "changed"}}
    assert http.post(PATH, json=changed, headers=ISSUE).status_code == 409
    for headers, params in ((alice, {}), (alice, query), (admin, query)):
        assert http.get(PATH, params=params, headers=headers).json() == {"grants": [grant]}
    assert http.get(PATH, headers=admin).json() == {"grants": []}
    assert http.get(PATH, params={"subject": "admin"}, headers=alice).status_code == 403

    path = f"{PATH}/{grant['id']}/revoke"
    assert http.post(path, json={**REVISION, "expected_revision": 2}, headers=REVOKE).status_code == 409
    revoked = http.post(path, json=REVISION, headers=REVOKE)
    assert revoked.status_code == 200, revoked.text
    record = revoked.json()["grant"]
    assert revoked.json() == {"grant": record, "replayed": False}
    assert record["revision"] == 2 and record["revoked_by"] == "admin" and record["revoked_at"]
    assert http.post(path, json=REVISION, headers=REVOKE).json() == {"grant": record, "replayed": True}
    assert http.get(PATH, headers=alice).json() == {"grants": [record]}


def test_write_requires_same_origin_session_and_explicit_confirmation(team, spec):
    http, alice, admin = team
    for path, body in (
        (PATH, {"spec": spec, "expected_subject": "admin"}),
        (f"{PATH}/local_missing/revoke", REVISION),
    ):
        for auth in (admin, alice, ADMIN):
            assert http.post(path, json=body, headers={**ISSUE, **auth}).status_code == 401
        for origin in ({}, {"Origin": "https://elsewhere.invalid"}):
            assert http.post(path, json=body, headers={"Idempotency-Key": "k", **origin}).status_code == 403
        assert http.post(path, json=body, headers={"Origin": ORIGIN}).status_code == 422
        assert http.post(path, json=body, headers={**ISSUE, "Idempotency-Key": " "}).status_code == 400
        assert http.post(path, json={**body, "expected_subject": "alice"}, headers=ISSUE).status_code == 403
        assert http.post(path, json={**body, "credential_grants": []}, headers=ISSUE).status_code == 422
        missing = {k: v for k, v in body.items() if k != "expected_subject"}
        assert http.post(path, json=missing, headers=ISSUE).status_code == 422
    http.cookies.clear()
    body = {"spec": spec, "expected_subject": "admin"}
    assert http.post(PATH, json=body, headers={**ISSUE, **admin}).status_code == 401
    login = http.post("/api/v1/team/login", json={"email": "alice@example.com", "password": PASSWORD})
    assert login.is_success, login.text
    assert http.post(PATH, json={**body, "expected_subject": "alice"}, headers=ISSUE).status_code == 403
    assert http.get(PATH, headers=alice).json() == {"grants": []}


def test_local_grants_require_team_mode(spec):
    http = _client(team_mode=False)
    assert http.get(PATH, headers=ADMIN).status_code == 404
    assert http.post(f"{PATH}/preview", json=spec, headers=ADMIN).status_code == 404
    assert http.post(PATH, json={"spec": spec, "expected_subject": "admin"}, headers=ISSUE).status_code == 404
    assert http.post(f"{PATH}/local_missing/revoke", json=REVISION, headers=REVOKE).status_code == 404


def test_grant_input_is_strict(team, spec):
    http, _, admin = team
    for patch in ({"tpu_quota_delta": True}, {"priority_ceiling": "1"}, {"issuer": "admin"}, {"starts_at": 0}):
        invalid = {**spec, **patch}
        assert http.post(f"{PATH}/preview", json=invalid, headers=admin).status_code == 422
        assert http.post(PATH, json={"spec": invalid, "expected_subject": "admin"}, headers=ISSUE).status_code == 422
    for revision in (None, True, 0, -1, "1", 1.0):
        body = {**REVISION, "expected_revision": revision}
        assert http.post(f"{PATH}/local_missing/revoke", json=body, headers=REVOKE).status_code == 422
    assert http.get(PATH, params={"subject": ""}, headers=admin).status_code == 422


def test_mcp_preview_is_scoped_read_only_and_exclusive(team, spec):
    http, alice, admin = team
    http.cookies.clear()
    tools = _rpc(http, "tools/list", {}, headers=admin).json()["result"]["tools"]
    assert not any("local_grant" in tool["name"] for tool in tools)
    tool = next(t for t in tools if t["name"] == "preview_policy_change")
    assert tool["annotations"]["readOnlyHint"] and "local_grant" in tool["inputSchema"]["properties"]
    local = {k: v for k, v in spec.items() if k not in SCOPE}
    args = {**SCOPE, "local_grant": local}
    failed, doc = _call(http, "preview_policy_change", args, headers=admin)
    assert not failed, doc
    assert doc["applied"] is False and spec["reason"] not in str(doc)
    assert SCOPE.items() <= doc.items() and doc["effective"]["max_tpu_units"] == 24
    assert _call(http, "preview_policy_change", args, headers=alice)[1]["status"] == 403
    for extra in ({"changes": {}}, {"team": {}}, {"quota": {}}, {"budget": {}}, {"expected_revision": 1}):
        assert _call(http, "preview_policy_change", {**args, **extra}, headers=admin)[1]["status"] == 400
    for bad in (
        None,
        [],
        {**local, "org_id": "acme"},
        {**local, "project_id": "other"},
        {**local, "priority_ceiling": True},
    ):
        failed, error = _call(http, "preview_policy_change", {**args, "local_grant": bad}, headers=admin)
        assert failed and error["status"] == 400 and spec["reason"] not in str(error)
    assert http.get(PATH, headers=alice).json() == {"grants": []}


def test_mcp_bridge_cannot_list_private_grant_reasons(team, spec):
    http, alice, admin = team
    assert http.post(PATH, json={"spec": spec, "expected_subject": "admin"}, headers=ISSUE).is_success
    http.cookies.clear()
    for auth, query in ((alice, {}), (admin, {"subject": "alice"})):
        failed, doc = _call(http, "eyvan_api_get", {"path": PATH, "query": query}, headers=auth)
        assert failed and doc["status"] == 403 and spec["reason"] not in str(doc)


def test_mcp_bridge_denies_local_grant_mutations(team, spec):
    http, _, admin = team
    http.cookies.clear()
    for template, body in (
        (PATH, {"spec": spec, "expected_subject": "admin"}),
        (f"{PATH}/{{grant_id}}/revoke", REVISION),
    ):
        assert denial_reason(template, "POST")
        args = {"method": "POST", "path": template.replace("{grant_id}", "local_missing"), "body": body}
        failed, doc = _call(http, "eyvan_api_call", args, headers=admin)
        assert failed and doc["status"] == 403 and doc["type"] == "Refused", doc
