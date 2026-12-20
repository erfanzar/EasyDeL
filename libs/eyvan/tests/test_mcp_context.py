# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""MCP orientation and access explanations through the authenticated HTTP endpoint."""

import json

import pytest
from test_mcp_server import ADMIN, DEV_ALICE, HELLO, ORIGIN, PASSWORD, _bearer, _call, _client, _rpc
from test_mcp_server import _isolated_home as _isolated_home

from eyvan.records import Permission, Principal

SCOPE = {"org_id": "acme", "project_id": "r"}


def test_context_reports_configuration_not_health_or_secrets() -> None:
    http = _client(tracker_url="https://hidden.test", tracker_token="private-tracker-key")
    alice = _bearer(http, "alice")
    _bearer(http, "outsider", project="private-project")
    created = http.post(
        "/api/v1/assistant/providers",
        json={"name": "private-provider", "base_url": "https://provider.test/v1", "models": ["private-model"]},
        headers=ADMIN,
    )
    assert created.status_code == 201, created.text
    failed, doc = _call(http, "get_context", {}, headers=alice)
    assert not failed, doc
    assert doc["actor"] == {"subject": "alice"}
    assert doc["scope"] == SCOPE and doc["scope_candidates"] == [SCOPE]
    assert doc["roles"] == ["project_operator"] and doc["permissions"] == ["read", "submit", "operate"]
    assert doc["team_mode"] and doc["build"]["version"]
    assert {"workloads", "tracking", "requests"} <= set(doc["enabled_families"])
    for key in ("controller", "tracker", "provider"):
        assert doc["services"][key]["configured"] is True
        assert doc["services"][key]["available"] is None
    text = json.dumps(doc)
    for private in ("://", "private-", "eyv_", "outsider", "root", "@example.com", "origin_detail", "token"):
        assert private not in text


def test_disabled_services_and_untrusted_subject() -> None:
    http = _client(controller_enabled=False, team_mode=False)
    created = http.post(
        "/api/v1/assistant/providers",
        json={"name": "off", "base_url": "https://provider.test/v1", "models": ["test"], "enabled": False},
        headers=ADMIN,
    )
    assert created.status_code == 201, created.text
    # Only an admin sees the disabled provider's configuration. Neither caller can use it.
    provider = _call(http, "get_context", {}, headers=ADMIN)[1]["services"]["provider"]
    assert provider["configured"] is True and provider["available"] is False
    headers = {**DEV_ALICE, "X-Eyvan-User": "https://user:secret@example.com"}
    failed, doc = _call(http, "get_context", {}, headers=headers)
    assert not failed, doc
    assert not doc["team_mode"] and "secret" not in json.dumps(doc)
    for key in ("controller", "tracker", "provider"):
        assert doc["services"][key]["configured"] is False
        assert doc["services"][key]["available"] is False
    assert {"tracking", "requests"}.isdisjoint(doc["enabled_families"])
    hints = " ".join(doc["setup_hints"]).lower()
    assert "tracker" in hints and "controller" in hints


@pytest.mark.parametrize(
    ("role", "allowed"),
    [
        ("project_viewer", {"list_workloads"}),
        ("project_submitter", {"submit_workload", "list_capacity"}),
        ("project_operator", {"list_workloads", "submit_workload", "list_capacity", "cancel_workload"}),
        ("project_admin", {"list_workloads", "submit_workload", "list_capacity", "cancel_workload"}),
        (
            "fleet_admin",
            {"list_workloads", "submit_workload", "list_capacity", "cancel_workload", "list_capacity_pools"},
        ),
    ],
)
def test_access_matches_policy_and_real_reads(role: str, allowed: set[str]) -> None:
    http = _client()
    headers = {**DEV_ALICE, "X-Eyvan-Roles": role}
    for action, permission in (
        ("list_workloads", "read"),
        ("submit_workload", "submit"),
        ("list_capacity", "submit"),
        ("cancel_workload", "operate"),
        ("list_capacity_pools", "manage_fleet"),
    ):
        failed, doc = _call(http, "explain_access", {"action": action}, headers=headers)
        assert not failed, doc
        assert doc["decision"] == ("allowed" if action in allowed else "denied")
        if action not in allowed:
            assert doc["missing_permission"] == permission
            assert "request" in doc["guidance"].lower()
        if action.startswith("list_"):
            refused, _ = _call(http, action, {}, headers=headers)
            assert refused == (action not in allowed)


def test_scope_selection_and_live_revocation() -> None:
    http = _client()
    alice = _bearer(http, "alice")
    other = {"org_id": "other", "project_id": "s"}
    issued = http.post(
        "/api/v1/grants",
        json={"subject": "alice", "grant": {**other, "role": "project_viewer"}},
        headers={**ADMIN, "Idempotency-Key": "add-view"},
    )
    assert issued.status_code == 201, issued.text
    failed, doc = _call(http, "get_context", {}, headers=alice)
    assert not failed and doc["scope"] is None and doc["scope_candidates"] == [SCOPE, other]
    assert not doc["permissions"] and "project_id" in " ".join(doc["setup_hints"])
    failed, result = _call(http, "explain_access", {"action": "get_context"}, headers=alice)
    assert not failed and result["decision"] == "allowed"
    failed, result = _call(http, "explain_access", {"action": "submit_workload"}, headers=alice)
    assert not failed and result["decision"] == "unknown" and "project_id" in result["guidance"]
    failed, doc = _call(http, "get_context", other, headers=alice)
    assert not failed and doc["scope"] == other and doc["roles"] == ["project_viewer"] and doc["permissions"] == ["read"]
    check = {**SCOPE, "action": "submit_workload"}
    assert _call(http, "explain_access", check, headers=alice)[1]["decision"] == "allowed"
    revoked = http.delete(
        "/api/v1/grants", headers=ADMIN, params={**SCOPE, "subject": "alice", "role": "project_operator"}
    )
    assert revoked.status_code == 204
    assert _call(http, "get_context", {}, headers=alice)[1]["scope_candidates"] == [other]
    failed, result = _call(http, "explain_access", check, headers=alice)
    assert not failed and result["decision"] == "denied" and result["missing_permission"] == "submit"
    token = http.get("/api/v1/team/tokens", headers=alice).json()["tokens"][0]
    assert http.delete(f"/api/v1/team/tokens/{token['id']}", headers=alice).status_code == 200
    for name in ("get_context", "explain_access"):
        response = _rpc(http, "tools/call", {"name": name, "arguments": {}}, headers=alice)
        assert response.status_code == 401 and "eyv_" not in response.text


def test_preflight_needs_both_project_permissions() -> None:
    http = _client()
    for role, missing in (("project_viewer", "submit"), ("project_submitter", "read"), ("project_operator", None)):
        headers = {**DEV_ALICE, "X-Eyvan-Roles": role}
        failed, doc = _call(http, "explain_access", {"action": "preflight_workload"}, headers=headers)
        assert not failed and doc["decision"] == ("denied" if missing else "allowed")
        assert doc.get("missing_permission") == missing


@pytest.mark.parametrize(
    ("role", "missing"),
    [("project_viewer", "submit"), ("project_submitter", "read"), ("project_operator", None)],
)
def test_capacity_options_access_matches_scoped_preview(role: str, missing: str | None) -> None:
    http = _client()
    action = "preview_capacity_options"
    headers = {**DEV_ALICE, "X-Eyvan-Roles": role}
    failed, doc = _call(http, "explain_access", {"action": action}, headers=headers)
    assert not failed and doc["decision"] == ("denied" if missing else "allowed"), doc
    assert doc["scope"] == SCOPE and doc["required_permissions"] == ["submit", "read"]
    assert doc.get("missing_permission") == missing
    failed, preview = _call(http, action, {"spec": HELLO}, headers=headers)
    if missing:
        assert failed and preview["status"] == 403
    else:
        assert not failed and not preview["submitted"]
        failed, doc = _call(http, "explain_access", {"action": action, "target": "unverified"}, headers=headers)
        assert not failed and doc["decision"] == "unknown" and "unverified" not in str(doc)


def test_device_metrics_access_checks_workload_without_promising_samples() -> None:
    http = _client()
    viewer = {**DEV_ALICE, "X-Eyvan-Roles": "project_viewer"}
    submitter = {**DEV_ALICE, "X-Eyvan-Roles": "project_submitter"}
    failed, result = _call(http, "submit_workload", {"spec": HELLO}, headers=DEV_ALICE)
    assert not failed, result
    wid = result["workload"]["id"]
    check = {"action": "device_metrics"}
    failed, doc = _call(http, "explain_access", check, headers=viewer)
    assert not failed and doc["decision"] == "allowed", doc
    assert doc["scope"] == SCOPE and doc["required_permissions"] == ["read"]
    failed, doc = _call(http, "explain_access", {**check, "target": wid}, headers=submitter)
    assert not failed and doc["decision"] == "denied" and doc["missing_permission"] == "read"
    failed, doc = _call(http, "explain_access", {**check, "target": wid}, headers=viewer)
    assert not failed and doc["decision"] == "allowed" and "availability" in doc["guidance"]
    failed, metrics = _call(http, "device_metrics", {"workload_id": wid}, headers=viewer)
    assert not failed and metrics["state"] == "unavailable"
    outside = {**SCOPE, "project_id": "elsewhere", **check}
    hidden = _call(http, "explain_access", {**outside, "target": wid}, headers=ADMIN)
    absent = _call(http, "explain_access", {**outside, "target": "absent"}, headers=ADMIN)
    assert hidden == absent and not hidden[0] and hidden[1]["decision"] == "unknown"
    assert wid not in str(hidden)


def test_federation_requires_project_selection_even_for_fleet_admin() -> None:
    http = _client()
    for grant in (SCOPE, {**SCOPE, "project_id": "elsewhere"}):
        issued = http.post(
            "/api/v1/grants",
            json={"subject": ADMIN["X-Eyvan-User"], "grant": {**grant, "role": "project_viewer"}},
            headers={**ADMIN, "Idempotency-Key": f"root-view-{grant['project_id']}"},
        )
        assert issued.status_code == 201, issued.text
    action = "federation_status"
    failed, doc = _call(http, "explain_access", {"action": action}, headers=ADMIN)
    assert not failed and doc["decision"] == "unknown", doc
    assert doc["scope"] is None and "project_id" in doc["guidance"]
    failed, status = _call(http, action, {}, headers=ADMIN)
    assert failed and status["status"] == 400
    failed, doc = _call(http, "explain_access", {"action": "fleet_health"}, headers=ADMIN)
    assert not failed and doc["decision"] == "allowed" and doc["scope"] is None


@pytest.mark.parametrize("missing", [None, Permission.MANAGE_FLEET, Permission.READ])
def test_federation_checks_global_fleet_and_selected_project_read(monkeypatch, missing: Permission | None) -> None:
    http = _client()
    # Fleet admins normally get both permissions. Isolate each guard and its scope.
    authz = http.app.state.service.authorizer
    allows = authz.allows

    def split_permissions(
        principal: Principal, permission: Permission, *, org_id: str | None = None, project_id: str | None = None
    ) -> bool:
        if permission == Permission.MANAGE_FLEET:
            return (org_id, project_id) == (None, None) and permission != missing
        if permission == Permission.READ:
            return (org_id, project_id) == (SCOPE["org_id"], SCOPE["project_id"]) and permission != missing
        return allows(principal, permission, org_id=org_id, project_id=project_id)

    monkeypatch.setattr(authz, "allows", split_permissions)
    action = "federation_status"
    failed, doc = _call(http, "explain_access", {**SCOPE, "action": action}, headers=ADMIN)
    assert not failed and doc["decision"] == ("denied" if missing else "allowed"), doc
    assert doc["scope"] == SCOPE and doc["required_permissions"] == ["manage_fleet", "read"]
    assert doc.get("missing_permission") == missing
    failed, status = _call(http, action, SCOPE, headers=ADMIN)
    if missing:
        assert failed and status["status"] == 403
    else:
        assert not failed and status["project_id"] == SCOPE["project_id"]
        failed, doc = _call(http, "explain_access", {**SCOPE, "action": action, "target": "unverified"}, headers=ADMIN)
        assert not failed and doc["decision"] == "unknown" and "unverified" not in str(doc)


def test_family_permissions_do_not_establish_object_access() -> None:
    http = _client()
    viewer = {**DEV_ALICE, "X-Eyvan-Roles": "project_viewer"}
    submitter = {**DEV_ALICE, "X-Eyvan-Roles": "project_submitter"}
    reads = (
        "diagnose_workload",
        "recovery_status",
        "queue_status",
        "list_benchmarks",
        "get_evaluation",
        "preview_workflow",
        "explain_spend",
        "incident_timeline",
    )
    for action in (*reads, "launch_workflow", "start_evaluation", "fleet_health"):
        if action in reads:
            allowed, denied, permission = viewer, submitter, "read"
        elif action in {"launch_workflow", "start_evaluation"}:
            allowed, denied, permission = submitter, viewer, "submit"
        else:
            allowed, denied, permission = ADMIN, DEV_ALICE, "manage_fleet"
        failed, doc = _call(http, "explain_access", {"action": action}, headers=allowed)
        assert not failed and doc["decision"] == "allowed", (action, doc)
        failed, doc = _call(http, "explain_access", {"action": action}, headers=denied)
        assert not failed and doc["decision"] == "denied" and doc["missing_permission"] == permission, action
        failed, doc = _call(http, "explain_access", {"action": action, "target": "unverified"}, headers=allowed)
        assert not failed and doc["decision"] == "unknown", action


@pytest.mark.parametrize("action", ["checkpoint_workload", "retry_workload"])
def test_recovery_requires_operate_and_does_not_confirm_unknown_targets(action: str) -> None:
    http = _client()
    viewer = {**DEV_ALICE, "X-Eyvan-Roles": "project_viewer"}
    args = {"action": action}
    failed, doc = _call(http, "explain_access", args, headers=viewer)
    assert not failed and doc["decision"] == "denied" and doc["missing_permission"] == "operate"
    failed, doc = _call(http, "explain_access", {**args, "target": "unavailable"}, headers=DEV_ALICE)
    assert not failed and doc["decision"] == "unknown"


def test_recovery_permission_does_not_imply_target_visibility(monkeypatch) -> None:
    http = _client()
    failed, result = _call(http, "submit_workload", {"spec": HELLO}, headers=DEV_ALICE)
    assert not failed, result
    wid = result["workload"]["id"]
    authz = http.app.state.service.authorizer
    allows = authz.allows

    def without_read(principal: Principal, permission: Permission, **scope: str | None) -> bool:
        return permission != Permission.READ and allows(principal, permission, **scope)

    monkeypatch.setattr(authz, "allows", without_read)
    for action in ("checkpoint_workload", "retry_workload"):
        check = {"action": action}
        failed, doc = _call(http, "explain_access", check, headers=DEV_ALICE)
        assert not failed and doc["decision"] == "allowed" and doc["required_permissions"] == ["operate"]
        hidden = _call(http, "explain_access", {**check, "target": wid}, headers=DEV_ALICE)
        absent = _call(http, "explain_access", {**check, "target": "absent"}, headers=DEV_ALICE)
        assert hidden == absent and not hidden[0] and hidden[1]["decision"] == "unknown"


def test_tracking_membership_is_not_run_or_experiment_visibility() -> None:
    http = _client()
    actions = ("list_runs", "get_run_metrics", "compare_runs", "experiment_summary", "run_manifest", "profile_summary")
    for action in actions:
        for role in ("project_submitter", "project_viewer"):
            headers = {**DEV_ALICE, "X-Eyvan-Roles": role}
            failed, doc = _call(http, "explain_access", {"action": action}, headers=headers)
            assert not failed and doc["decision"] == "allowed" and "membership" in doc["guidance"]
            failed, doc = _call(http, "explain_access", {"action": action, "target": "hidden"}, headers=headers)
            assert not failed and doc["decision"] == "unknown" and "hidden" not in str(doc)
            different = {**SCOPE, "project_id": "elsewhere", "action": action}
            failed, doc = _call(http, "explain_access", different, headers=headers)
            assert not failed and doc["decision"] == "denied" and doc["missing_permission"] == "project_membership"


def test_reclaim_does_not_infer_eligibility_from_fleet_authority() -> None:
    for team_mode in (True, False):
        http = _client(team_mode=team_mode)
        failed, doc = _call(http, "explain_access", {"action": "preview_reclaim"}, headers=ADMIN)
        assert not failed and doc["decision"] == ("unknown" if team_mode else "denied")
        assert "team" in doc["guidance"].lower()


def test_deployment_visibility_does_not_prove_management() -> None:
    http = _client(controller_enabled=False, public_url=ORIGIN)
    owner = _bearer(http, "alice")
    viewer = _bearer(http, "viewer", role="project_viewer")
    # Create through the team-mode dashboard session, then test MCP as token callers.
    login = http.post("/api/v1/team/login", json={"email": "alice@example.com", "password": PASSWORD})
    assert login.status_code == 200 and http.cookies
    created = http.post(
        "/api/v1/inference/deployments",
        headers={"Origin": ORIGIN},
        json={
            **SCOPE,
            "slug": "sample",
            "name": "Private deployment",
            "engine_spec": {"engine": "esurge", "model": "private/model", "served_model_name": "sample"},
            "capacity_policy": {"shape": "v6e-8", "zones": ["us-central2-b"]},
        },
    )
    assert created.status_code == 201
    target = created.json()["deployment"]["id"]
    http.cookies.clear()
    for action in ("deployment_health", "preview_scale"):
        failed, doc = _call(http, "explain_access", {"action": action}, headers=owner)
        assert not failed and doc["decision"] == "unknown"
        check = {"action": action, "target": target}
        failed, doc = _call(http, "explain_access", check, headers=owner)
        assert not failed and doc["decision"] == "allowed" and target not in str(doc)
        failed, doc = _call(http, "explain_access", check, headers=viewer)
        assert not failed and doc["decision"] == ("denied" if action == "preview_scale" else "allowed")
        outside = {**check, **SCOPE, "project_id": "different"}
        hidden = _call(http, "explain_access", outside, headers=viewer)
        absent = _call(http, "explain_access", {**outside, "target": "absent"}, headers=viewer)
        assert hidden == absent and not hidden[0] and hidden[1]["decision"] == "unknown"


def test_target_is_checked_without_mutation_or_existence_oracle() -> None:
    http = _client()
    alice = _bearer(http, "alice")
    bob = _bearer(http, "bob", project="other")
    failed, result = _call(http, "submit_workload", {"spec": HELLO}, headers=alice)
    assert not failed, result
    wid = result["workload"]["id"]
    check = {"action": "cancel_workload", "target": wid}
    failed, doc = _call(http, "explain_access", check, headers=alice)
    assert not failed and doc["decision"] == "allowed"
    hidden = _call(http, "explain_access", check, headers=bob)
    missing = _call(http, "explain_access", {**check, "target": "absent"}, headers=bob)
    assert hidden == missing and not hidden[0] and hidden[1]["decision"] == "unknown"
    assert wid not in json.dumps(hidden) and "alice" not in json.dumps(hidden)
    assert http.get(f"/api/v1/workloads/{wid}", headers=alice).json()["state"] == "pending"


def test_unknown_action_and_invalid_input() -> None:
    http = _client()
    failed, doc = _call(http, "explain_access", {"action": "unknown-operation"}, headers=ADMIN)
    assert not failed and doc["decision"] == "unknown" and doc["guidance"]
    for args in ({}, {"action": 1}, {"action": " "}, {"action": "get_workload", "target": []}):
        failed, doc = _call(http, "explain_access", args, headers=ADMIN)
        assert failed and doc["status"] == 400
