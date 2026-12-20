# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Temporary grants: authenticated reads, previews and human handoffs, never CLI writes."""

import json
from datetime import UTC, datetime, timedelta, timezone
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from eyvan.sdk import cli

_PATH = "/api/v1/team/local-grants"
_NOW = datetime.now(UTC).replace(microsecond=0)
_START = _NOW.isoformat()
_END = (_NOW + timedelta(days=7)).astimezone(timezone(timedelta(hours=1))).isoformat()
_GRANT = {
    "subject": "bob",
    "org_id": "acme",
    "project_id": "research",
    "fleet": "west",
    "shape": "v6e-8",
    "reason": "deadline",
    "starts_at": _START,
    "expires_at": _END,
    "tpu_quota_delta": 8,
    "priority_ceiling": None,
}
_ID = "local_0123456789abcdef"
_ROW = dict(_GRANT, id=_ID, issuer="admin", created_at=_START, revoked_at=None, revoked_by=None, revision=1)
_PROJECTION = {k: v for k, v in _GRANT.items() if k != "reason"}
_PROJECTION.update(
    expires_at=(_NOW + timedelta(days=7)).isoformat(),
    effective_at=_START,
    vetoes=[],
    policy={"allowed_regions": ["private-region"]},
)


@pytest.fixture
def client(monkeypatch):
    fake = Mock()
    monkeypatch.setattr(cli, "EyvanClient", lambda *a, **kw: fake)
    return fake


def _invoke(*args):
    return CliRunner().invoke(
        cli.main, ["--user", "alice", "--org", "acme", "--project", "research", "users", "local-grants", *args]
    )


def _preview(end, *options, action="preview"):
    return _invoke(
        action,
        "bob",
        "--fleet",
        "west",
        "--shape",
        "v6e-8",
        "--reason",
        "deadline",
        "--starts-at",
        _START,
        "--expires-at",
        end,
        *options,
    )


def test_self_is_resolved_by_plane(client):
    client.request.return_value = {"grants": []}
    result = _invoke("list")
    assert result.exit_code == 0, result.output
    assert "no temporary grants" in result.output
    client.request.assert_called_once_with("GET", _PATH, params={})


def test_grant_list_rejects_nonfinite_json(client):
    client.request.return_value = {"grants": [{"priority_ceiling": float("nan")}]}
    result = _invoke("list", "--json")
    assert result.exit_code != 0 and "unexpected grant list" in result.output


def test_admin_list_preserves_record_and_shows_revocation(client):
    row = dict(_GRANT, id="g1", issuer="admin", created_at=_START, revoked_at=_END, revoked_by="root", revision=2)
    client.request.return_value = {"grants": [row]}
    result = _invoke("list", "--subject", "bob", "--json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == client.request.return_value
    client.request.assert_called_once_with("GET", _PATH, params={"subject": "bob"})
    text = _invoke("list", "--subject", "bob").output
    assert "revision 2" in text
    for value in ("g1", "bob", "west", "v6e-8", "deadline", "revoked", "root", _END, "Users page"):
        assert value in text


def test_preview_uses_scope_and_hands_off_to_dashboard(client):
    client.request.return_value = {"allowed": True, "note": "within limits"}
    result = _preview(_END, "--tpu-quota-delta", "8")
    assert result.exit_code == 0, result.output
    client.request.assert_called_once_with("POST", _PATH + "/preview", json=_GRANT)
    assert "within limits" in result.output
    assert "Users page" in result.output and "dashboard session" in result.output


def test_priority_only_preview_and_scope_override(client):
    client.request.return_value = {"allowed": False, "reason": "policy"}
    result = _preview(_END, "--org", "other", "--project", "p", "--priority-ceiling", "3", "--json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == client.request.return_value
    expected = dict(_GRANT, org_id="other", project_id="p", tpu_quota_delta=0, priority_ceiling=3)
    client.request.assert_called_once_with("POST", _PATH + "/preview", json=expected)


@pytest.mark.parametrize("action", ["preview", "issue"])
@pytest.mark.parametrize(
    "end",
    ["invalid", "2026-12-02T10:00:00", _START, (_NOW + timedelta(days=7, seconds=1)).isoformat()],
    ids=["invalid", "naive", "empty", "too-long"],
)
def test_invalid_window_never_sent(client, end, action):
    result = _preview(end, "--tpu-quota-delta", "8", action=action)
    assert result.exit_code == 2, result.output
    assert "--expires-at" in result.output
    client.request.assert_not_called()


def test_handoffs_require_explicit_inputs(client):
    help_text = " ".join(_invoke("--help").output.split())
    assert "Users page" in help_text and "dashboard session" in help_text
    for action in ("issue", "revoke"):
        assert "handoff" in _invoke(action, "--help").output.lower()
    assert _invoke("revoke", _ID, "--subject", "bob").exit_code == 2
    assert _invoke("revoke", _ID, "--subject", "bob", "--revision", "0").exit_code == 2
    client.request.assert_not_called()


@pytest.mark.parametrize("action", ["issue", "revoke"])
@pytest.mark.parametrize("as_json", [False, True])
def test_handoff_only_reports_verified_target_and_human_steps(client, action, as_json):
    options = ["--json"] if as_json else []
    if action == "issue":
        client.request.return_value = dict(_PROJECTION, url="https://elsewhere.invalid/?token=test-secret")
        result = _preview(_END, "--tpu-quota-delta", "8", *options, action=action)
        client.request.assert_called_once_with("POST", _PATH + "/preview", json=_GRANT)
        assert "Review grant" in result.output and "Issue grant" in result.output
    else:
        client.request.return_value = {"grants": [_ROW]}
        result = _invoke("revoke", _ID, "--subject", "bob", "--revision", "1", *options)
        client.request.assert_called_once_with("GET", _PATH, params={"subject": "bob"})
        assert _ID in result.output and "Confirm revoke" in result.output
    assert result.exit_code == 0, result.output
    for value in ("Settings", "Team & tokens", "Temporary local grants", "acme", "research", "west", "v6e-8"):
        assert value in result.output
    for sensitive in ("bob", "deadline", "private-region", "test-secret", "://", "priority_ceiling", "tpu_quota_delta"):
        assert sensitive not in result.output
    if as_json:
        payload = json.loads(result.output)
        assert payload["action"] == action
        assert payload["status"] == "dashboard_review_required"
        assert payload["changed"] is False
        if action == "revoke":
            assert payload["grant_id"] == _ID and payload["revision"] == 1
    else:
        assert "No change" in result.output
        if action == "revoke":
            assert "revision 1" in result.output


@pytest.mark.parametrize(
    "patch",
    [
        {"vetoes": ["private-region"]},
        {"vetoes": None},
        {"project_id": "other"},
        {"subject": "alice"},
        {"tpu_quota_delta": 16},
        {"expires_at": _START},
        {"effective_at": _END},
    ],
)
def test_issue_refuses_vetoed_or_mismatched_preview(client, patch):
    client.request.return_value = {**_PROJECTION, **patch}
    result = _preview(_END, "--tpu-quota-delta", "8", "--json", action="issue")
    assert result.exit_code == 1, result.output
    assert "preview" in result.output.lower() and "private-region" not in result.output
    client.request.assert_called_once_with("POST", _PATH + "/preview", json=_GRANT)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [_ROW, _ROW],
        [dict(_ROW, subject="alice")],
        [dict(_ROW, org_id="other")],
        [dict(_ROW, revision=2)],
        [dict(_ROW, revision=True)],
        [dict(_ROW, revoked_at=_START, revoked_by="admin")],
        [dict(_ROW, starts_at=(_NOW - timedelta(days=1)).isoformat(), expires_at=_START)],
    ],
)
def test_revoke_refuses_unverified_or_stale_record(client, rows):
    client.request.return_value = {"grants": rows}
    result = _invoke("revoke", _ID, "--subject", "bob", "--revision", "1", "--json")
    assert result.exit_code == 1, result.output
    assert "grant" in result.output.lower() and "deadline" not in result.output
    client.request.assert_called_once_with("GET", _PATH, params={"subject": "bob"})
