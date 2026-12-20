# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read one scoped reservation page without changing bookings."""

import json
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from eyvan.sdk import cli

_PATH = "/api/v1/team/reservations"


@pytest.fixture
def client(monkeypatch):
    fake = Mock()
    monkeypatch.setattr(cli, "EyvanClient", lambda *a, **kw: fake)
    return fake


def _calendar(*args):
    return CliRunner().invoke(
        cli.main, ["--user", "alice", "--org", "acme", "--project", "research", "team", "calendar", *args]
    )


def test_calendar_preserves_public_json_and_reads_one_page(client):
    public = {
        "enabled": False,
        "as_of": "2026-12-19T10:00:00Z",
        "items": [{"reservation_id": "res-1", "cell_ids": ["east"], "revision": 4}],
        "next_offset": 1,
        "extra": {"public": True},
    }
    client.request.return_value = public
    result = _calendar("--json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == public
    client.request.assert_called_once_with(
        "GET", _PATH, params={"org_id": "acme", "project_id": "research", "offset": 0, "limit": 25}
    )


def test_calendar_scope_and_summary(client):
    client.request.return_value = {
        "enabled": False,
        "items": [{"reservation_id": "res-1", "workload_id": "job-2", "status": "ready", "supply": "best_effort"}],
        "next_offset": 51,
    }
    result = _calendar("--org", "labs", "--project", "train", "--offset", "50", "--limit", "100")
    assert result.exit_code == 0, result.output
    assert all(word in result.output for word in ("disabled", "res-1", "job-2", "ready", "best_effort", "--offset 51"))
    client.request.assert_called_once_with(
        "GET", _PATH, params={"org_id": "labs", "project_id": "train", "offset": 50, "limit": 100}
    )


@pytest.mark.parametrize("args", [(), ("--json",)])
def test_calendar_does_not_expose_private_reasons(client, args):
    client.request.return_value = {"reason": "private note", "items": [{"extra": {"private_reason": "private note"}}]}
    result = _calendar(*args)
    assert result.exit_code == 0, result.output
    assert "private note" not in result.output


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--limit", "0"),
        ("--limit", "101"),
        ("--offset", "-1"),
        ("--offset", "1000001"),
        ("--org", ""),
        ("--project", "  "),
        ("--org", "x" * 129),
        ("--project", "x" * 129),
    ],
)
def test_calendar_rejects_invalid_page_or_scope_before_request(client, flag, value):
    result = _calendar(flag, value)
    assert result.exit_code == 2 and flag in result.output, result.output
    client.request.assert_not_called()


@pytest.mark.parametrize("command", ["priority-preview", "reprioritize"])
def test_priority_expiry_help(client, command):
    result = CliRunner().invoke(cli.main, ["workload", command, "--help"])
    assert result.exit_code == 0, result.output
    help_text = " ".join(result.output.split())
    assert "interactive (1 hour)" in help_text and "production (7 days)" in help_text
    client.request.assert_not_called()
