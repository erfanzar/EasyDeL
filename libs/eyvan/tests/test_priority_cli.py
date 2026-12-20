# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Priority previews and independently confirmed edits over the CLI transport."""

import json
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from eyvan.sdk import cli

_PATH = "/api/v1/workloads/job-1/priority"
_VALUES = {"band": "short", "intra_band_priority": 100}
_PROPOSAL = {**_VALUES, "reason": "deadline", "expires_at": "2026-12-19T13:00:00Z"}
_OPTIONS = ["--band", "short", "--intra-band-priority", "100", "--reason", "deadline"]
_OPTIONS += ["--expires-at", _PROPOSAL["expires_at"]]
_WRITE = ["--expected-generation", "2", "--expected-revision", "0", "--idempotency-key", "edit-1", "--confirm"]


@pytest.fixture
def client(monkeypatch):
    fake = Mock()
    monkeypatch.setattr(cli, "EyvanClient", lambda *a, **kw: fake)
    return fake


def _invoke(command, *args, workload_id="job-1"):
    return CliRunner().invoke(cli.main, ["--user", "alice", "workload", command, workload_id, *_OPTIONS, *args])


def test_preview_only(client):
    client.request.return_value = {
        "generation": 2,
        "revision": 0,
        "current": {"band": "batch", "intra_band_priority": 10},
        "proposed": _VALUES,
    }
    result = _invoke("priority-preview")
    assert result.exit_code == 0, result.output
    client.request.assert_called_once_with("POST", _PATH + "/preview", json=_PROPOSAL)
    assert json.loads(result.output) == client.request.return_value


@pytest.mark.parametrize("replayed", [False, True])
def test_explicit_write_preserves_review_and_receipt(client, replayed):
    client.request.return_value = {**_VALUES, "status": "applied", "revision": 1, "replayed": replayed}
    result = _invoke("reprioritize", *_WRITE)
    assert result.exit_code == 0, result.output
    client.request.assert_called_once_with(
        "POST",
        _PATH,
        json={**_PROPOSAL, "expected_generation": 2, "expected_revision": 0, "confirm": True},
        headers={"Idempotency-Key": "edit-1"},
    )
    assert json.loads(result.output) == client.request.return_value


@pytest.mark.parametrize("index", [0, 2, 4, 6])
def test_missing_write_guard_never_sends(client, index):
    result = _invoke("reprioritize", *_WRITE[:index], *_WRITE[index + 2 :])
    assert result.exit_code == 2 and _WRITE[index] in result.output
    client.request.assert_not_called()


@pytest.mark.parametrize("command", ["priority-preview", "reprioritize"])
def test_no_path_injection(client, command):
    result = _invoke(command, *(_WRITE if command == "reprioritize" else []), workload_id="job-1/cancel?")
    assert result.exit_code == 2 and "WORKLOAD_ID" in result.output
    client.request.assert_not_called()


def test_defaults_cannot_approve(client):
    result = CliRunner().invoke(
        cli.main,
        ["--user", "alice", "workload", "reprioritize", "job-1", *_OPTIONS, *_WRITE[:-1]],
        default_map={"workload": {"reprioritize": {"confirm": True}}},
    )
    assert result.exit_code == 2 and "--confirm" in result.output
    client.request.assert_not_called()


def test_blank_key_is_not_generated(client):
    result = _invoke("reprioritize", *_WRITE[:5], " ", "--confirm")
    assert result.exit_code == 2 and "--idempotency-key" in result.output
    client.request.assert_not_called()
