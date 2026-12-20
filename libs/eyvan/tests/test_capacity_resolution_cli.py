# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Spot resolution stays scoped and precedes any workspace or job mutation."""

import json
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

import eyvan.sdk.cli as cli
from eyvan.sdk.commands import workloads
from eyvan.sdk.commands.state import CliSession

RESOLVE = "/api/v1/capacity/resolve"
SUBMIT = "/api/v1/fleets/research/node-types/v6e-8/workloads"
SPOT = ["--zone", "us-east5-a", "--spot"]
INTENT = {
    "accelerator_type": "v6e-8",
    "zone": "us-east5-a",
    "capacity_class": "spot",
    "pods": 1,
    "estimated_duration_seconds": 3600,
}
DECISION = {
    **INTENT,
    "decision": "would_create",
    "fleet_name": "research",
    "pool_id": "v6e-8",
    "fingerprint": "a" * 64,
    "hourly_cost_usd": 4.25,
    "estimated_cost_usd": 4.25,
    "blocking_reasons": [],
    "candidates": [],
    "supply_guaranteed": False,
}


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    fake = Mock()
    monkeypatch.setattr(cli, "EyvanClient", lambda *a, **kw: fake)
    monkeypatch.setattr(workloads.WorkloadCommandService, "_upload_workspace", lambda *a, **kw: pytest.fail("upload"))
    return fake


def run(*args):
    return CliRunner().invoke(
        cli.main,
        ["--user", "alice", "--org", "acme", "--project", "science", "run", *args, "--", "python", "train.py"],
    )


def test_preview_resolves_only(client, monkeypatch):
    client.request.return_value = DECISION
    monkeypatch.setattr(workloads, "_extract_runtime_inputs", lambda *a, **kw: pytest.fail("runtime preparation"))
    result = run("--tpu", "v6e-8", *SPOT, "--dry-run", "--workspace", ".", "--easydel", "--with", "numpy")
    assert result.exit_code == 0, result.output
    client.request.assert_called_once()
    call = client.request.call_args
    assert call.args == ("POST", RESOLVE)
    assert call.kwargs["json"] == {"org_id": "acme", "project_id": "science", "capacity": INTENT}
    assert call.kwargs["headers"]["X-Eyvan-Project"] == "science"
    for value in ("would_create", "research", "us-east5-a", "4.25"):
        assert value in result.output


@pytest.mark.parametrize("selector", [["--tpu", "v6e-8"], ["v6e-8"], ["research/v6e-8"]])
def test_submit_preserves_intent_and_json(client, selector):
    intent = {**INTENT, "pods": 2, "estimated_duration_seconds": 900}
    if "/" in selector[-1]:
        intent["fleet_name"] = "research"
    client.request.side_effect = [{**DECISION, **intent, "decision": "reuse"}, {"id": "job-42"}]
    result = run(*selector, *SPOT, "--pods", "2", "--duration-s", "900", "--no-wait")
    assert result.exit_code == 0, result.output
    resolve, submit = client.request.call_args_list
    assert resolve.args == ("POST", RESOLVE)
    assert resolve.kwargs["json"]["capacity"] == intent
    assert submit.args == ("POST", SUBMIT)
    body = submit.kwargs["json"]
    assert body["capacity"] == intent
    assert body["capacity_fingerprint"] == DECISION["fingerprint"]
    assert body["zone"] == INTENT["zone"]
    assert body["command"] == "python train.py"
    assert json.loads(result.stdout) == {"id": "job-42"}
    for value in ("reuse", "research", "us-east5-a", "4.25", "job-42"):
        assert value in result.stderr


@pytest.mark.parametrize(
    "response",
    [
        None,
        {},
        {**DECISION, "fingerprint": None},
        {**DECISION, "fleet_name": "other"},
        {**DECISION, "zone": "us-east5-b"},
        {**DECISION, "decision": "blocked", "blocking_reasons": ["budget exhausted"]},
    ],
)
def test_refuse_before_upload(client, response):
    client.request.return_value = response
    result = run("research/v6e-8", *SPOT, "--workspace", ".")
    assert result.exit_code == 1, result.output
    assert "Error:" in result.output
    client.request.assert_called_once()
    assert client.request.call_args.args == ("POST", RESOLVE)
    if response and response["decision"] == "blocked":
        assert "budget exhausted" in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["v6e-8", "--spot"],
        ["v6e-8", "--zone", "us-east5-a", "--dry-run"],
        ["--gpu", "a100", *SPOT],
        ["--cpu", *SPOT],
        ["cpu", *SPOT],
        ["v6e-8", "--zone", "*", "--spot"],
        ["v6e-8", "--zone", "us-east5", "--spot"],
    ],
)
def test_require_exact_zone_and_spot_for_auto(client, args):
    result = run(*args)
    assert result.exit_code != 0 and "Error:" in result.output
    client.request.assert_not_called()


@pytest.mark.parametrize("option,value", [("--chips", "1"), ("--chip-index", "0")])
@pytest.mark.parametrize("mode", [["--dry-run"], ["--no-wait"]])
def test_spot_rejects_chip_selection_before_resolution(client, option, value, mode):
    client.request.return_value = DECISION
    result = run("--tpu", "v6e-8", *SPOT, option, value, *mode, "--workspace", ".")
    assert result.exit_code == 2, result.output
    assert "--spot" in result.output and option in result.output
    client.request.assert_not_called()


def test_stale_context_never_expands_to_unbound_spend(client, monkeypatch):
    active = Mock(base_url="http://127.0.0.1:8000", fleet="old")
    monkeypatch.setattr(CliSession, "active_context", property(lambda session: active))
    result = run("v6e-8", *SPOT, "--no-wait")
    assert result.exit_code != 0 and "FLEET/TYPE" in result.output
    client.request.assert_not_called()


@pytest.mark.parametrize("selector", [["research/v6e-8"], ["--gpu", "a100"], ["--cpu"], ["--tpu", "v6e-8"]])
def test_legacy_selection_does_not_resolve(client, selector):
    explicit = "/" in selector[-1]
    client.request.side_effect = [{"id": "job"}] if explicit else [["research"], {"id": "job"}]
    result = run(*selector, "--no-wait", "--zone", "us-east5-a")
    assert result.exit_code == 0, result.output
    assert [c.args for c in client.request.call_args_list[:-1]] == ([] if explicit else [("GET", "/api/v1/fleets")])
    submit = client.request.call_args
    pool = selector[-1].split("/")[-1].removeprefix("--")
    assert submit.args == ("POST", f"/api/v1/fleets/research/node-types/{pool}/workloads")
    assert submit.kwargs["json"].get("capacity") is None
