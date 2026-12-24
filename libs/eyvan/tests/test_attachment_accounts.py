# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Offline account routing at the local attachment and SDK subprocess boundaries."""

from __future__ import annotations

import functools
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from pydantic import ValidationError

from eyvan.capacity.providers.gcp import tpu_discovery
from eyvan.capacity.providers.gcp.tpu_discovery import DiscoveredTpu, DiscoveryIndex, DiscoverySnapshot
from eyvan.sdk import execution
from eyvan.sdk.client.transport import EyvanHTTPError
from eyvan.server.local import attach_job

URL = "http://127.0.0.1:8080"
PROJECT = "example-project"
ZONE = "us-east5-a"
ACCOUNT = "user+lab@example.org"
TPU = {"kind": "tpu", "target": "existing", "project": PROJECT, "zone": ZONE}


@pytest.mark.parametrize("account", [ACCOUNT, "worker@example-project.iam.gserviceaccount.com", "a~b@example.org", None])
def test_preview_and_job_use_same_local_identity_and_account(monkeypatch, tmp_path, account):
    monkeypatch.setenv("EYVAN_TOKEN", "unrelated-token")
    run = Mock(return_value=subprocess.CompletedProcess([], 0, '{"fleet":"test","dry_run":true}', ""))
    monkeypatch.setattr(subprocess, "run", run)
    request = {**TPU, "fleet": "test"}
    if account is not None:
        request["account"] = account
    payload = {"request": request, "url": URL, "user": "operator"}
    attach_job.run_plan(payload)
    attach_job._write(tmp_path / "request.json", payload)
    assert attach_job.run_job(tmp_path) == 0

    preview, start = run.call_args_list
    expected = [sys.executable, "-m", "eyvan.sdk.cli", "--url", URL, "--user", "operator", "--role", "fleet_admin"]
    expected += ["gcp", "connect", "--tpu", "existing", "--fleet", "test", "--project", PROJECT, "--zone", ZONE]
    if account is not None:
        expected += ["--account", account]
    assert preview.args[0] == [*expected, "--json", "--dry-run"]
    assert start.args[0] == [*expected, "--json"]
    for call in (preview, start):
        assert "EYVAN_TOKEN" not in call.kwargs["env"]


@pytest.mark.parametrize(
    "account",
    [
        "",
        "bad",
        "--user@example.org",
        "-x@example.org",
        "a@b",
        "a@@example.org",
        "a@.example.org",
        "a@-example.org",
        "x" * 65 + "@example.org",
        "a b@example.org",
        "a@example.org\n",
        "a\x00@example.org",
        "x" * 309 + "@example.org",
    ],
)
def test_attachment_rejects_malformed_or_flag_like_account(account):
    with pytest.raises(ValidationError, match="account"):
        attach_job.AttachmentRequest.model_validate({**TPU, "account": account})


@pytest.mark.parametrize("overrides", [{"kind": "ssh", "target": "host.example.org"}, {"project": None}])
def test_attachment_account_requires_tpu_and_explicit_project(overrides):
    with pytest.raises(ValidationError, match="account"):
        attach_job.AttachmentRequest.model_validate({**TPU, **overrides, "account": ACCOUNT})


@pytest.mark.parametrize(
    ("accounts", "legacy", "expected"),
    [
        ((ACCOUNT, "secondary@example.org"), "active@example.org", ACCOUNT),
        ((), ACCOUNT, ACCOUNT),
        (None, ACCOUNT, ACCOUNT),
        (None, None, None),
    ],
)
def test_lazy_connect_routes_one_identity_without_changing_scope_or_auth(
    monkeypatch, tmp_path, accounts, legacy, expected
):
    tpu = DiscoveredTpu("lab", PROJECT, ZONE, "existing", "123", "v5p-8", "spot", "READY", 1, accounts or ())
    snapshot = DiscoverySnapshot(time.time(), (tpu,), account=legacy)
    if accounts is None:
        doc = snapshot.as_document()
        del doc["accounts"], doc["tpus"][0]["accounts"]
        snapshot = DiscoverySnapshot.from_document(doc)
    index = DiscoveryIndex(tmp_path / "discovered.json")
    index.save(snapshot)
    transport = Mock()
    transport.request_checked.side_effect = EyvanHTTPError(
        httpx.Response(404, request=httpx.Request("GET", URL)), "missing"
    )
    run = Mock(return_value=subprocess.CompletedProcess([], 1))
    monkeypatch.setattr(subprocess, "run", run)
    connect = functools.partial(
        execution._run_connect, org_id="acme", project_id="research", dev_user="alice", token="plane-token"
    )
    with pytest.raises(RuntimeError, match="could not connect TPU") as failure:
        execution._connect_discovered_tpu(
            SimpleNamespace(_transport=transport), "lab", URL, index=index, connect=connect
        )

    run.assert_called_once()
    argv = [sys.executable, "-m", "eyvan.sdk.cli", "--url", URL]
    argv += ["--org", "acme", "--project", "research", "--user", "alice"]
    argv += ["gcp", "connect", "--tpu", "existing", "--project", PROJECT, "--zone", ZONE]
    if expected is not None:
        argv += ["--account", expected]
        assert f"--account {expected}" in str(failure.value)
    assert run.call_args.args[0] == argv
    assert run.call_args.kwargs["env"]["EYVAN_TOKEN"] == "plane-token"


@pytest.mark.parametrize("role", [None, "operator", "viewer,operator"])
def test_native_init_forwards_resolved_dev_roles_without_inheriting_other_auth(monkeypatch, tmp_path, role):
    monkeypatch.setattr(execution, "_context", None)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("EYVAN_TOKEN", "unrelated-token")
    monkeypatch.setenv("EYVAN_ROLE", "fleet_admin")
    monkeypatch.setattr(execution, "discover_node_context", lambda env: None)
    monkeypatch.setattr(execution, "team_token_or_warn", lambda *a, **kw: None)
    monkeypatch.setattr(execution, "discover_node_token_or_warn", lambda *a, **kw: None)
    profile = SimpleNamespace(artifact_root_uri="gs://example-bucket")
    monkeypatch.setattr(execution, "_configured_gcp_runtime_profile", lambda endpoint: profile)
    monkeypatch.setattr(execution, "_prepared_gcp_runtime_profile", lambda *a: profile)
    monkeypatch.setattr(execution, "artifact_store_from_uri", lambda uri: Mock())
    monkeypatch.setattr(tpu_discovery, "refresh_in_background", lambda: None)
    monkeypatch.setattr(execution, "_ensure_fleet_applied", lambda *a: None)
    monkeypatch.setattr(execution, "_fleet_status_doc", lambda *a: (False, None))
    tpu = DiscoveredTpu("lab", PROJECT, ZONE, "existing", "123", "v5p-8", "spot", "READY", 1)
    DiscoveryIndex().save(DiscoverySnapshot(time.time(), (tpu,)))
    run = Mock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(subprocess, "run", run)
    execution.init(URL, fleet="lab", environ={"EYVAN_ROLE": role} if role else {})
    run.assert_called_once()
    argv = run.call_args.args[0]
    assert argv[argv.index("--role") + 1] == (role or "fleet_admin")
    assert "EYVAN_TOKEN" not in run.call_args.kwargs["env"]
