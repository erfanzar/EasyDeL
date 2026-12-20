# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Exercise the lazy CLI and its stateless MCP requests without a network."""

import json
from unittest.mock import Mock

import httpx
import pytest
from click.testing import CliRunner
from test_eval_kickoff_api import ORG, PROJECT, SHA_MAIN, _build_env, _create_serve_workflow
from test_mcp_workflows import _jobs

from eyvan.sdk import cli
from eyvan.sdk.commands.http import EyvanApiError

SCOPE = {"org_id": ORG, "project_id": PROJECT}
ROOT = ["--url", "https://plane.invalid", "--token", "bob"]
ARGS = [*ROOT, "--org", ORG, "--project", PROJECT, "evaluations"]
START = ["start", "--file", "-", "--confirm", "--idempotency-key", "approved-42"]
SAVED = {"inference_workflow_id": "wf_123", "benchmarks": ["aime25"]}
URL = "https://private.invalid/v1"
REF = "file:///run/secrets/acme-research/key"
SECRET = "eyv_0123456789abcdef01234567"
PRIVATE = f"{URL} {REF} {SECRET}"
LIVE = {
    "live_endpoint": {"openai_url": URL, "served_model": "test", "api_key_secret_mount": REF},
    "benchmarks": ["aime25"],
    "fleet": "main",
    "shape": "v5p-16",
}


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    for key in ("EYVAN_ORG", "EYVAN_PROJECT", "EYVAN_DEV_USER"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cli, "discover_node_context", lambda: None)
    factory = Mock()
    monkeypatch.setattr(cli, "EyvanClient", factory)
    return factory


def _run(*args, stdin=None, code=0, root=ARGS):
    result = CliRunner().invoke(cli.main, [*root, *args], input=stdin)
    assert result.exit_code == code, (result.output, result.exception)
    for value in (URL, REF, SECRET, "plane.invalid", "approved-42"):
        assert value not in result.output
    return result


def _reply(doc, *, error=False):
    return {"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": doc, "isError": error}}


def test_catalog_preview_lost_reply_replay_and_exact_get(api, tmp_path):
    http, _, _ = _build_env(tmp_path, ref_resolver=lambda repo, ref: SHA_MAIN)
    source = _create_serve_workflow(http)["workflow"]["id"]
    sent = []

    def send(method, path, *, json, headers):
        assert (method, path) == ("POST", "/api/v1/mcp")
        assert json["method"] == "tools/call" and json["jsonrpc"] == "2.0"
        assert headers["MCP-Protocol-Version"] == "2025-06-18"
        assert (headers["X-Eyvan-Org"], headers["X-Eyvan-Project"]) == (ORG, PROJECT)
        params = json["params"]
        assert SCOPE.items() <= params["arguments"].items()
        sent.append(params)
        auth = api.call_args.kwargs["headers"]
        assert auth == {"Authorization": "Bearer bob"}
        response = http.post(path, headers={**auth, **headers}, json=json)
        assert response.status_code == 200
        if params["name"] == "start_evaluation":
            assert headers["Idempotency-Key"] == params["arguments"]["idempotency_key"] == "approved-42"
            if not response.json()["result"]["structuredContent"].get("replayed"):
                raise httpx.ReadTimeout(PRIVATE)
        return response.json()

    api.return_value.request.side_effect = send
    page = json.loads(_run("benchmarks", "--limit", "1", "--json").stdout)
    assert len(page["benchmarks"]) == 1 and page["next_cursor"]
    _run("benchmarks", "--cursor", page["next_cursor"], "--limit", "1")
    assert sent[-1]["arguments"]["cursor"] == page["next_cursor"]
    assert "aime25" in _run("benchmarks", "--search", "aime25").stdout
    spec = {**SAVED, "inference_workflow_id": source}
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    preview = json.loads(_run("preview", "--file", str(path), "--json").stdout)
    assert preview["submitted"] is False and preview["inference_version"] == 1
    assert preview["hardware"]["shape"] == "v5p-16" and preview["estimated_cost"] > 0
    assert not _jobs(http)
    approved = json.dumps({**spec, "inference_version": 1})
    lost = _run(*START, stdin=approved, code=1)
    assert "same" in lost.stderr and "idempotency" in lost.stderr and not lost.stdout
    receipt = json.loads(_run(*START, "--json", stdin=approved).stdout)
    assert receipt["replayed"] is True and sent[-1] == sent[-2]
    (job,) = _jobs(http)
    assert receipt["workload_id"] == job["id"]
    detail = json.loads(_run("get", job["id"], "--json").stdout)
    assert detail["workload_id"] == job["id"] and detail["tracker"] == "unconfigured"
    assert detail["missing_benchmarks"] == ["aime25"] and detail["inference_version"] == 1
    assert sent[-1]["arguments"] == {**SCOPE, "workload_id": job["id"]}
    assert [p["name"] for p in sent] == ["list_benchmarks"] * 3 + [
        "preview_evaluation",
        "start_evaluation",
        "start_evaluation",
        "get_evaluation",
    ]


@pytest.mark.parametrize(
    "args",
    [["start", "--file", "-", "--confirm"], ["start", "--file", "-", "--idempotency-key", "k"], [*START[:-1], " "]],
)
def test_start_requires_separate_approval_and_key(api, args):
    _run(*args, stdin=json.dumps(LIVE), code=2)
    api.return_value.request.assert_not_called()


@pytest.mark.parametrize(
    "spec",
    [
        SAVED,
        *[{**SAVED, "inference_version": v} for v in (0, True, "1", None)],
        {**LIVE, **SAVED},
        {**LIVE, "project_id": "other"},
        {"benchmarks": ["aime25"]},
    ],
)
def test_reject_ambiguous_or_unpinned_start(api, spec):
    _run(*START, stdin=json.dumps(spec), code=2)
    api.return_value.request.assert_not_called()


@pytest.mark.parametrize(
    "bad",
    [PRIVATE, "[]", '{"a":1,"a":2}', '{"n":NaN}', "x" * 1_048_577],
    ids=["text", "array", "duplicate", "nan", "oversized"],
)
def test_invalid_input_is_private(api, bad):
    _run("preview", "--file", "-", stdin=bad, code=2)
    api.return_value.request.assert_not_called()


def test_missing_scope_or_file(api):
    _run("benchmarks", root=[*ROOT, "--org", ORG, "evaluations"], code=2)
    _run("preview", "--file", URL, code=2)
    api.return_value.request.assert_not_called()


def test_missing_identity_is_not_an_anonymous_request(api, monkeypatch):
    monkeypatch.delenv("EYVAN_TOKEN", raising=False)
    monkeypatch.setattr(cli, "team_token_or_warn", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "discover_node_token_or_warn", lambda *a, **kw: None)
    _run("benchmarks", root=[*ROOT[:2], *ARGS[4:]], code=1)
    api.return_value.request.assert_not_called()


def test_precision_separate_from_spec_and_preview_omits_free_text(api, tmp_path):
    profile = tmp_path / "precision.json"
    profile.write_text('{"mode":"standard"}')
    api.return_value.request.return_value = _reply(
        {
            **SAVED,
            "submitted": False,
            "inference_version": 3,
            "target": "workflow",
            "profile_evidence": {"status": "unverified", "description": PRIVATE},
            "eligibility": {"approval_required": True, "reason": PRIVATE},
            "uncertainties": ["unknown_price", URL, REF, SECRET],
            "estimated_cost": None,
        }
    )
    result = _run("preview", "--file", "-", "--precision-file", str(profile), "--json", stdin=json.dumps(SAVED))
    doc = json.loads(result.stdout)
    assert doc["profile_evidence"] == {"status": "unverified"}
    assert doc["uncertainties"] == ["unknown_price"] and doc["estimated_cost"] is None
    assert doc["eligibility"] == {"approval_required": True}
    assert api.return_value.request.call_args.kwargs["json"]["params"]["arguments"] == {
        **SCOPE,
        "spec": SAVED,
        "precision": {"mode": "standard"},
    }


@pytest.mark.parametrize("args", [[], ["--json"]])
def test_live_endpoint_only_on_wire(api, args):
    api.return_value.request.return_value = _reply(
        {
            "workload_id": "wl_123",
            "state": "pending",
            "replayed": False,
            "idempotency_key": "approved-42",
            "benchmarks": ["aime25"],
            "body": LIVE,
            "name": SECRET,
            "next_action": {"url": URL},
        }
    )
    result = _run(*START, *args, stdin=json.dumps(LIVE))
    assert "wl_123" in result.stdout
    assert api.return_value.request.call_args.kwargs["json"]["params"]["arguments"] == {
        **SCOPE,
        "spec": LIVE,
        "confirm": True,
        "idempotency_key": "approved-42",
    }


@pytest.mark.parametrize(
    "reply",
    [
        {"jsonrpc": "2.0", "id": 1, "error": {"message": PRIVATE}},
        _reply({"error": PRIVATE, "status": 403}, error=True),
        _reply({"error": PRIVATE, "status": 409}, error=True),
        _reply({"error": PRIVATE, "status": 500}, error=True),
        _reply({"workload_id": URL, "state": "pending"}),
        _reply({}) | {"id": True},
        {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"text": PRIVATE}]}},
        EyvanApiError(401, PRIVATE),
    ],
)
def test_no_raw_transport_protocol_or_tool_errors(api, reply):
    api.return_value.request.side_effect = [reply]
    failed = _run(*START, "--json", stdin=json.dumps(LIVE), code=1)
    assert not failed.stdout and failed.stderr.startswith("Error:")


def test_exact_id_and_terminal_failure_with_numeric_metrics_only(api):
    doc = {
        "workload_id": "wl_123",
        "state": "failed",
        "tracker": "available",
        "name": PRIVATE,
        "benchmarks": ["aime25"],
        "live_metrics": {"aime25": {"score": 0.5, "details": SECRET, REF: 42}},
    }
    api.return_value.request.return_value = _reply(doc)
    _run("get", "wl_12", code=1)
    result = _run("get", "wl_123", "--json", code=3)
    assert json.loads(result.stdout)["live_metrics"] == {"aime25": {"score": 0.5}}


def test_compact_summary_recovers_tasks_from_scored_and_missing_sets(api):
    api.return_value.request.return_value = _reply(
        {
            "workload_id": "wl_123",
            "state": "running",
            "truncated": True,
            "omitted": ["benchmarks"],
            "missing_benchmarks": ["gpqa_diamond", REF],
            "live_metrics": {"aime25": {"score": 0.0}, URL: {"score": 1}, SECRET: {"score": 2}},
        }
    )
    doc = json.loads(_run("get", "wl_123", "--json").stdout)
    assert sorted(doc["benchmarks"]) == ["aime25", "gpqa_diamond"]
    assert doc["missing_benchmarks"] == ["gpqa_diamond"]
    assert doc["live_metrics"] == {"aime25": {"score": 0.0}}
    assert doc["truncated"] is True
