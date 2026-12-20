# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Synthetic, producer-reported profiles through the authenticated MCP tracking proxy."""

import json

import pytest
from test_mcp_server import DEV_ALICE, _call
from test_mcp_tracking import SCOPE, tracking

tracking_fixture = tracking
_BASE = {"baseline_run_id": "b", "baseline_attempt": 0}


@pytest.fixture
def profiles(tracking_fixture):
    http, runs, _, seen = tracking_fixture
    for rid, attempt in (("a", 2), ("b", 0)):
        run = runs[rid]
        run["config"]["train"]["lr"] = 1
        run["attempt_list"] = [{"attempt": attempt, "first_step": 0, "last_step": 12}]
        run["summary"][f"profile_v1_{attempt}"] = {
            "run_id": rid,
            "attempt": attempt,
            "first_step": 0,
            "last_step": 9,
            "model_sha256": "a" * 64,
            "topology_sha256": "b" * 64,
            "config_sha256": "c" * 64,
            "total_ms": {"compute": 1, "communication": 2, "input": 3, "compilation": 0, "memory": 4, "idle": 5},
        }

    def read(**args):
        return _call(http, "profile_summary", {"run_id": "a", "attempt": 2, **args}, headers=DEV_ALICE)

    return read, runs, seen


def test_explicit_baseline_input_and_communication_increases(profiles):
    read, runs, seen = profiles
    runs["a"]["summary"]["profile_v1_2"]["total_ms"].update(input=33, communication=12)
    failed, result = read(**_BASE)
    assert not failed, result
    assert result["comparison"]["delta_ms"] == {
        "compute": 0,
        "communication": 10,
        "input": 30,
        "compilation": 0,
        "memory": 0,
        "idle": 0,
    }
    assert result["baseline"]["attempt"] == 0 and result["baseline"]["first_step"] == 0
    assert result["total_ms"]["compilation"] == 0
    assert {r.url.path.split("/")[-1] for r in seen} == {"a", "b"}
    assert all(r.method == "GET" and all(r.url.params[k] == v for k, v in SCOPE.items()) for r in seen)
    assert "not-for-agents" not in json.dumps(result)


@pytest.mark.parametrize("field", ["model_sha256", "config_sha256", "topology_sha256", "last_step"])
def test_incompatible_baseline(profiles, field):
    read, runs, _ = profiles
    runs["b"]["summary"]["profile_v1_0"][field] = 8 if field == "last_step" else "d" * 64
    failed, result = read(**_BASE)
    assert not failed and result["comparison"]["status"] == "incompatible"
    assert field in result["comparison"]["mismatches"] and "delta_ms" not in result["comparison"]


def test_tracker_config_disagreement_blocks_matching_claims(profiles):
    read, runs, _ = profiles
    runs["b"]["config"]["train"]["lr"] = 2
    failed, result = read(**_BASE)
    assert not failed and result["comparison"] == {"status": "incompatible", "mismatches": ["tracker_config"]}


def test_tracker_mesh_disagreement_cannot_be_erased_by_output_redaction(profiles):
    read, runs, _ = profiles
    runs["a"]["config"]["mesh"] = "1,4,2"
    runs["b"]["config"]["mesh"] = "1,2,4"
    failed, result = read(**_BASE)
    assert not failed and result["comparison"] == {"status": "incompatible", "mismatches": ["tracker_config"]}
    assert not any(raw in json.dumps(result) for raw in ("1,4,2", "1,2,4", "not-for-agents"))


def test_missing_partial_and_empty(profiles):
    read, runs, seen = profiles
    summary = runs["a"]["summary"]
    profile = summary.pop("profile_v1_2")
    failed, result = read()
    assert not failed and result["reason"] == "missing_profile" and not result["available"]
    assert result["baseline"] is None and all(r.url.path.endswith("/a") for r in seen)
    summary["profile_v1_2"] = profile
    profile["total_ms"] = {}
    assert read(**_BASE)[1]["comparison"]["status"] == "unavailable"
    profile["total_ms"] = {"input": 0}
    del profile["config_sha256"]
    failed, result = read(**_BASE)
    assert not failed and result["total_ms"] == {"input": 0}
    assert "communication" in result["missing_categories"] and result["comparison"]["status"] == "unavailable"


@pytest.mark.parametrize(
    "args",
    [
        {"baseline_attempt": 0},
        {"baseline_run_id": "b"},
        {"attempt": False},
        {"attempt": -1},
        {"run_id": "../a"},
        {**_BASE, "baseline_run_id": "eyv_abcdef"},
    ],
)
def test_invalid_selection_before_fetch(profiles, args):
    read, _, seen = profiles
    failed, result = read(**args)
    assert failed and result["status"] == 400 and not seen


def test_both_runs_authorized_and_scope_checked(profiles):
    read, runs, _ = profiles
    for args in ({"run_id": "hidden"}, {**_BASE, "baseline_run_id": "hidden"}, {**SCOPE, "project_id": "foreign"}):
        failed, result = read(**args)
        assert failed and result["status"] == 403 and "total_ms" not in result
    runs["b"]["project_id"] = "foreign"
    failed, result = read(**_BASE)
    assert failed and result["status"] == 502 and "total_ms" not in result


def test_attempt_and_window_must_belong_to_selected_run(profiles):
    read, runs, _ = profiles
    run = runs["a"]
    profile = run["summary"]["profile_v1_2"]
    for change in ({"attempt": 1}, {"run_id": "b"}, {"last_step": 13}, {"first_step": 10}, {"first_step": False}):
        run["summary"]["profile_v1_2"] = {**profile, **change}
        assert not read()[1]["available"]
    run["summary"]["profile_v1_2"] = profile
    for rows in ([], [{"attempt": 1}], run["attempt_list"] * 2):
        run["attempt_list"] = rows
        assert not read()[1]["available"]
    runs["b"]["attempt_list"] = [{"attempt": False}]
    assert not read(**_BASE)[1]["baseline"]["available"]


def test_reject_injected_or_invalid_measurements(profiles):
    read, runs, seen = profiles
    summary = runs["a"]["summary"]
    summary.update(trace="/private/not-for-agents", endpoint="https://not-for-agents", baseline_run_id="hidden")
    assert "not-for-agents" not in json.dumps(read()[1])
    profile = summary["profile_v1_2"]
    for change in (
        {"trace": "not-for-agents"},
        {"model_sha256": "not-for-agents"},
        {"total_ms": {"not-for-agents": 1}},
        {"total_ms": {"idle": "not-for-agents"}},
    ):
        summary["profile_v1_2"] = {**profile, **change}
        failed, result = read()
        assert not failed and not result["available"] and "not-for-agents" not in json.dumps(result)
    assert all(r.url.path.endswith("/a") for r in seen)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, True, 10**400, "42"])
def test_nonfinite_or_non_numeric_aggregate(bad):
    from eyvan.server.api.mcp_profiling import _times

    assert _times({"compute": bad}) is None
