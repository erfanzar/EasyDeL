# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Exercise the MCP result budget after evaluation detail has resolved visibility."""

import pytest
from test_eval_kickoff_api import SHA_MAIN, _build_env
from test_mcp_evaluations import _start
from test_mcp_workflows import SCOPE, _tool

from eyvan.server.api import mcp_workflows
from eyvan.server.api.mcp_results import fits_result


@pytest.fixture
def evaluation(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    client, _, _ = _build_env(tmp_path, ref_resolver=lambda repo, ref: SHA_MAIN)
    wid = _start(client)["workload_id"]
    original = mcp_workflows.evaluation_detail
    updates = {"tracker": "available", "tracker_run_id": "eval-run", "tracker_run_status": "finished", "spend_usd": 3.75}

    async def detail(*args, **kwargs):
        return {**await original(*args, **kwargs), **updates}

    monkeypatch.setattr(mcp_workflows, "evaluation_detail", detail)

    def read(**fields):
        updates.update(fields)
        return _tool(client, "get_evaluation", {"workload_id": wid})

    return read


@pytest.mark.parametrize("many_tasks", [False, True])
def test_oversized_metrics_keep_every_score_coverage_spend_and_follow_up(evaluation, many_tasks):
    baseline = evaluation()
    tasks = [f"task_{i}" for i in range(64)] if many_tasks else baseline["benchmarks"]
    # Exercise both arbitrary high-cardinality tracker data and the supported
    # benchmark metrics alone exceeding the transport budget.
    names = (
        "completed total progress_pct tok_per_s elapsed_s pass_at_k pass_given_stop avg_at_k maj_at_k "
        "agg_tok_per_s total_output_tokens truncated_samples error_samples total_samples error_pct trunc_pct"
    ).split()
    extra = dict.fromkeys(names, 0.1234567890123456) if many_tasks else {f"custom_{i}": i for i in range(2000)}
    live = {task: {**extra, "score": i / 64} for i, task in enumerate(tasks[:-1])}
    live[tasks[-1]] = {"completed": 2, "total": 8}
    assert not fits_result(live)
    doc = evaluation(benchmarks=tasks, live_metrics=live, missing_benchmarks=tasks[-1:])
    assert fits_result(doc)
    assert doc["missing_benchmarks"] == tasks[-1:] and doc["benchmarks"] == tasks
    assert [doc["live_metrics"][task]["score"] for task in tasks[:-1]] == [i / 64 for i in range(len(tasks) - 1)]
    for key in ("workload_id", "state", "workflow_id", "launch_id", "inference_workflow_id", "inference_version"):
        assert doc[key] == baseline[key]
    assert doc["tracker_run_id"] == "eval-run" and doc["spend_usd"] == 3.75
    assert doc["next_action"] == {"tool": "get_run_metrics", "arguments": {**SCOPE, "run_id": "eval-run"}}
    assert "custom_" not in str(doc)
    if many_tasks:
        assert doc["truncated"] is True
        assert doc["live_metrics"][tasks[-1]] == {"completed": 2, "total": 8}
    reversed_live = {key: dict(reversed(values.items())) for key, values in reversed(live.items())}
    assert evaluation(live_metrics=reversed_live) == doc


def test_only_known_numeric_metrics_and_valid_tracker_identity_are_exposed(evaluation):
    endpoint = "https://internal.example/v1"
    reference = "file:/run/keys/private"
    valid = {"score": 0.75, "avg_at_k": 0.75, "maj_at_k": 0.8, "completed": 3, "tok_per_s": 120.5}
    unsafe = {endpoint: 1, reference: 2, "arbitrary_key": 3, "total": True, "pass_rate": reference, "acc": float("inf")}
    doc = evaluation(
        benchmarks=["aime25", "gpqa_diamond", endpoint, reference],
        live_metrics={"aime25": {**valid, **unsafe}, endpoint: {"score": 1}},
        raw_metrics={"details": reference},
        tracker_run_id=endpoint,
        tracker_run_status=reference,
        missing_benchmarks=["gpqa_diamond"],
    )
    assert doc["live_metrics"] == {"aime25": valid}
    assert endpoint not in str(doc) and reference not in str(doc)
    assert doc["tracker_run_id"] is None and doc["tracker_run_status"] is None
    assert doc["next_action"] == {"tool": "diagnose_workload", "arguments": {**SCOPE, "workload_id": doc["workload_id"]}}


def test_oversized_display_metadata_cannot_displace_scores_or_ids(evaluation):
    scores = {"aime25": {"score": 0}}
    doc = evaluation(name="x" * 20000, live_metrics=scores, missing_benchmarks=["gpqa_diamond"])
    assert doc["live_metrics"] == scores and doc["benchmarks"] == ["aime25", "gpqa_diamond"]
    assert doc["missing_benchmarks"] == ["gpqa_diamond"] and doc["spend_usd"] == 3.75
    assert doc["truncated"] is True and "name" not in doc


def test_long_task_ids_preserve_scores_and_missing_coverage_before_repeated_labels(evaluation):
    tasks = [f"task_{i:02d}".ljust(128, "x") for i in range(64)]
    scores = {task: {"score": 0.5} for task in tasks[:-1]}
    doc = evaluation(benchmarks=tasks, live_metrics=scores, missing_benchmarks=tasks[-1:])
    assert doc["live_metrics"] == scores and doc["missing_benchmarks"] == tasks[-1:]
    assert doc["truncated"] is True and "benchmarks" in doc["omitted"]
    assert doc["next_action"]["arguments"]["run_id"] == "eval-run" and doc["spend_usd"] == 3.75
