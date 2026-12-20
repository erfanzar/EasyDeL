# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Run-scoped reproducibility evidence over the authenticated tracking proxy."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from test_mcp_server import DEV_ALICE, HELLO, _call
from test_mcp_tracking import SCOPE, tracking

from eyvan import records as rec
from eyvan.server.api.mcp_results import fits_result

tracking_fixture = tracking


@pytest.fixture
def tracked(tracking_fixture):
    http, runs, _, seen = tracking_fixture
    return http, runs["a"], seen


def _manifest(http):
    failed, result = _call(http, "run_manifest", {"run_id": "a"}, headers=DEV_ALICE)
    assert not failed, result
    return result


def test_manifest_is_one_scoped_run_not_the_latest_run(tracked):
    http, run, seen = tracked
    run["config"].update(
        git_commit="d" * 40,
        package_revision="a" * 40,
        image_digest="sha256:" + "b" * 64,
        seed=0,
        data={"version": "v2", "split": "train", "cursor": 0},
        runtime={"runtime_version": "0.9.0", "driver_version": "570.12", "compiler_version": "12.6"},
        precision="bf16",
    )
    run.update(
        attempts=2,
        attempt_list=[{"attempt": 1, "status": "failed"}, {"attempt": 3, "first_step": 22, "last_step": 40}],
        latest_metrics={"eval/loss": 1.2, "bad": True, "password": 123},
    )
    run["summary"].update(
        last_checkpoint_step=32,
        checkpoints_saved=3,
        checkpoint_path="https://alice:not-for-agents@example.test/file?token=not-for-agents",
        output_refs=["gs://bucket/output", "gs://bucket/key?sig=not-for-agents"],
    )
    result = _manifest(http)
    assert result["schema_version"] == 1 and result["run_id"] == "a"
    assert result["code_revision"] == "d" * 40 and result["package_revision"] == "a" * 40
    assert result["image_digest"] == "sha256:" + "b" * 64
    assert result["seed"] == 0 and result["precision"] == "bf16"
    assert result["data"] == {"version": "v2", "split": "train", "cursor": 0}
    assert result["runtime"] == run["config"]["runtime"]
    assert result["latest_metrics"] == {"eval/loss": 1.2}
    assert [a["attempt"] for a in result["attempt_list"]] == [1, 3]
    assert result["checkpoint"]["last_checkpoint_step"] == 32
    assert result["output_refs"] == ["gs://bucket/output"]
    assert "not-for-agents" not in json.dumps(result)
    assert all(r.url.path.endswith("/runs/a") and all(r.url.params[k] == v for k, v in SCOPE.items()) for r in seen)


def test_redacted_config_hash_is_canonical_and_sensitive_to_settings_only(tracked):
    http, run, _ = tracked
    first = _manifest(http)["config_hash"]
    assert first.startswith("sha256:") and len(first) == 71
    run["config"] = {"env": {"lr": 555}, "train": {"password": "changed", "lr": 1}}
    assert _manifest(http)["config_hash"] == first
    run["config"]["train"]["lr"] = 2
    assert _manifest(http)["config_hash"] != first
    run["config"]["model"] = "org/model-a"
    model_a = _manifest(http)["config_hash"]
    run["config"]["model"] = "org/model-b"
    assert _manifest(http)["config_hash"] != model_a


def test_legacy_observations_are_not_filled_from_server_or_unsafe_strings(tracked):
    http, run, _ = tracked
    run["config"] = {"env": {"seed": 2}, "image": "registry:latest", "seed": True, "precision": "user:pass@host"}
    run["summary"].update(data_cursor="eyv_1234567890123456789", checkpoint_path="/home/user/not-for-agents")
    result = _manifest(http)
    assert not result["complete"]
    missing = {"seed", "image_digest", "precision", "data.cursor", "runtime.driver_version", "topology", "cost"}
    assert missing <= set(result["missing_fields"])
    assert result["seed"] is None and result["image_digest"] is None and result["cost"] is None
    assert not any(word in json.dumps(result) for word in ("not-for-agents", "user:pass", "eyv_", "registry:latest"))
    run.pop("config")
    assert _manifest(http)["config_hash"] is None


def test_manifest_rejects_token_shaped_labels_and_path_components(tracked, monkeypatch):
    http, run, _ = tracked
    lookup = AsyncMock(side_effect=AssertionError("unsafe workload link"))
    monkeypatch.setattr(http.app.state.service, "get_workload", lookup)
    prefixes = "github_pat_ glpat- AKIA xoxb- xoxp- gho_ ghu_ ghs_ ghr_ AIza wandb_ ghp_ eyv_ hf_ sk-".split()
    tokens = [prefix + "Example0123456789" for prefix in prefixes]
    run["config"].update(precision=tokens[0], data={"version": tokens[1], "split": "train", "cursor": tokens[2]})
    run["summary"].update(
        last_checkpoint_path=f"gs://bucket/steps/{tokens[3]}/model",
        checkpoint_path=f"s3://{tokens[4]}/model",
        output_refs=[f"gs://bucket/run-{token}/weights" for token in tokens[:7]] + ["gs://bucket/weights"],
    )
    run["latest_metrics"] = {**{f"eval/{token}": 42 for token in tokens}, "eval/loss": 1}
    result = _manifest(http)
    assert result["latest_metrics"] == {"eval/loss": 1}
    assert result["output_refs"] == ["gs://bucket/weights"]
    assert {"checkpoint", "precision", "data.version", "data.cursor"} <= set(result["missing_fields"])
    assert not any(token in json.dumps(result) for token in tokens)
    run["workload_id"] = tokens[0]
    run["config"]["precision"] = tokens[4]
    filtered = _manifest(http)
    assert filtered["workload_id"] is None and filtered["config_hash"] == result["config_hash"]
    lookup.assert_not_awaited()


def test_manifest_preserves_zero_attempt_but_not_false(tracked):
    http, run, _ = tracked
    run["attempt_list"] = [{"attempt": False}, {"attempt": 0, "first_step": 0, "last_step": 0}]
    result = _manifest(http)
    assert result["attempt_list"] == [{"attempt": 0, "first_step": 0, "last_step": 0, "status": None}]
    assert "attempt_list" not in result["missing_fields"]


def test_zero_checkpoints_is_not_evidence_of_a_checkpoint(tracked):
    http, run, _ = tracked
    run["summary"]["checkpoints_saved"] = 0
    result = _manifest(http)
    assert result["checkpoint"]["checkpoints_saved"] == 0 and "checkpoint" in result["missing_fields"]
    run["summary"]["last_checkpoint_step"] = 0
    assert "checkpoint" not in _manifest(http)["missing_fields"]


def test_manifest_refuses_private_invalid_and_mismatched_runs(tracked):
    http, run, seen = tracked
    failed, error = _call(http, "run_manifest", {"run_id": "github_pat_Example0123456789"}, headers=DEV_ALICE)
    assert failed and error["status"] == 400 and not seen
    for rid, status in (("../a", 400), ("hidden", 403), ("missing", 404)):
        failed, error = _call(http, "run_manifest", {"run_id": rid}, headers=DEV_ALICE)
        assert failed and error["status"] == status and "not-for-agents" not in json.dumps(error)
    assert not any(r.url.path.endswith("/runs/a") for r in seen)
    run["run_id"] = "b"
    failed, error = _call(http, "run_manifest", {"run_id": "a"}, headers=DEV_ALICE)
    assert failed and error["status"] == 502
    run.update(run_id="a", project_id="other")
    failed, error = _call(http, "run_manifest", {"run_id": "a"}, headers=DEV_ALICE)
    assert failed and error["status"] == 502


def test_manifest_honors_collaboration_privacy_before_reading_details(tracked):
    http, _, seen = tracked
    bob = {**DEV_ALICE, "X-Eyvan-User": "bob"}
    response = http.patch("/api/v1/collaboration/runs/a", params=SCOPE, json={"visibility": "private"}, headers=bob)
    assert response.status_code == 200
    seen.clear()
    failed, error = _call(http, "run_manifest", {"run_id": "a"}, headers=DEV_ALICE)
    assert failed and error["status"] == 403 and not seen


def test_manifest_is_bounded_even_with_long_history(tracked):
    http, run, _ = tracked
    run["latest_metrics"] = {f"metric{i}": i for i in range(1000)}
    run["attempt_list"] = [{"attempt": n, "last_step": n} for n in range(1, 1000)]
    result = _manifest(http)
    assert result["truncated"] and fits_result(result)
    assert result["attempt_list"][-1]["attempt"] == 999
    assert 0 < len(result["latest_metrics"]) < 1000


@pytest.fixture
def linked(tracked):
    http, run, _ = tracked
    failed, submitted = _call(http, "submit_workload", {"spec": HELLO}, headers=DEV_ALICE)
    assert not failed, submitted
    wid = submitted["workload"]["id"]
    run["workload_id"] = wid
    run["attempt_list"] = [{"attempt": 1}]
    topo = rec.WorkloadAttemptTopology.freeze(
        workload_id=wid,
        attempt=1,
        generation=1,
        cells=[rec.WorkloadTopologyCell(cell_id="cell", generation=1, runtime_process_count=8, global_rank_offset=0)],
    )

    async def record():
        async with http.app.state.service.repository.transaction() as tx:
            wl = await tx.get_workload(wid)
            workspace = rec.WorkspaceRef(uri="gs://bucket/path?token=not-for-agents", sha256="e" * 64)
            execution = rec.CallableExecution(
                artifact_uri="gs://bucket/program", sha256="f" * 64, python="3.12", result_uri="eyvan://results/run-g1"
            )
            spec = wl.spec.model_copy(
                update={"workspace": workspace, "execution": execution, "environment": {"API_KEY": "not-for-agents"}}
            )
            await tx.put_workload(wl.model_copy(update={"spec": spec, "checkpoint_uri": "gs://bucket/ckpt"}))
            await tx.put_workload_topology(topo)
            await tx.put_lease(
                rec.LeaseRecord(
                    **SCOPE,
                    id="lease",
                    workload_id=wid,
                    cell_id="cell",
                    resources=wl.spec.gang,
                    hourly_cost=1,
                    reserved_cost=5,
                    fencing_token="not-for-agents",
                    expires_at=rec.utcnow(),
                )
            )

    asyncio.run(record())
    return http, run, topo


def test_manifest_enriches_only_authorized_linked_workload_records(linked):
    http, run, topo = linked
    run["summary"].update(
        last_checkpoint_path="gs://bucket/ckpt",
        checkpoint_path="gs://bucket/previous",
        output_refs=["gs://bucket/ckpt", "gs://bucket/previous/rank-0", "gs://bucket/metrics"],
    )
    result = _manifest(http)
    assert result["workspace_sha256"] == "e" * 64
    assert result["topology"]["total_rank_count"] == 8 and result["topology"]["digest"] == topo.digest
    checkpoint = result["checkpoint"]
    assert checkpoint["workload_ref"] == checkpoint["last_ref"] != checkpoint["saved_ref"]
    assert checkpoint["workload_ref"].startswith("checkpoint:")
    assert result["output_refs"] == ["gs://bucket/metrics"]
    assert not any(path in json.dumps(result) for path in ("bucket/ckpt", "bucket/previous"))
    assert result["declared_result_ref"] == "eyvan://results/run-g1"
    assert result["cost"]["reserved"] == 5 and result["cost"]["settled"] == 0
    assert "not-for-agents" not in json.dumps(result)
    run["attempt_list"] = [{"attempt": 2}]
    assert _manifest(http)["topology"] is None
    run["workload_id"] = "unknown"
    assert _manifest(http)["workspace_sha256"] is None


async def _requeue(http, run, *, attempt, generation):
    svc = http.app.state.service
    async with svc.repository.transaction() as tx:
        wl = await tx.get_workload(run["workload_id"])
        spec = svc.result_spec_for_generation(wl.spec, workload_id=wl.id, generation=generation)
        await tx.put_workload(wl.model_copy(update={"attempt": attempt, "generation": generation, "spec": spec}))


@pytest.mark.parametrize("attempt", [1, 2])
def test_historical_topology_does_not_borrow_current_generation_refs(linked, attempt):
    http, run, topo = linked
    asyncio.run(_requeue(http, run, attempt=attempt, generation=2))
    result = _manifest(http)
    assert result["topology"]["digest"] == topo.digest and result["topology"]["generation"] == 1
    assert result["cost"]["basis"] == "workload leases across attempts"
    assert not result["checkpoint"].get("workload_ref") and not result.get("declared_result_ref")
    assert {"checkpoint", "output_refs"} <= set(result["missing_fields"]) and not result["complete"]
    run["summary"]["checkpoint_path"] = "gs://bucket/historical"
    saved = _manifest(http)["checkpoint"]["saved_ref"]
    assert saved.startswith("checkpoint:") and "historical" not in saved


@pytest.mark.parametrize("rows", [[], [{"attempt": 0}], [{"attempt": 1}, {"attempt": False}]])
def test_missing_or_unmatched_attempt_never_implies_current_workload(linked, rows):
    http, run, _ = linked
    run.update(attempts=1, attempt_list=rows)
    result = _manifest(http)
    assert not result["checkpoint"].get("workload_ref") and not result.get("declared_result_ref")
    assert {"checkpoint", "topology", "output_refs"} <= set(result["missing_fields"])


def test_conflicting_tracker_generation_cannot_select_current_refs(linked):
    http, run, _ = linked
    run["attempt_list"] = [{"attempt": 1, "generation": 2}]
    result = _manifest(http)
    assert not result.get("declared_result_ref") and not result["checkpoint"].get("workload_ref")
    assert {"checkpoint", "topology"} <= set(result["missing_fields"])


def test_reused_attempt_without_topology_needs_generation_evidence(linked):
    http, run, _ = linked
    asyncio.run(_requeue(http, run, attempt=2, generation=3))
    run["attempt_list"] = [{"attempt": 2}]
    result = _manifest(http)
    assert not result.get("declared_result_ref") and "checkpoint" in result["missing_fields"]
    run["attempt_list"][0]["generation"] = 3
    assert _manifest(http)["declared_result_ref"].endswith("-g3")


def test_foreign_workload_link_cannot_enrich_manifest(tracked, monkeypatch):
    http, run, _ = tracked
    other = {**DEV_ALICE, "X-Eyvan-Project": "other"}
    failed, submitted = _call(http, "submit_workload", {"spec": HELLO}, headers=other)
    assert not failed, submitted
    run.update(workload_id=submitted["workload"]["id"], attempt_list=[{"attempt": 1}])
    spend = AsyncMock(side_effect=AssertionError("unauthorized workload cost lookup"))
    monkeypatch.setattr(http.app.state.service, "workload_cost", spend)
    result = _manifest(http)
    assert "workload_attempt" not in result and result["workspace_sha256"] is None
    assert result["topology"] is None and result["cost"] is None
    spend.assert_not_awaited()
