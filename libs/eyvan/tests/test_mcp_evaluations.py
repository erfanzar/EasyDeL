# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Evaluation reconciliation uses the authorized workload and visible tracker run, not recent lists."""

import asyncio

import httpx
import pytest
from test_eval_kickoff_api import (
    ORG,
    PROJECT,
    SHA_MAIN,
    _auth,
    _build_env,
    _create_serve_workflow,
    _serve_config,
    _TestVerifier,
)
from test_evaluation_preflight import LIVE, REF, URL
from test_mcp_workflows import CONFIRMED, SCOPE, _jobs, _tool, _training

import eyvan.track as track
from eyvan import records as rec
from eyvan.server.api import workflow_routes
from eyvan.track._format import SegmentName, encode_segment
from eyvan.track._store import LocalTrackingStore


@pytest.fixture(autouse=True)
def _isolated_tracker(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))


def _start(client, *, key="first", private=False):
    source = _create_serve_workflow(
        client, user="bob", name=f"hidden-model-{key}", visibility="private" if private else "team"
    )["workflow"]["id"]
    spec = {
        "inference_workflow_id": source,
        "inference_version": 1,
        "benchmarks": ["aime25", "gpqa_diamond"],
        "save_as_workflow": True,
    }
    args = {**CONFIRMED, "spec": spec, "idempotency_key": key}
    receipt = _tool(client, "start_evaluation", args)
    assert _tool(client, "start_evaluation", args) == {**receipt, "replayed": True}
    return receipt


def test_exact_old_evaluation_is_scoped_linked_and_independent_of_recent_lists(tmp_path, monkeypatch):
    client, service, _ = _build_env(tmp_path, ref_resolver=lambda repo, ref: SHA_MAIN)
    receipt = _start(client, private=True)
    wid = receipt["workload_id"]
    path = f"/api/v1/evaluations/{wid}"
    later = _start(client, key="second")
    recent = client.get("/api/v1/evaluations", params={**SCOPE, "limit": 1}, headers=_auth("carol"))
    assert [row["workload_id"] for row in recent.json()["items"]] == [later["workload_id"]]

    async def no_list(*args, **kwargs):
        raise AssertionError("detail must not scan recent workloads")

    monkeypatch.setattr(service, "list_evaluation_runs", no_list)
    response = client.get(path, params=SCOPE, headers=_auth("carol"))
    assert response.status_code == 200, response.text
    doc = response.json()
    mcp = _tool(client, "get_evaluation", {"workload_id": wid}, user="carol")
    for result in (doc, mcp):
        assert result["workload_id"] == wid and result["launch_id"] == receipt["launch_id"]
        assert result["workflow_id"] == receipt["workflow_id"] and result["inference_version"] == 1
        assert result["tracker"] == "unconfigured" and result["tracker_run_id"] is None
        assert result["missing_benchmarks"] == receipt["benchmarks"]
        assert result["spend_usd"] is None and "hidden-model" not in str(result) and "file:" not in str(result)
    assert mcp["next_action"] == {"tool": "diagnose_workload", "arguments": {**SCOPE, "workload_id": wid}}
    assert client.get(path, params=SCOPE, headers=_auth("outsider")).status_code == 403
    wrong_scope = {**SCOPE, "project_id": "other"}
    assert client.get(path, params=wrong_scope, headers=_auth("fleet_admin")).status_code == 404
    _tool(client, "get_evaluation", {**wrong_scope, "workload_id": wid}, user="fleet_admin", error=404)


def test_non_evaluations_and_unknown_workloads_are_not_visible_as_evaluations(tmp_path):
    client, _, _ = _build_env(tmp_path, ref_resolver=lambda repo, ref: SHA_MAIN)
    trained = _tool(client, "launch_workflow", {**CONFIRMED, "workflow_id": _training(client), "revision": 1})
    for wid in (trained["workload_id"], "wl_unknown"):
        assert client.get(f"/api/v1/evaluations/{wid}", params=SCOPE, headers=_auth("bob")).status_code == 404
        _tool(client, "get_evaluation", {"workload_id": wid}, error=404)


def test_shared_evaluation_does_not_copy_the_private_source_name(tmp_path):
    client, _, _ = _build_env(tmp_path, ref_resolver=lambda repo, ref: SHA_MAIN)
    source = _create_serve_workflow(client, user="bob", name="private-run-label", visibility="private")["workflow"]["id"]
    spec = {
        "inference_workflow_id": source,
        "inference_version": 1,
        "benchmarks": ["aime25"],
        "save_as_workflow": True,
        "visibility": "team",
    }
    receipt = _tool(client, "start_evaluation", {**CONFIRMED, "spec": spec})
    response = client.get(f"/api/v1/workflows/{receipt['workflow_id']}", params=SCOPE, headers=_auth("carol"))
    assert response.status_code == 200 and "private-run-label" not in response.text


def test_legacy_evaluation_default_replays_without_masking_changed_inputs(tmp_path):
    client, _, _ = _build_env(tmp_path, ref_resolver=lambda repo, ref: SHA_MAIN)
    source = _create_serve_workflow(client, name="old-model")["workflow"]["id"]
    spec = {"inference_workflow_id": source, "inference_version": 1, "benchmarks": ["aime25"]}
    args = {**CONFIRMED, "spec": spec}
    # An explicit name produces the old effective fingerprint and a receipt without a frozen default.
    legacy = {**spec, "name": "eval-old-model-aime25"}
    first = _tool(client, "start_evaluation", {**args, "spec": legacy})
    assert _tool(client, "start_evaluation", args) == {**first, "replayed": True}
    renamed = client.patch(f"/api/v1/workflows/{source}", headers=_auth("alice"), json={"name": "renamed"})
    assert renamed.status_code == 200 and renamed.json()["workflow"]["name"] == "renamed"
    assert _tool(client, "start_evaluation", args) == {**first, "replayed": True}
    for changed in ({"name": "different"}, {"pods": 2}, {"benchmarks": ["gpqa_diamond"]}):
        _tool(client, "start_evaluation", {**args, "spec": {**spec, **changed}}, error=409)
    custom = {**args, "idempotency_key": "custom"}
    _tool(client, "start_evaluation", {**custom, "spec": {**spec, "name": "custom-name"}})
    _tool(client, "start_evaluation", custom, error=409)
    assert len(_jobs(client)) == 2


@pytest.mark.parametrize("custom_name", [None, "custom-run"])
def test_unpinned_legacy_receipt_recovers_original_revision_after_advance(tmp_path, monkeypatch, custom_name):
    client, service, _ = _build_env(tmp_path, ref_resolver=lambda repo, ref: SHA_MAIN)
    source = _create_serve_workflow(client, name="old-model")["workflow"]["id"]
    spec = {"inference_workflow_id": source, "benchmarks": ["aime25"]}
    if custom_name:
        spec["name"] = custom_name
    args = {**CONFIRMED, "spec": spec}
    put = service._wf_put_idem

    async def legacy_put(*fields, **defaults):
        assert defaults == {
            "default_name": None if custom_name else "eval-old-model-aime25",
            "default_inference_version": 1,
        }
        await put(*fields)

    # Pre-upgrade REST resolved latest and the display name but froze neither default on the receipt.
    with monkeypatch.context() as patch:
        patch.setattr(service, "_wf_put_idem", legacy_put)
        patch.setattr(
            "eyvan.server.service._workflow_helpers.evaluation_name", lambda stem, tasks: "eval-old-model-aime25"
        )
        response = client.post(
            "/api/v1/workflows/eval-kickoff",
            json=SCOPE | spec,
            headers={**_auth("bob"), "Idempotency-Key": args["idempotency_key"]},
        )
    assert response.status_code == 201, response.text
    original = response.json()["workload"]
    assert original["spec"]["metadata"]["eyvan.inference_workflow_version"] == "1"
    config = _serve_config()
    config["esurge"]["runtime"]["max_num_seqs"] = 24
    updated = client.patch(
        f"/api/v1/workflows/{source}", headers=_auth("alice"), json={"expected_version": 1, "elarge_config": config}
    )
    assert updated.status_code == 200 and updated.json()["workflow"]["latest_version"] == 2
    replay = _tool(client, "start_evaluation", args)
    assert replay["replayed"] and replay["workload_id"] == original["id"] and replay["inference_version"] == 1
    for changed in ({"inference_version": 2}, {"pods": 2}, {"name": "changed"}):
        _tool(client, "start_evaluation", {**args, "spec": {**spec, **changed}}, error=409)
    if custom_name:
        unnamed = {key: value for key, value in spec.items() if key != "name"}
        _tool(client, "start_evaluation", {**args, "spec": unnamed}, error=409)
    _tool(client, "start_evaluation", {**args, "idempotency_key": "fresh"}, error=400)
    assert len(_jobs(client)) == 1


def test_custom_name_does_not_allow_dropping_modern_pin_after_advance(tmp_path):
    client, _, _ = _build_env(tmp_path, ref_resolver=lambda repo, ref: SHA_MAIN)
    source = _create_serve_workflow(client)["workflow"]["id"]
    spec = {"inference_workflow_id": source, "benchmarks": ["aime25"], "name": "custom-run"}
    pinned = {**CONFIRMED, "spec": {**spec, "inference_version": 1}}
    first = _tool(client, "start_evaluation", pinned)
    config = _serve_config()
    config["esurge"]["runtime"]["max_num_seqs"] = 24
    updated = client.patch(
        f"/api/v1/workflows/{source}", headers=_auth("alice"), json={"expected_version": 1, "elarge_config": config}
    )
    assert updated.status_code == 200 and updated.json()["workflow"]["latest_version"] == 2
    _tool(client, "start_evaluation", {**CONFIRMED, "spec": spec}, error=409)
    assert _tool(client, "start_evaluation", pinned) == {**first, "replayed": True}
    assert len(_jobs(client)) == 1


def test_removed_benchmark_allows_only_matching_evaluation_replay(tmp_path, monkeypatch):
    client, _, _ = _build_env(tmp_path, ref_resolver=lambda repo, ref: SHA_MAIN)
    source = _create_serve_workflow(client)["workflow"]["id"]
    spec = {"inference_workflow_id": source, "inference_version": 1, "benchmarks": ["aime25"]}
    args = {**CONFIRMED, "spec": spec}
    first = _tool(client, "start_evaluation", args)
    monkeypatch.setattr(
        "eyvan.server.api.mcp_benchmarks.get_full_catalog", lambda: {"benchmarks": [{"id": "gpqa_diamond"}]}
    )
    assert _tool(client, "start_evaluation", args) == {**first, "replayed": True}
    _tool(client, "start_evaluation", args, user="alice", error=409)
    _tool(client, "start_evaluation", {**args, "spec": {**spec, "pods": 2}}, error=409)
    _tool(client, "start_evaluation", {**args, "idempotency_key": "fresh"}, error=400)
    _tool(client, "preview_evaluation", {"spec": spec}, error=400)
    assert len(_jobs(client)) == 1


def test_revoked_live_endpoint_replays_only_for_matching_request_and_current_operator(tmp_path, monkeypatch):
    client, service, _ = _build_env(tmp_path, ref_resolver=lambda repo, ref: SHA_MAIN)
    service.approved_evaluation_endpoints = frozenset({(ORG, PROJECT, URL, REF)})
    args = {**SCOPE, **CONFIRMED, "spec": LIVE}
    receipt = _tool(client, "start_evaluation", args)
    assert receipt["replayed"] is False

    service.approved_evaluation_endpoints = frozenset()
    assert _tool(client, "start_evaluation", args) == {**receipt, "replayed": True}
    changed = {**LIVE, "live_endpoint": {**LIVE["live_endpoint"], "served_model": "lab/other"}}
    _tool(client, "start_evaluation", {**args, "spec": changed}, error=409)
    _tool(client, "start_evaluation", args, user="alice", error=409)
    _tool(client, "start_evaluation", {**args, "idempotency_key": "fresh"}, error=403)

    principals = _TestVerifier._PRINCIPALS
    monkeypatch.setitem(principals, "bob", principals["bob"].model_copy(update={"grants": principals["carol"].grants}))
    _tool(client, "start_evaluation", args, error=403)
    assert [job["id"] for job in _jobs(client)] == [receipt["workload_id"]]


def test_archived_source_allows_matching_receipt_not_another_admission(tmp_path):
    client, _, _ = _build_env(tmp_path, ref_resolver=lambda repo, ref: SHA_MAIN)
    source = _create_serve_workflow(client)["workflow"]["id"]
    spec = {"inference_workflow_id": source, "inference_version": 1, "benchmarks": ["aime25"]}
    args = {**CONFIRMED, "spec": spec}
    first = _tool(client, "start_evaluation", args)
    response = client.patch(f"/api/v1/workflows/{source}", headers=_auth("alice"), json={"archived": True})
    assert response.status_code == 200
    assert _tool(client, "start_evaluation", args) == {**first, "replayed": True}
    _tool(client, "start_evaluation", {**args, "idempotency_key": "new"}, error=409)
    _tool(client, "start_evaluation", {**args, "spec": {**spec, "pods": 2}}, error=409)
    _tool(client, "start_evaluation", args, user="alice", error=409)
    _tool(client, "preview_evaluation", {"spec": spec}, error=409)
    assert len(_jobs(client)) == 1


@pytest.mark.parametrize("kind", ["training", "saved_eval", "eval"])
def test_interrupted_receipt_rolls_back_admission_and_can_retry(tmp_path, monkeypatch, kind):
    client, service, _ = _build_env(tmp_path, ref_resolver=lambda repo, ref: SHA_MAIN)
    if kind == "training":
        tool = "launch_workflow"
        args = {**CONFIRMED, "workflow_id": _training(client), "revision": 1}
    else:
        tool = "start_evaluation"
        source = _create_serve_workflow(client)["workflow"]["id"]
        spec = {"inference_workflow_id": source, "inference_version": 1, "benchmarks": ["aime25"]}
        args = {**CONFIRMED, "spec": {**spec, "save_as_workflow": kind == "saved_eval"}}
    put = service._wf_put_idem

    async def interrupt(*args, **kwargs):
        await put(*args, **kwargs)
        raise RuntimeError("interrupted before commit")

    with monkeypatch.context() as patch:
        patch.setattr(service, "_wf_put_idem", interrupt)
        failure = _tool(client, tool, args, error=500)
        assert failure["type"] == "WriteOutcomeUnknown"
    assert not _jobs(client)
    receipt = _tool(client, tool, args)
    assert receipt["replayed"] is False
    assert _tool(client, tool, args) == {**receipt, "replayed": True}
    assert [job["id"] for job in _jobs(client)] == [receipt["workload_id"]]


def test_stopping_one_evaluation_keeps_source_results_and_other_work_intact(tmp_path):
    client, _, _ = _build_env(tmp_path, ref_resolver=lambda repo, ref: SHA_MAIN)
    receipt = _start(client)
    other = _start(client, key="another")
    query = {"workload_id": receipt["workload_id"]}
    stop = {**query, "idempotency_key": "stop-once", "cascade": False}
    _tool(client, "cancel_workload", stop, user="carol", error=403)
    for retried in (False, True):
        assert _tool(client, "cancel_workload", stop)["replayed"] is retried
    result = _tool(client, "get_evaluation", query)
    assert result["state"] == "cancelled" and result["launch_id"] == receipt["launch_id"]
    assert _tool(client, "get_evaluation", {"workload_id": other["workload_id"]})["state"] == "pending"
    for workflow in (receipt["workflow_id"], receipt["inference_workflow_id"]):
        assert client.get(f"/api/v1/workflows/{workflow}", params=SCOPE, headers=_auth("bob")).status_code == 200


def test_task_coverage_and_run_id_use_workload_filter_before_tracker_limit(tmp_path, monkeypatch):
    root = LocalTrackingStore(tmp_path / "runs")
    client, _, index = _build_env(tmp_path, tracker_store=root, ref_resolver=lambda repo, ref: SHA_MAIN)
    wid = _start(client)["workload_id"]
    other = _start(client, key="other")["workload_id"]
    for rid, workload, score in (("older-run", wid, 0.75), ("other-run", other, 0.5), (wid, "wl_unrelated", 0.01)):
        run = track.start(
            "evaluation",
            run_id=rid,
            store=LocalTrackingStore(tmp_path / "runs" / ORG / PROJECT),
            owner="bob",
            visibility="private",
            environment={"EYVAN_WORKLOAD_ID": workload},
            spill_dir=tmp_path / "spill",
        )
        run.log({"eval/aime25/avg_at_k": score, "eval/gpqa_diamond/tok_per_s": 200.0, "irrelevant": 1.0}, step=1)
        run.finish()
    index.scan(root)
    assert index.list_runs(ORG, PROJECT, limit=1)[0]["run_id"] == wid
    assert index.list_runs(ORG, PROJECT, limit=1, workload_id=wid)[0]["run_id"] == "older-run"
    recent = client.get("/api/v1/evaluations", params=SCOPE, headers=_auth("bob")).json()["items"]
    assert next(item for item in recent if item["workload_id"] == wid)["tracker_run_id"] == "older-run"
    original = index.list_runs

    def capped(*args, **kwargs):
        return original(*args, **kwargs)[:1]

    monkeypatch.setattr(index, "list_runs", capped)
    query = {"workload_id": wid}
    doc = _tool(client, "get_evaluation", query)
    assert doc["tracker_run_id"] == "older-run" and doc["live_metrics"]["aime25"]["score"] == 0.75
    assert doc["missing_benchmarks"] == ["gpqa_diamond"] and "irrelevant" not in str(doc)
    assert doc["next_action"] == {"tool": "get_run_metrics", "arguments": {**SCOPE, "run_id": "older-run"}}
    second = _tool(client, "get_evaluation", {"workload_id": other})
    metric = "eval/aime25/avg_at_k"
    comparison = {"run_ids": [doc["tracker_run_id"], second["tracker_run_id"]], "keys": [metric]}
    values = _tool(client, "compare_runs", comparison)["metrics"][metric]["values"]
    assert values["older-run"]["latest"] == 0.75 and values["other-run"]["latest"] == 0.5
    _tool(client, "compare_runs", comparison, user="carol", error=403)
    private = _tool(client, "get_evaluation", query, user="carol")
    assert private["tracker_run_id"] is None and private["live_metrics"] == {}
    assert private["missing_benchmarks"] == ["aime25", "gpqa_diamond"]
    client.app.state.tracking_transport = httpx.MockTransport(lambda req: httpx.Response(503))
    down = _tool(client, "get_evaluation", query)
    assert down["tracker"] == "unavailable" and down["state"] == doc["state"] and down["live_metrics"] == {}


def _record_scores(tmp_path, index, wid, *, run_id="eval-run", attempt=1, score=0.75, summary=False, benchmark="aime25"):
    root = LocalTrackingStore(tmp_path / "runs")
    run = track.start(
        "evaluation",
        run_id=run_id,
        store=LocalTrackingStore(tmp_path / "runs" / ORG / PROJECT),
        owner="bob",
        visibility="private",
        environment={"EYVAN_WORKLOAD_ID": wid, "EYVAN_ATTEMPT": str(attempt)},
        spill_dir=tmp_path / "spill",
    )
    metrics = {f"eval/{benchmark}/avg_at_k": score}
    if summary:
        run.summary(**metrics)
    else:
        run.log(metrics, step=1)
    run.finish()
    index.scan(root)


def _evaluation_generation(service, wid, *, generation, attempt, topology_generation=None, topology_attempt=None):
    async def record():
        async with service.repository.transaction() as tx:
            wl = await tx.get_workload(wid)
            await tx.put_workload(wl.model_copy(update={"generation": generation, "attempt": attempt}))
            if topology_generation is not None:
                await tx.put_workload_topology(
                    rec.WorkloadAttemptTopology.freeze(
                        workload_id=wid,
                        attempt=topology_attempt or attempt,
                        generation=topology_generation,
                        cells=[
                            rec.WorkloadTopologyCell(
                                cell_id="eval-cell", generation=1, runtime_process_count=1, global_rank_offset=0
                            )
                        ],
                    )
                )

    asyncio.run(record())


def _assert_evaluation_scores(client, wid, *, run_id=None, score=0.75, generation=None):
    response = client.get(f"/api/v1/evaluations/{wid}", params=SCOPE, headers=_auth("bob"))
    assert response.status_code == 200, response.text
    mcp = _tool(client, "get_evaluation", {"workload_id": wid})
    listing = client.get("/api/v1/evaluations", params=SCOPE, headers=_auth("bob"))
    assert listing.status_code == 200, listing.text
    listed = next(row for row in listing.json()["items"] if row["workload_id"] == wid)
    for doc in (response.json(), mcp, listed):
        assert doc["tracker_run_id"] == run_id
        if run_id is None:
            assert doc["live_metrics"] == {} and doc["tracker_run_status"] is None
            assert not doc.get("raw_metrics")
        else:
            assert doc["live_metrics"]["aime25"]["score"] == score
    if generation is not None:
        assert response.json()["generation"] == mcp["generation"] == generation
    assert mcp["missing_benchmarks"] == (["gpqa_diamond"] if run_id else ["aime25", "gpqa_diamond"])
    assert mcp["next_action"] == (
        {"tool": "get_run_metrics", "arguments": {**SCOPE, "run_id": run_id}}
        if run_id
        else {"tool": "diagnose_workload", "arguments": {**SCOPE, "workload_id": wid}}
    )


def test_retry_does_not_relabel_visible_legacy_scores_as_current(tmp_path):
    root = LocalTrackingStore(tmp_path / "runs")
    client, _, index = _build_env(tmp_path, tracker_store=root, ref_resolver=lambda repo, ref: SHA_MAIN)
    wid = _start(client)["workload_id"]
    _record_scores(tmp_path, index, wid, summary=True)
    _assert_evaluation_scores(client, wid, run_id="eval-run", generation=1)
    _tool(client, "cancel_workload", {"workload_id": wid, "idempotency_key": "stop", "cascade": False})
    _tool(
        client,
        "retry_workload",
        {"workload_id": wid, "idempotency_key": "retry", "confirm": True, "expected_generation": 1, "mode": "fresh"},
    )
    _assert_evaluation_scores(client, wid, generation=2)


@pytest.mark.parametrize(
    "generation,attempt,tracker_attempt,topology_generation,accepted",
    [
        (1, 0, 1, None, True),  # Existing producer: no generation field, first-attempt summary is usable.
        (1, 0, 2, None, False),
        (2, 1, 1, 1, False),  # Requeue advances generation without advancing attempt.
        (2, 2, 2, None, False),  # Numeric equality is not a generation binding.
        (2, 2, 1, 1, False),
        (2, 2, 2, 2, True),
        (3, 2, 2, 3, True),  # A frozen topology binds distinct generation/attempt counters.
        (3, 3, 2, 3, False),  # A prior attempt is not current even within the same generation.
    ],
)
def test_scores_require_single_current_attempt_evidence(
    tmp_path, generation, attempt, tracker_attempt, topology_generation, accepted
):
    root = LocalTrackingStore(tmp_path / "runs")
    client, service, index = _build_env(tmp_path, tracker_store=root, ref_resolver=lambda repo, ref: SHA_MAIN)
    wid = _start(client)["workload_id"]
    _record_scores(tmp_path, index, wid, attempt=tracker_attempt)
    _evaluation_generation(
        service,
        wid,
        generation=generation,
        attempt=attempt,
        topology_generation=topology_generation,
        topology_attempt=tracker_attempt,
    )
    _assert_evaluation_scores(client, wid, run_id="eval-run" if accepted else None, generation=generation)
    private = _tool(client, "get_evaluation", {"workload_id": wid}, user="carol")
    assert private["tracker_run_id"] is None and private["live_metrics"] == {}


def test_retry_with_unattributed_score_waits_for_matching_writer_start(tmp_path):
    root = LocalTrackingStore(tmp_path / "runs")
    client, service, index = _build_env(tmp_path, tracker_store=root, ref_resolver=lambda repo, ref: SHA_MAIN)
    receipt = _start(client)
    wid = receipt["workload_id"]
    _evaluation_generation(service, wid, generation=3, attempt=2, topology_generation=3)
    _record_scores(tmp_path, index, wid, attempt=2)
    path = f"{ORG}/{PROJECT}/eval-run"
    name = SegmentName(2, 0, "aaaaaaaaaaaa", 1).filename
    score = {"step": 100, "t": 200, "v": {"eval/aime25/avg_at_k": 0.01}}
    root.put(f"{path}/scalars/{name}", encode_segment([score]))
    assert index.scan(root).errors == 0
    _assert_evaluation_scores(client, wid, generation=3)
    _assert_launch_run(client, receipt, None)

    start = {"op": "start", "t": 100, "workload_id": wid, "owner": "bob", "visibility": "private"}
    root.put(f"{path}/meta/{name}", encode_segment([start]))
    assert index.scan(root).errors == 0
    _assert_evaluation_scores(client, wid, run_id="eval-run", score=0.01, generation=3)


def test_same_attempt_shared_run_cannot_publish_another_workloads_scores(tmp_path):
    root = LocalTrackingStore(tmp_path / "runs")
    client, _, index = _build_env(tmp_path, tracker_store=root, ref_resolver=lambda repo, ref: SHA_MAIN)
    first = _start(client)
    second = _start(client, key="another")
    _record_scores(tmp_path, index, first["workload_id"])
    _record_scores(tmp_path, index, second["workload_id"], summary=True, benchmark="gpqa_diamond", score=0.01)
    for receipt in (first, second):
        _assert_evaluation_scores(client, receipt["workload_id"], generation=1)
        _assert_launch_run(client, receipt, None)


def _assert_launch_run(client, receipt, expected):
    path = f"/api/v1/workflows/{receipt['workflow_id']}"
    for suffix, key in (("/launches", "launches"), ("", "recent_launches")):
        response = client.get(path + suffix, headers=_auth("bob"))
        assert response.status_code == 200, response.text
        (row,) = response.json()[key]
        assert row["launch"]["workload_id"] == receipt["workload_id"]
        assert row["tracker_run_id"] == expected
        if expected is None:
            assert row["tracker_run_status"] is None and row["tracker_metrics"] is None
        else:
            assert row["tracker_metrics"]["eval/aime25/avg_at_k"] == 0.75


def test_bridge_cannot_bypass_evaluation_projection_through_launches(tmp_path):
    root = LocalTrackingStore(tmp_path / "runs")
    client, _, index = _build_env(tmp_path, tracker_store=root, ref_resolver=lambda repo, ref: SHA_MAIN)
    receipt = _start(client)
    wid = receipt["workload_id"]
    marker = "producer-private-marker"
    _record_scores(tmp_path, index, wid, summary=True, score=marker)
    curated = _tool(client, "get_evaluation", {"workload_id": wid})
    assert curated["tracker_run_id"] == "eval-run" and marker not in str(curated)
    workflow = f"/api/v1/workflows/{receipt['workflow_id']}"
    for path in ("/api/v1/evaluations", f"/api/v1/evaluations/{wid}", workflow, f"{workflow}/launches"):
        response = client.get(path, params=SCOPE, headers=_auth("bob"))
        assert response.status_code == 200 and marker in response.text, path
        denied = _tool(client, "eyvan_api_get", {"path": path, "query": SCOPE}, error=403)
        assert marker not in str(denied)


def test_reused_run_never_promotes_old_summary_or_sparse_metrics(tmp_path):
    root = LocalTrackingStore(tmp_path / "runs")
    client, service, index = _build_env(tmp_path, tracker_store=root, ref_resolver=lambda repo, ref: SHA_MAIN)
    wid = _start(client)["workload_id"]
    _record_scores(tmp_path, index, wid, summary=True, benchmark="gpqa_diamond")
    _record_scores(tmp_path, index, wid, benchmark="gpqa_diamond")
    _record_scores(tmp_path, index, wid, attempt=2, score=0.25)
    detail = index.run_detail(ORG, PROJECT, "eval-run")
    assert detail["attempts"] == 2
    assert detail["summary"]["eval/gpqa_diamond/avg_at_k"] == 0.75
    assert detail["latest_metrics"]["eval/gpqa_diamond/avg_at_k"] == 0.75
    assert detail["latest_metrics"]["eval/aime25/avg_at_k"] == 0.25
    _evaluation_generation(service, wid, generation=2, attempt=2, topology_generation=2)
    _assert_evaluation_scores(client, wid, generation=2)


@pytest.mark.parametrize("current", [False, True])
def test_ambiguous_runs_are_not_resolved_by_recency(tmp_path, current):
    root = LocalTrackingStore(tmp_path / "runs")
    client, service, index = _build_env(tmp_path, tracker_store=root, ref_resolver=lambda repo, ref: SHA_MAIN)
    wid = _start(client)["workload_id"]
    if current:
        _evaluation_generation(service, wid, generation=3, attempt=2, topology_generation=3)
    for rid in ("first", "second"):
        _record_scores(tmp_path, index, wid, run_id=rid, attempt=2 if current else 1)
    _assert_evaluation_scores(client, wid)


def test_unique_current_run_wins_over_newer_stale_run(tmp_path):
    root = LocalTrackingStore(tmp_path / "runs")
    client, service, index = _build_env(tmp_path, tracker_store=root, ref_resolver=lambda repo, ref: SHA_MAIN)
    receipt = _start(client)
    wid = receipt["workload_id"]
    _evaluation_generation(service, wid, generation=3, attempt=2, topology_generation=3)
    _record_scores(tmp_path, index, wid, run_id="current", attempt=2)
    _record_scores(tmp_path, index, wid, run_id="stale", attempt=1, score=0.01)
    assert index.list_runs(ORG, PROJECT, workload_id=wid)[0]["run_id"] == "stale"
    _assert_evaluation_scores(client, wid, run_id="current", generation=3)
    _assert_launch_run(client, receipt, "current")
    _record_scores(tmp_path, index, wid, run_id="competing", attempt=2, score=0.99)
    _assert_launch_run(client, receipt, None)


@pytest.mark.parametrize(
    "fields",
    [
        {"run_id": "another-run"},
        {"workload_id": "wl_another"},
        {"org_id": "another-org"},
        {"project_id": "another-project"},
        {"owner": "alice", "visibility": "private"},
        {"attempts": True},
        {"attempts": 2},
        {"attempt_list": []},
        {"attempt_list": [{"attempt": True}]},
        {"attempt_list": [{"attempt": "1"}]},
        {"attempt_list": [{"attempt": 0}]},
        {"generation": 2},
        {"generation": True},
        {"attempt_list": [{"attempt": 1, "generation": 2}]},
    ],
)
def test_tracker_detail_must_confirm_scope_visibility_and_unambiguous_attempt(tmp_path, monkeypatch, fields):
    root = LocalTrackingStore(tmp_path / "runs")
    client, _, index = _build_env(tmp_path, tracker_store=root, ref_resolver=lambda repo, ref: SHA_MAIN)
    wid = _start(client)["workload_id"]
    _record_scores(tmp_path, index, wid)
    original = index.run_detail

    def conflicting(*args, **kwargs):
        return {**original(*args, **kwargs), **fields}

    monkeypatch.setattr(index, "run_detail", conflicting)
    _assert_evaluation_scores(client, wid, generation=1)


@pytest.mark.parametrize("fields", [None, {"attempts": 2}, {"attempt_list": []}, {"attempt_list": [{"attempt": True}]}])
def test_unreadable_candidate_cannot_be_ignored_to_claim_a_unique_current_run(tmp_path, monkeypatch, fields):
    root = LocalTrackingStore(tmp_path / "runs")
    client, service, index = _build_env(tmp_path, tracker_store=root, ref_resolver=lambda repo, ref: SHA_MAIN)
    wid = _start(client)["workload_id"]
    _evaluation_generation(service, wid, generation=3, attempt=2, topology_generation=3)
    for rid in ("current", "unreadable"):
        _record_scores(tmp_path, index, wid, run_id=rid, attempt=2)
    original = index.run_detail

    def disappearing(org, project, rid):
        detail = original(org, project, rid)
        return (None if fields is None else {**detail, **fields}) if rid == "unreadable" else detail

    monkeypatch.setattr(index, "run_detail", disappearing)
    _assert_evaluation_scores(client, wid, generation=3)


def test_current_scores_need_frozen_evidence_not_a_tracker_generation_annotation(tmp_path, monkeypatch):
    root = LocalTrackingStore(tmp_path / "runs")
    client, service, index = _build_env(tmp_path, tracker_store=root, ref_resolver=lambda repo, ref: SHA_MAIN)
    wid = _start(client)["workload_id"]
    _evaluation_generation(service, wid, generation=2, attempt=2)
    _record_scores(tmp_path, index, wid, attempt=2)
    original = index.run_detail
    monkeypatch.setattr(index, "run_detail", lambda *a, **kw: {**original(*a, **kw), "generation": 2})
    _assert_evaluation_scores(client, wid, generation=2)


@pytest.mark.parametrize("last_attempt", [2, 3])
def test_only_provably_obsolete_multi_attempt_run_can_be_disregarded(tmp_path, last_attempt):
    root = LocalTrackingStore(tmp_path / "runs")
    client, service, index = _build_env(tmp_path, tracker_store=root, ref_resolver=lambda repo, ref: SHA_MAIN)
    wid = _start(client)["workload_id"]
    _evaluation_generation(service, wid, generation=3, attempt=3, topology_generation=3)
    _record_scores(tmp_path, index, wid, run_id="current", attempt=3)
    for attempt in (1, last_attempt):
        _record_scores(tmp_path, index, wid, run_id="mixed", attempt=attempt, score=0.01)
    _assert_evaluation_scores(client, wid, run_id="current" if last_attempt == 2 else None, generation=3)


def test_saturated_project_falls_back_to_bounded_authorized_workload_queries(tmp_path, monkeypatch):
    root = LocalTrackingStore(tmp_path / "runs")
    client, _, index = _build_env(tmp_path, tracker_store=root, ref_resolver=lambda repo, ref: SHA_MAIN)
    wid = _start(client)["workload_id"]
    _record_scores(tmp_path, index, wid)
    original = index.list_runs
    queries = []

    def saturated(*args, **kwargs):
        queries.append(kwargs.get("workload_id"))
        if kwargs.get("workload_id"):
            return original(*args, **kwargs)
        return [{"run_id": f"other-{i}", "workload_id": "other"} for i in range(500)]

    monkeypatch.setattr(index, "list_runs", saturated)

    def listing(user):
        queries.clear()
        return client.get("/api/v1/evaluations", params=SCOPE, headers=_auth(user)).json()["items"]

    assert listing("bob")[0]["live_metrics"]["aime25"]["score"] == 0.75
    assert queries == [None, wid]
    assert listing("carol")[0]["tracker_run_id"] is None
    assert queries == [None, wid]
    _start(client, key="second")
    monkeypatch.setattr(workflow_routes, "_EVALUATION_LIST_TRACKER_BUDGET", 2)
    items = listing("bob")
    assert len(queries) == 2
    assert len(items) == 2 and items[1]["tracker"] == "unavailable"


def test_saturated_tracker_page_cannot_prove_unique_evaluation_binding(tmp_path, monkeypatch):
    root = LocalTrackingStore(tmp_path / "runs")
    client, _, index = _build_env(tmp_path, tracker_store=root, ref_resolver=lambda repo, ref: SHA_MAIN)
    wid = _start(client)["workload_id"]
    _record_scores(tmp_path, index, wid)
    original = index.list_runs

    def full_page(*args, **kwargs):
        (run,) = original(*args, **kwargs)
        # Older trackers may ignore the workload filter; completeness is checked before local filtering.
        return [run, *[{**run, "run_id": f"other-{i}", "workload_id": "other"} for i in range(499)]]

    monkeypatch.setattr(index, "list_runs", full_page)
    _assert_evaluation_scores(client, wid, generation=1)
    listed = client.get("/api/v1/evaluations", params=SCOPE, headers=_auth("bob")).json()["items"]
    assert listed[0]["tracker"] == "unavailable"
