# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Exercise the MCP HTTP boundary against the real workflow and evaluation services."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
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
from test_mcp_server import _call, _rpc
from test_workflow_service_and_api import _sft_config

import eyvan.track as track
from eyvan import records as rec
from eyvan.server.service._control_plane import shared as s
from eyvan.track._store import LocalTrackingStore

SCOPE = {"org_id": ORG, "project_id": PROJECT}
CONFIRMED = {"confirm": True, "idempotency_key": "caller-key"}


@pytest.fixture
def http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("HOME", str(tmp_path))
    client, _, _ = _build_env(tmp_path, ref_resolver=lambda repo, ref: SHA_MAIN)
    return client


def _training(http: TestClient) -> str:
    response = http.post(
        "/api/v1/workflows",
        headers=_auth("alice"),
        json={
            **SCOPE,
            "name": "test-sft",
            "visibility": "team",
            "elarge_config": _sft_config(),
            "runtime": {"install_mode": "preinstalled"},
            "hardware": {"fleet": "main", "shape": "v5p-16", "pods": 1},
        },
    )
    assert response.status_code == 201, response.text
    return response.json()["workflow"]["id"]


def _jobs(http: TestClient) -> list[dict]:
    response = http.get("/api/v1/workloads", params=SCOPE, headers=_auth("alice"))
    assert response.status_code == 200, response.text
    return response.json()


def _tool(http: TestClient, name: str, args: dict, *, user: str = "bob", error: int | None = None) -> dict:
    failed, result = _call(http, name, args, headers=_auth(user))
    assert failed is (error is not None), result
    if error is not None:
        assert result["status"] == error, result
    return result


def test_catalog_and_scoped_evaluation_receipt(http: TestClient) -> None:
    catalog = _tool(http, "list_benchmarks", {}, user="carol")
    assert "aime25" in {item["id"] for item in catalog["benchmarks"]}
    _tool(http, "list_benchmarks", SCOPE, user="outsider", error=403)
    source = _create_serve_workflow(http)["workflow"]["id"]
    spec = {"inference_workflow_id": source, "inference_version": 1, "benchmarks": ["aime25"], "save_as_workflow": True}
    args = {**CONFIRMED, "spec": spec}
    _tool(http, "start_evaluation", args, user="carol", error=403)
    _tool(http, "start_evaluation", {**args, "spec": {**spec, "inference_version": 2}}, error=409)
    receipt = _tool(http, "start_evaluation", args)
    assert receipt["replayed"] is False and receipt["benchmarks"] == ["aime25"]
    assert receipt["inference_version"] == 1 and receipt["inference_workflow_id"] == source
    assert _tool(http, "start_evaluation", args) == {**receipt, "replayed": True}
    _tool(http, "start_evaluation", {**args, "spec": {**spec, "benchmarks": ["gpqa_diamond"]}}, error=409)
    (job,) = _jobs(http)
    assert job["created_by"] == "bob" and job["id"] == receipt["workload_id"]
    assert job["spec"]["metadata"]["eyvan.workflow_launch_id"] == receipt["launch_id"]
    assert job["spec"]["metadata"]["eyvan.workflow_id"] == receipt["workflow_id"]
    query = {"workload_id": job["id"]}
    detail = _tool(http, "get_evaluation", query)
    assert detail["workload_id"] == job["id"] and detail["benchmarks"] == ["aime25"]
    assert detail["live_metrics"] == {} and detail["tracker_run_id"] is None
    assert detail["tracker"] == "unconfigured"
    assert "file:///" not in str([detail, receipt]) and "execution" not in receipt
    _tool(http, "get_evaluation", {**SCOPE, **query}, user="outsider", error=403)
    _tool(http, "get_evaluation", query, user="outsider", error=404)


def test_tracker_metrics_respect_visibility(tmp_path: Path) -> None:
    root = LocalTrackingStore(tmp_path / "runs")
    client, _, index = _build_env(tmp_path, tracker_store=root, ref_resolver=lambda repo, ref: SHA_MAIN)
    assert index is not None
    source = _create_serve_workflow(client)["workflow"]["id"]
    spec = {"inference_workflow_id": source, "inference_version": 1, "benchmarks": ["aime25"]}
    receipt = _tool(client, "start_evaluation", {**CONFIRMED, "spec": spec})
    assert receipt["workflow_id"] is receipt["launch_id"] is None
    wid = receipt["workload_id"]
    run = track.start(
        "private-eval",
        run_id=wid,
        store=LocalTrackingStore(tmp_path / "runs" / ORG / PROJECT),
        owner="bob",
        visibility="private",
        environment={"EYVAN_WORKLOAD_ID": wid},
        spill_dir=tmp_path / "spill",
    )
    run.log({"eval/aime25/avg_at_k": 0.75, "unrelated": 99}, step=1)
    run.finish()
    index.scan(root)
    query = {"workload_id": wid}
    observed = _tool(client, "get_evaluation", query)
    assert observed["tracker_run_id"] == wid and observed["live_metrics"]["aime25"]["score"] == 0.75
    assert "unrelated" not in str(observed)
    private = _tool(client, "get_evaluation", query, user="carol")
    assert private["tracker_run_id"] is None and private["live_metrics"] == {}


def test_live_endpoint_only_accepts_secret_references(http: TestClient) -> None:
    endpoint = {"openai_url": "https://example.test/v1", "served_model": "Qwen/Qwen3-32B"}
    spec = {"benchmarks": ["aime25"], "fleet": "main", "shape": "v5p-16", "runtime": {"install_mode": "preinstalled"}}
    for extra in (
        {"live_endpoint": {**endpoint, "api_key_secret_mount": "plaintext"}},
        {"live_endpoint": {**endpoint, "openai_url": "https://example.test/v1?token=plaintext"}},
        {"runtime": {"install_mode": "custom_setup", "custom_setup_script": "export API_KEY=plaintext"}},
    ):
        args = {**CONFIRMED, "spec": {**spec, "live_endpoint": endpoint, **extra}}
        assert "plaintext" not in str(_tool(http, "start_evaluation", args, error=400))
    assert not _jobs(http)
    uri = "file:///run/secrets/acme-research/esurge-key"
    http.app.state.service.approved_evaluation_endpoints = frozenset({(ORG, PROJECT, endpoint["openai_url"], uri)})
    spec["live_endpoint"] = {**endpoint, "api_key_secret_mount": uri}
    receipt = _tool(http, "start_evaluation", {**CONFIRMED, "spec": spec})
    assert uri not in str(receipt)
    (job,) = _jobs(http)
    assert job["spec"]["secret_mounts"] == {"EVAL_API_KEY": uri}
    assert _operation_target(http, "start_evaluation") == {"workload_id": job["id"], "state": job["state"]}


@pytest.mark.parametrize("mislabel", [False, True])
def test_training_recipe_is_not_a_trained_model(http: TestClient, mislabel: bool) -> None:
    wid = _training(http)
    if mislabel:
        response = http.patch(
            f"/api/v1/workflows/{wid}", headers=_auth("alice"), json={"expected_version": 1, "mode": "serve"}
        )
        assert response.status_code == 200, response.text
    spec = {"inference_workflow_id": wid, "benchmarks": ["aime25"]}
    err = _tool(http, "start_evaluation", {**CONFIRMED, "spec": spec}, error=400)
    assert "training" in err["error"]
    response = http.post("/api/v1/workflows/eval-kickoff", headers=_auth("bob"), json={**SCOPE, **spec})
    assert response.status_code == 400, response.text
    assert not _jobs(http)


def test_preview_and_pinned_launch(http: TestClient) -> None:
    wid = _training(http)
    inputs = {"workflow_id": wid, "overrides": {"name": "rerun", "config_overrides": {"trainer.learning_rate": 1e-5}}}
    preview = _tool(http, "preview_workflow", inputs, user="carol")
    assert preview["revision"] == 1 and preview["name"] == "rerun"
    assert preview["hardware"]["shape"] == "v5p-16" and "train" in preview["actions"]
    assert _jobs(http) == []
    args = {**inputs, **CONFIRMED, "revision": preview["revision"]}
    _tool(http, "launch_workflow", args, user="carol", error=403)
    _tool(http, "launch_workflow", {**inputs, **CONFIRMED}, error=400)
    for bad in (True, 0, -1, "1", 1.0):
        _tool(http, "launch_workflow", {**args, "revision": bad}, error=400)
    for invalid in ({"pods": 257}, {"version": 1}, {"unexpected": True}):
        _tool(http, "launch_workflow", {**args, "overrides": invalid}, error=400)
    receipt = _tool(http, "launch_workflow", args)
    assert receipt["replayed"] is False and receipt["workflow_id"] == wid and receipt["revision"] == 1
    assert _tool(http, "launch_workflow", args) == {**receipt, "replayed": True}
    _tool(http, "launch_workflow", {**args, "overrides": {"pods": 2}}, error=409)
    (job,) = _jobs(http)
    assert job["id"] == receipt["workload_id"] and job["created_by"] == "bob"
    assert receipt["launch_id"] == job["spec"]["metadata"]["eyvan.workflow_launch_id"]
    _tool(http, "get_evaluation", {"workload_id": job["id"]}, error=404)


@pytest.mark.parametrize("evaluate", [False, True])
def test_omitting_an_explicit_name_is_not_a_replay(http: TestClient, evaluate: bool) -> None:
    if evaluate:
        source = _create_serve_workflow(http)["workflow"]["id"]
        tool = "start_evaluation"
        args = {**CONFIRMED, "spec": {"inference_workflow_id": source, "inference_version": 1, "benchmarks": ["aime25"]}}
        named = {**args, "spec": {**args["spec"], "name": "deliberate"}}
    else:
        source = _training(http)
        tool = "launch_workflow"
        args = {**CONFIRMED, "workflow_id": source, "revision": 1}
        named = {**args, "overrides": {"name": "deliberate"}}
    first = _tool(http, tool, named)
    _tool(http, tool, args, error=409)
    assert _tool(http, tool, named) == {**first, "replayed": True}
    assert len(_jobs(http)) == 1


@pytest.mark.parametrize("evaluate", [False, True])
def test_default_name_does_not_break_receipt_when_source_is_renamed(http: TestClient, evaluate: bool) -> None:
    if evaluate:
        source = _create_serve_workflow(http)["workflow"]["id"]
        tool = "start_evaluation"
        args = {**CONFIRMED, "spec": {"inference_workflow_id": source, "inference_version": 1, "benchmarks": ["aime25"]}}
    else:
        source = _training(http)
        tool = "launch_workflow"
        args = {**CONFIRMED, "workflow_id": source, "revision": 1}
    first = _tool(http, tool, args)
    changed = http.patch(f"/api/v1/workflows/{source}", headers=_auth("alice"), json={"name": "renamed"})
    assert changed.status_code == 200 and changed.json()["workflow"]["latest_version"] == 1, changed.text
    assert _tool(http, tool, args) == {**first, "replayed": True}
    assert len(_jobs(http)) == 1


def test_pinned_retry_after_update_is_replay_only(http: TestClient) -> None:
    wid = _training(http)
    args = {**CONFIRMED, "workflow_id": wid, "revision": 1, "overrides": {"name": "reviewed"}}
    original = _tool(http, "launch_workflow", args)
    path = f"/api/v1/workflows/{wid}"
    updated = http.patch(
        path, headers=_auth("alice"), json={"expected_version": 1, "elarge_config": _sft_config(lr=3e-5)}
    )
    assert updated.status_code == 200, updated.text
    assert _tool(http, "preview_workflow", {"workflow_id": wid})["revision"] == 2
    rest = http.post(
        f"{path}/launch",
        headers={**_auth("bob"), "Idempotency-Key": args["idempotency_key"]},
        json={**SCOPE, **args["overrides"], "version": 1},
    )
    assert rest.headers.get("Idempotent-Replay") == "true", rest.text
    assert rest.json()["launch"]["id"] == original["launch_id"]
    assert _tool(http, "launch_workflow", args) == {**original, "replayed": True}
    for change in ({"idempotency_key": "unused"}, {"overrides": {"name": "different"}}, {"revision": 2}):
        _tool(http, "launch_workflow", {**args, **change}, error=409)
    _tool(http, "launch_workflow", args, user="alice", error=409)
    _tool(http, "launch_workflow", args, user="carol", error=403)
    archived = http.patch(path, headers=_auth("alice"), json={"archived": True})
    assert archived.status_code == 200, archived.text
    _tool(http, "launch_workflow", args, error=409)
    (job,) = _jobs(http)
    assert job["id"] == original["workload_id"] and job["spec"]["metadata"]["eyvan.workflow_version"] == "1"


@pytest.mark.parametrize("explicit", [True, False])
def test_evaluation_retry_after_source_advance(http: TestClient, explicit: bool) -> None:
    source = _create_serve_workflow(http)["workflow"]["id"]
    spec = {"inference_workflow_id": source, "benchmarks": ["aime25"]}
    if explicit:
        spec["inference_version"] = 1
    args = {**CONFIRMED, "spec": spec}
    if explicit:
        original = _tool(http, "start_evaluation", args)
    else:
        # A previous REST client could omit the pin. Its durable key must still replay, not resubmit.
        response = http.post(
            "/api/v1/workflows/eval-kickoff",
            json=SCOPE | spec,
            headers={**_auth("bob"), "Idempotency-Key": args["idempotency_key"]},
        )
        assert response.status_code == 201, response.text
        original = _tool(http, "start_evaluation", args)
        assert original["replayed"] and original["workload_id"] == response.json()["workload"]["id"]
    config = _serve_config()
    config["esurge"]["runtime"]["max_num_seqs"] = 24
    updated = http.patch(
        f"/api/v1/workflows/{source}", headers=_auth("alice"), json={"expected_version": 1, "elarge_config": config}
    )
    assert updated.status_code == 200 and updated.json()["workflow"]["latest_version"] == 2, updated.text
    fresh = {"inference_workflow_id": source, "benchmarks": ["aime25"]}
    _tool(http, "start_evaluation", {**args, "spec": fresh, "idempotency_key": "unpinned"}, error=400)
    assert _tool(http, "start_evaluation", args) == {**original, "replayed": True}
    if explicit:
        # Dropping the reviewed pin changes the requested model to the new latest revision.
        unpinned = {k: v for k, v in spec.items() if k != "inference_version"}
        _tool(http, "start_evaluation", {**args, "spec": unpinned}, error=409)
    _tool(http, "start_evaluation", {**args, "spec": {**spec, "inference_version": 2}}, error=409)
    _tool(
        http, "start_evaluation", {**args, "spec": {**spec, "inference_version": 1}, "idempotency_key": "new"}, error=409
    )
    _tool(http, "start_evaluation", args, user="alice", error=409)
    assert len(_jobs(http)) == 1


def test_workflow_advance_during_admission_creates_no_job(http: TestClient, monkeypatch) -> None:
    wid = _training(http)
    service = http.app.state.service
    render = service._wf_render_plan

    async def concurrent_update(*args, **kwargs):
        inputs = await render(*args, **kwargs)
        updated = http.patch(
            f"/api/v1/workflows/{wid}",
            headers=_auth("alice"),
            json={"expected_version": 1, "elarge_config": _sft_config(lr=3e-5)},
        )
        assert updated.status_code == 200
        return inputs

    monkeypatch.setattr(service, "_wf_render_plan", concurrent_update)
    _tool(http, "launch_workflow", {**CONFIRMED, "workflow_id": wid, "revision": 1}, error=409)
    assert _jobs(http) == []


def test_stale_preview_and_deployment_refused(http: TestClient) -> None:
    wid = _training(http)
    inputs = {"workflow_id": wid}
    preview = _tool(http, "preview_workflow", inputs)
    updated = http.patch(
        f"/api/v1/workflows/{wid}",
        headers=_auth("alice"),
        json={"expected_version": 1, "elarge_config": _sft_config(lr=3e-5)},
    )
    assert updated.status_code == 200, updated.text
    stale = {**CONFIRMED, **inputs, "revision": preview["revision"]}
    _tool(http, "launch_workflow", stale, error=409)
    overrides = {"config_overrides": {"actions": ["train", {"serve": {"port": 9090}}]}}
    _tool(http, "launch_workflow", {**CONFIRMED, **inputs, "revision": 2, "overrides": overrides}, error=400)
    source = _create_serve_workflow(http)["workflow"]["id"]
    _tool(http, "launch_workflow", {**CONFIRMED, "workflow_id": source, "revision": 1}, error=400)
    assert not _jobs(http)


def test_actions_reject_missing_consent_scope_mismatch_and_inline_secrets(http: TestClient) -> None:
    training = {"workflow_id": _training(http), "revision": 1}
    source = _create_serve_workflow(http, visibility="private")["workflow"]["id"]
    spec = {"inference_workflow_id": source, "benchmarks": ["aime25"]}
    _tool(http, "start_evaluation", {**CONFIRMED, "spec": spec}, error=404)
    for tool, base in (("launch_workflow", training), ("start_evaluation", {"spec": spec})):
        for consent in (
            {"confirm": True},
            {"idempotency_key": "x"},
            {**CONFIRMED, "confirm": 1},
            {**CONFIRMED, "confirm": False},
            {**CONFIRMED, "idempotency_key": " "},
        ):
            _tool(http, tool, {**base, **consent}, user="alice", error=400)
    for overrides in ({"project_id": "other"}, {"version": True}, {"config_overrides": {"model.api_key": "plaintext"}}):
        args = {**training, **CONFIRMED, "overrides": overrides}
        assert "plaintext" not in str(_tool(http, "launch_workflow", args, error=400))
    for extra in ({"org_id": "other"}, {"secret_mounts_override": {"HF_TOKEN": "plaintext"}}):
        args = {**CONFIRMED, "spec": {**spec, **extra}}
        assert "plaintext" not in str(_tool(http, "start_evaluation", args, user="alice", error=400))
    assert not _jobs(http)


def _lost_response_launch(http: TestClient, kind: str) -> tuple[str, str, dict]:
    if kind == "workflow":
        source = _training(http)
        operation = "launch_workflow"
        args = {"workflow_id": source, "revision": 1}
    else:
        source = _create_serve_workflow(http)["workflow"]["id"]
        operation = "start_evaluation"
        args = {
            "spec": {
                "inference_workflow_id": source,
                "inference_version": 1,
                "benchmarks": ["aime25"],
                "save_as_workflow": kind == "saved_evaluation",
            }
        }
    return operation, source, _tool(http, operation, {**CONFIRMED, **args})


def _operation_target(http: TestClient, operation: str, *, user: str = "bob", key: str = "caller-key"):
    async def lookup():
        service = http.app.state.service
        async with s.read_view(service.repository) as tx:
            return await service._workflow_operation_target(
                tx, _TestVerifier._PRINCIPALS[user], ORG, PROJECT, operation, key
            )

    return asyncio.run(lookup())


@pytest.mark.parametrize("kind", ["workflow", "evaluation", "saved_evaluation"])
def test_lost_response_mcp_receipt_contract(http: TestClient, kind: str) -> None:
    tools = _rpc(http, "tools/list", {}, headers=_auth("bob")).json()["result"]["tools"]
    assert "get_operation_receipt" in {tool["name"] for tool in tools}
    operation, source, receipt = _lost_response_launch(http, kind)
    query = {"operation": operation, "idempotency_key": "caller-key"}
    committed = _tool(http, "get_operation_receipt", query)
    assert committed == {"status": "committed", "operation": operation, **_operation_target(http, operation)}
    missing = _tool(http, "get_operation_receipt", {**query, "idempotency_key": "not-admitted"})
    peer = _tool(http, "get_operation_receipt", query, user="alice")
    hidden = http.patch(f"/api/v1/workflows/{source}", headers=_auth("alice"), json={"visibility": "private"})
    assert hidden.status_code == 200, hidden.text
    invisible = _tool(http, "get_operation_receipt", query)
    for result in (missing, peer, invisible):
        assert result["status"] == "not_found_or_expired"
        assert not {"workload_id", "workflow_id", "launch_id", "inference_workflow_id"}.intersection(result)
        assert receipt["workload_id"] not in str(result)
    assert len(_jobs(http)) == 1


@pytest.mark.parametrize("kind", ["workflow", "evaluation", "saved_evaluation"])
def test_lost_response_target_is_caller_bound_and_current(http: TestClient, kind: str) -> None:
    operation, source, receipt = _lost_response_launch(http, kind)
    expected = {"workload_id": receipt["workload_id"], "state": _jobs(http)[0]["state"]}
    if kind != "workflow":
        expected["inference_workflow_id"] = source
    if receipt.get("workflow_id"):
        expected.update(workflow_id=receipt["workflow_id"], launch_id=receipt["launch_id"])
    assert _operation_target(http, operation) == expected
    for user in ("alice", "carol", "outsider", "fleet_admin"):
        assert _operation_target(http, operation, user=user) is None
    assert _operation_target(http, operation, key="not-admitted") is None
    other = "start_evaluation" if operation == "launch_workflow" else "launch_workflow"
    assert _operation_target(http, other) is None

    async def finish():
        async with http.app.state.service.repository.transaction() as tx:
            wl = await tx.get_workload(receipt["workload_id"])
            await tx.put_workload(wl.model_copy(update={"state": rec.WorkloadState.SUCCEEDED}))

    asyncio.run(finish())
    assert _operation_target(http, operation) == {**expected, "state": "succeeded"}
    assert len(_jobs(http)) == 1


@pytest.mark.parametrize("kind", ["workflow", "evaluation", "saved_evaluation"])
@pytest.mark.parametrize(
    "defect",
    [
        "missing_receipt",
        "receipt_type",
        "receipt_scope",
        "receipt_operation",
        "receipt_key",
        "missing_workload",
        "workload_id",
        "workload_scope",
        "workload_actor",
        "missing_source",
        "hidden_source",
        "source_scope",
        "missing_revision",
    ],
)
def test_lost_response_target_rejects_missing_or_mismatched_evidence(
    http: TestClient, monkeypatch: pytest.MonkeyPatch, kind: str, defect: str
) -> None:
    operation, source, receipt = _lost_response_launch(http, kind)

    async def lookup():
        service = http.app.state.service
        async with s.read_view(service.repository) as tx:
            durable = "workflow.launch" if kind == "workflow" else "evaluation.kickoff"
            prior = await tx.get_idempotency(s._scope(ORG, PROJECT), durable, "caller-key")
            wl = await tx.get_workload(receipt["workload_id"])
            wf = await tx.get_workflow(source)
            if defect.startswith("receipt_") or defect == "missing_receipt":
                fields = {
                    "receipt_type": "resource_type",
                    "receipt_scope": "scope",
                    "receipt_operation": "operation",
                    "receipt_key": "key",
                }
                value = None if defect == "missing_receipt" else prior.model_copy(update={fields[defect]: "wrong"})
                monkeypatch.setattr(tx, "get_idempotency", AsyncMock(return_value=value))
            elif defect.startswith("workload_") or defect == "missing_workload":
                fields = {"workload_id": "id", "workload_scope": "project_id", "workload_actor": "created_by"}
                value = None if defect == "missing_workload" else wl.model_copy(update={fields[defect]: "wrong"})
                monkeypatch.setattr(tx, "get_workload", AsyncMock(return_value=value))
            elif defect == "missing_revision":
                monkeypatch.setattr(tx, "get_workflow_revision", AsyncMock(return_value=None))
            else:
                original = tx.get_workflow
                changes = (
                    {"visibility": rec.WorkflowVisibility.PRIVATE}
                    if defect == "hidden_source"
                    else {"project_id": "other"}
                )

                async def source_lookup(workflow_id):
                    if workflow_id != source:
                        return await original(workflow_id)
                    return None if defect == "missing_source" else wf.model_copy(update=changes)

                monkeypatch.setattr(tx, "get_workflow", source_lookup)
            return await service._workflow_operation_target(
                tx, _TestVerifier._PRINCIPALS["bob"], ORG, PROJECT, operation, "caller-key"
            )

    assert asyncio.run(lookup()) is None


@pytest.mark.parametrize("kind", ["workflow", "saved_evaluation"])
@pytest.mark.parametrize(
    "defect",
    [
        "missing_launch",
        "launch_actor",
        "launch_scope",
        "launch_workload",
        "launch_workflow",
        "launch_id",
        "missing_target",
        "hidden_target",
        "target_scope",
        "metadata_launch",
        "metadata_version",
    ],
)
def test_lost_response_target_checks_saved_launch_and_target(
    http: TestClient, monkeypatch: pytest.MonkeyPatch, kind: str, defect: str
) -> None:
    operation, _, receipt = _lost_response_launch(http, kind)

    async def lookup():
        service = http.app.state.service
        async with s.read_view(service.repository) as tx:
            launch = await tx.get_workflow_launch_by_workload(receipt["workload_id"])
            wf = await tx.get_workflow(receipt["workflow_id"])
            wl = await tx.get_workload(receipt["workload_id"])
            if defect.startswith("launch_") or defect == "missing_launch":
                fields = {
                    "launch_actor": "launched_by",
                    "launch_scope": "org_id",
                    "launch_workload": "workload_id",
                    "launch_workflow": "workflow_id",
                    "launch_id": "id",
                }
                value = None if defect == "missing_launch" else launch.model_copy(update={fields[defect]: "wrong"})
                monkeypatch.setattr(tx, "get_workflow_launch_by_workload", AsyncMock(return_value=value))
            elif defect.startswith("metadata_"):
                key = "eyvan.workflow_launch_id" if defect == "metadata_launch" else "eyvan.workflow_version"
                spec = wl.spec.model_copy(update={"metadata": {**wl.spec.metadata, key: "wrong"}})
                monkeypatch.setattr(tx, "get_workload", AsyncMock(return_value=wl.model_copy(update={"spec": spec})))
            else:
                original = tx.get_workflow
                changes = (
                    {"owner": "alice", "visibility": rec.WorkflowVisibility.PRIVATE}
                    if defect == "hidden_target"
                    else {"org_id": "other"}
                )

                async def target_lookup(workflow_id):
                    if workflow_id != wf.id:
                        return await original(workflow_id)
                    return None if defect == "missing_target" else wf.model_copy(update=changes)

                monkeypatch.setattr(tx, "get_workflow", target_lookup)
            return await service._workflow_operation_target(
                tx, _TestVerifier._PRINCIPALS["bob"], ORG, PROJECT, operation, "caller-key"
            )

    assert asyncio.run(lookup()) is None
