# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Evaluation previews use real admission inputs without creating a launch or contacting a target."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from test_eval_kickoff_api import ORG, PROJECT, SHA_MAIN, _auth, _build_env, _create_serve_workflow
from test_mcp_server import _rpc
from test_mcp_workflows import CONFIRMED, SCOPE, _jobs, _tool, _training
from test_train_eval_pipeline import pipeline as pipeline

from eyvan.domain.precision import PrecisionEvidence, PrecisionMatrix, PrecisionTarget
from eyvan.records import CrossRegionTransferPolicy, TrainingOutputApproval, WorkloadState
from eyvan.server.service._training_output import manifest_uri

URL = "https://example.test/v1"
REF = "file:///run/secrets/acme-research/esurge-key"
PREVIEW = "/api/v1/workflows/eval-kickoff/preview"
LIVE = {
    "live_endpoint": {"openai_url": URL, "served_model": "lab/model", "api_key_secret_mount": REF},
    "benchmarks": ["aime25"],
    "fleet": "main",
    "shape": "v5p-16",
    "runtime": {"install_mode": "preinstalled"},
}


@pytest.fixture
def http(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return _build_env(tmp_path, ref_resolver=lambda repo, ref: SHA_MAIN)[0]


def _preview(http, spec, **kw):
    return _tool(http, "preview_evaluation", {"spec": spec}, **kw)


def test_rest_preflight_matches_mcp_and_never_admits(http, monkeypatch):
    source = _create_serve_workflow(http)["workflow"]["id"]
    service = http.app.state.service
    submit = AsyncMock(side_effect=AssertionError("no admission during preview"))
    resolve = Mock(side_effect=AssertionError("no network resolution during preview"))
    monkeypatch.setattr(service, "kickoff_evaluation", submit)
    monkeypatch.setattr(service, "ref_resolver", resolve)
    spec = {"inference_workflow_id": source, "inference_version": 1, "benchmarks": ["aime25"], "save_as_workflow": True}
    review_id = "a" * 32
    response = http.post(PREVIEW, json=SCOPE | spec, headers=_auth("bob") | {"X-Eyvan-Review-Id": review_id})
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    assert response.json() == _preview(http, spec) | SCOPE | {"review_id": review_id}
    assert not response.json()["submitted"] and REF not in response.text
    assert http.post(PREVIEW, json=spec, headers=_auth("bob")).status_code == 400
    for user, changes, status in (
        ("bob", {"inference_version": 3}, 409),
        ("bob", {"project_id": "other"}, 403),
        ("bob", {"shape": "not-found"}, 404),
        ("carol", {}, 403),
    ):
        assert http.post(PREVIEW, json=SCOPE | spec | changes, headers=_auth(user)).status_code == status
    submit.assert_not_called()
    resolve.assert_not_called()
    assert not _jobs(http)


def test_rest_preview_keeps_rest_live_and_custom_task_contract_without_disclosing_target(http):
    live = {**LIVE["live_endpoint"], "openai_url": "http://10.0.0.15:11556/v1"}
    body = SCOPE | LIVE | {"live_endpoint": live, "benchmarks": ["custom_lm_eval"]}
    result = http.post(PREVIEW, json=body, headers=_auth("alice"))
    assert result.status_code == 200 and result.json()["target"] == "live_endpoint"
    assert live["openai_url"] not in result.text and REF not in result.text
    _preview(http, LIVE, error=403)
    assert not _jobs(http)


def test_preview_and_catalog_use_real_transport_without_launch(http, monkeypatch):
    tools = _rpc(http, "tools/list", headers=_auth("bob")).json()["result"]["tools"]
    assert next(t for t in tools if t["name"] == "preview_evaluation")["annotations"]["readOnlyHint"]
    first = _tool(http, "list_benchmarks", {"limit": 1})
    assert first["next_cursor"] and len(first["benchmarks"]) == 1
    _tool(http, "list_benchmarks", {"cursor": first["next_cursor"], "search": "aime"}, error=400)
    pages = _tool(http, "list_benchmarks", {"search": "aime25"})
    assert "aime25" in {item["id"] for item in pages["benchmarks"]}
    source = _create_serve_workflow(http)["workflow"]["id"]
    service = http.app.state.service
    resolve = Mock(side_effect=AssertionError("preview must not resolve refs"))
    submit = AsyncMock(side_effect=AssertionError("preview must not submit"))
    monkeypatch.setattr(service, "ref_resolver", resolve)
    monkeypatch.setattr(service, "submit_pool_workload", submit)
    spec = {"inference_workflow_id": source, "benchmarks": ["aime25"], "estimated_duration_seconds": 3600}
    doc = _preview(http, spec)
    assert doc["submitted"] is False and doc["inference_version"] == 1
    assert doc["target"] == "workflow" and doc["benchmarks"] == ["aime25"]
    assert doc["estimated_duration_seconds"] == 3600 and doc["estimated_cost"] == 16
    assert doc["precision_status"] == "unverified" and doc["cleanup"]
    assert doc["configured_setup_timeout_seconds"] == 1800 and doc["setup_timeout_seconds"] is None
    assert "setup_deadline_not_enforced" in doc["uncertainties"]
    assert "file:///" not in str(doc) and "command" not in str(doc)
    _preview(http, spec | {"inference_version": 3}, error=409)
    _preview(http, spec | {"benchmarks": ["invented"]}, error=400)
    _preview(http, spec | {"live_endpoint": LIVE["live_endpoint"]}, error=400)
    _preview(http, spec | {"shape": "not-found"}, error=404)
    _preview(http, spec, user="carol", error=403)
    _preview(http, spec, user="outsider", error=404)
    submit.assert_not_called()
    resolve.assert_not_called()
    assert not _jobs(http)


def test_private_training_and_unpriced_targets(http):
    private = _create_serve_workflow(http, visibility="private")["workflow"]["id"]
    spec = {"inference_workflow_id": private, "benchmarks": ["aime25"]}
    _preview(http, spec, error=404)
    _preview(http, spec | {"inference_workflow_id": _training(http)}, error=400)

    async def unprice():
        async with http.app.state.service.repository.transaction() as tx:
            (pool,) = await tx.list_capacity_pools()
            await tx.put_capacity_pool(pool.model_copy(update={"unit_prices": {}}))

    asyncio.run(unprice())
    doc = _preview(http, spec, user="alice")
    assert doc["estimated_cost"] is None and "unknown_price" in doc["uncertainties"]
    unknown = http.post(PREVIEW, json=SCOPE | spec, headers=_auth("alice")).json()
    assert unknown["estimated_cost_with_retries"] is None and unknown["budget_blocked"] is None
    assert not _jobs(http)


def test_eval_is_not_a_serving_workflow_even_if_it_has_a_model(http):
    source = _create_serve_workflow(http)["workflow"]["id"]
    spec = {"inference_workflow_id": source, "inference_version": 1, "benchmarks": ["aime25"], "save_as_workflow": True}
    saved = _tool(http, "start_evaluation", {**CONFIRMED, "spec": spec})
    derived = {**spec, "inference_workflow_id": saved["workflow_id"]}
    _preview(http, derived, error=400)
    _tool(http, "start_evaluation", {**CONFIRMED, "idempotency_key": "derived", "spec": derived}, error=400)
    assert len(_jobs(http)) == 1


def test_saved_eval_tag_limit_checked_before_admission(http):
    source = _create_serve_workflow(http)["workflow"]["id"]
    spec = {
        "inference_workflow_id": source,
        "inference_version": 1,
        "benchmarks": ["aime25"],
        "save_as_workflow": True,
        "run_tags": [f"tag-{i}" for i in range(32)],
    }
    response = http.post("/api/v1/workflows/eval-kickoff", json=SCOPE | spec, headers=_auth("bob"))
    assert response.status_code == 400 and not _jobs(http)
    _preview(http, spec, error=400)
    _tool(http, "start_evaluation", {**CONFIRMED, "spec": spec}, error=400)
    spec["run_tags"][0] = "eval"
    _preview(http, spec)
    assert not _jobs(http)


def test_pool_preview_prices_independent_retry_causes_and_discloses_locality(http, monkeypatch):
    service = http.app.state.service
    source = _create_serve_workflow(http)["workflow"]["id"]

    async def with_limits():
        async with service.repository.transaction() as tx:
            rev = await tx.get_workflow_revision(source, 1)
            hw = rev.hardware.model_copy(
                update={
                    "max_retries": 0,
                    "max_preemption_retries": 10,
                    "max_failure_retries": 2,
                    "named_assets": ("dataset",),
                }
            )
            await tx.put_workflow_revision(rev.model_copy(update={"hardware": hw}))
            policy = await tx.get_policy(ORG, PROJECT)
            await tx.put_policy(
                policy.model_copy(update={"cross_region_transfer_policy": CrossRegionTransferPolicy.BAN})
            )

    asyncio.run(with_limits())
    locality = AsyncMock(side_effect=AssertionError("pool submission does not enrich preferred cells"))
    monkeypatch.setattr(service, "resolve_locality_preferences", locality)
    doc = _preview(http, {"inference_workflow_id": source, "benchmarks": ["aime25"], "estimated_duration_seconds": 3600})
    locality.assert_not_called()
    assert doc["estimated_cost_with_retries"] == 16 * 13 and doc["max_retries"] == 12
    assert doc["locality"]["cross_region_transfer_policy"] == "ban"
    assert doc["locality"]["named_asset_count"] == 1
    assert "region_check_at_dispatch" in doc["uncertainties"]


def test_optional_precision_evidence_is_conditional_on_the_requested_serving_profile(http):
    source = _create_serve_workflow(http)["workflow"]["id"]
    spec = {"inference_workflow_id": source, "benchmarks": ["aime25"]}
    target = PrecisionTarget(
        model="Qwen/Qwen3-32B",
        model_revision="reviewed",
        runtime_revision=SHA_MAIN,
        trainer="inference",
        accelerator_type="v5p-16",
        backend="xla",
        kernel="dot",
        parameters=32000000000,
        hidden_size=5120,
        num_layers=64,
        sequence_length=2048,
        global_batch_size=4,
        weight_dtype="bfloat16",
        activation_dtype="bfloat16",
        kv_dtype="bfloat16",
        mode="standard",
    )
    record = PrecisionEvidence(
        **SCOPE,
        target=target,
        status="fallback",
        evidence_sha256="1" * 64,
        selected_backend="xla",
        selected_kernel="alt",
    )
    http.app.state.service.precision_matrix = PrecisionMatrix([record])
    args = {"spec": spec, "precision": target.model_dump()}
    result = _tool(http, "preview_evaluation", args)
    assert result["profile_evidence"]["status"] == "fallback"
    assert result["precision_status"] == "unverified"  # profile is a hypothesis, not proof of this launch
    for field, value in (("weight_dtype", "int8"), ("model", "other"), ("trainer", "sft"), ("runtime_revision", "bad")):
        _tool(http, "preview_evaluation", args | {"precision": args["precision"] | {field: value}}, error=400)
    assert not _jobs(http)


def test_live_eval_requires_exact_destination_and_mount_approval_in_both_tools(http):
    _preview(http, LIVE, error=403)
    _tool(http, "start_evaluation", {**CONFIRMED, "spec": LIVE}, error=403)
    http.app.state.service.approved_evaluation_endpoints = frozenset({(ORG, PROJECT, URL, REF)})
    for change in (
        {"api_key_secret_mount": None},
        {"openai_url": "http://127.0.0.1/v1"},
        {"openai_url": "https://example.test/v1?foo"},
    ):
        _preview(http, LIVE | {"live_endpoint": LIVE["live_endpoint"] | change}, error=400)
    for change in ({"anthropic_url": "https://other.test"}, {"api_key_secret_mount": REF + "-other"}):
        _preview(http, LIVE | {"live_endpoint": LIVE["live_endpoint"] | change}, error=403)
    result = _preview(http, LIVE)
    assert result["target"] == "live_endpoint" and URL not in str(result) and REF not in str(result)
    assert result["setup_timeout_seconds"] is None and result["execution_timeout_seconds"] is None
    _tool(
        http,
        "eyvan_api_call",
        {"path": "/api/v1/workflows/eval-kickoff", "method": "POST", "body": SCOPE | LIVE},
        error=403,
    )
    assert not _jobs(http)


def test_revoking_a_live_binding_blocks_new_admission_not_receipt_recovery(http):
    service = http.app.state.service
    service.approved_evaluation_endpoints = frozenset({(ORG, PROJECT, URL, REF)})
    args = {**CONFIRMED, "spec": LIVE}
    receipt = _tool(http, "start_evaluation", args)
    service.approved_evaluation_endpoints = frozenset()
    _preview(http, LIVE, error=403)
    _tool(http, "start_evaluation", {**args, "idempotency_key": "fresh"}, error=403)
    assert _tool(http, "start_evaluation", args) == {**receipt, "replayed": True}
    assert len(_jobs(http)) == 1


def test_saved_live_eval_cannot_supply_a_new_target_via_a_workflow_launch(http):
    http.app.state.service.approved_evaluation_endpoints = frozenset({(ORG, PROJECT, URL, REF)})
    receipt = _tool(http, "start_evaluation", {**CONFIRMED, "spec": LIVE | {"save_as_workflow": True}})
    action = {"tasks": ["aime25"], "openai_url": "https://different.test/v1", "api_key": "${EVAL_API_KEY}"}
    overrides = {"config_overrides": {"actions": [{"eval": action}]}}
    args = {"workflow_id": receipt["workflow_id"], "overrides": overrides}
    _tool(http, "preview_workflow", args, error=400)
    _tool(http, "launch_workflow", {**CONFIRMED, **args, "revision": 1}, error=400)
    _tool(
        http,
        "eyvan_api_call",
        {
            "path": f"/api/v1/workflows/{receipt['workflow_id']}/launch",
            "method": "POST",
            "body": {**SCOPE, "version": 1, **overrides},
        },
        error=403,
    )
    assert len(_jobs(http)) == 1


def test_policy_revocation_blocks_new_admission_not_existing_receipt(http):
    source = _create_serve_workflow(http)["workflow"]["id"]
    spec = {"inference_workflow_id": source, "inference_version": 1, "benchmarks": ["aime25"]}
    args = {**CONFIRMED, "spec": spec}
    receipt = _tool(http, "start_evaluation", args)

    async def revoke():
        async with http.app.state.service.repository.transaction() as tx:
            policy = await tx.get_policy(ORG, PROJECT)
            await tx.put_policy(policy.model_copy(update={"allowed_secret_references": ()}))

    asyncio.run(revoke())
    denial = _preview(http, spec, error=403)
    assert "file:" not in str(denial) and "HF_TOKEN" not in str(denial)
    rest = http.post(PREVIEW, json=SCOPE | spec, headers=_auth("bob"))
    assert rest.status_code == 403 and "file:" not in rest.text and "HF_TOKEN" not in rest.text
    denied = _tool(http, "start_evaluation", {**args, "idempotency_key": "new"}, error=403)
    assert "file:" not in str(denied) and "HF_TOKEN" not in str(denied)
    assert _tool(http, "start_evaluation", args) == {**receipt, "replayed": True}
    assert len(_jobs(http)) == 1


def test_checkpoint_preview_checks_the_real_grant_without_consuming_it(pipeline):
    http, service, args, publish = pipeline
    service.training_handoff_enabled = True
    asyncio.run(publish(state=WorkloadState.RUNNING, available=False))
    _preview(http, args["spec"], error=409)
    asyncio.run(publish())
    _preview(http, args["spec"] | {"benchmarks": ["gpqa_diamond"]}, error=409)
    _preview(http, args["spec"] | {"fleet": "main"}, error=409)

    async def artifact():
        async with service._read_session() as tx:
            grant = TrainingOutputApproval.model_validate(args["spec"]["training_output"])
            return await tx.get_managed_artifact(ORG, PROJECT, manifest_uri(grant))

    before = asyncio.run(artifact())
    doc = _preview(http, args["spec"])
    assert before is not None and asyncio.run(artifact()) == before
    assert doc["target"] == "training_output" and doc["estimated_cost"] == 16
    assert doc["max_retries"] == 1 and doc["estimated_cost_with_retries"] == 32
    assert "gs://" not in str(doc) and len(_jobs(http)) == 1
    receipt = _tool(http, "start_evaluation", args)
    assert not receipt["replayed"] and len(_jobs(http)) == 2
