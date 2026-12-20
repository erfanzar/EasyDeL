# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only workload tools through the public MCP endpoint and real in-memory plane."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest
from test_mcp_server import ADMIN, DEV_ALICE, HELLO, _bearer, _call, _client

from eyvan.records import CapacityPoolRecord, CellState, ResourceLimits, WorkloadState
from eyvan.worker.agent.client import CellAgentUnavailableError


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _submit(http, headers=DEV_ALICE, **spec):
    failed, result = _call(http, "submit_workload", {"spec": HELLO | spec}, headers=headers)
    assert not failed, result
    return result["workload"]["id"]


@pytest.mark.anyio
async def test_preflight_is_a_read_only_estimate_not_a_placement_or_submission():
    http = _client()
    pool = CapacityPoolRecord(
        id="research/v5p-8",
        fleet_name="research",
        node_type="v5p-8",
        provider="gcp",
        capacity_backend="gcp-tpu",
        provider_project="private-provider-project",
        region="us-east5",
        zone="us-east5-a",
        capacity=ResourceLimits(tpu=8, cpu=8, memory_gib=32),
        allocatable=ResourceLimits(tpu=8, cpu=8, memory_gib=32),
        unit_prices={"tpu": 2.0},
        accelerator_type="v5p-8",
        agent_endpoint="http://private-agent:8080",
        max_cells=2,
    )
    repo = http.app.state.service.repository
    async with repo.transaction() as tx:
        await tx.put_capacity_pool(pool)
        before = await tx.list_events()
    spec = HELLO | {
        "accelerator_type": "v5p-8",
        "gang": {"per_replica": {"tpu": 8}},
        "named_assets": ["weights"],
        "estimated_duration_seconds": 123,
    }
    failed, doc = _call(http, "preflight_workload", {"spec": spec, "duration_hours": 1.5}, headers=DEV_ALICE)
    assert not failed, doc
    assert doc["submitted"] is False and doc["uncertainties"]
    assert doc["estimate"]["estimated_duration_seconds"] == 5400
    assert doc["estimate"]["candidates"][0]["estimated_cost"] == 24
    assert doc["cost_assumptions"]["duration_source"] == "duration_hours"
    assert doc["eligibility"]["placeable_now"] is False  # a priced pool is not a ready cell
    assert doc["capacity"]["matching_pools"] == 1 and doc["queue"]["pending"] == 0
    assert doc["locality"]["preferred_cell_count"] == 0 and doc["quota"]["unlimited"]
    assert "private-" not in json.dumps(doc)
    async with repo.transaction() as tx:
        assert await tx.list_workloads() == [] and await tx.list_leases() == []
        assert await tx.list_events() == before
        await tx.put_capacity_pool(pool.model_copy(update={"unit_prices": {}}))
        await tx.put_cell(pool.make_cell("private-cell").model_copy(update={"state": CellState.READY}))
    failed, doc = _call(http, "preflight_workload", {"spec": spec}, headers=DEV_ALICE)
    assert not failed and doc["estimate"]["estimated_duration_seconds"] == 123
    assert doc["eligibility"]["placeable_now"] is True and "private-" not in json.dumps(doc), doc["eligibility"]
    assert doc["estimate"]["candidates"][0]["estimated_cost"] is None
    assert any("unpriced" in note.lower() for note in doc["uncertainties"])
    async with repo.transaction() as tx:
        assert await tx.list_workloads() == [] and await tx.list_leases() == []


def test_preflight_team_rules_and_missing_prices_do_not_hold_or_submit_anything():
    http = _client()
    alice = _bearer(http, "alice")
    rules = http.put("/api/v1/team/users/alice/rules", json={"max_tpu_units": 1}, headers=ADMIN)
    assert rules.is_success, rules.text
    spec = HELLO | {"gang": {"per_replica": {"tpu": 2}}}
    failed, doc = _call(http, "preflight_workload", {"spec": spec}, headers=alice)
    assert failed and doc["status"] == 409, doc
    failed, doc = _call(http, "preflight_workload", {"spec": HELLO}, headers=alice)
    assert not failed and doc["estimate"]["candidates"] == [] and doc["queue"]["pending"] == 0
    assert doc["cost_assumptions"]["duration_source"] == "schema_default"
    assert doc["quota"]["team_resource_caps"]["max_tpu_units"] == 1


def test_preflight_rejects_bad_inputs_and_applies_real_submit_policy_and_parent_checks():
    http = _client()
    for hours in (0, -1, True, "1"):
        failed, doc = _call(http, "preflight_workload", {"spec": HELLO, "duration_hours": hours}, headers=DEV_ALICE)
        assert failed and doc["status"] == 400
    failed, doc = _call(http, "preflight_workload", {"spec": {"name": "oops"}}, headers=DEV_ALICE)
    assert failed and doc["status"] == 422 and "execution" in doc["error"]
    parent = _submit(http)
    assert not _call(http, "cancel_workload", {"workload_id": parent}, headers=DEV_ALICE)[0]
    failed, doc = _call(http, "preflight_workload", {"spec": HELLO, "parent_workload_id": parent}, headers=DEV_ALICE)
    assert failed and doc["status"] == 409
    policy = http.put(
        "/api/v1/policies/acme/r",
        headers={**ADMIN, "Idempotency-Key": "policy"},
        json={"denied_accelerator_types": ["v5p-8"]},
    )
    assert policy.is_success, policy.text
    for name in ("submit_workload", "preflight_workload"):
        failed, doc = _call(http, name, {"spec": HELLO | {"accelerator_type": "v5p-8"}}, headers=DEV_ALICE)
        assert failed and doc["status"] == 400 and "denied" in doc["error"]


def test_queue_scopes_counts_and_trend_and_never_advertises_an_eta():
    http = _client()
    _submit(http)
    _submit(http, {**DEV_ALICE, "X-Eyvan-User": "charlie"}, name="private-peer-name")
    _submit(http, {**DEV_ALICE, "X-Eyvan-Project": "other"})
    failed, doc = _call(http, "queue_status", {}, headers=DEV_ALICE)
    assert not failed, doc
    assert doc["pending"] == 2 and doc["mine_pending"] == 1
    assert sum(point["submitted"] for point in doc["trend"]["points"]) == 2
    assert doc.get("eta") is None and "private-peer-name" not in json.dumps(doc) and "charlie" not in json.dumps(doc)


def test_unauthorized_requests_do_not_read_logs_or_other_project_data(monkeypatch):
    http = _client()
    alice, bob = _bearer(http, "alice"), _bearer(http, "bob", project="other")
    wid = _submit(http, alice)
    logs = AsyncMock(return_value="secret")
    monkeypatch.setattr(http.app.state.controller, "workload_logs", logs)
    for name, args in (
        ("preflight_workload", {"spec": HELLO, "org_id": "acme", "project_id": "r"}),
        ("queue_status", {"org_id": "acme", "project_id": "r"}),
        ("diagnose_workload", {"workload_id": wid}),
        ("recovery_status", {"workload_id": wid}),
    ):
        failed, doc = _call(http, name, args, headers=bob)
        assert failed and doc["status"] == 403, doc
    logs.assert_not_awaited()


@pytest.mark.anyio
async def test_diagnose_and_recovery_show_attempt_evidence_not_a_claim_of_resume(monkeypatch):
    http = _client()
    wid = _submit(http, max_failure_retries=3)
    service = http.app.state.service
    async with service.repository.transaction() as tx:
        wl = await tx.get_workload(wid)
        update = {
            "attempt": 3,
            "failure_count": 1,
            "preemption_count": 1,
            "checkpoint_uri": "gs://private-checkpoint/path",
            "state": WorkloadState.RUNNING,
            "remote_id": "remote",
        }
        await tx.put_workload(wl.model_copy(update=update))
    await service.record_progress_report(workload_id=wid, attempt=3, rank=0, step=42, total=100)
    token = "eyv_" + "x" * 32
    logs = AsyncMock(return_value=f"discarded\n{token}\nlast line")
    monkeypatch.setattr(http.app.state.controller, "workload_logs", logs)
    failed, recovery = _call(http, "recovery_status", {"workload_id": wid}, headers=DEV_ALICE)
    assert not failed, recovery
    assert recovery["attempt"] == 3 and recovery["preemption_count"] == 1
    assert recovery["failure_count"] == 1 and recovery["max_failure_retries"] == 3
    assert recovery["checkpoint_recorded"] and recovery["resume_confirmed"] is False
    assert recovery["restart_attempt"] and recovery["dispatch_recorded"]
    assert recovery["evidence"] and "private-checkpoint" not in json.dumps(recovery)
    logs.assert_not_awaited()
    failed, doc = _call(http, "diagnose_workload", {"workload_id": wid, "tail": 2}, headers=DEV_ALICE)
    assert not failed, doc
    assert doc["recovery"] == recovery and doc["progress"]["user_progress"][0]["step"] == 42
    assert doc["spend"]["leases"] == 0 and doc["logs"]["truncated"]
    assert "last line" in doc["logs"]["text"] and "discarded" not in json.dumps(doc) and token not in json.dumps(doc)


def test_diagnose_bounds_logs_and_does_not_hide_unexpected_errors(monkeypatch):
    http = _client()
    args = {"workload_id": _submit(http)}
    controller = http.app.state.controller
    failed, doc = _call(http, "diagnose_workload", args, headers=DEV_ALICE)
    assert not failed and doc["reason"] and doc["logs"]["available"] is False, doc
    assert not doc["recovery"]["restart_attempt"] and not doc["recovery"]["checkpoint_recorded"]
    failed, doc = _call(http, "diagnose_workload", args | {"tail": True}, headers=DEV_ALICE)
    assert failed and doc["status"] == 400
    monkeypatch.setattr(controller, "workload_logs", AsyncMock(side_effect=RuntimeError("private-detail")))
    failed, doc = _call(http, "diagnose_workload", args, headers=DEV_ALICE)
    assert failed and doc["status"] == 500 and "private-detail" not in json.dumps(doc)
    monkeypatch.setattr(controller, "workload_logs", AsyncMock(side_effect=CellAgentUnavailableError("offline")))
    failed, doc = _call(http, "diagnose_workload", args, headers=DEV_ALICE)
    assert not failed and not doc["logs"]["available"] and "unreachable" in doc["logs"]["reason"]
    monkeypatch.setattr(controller, "workload_logs", AsyncMock(return_value='"' * 40_000 + "end"))
    failed, doc = _call(http, "diagnose_workload", args, headers=DEV_ALICE)
    assert not failed and doc["logs"]["text"].endswith("end") and doc["logs"]["truncated"]
    monkeypatch.setattr(controller, "workload_logs", AsyncMock(return_value="HF_TOKEN=private-value\n" + "\x1b" * 8000))
    failed, doc = _call(http, "diagnose_workload", args, headers=DEV_ALICE)
    assert not failed and "\x1b" not in doc["logs"]["text"] and "private-value" not in json.dumps(doc)
