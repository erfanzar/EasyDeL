# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Exercise the configuration screen through the public transport; no jobs or actual devices."""

from __future__ import annotations

import json
from datetime import timedelta
from unittest.mock import AsyncMock

import pytest
from test_mcp_server import ADMIN, DEV_ALICE, HELLO, _bearer, _call, _client, _rpc

from eyvan import records as rec

BASE = {
    "model": "lab/model",
    "model_revision": "a" * 40,
    "runtime_revision": "b" * 40,
    "trainer": "sft",
    "parameters": 1_000_000_000,
    "hidden_size": 2048,
    "num_layers": 24,
    "backend": "xla",
    "kernel": "dot_general",
}
TARGET = BASE | {
    "accelerator_type": "v5p-8",
    "weight_dtype": "bfloat16",
    "activation_dtype": "bfloat16",
    "kv_dtype": "none",
    "mode": "standard",
    "global_batch_size": 1,
    "sequence_length": 2048,
}
SEARCH = BASE | {
    "objective": "min_cost",
    "dataset": "lab/data",
    "data_revision": "c" * 40,
    "fleet": "research",
    "capacity_class": "on_demand",
    "count": 6,
    "accelerator_types": ["v5p-8"],
    "regions": ["us-east5"],
    "global_batch_sizes": [1],
    "sequence_lengths": [2048],
    "dtypes": ["bfloat16"],
    "duration_seconds": 1800,
    "max_cost": 8,
    "max_chip_hours": 2,
    "memory_kind": "per_device_hbm",
    "memory_unit": "GB",
    "memory_limit": 50,
}


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _matrix(*targets, status="native_verified"):
    from eyvan.domain.precision import PrecisionEvidence, PrecisionMatrix, PrecisionTarget

    return PrecisionMatrix(
        PrecisionEvidence(
            org_id="acme",
            project_id="r",
            target=PrecisionTarget.model_validate(target),
            status=status,
            evidence_sha256="d" * 64,
            selected_backend="xla",
            selected_kernel="dot_general",
        )
        for target in targets
    )


async def _plane(*, priced=True, ready=True, max_cells=2, allocatable_tpu=8, prices=None):
    http = _client()
    pool = rec.CapacityPoolRecord(
        id="research/v5p-8",
        fleet_name="research",
        node_type="v5p-8",
        provider="gcp",
        capacity_backend="gcp-tpu",
        provider_project="private-provider-project",
        region="us-east5",
        zone="us-east5-a",
        capacity=rec.ResourceLimits(tpu=8, cpu=8, memory_gib=32),
        allocatable=rec.ResourceLimits(tpu=allocatable_tpu, cpu=8, memory_gib=32),
        unit_prices=prices if prices is not None else ({"tpu": 2.0} if priced else {}),
        accelerator_type="v5p-8",
        agent_endpoint="http://private-agent:8080",
        max_cells=max_cells,
    )
    async with http.app.state.service.repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
        if ready:
            await tx.put_cell(pool.make_cell("private-cell").model_copy(update={"state": rec.CellState.READY}))
    return http


def _suggest(http, **overrides):
    failed, doc = _call(http, "suggest_configurations", SEARCH | overrides, headers=DEV_ALICE)
    assert not failed, doc
    assert not doc.get("truncated") and doc["submitted"] is False and "private-" not in json.dumps(doc)
    return doc


def test_precision_discovery_and_preflight_cannot_take_claims_from_the_caller():
    http = _client()
    schemas = {row["name"]: row for row in _rpc(http, "tools/list", headers=DEV_ALICE).json()["result"]["tools"]}
    for name in ("precision_capabilities", "suggest_configurations"):
        assert schemas[name]["annotations"]["readOnlyHint"] is True
    assert "weight_dtype" in schemas["precision_capabilities"]["inputSchema"]["required"]
    assert "memory_kind" in schemas["suggest_configurations"]["inputSchema"]["required"]
    failed, result = _call(http, "precision_capabilities", TARGET, headers=DEV_ALICE)
    assert not failed and result["status"] == "unverified", result
    http.app.state.service.precision_matrix = _matrix(TARGET)
    spec = HELLO | {"accelerator_type": "v5p-8", "gang": {"per_replica": {"tpu": 8}}}
    failed, doc = _call(http, "preflight_workload", {"spec": spec, "precision": TARGET}, headers=DEV_ALICE)
    assert not failed and doc["precision"]["status"] == "native_verified", doc
    assert doc["precision"]["evidence_sha256"] == "d" * 64
    for args in (TARGET | {"status": "native_verified"}, TARGET | {"accelerator_type": "v4-8"}):
        failed, doc = _call(http, "preflight_workload", {"spec": spec, "precision": args}, headers=DEV_ALICE)
        assert failed and doc["status"] == 400, doc
    failed, doc = _call(http, "precision_capabilities", TARGET | {"status": "native_verified"}, headers=DEV_ALICE)
    assert failed and doc["status"] == 400


@pytest.mark.anyio
async def test_six_requested_only_two_feasible_deduplicated_and_never_submitted():
    http = await _plane()
    service = http.app.state.service
    service.precision_matrix = _matrix(TARGET, TARGET | {"global_batch_size": 2})
    async with service.repository.transaction() as tx:
        before = await tx.list_events()
    doc = _suggest(http, global_batch_sizes=[2, 1, 2, 3, 4, 5, 6], dtypes=["bfloat16", "bfloat16"])
    assert doc["requested"] == 6 and doc["evaluated"] == 6 and doc["feasible_count"] == 2, doc
    assert doc["assumptions"] and doc["evaluation_plan"] and doc["data_revision"] == SEARCH["data_revision"]
    rows = doc["candidates"]
    assert len(rows) == 6 and [r["status"] for r in rows] == ["feasible"] * 2 + ["unknown"] * 4
    assert [r["global_batch_size"] for r in rows] == [1, 2, 3, 4, 5, 6]
    for row in rows[:2]:
        assert row["estimated_cost"] == 8 and row["chip_hours"] == 2 and row["headroom_bytes"] > 0
        assert row["price_source"] == "pool:research/v5p-8" and row["score"] is not None
        assert row["precision_status"] == "native_verified" and row["evidence_sha256"] == "d" * 64
    assert "precision_unverified" in rows[-1]["reasons"] and rows[-1]["score"] is None
    async with service.repository.transaction() as tx:
        assert await tx.list_workloads() == await tx.list_leases() == []
        assert await tx.list_events() == before


@pytest.mark.anyio
async def test_memory_domains_and_unpriced_pools_never_imply_zero_cost_or_a_fit():
    http = await _plane(priced=False)
    http.app.state.service.precision_matrix = _matrix(TARGET)
    row = _suggest(http)["candidates"][0]
    assert row["status"] == "unknown" and row["estimated_cost"] is None and "unknown_price" in row["reasons"]
    http = await _plane()
    http.app.state.service.precision_matrix = _matrix(TARGET)
    for kind in ("per_device_hbm", "total_hbm", "stored_weights"):
        row = _suggest(http, memory_kind=kind, memory_limit=1)["candidates"][0]
        assert row["status"] == "rejected" and row["headroom_bytes"] < 0 and "memory_limit_exceeded" in row["reasons"]
    row = _suggest(http, memory_kind="host_ram")["candidates"][0]
    assert row["status"] == "unknown" and row["headroom_bytes"] is None
    assert _suggest(http, memory_unit="GiB")["memory_bytes"] == 50 * 1024**3
    assert _suggest(http, memory_unit="GB")["memory_bytes"] == 50_000_000_000


@pytest.mark.anyio
async def test_single_candidate_cost_chip_limit_policy_and_evidence_rejections_are_never_ranked():
    http = await _plane()
    svc = http.app.state.service
    svc.precision_matrix = _matrix(TARGET)
    for item, reason in (({"max_cost": 7.99}, "cost_limit_exceeded"), ({"max_chip_hours": 1.99}, "chip_limit_exceeded")):
        row = _suggest(http, **item)["candidates"][0]
        assert row["status"] == "rejected" and row["score"] is None and reason in row["reasons"]
    svc.precision_matrix = _matrix(TARGET, status="unsupported")
    assert _suggest(http)["candidates"][0]["status"] == "rejected"
    svc.precision_matrix = _matrix(TARGET)
    async with svc.repository.transaction() as tx:
        await tx.put_budget(rec.BudgetRecord(org_id="acme", project_id="r", limit=1, updated_by="root"))
    assert "budget_exceeded" in _suggest(http)["candidates"][0]["reasons"]
    policy = http.put(
        "/api/v1/policies/acme/r",
        headers={**ADMIN, "Idempotency-Key": "policy"},
        json={"denied_accelerator_types": ["v5p-8"]},
    )
    assert policy.is_success, policy.text
    doc = _suggest(http)
    assert doc["feasible_count"] == 0 and doc["candidates"][0]["status"] == "rejected"
    assert doc["candidates"][0]["estimated_cost"] is None


@pytest.mark.anyio
async def test_missing_capacity_and_missing_hardware_are_not_recommendations():
    for http in (await _plane(ready=False), await _plane(max_cells=0)):
        http.app.state.service.precision_matrix = _matrix(TARGET)
        doc = _suggest(http)
        assert doc["feasible_count"] == 0 and doc["candidates"][0]["status"] != "feasible"
    http = await _plane()
    doc = _suggest(http, dtypes=["int8", "bfloat16"])
    assert all(row["status"] == "unknown" and row["score"] is None for row in doc["candidates"])
    row = _suggest(http, dtypes=["int8"], max_chip_hours=1.99)["candidates"][0]
    assert row["status"] == "rejected" and row["chip_hours"] == 2
    assert {"chip_limit_exceeded", "unsupported_dtype"} <= set(row["reasons"])


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("settings", "reason"),
    [({"prices": {"gpu": 3.0}}, "unknown_price"), ({"allocatable_tpu": 4}, "requires_whole_tpu_slice")],
)
async def test_whole_slice_and_matching_price_are_required(settings, reason):
    http = await _plane(**settings)
    http.app.state.service.precision_matrix = _matrix(TARGET)
    row = _suggest(http)["candidates"][0]
    assert row["status"] != "feasible" and reason in row["reasons"]
    assert row["estimated_cost"] is None and row["score"] is None


@pytest.mark.anyio
async def test_estimate_uses_the_same_rolled_budget_as_admission_without_resetting_it():
    http = await _plane()
    svc = http.app.state.service
    svc.precision_matrix = _matrix(TARGET)
    previous = rec.BudgetRecord(
        org_id="acme",
        project_id="r",
        limit=10,
        spent=10,
        updated_by="root",
        period="daily",
        period_started_at=rec.utcnow() - timedelta(days=2),
    )
    async with svc.repository.transaction() as tx:
        await tx.put_budget(previous)
    row = _suggest(http)["candidates"][0]
    assert row["status"] == "feasible", row
    async with svc.repository.transaction() as tx:
        assert (await tx.get_budget("acme", "r")).spent == 10


def test_validate_limits_and_authority_before_enumerating_capacity(monkeypatch):
    http = _client()
    pools = AsyncMock(return_value=[])
    monkeypatch.setattr(http.app.state.service, "list_capacity", pools)
    for extra in (
        {"memory_limit": "50 GB"},
        {"memory_unit": "gb"},
        {"memory_kind": None},
        {"max_cost": True},
        {"max_chip_hours": -1},
        {"count": 100},
        {"global_batch_sizes": [True]},
        {"sequence_lengths": []},
        {"regions": ["a", "b", "c"], "global_batch_sizes": list(range(1, 9))},
        {"status": "native_verified"},
    ):
        failed, doc = _call(http, "suggest_configurations", SEARCH | extra, headers=DEV_ALICE)
        assert failed and doc["status"] == 400, doc
    for role in ("project_viewer", "project_submitter"):
        headers = _bearer(http, role.replace("_", ""), role=role)
        failed, doc = _call(http, "suggest_configurations", SEARCH, headers=headers)
        assert failed and doc["status"] == 403, doc
    for action, args in (("suggest_configurations", SEARCH), ("precision_capabilities", TARGET)):
        failed, doc = _call(http, action, args | {"org_id": "acme", "project_id": "other"}, headers=DEV_ALICE)
        assert failed and doc["status"] == 403, doc
    pools.assert_not_awaited()
