# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Exact capacity through the public, stateless MCP tools (in-process only)."""

import json
from unittest.mock import AsyncMock

import pytest
from test_capacity_resolution import Proposer, pool
from test_mcp_server import DEV_ALICE, HELLO, _bearer, _call, _client, _rpc

from eyvan import records as rec
from eyvan.server.api.mcp_api_bridge import denial_reason

_TARGET = {
    "accelerator_type": "v6e-8",
    "zone": "us-east5-a",
    "capacity_class": "spot",
    "pods": 2,
    "estimated_duration_seconds": 1800,
}
_KEY = "a" * 64
_CALLABLE = {"kind": "callable", "artifact_uri": "private-artifact", "sha256": _KEY, "python": "3.11"}


@pytest.fixture
def http(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return _client(team_mode=False)


def test_exact_draft_and_discovery(http):
    listing = _rpc(http, "tools/list", headers=DEV_ALICE).json()["result"]["tools"]
    tools = {t["name"]: t for t in listing}
    assert "resolve_capacity" not in tools
    for name in ("preflight_workload", "submit_workload"):
        props = tools[name]["inputSchema"]["properties"]
        assert set(_TARGET) | {"fleet_name"} <= props["capacity"]["properties"].keys()
        assert ("capacity_fingerprint" in props) == (name == "submit_workload")
    assert tools["preflight_workload"]["annotations"]["readOnlyHint"]
    target = _TARGET | {"fleet_name": "research"}
    failed, result = _call(http, "draft_workload", {"name": "job", "command": "train", **target}, headers=DEV_ALICE)
    assert not failed and result["submitted"] is False, result
    draft = result["draft"]
    assert draft["capacity"] == target
    spec = rec.WorkloadDefinition.model_validate(draft["spec"])
    assert spec.allowed_zones == (target["zone"],) and spec.accelerator_type == target["accelerator_type"]
    assert spec.capacity_class is rec.CapacityClass.SPOT and not spec.additional_capacity_classes
    assert spec.worker_count == 2 and spec.cell_group_count == 1 and spec.estimated_duration_seconds == 1800
    assert spec.gang.replicas == 1 and spec.resources_per_cell.tpu == 16
    assert "preflight_workload" in result["note"]


@pytest.mark.parametrize("missing", ["accelerator_type", "capacity_class", "zone"])
def test_partial_exact_draft_does_not_fall_back_to_generic_placement(http, missing):
    args = {"name": "job", "command": "train", **_TARGET}
    del args[missing]
    failed, result = _call(http, "draft_workload", args, headers=DEV_ALICE)
    assert failed and result["status"] == 400


async def test_prospective_preview_is_read_only_scoped_and_submit_forwards_review(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    http = _client()
    alice = _bearer(http, "alice")
    svc = http.app.state.service

    svc.automatic_capacity = Proposer()
    resolution = AsyncMock(wraps=svc.resolve_capacity_spec)
    monkeypatch.setattr(svc, "resolve_capacity_spec", resolution)
    submit = AsyncMock(wraps=svc.submit_workload)
    monkeypatch.setattr(svc, "submit_workload", submit)
    async with svc.repository.transaction() as tx:
        before = await tx.list_events()
    args = {"spec": HELLO | {"environment": {"TOKEN": "private-value"}}, "capacity": _TARGET}
    failed, report = _call(http, "preflight_workload", args, headers=alice)
    assert not failed and not report["submitted"], report
    assert "private-" not in json.dumps(report)
    resolution.assert_awaited_once()
    resolved = resolution.await_args
    assert resolved.args[0].subject == "alice" and resolved.kwargs["project_id"] == "r"
    assert resolved.kwargs["org_id"] == "acme" and resolved.kwargs["capacity"].pods == 2
    decision = report["capacity"]
    assert decision["decision"] == "would_create" and not decision["supply_guaranteed"]
    assert decision["pool_id"] == "auto-east" and decision["pods"] == 2 and decision["cells_requested"] == 1
    assert decision["estimated_cost_usd"] == 16 and decision["hourly_cost_usd"] == 32
    assert report["cost_assumptions"]["duration_hours"] == 0.5
    assert report["eligibility"]["placeable_now"] is False
    assert not any("cost is unknown" in note for note in report["uncertainties"])
    assert report["capacity_fingerprint"] == decision["fingerprint"] and decision["fingerprint"]
    submit.assert_not_awaited()
    async with svc.repository.transaction() as tx:
        assert await tx.list_events() == before and not await tx.list_workloads()
        assert not await tx.list_capacity_pools() and not await tx.list_leases()
    args.update(idempotency_key="reviewed", capacity_fingerprint=report["capacity_fingerprint"])
    failed, result = _call(http, "submit_workload", args, headers=alice)
    assert not failed and result["submitted"] and result["idempotency_key"] == "reviewed", result
    submit.assert_awaited_once()
    assert submit.await_args.kwargs["capacity"] == resolved.kwargs["capacity"]
    assert submit.await_args.kwargs["capacity_fingerprint"] == decision["fingerprint"]
    spec = submit.await_args.kwargs["spec"]
    assert spec.worker_count == 2 and spec.cell_group_count == 1 and spec.resources_per_cell.tpu == 16
    resolution.assert_awaited_once()  # No second preflight ahead of service-side replay checks.


async def test_automatic_reuse_requires_the_second_actors_live_fleet_access(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    client = _client()
    alice, bob = _bearer(client, "alice"), _bearer(client, "bob")
    svc = client.app.state.service
    proposer = Proposer()
    svc.automatic_capacity = proposer
    args = {"spec": HELLO, "capacity": _TARGET}
    failed, preview = _call(client, "preflight_workload", args, headers=alice)
    assert not failed and preview["capacity"]["decision"] == "would_create", preview
    payload = args | {"capacity_fingerprint": preview["capacity_fingerprint"], "idempotency_key": "first"}
    failed, submitted = _call(client, "submit_workload", payload, headers=alice)
    assert not failed and submitted["submitted"], submitted
    calls = proposer.calls
    # A separate discovery listing is neither an admission snapshot nor a source of placement pins.
    listing = AsyncMock(return_value=[])
    monkeypatch.setattr(svc, "list_capacity", listing)
    failed, reuse = _call(client, "preflight_workload", args, headers=bob)
    assert not failed and reuse["capacity"]["decision"] == "reuse", reuse
    assert reuse["capacity_fingerprint"] != preview["capacity_fingerprint"]
    assert [row["pool_id"] for row in reuse["estimate"]["candidates"]] == ["auto-east"]
    assert "private-" not in json.dumps(reuse)
    async with svc.repository.transaction() as tx:
        user = await tx.get_user("bob")
        await tx.put_user(user.model_copy(update={"allowed_fleets": ()}))
    failed, denied = _call(client, "preflight_workload", args, headers=bob)
    assert not failed and denied["capacity"]["decision"] == "blocked", denied
    assert "auto-east" not in json.dumps(denied) and not denied["capacity_fingerprint"]
    assert proposer.calls == calls
    listing.assert_not_awaited()


async def test_exact_reuse_pins_one_pool_and_preserves_receipt(http):
    repo = http.app.state.service.repository
    async with repo.transaction() as tx:
        await tx.put_capacity_pool(pool())
        await tx.put_capacity_pool(pool(id="private-west", zone="us-east5-b", unit_prices={"tpu": 0.1}))
    failed, result = _call(http, "draft_workload", {"name": "job", "command": "train", **_TARGET}, headers=DEV_ALICE)
    assert not failed, result
    draft = result["draft"]
    failed, report = _call(http, "preflight_workload", draft, headers=DEV_ALICE)
    assert not failed and report["capacity"]["decision"] == "reuse", report
    assert report["capacity"]["estimated_cost_usd"] == 16
    assert [row["pool_id"] for row in report["estimate"]["candidates"]] == ["east"]
    assert "private-" not in json.dumps(report)
    args = draft | {"capacity_fingerprint": report["capacity_fingerprint"], "idempotency_key": "reuse"}
    failed, result = _call(http, "submit_workload", args | {"capacity_fingerprint": _KEY}, headers=DEV_ALICE)
    assert failed and result["status"] == 409, result
    for replay in (False, True):
        failed, result = _call(http, "submit_workload", args, headers=DEV_ALICE)
        assert not failed and result["replayed"] is replay, result
    async with repo.transaction() as tx:
        (workload,) = await tx.list_workloads()
        assert workload.resolved_pool_id == "east" and workload.spec.worker_count == 2
        assert workload.spec.allowed_zones == ("us-east5-a",) and workload.spec.resources_per_cell.tpu == 16
    lookup = {"operation": "submit_workload", "idempotency_key": "reuse"}
    failed, receipt = _call(http, "get_operation_receipt", lookup, headers=DEV_ALICE)
    assert not failed and receipt["workload_id"] == workload.id, receipt


@pytest.mark.parametrize("policy", [False, True])
async def test_blocked_resolution_is_not_a_reservation_and_requires_read_submit(http, policy):
    if policy:
        async with http.app.state.service.repository.transaction() as tx:
            await tx.put_policy(
                rec.PolicyRecord(org_id="acme", project_id="r", updated_by="ops", denied_accelerator_types=("v6e-8",))
            )
    args = {"spec": HELLO, "capacity": _TARGET}
    failed, report = _call(http, "preflight_workload", args, headers=DEV_ALICE)
    assert not failed and report["capacity"]["decision"] == "blocked", report
    assert report["capacity"]["blocking_reasons"] and not report["capacity"]["supply_guaranteed"]
    assert not report["submitted"] and report["eligibility"]["placeable_now"] is False
    other = args | {"org_id": "acme", "project_id": "other"}
    failed, denied = _call(http, "preflight_workload", other, headers=DEV_ALICE)
    assert failed and denied["status"] == 403


def test_conflicts_and_unreviewed_capacity_fail_closed(http, monkeypatch):
    svc = http.app.state.service
    submit = AsyncMock()
    monkeypatch.setattr(svc, "submit_workload", submit)
    args = {"spec": HELLO, "capacity": _TARGET}
    for conflict in (
        {"accelerator_type": "v5p-8"},
        {"capacity_class": "on_demand"},
        {"allowed_zones": ["us-east5-a", "us-east5-b"]},
        {"additional_capacity_classes": ["reserved"]},
        {"metadata": {"eyvan_pool": "fake"}},
        {"worker_count": 1},
        {"cell_group_count": 2},
        {"required_executor": "ray-jobs"},
        {"gang": {"per_replica": {"tpu": 4}}},
        {"estimated_duration_seconds": 3600},
        {"execution": _CALLABLE},
    ):
        for name in ("preflight_workload", "submit_workload"):
            request = args | {"spec": HELLO | conflict}
            if name == "submit_workload":
                request["capacity_fingerprint"] = _KEY
            failed, doc = _call(http, name, request, headers=DEV_ALICE)
            assert failed and doc["status"] in (400, 422) and "private-" not in json.dumps(doc), doc
    for name, request in (
        ("preflight_workload", args | {"duration_hours": 2}),
        ("preflight_workload", args | {"capacity": _TARGET | {"provider_project": "private-project"}}),
        ("preflight_workload", args | {"capacity": _TARGET | {"python": "3.11"}}),
        ("submit_workload", {"spec": HELLO | {"execution": _CALLABLE}}),
        ("submit_workload", args),
        ("submit_workload", {"spec": HELLO, "capacity_fingerprint": _KEY}),
    ):
        failed, doc = _call(http, name, request, headers=DEV_ALICE)
        assert failed and doc["status"] in (400, 422) and "private-" not in json.dumps(doc), doc
    submit.assert_not_awaited()


def test_bridge_does_not_bypass_scoped_review_or_accept_callables(http):
    assert denial_reason("/api/v1/capacity/resolve", "POST")
    assert denial_reason("/api/v1/fleets/{fleet_name}/callables", "POST")
    for body in ({"spec": HELLO | {"execution": _CALLABLE}}, {"spec": HELLO, "capacity": _TARGET}):
        body.update(org_id="acme", project_id="r")
        params = {"method": "POST", "path": "/api/v1/workloads", "body": body}
        failed, result = _call(http, "eyvan_api_call", params, headers=DEV_ALICE)
        assert failed and result["status"] == 403 and "private-" not in json.dumps(result), result
