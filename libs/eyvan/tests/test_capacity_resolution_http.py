# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Exercise the shared capacity intent through the real, in-process HTTP router."""

import pytest
from pydantic import ValidationError
from test_mcp_server import DEV_ALICE, HELLO, _client

from eyvan import records as rec
from eyvan._internal.platform import EyvanPlatformConfig
from eyvan.server.api import schemas

_SCOPE = {"org_id": "acme", "project_id": "r"}
_TARGET = {"accelerator_type": "v6e-8", "zone": "us-east5-a", "capacity_class": "spot"}
_RESOLVE = "/api/v1/capacity/resolve"


def _pool(**kwargs):
    return rec.CapacityPoolRecord(
        id="research/v6e-8",
        fleet_name="research",
        node_type="v6e-8",
        provider="gcp",
        capacity_backend="gcp-tpu",
        provider_project="private-billing-project",
        region="us-east5",
        capacity=rec.ResourceLimits(tpu=8),
        allocatable=rec.ResourceLimits(tpu=8),
        unit_prices={"tpu": 0.25},
        agent_endpoint="http://private-agent:8080",
        **_TARGET,
        **kwargs,
    )


def test_capacity_intent_is_optional_on_legacy_requests_and_does_not_accept_provider_settings():
    assert hasattr(schemas, "CapacityResolveRequest")
    plain = schemas.WorkloadSubmitRequest(**_SCOPE, spec=HELLO)
    cmd = schemas.PoolWorkloadSubmitRequest(**_SCOPE, command="python train.py")
    for request in (plain, cmd):
        assert {"capacity", "capacity_fingerprint"}.isdisjoint(request.model_dump(mode="json"))
    for override in (
        {"provider_project": "not-mine"},
        {"agent_endpoint": "http://private.invalid"},
        {"runtime": {}},
        {"accelerator_type": "../other"},
        {"zone": ""},
        {"pods": True},
        {"pods": 0},
        {"estimated_duration_seconds": -1},
    ):
        with pytest.raises(ValidationError):
            schemas.CapacityResolveRequest(**_SCOPE, capacity=_TARGET | override)
    reviewed = schemas.PoolWorkloadSubmitRequest(
        **_SCOPE, command="python train.py", capacity=_TARGET, capacity_fingerprint="a" * 64
    )
    assert reviewed.capacity.capacity_class is rec.CapacityClass.SPOT
    assert reviewed.model_dump(mode="json")["capacity"]["zone"] == "us-east5-a"


def test_provenance_roundtrips_only_for_automatic_records():
    legacy = _pool()
    assert not any(k.startswith("automatic_") for k in legacy.model_dump())
    assert not any(k.startswith("automatic_") for k in legacy.make_cell("legacy").model_dump())
    pool = _pool(owner_org_id="acme", automatic_project_id="r", automatic_policy_id="trusted-policy")
    cell = rec.CellRecord.model_validate_json(pool.make_cell("generated").model_dump_json())
    assert (cell.automatic_org_id, cell.automatic_project_id) == ("acme", "r")
    assert cell.automatic_policy_id == "trusted-policy"
    assert pool.template_fingerprint != legacy.template_fingerprint
    with pytest.raises(ValidationError, match="automatic"):
        _pool(automatic_project_id="r")
    job = rec.WorkloadRecord(id="job", created_by="alice", **_SCOPE, spec=HELLO)
    assert "resolved_pool_id" not in job.model_dump()
    admitted = job.model_copy(update={"resolved_pool_id": pool.id})
    assert rec.WorkloadRecord.model_validate_json(admitted.model_dump_json()).resolved_pool_id == pool.id


def test_empty_plane_is_read_only_without_an_operator_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    client = _client(team_mode=False)
    body = _SCOPE | {"capacity": _TARGET}
    response = client.post(_RESOLVE, json=body, headers=DEV_ALICE)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["decision"] == "blocked" and result["blocking_reasons"]
    assert not result["supply_guaranteed"] and result["estimated_cost_usd"] is None
    assert client.post(_RESOLVE, json=body, headers={}).status_code in (401, 403)
    assert client.post(_RESOLVE, json=body | {"project_id": "other"}, headers=DEV_ALICE).status_code == 403
    assert client.post(_RESOLVE, json=body | {"provider_account": "root"}, headers=DEV_ALICE).status_code == 422
    assert client.get("/api/v1/workloads", params=_SCOPE, headers=DEV_ALICE).json() == []


def test_platform_rejects_an_incomplete_automatic_capacity_policy_without_echoing_input():
    assert EyvanPlatformConfig.from_document({}).automatic_capacity is None
    with pytest.raises(ValueError, match="invalid automatic_capacity") as error:
        EyvanPlatformConfig.from_document({"automatic_capacity": {"provider_account": "private-account"}})
    assert "private-account" not in str(error.value)


@pytest.mark.anyio
async def test_http_preview_authorizes_and_pins_an_existing_pool_without_provider_access(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    client = _client(team_mode=False)
    pool = _pool()
    repository = client.app.state.service.repository
    async with repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
    body = _SCOPE | {"capacity": _TARGET}
    preview = client.post(_RESOLVE, json=body, headers=DEV_ALICE)
    assert preview.status_code == 200 and "private-" not in preview.text, preview.text
    decision = preview.json()
    assert decision["decision"] == "reuse" and decision["pool_id"] == pool.id
    assert decision["estimated_cost_usd"] == 2 and not decision["supply_guaranteed"]
    url = f"/api/v1/fleets/{pool.fleet_name}/node-types/{pool.accelerator_type}/workloads"
    headers = DEV_ALICE | {"Idempotency-Key": "run-once"}
    payload = body | {"command": "python train.py", "zone": pool.zone, "capacity_fingerprint": decision["fingerprint"]}
    first = client.post(url, json=payload, headers=headers)
    assert first.status_code == 201, first.text
    assert first.json()["spec"]["required_labels"]["eyvan_pool"] == pool.id
    second = client.post(url, json=payload, headers=headers)
    assert second.status_code == 200 and second.json()["id"] == first.json()["id"]
    assert client.post(url, json=payload | {"command": "changed"}, headers=headers).status_code == 409
