# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Exact TPU requests go through scoped resolution before managed artifact uploads."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from unittest.mock import Mock

import httpx
import pytest

import eyvan
import eyvan.sdk.client.transport as transport
import eyvan.sdk.execution as execution
from eyvan.artifacts import LocalArtifactStore
from eyvan.capacity.providers.gcp.tpu_discovery import DiscoveredTpu, DiscoveryIndex, DiscoverySnapshot
from eyvan.records import CallableExecution, CapacityClass, WorkloadDefinition, WorkloadRecord
from eyvan.sdk.client.requests import pool_request_json, pool_workload_request
from eyvan.server.api.schemas import CapacityPoolResponse

_ZONE = "us-east5-a"
_FINGERPRINT = "e" * 64
_SCOPE = {"org_id": "acme", "project_id": "research"}
_INTENT = {
    "accelerator_type": "v6e-8",
    "zone": _ZONE,
    "capacity_class": "spot",
    "pods": 1,
    "estimated_duration_seconds": 3600,
}


def _decision(capacity, **overrides):
    return {
        **capacity,
        "decision": "reuse",
        "fleet_name": "selected",
        "pool_id": "pool-1",
        "fingerprint": _FINGERPRINT,
        "hourly_cost_usd": 1.5,
        "estimated_cost_usd": 1.5,
        "blocking_reasons": [],
        "candidates": [],
        "supply_guaranteed": False,
        **overrides,
    }


@pytest.fixture
def plane(monkeypatch, tmp_path):
    requests = []
    overrides = {}

    def respond(request):
        requests.append(request)
        path = request.url.path
        if request.method == "POST" and path == "/api/v1/capacity/resolve":
            capacity = json.loads(request.content)["capacity"]
            return httpx.Response(200, json=_decision(capacity, **overrides))
        if request.method == "PUT" and path.startswith("/api/v1/artifacts/"):
            return httpx.Response(200, json={"uri": "eyvan://" + path.split("/artifacts/")[1]})
        if request.method == "POST" and path == "/api/v1/fleets/selected/callables":
            payload = json.loads(request.content)
            if payload.get("capacity_fingerprint") == "stale":
                return httpx.Response(
                    409,
                    json={
                        "detail": "No matching pool",
                        "code": "no_matching_capacity_pool",
                        "context": {
                            "fleet": "selected",
                            "requested_accelerator_type": "v6e-8",
                            "available_enabled_accelerator_types": [],
                        },
                    },
                )
            record = WorkloadRecord(
                id="wl-exact",
                **_SCOPE,
                created_by="alice",
                spec=WorkloadDefinition(name="train", execution=CallableExecution.model_validate(payload["execution"])),
            )
            return httpx.Response(201, json=record.model_dump(mode="json"))
        raise AssertionError((request.method, path))

    monkeypatch.setattr(execution, "_context", None)
    monkeypatch.setattr(execution, "ensure_loopback_control_plane", lambda endpoint: None)
    monkeypatch.setattr(execution, "discover_node_context", lambda env: None)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("EYVAN_CONFIG_FILE", str(tmp_path / "context.json"))
    monkeypatch.setenv("EYVAN_ORG", "acme")
    monkeypatch.setenv("EYVAN_PROJECT", "research")
    for key in ("EYVAN_FLEET", "EYVAN_URL", "EYVAN_ARTIFACT_URI", "EYVAN_CALLABLE_SIGNING_KEY"):
        monkeypatch.delenv(key, raising=False)
    with httpx.Client(transport=httpx.MockTransport(respond), base_url="http://test") as raw:
        monkeypatch.setattr(transport.httpx, "Client", lambda **kwargs: raw)
        eyvan.init()
        yield requests, overrides


@pytest.fixture
def native(plane, tmp_path, monkeypatch):
    tpu = DiscoveredTpu("selected", "demo-tpus", _ZONE, "trainer", "123", "v6e-8", "spot", "READY", 1)
    index = DiscoveryIndex(tmp_path / "discovered.json")
    snapshot = DiscoverySnapshot(time.time(), (tpu,))
    index.save(snapshot)
    monkeypatch.setattr(index, "refresh", Mock(return_value=snapshot))
    context = replace(
        execution.get_context(), auto_connect_tpus=True, tpu_connector=Mock(return_value=0), tpu_discovery_index=index
    )
    pools = []
    monkeypatch.setattr(context.submitter.client, "list_capacity", Mock(return_value=pools))
    monkeypatch.setattr(execution, "_fleet_status_doc", lambda *a: (False, None))
    monkeypatch.setattr(execution, "_preferred_gcp_project", lambda: None)
    return context, pools, tpu


def _pool(fleet="selected", shape="v6e-8"):
    return CapacityPoolResponse(
        fleet=fleet,
        pool=shape,
        accelerator_type=shape,
        capacity_class="spot",
        region="us-east5",
        zone=_ZONE,
        min_cells=1,
        max_cells=1,
        enabled=True,
    )


@pytest.mark.parametrize("connected", [False, True])
def test_named_exact_request_keeps_zone_and_reviews_original_intent(plane, native, connected):
    requests, _ = plane
    ctx, pools, _ = native
    if connected:
        pools.append(_pool())
    target = "selected" if connected else "trainer"
    eyvan.execute(target, context=ctx, zone=_ZONE, spot=True, workspace=False)(lambda: None).submit()
    resolve, upload, submit = requests
    capacity = json.loads(resolve.content)["capacity"]
    assert capacity == {
        **_INTENT,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "fleet_name": "selected",
    }
    assert upload.method == "PUT"
    body = json.loads(submit.content)
    assert body["capacity"] == capacity and body["capacity_fingerprint"] == _FINGERPRINT
    ctx.tpu_connector.assert_not_called()


@pytest.mark.parametrize(
    "reason",
    [
        "project_policy",
        "budget_exceeded",
        "ambiguous_capacity",
        "invalid_capacity",
        "automatic_capacity_disabled",
        "no_matching_pool",
    ],
)
def test_blocked_exact_request_never_attaches_or_retries(plane, native, reason):
    requests, overrides = plane
    overrides.update(decision="blocked", blocking_reasons=[reason])
    ctx, _, _ = native
    fleet = "selected" if reason == "no_matching_pool" else None
    with pytest.raises(RuntimeError, match=reason):
        eyvan.execute("v6e-8", zone=_ZONE, spot=True, context=ctx, fleet=fleet, workspace=False)(lambda: None).submit()
    ctx.tpu_connector.assert_not_called()
    assert [r.url.path for r in requests] == ["/api/v1/capacity/resolve"]


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("trainer", {"zone": _ZONE}),
        ("trainer", {"capacity_class": "reserved"}),
        ("v5p-8", {"fleet": "trainer"}),
        ("v6e-8", {"fleet": "trainer", "capacity_class": "reserved"}),
        ("v6e-8x2", {}),
        ("typo", {"fleet": "selected"}),
    ],
)
def test_incompatible_requests_do_not_attach_or_upload(plane, native, name, kwargs):
    requests, _ = plane
    ctx, pools, _ = native
    if name == "typo":
        pools.append(_pool())
    with pytest.raises((ValueError, eyvan.EyvanPlacementError)):
        eyvan.execute(name, context=ctx, workspace=False, **kwargs)(lambda: None).submit()
    ctx.tpu_connector.assert_not_called()
    assert not requests


def test_noncatalog_shape_is_not_an_alias_for_first_pool_in_explicit_fleet(plane, native):
    requests, _ = plane
    ctx, pools, _ = native
    pools.extend([_pool(), _pool(shape="v9e-32")])
    eyvan.execute("v9e-32", context=ctx, fleet="selected", workspace=False)(lambda: None).submit()
    assert json.loads(requests[-1].content)["accelerator_type"] == "v9e-32"
    ctx.tpu_connector.assert_not_called()


@pytest.mark.parametrize(("target", "fleet"), [("trainer", None), ("v6e-8", "trainer")])
def test_connected_alias_cannot_shadow_another_nodes_exact_name(plane, native, target, fleet):
    requests, _ = plane
    ctx, pools, _ = native
    pools.append(_pool("tpu-trainer-deadbeef"))
    with pytest.raises(ValueError, match=r"ambiguous|more than one"):
        eyvan.execute(target, fleet=fleet, context=ctx, workspace=False)(lambda: None).submit()
    ctx.tpu_connector.assert_not_called()
    assert not requests


def test_missing_class_is_rejected_before_lazy_init(monkeypatch):
    monkeypatch.setattr(execution, "_context", None)
    init = Mock(side_effect=AssertionError("invalid request must not initialize a fleet"))
    monkeypatch.setattr(execution, "init", init)
    with pytest.raises(ValueError, match="capacity_class"):
        eyvan.execute("trainer", zone=_ZONE, workspace=False)(lambda: None).submit()
    init.assert_not_called()


def test_shape_fallback_requires_a_unique_ready_target(plane, native):
    requests, _ = plane
    ctx, _, tpu = native
    other = replace(tpu, fleet="other", name="second", node_id="456")
    ctx.tpu_discovery_index.save(DiscoverySnapshot(time.time(), (tpu, other)))
    with pytest.raises(ValueError, match="more than one"):
        eyvan.execute("v6e-8", context=ctx, workspace=False)(lambda: None).submit()
    ctx.tpu_connector.assert_not_called()
    assert not requests


@pytest.mark.parametrize("fleet", ["selected", "trainer"])
@pytest.mark.parametrize("cells", [[], [{"state": "ready"}]])
def test_recreated_node_requires_operator_review_even_via_alias(plane, native, monkeypatch, fleet, cells):
    requests, _ = plane
    ctx, _, _ = native
    doc = {"pools": [{"capacity_backend": "gcp-attach", "provider_options": {"tpu_node_id": "old-id"}}], "cells": cells}
    monkeypatch.setattr(
        execution, "_fleet_status_doc", lambda _, name: (True, doc) if name == "selected" else (False, None)
    )
    with pytest.raises(RuntimeError, match=r"recreated.*--fleet"):
        eyvan.execute("v6e-8", fleet=fleet, context=ctx, workspace=False)(lambda: None).submit()
    ctx.tpu_connector.assert_not_called()
    assert not requests


def test_named_single_node_cannot_satisfy_multislice(plane, native):
    requests, _ = plane
    ctx, _, _ = native
    config = eyvan.TpuConfig("trainer", pods=2)
    with pytest.raises(ValueError, match=r"single|multi"):
        eyvan.execute(config, context=ctx, workspace=False)(lambda: None).submit()
    ctx.tpu_connector.assert_not_called()
    assert not requests


def test_same_fleet_with_multiple_shapes_requires_explicit_shape(plane, native):
    requests, _ = plane
    ctx, pools, _ = native
    pools.extend([_pool(), _pool(shape="v5p-8")])
    ctx.tpu_discovery_index.save(DiscoverySnapshot(time.time()))
    ctx.tpu_discovery_index.refresh.return_value = DiscoverySnapshot(time.time())
    with pytest.raises(ValueError, match=r"ambiguous|more than one"):
        eyvan.execute("selected", context=ctx, workspace=False)(lambda: None).submit()
    ctx.tpu_connector.assert_not_called()
    assert not requests


@pytest.mark.parametrize("name", ["trainer", "v6e-8"])
def test_stale_discovery_is_refreshed_before_attachment(plane, native, name):
    ctx, _, tpu = native
    ctx.tpu_discovery_index.save(DiscoverySnapshot(0.0, (replace(tpu, project="old-project"),)))
    eyvan.execute(name, context=ctx, workspace=False)(lambda: None).submit()
    ctx.tpu_discovery_index.refresh.assert_called_once()
    assert ctx.tpu_connector.call_args.args[1] == "demo-tpus"


def test_callable_does_not_implicitly_upload_home(plane, tmp_path):
    requests, _ = plane
    source = tmp_path / "train.py"
    source.write_text("def train(): return 1")
    (tmp_path / "unrelated.txt").write_text("private-test-data")

    def train():
        return 1

    train.__code__ = train.__code__.replace(co_filename=str(source))
    eyvan.execute("v6e-8", zone=_ZONE, spot=True)(train).submit()
    assert not any("/artifacts/workspaces/" in r.url.path for r in requests)
    assert not json.loads(requests[-1].content)["execution"].get("workspace_uri")

    project = tmp_path / "project"
    project.mkdir()
    source = source.rename(project / source.name)
    train.__code__ = train.__code__.replace(co_filename=str(source))
    eyvan.execute("v6e-8", zone=_ZONE, spot=True)(train).submit()
    assert json.loads(requests[-1].content)["execution"]["workspace_uri"]


@pytest.mark.parametrize("alias", [True, False])
def test_exact_submission_reuses_original_capacity_and_returns_job(plane, alias):
    requests, overrides = plane
    if alias:
        overrides["decision"] = "would_create"
        decorate = eyvan.execute(tpu="v6e-8", zone=_ZONE, spot=True, workspace=False)
    else:
        decorate = eyvan.execute("v6e-8", zone=_ZONE, capacity_class="spot", workspace=False)

    @decorate
    def train(value):
        return value + 1

    assert not requests
    job = train.submit(2)
    assert isinstance(job, eyvan.EyvanJob) and job.id == "wl-exact"
    resolve, upload, submit = requests
    assert resolve.url.path == "/api/v1/capacity/resolve"
    assert upload.url.path.startswith("/api/v1/artifacts/callables/")
    assert submit.url.path == "/api/v1/fleets/selected/callables"
    body = json.loads(submit.content)
    capacity = {**_INTENT, "python": f"{sys.version_info.major}.{sys.version_info.minor}"}
    assert json.loads(resolve.content) == {**_SCOPE, "capacity": capacity}
    assert body["capacity"] == capacity
    assert body["capacity_fingerprint"] == _FINGERPRINT
    assert body["execution"]["python"] == capacity["python"]
    assert "zone" not in body
    assert submit.headers["Idempotency-Key"] == body["metadata"]["eyvan_invocation_id"]


def test_tpu_config_preserves_exact_fleet_class_pods_and_retry_options(plane):
    requests, _ = plane
    config = eyvan.TpuConfig("v6e-8", 2, 7, capacity_class=CapacityClass.RESERVED, zone=_ZONE)

    @eyvan.execute(config, workspace=False, fleet="selected", reclaim_policy="stop")
    def train():
        pass

    train.remote()
    capacity = json.loads(requests[0].content)["capacity"]
    assert capacity["fleet_name"] == "selected"
    assert capacity["zone"] == _ZONE
    assert capacity["pods"] == 2
    assert capacity["capacity_class"] == "reserved"
    body = json.loads(requests[-1].content)
    assert body["capacity"] == capacity
    assert body["max_retries"] == 7 and body["reclaim_policy"] == "stop"


@pytest.mark.parametrize(
    ("decision", "message"),
    [
        ({"decision": "blocked", "blocking_reasons": ["budget exhausted"]}, "budget exhausted"),
        ({"zone": "us-east5-b"}, "zone"),
        ({"accelerator_type": "v6e-16"}, "accelerator_type"),
        ({"capacity_class": "reserved"}, "capacity_class"),
        ({"fleet_name": "elsewhere"}, "fleet"),
        ({"fingerprint": None}, "Incomplete"),
    ],
)
def test_refusal_precedes_callable_and_workspace_uploads(plane, tmp_path, decision, message):
    requests, overrides = plane
    overrides.update(decision)

    @eyvan.execute("v6e-8", zone=_ZONE, capacity_class="spot", fleet="selected", workspace=tmp_path)
    def train():
        pass

    with pytest.raises(RuntimeError, match=message):
        train.submit()
    assert [r.url.path for r in requests] == ["/api/v1/capacity/resolve"]


def test_stale_placement_does_not_retry_with_another_fleet_or_class(plane):
    requests, overrides = plane
    overrides["fingerprint"] = "stale"

    @eyvan.execute("v6e-8", zone=_ZONE, spot=True, fleet="selected", workspace=False)
    def train():
        pass

    with pytest.raises(eyvan.EyvanPlacementError):
        train.submit()
    assert [r.method for r in requests] == ["POST", "PUT", "POST"]


def test_custom_submitter_retains_its_signing_protocol_and_receives_zone(plane, tmp_path):
    requests, _ = plane
    captured = []

    class CustomSubmitter:
        def submit_callable(self, request):
            captured.append(request)

    context = eyvan.init(
        fleet="selected", artifact_store=LocalArtifactStore(tmp_path), submitter=CustomSubmitter(), signing_key=b"test"
    )

    @eyvan.execute("v6e-8", context=context, zone=_ZONE, spot=True, workspace=False)
    def train():
        pass

    train.submit()
    assert not requests
    (submission,) = captured
    assert submission.fleet == "selected" and submission.tpu.zone == _ZONE
    assert submission.artifact.signature


def test_conflicting_aliases_and_implicit_class_fail_before_submission(plane):
    requests, _ = plane
    with pytest.raises(ValueError, match="tpu"):
        eyvan.execute("v6e-8", tpu="v5p-16", zone=_ZONE, spot=True)
    with pytest.raises(ValueError, match="spot"):
        eyvan.execute(tpu="v6e-8", zone=_ZONE, capacity_class="reserved", spot=True)
    with pytest.raises(ValueError, match="capacity_class"):
        eyvan.execute("v6e-8", zone=_ZONE, workspace=False)(lambda: None).submit()
    with pytest.raises(ValueError, match="zone"):
        eyvan.TpuConfig("v6e-8", zone="  ", capacity_class=CapacityClass.SPOT)
    assert not requests


@pytest.mark.parametrize("partial", [{"chips": 1}, {"chips_indexes": (0, 2)}])
def test_exact_zone_rejects_partial_chips_before_resolution_or_upload(plane, partial):
    requests, _ = plane
    with pytest.raises(ValueError, match=r"chips.*zone"):
        config = eyvan.TpuConfig("v6e-8", zone=_ZONE, capacity_class=CapacityClass.SPOT, **partial)
        eyvan.execute(config, workspace=False)(lambda: None).submit()
    assert not requests


def test_legacy_fleet_submission_skips_resolution_and_omits_optional_fields(plane):
    requests, _ = plane

    @eyvan.execute(eyvan.TpuConfig("v6e-8"), fleet="selected", workspace=False)
    def train():
        pass

    train.submit()
    upload, submit = requests
    assert upload.method == "PUT"
    body = json.loads(submit.content)
    assert "capacity" not in body and "capacity_fingerprint" not in body


async def test_async_resolution_and_command_submission_share_optional_intent():
    from eyvan.capacity.intent import CapacityDecision, CapacityIntent

    def respond(request):
        assert request.method == "POST" and request.url.path == "/api/v1/capacity/resolve"
        assert json.loads(request.content) == {**_SCOPE, "capacity": _INTENT}
        return httpx.Response(200, json=_decision(_INTENT))

    capacity = CapacityIntent.model_validate(_INTENT)
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), base_url="http://test") as raw:
        client = eyvan.AsyncEyvanClient(client=raw)
        decision = await client.resolve_capacity(**_SCOPE, capacity=capacity)
    assert isinstance(decision, CapacityDecision)
    request = pool_workload_request(
        **_SCOPE, command="true", capacity=_INTENT, capacity_fingerprint=decision.fingerprint
    )
    body = pool_request_json(request)
    assert body["capacity"] == _INTENT
    assert body["capacity_fingerprint"] == _FINGERPRINT
