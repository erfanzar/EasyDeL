# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Exercise the serving handlers against the real in-memory control plane."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest
from test_mcp_server import _client

from eyvan import records as rec
from eyvan.config import EyvanSettings
from eyvan.domain.inference_telemetry import parse_replica_telemetry
from eyvan.server.api.mcp_routes import McpScope, McpToolError
from eyvan.server.api.mcp_serving import deployment_health, preview_deployment, preview_scale
from eyvan.server.controller import EyvanController, InferenceTelemetryScrapeResult
from eyvan.server.service.errors import NotFoundError

pytestmark = pytest.mark.anyio
SCOPE = McpScope("acme", "r")
TARGET = {"deployment_id": "inf_test"}
SPEC = {
    "slug": "private-test",
    "name": "private-name",
    "engine_spec": {"model": "private-model", "environment": {"LABEL": "private-env"}},
    "capacity_policy": {"shape": "v5p-8"},
}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def service(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    return _client().app.state.service


def _principal(role):
    return rec.Principal(subject="alice", grants=(rec.RoleGrant(role=role, org_id="acme", project_id="r"),))


OPERATOR = _principal(rec.Role.PROJECT_OPERATOR)
VIEWER = _principal(rec.Role.PROJECT_VIEWER)
ADMIN = _principal(rec.Role.FLEET_ADMIN)


async def _seed(service, state="active", **overrides):
    dep = rec.InferenceDeploymentRecord(
        id="inf_test",
        org_id="acme",
        project_id="r",
        owner="other",
        coordinator_workload_id="private-workload",
        api_key_prefix="private-prefix",
        api_key_sha256="f" * 64,
        api_key_sealed="private-sealed",
        state=state,
        **(SPEC | overrides),
    )
    async with service.repository.transaction() as tx:
        await tx.put_inference_deployment(dep)
    return dep


async def _replica(service, index, state="ready", age=0, **metrics):
    async with service.repository.transaction() as tx:
        await tx.put_inference_replica(
            rec.InferenceReplicaRecord(
                deployment_id="inf_test",
                replica_id=f"private-{index}",
                state=state,
                zone="private-zone",
                endpoint_url="https://private-url",
                telemetry=rec.InferenceReplicaTelemetry(
                    observed_at=rec.utcnow() - timedelta(seconds=age), observed_metrics=tuple(metrics), **metrics
                ),
            )
        )


async def _scrape_roundtrip(service, dep, body, health=None):
    controller = EyvanController(service.repository, service, settings=EyvanSettings())
    sample = parse_replica_telemetry(content_type="text/plain", body=body, health_body=health)
    detail = await service.get_inference_deployment_detail(ADMIN, dep.id)
    assert await controller._apply_scrape_result(
        dep, detail.replicas[0], None, InferenceTelemetryScrapeResult(True, sample), rec.utcnow()
    )
    async with service.repository.transaction() as tx:
        rep = await tx.get_inference_replica("private-0")
        restored = rec.InferenceReplicaRecord.model_validate_json(rep.model_dump_json())
        await tx.put_inference_replica(restored)
    return restored.telemetry


@pytest.mark.parametrize("body", ["{}", "", '{"engine_metrics":{"a":{"running_requests":0},"b":{}}}'])
async def test_missing_counters_survive_roundtrip_as_unknown(service, body):
    dep = await _seed(service, desired_replicas=2)
    await _replica(service, 0)
    await _scrape_roundtrip(service, dep, body)
    health = await deployment_health(service, VIEWER, SCOPE, TARGET)
    assert all(health["ready_telemetry"][k] is None for k in ("running_requests", "waiting_requests", "active_tokens"))
    args = TARGET | {"desired_replicas": 2}
    assert (await preview_scale(service, OPERATOR, SCOPE, args))["autoscale"]["action"] is None
    await _scrape_roundtrip(
        service,
        dep,
        "vllm:kv_cache_usage_perc 0\nesurge_scheduled_tokens 0\nesurge_running_requests 0",
        '{"pending_requests":0}',
    )
    health = await deployment_health(service, VIEWER, SCOPE, TARGET)
    assert all(health["ready_telemetry"][k] == 0 for k in ("running_requests", "waiting_requests", "active_tokens"))
    assert (await preview_scale(service, OPERATOR, SCOPE, args))["autoscale"]["action"] == "scale_in"


async def test_missing_queue_and_legacy_rows_are_not_idle(service):
    dep = await _seed(service, desired_replicas=2)
    await _replica(service, 0)
    args = TARGET | {"desired_replicas": 2}
    await _scrape_roundtrip(service, dep, "vllm:kv_cache_usage_perc 0\nesurge_running_requests 0")
    tel = (await deployment_health(service, VIEWER, SCOPE, TARGET))["ready_telemetry"]
    assert tel["running_requests"] == 0 and tel["waiting_requests"] is None
    plan = await preview_scale(service, OPERATOR, SCOPE, args)
    assert plan["autoscale"]["exclusions"] == {"missing_requests": 1} and plan["autoscale"]["action"] is None
    async with service.repository.transaction() as tx:
        rep = await tx.get_inference_replica("private-0")
        legacy = rep.model_dump_json(exclude={"telemetry": {"observed_metrics"}})
        await tx.put_inference_replica(rec.InferenceReplicaRecord.model_validate_json(legacy))
    tel = (await deployment_health(service, VIEWER, SCOPE, TARGET))["ready_telemetry"]
    assert tel["running_requests"] is None and tel["waiting_requests"] is None
    assert (await preview_scale(service, OPERATOR, SCOPE, args))["autoscale"]["action"] is None


async def test_retained_gauges_do_not_support_preview(service):
    dep = await _seed(service)
    await _replica(service, 0)
    health = '{"running_requests":0,"pending_requests":0,"max_generation_slots":32}'
    await _scrape_roundtrip(
        service, dep, '{"engine_metrics":{"a":{"kv_cache_utilization":0.95,"aggregate":{"mean_ttft_s":0.1}}}}', health
    )
    args = TARGET | {"desired_replicas": 1}
    current = await preview_scale(service, OPERATOR, SCOPE, args)
    assert current["autoscale"]["action"] == "scale_out" and current["routing"]["preferred_load"] == 0
    retained = await _scrape_roundtrip(service, dep, "{}", health)
    assert retained.kv_cache_utilization == 0.95 and retained.ttft_ms_ewma == 100
    plan = await preview_scale(service, OPERATOR, SCOPE, args)
    assert plan["autoscale"]["action"] is None and plan["routing"]["preferred_load"] is None
    assert plan["routing"]["exclusions"]["missing_kv"] == 1
    assert (await deployment_health(service, VIEWER, SCOPE, TARGET))["ready_telemetry"][
        "max_recorded_ttft_ms_ewma"
    ] is None
    await _scrape_roundtrip(service, dep, "vllm:kv_cache_usage_perc 0", health)
    plan = await preview_scale(service, OPERATOR, SCOPE, args)
    assert plan["routing"]["exclusions"]["missing_ttft"] == 1 and plan["routing"]["preferred_load"] is None


async def test_mixed_warned_ready_coverage(service):
    await _seed(service, desired_replicas=2)
    metrics = dict(
        running_requests=0, waiting_requests=0, kv_cache_utilization=0, ttft_ms_ewma=5, max_generation_slots=32
    )
    await _replica(service, 0, **metrics)
    await _replica(service, 1, "preemption_warn", age=90, **metrics)
    doc = await deployment_health(service, VIEWER, SCOPE, TARGET)
    assert doc["ready_replicas"] == 2 and doc["preemption_warn_replicas"] == 1
    assert doc["ready_telemetry"]["stale"] == 1 and doc["ready_telemetry"]["running_requests"] is None
    plan = await preview_scale(service, OPERATOR, SCOPE, TARGET | {"desired_replicas": 2})
    assert plan["routing"]["coverage"] == "mixed" and plan["routing"]["exclusions"] == {"stale": 1}
    assert plan["routing"]["preferred_load"] is None and plan["autoscale"]["action"] is None


async def test_health_and_cooldown_use_bounded_decision_history(service):
    await _seed(service)
    await _replica(
        service,
        0,
        age=2,
        running_requests=16,
        waiting_requests=4,
        kv_cache_utilization=0.1,
        ttft_ms_ewma=12,
        tokens_per_second=0,
    )
    await _replica(service, 1, "draining", consecutive_health_failures=2)
    async with service.repository.transaction() as tx:
        for i in range(1, 8):
            await tx.put_inference_decision(
                rec.InferenceDecisionRecord(
                    sequence=i,
                    deployment_id="inf_test",
                    kind="scale_out" if i == 1 else "drain_start",
                    from_replicas=1,
                    to_replicas=1,
                    reason="private-note",
                    metrics_snapshot={"private-key": 1},
                    decided_at=rec.utcnow() - timedelta(seconds=20 - i),
                )
            )
    health = await deployment_health(service, VIEWER, SCOPE, TARGET)
    assert health["draining_replicas"] == 1 and health["consecutive_health_failures"] == 2
    assert health["placement"]["placed_replicas"] == 2
    assert [d["sequence"] for d in health["latest_decisions"]] == [7, 6, 5, 4, 3]
    tel = health["ready_telemetry"]
    assert tel["oldest_probe_age_s"] >= 2 and tel["last_recorded_tokens_per_second"] == 0
    assert tel["max_recorded_ttft_ms_ewma"] == 12 and tel["max_recorded_tpot_ms_ewma"] is None
    assert tel["unavailable"]["max_recorded_tpot_ms_ewma"]
    args = TARGET | {"desired_replicas": 1}
    blocked = await preview_scale(service, OPERATOR, SCOPE, args)
    assert blocked["autoscale"]["scale_up_cooldown_remaining_s"] > 0 and blocked["autoscale"]["action"] is None
    args["scenario"] = {"scale_up_cooldown_s": 5, "additional_waiting_requests": 40, "budget_pods": 2}
    plan = await preview_scale(service, OPERATOR, SCOPE, args)
    assert plan["autoscale"]["action"] == "scale_out" and plan["autoscale"]["to_replicas"] == 4
    assert plan["autoscale"]["capacity"]["budget_shortfall_pods"] == 2
    assert plan["capacity"]["budget_shortfall_pods"] == 0
    assert not plan["training_world_resize"] and "private-" not in json.dumps([health, plan])


@pytest.mark.parametrize("fault", [{"age": 80}, {"age": -60}, {"last_probe_error": "private-error"}, {}])
async def test_unreliable_load_is_not_idle(service, fault):
    await _seed(service, desired_replicas=2)
    await _replica(service, 1, running_requests=0, waiting_requests=0, kv_cache_utilization=0)
    await _replica(service, 2, **fault)
    doc = await preview_scale(service, OPERATOR, SCOPE, TARGET | {"desired_replicas": 2})
    assert doc["autoscale"]["to_replicas"] is None and doc["autoscale"]["reason"]
    assert "private-" not in json.dumps(doc)


async def test_idle_warmup_and_capacity_constraints(service):
    dep = await _seed(
        service,
        last_request_at=rec.utcnow() - timedelta(hours=1),
        capacity_policy={"shape": "v5p-8", "zones": ["private-zone"], "pods": 2},
    )
    await _replica(
        service,
        0,
        running_requests=0,
        waiting_requests=0,
        max_generation_slots=32,
        kv_cache_utilization=0,
        ttft_ms_ewma=1,
    )
    args = TARGET | {"desired_replicas": 1, "min_replicas": 0}
    idle = await preview_scale(service, OPERATOR, SCOPE, args)
    assert idle["autoscale"]["action"] == "scale_to_zero" and idle["routing"]["preferred_load"] == 0
    await _replica(service, 1, "warming")
    args["scenario"] = {"additional_waiting_requests": 17}
    warm = await preview_scale(service, OPERATOR, SCOPE, args)
    assert warm["autoscale"]["action"] is None and warm["autoscale"]["warming_replicas"] == 1
    args.update(desired_replicas=3, scenario={"budget_pods": 5, "unavailable_zones": ["private-zone"]})
    doc = await preview_scale(service, OPERATOR, SCOPE, args)
    assert doc["capacity"]["required_pods"] == 6 and doc["capacity"]["budget_shortfall_pods"] == 1
    assert doc["capacity"]["eligible_zones"] == 0 and doc["routing"]["preferred_load"] is None
    assert not doc["capacity"]["feasible"] and "private-" not in json.dumps(doc)
    assert await service.get_inference_deployment(ADMIN, dep.id) == dep
    for bad in ({"budget_pods": True}, {"unavailable_zones": "private-zone"}, {"scale_down_cooldown_s": 0}):
        with pytest.raises(McpToolError) as err:
            await preview_scale(service, OPERATOR, SCOPE, args | {"scenario": bad})
        assert err.value.status == 422


@pytest.mark.parametrize(
    ("handler", "args"),
    [(deployment_health, TARGET), (preview_scale, TARGET | {"desired_replicas": 1})],
)
async def test_deployment_id_respects_selected_scope_even_for_admin(service, handler, args):
    await _seed(service)
    expected = await handler(service, ADMIN, SCOPE, args)
    assert await handler(service, ADMIN, McpScope(None, None), args) == expected
    for scope in (McpScope("acme", "other"), McpScope("other", "r")):
        with pytest.raises(McpToolError) as err:
            await handler(service, ADMIN, scope, args)
        assert err.value.status == 404 and str(err.value) == "Deployment not found"


async def test_health_reports_only_complete_fresh_ready_counters(service):
    await _seed(service)
    now = rec.utcnow()

    async def add(index, **fields):
        async with service.repository.transaction() as tx:
            await tx.put_inference_replica(
                rec.InferenceReplicaRecord(
                    deployment_id="inf_test",
                    replica_id=f"private-{index}",
                    state="ready",
                    endpoint_url="https://private-url",
                    telemetry=rec.InferenceReplicaTelemetry(
                        observed_metrics=tuple(k for k in fields if k != "observed_at"), **fields
                    ),
                )
            )

    await add(0, observed_at=now, running_requests=2, waiting_requests=0)
    doc = await deployment_health(service, VIEWER, SCOPE, TARGET)
    assert not doc["can_manage"]
    tel = doc["ready_telemetry"]
    assert tel["running_requests"] == 2 and tel["waiting_requests"] == 0 and tel["active_tokens"] is None
    await add(1, observed_at=now - timedelta(minutes=5), running_requests=100)
    await add(2)
    await add(3, observed_at=now + timedelta(minutes=5))
    await add(4, observed_at=now, last_probe_error="private-error")
    doc = await deployment_health(service, VIEWER, SCOPE, TARGET)
    assert doc["ready_replicas"] == 5
    tel = doc["ready_telemetry"]
    assert all(tel[key] == 1 for key in ("fresh", "stale", "missing", "future", "failed"))
    assert tel["running_requests"] is None and "private-" not in json.dumps(doc)
    with pytest.raises(McpToolError) as err:
        await deployment_health(service, VIEWER, SCOPE, {"deployment_id": "private-id"})
    assert err.value.status == 404 and "private-" not in str(err.value)


async def test_preview_scale_checks_current_permissions_and_state_without_writes(service):
    original = await _seed(service)
    args = TARGET | {"desired_replicas": 0, "min_replicas": 0}
    doc = await preview_scale(service, OPERATOR, SCOPE, args)
    assert not doc["submitted"] and doc["projected_state"] == "scaled_to_zero"
    assert "private-" not in json.dumps(doc)
    with pytest.raises(McpToolError) as err:
        await preview_scale(service, VIEWER, SCOPE, args)
    assert err.value.status == 403
    for invalid in (
        {},
        {"desired_replicas": False},
        {"desired_replicas": 0},
        {"desired_replicas": 2, "max_replicas": 1},
    ):
        with pytest.raises(McpToolError) as err:
            await preview_scale(service, OPERATOR, SCOPE, TARGET | invalid)
        assert err.value.status == 422
    detail = await service.get_inference_deployment_detail(OPERATOR, "inf_test")
    assert detail.deployment == original and not detail.decisions
    await _seed(service, "deleting")
    with pytest.raises(McpToolError) as err:
        await preview_scale(service, OPERATOR, SCOPE, args)
    assert err.value.status == 409


async def test_preview_creation_validates_locally_without_secrets_or_storage(service, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("preview must not prepare secrets or submit")

    monkeypatch.setattr("eyvan.server.service._inference_helpers.prepare_inference_key", forbidden)
    monkeypatch.setattr(service, "create_inference_deployment", forbidden)
    doc = await preview_deployment(service, OPERATOR, SCOPE, {"spec": SPEC})
    assert doc["unchecked"] and not doc["submitted"] and not doc["placement_guaranteed"]
    assert doc["desired_replicas"] == 1 and "private-" not in json.dumps(doc)
    with pytest.raises(McpToolError) as err:
        await preview_deployment(service, VIEWER, SCOPE, {"spec": SPEC})
    assert err.value.status == 403
    for invalid in (
        {"api_key": "private-api-key"},
        {"org_id": "private-org"},
        {"slug": "bad slug"},
        {"engine_spec": {"workflow_id": "private-missing"}},
        {"router_policy": {"private-invalid": 1}},
    ):
        with pytest.raises(McpToolError) as err:
            await preview_deployment(service, OPERATOR, SCOPE, {"spec": SPEC | invalid})
        assert "private-" not in str(err.value)
    async with service._read_session() as tx:
        assert not await tx.list_inference_deployments() and not await tx.list_workloads() and not await tx.list_events()
    await _seed(service)
    with pytest.raises(McpToolError) as err:
        await preview_deployment(service, OPERATOR, SCOPE, {"spec": SPEC})
    assert err.value.status == 409


async def _workflow(service, org="acme", project="r"):
    return await service.create_workflow(
        ADMIN,
        org_id=org,
        project_id=project,
        name="private-workflow",
        elarge_config={"config": {"model": {"name_or_path": "private-model"}}, "actions": ["serve"]},
        runtime={"install_mode": "preinstalled"},
        hardware={"shape": "v5p-8"},
        environment={"LABEL": "private-source"},
    )


async def test_preview_reports_resolved_workflow_snapshot_without_source(service):
    wf, first = await _workflow(service)
    _, latest, _ = await service.update_workflow(ADMIN, wf.id, environment={"LABEL": "private-update"})
    assert latest.version > first.version
    for fields, version in [({}, latest.version), ({"workflow_version": first.version}, first.version)]:
        spec = SPEC | {"engine_spec": {"workflow_id": wf.id, **fields}}
        doc = await preview_deployment(service, ADMIN, SCOPE, {"spec": spec})
        assert doc["workflow_version"] == version
        assert "snapshot" in doc["note"] and "not a reservation" in doc["note"]
        assert "private-" not in json.dumps(doc) and wf.id not in json.dumps(doc)


@pytest.mark.parametrize(("org", "project"), [("acme", "other"), ("other", "r")])
async def test_preview_rejects_visible_workflow_from_another_scope(service, org, project):
    wf, _ = await _workflow(service, org, project)
    spec = SPEC | {"engine_spec": {"workflow_id": wf.id}}
    with pytest.raises(McpToolError) as err:
        await preview_deployment(service, ADMIN, SCOPE, {"spec": spec})
    assert err.value.status == 404 and str(err.value) == "Deployment dependency unavailable"


async def test_service_cannot_import_foreign_workflow_on_create_or_update(service):
    wf, rev = await _workflow(service, project="other")
    engine = rec.InferenceEngineSpec(workflow_id=wf.id, workflow_version=rev.version)
    with pytest.raises(NotFoundError):
        await service.create_inference_deployment(
            ADMIN,
            org_id="acme",
            project_id="r",
            slug=SPEC["slug"],
            name=SPEC["name"],
            engine_spec=engine,
            capacity_policy=rec.InferenceCapacityPolicy(**SPEC["capacity_policy"]),
        )
    async with service._read_session() as tx:
        assert not await tx.list_inference_deployments() and not await tx.list_workloads()
    dep = await _seed(service)
    with pytest.raises(NotFoundError):
        await service.update_inference_deployment(ADMIN, dep.id, engine_spec=engine)
    assert await service.get_inference_deployment(ADMIN, dep.id) == dep
