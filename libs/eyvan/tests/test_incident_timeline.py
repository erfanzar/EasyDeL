# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Direct read tools: project audit order, private links and index-only storage evidence."""

from datetime import timedelta

import pytest

from eyvan import records as rec
from eyvan.config import EyvanSettings
from eyvan.server.api.mcp_incidents import artifact_impact, incident_timeline
from eyvan.server.api.mcp_results import REDACTED, fits_result
from eyvan.server.api.mcp_routes import McpScope, McpToolError
from eyvan.server.persistence.memory import InMemoryRepository
from eyvan.server.service import ControlPlaneService
from eyvan.server.service.errors import AuthorizationError, NotFoundError

PROJECT = {"org_id": "org", "project_id": "project"}
OTHER = {**PROJECT, "project_id": "other"}
SC = McpScope(**PROJECT)
URI = "eyvan://results/job-g1"
SECRET = "hidden.internal"


def _principal(name):
    return rec.Principal(subject=name, grants=(rec.RoleGrant(role=rec.Role.PROJECT_OPERATOR, **PROJECT),))


ALICE = _principal("alice")
BOB = _principal("bob")


@pytest.fixture
def svc():
    return ControlPlaneService(InMemoryRepository())


def _job(wid="job", project=PROJECT):
    return rec.WorkloadRecord(
        **project,
        id=wid,
        created_by="alice",
        spec=rec.WorkloadDefinition(
            name="n",
            execution=rec.CallableExecution(
                artifact_uri="eyvan://callables/" + "a" * 64, sha256="a" * 64, python="3.12", result_uri=URI
            ),
        ),
        checkpoint_uri=f"gs://{SECRET}/ckpt",
        scheduling_reason=SECRET,
    )


def _event(index, **changes):
    args = dict(PROJECT, actor="controller", entity_type="workload", entity_id="job", action="workload.admitted")
    return rec.AuditEvent(id=f"evt_{index}", **{**args, **changes})


async def test_timeline_preserves_sequence_and_orders_related_evidence_by_time(svc):
    async with svc.repository.transaction() as tx:
        await tx.put_workload(_job())
    for user in (ALICE, BOB):
        await svc.watch_workload(user, **PROJECT, workload_id="job", idempotency_key="watch")
    now = rec.utcnow()
    async with svc.repository.transaction() as tx:
        a = await tx.append_event(_event(1, timestamp=now, payload={"attempt": 1, "reason": SECRET}))
        await tx.append_event(_event(2, **OTHER, entity_id="invisible"))
        b = await tx.append_event(
            _event(
                3,
                action="workload.checkpoint_completed",
                timestamp=now - timedelta(seconds=1),
                payload={"attempt": 2, "checkpoint_recorded": True, "checkpoint_uri": SECRET},
            )
        )
        await tx.append_event(_event(4, action="workload.lost", payload={"provider_preempted": True}))
        await tx.append_event(
            _event(5, entity_type="budget", action="budget.lease_settled", payload={"cost_increment": 1.5, "ip": SECRET})
        )
        for wid in ("job", "invisible"):
            await tx.put_outbox(
                rec.OutboxRecord(
                    id=f"cmd_{wid}",
                    topic="workload.dispatch",
                    aggregate_type="workload",
                    aggregate_id=wid,
                    generation=1,
                    attempts=2,
                    idempotency_key=SECRET,
                    last_error=SECRET,
                    claimed_by=SECRET,
                    payload={"agent_endpoint": SECRET},
                )
            )
    result = await incident_timeline(svc, ALICE, SC, {})
    assert [r["sequence"] for r in result["events"]][:2] == [a.sequence, b.sequence]
    assert all("payload" not in r for r in result["events"])
    items = result["timeline"]
    assert [i["timestamp"] for i in items] == sorted(i["timestamp"] for i in items)
    assert {"scheduling", "attempt", "outbox", "provider", "alert", "checkpoint", "cost"} <= {i["kind"] for i in items}
    assert any(i.get("sequence") == b.sequence and i.get("checkpoint_recorded") is True for i in items)
    assert any(i.get("cost_increment") == 1.5 for i in items)
    assert any(i["kind"] == "outbox" and i["attempts"] == 2 for i in items)
    assert len([i for i in items if i["kind"] == "alert" and i["sequence"] == b.sequence]) == 1
    assert "non_contiguous_sequence" in result["gaps"] and "missing_attempt" in result["gaps"]
    assert SECRET not in str(result) and "invisible" not in str(result)
    assert result == await incident_timeline(svc, ALICE, SC, {})


async def test_audit_headers_redact_ip_literals_but_preserve_namespaced_actors(svc):
    addresses = ("2001:db8::1", "::1", "2001:DB8:0:0:0:0:0:2", "192.0.2.1", "::ffff:192.0.2.2")
    async with svc.repository.transaction() as tx:
        for index, address in enumerate(addresses):
            await tx.append_event(_event(index, actor=address, entity_id=address, action=address))
        await tx.append_event(_event(len(addresses), actor="service:controller"))
    page = await incident_timeline(svc, ALICE, SC, {})
    assert len(page["events"]) == len(addresses) + 1
    for row in page["events"][:-1]:
        assert row["actor"] == row["entity_id"] == row["action"] == REDACTED
    assert page["events"][-1]["actor"] == "service:controller"
    assert all(address not in str(page) for address in addresses)


async def test_attempt_topology_omits_host_secrets_and_alerts_stop_at_missing_anchor(svc):
    scope = McpScope(**PROJECT, settings=EyvanSettings(tracker_token="sensitiveTrackerValue"))
    async with svc.repository.transaction() as tx:
        await tx.put_workload(_job())
        await tx.put_workload_topology(
            rec.WorkloadAttemptTopology.freeze(
                workload_id="job",
                attempt=1,
                generation=1,
                cells=[
                    rec.WorkloadTopologyCell(
                        cell_id="sensitiveCell",
                        generation=1,
                        runtime_process_count=1,
                        global_rank_offset=0,
                        worker_endpoints=(f"http://{SECRET}",),
                    )
                ],
            )
        )
    await svc.watch_workload(ALICE, **PROJECT, workload_id="job", idempotency_key="watch")
    async with svc.repository.transaction() as tx:
        assert await tx.prune_events(before=rec.utcnow()) == 1
        await tx.append_event(_event(1, actor="sensitiveTrackerValue", payload={"attempt": 1}))
    page = await incident_timeline(svc, ALICE, scope, {})
    assert "watch_anchor_unavailable" in page["gaps"]
    assert not any(i["kind"] == "alert" for i in page["timeline"])
    assert any(i.get("total_rank_count") == 1 and i["attempt"] == 1 for i in page["timeline"])
    assert all(value not in str(page) for value in ("sensitiveCell", "sensitiveTrackerValue", SECRET))


async def test_exact_workload_with_no_retained_audit_uses_only_owned_provider_evidence(svc):
    now = rec.utcnow()
    async with svc.repository.transaction() as tx:
        await tx.put_workload(_job())
        await tx.put_workload(_job("foreign", OTHER))
        for wid in ("job", "foreign"):
            await tx.put_cell(
                rec.CellRecord(
                    id=f"cell_{wid}",
                    provider="gcp",
                    region="us-central2",
                    provider_project=SECRET,
                    pool_id="p",
                    zone="us-central2-b",
                    accelerator_type="v5p-8",
                    endpoint=f"http://{SECRET}:8090",
                    capacity=rec.ResourceVector(tpu=8),
                    allocatable=rec.ResourceVector(tpu=8),
                    provider_phase=rec.CapacityStatus.REQUESTING,
                    provider_phase_started_at=now,
                    autoscale_request_workload_id=wid,
                )
            )
            await tx.put_outbox(
                rec.OutboxRecord(
                    id=f"cmd_{wid}",
                    topic="capacity.apply",
                    aggregate_type="cell",
                    aggregate_id=f"cell_{wid}",
                    generation=1,
                    attempts=3,
                    idempotency_key=SECRET,
                    last_error=SECRET,
                )
            )
    args = {"entity_type": "workload", "entity_id": "job"}
    page = await incident_timeline(svc, ALICE, SC, args)
    assert not page["events"] and "no_visible_events" in page["gaps"]
    assert any(i.get("provider_phase") == rec.CapacityStatus.REQUESTING.value for i in page["timeline"])
    assert any(i.get("topic") == "capacity.apply" and i["attempts"] == 3 for i in page["timeline"])
    assert all(value not in str(page) for value in ("foreign", "cell_job", SECRET))
    foreign = await incident_timeline(svc, ALICE, SC, {**args, "entity_id": "foreign"})
    assert foreign == await incident_timeline(svc, ALICE, SC, {**args, "entity_id": "absent"})


async def test_denied_targets_have_no_rows_counts_or_cursors_even_with_id_only_filter(svc):
    async with svc.repository.transaction() as tx:
        await tx.put_workflow(rec.WorkflowRecord(**PROJECT, id="private", name="private", mode="sft", owner="bob"))
        for index in range(3):
            await tx.append_event(_event(index, entity_type="workflow", entity_id="private", action="workflow.created"))
        await tx.append_event(_event(4, entity_type="research_plan", entity_id="private_plan"))
        await tx.append_event(_event(5, entity_type="inference_deployment", entity_id="private_deployment"))
        await tx.append_event(_event(6, entity_type="workload_watch", entity_id="private_watch"))
        await tx.append_event(_event(7, entity_type="artifact", entity_id=URI, actor=f"https://{SECRET}/"))
        await tx.append_event(_event(8, **OTHER, entity_id="private_other"))
    for extra in ({}, {"entity_type": "workflow"}):
        args = {**extra, "limit": 1}
        hidden = await incident_timeline(svc, ALICE, SC, {**args, "entity_id": "private"})
        assert hidden == await incident_timeline(svc, ALICE, SC, {**args, "entity_id": "absent"})
        assert not hidden["events"] and not hidden["next_cursor"]
    page = await incident_timeline(svc, ALICE, SC, {"limit": 1})
    assert all(s not in str(page) for s in ("private", URI, SECRET)) and page["next_cursor"] is None
    assert (await incident_timeline(svc, BOB, SC, {"limit": 1}))["events"][0]["entity_id"] == "private"
    with pytest.raises(AuthorizationError):
        await incident_timeline(svc, ALICE, McpScope(**OTHER), {})


async def test_bounded_pages_preserve_events_and_recheck_anchor_after_pruning(svc):
    async with svc.repository.transaction() as tx:
        for index in range(100):
            await tx.append_event(_event(index))
    args = {"entity_type": "workload", "limit": 100}
    first = await incident_timeline(svc, ALICE, SC, args)
    cursor = first["next_cursor"]
    assert cursor and fits_result(first)
    both = ALICE.model_copy(update={"grants": (*ALICE.grants, rec.RoleGrant(role=rec.Role.PROJECT_VIEWER, **OTHER))})
    with pytest.raises(ValueError, match="cursor"):
        await incident_timeline(svc, both, McpScope(**OTHER), {**args, "cursor": cursor})
    for user, extra in ((BOB, {}), (ALICE, {"entity_id": "job"})):
        with pytest.raises(ValueError, match="cursor"):
            await incident_timeline(svc, user, SC, {**args, **extra, "cursor": cursor})
    seen = [r["sequence"] for r in first["events"]]
    while cursor:
        page = await incident_timeline(svc, ALICE, SC, {**args, "cursor": cursor})
        assert fits_result(page) and page["events"]
        seen.extend(r["sequence"] for r in page["events"])
        cursor = page["next_cursor"]
    assert seen == list(range(1, 101))
    async with svc.repository.transaction() as tx:
        await tx.prune_events(before=rec.utcnow())
    page = await incident_timeline(svc, ALICE, SC, {**args, "cursor": first["next_cursor"]})
    assert "cursor_anchor_unavailable" in page["gaps"] and not page["events"]


def _artifact(**changes):
    activated = rec.utcnow() - timedelta(days=2)
    fields = dict(
        PROJECT,
        uri=URI,
        kind="results",
        size_bytes=123,
        state="active",
        activated_at=activated,
        created_at=activated,
        sha256="a" * 64,
        object_version=SECRET,
        quarantine_reason=None,
    )
    return rec.ManagedArtifactRecord(**{**fields, **changes})


async def test_impact_scopes_inventory_verifies_lineage_and_does_not_expose_host_fields(svc):
    hold = rec.ArtifactHold(reason=SECRET, held_by="admin")
    record = _artifact(hold=hold, superseded_by_uri=f"eyvan://results/{SECRET}")
    async with svc.repository.transaction() as tx:
        await tx.put_managed_artifact(record)
        await tx.put_managed_artifact(_artifact(**OTHER, size_bytes=999))
        await tx.put_workload(_job())
        await tx.put_workload(_job("foreign", OTHER))
        for wid in ("job", "foreign"):
            await tx.put_artifact_reference(rec.ArtifactReferenceRecord(**PROJECT, uri=URI, id=wid, workload_id=wid))
    doc = await artifact_impact(svc, ALICE, SC, {"uri": URI})
    assert doc["inventory"]["stored_bytes"] == doc["charged_bytes"] == 123
    assert doc["active_workloads"] == ["job"] and doc["held"] and doc["active_workload_count"] == 1
    assert doc["lineage"][0]["role"] == "result" and doc["locality"] and doc["recovery_options"]
    assert not doc["collectable_now"] and doc["estimated_reclaimable_bytes"] == 0
    assert fits_result(doc) and all(t not in str(doc) for t in (SECRET, URI, "foreign"))
    with pytest.raises(AuthorizationError):
        await artifact_impact(svc, ALICE, McpScope(**OTHER), {"uri": URI})
    with pytest.raises(NotFoundError):
        await artifact_impact(svc, ALICE, SC, {"uri": "eyvan://results/missing"})
    with pytest.raises(McpToolError):
        await artifact_impact(svc, ALICE, SC, {"uri": URI + "?secret=1"})
    async with svc.repository.transaction() as tx:
        assert await tx.get_managed_artifact(**PROJECT, uri=URI) == record


@pytest.mark.parametrize("seconds,expected", [(None, None), (0, 0), (7 * 86400, 0), (60, 123)])
async def test_impact_index_estimate_never_claims_physical_collection(svc, seconds, expected):
    scope = SC if seconds is None else McpScope(**PROJECT, settings=EyvanSettings(artifact_retention_s=seconds))
    async with svc.repository.transaction() as tx:
        await tx.put_managed_artifact(_artifact())
        await tx.put_workload(_job())
        await tx.put_artifact_reference(
            rec.ArtifactReferenceRecord(**PROJECT, uri=URI, id="ref", workload_id="job", released_at=rec.utcnow())
        )
    doc = await artifact_impact(svc, ALICE, scope, {"uri": URI})
    assert doc["estimated_reclaimable_bytes"] == expected and doc["collectable_now"] is False
    assert doc["released_references"] == 1 and not doc["active_workloads"]
    assert doc["retention"]["seconds"] == seconds


async def test_impact_many_references_counts_all_but_bounds_workloads_and_lineage(svc):
    async with svc.repository.transaction() as tx:
        await tx.put_managed_artifact(_artifact())
        for index in range(60):
            wid = f"job_{index:090}"
            await tx.put_workload(_job(wid))
            await tx.put_artifact_reference(rec.ArtifactReferenceRecord(**PROJECT, uri=URI, id=wid, workload_id=wid))
    result = await artifact_impact(svc, ALICE, SC, {"uri": URI})
    assert fits_result(result) and result["lineage_incomplete"]
    assert result["active_workload_count"] == 60 and len(result["active_workloads"]) == 50
