# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Durable, subscriber-private alerts from committed workload events."""

import asyncio
import io
import json
import uuid
from contextlib import redirect_stdout
from datetime import timedelta

import pytest
from alembic import command
from click.testing import CliRunner
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool
from starlette.testclient import TestClient
from test_mcp_server import ADMIN, DEV_ALICE, HELLO, ORIGIN, _call, _client
from test_mcp_server import _isolated_home as _isolated_home
from test_observable_workload_cli_addressing_admission import _session
from test_reclaim import ADMIN as FLEET_ADMIN
from test_reclaim import OPERATOR, FailedCheckpointAgent, FakeAgent, _running, _workload

from eyvan import records as rec
from eyvan.capacity.drivers.base import ExecutionWorkloadStatus
from eyvan.config import EyvanSettings
from eyvan.sdk.commands.team import users
from eyvan.sdk.commands.workloads import workload
from eyvan.server.api.app import create_app
from eyvan.server.persistence.local import LocalJsonRepository
from eyvan.server.persistence.memory import InMemoryRepository
from eyvan.server.persistence.migrate import build_alembic_config
from eyvan.server.persistence.sqlalchemy import SqlAlchemyRepository, create_schema
from eyvan.server.service._control_plane.shared import storage_scope

SCOPE = {"org_id": "acme", "project_id": "r"}
BOB = {**DEV_ALICE, "X-Eyvan-User": "bob"}
OTHER = {**DEV_ALICE, "X-Eyvan-Project": "other"}


def _tool(http, name, args, headers=DEV_ALICE, error=None):
    failed, doc = _call(http, name, args, headers=headers)
    assert failed is (error is not None), doc
    if error is not None:
        assert doc["status"] == error, doc
    return doc


def _subscribe(http, wid, headers=DEV_ALICE, **extra):
    return _tool(http, "watch_workload", {"workload_id": wid, "idempotency_key": "start", **extra}, headers)


def _emit(http, wid, *actions):
    async def publish():
        async with http.app.state.service.repository.transaction() as tx:
            for i, action in enumerate(actions):
                await tx.append_event(
                    rec.AuditEvent(
                        id=f"evt_test_{i}",
                        actor="controller",
                        **SCOPE,
                        entity_type="workload",
                        entity_id=wid,
                        action=action,
                        payload={"attempt": 2, "secret": "never-include-this"},
                    )
                )

    asyncio.run(publish())


def _open(repo):
    settings = EyvanSettings(dev_auth_enabled=True, artifact_token_key="k" * 32)
    return TestClient(create_app(settings=settings, repository=repo), base_url=ORIGIN)


@pytest.fixture
def watch_postgres(request):
    url = request.getfixturevalue("postgres_url")
    schema = "watch_" + uuid.uuid4().hex
    admin = create_async_engine(url, poolclass=NullPool)

    async def execute(ddl):
        async with admin.begin() as conn:
            await conn.execute(text(ddl))

    asyncio.run(execute(f'CREATE SCHEMA "{schema}"'))
    try:
        yield create_async_engine(url, connect_args={"server_settings": {"search_path": schema}}, poolclass=NullPool)
    finally:
        asyncio.run(execute(f'DROP SCHEMA "{schema}" CASCADE'))
        asyncio.run(admin.dispose())


@pytest.mark.parametrize("backend", ["memory", "local", "sqlite", "postgres"])
def test_reconnect_after_offline_cancel_and_ack_is_subscriber_specific(tmp_path, backend, request):
    path = tmp_path / "plane.json"
    engine = None
    if backend == "memory":
        repo = InMemoryRepository()
    elif backend == "local":
        repo = LocalJsonRepository(path)
    else:
        if backend == "postgres":
            engine = request.getfixturevalue("watch_postgres")
        else:
            pytest.importorskip("aiosqlite")
            engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'plane.db'}", poolclass=NullPool)
        asyncio.run(create_schema(engine))
        repo = SqlAlchemyRepository(engine)
    asyncio.run(repo.open())
    try:
        http = _open(repo)
        wid = _tool(http, "submit_workload", {"spec": HELLO})["workload"]["id"]
        first = _subscribe(http, wid)
        assert not first["replayed"] and first["workload_id"] == wid
        assert _subscribe(http, wid) == {**first, "replayed": True}
        second = _subscribe(http, wid, BOB)
        assert second["watch_id"] != first["watch_id"]
        query = {"watch_id": first["watch_id"]}
        idle = _tool(http, "list_alerts", query)
        assert idle["alerts"] == [] and idle["next_cursor"] is None
        _tool(http, "cancel_workload", {"workload_id": wid})
        asyncio.run(repo.close())
        if backend == "local":
            assert json.loads(path.read_text())["version"] == 14
            repo = LocalJsonRepository(path)
        elif engine is not None:
            repo = SqlAlchemyRepository(engine)
        asyncio.run(repo.open())
        http = _open(repo)
        page = _tool(http, "list_alerts", query)
        (row,) = page["alerts"]
        assert _tool(http, "list_alerts", {**query, "cursor": idle["resume_cursor"]}) == page
        assert row["state"] == "cancelled" and row["attempt"] == first["attempt"]
        assert row["action"] == "workload.cancel_requested" and not row["acknowledged"]
        assert _tool(http, "list_alerts", query) == page
        other = _tool(http, "list_alerts", {"watch_id": second["watch_id"]}, BOB)["alerts"][0]
        assert other["alert_id"] != row["alert_id"] and other["sequence"] == row["sequence"]
        ack = {"alert_id": row["alert_id"]}
        _tool(http, "acknowledge_alert", ack, BOB, 404)
        assert not _tool(http, "acknowledge_alert", ack)["replayed"]
        assert _tool(http, "acknowledge_alert", ack)["replayed"]
        viewer = {**DEV_ALICE, "X-Eyvan-Roles": "project_viewer"}
        _tool(http, "acknowledge_alert", ack, viewer, 403)
        _tool(http, "watch_workload", {"workload_id": wid, "idempotency_key": "start"}, viewer, 403)
        _tool(http, "list_alerts", query, {**DEV_ALICE, "X-Eyvan-Roles": "project_submitter"}, 403)
        _tool(http, "unwatch_workload", query, viewer, 403)
        assert _tool(_open(repo), "list_alerts", query)["alerts"][0]["acknowledged"]
        assert not _tool(http, "list_alerts", {"watch_id": second["watch_id"]}, BOB)["alerts"][0]["acknowledged"]
        _tool(http, "unwatch_workload", query, BOB, 404)
        assert not _tool(http, "unwatch_workload", query)["replayed"]
        assert _tool(http, "unwatch_workload", query)["replayed"]
        _tool(http, "list_alerts", query, error=409)
        assert not _subscribe(http, wid)["active"]
        assert not _tool(http, "incident_timeline", {"entity_type": "workload_watch"}, BOB)["events"]

        async def purge():
            async with repo.transaction() as tx:
                assert await tx.prune_workload_watches(before=rec.utcnow()) == 0
                assert await tx.prune_workload_watches(before=rec.utcnow() + timedelta(days=31), limit=1) == 1
                assert await tx.prune_workload_watches(before=rec.utcnow() + timedelta(days=31)) == 1
                assert await tx.get_alert_ack(row["alert_id"]) is None
                assert await tx.get_workload_watch(first["watch_id"]) is None

        asyncio.run(purge())
    finally:
        asyncio.run(repo.close())
        if engine is not None:
            asyncio.run(engine.dispose())


def test_watch_rest_parity_visibility_filtering_and_resumable_pages():
    http = _client()
    wid = _tool(http, "submit_workload", {"spec": HELLO})["workload"]["id"]
    actions = ["workload.reclaim_requested", "workload.checkpoint_saved"]
    body = {**SCOPE, "workload_id": wid, "event_types": actions}
    response = http.post("/api/v1/watches", json=body, headers={**DEV_ALICE, "Idempotency-Key": "start"})
    assert response.status_code == 201, response.text
    watch = response.json()
    assert _subscribe(http, wid, event_types=actions) == {**watch, "replayed": True}
    _tool(http, "watch_workload", {"workload_id": wid, "idempotency_key": "start"}, error=409)
    _tool(http, "watch_workload", {"workload_id": wid, "idempotency_key": "new"}, OTHER, 404)
    query = {"watch_id": watch["watch_id"]}
    _tool(http, "list_alerts", query, BOB, 404)
    _tool(http, "list_alerts", {**query, **SCOPE}, OTHER, 403)
    _tool(http, "list_alerts", {**query, "org_id": "acme", "project_id": "other"}, ADMIN, 404)
    _emit(http, wid, actions[0], "workload.updated", actions[1])
    first = _tool(http, "list_alerts", {**query, "limit": 1})
    assert first["next_cursor"] and first["alerts"][0]["action"] == actions[0]
    query2 = {**query, "cursor": first["next_cursor"]}
    page = http.get("/api/v1/alerts", params={**SCOPE, **query2}, headers=DEV_ALICE).json()
    assert page == _tool(http, "list_alerts", query2)
    assert page["next_cursor"] is None and len(page["alerts"]) == 1
    assert page["alerts"][0]["attempt"] == 2 and page["alerts"][0]["action"] == actions[1]
    assert "never-include-this" not in str([page, first])
    other = _subscribe(http, wid, BOB)
    _tool(http, "list_alerts", {**query2, "watch_id": other["watch_id"]}, BOB, 400)
    _tool(http, "list_alerts", {**query, "cursor": "bad"}, error=400)
    aid = page["alerts"][0]["alert_id"]
    assert http.post(f"/api/v1/alerts/{aid}/ack", params=SCOPE, headers=DEV_ALICE).json()["acknowledged"]
    assert not _tool(http, "list_alerts", query)["alerts"][0]["acknowledged"]
    assert http.delete(f"/api/v1/watches/{watch['watch_id']}", params=SCOPE, headers=DEV_ALICE).json()["active"] is False


def test_watch_invalid_inputs_expiry_and_history_gaps():
    http = _client()
    wid = _tool(http, "submit_workload", {"spec": HELLO})["workload"]["id"]
    for change in (
        {"ttl_seconds": True},
        {"ttl_seconds": -1},
        {"event_types": "event"},
        {"event_types": ["not-workload"]},
        {"destination_url": "https://invalid.example"},
    ):
        _tool(http, "watch_workload", {"workload_id": wid, "idempotency_key": "start", **change}, error=400)
    watch = _subscribe(http, wid)
    query = {"watch_id": watch["watch_id"]}
    _emit(http, wid, "workload.started", "workload.failed")
    cursor = _tool(http, "list_alerts", {**query, "limit": 1})["next_cursor"]
    repo = http.app.state.service.repository

    async def prune():
        async with repo.transaction() as tx:
            await tx.prune_events(before=rec.utcnow() + timedelta(days=1))

    asyncio.run(prune())
    for args in (query, {**query, "cursor": cursor}):
        error = _tool(http, "list_alerts", args, error=409)
        assert "gap" in error["error"].lower() and "resync" in error["error"].lower()

    async def expire():
        async with repo.transaction() as tx:
            record = await tx.get_workload_watch(query["watch_id"])
            await tx.put_workload_watch(record.model_copy(update={"expires_at": rec.utcnow() - timedelta(seconds=1)}))

    asyncio.run(expire())
    assert "expired" in _tool(http, "list_alerts", query, error=409)["error"].lower()


def test_watch_sparse_pages_cannot_acknowledge_filtered_events():
    http = _client()
    wid = _tool(http, "submit_workload", {"spec": HELLO})["workload"]["id"]
    watch = _subscribe(http, wid, event_types=["workload.failed"])
    query = {"watch_id": watch["watch_id"]}
    _emit(http, wid, *(["workload.updated"] * 128), "workload.failed")
    page = _tool(http, "list_alerts", query)
    assert not page["alerts"] and page["next_cursor"]
    _tool(http, "acknowledge_alert", {"alert_id": page["next_cursor"]}, error=404)
    tail = _tool(http, "list_alerts", {**query, "cursor": page["next_cursor"]})
    assert not tail["next_cursor"] and tail["alerts"][0]["action"] == "workload.failed"
    assert not _tool(http, "list_alerts", {**query, "cursor": tail["resume_cursor"]})["alerts"]


def test_watch_postgres_migration_offline():
    cfg = build_alembic_config("postgresql+asyncpg://eyvan@127.0.0.1:5432/eyvan")
    ddl = io.StringIO()
    with redirect_stdout(ddl):
        command.upgrade(cfg, "0026_inference_deployments:0027_workload_watches", sql=True)
        command.downgrade(cfg, "0027_workload_watches:0026_inference_deployments", sql=True)
    for table in ("workload_watches", "alert_acks"):
        assert f"CREATE TABLE {table} (" in ddl.getvalue()
        assert f"DROP TABLE {table}" in ddl.getvalue()


def test_cli_can_reconnect_and_acknowledge_without_an_open_session(tmp_path):
    from test_mcp_server import _bearer

    http = _client()
    identity = _bearer(http, "subscriber", project="research")
    wid = _tool(http, "submit_workload", {"spec": HELLO}, identity)["workload"]["id"]

    class LocalPlane:
        def request(self, method, path, *, headers=None, **options):
            response = http.request(method, path, headers={**identity, **(headers or {})}, **options)
            assert response.is_success, response.text
            return response.json()

    def invoke(group, *args):
        result = CliRunner().invoke(group, args, obj=_session(LocalPlane(), tmp_path))
        assert result.exit_code == 0, (result.output, result.exception)
        return json.loads(result.output)

    assert invoke(users, "capacity", "--json")["active_tpu_units"] == 0
    args = ("watch", wid, "--event-type", "workload.cancel_requested", "--idempotency-key", "stable")
    watch = invoke(workload, *args)["watch_id"]
    assert invoke(workload, *args)["replayed"]
    assert invoke(workload, "watches", "--workload-id", wid)["watches"][0]["watch_id"] == watch
    receiver = http.post(
        "/api/v1/webhooks",
        json={
            "org_id": "acme",
            "project_id": "research",
            "url": "https://93.184.216.34/notify",
            "watch_subject": "subscriber",
            "secret": "s" * 32,
        },
        headers=ADMIN,
    )
    assert receiver.status_code == 201, receiver.text
    dest = receiver.json()["id"]
    assert invoke(workload, "watches")["destination_ids"] == ["inbox", dest]
    external = invoke(workload, "watch", wid, "--destination-id", dest)["watch_id"]
    assert invoke(workload, "delivery", external, "mute")["delivery"]["status"] == "muted"
    assert invoke(workload, "delivery", external, "unmute")["delivery"]["status"] == "ready"
    idle = invoke(workload, "alerts", watch)
    _tool(http, "cancel_workload", {"workload_id": wid}, identity)
    page = invoke(workload, "alerts", watch, "--cursor", idle["resume_cursor"], "--limit", "1")
    assert invoke(workload, "ack-alert", page["alerts"][0]["alert_id"])["acknowledged"]
    assert invoke(workload, "alerts", watch)["alerts"][0]["acknowledged"]
    assert not invoke(workload, "unwatch", watch)["active"]
    for action in ("unwatch", "ack-alert"):
        invalid = CliRunner().invoke(workload, [action, "../../elsewhere"], obj=_session(LocalPlane(), tmp_path))
        assert invalid.exit_code == 2


async def _watch(svc, wl, *actions):
    scope = {"org_id": wl.org_id, "project_id": wl.project_id}
    receipt = await svc.watch_workload(
        OPERATOR, **scope, workload_id=wl.id, idempotency_key="observe", event_types=actions
    )
    return {**scope, "watch_id": receipt["watch_id"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["active", "stopped", "expired"])
async def test_watch_operation_target_recovers_own_receipt_without_writes(state):
    repo, svc, _, wl = await _running(FakeAgent())
    query = await _watch(svc, wl)
    bob = OPERATOR.model_copy(update={"subject": "bob"})
    other = await svc.watch_workload(
        bob, org_id=wl.org_id, project_id=wl.project_id, workload_id=wl.id, idempotency_key="observe"
    )
    async with repo.transaction() as tx:
        watch = await tx.get_workload_watch(query["watch_id"])
        if state != "active":
            field = "stopped_at" if state == "stopped" else "expires_at"
            await tx.put_workload_watch(watch.model_copy(update={field: rec.utcnow() - timedelta(seconds=1)}))
    viewer = OPERATOR.model_copy(
        update={"grants": (rec.RoleGrant(role=rec.Role.PROJECT_VIEWER, org_id=wl.org_id, project_id=wl.project_id),)}
    )
    # The read-only snapshot rejects writes, including attempts to renew expired watches.
    async with svc._read_session() as tx:
        expected = {"watch_id": query["watch_id"], "workload_id": wl.id}
        assert await svc._watch_operation_target(tx, viewer, wl.org_id, wl.project_id, "observe") == expected
        assert await svc._watch_operation_target(tx, viewer, wl.org_id, wl.project_id, "observe") == expected
        assert await svc._watch_operation_target(tx, bob, wl.org_id, wl.project_id, "observe") == {
            "watch_id": other["watch_id"],
            "workload_id": wl.id,
        }
        assert await svc._watch_operation_target(tx, viewer, wl.org_id, "elsewhere", "observe") is None
        assert await svc._watch_operation_target(tx, FLEET_ADMIN, wl.org_id, wl.project_id, "observe") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "damage",
    [
        "missing_key",
        "wrong_type",
        "missing_watch",
        "foreign_owner",
        "foreign_watch_scope",
        "missing_workload",
        "hidden_workload",
    ],
)
async def test_watch_operation_target_hides_missing_or_incomplete_proof(damage):
    repo, svc, _, wl = await _running(FakeAgent())
    query = await _watch(svc, wl)
    key = "lookup"
    owner = storage_scope(storage_scope(wl.org_id, wl.project_id), OPERATOR.subject)
    async with repo.transaction() as tx:
        receipt = await tx.get_idempotency(owner, "workload.watch", "observe")
        watch = await tx.get_workload_watch(query["watch_id"])
        changes = {"key": key}
        if damage == "wrong_type":
            changes["resource_type"] = "workload"
        elif damage == "missing_watch":
            changes["resource_id"] = "watch_missing"
        elif damage == "foreign_owner":
            await tx.put_workload_watch(watch.model_copy(update={"subject": "bob"}))
        elif damage == "foreign_watch_scope":
            await tx.put_workload_watch(watch.model_copy(update={"project_id": "elsewhere"}))
        elif damage == "missing_workload":
            await tx.put_workload_watch(watch.model_copy(update={"workload_id": "wl_missing"}))
        elif damage == "hidden_workload":
            await tx.put_workload(wl.model_copy(update={"project_id": "elsewhere"}))
        if damage != "missing_key":
            await tx.put_idempotency(receipt.model_copy(update=changes))
    async with svc._read_session() as tx:
        assert await svc._watch_operation_target(tx, OPERATOR, wl.org_id, wl.project_id, key) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["v6e-8", None])
async def test_real_handoff_emits_one_alert_per_transition_then_running_not_verified_restore(shape):
    agent = FakeAgent()
    repo, svc, controller, wl = await _running(agent, accelerator_type=shape)
    query = await _watch(
        svc,
        wl,
        "workload.reclaim_requested",
        "workload.checkpoint_requested",
        "workload.checkpoint_saved",
        "workload.preempted",
        "workload.resumed",
    )
    await svc.reclaim_workload(FLEET_ADMIN, wl.id, idempotency_key="handoff", reason="next job")
    await controller.dispatch_outbox_once()
    assert (await _workload(repo, wl.id)).state is rec.WorkloadState.PENDING
    await controller.reconcile_once()
    await controller.dispatch_outbox_once()
    await controller.observe_workloads_once()
    await controller.observe_workloads_once()
    page = await svc.list_alerts(OPERATOR, **query)
    after = await _workload(repo, wl.id)
    assert [row["action"] for row in page["alerts"][:3]] == [
        "workload.reclaim_requested",
        "workload.reclaim_checkpointed",
        "workload.reclaimed",
    ]
    request, saved, queued, *resumed = page["alerts"]
    assert "workload.checkpoint_requested" in request["signals"]
    assert "workload.checkpoint_saved" in saved["signals"] and "gs://" not in str(page)
    assert "workload.preempted" in queued["signals"] and queued["state"] == "pending"
    if shape is None:
        assert after.state is rec.WorkloadState.FAILED and "layout is unknown" in after.failure_reason
        assert len(agent.submissions) == 1 and not resumed
    else:
        assert after.state is rec.WorkloadState.RUNNING and len(agent.submissions) == 2
        (running,) = resumed
        assert running["action"] == "workload.state_changed"
        assert "workload.resumed" in running["signals"] and running["state"] == "running"
        assert running["attempt"] == wl.attempt + 1 and not running["restore_confirmed"]
    assert not (await svc.list_alerts(OPERATOR, **query, cursor=page["resume_cursor"]))["alerts"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["reclaim", "manual", "interrupted"])
async def test_failed_hook_alert_is_not_repeated_for_outbox_retries(mode):
    repo, svc, controller, wl = await _running(FailedCheckpointAgent())
    query = await _watch(svc, wl, "workload.checkpoint_failed")
    if mode == "reclaim":
        await svc.reclaim_workload(FLEET_ADMIN, wl.id, idempotency_key="handoff", reason="next job")
    else:
        await svc.checkpoint_workload(OPERATOR, wl.id, idempotency_key="manual")
        if mode == "interrupted":
            async with repo.transaction() as tx:
                cmd = next(c for c in await tx.list_outbox() if c.topic == "workload.checkpoint")
                # Simulate a lost claim before the controller recorded the first result.
                await tx.put_outbox(cmd.model_copy(update={"attempts": 1}))
    await controller.dispatch_outbox_once()
    if mode != "reclaim":
        async with repo.transaction() as tx:
            cmd = next(c for c in await tx.list_outbox() if c.topic == "workload.checkpoint")
            assert cmd.state is rec.OutboxState.FAILED
            await tx.put_outbox(cmd.model_copy(update={"available_at": rec.utcnow()}))
        assert await controller.dispatch_outbox_once() == 1
    (row,) = (await svc.list_alerts(OPERATOR, **query))["alerts"]
    assert "workload.checkpoint_failed" in row["signals"] and row["attempt"] == wl.attempt
    assert (await svc.acknowledge_alert(OPERATOR, org_id=wl.org_id, project_id=wl.project_id, alert_id=row["alert_id"]))[
        "acknowledged"
    ]


@pytest.mark.asyncio
async def test_terminal_failure_and_budget_crossings_survive_repeated_observations():
    agent = FakeAgent()
    repo, svc, controller, wl = await _running(agent)
    query = await _watch(svc, wl, "workload.retries_exhausted", "workload.terminal", "workload.budget_threshold_crossed")
    async with repo.transaction() as tx:
        spec = wl.spec.model_copy(update={"max_failure_retries": 1})
        await tx.put_workload(wl.model_copy(update={"spec": spec, "failure_count": 1}))
        lease = await tx.get_lease(wl.lease_id)
        past = rec.utcnow() - timedelta(hours=1)
        await tx.put_lease(lease.model_copy(update={"created_at": past, "run_started_at": past, "hourly_cost": 9.0}))
        await tx.put_budget(
            rec.BudgetRecord(
                org_id=wl.org_id, project_id=wl.project_id, limit=10, alert_thresholds=(0.5, 0.8), updated_by="root"
            )
        )
    agent.remote_status = ExecutionWorkloadStatus.FAILED
    await controller.observe_workloads_once()
    await controller.observe_workloads_once()
    failed, budget = (await svc.list_alerts(OPERATOR, **query))["alerts"]
    assert failed["action"] == "workload.failed" and failed["state"] == "failed"
    assert {"workload.terminal", "workload.retries_exhausted"} <= set(failed["signals"])
    assert budget["action"] == "workload.budget_threshold_crossed" and budget["attempt"] == wl.attempt
    assert "spent" not in budget and "limit" not in budget
