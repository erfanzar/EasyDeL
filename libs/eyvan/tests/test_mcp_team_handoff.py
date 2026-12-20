# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Two teammates, a dashboard admin and one simulated cell. No server, worker or real TPU restore."""

import asyncio
import hashlib
import json

import httpx
import pytest
from starlette.testclient import TestClient
from test_mcp_server import ADMIN, ORIGIN, PASSWORD, _bearer, _call, _client
from test_mcp_server import _isolated_home as _isolated_home
from test_reclaim import FakeAgent, _spec
from test_team_recipes import _ok
from test_watch_delivery import URL, _register
from test_webhooks import SECRET

import eyvan
from eyvan import records as rec
from eyvan import track
from eyvan.capacity.drivers.base import ExecutionWorkloadStatus
from eyvan.server.controller import webhook_delivery
from eyvan.server.service.webhooks import SIGNATURE_HEADER, sign
from eyvan.track._store import LocalTrackingStore
from eyvan.track.tracker import TrackingIndex, create_tracker_app
from eyvan.worker.runtime import progress


class _HandoffAgent(FakeAgent):
    def logs(self, cell_id, remote_id):
        assert cell_id == "only-cell" and remote_id == self.submissions[-1][1].spec["submission_id"]
        wid = self.submissions[-1][1].spec["metadata"]["eyvan_workload_id"]
        return f"driver started\n{wid} submission={len(self.submissions)}"

    def succeed(self, wid):
        cell, request = self.submissions[-1]
        assert cell == "only-cell" and request.spec["metadata"]["eyvan_workload_id"] == wid
        self.remote_states[request.spec["submission_id"]] = ExecutionWorkloadStatus.SUCCEEDED


async def _seed_pool(repository, shape):
    pool = rec.CapacityPoolRecord(
        id="simulated/tpu",
        fleet_name="simulated",
        node_type="tpu",
        provider="local",
        region="local",
        capacity=rec.ResourceVector(tpu=8),
        allocatable=rec.ResourceVector(tpu=8),
        accelerator_type=shape,
        agent_endpoint="http://agent:8090",
        max_cells=1,
    )
    async with repository.transaction() as tx:
        await tx.put_capacity_pool(pool)
        await tx.put_cell(pool.make_cell("only-cell").model_copy(update={"state": rec.CellState.READY}))
    return pool.id


async def _tick(controller):
    await controller.reconcile_once()
    await controller.dispatch_outbox_once()
    await controller.observe_workloads_once()


def _decide_capacity_ticket(http, owner, resolution):
    before = _ok(http, owner, "team_capacity")
    assert before["guaranteed_tpu_units"] == 8 and before["active_tpu_units"] == 0
    ticket = _ok(http, owner, "file_request", kind="capacity", summary="Increase my guarantee to 16 TPUs")
    path = f"/api/v1/team/requests/{ticket['id']}/resolve"
    admin = _bearer(http, "boss", role="fleet_admin")
    body = {"resolution": resolution}
    assert http.post(path, headers=admin, json=body).status_code == 401
    login = http.post("/api/v1/team/login", json={"email": "boss@example.com", "password": PASSWORD})
    assert login.is_success and http.cookies
    answer = http.post(path, headers={"Origin": ORIGIN}, json=body)
    assert answer.status_code == 200 and answer.json()["resolved_by"] == "boss"
    http.cookies.clear()
    (resolved,) = _ok(http, owner, "list_my_requests")
    assert resolved["id"] == ticket["id"] and resolved["state"] == resolution
    assert _ok(http, owner, "team_capacity") == before


async def _assert_still_borrowed(controller, wid):
    # Even a full scheduling cycle after the dashboard decision must leave the loan alone.
    await _tick(controller)
    async with controller.repository.transaction() as tx:
        (job,) = await tx.list_workloads()
        (lease,) = await tx.list_leases()
        assert job.id == lease.workload_id == wid and job.state is rec.WorkloadState.RUNNING
        assert job.reclaim_deadline_at is None and not any(c.topic == "workload.reclaim" for c in await tx.list_outbox())


def _request_reclaim(http, owner, pool_id, wid, checkpoint, agent):
    target = {"tpu_units": 8, "compatible_pool_ids": [pool_id]}
    preview = _ok(http, owner, "preview_reclaim", **target)
    assert "request_reclaim" in preview["choices"] and not agent.checkpoints
    decision = _ok(
        http,
        owner,
        "request_reclaim",
        **target,
        preview_id=preview["preview_id"],
        reason="scheduled evaluation",
        confirm=True,
        idempotency_key="handoff",
    )
    assert decision["issued"] and _ok(http, owner, "team_capacity")["active_tpu_units"] == 0
    assert all(value not in str((preview, decision)) for value in (wid, "alice", checkpoint))
    return decision["receipt_id"]


async def _handoff(controller, wid, owner_wid, checkpoint, trigger):
    # Reconciliation must initiate an automatic reclaim or join the explicit one, never issue a second.
    async with controller.repository.transaction() as tx:
        queued = [c for c in await tx.list_outbox() if c.topic == "workload.reclaim"]
        assert len(queued) == (1 if trigger == "explicit" else 0)
    await controller.reconcile_once()
    await controller.reconcile_once()
    async with controller.repository.transaction() as tx:
        victim = await tx.get_workload(wid)
        waiting = await tx.get_workload(owner_wid)
        assert victim.state is rec.WorkloadState.CHECKPOINTING and victim.reclaim_requested_by == "bob"
        assert waiting.state is rec.WorkloadState.PENDING and waiting.reclaim_deadline_at is not None
        assert waiting.reclaim_deadline_at == victim.reclaim_deadline_at
        assert sum(c.topic == "workload.reclaim" for c in await tx.list_outbox()) == 1
    assert await controller.dispatch_outbox_once() == 1
    async with controller.repository.transaction() as tx:
        requeued = await tx.get_workload(wid)
        assert requeued.state is rec.WorkloadState.PENDING and requeued.generation == victim.generation + 1
        assert requeued.checkpoint_uri == checkpoint and requeued.reclaim_deadline_at is None
    await _tick(controller)


def _watch(http, headers, wid):
    context = _ok(http, headers, "get_context")
    subject = context["actor"]["subject"]
    receiver = _register(http, **context["scope"], watch_subject=subject, url=f"{URL}/{subject}")
    assert receiver.status_code == 201, receiver.text
    watch = _ok(
        http, headers, "watch_workload", workload_id=wid, destination_id=receiver.json()["id"], idempotency_key="watch"
    )
    query = {"watch_id": watch["watch_id"]}
    return {**query, "cursor": _ok(http, headers, "list_alerts", **query)["resume_cursor"]}


def _replay_application_report(http, monkeypatch, env, step):
    # Simulate the application callback, not a worker or a verified restore.
    statuses = []

    def deliver(req, **kwargs):
        # TestClient accepts arbitrary authorities, unlike the real progress transport.
        assert req.full_url.startswith(f"{ORIGIN}/")
        response = http.request(req.get_method(), req.full_url, headers=dict(req.header_items()), content=req.data)
        statuses.append(response.status_code)
        return response.status_code, response.content

    with monkeypatch.context() as patch:
        patch.setattr(progress, "urlopen_retry", deliver)
        for _ in range(2):
            assert eyvan.report_checkpoint_restore(env["EYVAN_RESUME_CHECKPOINT_URI"], step=step, environment=env)
    assert statuses == [200, 200]


def _deliver_offline(controller, monkeypatch):
    sent = []

    def receive(request):
        sent.append(request)
        return httpx.Response(200)

    with monkeypatch.context() as patch:
        patch.setattr(webhook_delivery, "_StatusOnlyTransport", lambda **kwargs: httpx.MockTransport(receive))
        assert asyncio.run(controller.deliver_watch_alerts_once()) == 2
        assert asyncio.run(controller.deliver_watch_alerts_once()) == 0
    assert len(sent) == 2
    for request in sent:
        assert request.headers[SIGNATURE_HEADER] == sign(SECRET, request.content)
    return {str(request.url): json.loads(request.content) for request in sent}


def _assert_terminal(http, headers, stranger, query, delivery, wid, state):
    page = _ok(http, headers, "list_alerts", **query)
    assert page["workload_id"] == delivery["workload_id"] == wid and delivery["watch_id"] == query["watch_id"]
    assert page["alerts"] == [{**alert, "acknowledged": False} for alert in delivery["alerts"]]
    (terminal,) = [a for a in page["alerts"] if "workload.terminal" in a["signals"]]
    assert terminal["state"] == state == _ok(http, headers, "get_workload", workload_id=wid, section="summary")["state"]
    assert not _ok(http, headers, "list_alerts", watch_id=query["watch_id"], cursor=page["resume_cursor"])["alerts"]
    failed, denial = _call(http, "list_alerts", query, headers=stranger)
    assert failed and denial["status"] == 404
    return page


def _assert_logs(http, headers, stranger, wid, submission):
    args = {"workload_id": wid, "tail": 1}
    logs = _ok(http, headers, "get_workload_logs", **args)
    assert logs["workload_id"] == wid and logs["state"] == "running"
    assert logs["logs"] == f"{wid} submission={submission}" and logs["truncated"]
    failed, denial = _call(http, "get_workload_logs", args, headers=stranger)
    assert failed and denial["status"] == 403 and "logs" not in denial


async def _lease_history(repository):
    async with repository.transaction() as tx:
        return await tx.list_leases()


def _assert_spend(http, headers, stranger, history, wid, other_wid, project, state, attempt):
    leases = [lease for lease in history if lease.workload_id == wid]
    assert leases and all(lease.project_id == project for lease in leases)
    assert all(lease.settled_at is not None and lease.hourly_cost == 0 for lease in leases)
    hours = sum(lease.accelerator_hours_settled.get("tpu", 0) for lease in leases)
    assert hours > 0
    spend = _ok(http, headers, "explain_spend", workload_id=wid)
    job = spend["workload"]
    assert spend["project_id"] == project and other_wid not in str(spend)
    assert job["workload_id"] == wid and job["state"] == state
    assert spend["retry_evidence"]["attempt"] == attempt
    assert spend["leases"] == job["leases"] == spend["unpriced_leases"] == len(leases)
    assert spend["unsettled_leases"] == spend["pending_cost"] == spend["reserved_cost"] == 0
    assert spend["settled_cost"] == job["settled"] == sum(lease.settled_cost for lease in leases)
    assert spend["accelerator_hours"] == job["accelerator_hours"] == pytest.approx({"tpu": hours})
    assert not spend["pricing_complete"] and not job["priced"] and spend["unpriced_cost"] is None
    failed, denial = _call(http, "explain_spend", {"workload_id": wid}, headers=stranger)
    assert failed and denial["status"] == 404


def _record_result(root, wid, subject, project, attempt, loss):
    run = track.start(
        "handoff",
        run_id=f"{subject}-{attempt}",
        store=LocalTrackingStore(root / "acme" / project),
        owner=subject,
        visibility="private",
        environment={"EYVAN_WORKLOAD_ID": wid, "EYVAN_ATTEMPT": str(attempt)},
        spill_dir=root.parent / "spill",
    )
    run.log({"loss": loss}, step=attempt)
    assert run.finish()


def _assert_private_results(http, headers, stranger, wid, expected):
    found = _ok(http, headers, "list_runs", workload_id=wid)
    assert sorted(row["run_id"] for row in found["runs"]) == sorted(expected) and not found["next_cursor"]
    for rid, loss in expected.items():
        args = {"run_id": rid, "keys": ["loss"], "raw": True}
        (sample,) = _ok(http, headers, "get_run_metrics", **args)["samples"]
        assert sample[-1] == loss
        scope = {"org_id": found["org_id"], "project_id": found["project_id"]}
        failed, denial = _call(http, "get_run_metrics", {**args, **scope}, headers=stranger)
        assert failed and denial["status"] == 403


@pytest.mark.parametrize("shape", ["v6e-8", None])
@pytest.mark.parametrize("trigger", ["explicit", "automatic"])
@pytest.mark.parametrize("resolution", ["approved", "declined"])
def test_disconnected_borrower_follows_handoff_and_restarted_attempt_without_claiming_restore(
    shape, trigger, resolution, tmp_path, monkeypatch
):
    root = tmp_path / "runs"
    http = _client(
        controller_enabled=False,
        public_url=ORIGIN,
        tracker_url="http://tracker.test",
        tracker_token="mock-tracker-credential",
    )
    borrower = _bearer(http, "alice", project="research")
    owner = _bearer(http, "bob", project="development")
    for user, guarantee in (("alice", 0), ("bob", 8)):
        response = http.put(
            f"/api/v1/team/users/{user}/rules",
            headers=ADMIN,
            json={"guaranteed_tpu_units": guarantee, "max_tpu_units": 8, "can_borrow": user == "alice"},
        )
        assert response.is_success, response.text
    app = http.app
    service = app.state.service
    # This worker double implements the required hook and stop, not the optional notice.
    agent = _HandoffAgent()
    controller = app.state.controller
    monkeypatch.setattr(controller, "_agent_factory", lambda _: agent)
    pool_id = asyncio.run(_seed_pool(service.repository, shape))
    spec = _spec(checkpointable=True).model_dump(mode="json")
    checkpoint = spec["checkpoint_output_uri"]
    wid = _ok(http, borrower, "submit_workload", spec=spec, idempotency_key="borrow")["workload"]["id"]
    asyncio.run(_tick(controller))
    assert _ok(http, borrower, "team_capacity")["borrowed_tpu_units"] == 8
    _assert_logs(http, borrower, owner, wid, 1)
    _record_result(root, wid, "alice", "research", 1, 0.75)
    borrower_query = _watch(http, borrower, wid)
    http.close()

    http = TestClient(app, base_url=ORIGIN)
    _decide_capacity_ticket(http, owner, resolution)
    asyncio.run(_assert_still_borrowed(controller, wid))
    assert len(agent.submissions) == 1 and not agent.checkpoints and not agent.stops
    receipt_id = None
    if trigger == "explicit":
        receipt_id = _request_reclaim(http, owner, pool_id, wid, checkpoint, agent)
    assert not agent.checkpoints
    owner_spec = _spec(checkpointable=False).model_dump(mode="json")
    owner_spec["required_labels"] = {rec.POOL_LABEL: pool_id}
    owner_wid = _ok(http, owner, "submit_workload", spec=owner_spec, idempotency_key="own")["workload"]["id"]
    owner_query = _watch(http, owner, owner_wid)
    http.close()

    asyncio.run(_handoff(controller, wid, owner_wid, checkpoint, trigger))
    assert len(agent.checkpoints) == len(agent.stops) == 1
    http = TestClient(app, base_url=ORIGIN)
    if trigger == "explicit":
        receipt_args = {"operation": "request_reclaim", "idempotency_key": "handoff"}
        receipt = _ok(http, owner, "get_operation_receipt", **receipt_args)
        assert receipt == {"operation": "request_reclaim", "status": "committed", "receipt_id": receipt_id}
        assert _ok(http, borrower, "get_operation_receipt", **receipt_args)["status"] == "not_found_or_expired"
    assert _ok(http, owner, "team_capacity")["active_tpu_units"] == 8
    assert _ok(http, owner, "get_workload", workload_id=owner_wid, section="summary")["state"] == "running"
    assert len(agent.submissions) == 2
    _assert_logs(http, owner, borrower, owner_wid, 2)
    http.close()
    _record_result(root, owner_wid, "bob", "development", 1, 0.5)
    agent.succeed(owner_wid)
    asyncio.run(controller.observe_workloads_once())
    asyncio.run(_tick(controller))

    http = TestClient(app, base_url=ORIGIN)
    reported_step = 40 if shape is not None and trigger == "explicit" else None
    private = [checkpoint, hashlib.sha256(checkpoint.encode()).hexdigest(), SECRET, "mock-tracker-credential"]
    private.extend(headers["Authorization"].removeprefix("Bearer ") for headers in (borrower, owner))
    if shape is not None:
        assert len(agent.submissions) == 3
        env = agent.submissions[-1][1].spec["environment"]
        assert env["EYVAN_RESUME_CHECKPOINT_URI"] == checkpoint and env["EYVAN_ATTEMPT"] == "2"
        private.extend((env[progress.PROGRESS_TOKEN_ENV], env[progress.PROGRESS_URL_ENV]))
        if reported_step is not None:
            _replay_application_report(http, monkeypatch, env, reported_step)
    evidence = _ok(http, borrower, "recovery_status", workload_id=wid)
    assert evidence["attempt"] == 2
    assert evidence["checkpoint_recorded"] and evidence["restart_attempt"] and not evidence["resume_confirmed"]
    restore = evidence["application_restore"]
    assert restore["status"] == ("reported" if reported_step is not None else "not_reported")
    assert restore["step"] == reported_step
    assert len(agent.checkpoints) == len(agent.stops) == 1
    page = _ok(http, borrower, "list_alerts", **borrower_query)
    signals = {signal for row in page["alerts"] for signal in row["signals"]}
    assert {"workload.checkpoint_saved", "workload.preempted"} <= signals
    assert all(not row.get("restore_confirmed") for row in page["alerts"])
    assert owner_wid not in str(page)
    follow_up = {**borrower_query, "cursor": page["resume_cursor"]}
    assert not _ok(http, borrower, "list_alerts", **follow_up)["alerts"]
    losses = {"alice-1": 0.75}
    if shape is None:
        # A recorded URI cannot substitute for an identified writer and compatible reader.
        assert evidence["state"] == "failed" and len(agent.submissions) == 2
        assert "workload.terminal" in signals and "workload.resumed" not in signals
        http.close()
    else:
        assert evidence["state"] == "running"
        assert "workload.resumed" in signals
        _assert_logs(http, borrower, owner, wid, 3)
        http.close()
        _record_result(root, wid, "alice", "research", 2, 0.25)
        losses["alice-2"] = 0.25
        agent.succeed(wid)
        asyncio.run(controller.observe_workloads_once())

    delivered = _deliver_offline(controller, monkeypatch)
    for payload in (page, delivered[f"{URL}/alice"]):
        text = json.dumps(payload)
        assert all(value not in text for value in private)
        reports = [row for row in payload["alerts"] if "workload.restore_reported" in row["signals"]]
        if reported_step is None:
            assert not reports
        else:
            (report,) = reports
            assert report["action"] == "workload.restore_reported" and report["restore_confirmed"] is False
            assert report["attempt"] == evidence["attempt"] and report["reported_step"] == reported_step
    with TrackingIndex(tmp_path / "tracker.sqlite") as index:
        store = LocalTrackingStore(root)
        assert index.scan(store).errors == 0
        tracker = create_tracker_app(store, index, token="mock-tracker-credential")
        app.state.tracking_transport = httpx.ASGITransport(app=tracker)
        http = TestClient(app, base_url=ORIGIN)
        state = "failed" if shape is None else "succeeded"
        _assert_terminal(http, borrower, owner, borrower_query, delivered[f"{URL}/alice"], wid, state)
        owner_delivery = delivered[f"{URL}/bob"]
        owner_page = _assert_terminal(http, owner, borrower, owner_query, owner_delivery, owner_wid, "succeeded")
        for payload in (owner_page, owner_delivery):
            text = json.dumps(payload)
            assert all(value not in text for value in (wid, "workload.restore_reported", *private))
        _assert_private_results(http, borrower, owner, wid, losses)
        _assert_private_results(http, owner, borrower, owner_wid, {"bob-1": 0.5})
        history = asyncio.run(_lease_history(service.repository))
        # Even the restart rejected before worker submission acquired a lease.
        assert sorted(lease.workload_id for lease in history) == sorted([wid, owner_wid, wid])
        _assert_spend(http, owner, borrower, history, owner_wid, wid, "development", "succeeded", 1)
        _assert_spend(http, borrower, owner, history, wid, owner_wid, "research", state, 2)
        if shape is not None:
            final = _ok(http, borrower, "list_alerts", **follow_up)
            assert any("workload.terminal" in row["signals"] for row in final["alerts"])
            args = {"run_ids": list(losses), "keys": ["loss"]}
            comparison = _ok(http, borrower, "compare_runs", **args)
            assert comparison["metrics"]["loss"]["values"]["alice-2"]["delta_vs_baseline"] == -0.5
            assert _call(http, "compare_runs", {**args, "org_id": "acme", "project_id": "research"}, headers=owner)[0]
        http.close()
