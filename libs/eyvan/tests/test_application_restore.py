# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""An application report is not a URI, fresh progress, or verified model state."""

from __future__ import annotations

import asyncio
import hashlib
import json
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool
from test_mcp_server import DEV_ALICE, HELLO, ORIGIN, _call, _rpc
from test_mcp_server import _isolated_home as _isolated_home
from test_workload_watches import _subscribe, _tool

import eyvan
from eyvan import records as rec
from eyvan.artifacts.managed import callable_uri, result_uri
from eyvan.config import EyvanSettings
from eyvan.server.api.app import create_app
from eyvan.server.controller import EyvanController
from eyvan.server.persistence.local import LocalJsonRepository
from eyvan.server.persistence.sqlalchemy import SqlAlchemyRepository, create_schema
from eyvan.worker.runtime import progress

URI = "gs://private-bucket/step-40"


def _hash(uri):
    return hashlib.sha256(uri.encode()).hexdigest()


def _payload(rank=0, step=40, uri=URI, **flags):
    return {
        "attempt": 2,
        "rank": rank,
        "restore": {"checkpoint_uri_sha256": _hash(uri), "step": step, **flags},
    }


def _plane(tmp_path, repo=None) -> TestClient:
    settings = EyvanSettings(
        dev_auth_enabled=True,
        team_mode=True,
        controller_enabled=False,
        artifact_token_key="k" * 32,
        public_url="https://plane.test",
        artifact_store_uri=str(tmp_path / "art"),
    )
    return TestClient(create_app(settings=settings, repository=repo), base_url=ORIGIN)


def _start(tmp_path, *, ranks=1, hint=URI, managed=False, repo=None):
    http = _plane(tmp_path, repo)
    spec = rec.WorkloadDefinition.model_validate(HELLO)
    if managed:
        execution = rec.CallableExecution(
            artifact_uri=callable_uri("1" * 64), sha256="1" * 64, python="3.11", result_uri=result_uri("wl-g4")
        )
        spec = spec.model_copy(update={"execution": execution})
    wl = rec.WorkloadRecord(
        id="wl",
        org_id="acme",
        project_id="r",
        created_by="alice",
        state="running",
        spec=spec,
        attempt=2,
        generation=4,
        remote_id="running",
        checkpoint_uri=hint,
    )
    cell = rec.CellRecord(
        id="cell",
        provider="local",
        region="local",
        runtime_process_count=ranks,
        capacity=rec.ResourceVector(tpu=8),
        allocatable=rec.ResourceVector(tpu=8),
    )
    topo = EyvanController._freeze_attempt_topology(wl, [cell])
    service = http.app.state.service

    async def seed():
        async with service.repository.transaction() as tx:
            await tx.put_workload(wl)
            await tx.put_workload_topology(topo)

    asyncio.run(seed())
    controller = http.app.state.controller
    _, env = controller._render_execution(wl, runtime_environment={}, cell_provider="local")
    return http, wl, env


def _post(http, env, payload):
    url = urlsplit(env["EYVAN_PROGRESS_URL"])
    return http.post(
        f"{url.path}?{url.query}", headers={"X-Eyvan-Artifact-Token": env["EYVAN_MANAGED_RESULT_TOKEN"]}, json=payload
    )


def _recovery(http, *, diagnose=False):
    name = "diagnose_workload" if diagnose else "recovery_status"
    failed, doc = _call(http, name, {"workload_id": "wl"}, headers=DEV_ALICE)
    assert not failed, doc
    result = doc["recovery"] if diagnose else doc
    assert not result["resume_confirmed"] and not result["resume_supported"]
    assert URI not in str(result) and _hash(URI) not in str(result)
    return result["application_restore"]


async def _change(http, wl, **changes):
    async with http.app.state.service.repository.transaction() as tx:
        await tx.put_workload(wl.model_copy(update=changes))


async def _events(http):
    async with http.app.state.service.repository.transaction() as tx:
        return [event for event in await tx.list_events(entity_id="wl") if event.action == "workload.restore_reported"]


@pytest.mark.parametrize("managed", [False, True])
def test_receipt_survives_progress_and_terminal_state_without_certifying_restore(tmp_path, managed):
    http, wl, env = _start(tmp_path, managed=managed)
    assert _recovery(http)["status"] == "not_reported"
    progress = {"attempt": 2, "rank": 0, "step": 42, "message": "restored", "metrics": {"restored": 1}}
    previous = _post(http, env, progress).json()
    assert _recovery(http)["status"] == "not_reported"
    body = _payload(input_state_restored=True, cache_restored=False)
    accepted = _post(http, env, body)
    assert accepted.status_code == 200, accepted.text
    doc = accepted.json()
    assert doc["step"] == 42 and doc["reported_at"] == previous["reported_at"]
    assert doc["restore"]["step"] == 40 and doc["restore"]["generation"] == 4
    assert _hash(URI) not in accepted.text and URI not in accepted.text
    assert _post(http, env, body).json() == doc
    assert _post(http, env, _payload(step=41)).status_code == 409
    assert _post(http, env, progress | {"step": 43}).json()["restore"] == doc["restore"]
    (event,) = asyncio.run(_events(http))
    assert event.payload["attempt"] == 2 and event.payload["generation"] == 4
    assert URI not in event.model_dump_json() and _hash(URI) not in event.model_dump_json()
    asyncio.run(_change(http, wl, state=rec.WorkloadState.SUCCEEDED, checkpoint_uri="gs://later"))
    assert _post(http, env, body).status_code == 409
    expected = {
        "status": "reported",
        "reported_ranks": 1,
        "total_ranks": 1,
        "step": 40,
        "input_state_restored": True,
        "cache_restored": False,
    }
    assert _recovery(http) == _recovery(http, diagnose=True) == expected
    asyncio.run(_change(http, wl, generation=5))
    assert _recovery(http)["status"] == "not_reported"
    asyncio.run(_change(http, wl, attempt=3, generation=5))
    assert _post(http, env, body | {"attempt": 3}).status_code == 403
    assert _recovery(http)["reported_ranks"] == 0


@pytest.mark.parametrize("same_step", [True, False])
def test_native_fanout_requires_distinct_rank_addresses_and_consistent_steps(tmp_path, same_step):
    http, _, env = _start(tmp_path, ranks=2, hint=URI + "/")
    assert _post(http, env, _payload(uri=URI + "/")).status_code == 409
    assert _post(http, env, _payload(uri=URI + "/rank-1")).status_code == 409
    first = _payload(uri=URI + "/rank-0", input_state_restored=True)
    assert _post(http, env, first).status_code == 200
    assert _post(http, env, first).status_code == 200
    partial = _recovery(http)
    assert partial["status"] == "partial" and partial["reported_ranks"] == 1 and partial["step"] is None
    assert not asyncio.run(_events(http))
    second = _payload(1, 40 if same_step else 41, URI + "/rank-1")
    assert _post(http, env, second).status_code == 200
    result = _recovery(http)
    assert result["status"] == ("reported" if same_step else "inconsistent")
    assert result["step"] == (40 if same_step else None) and result["input_state_restored"] is None
    assert result["reported_ranks"] == result["total_ranks"] == 2
    assert len(asyncio.run(_events(http))) == int(same_step)


def test_reject_invalid_context_and_later_checkpoint_without_consuming_receipt(tmp_path):
    http, wl, env = _start(tmp_path)
    assert _post(http, env, _payload(rank=1)).status_code == 400
    assert _post(http, env, _payload() | {"attempt": 1}).status_code == 409
    assert _post(http, env, _payload() | {"attempt": 3}).status_code == 400
    assert _post(http, env, _payload(uri="gs://wrong")).status_code == 409
    for payload in (
        _payload(step=True),
        _payload(input_state_restored=1),
        _payload() | {"step": 40},
        _payload(rank=False),
    ):
        assert _post(http, env, payload).status_code == 422
    asyncio.run(_change(http, wl, checkpoint_uri="gs://later"))
    assert _post(http, env, _payload(uri="gs://later")).status_code == 409
    assert _recovery(http)["status"] == "not_reported" and not asyncio.run(_events(http))


def test_application_cannot_acknowledge_checkpoint_saved_during_cold_launch(tmp_path):
    http, wl, env = _start(tmp_path, managed=True, hint=None)
    asyncio.run(_change(http, wl, checkpoint_uri=URI))
    assert _post(http, env, _payload()).status_code == 409
    assert _recovery(http)["status"] == "not_reported"


@pytest.mark.parametrize("ranks", [1, 2])
def test_frozen_rank_hint_survives_saves_before_first_delivery_and_replay(tmp_path, ranks):
    http, wl, env = _start(tmp_path, ranks=ranks)
    if ranks == 1:
        assert _post(http, env, _payload(uri=f"{URI}/rank-0")).status_code == 409
    asyncio.run(_change(http, wl, checkpoint_uri="gs://new"))
    for rank in range(ranks):
        suffix = "" if ranks == 1 else f"/rank-{rank}"
        assert _post(http, env, _payload(rank, uri="gs://new" + suffix)).status_code == 409
        body = _payload(rank, uri=URI + suffix)
        first = _post(http, env, body)
        assert first.status_code == 200, first.text
        asyncio.run(_change(http, wl, checkpoint_uri="gs://even-later"))
        assert _post(http, env, body).json() == first.json()
    assert _recovery(http)["status"] == "reported"
    assert len(asyncio.run(_events(http))) == 1


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("get_workload", {"workload_id": "wl"}),
        ("get_workload_logs", {"workload_id": "wl"}),
        ("get_workload_logs", {"workload_id": "wl", "limit": 2}),
        ("diagnose_workload", {"workload_id": "wl"}),
        ("eyvan_api_get", {"path": "/api/v1/workloads/wl"}),
        ("eyvan_api_get", {"path": "/api/v1/workloads"}),
    ],
)
def test_agent_views_after_checkpoint_rotation_do_not_publish_addresses(tmp_path, monkeypatch, name, args):
    http, wl, env = _start(tmp_path)
    assert _post(http, env, _payload()).status_code == 200
    later = "gs://private-bucket/step-43"
    spec = wl.spec.model_copy(
        update={"checkpointable": True, "checkpoint_hook": "private-hook", "checkpoint_output_uri": later}
    )
    text = f"loaded {URI}/rank-0 then saved {later}"
    asyncio.run(_change(http, wl, checkpoint_uri=later, spec=spec, scheduling_reason=text))

    async def logs(wid):
        return text

    async def page(wid, **kwargs):
        return {"records": [{"message": text}], "next_cursor": None}

    monkeypatch.setattr(http.app.state.controller, "workload_logs", logs)
    monkeypatch.setattr(http.app.state.controller, "workload_log_page", page)
    result = _rpc(
        http,
        "tools/call",
        {"name": name, "arguments": args},
        headers={**DEV_ALICE, "MCP-Protocol-Version": "2025-06-18"},
    ).json()["result"]
    assert not result["isError"], result
    assert json.loads(result["content"][0]["text"]) == result["structuredContent"]
    assert all(value not in json.dumps(result) for value in ("private-bucket", "private-hook", _hash(URI)))
    if name == "get_workload_logs":
        assert "then saved" in str(result)
    assert _recovery(http)["status"] == "reported"


def test_generation_change_between_token_check_and_write_cannot_rebind_report(tmp_path, monkeypatch):
    http, wl, env = _start(tmp_path)
    service = http.app.state.service
    original = service.record_progress_report

    async def race(**kwargs):
        await _change(http, wl, generation=5)
        return await original(**kwargs)

    monkeypatch.setattr(service, "record_progress_report", race)
    response = _post(http, env, _payload())
    assert response.status_code == 409, response.text
    assert not asyncio.run(_events(http))
    assert URI not in json.dumps(response.json())


@pytest.mark.parametrize("backend", ["local", "sqlite"])
def test_restore_report_replays_after_reopening_and_notifies_once(tmp_path, monkeypatch, backend):
    engine = None
    if backend == "sqlite":
        pytest.importorskip("aiosqlite")
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'plane.db'}", poolclass=NullPool)
        asyncio.run(create_schema(engine))

    def reopen():
        repo = LocalJsonRepository(tmp_path / "plane.json") if engine is None else SqlAlchemyRepository(engine)
        asyncio.run(repo.open())
        return repo

    http, wl, env = _start(tmp_path, repo=reopen())

    def deliver(req, **kwargs):
        url = urlsplit(req.full_url)
        response = http.post(f"{url.path}?{url.query}", headers=dict(req.header_items()), content=req.data)
        response.raise_for_status()
        return response.status_code, response.content

    monkeypatch.setattr(progress, "urlopen_retry", deliver)
    try:
        watch = _subscribe(http, wl.id, event_types=["workload.restore_reported"])
        assert eyvan.report_checkpoint_restore(URI, step=0, input_state_restored=True, environment=env)
        asyncio.run(http.app.state.service.repository.close())
        http = _plane(tmp_path, reopen())
        assert _recovery(http)["step"] == 0
        assert eyvan.report_checkpoint_restore(URI, step=0, input_state_restored=True, environment=env)
        (alert,) = _tool(http, "list_alerts", {"watch_id": watch["watch_id"]})["alerts"]
        assert alert["signals"] == ["workload.restore_reported"] and alert["attempt"] == 2
        assert alert["restore_confirmed"] is False and alert["reported_step"] == 0
        assert URI not in str(alert) and _hash(URI) not in str(alert)
    finally:
        asyncio.run(http.app.state.service.repository.close())
        if engine is not None:
            asyncio.run(engine.dispose())
