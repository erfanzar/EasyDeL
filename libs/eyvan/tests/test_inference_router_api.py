# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""End-to-end ASGI tests for Eyvan managed inference API, prefix router, SSE streaming, and failover."""

from __future__ import annotations

import asyncio
import json
import typing as tp
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from eyvan.config import EyvanSettings
from eyvan.records import (
    InferenceDecisionKind,
    InferenceDeploymentState,
    InferenceReplicaState,
    InferenceReplicaTelemetry,
    OrganizationRecord,
    Principal,
    ProjectRecord,
    Role,
    RoleGrant,
    WorkloadState,
)
from eyvan.server.api.app import create_app
from eyvan.server.api.dashboard_sessions import SESSION_COOKIE
from eyvan.server.api.inference_proxy import InferenceRouterRuntime
from eyvan.server.controller import EyvanController
from eyvan.server.persistence.memory import InMemoryRepository
from eyvan.server.service.control_plane import ControlPlaneService
from eyvan.server.service.errors import ConflictError

pytestmark = pytest.mark.fast


class _TestVerifier:
    _PRINCIPALS: tp.ClassVar[dict[str, Principal]] = {
        "alice": Principal(subject="alice", grants=(RoleGrant(role=Role.FLEET_ADMIN),)),
        "viewer": Principal(
            subject="viewer", grants=(RoleGrant(role=Role.PROJECT_VIEWER, org_id="org-a", project_id="proj-a"),)
        ),
    }

    async def verify(self, token: str) -> Principal:
        if token not in self._PRINCIPALS:
            raise ValueError("unknown token")
        return self._PRINCIPALS[token]


def _dev_headers(subject: str = "alice") -> dict[str, str]:
    return {"Authorization": f"Bearer {subject}"}


def _dashboard_headers(app: FastAPI) -> dict[str, str]:
    cookie = app.state.dashboard_sessions.create_session(access_token="alice", id_token=None, expires_in=600)
    return {"Cookie": f"{SESSION_COOKIE}={cookie}", "Origin": app.state.authenticator.settings.public_url}


def _make_mock_upstream_transport(
    calls: list[tuple[str, str, dict[str, str], dict[str, tp.Any]]],
    *,
    fail_hosts: set[str],
) -> httpx.MockTransport:
    async def handler(request: httpx.Request) -> httpx.Response:
        netloc = request.url.netloc.decode("ascii") if isinstance(request.url.netloc, bytes) else str(request.url.netloc)
        host = f"{request.url.scheme}://{netloc}"
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        headers = {k.lower(): v for k, v in request.headers.items()}
        calls.append((host, request.url.path, headers, body))

        if host in fail_hosts:
            raise httpx.ConnectError(f"simulated spot preemption on {host}", request=request)

        if request.url.path == "/v1/messages":
            return httpx.Response(
                200,
                json={
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": f"anthropic-ok from {host}"}],
                },
            )

        if body.get("stream") is True:
            sse_chunks = [
                f'data: {{"id":"cmpl-1","choices":[{{"delta":{{"content":"hello from {host}"}}}}]}}\n\n'.encode(),
                b'data: {"id":"cmpl-1","choices":[{"delta":{"content":"!"}}]}\n\n',
                b"data: [DONE]\n\n",
            ]

            class _ChunkStream(httpx.AsyncByteStream):
                async def __aiter__(self):
                    for chunk in sse_chunks:
                        yield chunk

            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_ChunkStream(),
            )

        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "model": body.get("model", "qwen3-27b"),
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": f"ok from {host}"}, "finish_reason": "stop"}
                ],
            },
        )

    return httpx.MockTransport(handler)


async def _create_test_app(
    tmp_path: Path,
    calls: list[tuple[str, str, dict[str, str], dict[str, tp.Any]]],
    *,
    fail_hosts: set[str],
):
    repo = InMemoryRepository()
    async with repo.transaction() as tx:
        await tx.put_organization(OrganizationRecord(id="org-a", owner="alice", created_by="alice"))
        await tx.put_project(ProjectRecord(org_id="org-a", id="proj-a", owner="alice", created_by="alice"))

    settings = EyvanSettings(
        controller_enabled=False,
        artifact_token_key="test-inference-api-secret-key-0001",
        artifact_store_uri=str(tmp_path / "artifacts"),
        local_state_path=str(tmp_path / "state.json"),
    )
    app = create_app(settings=settings, repository=repo, verifier=_TestVerifier())
    # Replace the router runtime transport with our deterministic mock upstream transport.
    mock_transport = _make_mock_upstream_transport(calls, fail_hosts=fail_hosts)
    router: InferenceRouterRuntime = app.state.inference_router
    router._custom_transport = mock_transport
    router._allow_loopback_upstreams = True
    router._wake_poll_interval_s = 0.02
    return app, repo


@pytest.mark.parametrize("subject", ["viewer", "alice"])
async def test_inference_read_projection_preserves_only_authorized_runtime(tmp_path: Path, subject: str) -> None:
    app, _ = await _create_test_app(tmp_path, [], fail_hosts=set())
    base = "/api/v1/inference/deployments"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        dashboard = _dashboard_headers(app)
        created = await client.post(
            base,
            headers=dashboard,
            json={
                "org_id": "org-a",
                "project_id": "proj-a",
                "slug": "privacy",
                "name": "Private runtime",
                "engine_spec": {
                    "engine": "custom",
                    "model": "model-a",
                    "environment": {"TRAIN_LABEL": "private-test-env"},
                    "command_override": "serve --name private-test-command",
                    "extra_args": ["private-test-argument"],
                    "dependencies": ["private-test-dependency"],
                    "compilation_cache_uri": "gs://private-test-bucket/cache",
                    "metrics_path": "/private-test-metrics",
                },
                "capacity_policy": {"shape": "v6e-8"},
            },
        )
        assert created.status_code == 201, created.text
        dep_id = created.json()["deployment"]["id"]
        path = f"{base}/{dep_id}"
        service = app.state.service
        replica = await service.spawn_inference_replica(dep_id)
        assert replica is not None
        await _start_child(service, replica.replica_id)
        await service.apply_inference_replica_update(
            replica.replica_id,
            state=InferenceReplicaState.READY,
            endpoint_url="http://10.0.0.10:8001",
            telemetry=InferenceReplicaTelemetry(last_probe_error="private-test-metrics"),
        )
        headers = _dev_headers(subject)
        listing = await client.get(base, headers=headers)
        detail = await client.get(path, headers=headers)
        assert listing.status_code == detail.status_code == 200
        assert bool(detail.json()["replicas"][0].get("endpoint_url")) == (subject == "alice")
        for item in (listing.json()[0], detail.json()):
            assert item["can_manage"] is (subject == "alice")
            dep = item["deployment"]
            assert dep["id"] == dep_id and dep["engine_spec"]["model"] == "model-a"
            assert dep["api_key_prefix"] and item["deployment_endpoint_path"] == "/inference/privacy/v1"
            if subject == "viewer":
                assert "private-test-" not in json.dumps(item)
                assert dep["api_key_prefix"] != created.json()["deployment"]["api_key_prefix"]
            else:
                assert dep["engine_spec"]["environment"] == {"TRAIN_LABEL": "private-test-env"}
                assert dep["api_key_prefix"] == created.json()["deployment"]["api_key_prefix"]
            assert "api_key_sealed" not in dep and "api_key_sha256" not in dep
        reveal = await client.post(f"{path}/api-key/reveal", headers=dashboard)
        assert reveal.status_code == 200 and reveal.json()["api_key"] == created.json()["api_key"]


async def test_inference_management_does_not_return_stored_key_material(tmp_path: Path) -> None:
    app, _ = await _create_test_app(tmp_path, [], fail_hosts=set())
    base = "/api/v1/inference/deployments"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        dashboard = _dashboard_headers(app)
        created = await client.post(
            base,
            headers=dashboard,
            json={
                "org_id": "org-a",
                "project_id": "proj-a",
                "slug": "privacy",
                "name": "Private runtime",
                "engine_spec": {"model": "model-a"},
                "capacity_policy": {"shape": "v6e-8"},
            },
        )
        assert created.status_code == 201 and created.json()["api_key"]
        dep = created.json()["deployment"]
        paused = await client.post(f"{base}/{dep['id']}/pause", headers=dashboard)
        assert paused.status_code == 200
        for item in (dep, paused.json()):
            assert "api_key_sealed" not in item and "api_key_sha256" not in item


async def test_inference_oidc_bearer_cannot_manage_on_non_team_plane(tmp_path: Path) -> None:
    app, _ = await _create_test_app(tmp_path, [], fail_hosts=set())
    assert not app.state.authenticator.settings.team_mode
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        path = "/api/v1/inference/deployments"
        assert (await client.get(path, headers=_dev_headers())).status_code == 200
        for suffix in ("api-key/reveal", "pause"):
            result = await client.post(f"{path}/nonexistent/{suffix}", headers=_dev_headers())
            assert result.status_code == 401 and "dashboard session" in result.text


async def _start_child(service: ControlPlaneService, replica_id: str) -> None:
    async with service.repository.transaction() as tx:
        child = await tx.get_workload(replica_id)
        assert child is not None
        await tx.put_workload(child.model_copy(update={"state": WorkloadState.RUNNING}))


async def _ready_pair(client: httpx.AsyncClient, app: FastAPI, *, slug: str = "pair") -> tuple[str, str, dict[str, str]]:
    service = app.state.service
    created = await client.post(
        "/api/v1/inference/deployments",
        headers=_dashboard_headers(app),
        json={
            "org_id": "org-a",
            "project_id": "proj-a",
            "slug": slug,
            "name": "Pair",
            "engine_spec": {"engine": "esurge", "model": slug},
            "capacity_policy": {"shape": "v6e-8"},
            "autoscale_policy": {"min_replicas": 0, "target_replicas": 2, "max_replicas": 2},
        },
    )
    assert created.status_code == 201, created.text
    dep_id = created.json()["deployment"]["id"]
    replicas = {}
    for host in ("10.0.0.10", "10.0.0.11"):
        rep = await service.spawn_inference_replica(dep_id)
        assert rep is not None
        replicas[host] = rep.replica_id
        await _start_child(service, rep.replica_id)
        await service.apply_inference_replica_update(
            rep.replica_id, state=InferenceReplicaState.READY, endpoint_url=f"http://{host}:8001"
        )
    return dep_id, created.json()["api_key"], replicas


@pytest.mark.parametrize("change", ["rotate", "engine", "capacity"])
async def test_revision_turnover_restores_authenticated_routing(tmp_path: Path, change: str) -> None:
    calls = []
    app, repo = await _create_test_app(tmp_path, calls, fail_hosts=set())
    service = app.state.service
    actor = _TestVerifier._PRINCIPALS["alice"]
    router = app.state.inference_router
    controller = EyvanController(
        repo, service, settings=EyvanSettings(), on_inference_replica_draining=router.invalidate_replica
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        dep_id, key, old = await _ready_pair(client, app)

        async def infer(token: str) -> httpx.Response:
            return await client.post(
                "/inference/v1/completions", headers=_dev_headers(token), json={"model": "pair", "prompt": "test"}
            )

        assert (await infer(key)).status_code == 200
        before = await service.get_inference_deployment(actor, dep_id)
        if change == "rotate":
            dep, current_key = await service.rotate_inference_api_key(actor, dep_id)
            assert (await infer(key)).status_code == 401
        else:
            current_key = key
            if change == "engine":
                dep = await service.update_inference_deployment(
                    actor, dep_id, engine_spec=before.engine_spec.model_copy(update={"port": 8012})
                )
            else:
                dep = await service.update_inference_deployment(
                    actor, dep_id, capacity_policy=before.capacity_policy.model_copy(update={"zones": ("us-east5-b",)})
                )
        assert dep.revision == before.revision + 1
        snap = await service.get_inference_routing_snapshot(dep_id)
        for rep in snap.replicas:
            assert not await service.validate_inference_route(snap, rep)
            async with repo.transaction() as tx:
                child = await tx.get_workload(rep.replica_id)
            with pytest.raises(ConflictError, match="revision"):
                await service.get_replica_runtime_config(workload=child)

        now = datetime.now(UTC)
        await controller.reconcile_inference_replicas_once(now=now)
        async with repo.transaction() as tx:
            for rid in old.values():
                retiring = await tx.get_inference_replica(rid)
                assert retiring.state is InferenceReplicaState.DRAINING
                assert retiring.drain_deadline_at == now + timedelta(seconds=dep.drain_policy.drain_timeout_s)
        deadline = now + timedelta(seconds=dep.drain_policy.drain_timeout_s)
        await controller.reconcile_inference_lifecycle_once(now=deadline)
        async with repo.transaction() as tx:
            for rid in old.values():
                child = await tx.get_workload(rid)
                assert child.state is WorkloadState.CANCELLING
                await tx.put_workload(child.model_copy(update={"state": WorkloadState.CANCELLED}))
        await controller.reconcile_inference_lifecycle_once(now=deadline)
        await controller.reconcile_inference_replicas_once(now=deadline)
        snap = await service.get_inference_routing_snapshot(dep_id)
        successors = [r for r in snap.replicas if r.state is not InferenceReplicaState.TERMINATED]
        assert len(successors) == dep.desired_replicas == 2
        for i, rep in enumerate(successors):
            assert rep.deployment_revision == dep.revision and not rep.is_surge
            await _start_child(service, rep.replica_id)
            await service.apply_inference_replica_update(
                rep.replica_id,
                state=InferenceReplicaState.READY,
                endpoint_url=f"http://10.0.0.{20 + i}:{dep.engine_spec.port}",
            )
        snap = await service.get_inference_routing_snapshot(dep_id)
        for rep in snap.replicas:
            assert await service.validate_inference_route(snap, rep) == (rep.replica_id not in old.values())
        assert (await infer(current_key)).status_code == 200
        assert len(calls) == 2 and calls[-1][0] in {f"http://10.0.0.{i}:{dep.engine_spec.port}" for i in (20, 21)}
        assert calls[-1][2]["authorization"] == f"Bearer {current_key}"
    await router.close()


@pytest.mark.parametrize("action", ["pause", "zero"])
async def test_ready_replicas_cannot_bypass_pause_or_atomic_wake(tmp_path: Path, action: str) -> None:
    app, _ = await _create_test_app(tmp_path, [], fail_hosts=set())
    service = app.state.service
    actor = _TestVerifier._PRINCIPALS["alice"]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        dep_id, key, _ = await _ready_pair(client, app)
        admitted = []

        async def upstream(request: httpx.Request) -> httpx.Response:
            dep = await service.get_inference_deployment(actor, dep_id)
            admitted.append((dep.state, dep.desired_replicas))
            return httpx.Response(200)

        app.state.inference_router._custom_transport = httpx.MockTransport(upstream)

        async def infer() -> httpx.Response:
            return await client.post(
                "/inference/v1/completions", headers=_dev_headers(key), json={"model": "pair", "prompt": "test"}
            )

        assert (await infer()).status_code == 200  # Prime snapshot and key caches.
        if action == "pause":
            await service.pause_inference_deployment(actor, dep_id)
            assert (await infer()).status_code == 401
            assert admitted == [(InferenceDeploymentState.ACTIVE, 2)]
            assert (await service.get_inference_deployment(actor, dep_id)).state is InferenceDeploymentState.PAUSED
        else:
            await service.scale_inference_deployment(actor, dep_id, desired_replicas=0)
            assert (await infer()).status_code == 200
            assert admitted == [(InferenceDeploymentState.ACTIVE, 2), (InferenceDeploymentState.ACTIVE, 1)]
            decisions = await service.list_inference_decisions(actor, dep_id)
            assert sum(d.kind is InferenceDecisionKind.WAKE_FROM_ZERO for d in decisions) == 1
    await app.state.inference_router.close()


@pytest.mark.parametrize("change", ["pause", "rotate"])
async def test_auth_is_not_reused_across_key_open_race(
    tmp_path: Path, change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    app, _ = await _create_test_app(tmp_path, calls, fail_hosts=set())
    service = app.state.service
    actor = _TestVerifier._PRINCIPALS["alice"]
    open_key = service.open_inference_deployment_key_internal

    async def race(deployment_id: str) -> str:
        if change == "pause":
            await service.pause_inference_deployment(actor, deployment_id)
        else:
            await service.rotate_inference_api_key(actor, deployment_id)
        return await open_key(deployment_id)

    monkeypatch.setattr(service, "open_inference_deployment_key_internal", race)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        _, key, _ = await _ready_pair(client, app)
        resp = await client.post(
            "/inference/v1/completions", headers=_dev_headers(key), json={"model": "pair", "prompt": "test"}
        )
        assert not calls
        assert resp.status_code == 404
    await app.state.inference_router.close()


async def test_first_attempt_rechecks_direct_drain_during_key_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    app, _ = await _create_test_app(tmp_path, calls, fail_hosts=set())
    service = app.state.service
    open_key = service.open_inference_deployment_key_internal
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        _, key, replicas = await _ready_pair(client, app)

        async def drain(deployment_id: str) -> str:
            for rid in replicas.values():
                await service.drain_inference_replica(_TestVerifier._PRINCIPALS["alice"], deployment_id, rid)
            return await open_key(deployment_id)

        monkeypatch.setattr(service, "open_inference_deployment_key_internal", drain)
        resp = await client.post(
            "/inference/v1/completions", headers=_dev_headers(key), json={"model": "pair", "prompt": "test"}
        )
        assert not calls
        assert resp.status_code == 503
    await app.state.inference_router.close()


async def test_unrelated_drain_during_snapshot_does_not_reject_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    app, _ = await _create_test_app(tmp_path, calls, fail_hosts=set())
    service = app.state.service
    snapshot = service.get_inference_routing_snapshot
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        dep_id, key, replicas = await _ready_pair(client, app)
        other, _, others = await _ready_pair(client, app, slug="other")
        rid = next(iter(others.values()))

        async def race(deployment_id: str):
            snap = await snapshot(deployment_id)
            assert deployment_id == dep_id
            await service.drain_inference_replica(_TestVerifier._PRINCIPALS["alice"], other, rid)
            app.state.inference_router.invalidate_replica(other, rid)
            return snap

        monkeypatch.setattr(service, "get_inference_routing_snapshot", race)
        resp = await client.post(
            "/inference/v1/completions", headers=_dev_headers(key), json={"model": "pair", "prompt": "test"}
        )
        assert resp.status_code == 200
        assert resp.headers["x-eyvan-replica-id"] in replicas.values()
        assert len(calls) == 1
    await app.state.inference_router.close()


@pytest.mark.parametrize("change", ["generation", "pending", "terminal", "parent", "deployment", "revision", "endpoint"])
async def test_cached_ready_rows_cannot_outlive_serving_children(
    tmp_path: Path, change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    app, repo = await _create_test_app(tmp_path, calls, fail_hosts=set())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        _, key, replicas = await _ready_pair(client, app)

        async def infer() -> httpx.Response:
            return await client.post(
                "/inference/v1/completions", headers=_dev_headers(key), json={"model": "pair", "prompt": "test"}
            )

        assert (await infer()).status_code == 200

        async def cache_miss(deployment_id: str) -> None:
            pytest.fail(f"unexpected snapshot or key cache miss for {deployment_id}")

        monkeypatch.setattr(app.state.service, "get_inference_routing_snapshot", cache_miss)
        monkeypatch.setattr(app.state.service, "open_inference_deployment_key_internal", cache_miss)
        async with repo.transaction() as tx:
            for rid in replicas.values():
                child = await tx.get_workload(rid)
                assert child is not None
                if change in {"deployment", "revision"}:
                    field = "deployment_id" if change == "deployment" else "revision"
                    metadata = {**child.spec.metadata, f"eyvan.inference/{field}": "2"}
                    update = {"spec": child.spec.model_copy(update={"metadata": metadata})}
                else:
                    update = {
                        "generation": {"generation": child.generation + 1},
                        "pending": {"state": WorkloadState.PENDING},
                        "terminal": {"state": WorkloadState.CANCELLED},
                        "parent": {"parent_workload_id": "another-parent"},
                        "endpoint": {"service_endpoint": "http://10.0.0.15:8001"},
                    }[change]
                await tx.put_workload(child.model_copy(update=update))
        assert (await infer()).status_code == 503
        assert len(calls) == 1
    await app.state.inference_router.close()


async def test_ready_endpoint_without_child_is_not_serving(tmp_path: Path) -> None:
    calls = []
    app, repo = await _create_test_app(tmp_path, calls, fail_hosts=set())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        _, key, replicas = await _ready_pair(client, app)
        async with repo.transaction() as tx:
            for rid in replicas.values():
                rep = await tx.get_inference_replica(rid)
                assert rep is not None
                await tx.put_inference_replica(rep.model_copy(update={"state": InferenceReplicaState.DRAINING}))
            await tx.put_inference_replica(rep.model_copy(update={"replica_id": "orphan"}))
        resp = await client.post(
            "/inference/v1/completions", headers=_dev_headers(key), json={"model": "pair", "prompt": "test"}
        )
        assert resp.status_code == 503
        assert not calls
    await app.state.inference_router.close()


@pytest.mark.parametrize(
    "change", ["drain", "drain-connect", "operator-drain", "pause", "rotate", "generation", "child-generation", "zero"]
)
async def test_retry_rechecks_untried_replica_before_forwarding(tmp_path: Path, change: str) -> None:
    app, _ = await _create_test_app(tmp_path, [], fail_hosts=set())
    service = app.state.service
    actor = _TestVerifier._PRINCIPALS["alice"]
    hosts = []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        dep_id, key, replicas = await _ready_pair(client, app)

        async def upstream(request: httpx.Request) -> httpx.Response:
            hosts.append(request.url.host)
            if len(hosts) > 1:
                return httpx.Response(200)
            other = next(rid for host, rid in replicas.items() if host != request.url.host)
            if change == "pause":
                await service.pause_inference_deployment(actor, dep_id)
            elif change == "zero":
                await service.scale_inference_deployment(actor, dep_id, desired_replicas=0)
            elif change == "rotate":
                await service.rotate_inference_api_key(actor, dep_id)
            elif change == "generation":
                await service.apply_inference_replica_update(other, workload_generation=2)
            elif change == "child-generation":
                async with service.repository.transaction() as tx:
                    child = await tx.get_workload(other)
                    assert child is not None
                    await tx.put_workload(child.model_copy(update={"generation": child.generation + 1}))
            elif change == "operator-drain":
                await service.drain_inference_replica(actor, dep_id, other)
            else:
                await service.apply_inference_replica_update(other, state=InferenceReplicaState.DRAINING)
                if change == "drain-connect":
                    raise httpx.ConnectError("connection lost", request=request)
            return httpx.Response(503)

        app.state.inference_router._custom_transport = httpx.MockTransport(upstream)
        resp = await client.post(
            "/inference/v1/completions", headers=_dev_headers(key), json={"model": "pair", "prompt": "test"}
        )
        assert len(hosts) == 1
        assert resp.status_code == 503
        assert not app.state.inference_router._router_inflight
    await app.state.inference_router.close()


async def test_routing_never_selects_the_first_ambiguous_model_or_a_wrong_scope(tmp_path: Path) -> None:
    calls = []
    app, _ = await _create_test_app(tmp_path, calls, fail_hosts=set())
    resolve = app.state.service.resolve_inference_deployment_for_routing
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        for slug in ("first", "second"):
            created = await client.post(
                "/api/v1/inference/deployments",
                headers=_dashboard_headers(app),
                json={
                    "org_id": "org-a",
                    "project_id": "proj-a",
                    "slug": slug,
                    "name": slug,
                    "engine_spec": {"engine": "esurge", "model": "shared"},
                    "capacity_policy": {"shape": "v6e-8"},
                },
            )
            assert created.status_code == 201, created.text
        response = await client.post(
            "/inference/v1/completions", headers=_dev_headers(), json={"model": "shared", "prompt": "test"}
        )
        assert response.status_code == 400 and "ambiguous" in response.text
        assert not calls
        assert await resolve(model="shared") is None
        ref = created.json()["deployment"]["id"]
        assert await resolve(deployment_ref=ref, org_id="wrong") is None
        assert await resolve(deployment_ref=ref, project_id="wrong") is None
        assert (await resolve(deployment_ref=ref, org_id="org-a", project_id="proj-a")).id == ref


def test_inference_management_worker_callbacks_and_unified_proxy_routing(tmp_path: Path) -> None:
    async def _run() -> None:
        calls: list[tuple[str, str, dict[str, str], dict[str, tp.Any]]] = []
        fail_hosts: set[str] = set()
        app, repo = await _create_test_app(tmp_path, calls, fail_hosts=fail_hosts)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Create deployment via Management REST API.
            create_resp = await client.post(
                "/api/v1/inference/deployments",
                headers=_dashboard_headers(app),
                json={
                    "org_id": "org-a",
                    "project_id": "proj-a",
                    "slug": "qwen3-27b",
                    "name": "Qwen3 27B Spot Fleet",
                    "engine_spec": {
                        "engine": "esurge",
                        "model": "Qwen/Qwen3.8-27B",
                        "served_model_name": "qwen3-27b",
                        "model_aliases": ["qwen-27b"],
                        "port": 8001,
                        "max_model_len": 262144,
                        "max_num_seqs": 8,
                    },
                    "capacity_policy": {
                        "shape": "v6e-8",
                        "zones": ["us-central2-b", "us-east5-b"],
                        "capacity_class": "spot",
                        "spot_strict": True,
                    },
                    "autoscale_policy": {
                        "min_replicas": 1,
                        "target_replicas": 2,
                        "max_replicas": 8,
                    },
                },
            )
            assert create_resp.status_code == 201, create_resp.text
            created = create_resp.json()
            dep_id = created["deployment"]["id"]
            shared_key = created["api_key"]
            assert shared_key.startswith("eyv_inf_")
            assert created["unified_endpoint_path"] == "/inference/v1"
            assert created["deployment_endpoint_path"] == "/inference/qwen3-27b/v1"

            # 2. Spawn 2 replicas and bring both READY.
            service = app.state.service
            rep_a = await service.spawn_inference_replica(dep_id)
            rep_b = await service.spawn_inference_replica(dep_id)
            assert rep_a is not None and rep_b is not None

            # Verify worker-token runtime-config endpoint delivers shared key & command securely.
            async with repo.transaction() as tx:
                wl_a = await tx.get_workload(rep_a.replica_id)
                assert wl_a is not None
                await tx.put_workload(wl_a.model_copy(update={"state": WorkloadState.RUNNING}))
            wl_token = app.state.workload_capability.issue(
                workload_id=rep_a.replica_id,
                generation=wl_a.generation,
                org_id="org-a",
                project_id="proj-a",
            )
            bad_cfg = await client.get(
                f"/api/v1/inference/replicas/{rep_a.replica_id}/runtime-config",
                headers={"X-Eyvan-Workload-Token": "invalid-token"},
            )
            assert bad_cfg.status_code in {401, 403}

            good_cfg = await client.get(
                f"/api/v1/inference/replicas/{rep_a.replica_id}/runtime-config",
                headers={"X-Eyvan-Workload-Token": wl_token},
            )
            assert good_cfg.status_code == 200, good_cfg.text
            assert good_cfg.headers.get("cache-control") == "no-store"
            assert good_cfg.json()["api_key"] == shared_key

            # Mark both replicas READY with live endpoints and low telemetry.
            await _start_child(service, rep_b.replica_id)
            now = datetime.now(UTC)
            await service.apply_inference_replica_update(
                rep_a.replica_id,
                state=InferenceReplicaState.READY,
                endpoint_url="http://10.0.0.10:8001",
                telemetry=InferenceReplicaTelemetry(
                    running_requests=0, waiting_requests=0, kv_cache_utilization=0.10, observed_at=now
                ),
            )
            await service.apply_inference_replica_update(
                rep_b.replica_id,
                state=InferenceReplicaState.READY,
                endpoint_url="http://10.0.0.11:8001",
                telemetry=InferenceReplicaTelemetry(
                    running_requests=0, waiting_requests=0, kv_cache_utilization=0.10, observed_at=now
                ),
            )

            # 3. Unified /inference/v1/models authenticates with shared deployment API key, rejects bad key.
            unauth = await client.get("/inference/v1/models", headers={"Authorization": "Bearer wrong"})
            assert unauth.status_code == 401
            models_resp = await client.get("/inference/v1/models", headers={"Authorization": f"Bearer {shared_key}"})
            assert models_resp.status_code == 200
            model_ids = [m["id"] for m in models_resp.json()["data"]]
            assert "qwen3-27b" in model_ids and "qwen-27b" in model_ids

            # 4. OpenAI chat completion + prefix locality stickiness!
            long_system = "You are an expert distributed systems engineer. " * 25
            payload = {
                "model": "qwen3-27b",
                "messages": [
                    {"role": "system", "content": long_system},
                    {"role": "user", "content": "Explain prefix caching."},
                ],
            }
            r1 = await client.post(
                "/inference/v1/chat/completions",
                headers={"Authorization": f"Bearer {shared_key}"},
                json=payload,
            )
            assert r1.status_code == 200, r1.text
            first_replica = r1.headers["x-eyvan-replica-id"]
            assert calls[-1][2]["authorization"] == f"Bearer {shared_key}"

            # Second request with the SAME prefix MUST hit the SAME replica with prefix hit == 1.00!
            r2 = await client.post(
                "/inference/v1/chat/completions",
                headers={"Authorization": f"Bearer {shared_key}"},
                json={
                    "model": "qwen3-27b",
                    "messages": [
                        {"role": "system", "content": long_system},
                        {"role": "user", "content": "Explain prefix caching. Follow up question."},
                    ],
                },
            )
            assert r2.status_code == 200
            assert r2.headers["x-eyvan-replica-id"] == first_replica
            assert float(r2.headers["x-eyvan-prefix-hit"]) >= 0.80

            # 5. Unbuffered SSE streaming (with Accept-Encoding: gzip proving GZip is bypassed!).
            sse_resp = await client.post(
                "/inference/qwen3-27b/v1/chat/completions",
                headers={"Authorization": f"Bearer {shared_key}", "Accept-Encoding": "gzip"},
                json={**payload, "stream": True},
            )
            assert sse_resp.status_code == 200
            assert "gzip" not in sse_resp.headers.get("content-encoding", "").lower()
            assert sse_resp.headers.get("x-accel-buffering") == "no"
            assert "data: [DONE]" in sse_resp.text

            # 6. Pre-first-token automatic failover: kill the hot replica's socket -> transparently succeeds on other!
            hot_host = "http://10.0.0.10:8001" if first_replica == rep_a.replica_id else "http://10.0.0.11:8001"
            other_replica = rep_b.replica_id if first_replica == rep_a.replica_id else rep_a.replica_id
            fail_hosts.add(hot_host)
            failover_resp = await client.post(
                "/inference/v1/chat/completions",
                headers={"Authorization": f"Bearer {shared_key}"},
                json=payload,
            )
            assert failover_resp.status_code == 200
            assert failover_resp.headers["x-eyvan-replica-id"] == other_replica
            fail_hosts.clear()

            # 7. Anthropic /inference/v1/messages endpoint with x-api-key header!
            anth_resp = await client.post(
                "/inference/v1/messages",
                headers={"x-api-key": shared_key, "anthropic-version": "2023-06-01"},
                json={
                    "model": "qwen-27b",
                    "max_tokens": 64,
                    "system": long_system,
                    "messages": [{"role": "user", "content": "Hello Claude-compatible API!"}],
                },
            )
            assert anth_resp.status_code == 200
            assert anth_resp.json()["type"] == "message"
            assert calls[-1][1] == "/v1/messages"
            assert calls[-1][2]["x-api-key"] == shared_key
            assert calls[-1][2]["anthropic-version"] == "2023-06-01"

            # 8. Worker interruption callback + management reveal/rotate/drain/delete.
            inter_resp = await client.post(
                f"/api/v1/inference/replicas/{rep_a.replica_id}/interruption",
                headers={"X-Eyvan-Workload-Token": wl_token},
                json={"kind": "spot_preemption", "source": "worker_metadata", "notice_window_s": 30},
            )
            assert inter_resp.status_code == 200
            assert inter_resp.json()["interruption_notice"]["kind"] == "spot_preemption"

            reveal = await client.post(
                f"/api/v1/inference/deployments/{dep_id}/api-key/reveal",
                headers=_dashboard_headers(app),
            )
            assert reveal.status_code == 200
            assert reveal.json()["api_key"] == shared_key

            rotated = await client.post(
                f"/api/v1/inference/deployments/{dep_id}/api-key/rotate",
                headers=_dashboard_headers(app),
                json={},
            )
            assert rotated.status_code == 200
            new_key = rotated.json()["api_key"]
            assert new_key != shared_key

            # Old key is now rejected; new key works.
            old_try = await client.get("/inference/v1/models", headers={"Authorization": f"Bearer {shared_key}"})
            assert old_try.status_code == 401
            new_try = await client.get("/inference/v1/models", headers={"Authorization": f"Bearer {new_key}"})
            assert new_try.status_code == 200

            detail = await client.get(f"/api/v1/inference/deployments/{dep_id}", headers=_dev_headers())
            assert detail.status_code == 200
            assert detail.json()["summary"]["ready_replicas"] == 2

            del_resp = await client.delete(f"/api/v1/inference/deployments/{dep_id}", headers=_dashboard_headers(app))
            assert del_resp.status_code == 204

        await app.state.inference_router.close()

    asyncio.run(_run())


def test_scale_from_zero_request_wakes_and_waits_for_ready_replica(tmp_path: Path) -> None:
    async def _run() -> None:
        calls: list[tuple[str, str, dict[str, str], dict[str, tp.Any]]] = []
        app, _ = await _create_test_app(tmp_path, calls, fail_hosts=set())
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            create_resp = await client.post(
                "/api/v1/inference/deployments",
                headers=_dashboard_headers(app),
                json={
                    "org_id": "org-a",
                    "project_id": "proj-a",
                    "slug": "zero-scale",
                    "name": "Zero Scale",
                    "engine_spec": {"engine": "esurge", "model": "Qwen/Qwen3-8B"},
                    "capacity_policy": {"shape": "v6e-8", "capacity_class": "spot"},
                    "autoscale_policy": {
                        "min_replicas": 0,
                        "target_replicas": 0,
                        "max_replicas": 4,
                        "cold_start_hold_timeout_s": 5,
                    },
                },
            )
            assert create_resp.status_code == 201
            dep_id = create_resp.json()["deployment"]["id"]
            api_key = create_resp.json()["api_key"]
            assert create_resp.json()["deployment"]["state"] == "scaled_to_zero"

            # Simulate controller booting a replica ~50ms after wake triggers!
            async def _simulate_boot() -> None:
                service = app.state.service
                for _ in range(50):
                    await asyncio.sleep(0.02)
                    snap = await service.get_inference_routing_snapshot(dep_id)
                    if snap is not None and snap.deployment.desired_replicas >= 1:
                        rep = await service.spawn_inference_replica(dep_id)
                        assert rep is not None
                        await _start_child(service, rep.replica_id)
                        await service.apply_inference_replica_update(
                            rep.replica_id,
                            state=InferenceReplicaState.READY,
                            endpoint_url="http://10.0.0.55:8001",
                        )
                        return

            boot_task = asyncio.create_task(_simulate_boot())
            resp = await client.post(
                "/inference/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": "Qwen/Qwen3-8B", "messages": [{"role": "user", "content": "wake up!"}]},
            )
            await boot_task
            assert resp.status_code == 200, resp.text
            assert "10.0.0.55:8001" in resp.json()["choices"][0]["message"]["content"]

        await app.state.inference_router.close()

    asyncio.run(_run())
