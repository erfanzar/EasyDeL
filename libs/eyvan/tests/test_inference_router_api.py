# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""End-to-end ASGI tests for Eyvan managed inference API, prefix router, SSE streaming, and failover."""

from __future__ import annotations

import asyncio
import json
import typing as tp
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from eyvan.config import EyvanSettings
from eyvan.records import (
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
from eyvan.server.api.inference_proxy import InferenceRouterRuntime
from eyvan.server.persistence.memory import InMemoryRepository

pytestmark = pytest.mark.fast


class _TestVerifier:
    _PRINCIPALS: tp.ClassVar[dict[str, Principal]] = {
        "alice": Principal(subject="alice", grants=(RoleGrant(role=Role.FLEET_ADMIN),)),
    }

    async def verify(self, token: str) -> Principal:
        if token not in self._PRINCIPALS:
            raise ValueError("unknown token")
        return self._PRINCIPALS[token]


def _dev_headers(subject: str = "alice") -> dict[str, str]:
    return {"Authorization": f"Bearer {subject}"}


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
                headers=_dev_headers(),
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
                headers=_dev_headers(),
            )
            assert reveal.status_code == 200
            assert reveal.json()["api_key"] == shared_key

            rotated = await client.post(
                f"/api/v1/inference/deployments/{dep_id}/api-key/rotate",
                headers=_dev_headers(),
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

            del_resp = await client.delete(f"/api/v1/inference/deployments/{dep_id}", headers=_dev_headers())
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
                headers=_dev_headers(),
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
