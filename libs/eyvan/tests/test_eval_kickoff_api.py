# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for Standalone Inference + Eval Kickoff API and Live Eval Metrics."""

from __future__ import annotations

import asyncio
import base64
import re
import time
import typing as tp
from pathlib import Path

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

import eyvan.track as track
from eyvan.config import EyvanSettings
from eyvan.records import (
    CapacityClass,
    CapacityPoolRecord,
    PolicyRecord,
    Principal,
    ResourceVector,
    Role,
    RoleGrant,
)
from eyvan.server.api.app import create_app
from eyvan.server.persistence.memory import InMemoryRepository
from eyvan.server.service.collaboration import CollaborationStore
from eyvan.server.service.control_plane import ControlPlaneService
from eyvan.track._store import LocalTrackingStore
from eyvan.track.tracker import TrackingIndex, create_tracker_app

ORG = "acme"
PROJECT = "research"
OTHER_PROJECT = "other"
SHA_MAIN = "a" * 40


class _TestVerifier:
    _PRINCIPALS: tp.ClassVar[dict[str, Principal]] = {
        "alice": Principal(
            subject="alice",
            grants=(RoleGrant(role=Role.PROJECT_OPERATOR, org_id=ORG, project_id=PROJECT),),
        ),
        "bob": Principal(
            subject="bob",
            grants=(RoleGrant(role=Role.PROJECT_OPERATOR, org_id=ORG, project_id=PROJECT),),
        ),
        "carol": Principal(
            subject="carol",
            grants=(RoleGrant(role=Role.PROJECT_VIEWER, org_id=ORG, project_id=PROJECT),),
        ),
        "outsider": Principal(
            subject="outsider",
            grants=(RoleGrant(role=Role.PROJECT_OPERATOR, org_id=ORG, project_id=OTHER_PROJECT),),
        ),
        "fleet_admin": Principal(
            subject="fleet_admin",
            grants=(RoleGrant(role=Role.FLEET_ADMIN),),
        ),
    }

    async def verify(self, token: str) -> Principal:
        if token not in self._PRINCIPALS:
            raise ValueError("unknown token")
        return self._PRINCIPALS[token]


def _auth(user: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {user}"}


def _serve_config() -> dict[str, tp.Any]:
    return {
        "model": {"name_or_path": "Qwen/Qwen3-32B"},
        "loader": {"dtype": "bfloat16", "param_dtype": "bfloat16"},
        "sharding": {
            "axis_dims": [1, 1, 1, 1, 8, 1],
            "axis_names": ["pp", "dp", "fsdp", "ep", "tp", "sp"],
            "auto_shard_model": True,
        },
        "esurge": {
            "runtime": {"max_model_len": 131072, "max_num_seqs": 32},
            "parsing": {"tool_parser": "qwen3_coder", "reasoning_parser": "qwen3"},
        },
        "actions": [{"serve": {"host": "0.0.0.0", "port": 11556}}],
    }


def _extract_yaml_from_command(command: str) -> dict[str, tp.Any]:
    pattern = r"base64 -d <<'EOF' > easydel-workflow\.yaml\n(.*?)\nEOF"
    match = re.search(pattern, command, flags=re.DOTALL)
    assert match is not None, f"expected base64 YAML in command:\n{command}"
    decoded = base64.b64decode(match.group(1)).decode("utf-8")
    loaded = yaml.safe_load(decoded)
    assert isinstance(loaded, dict)
    return loaded


def _build_env(
    tmp_path: Path,
    *,
    ref_resolver: tp.Any = None,
    tracker_store: LocalTrackingStore | None = None,
    allowed_secrets: tuple[str, ...] = ("file:///run/secrets/acme-research",),
) -> tuple[TestClient, ControlPlaneService, TrackingIndex | None]:
    repo = InMemoryRepository()
    service = ControlPlaneService(repo, ref_resolver=ref_resolver)
    admin = _TestVerifier._PRINCIPALS["fleet_admin"]

    async def _seed() -> None:
        await repo.open()
        pool = CapacityPoolRecord(
            id="pool_main_v5p16",
            fleet_name="main",
            node_type="v5p-16",
            provider="gcp",
            provider_project="test-gcp",
            region="us-central1",
            zone="us-central1-a",
            accelerator_type="v5p-16",
            capacity_class=CapacityClass.ON_DEMAND,
            executor="eyvan-native",
            agent_endpoint="http://127.0.0.1:9100",
            capacity=ResourceVector(cpu=112, memory_gib=192, tpu=8),
            allocatable=ResourceVector(cpu=112, memory_gib=192, tpu=8),
            max_cells=4,
            unit_prices={"tpu": 2.0},
            enabled=True,
        )
        async with repo.transaction() as tx:
            await tx.put_capacity_pool(pool)
        await service.put_policy(
            admin,
            PolicyRecord(
                org_id=ORG,
                project_id=PROJECT,
                allowed_secret_references=allowed_secrets,
                updated_by="fleet_admin",
            ),
            idempotency_key="seed-eval-policy",
        )

    asyncio.run(_seed())

    settings_kwargs: dict[str, tp.Any] = {
        "controller_enabled": False,
        "artifact_store_uri": str(tmp_path / "artifacts"),
        "artifact_token_key": "k" * 32,
    }
    if tracker_store is not None:
        settings_kwargs["tracker_url"] = "https://tracker.test"
        settings_kwargs["tracker_token"] = "tracker-secret"

    collab = CollaborationStore(tmp_path / "collab.sqlite3")
    app = create_app(
        settings=EyvanSettings(**settings_kwargs),
        repository=repo,
        service=service,
        verifier=_TestVerifier(),
        collaboration_store=collab,
    )
    index: TrackingIndex | None = None
    if tracker_store is not None:
        index = TrackingIndex(tmp_path / "tracker.sqlite3")
        index.scan(tracker_store)
        tracker_app = create_tracker_app(tracker_store, index, token="tracker-secret", scan_interval_s=3600.0)
        app.state.tracking_transport = httpx.ASGITransport(app=tracker_app)
    return TestClient(app), service, index


def _create_serve_workflow(
    client: TestClient,
    *,
    user: str = "alice",
    visibility: str = "team",
    name: str = "qwen3-32b-esurge",
    secret_mounts: dict[str, str] | None = None,
) -> dict[str, tp.Any]:
    resp = client.post(
        "/api/v1/workflows",
        headers=_auth(user),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": name,
            "mode": "serve",
            "visibility": visibility,
            "elarge_config": _serve_config(),
            "runtime": {"install_mode": "easydel_setup", "repo": "erfanzar/EasyDeL", "ref": "main"},
            "hardware": {"fleet": "main", "shape": "v5p-16", "pods": 1},
            "environment": {"EASYDEL_LOG": "info"},
            "secret_mounts": secret_mounts or {"HF_TOKEN": "file:///run/secrets/acme-research/hf"},
        },
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_catalog_endpoint_exposes_29_benchmarks(tmp_path: Path) -> None:
    client, _, _ = _build_env(tmp_path)
    resp = client.get("/api/v1/easydel/catalog", headers=_auth("alice"))
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["benchmarks"]) == 29
    assert set(body["benchmarks_by_category"]) == {"math", "science", "coding", "agentic", "lm_eval"}
    assert "ETag" in resp.headers


def test_eval_kickoff_from_saved_inference_workflow_and_idempotency(tmp_path: Path) -> None:
    def _resolver(repo: str, ref: str) -> str:
        assert "EasyDeL" in repo
        return SHA_MAIN

    client, _, _ = _build_env(tmp_path, ref_resolver=_resolver)
    created = _create_serve_workflow(client, user="alice", visibility="team")
    inf_wf_id = created["workflow"]["id"]

    # Bob launches evals from Alice's team inference workflow -> owner must be Bob!
    payload = {
        "org_id": ORG,
        "project_id": PROJECT,
        "inference_workflow_id": inf_wf_id,
        "benchmarks": ["aime25", "lcb_v6", "gpqa_diamond"],
        "eval_options": {
            "max_tokens": 262144,
            "reasoning_effort": "xhigh",
            "k": 8,
            "concurrency": 32,
        },
        "run_group": "frontier-262k",
        "run_tags": ["release", "262k"],
    }
    resp = client.post(
        "/api/v1/workflows/eval-kickoff",
        headers={**_auth("bob"), "Idempotency-Key": "eval-idem-1"},
        json=payload,
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["workflow"] is None
    assert body["launch"] is None
    assert body["benchmarks"] == ["aime25", "lcb_v6", "gpqa_diamond"]

    workload = body["workload"]
    assert workload["created_by"] == "bob"
    meta = workload["spec"]["metadata"]
    assert meta["eyvan.eval_kickoff"] == "true"
    assert meta["eyvan.inference_workflow_id"] == inf_wf_id
    assert meta["eyvan.eval_benchmarks"] == "aime25,lcb_v6,gpqa_diamond"
    assert workload["spec"]["secret_mounts"] == {"HF_TOKEN": "file:///run/secrets/acme-research/hf"}

    # Verify rendered YAML inherits serving sections & attributes eyvan_track_owner to launcher (bob)
    rendered_yaml = _extract_yaml_from_command(workload["spec"]["execution"]["command"])
    assert rendered_yaml["model"]["name_or_path"] == "Qwen/Qwen3-32B"
    assert rendered_yaml["esurge"]["runtime"]["max_model_len"] == 131072
    assert rendered_yaml["esurge"]["parsing"]["tool_parser"] == "qwen3_coder"
    assert rendered_yaml["sharding"]["axis_dims"] == [1, 1, 1, 1, 8, 1]
    eval_act = rendered_yaml["actions"][0]["eval"]
    assert eval_act["tasks"] == ["aime25", "lcb_v6", "gpqa_diamond"]
    assert eval_act["use_eyvan_track"] is True
    assert eval_act["eyvan_track_owner"] == "bob"
    assert eval_act["max_tokens"] == 262144
    assert eval_act["reasoning_effort"] == "xhigh"
    assert eval_act["k"] == 8

    # Audit event recorded and visible through the scoped events endpoint
    audit_resp = client.get(
        "/api/v1/events",
        headers=_auth("alice"),
        params={"org_id": ORG, "project_id": PROJECT},
    )
    assert audit_resp.status_code == 200
    assert any(
        evt["action"] == "evaluation.launched" and evt["entity_id"] == workload["id"] for evt in audit_resp.json()
    )

    # Idempotent replay returns 200 with Idempotent-Replay header and same workload ID
    replay = client.post(
        "/api/v1/workflows/eval-kickoff",
        headers={**_auth("bob"), "Idempotency-Key": "eval-idem-1"},
        json=payload,
    )
    assert replay.status_code == 200
    assert replay.headers.get("Idempotent-Replay") == "true"
    assert replay.json()["workload"]["id"] == workload["id"]

    # Conflicting Idempotency-Key returns 409
    conflict = client.post(
        "/api/v1/workflows/eval-kickoff",
        headers={**_auth("bob"), "Idempotency-Key": "eval-idem-1"},
        json={**payload, "benchmarks": ["aime24"]},
    )
    assert conflict.status_code == 409


def test_eval_kickoff_live_endpoint_save_as_workflow_and_security(tmp_path: Path) -> None:
    client, _, _ = _build_env(tmp_path)

    # 1. Valid live endpoint kickoff with secret URI + save_as_workflow=True + Harbor agent options
    resp = client.post(
        "/api/v1/workflows/eval-kickoff",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": "deepswe-live-eval",
            "live_endpoint": {
                "openai_url": "http://10.0.0.15:11556/v1",
                "anthropic_url": "http://10.0.0.15:11556",
                "served_model": "Qwen/Qwen3-32B",
                "api_key_secret_mount": "file:///run/secrets/acme-research/esurge-key",
            },
            "benchmarks": ["deep_swe_1_1", "terminal_bench_2_1"],
            "eval_options": {"agent": "claude-code", "claude_max_output_tokens": 64000, "concurrency": 8},
            "fleet": "main",
            "shape": "v5p-16",
            "runtime": {"install_mode": "preinstalled"},
            "save_as_workflow": True,
            "visibility": "team",
        },
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["workflow"] is not None
    assert body["workflow"]["mode"] == "eval"
    assert body["launch"] is not None
    wl = body["workload"]
    assert wl["spec"]["secret_mounts"] == {"EVAL_API_KEY": "file:///run/secrets/acme-research/esurge-key"}
    assert wl["spec"]["metadata"]["eyvan.workflow_id"] == body["workflow"]["id"]

    rendered_yaml = _extract_yaml_from_command(wl["spec"]["execution"]["command"])
    eval_act = rendered_yaml["actions"][0]["eval"]
    assert eval_act["openai_url"] == "http://10.0.0.15:11556/v1"
    assert eval_act["anthropic_url"] == "http://10.0.0.15:11556"
    assert eval_act["served_model"] == "Qwen/Qwen3-32B"
    assert eval_act["api_key"] == "${EVAL_API_KEY}"
    assert eval_act["agent"] == "claude-code"
    assert eval_act["claude_max_output_tokens"] == 64000

    # Saved workflow is readable via workflows API
    wf_get = client.get(
        f"/api/v1/workflows/{body['workflow']['id']}",
        headers=_auth("bob"),
        params={"org_id": ORG, "project_id": PROJECT},
    )
    assert wf_get.status_code == 200
    assert wf_get.json()["workflow"]["mode"] == "eval"

    # 2. Reject plaintext API key literal
    bad_key = client.post(
        "/api/v1/workflows/eval-kickoff",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "live_endpoint": {
                "openai_url": "http://10.0.0.15:11556/v1",
                "served_model": "Qwen/Qwen3-32B",
                "api_key_secret_mount": "sk-plaintext-secret-12345",
            },
            "benchmarks": ["aime25"],
            "fleet": "main",
            "shape": "v5p-16",
            "runtime": {"install_mode": "preinstalled"},
        },
    )
    assert bad_key.status_code == 400

    # 3. Reject unauthorized secret URI via PolicyRecord.allowed_secret_references (403)
    denied_secret = client.post(
        "/api/v1/workflows/eval-kickoff",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "live_endpoint": {
                "openai_url": "http://10.0.0.15:11556/v1",
                "served_model": "Qwen/Qwen3-32B",
                "api_key_secret_mount": "file:///run/secrets/forbidden-org/key",
            },
            "benchmarks": ["aime25"],
            "fleet": "main",
            "shape": "v5p-16",
            "runtime": {"install_mode": "preinstalled"},
        },
    )
    assert denied_secret.status_code == 403

    # 4. Reject embedded credentials in openai_url
    bad_url = client.post(
        "/api/v1/workflows/eval-kickoff",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "live_endpoint": {
                "openai_url": "http://admin:hunter2@10.0.0.15:11556/v1",
                "served_model": "Qwen/Qwen3-32B",
            },
            "benchmarks": ["aime25"],
            "fleet": "main",
            "shape": "v5p-16",
            "runtime": {"install_mode": "preinstalled"},
        },
    )
    assert bad_url.status_code == 400

    # 5. Fail loudly when easydel_setup cannot resolve Git ref
    def _failing_resolver(_repo: str, _ref: str) -> str:
        raise ValueError("network unavailable")

    client_fail, _, _ = _build_env(tmp_path / "fail_ref", ref_resolver=_failing_resolver)
    unresolved = client_fail.post(
        "/api/v1/workflows/eval-kickoff",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "live_endpoint": {
                "openai_url": "http://10.0.0.15:11556/v1",
                "served_model": "Qwen/Qwen3-32B",
            },
            "benchmarks": ["aime25"],
            "fleet": "main",
            "shape": "v5p-16",
            "runtime": {"install_mode": "easydel_setup", "repo": "erfanzar/EasyDeL", "ref": "main"},
        },
    )
    assert unresolved.status_code == 400
    assert "network unavailable" in unresolved.text


def test_eval_kickoff_rbac_and_private_workflow_isolation(tmp_path: Path) -> None:
    client, _, _ = _build_env(tmp_path, ref_resolver=lambda _r, _ref: SHA_MAIN)
    private_wf = _create_serve_workflow(client, user="alice", visibility="private", name="alice-private-serve")
    private_id = private_wf["workflow"]["id"]

    # Viewer carol lacks SUBMIT -> 403
    viewer_resp = client.post(
        "/api/v1/workflows/eval-kickoff",
        headers=_auth("carol"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "live_endpoint": {"openai_url": "http://10.0.0.1:11556/v1", "served_model": "Qwen/Qwen3-8B"},
            "benchmarks": ["aime25"],
            "fleet": "main",
            "shape": "v5p-16",
            "runtime": {"install_mode": "preinstalled"},
        },
    )
    assert viewer_resp.status_code == 403

    # Bob cannot see Alice's private serve workflow -> 404
    bob_private = client.post(
        "/api/v1/workflows/eval-kickoff",
        headers=_auth("bob"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "inference_workflow_id": private_id,
            "benchmarks": ["aime25"],
        },
    )
    assert bob_private.status_code == 404

    # Outsider cannot list evaluations in acme/research -> 403
    outsider_list = client.get(
        "/api/v1/evaluations",
        headers=_auth("outsider"),
        params={"org_id": ORG, "project_id": PROJECT},
    )
    assert outsider_list.status_code == 403


def test_list_evaluations_enriches_live_tracker_metrics_and_redacts_private_inf_name(tmp_path: Path) -> None:
    tracker_root_store = LocalTrackingStore(tmp_path / "tracker_store")
    tracker_run_store = LocalTrackingStore(tmp_path / "tracker_store" / ORG / PROJECT)
    client, _, index = _build_env(
        tmp_path,
        ref_resolver=lambda _r, _ref: SHA_MAIN,
        tracker_store=tracker_root_store,
    )
    assert index is not None

    # Alice creates a private serve workflow and kicks off an eval run
    priv_wf = _create_serve_workflow(client, user="alice", visibility="private", name="secret-frontier-serve")
    inf_wf_id = priv_wf["workflow"]["id"]

    kickoff = client.post(
        "/api/v1/workflows/eval-kickoff",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": "frontier-live-check",
            "inference_workflow_id": inf_wf_id,
            "benchmarks": ["aime25", "deep_swe_1_1"],
        },
    )
    assert kickoff.status_code == 201, kickoff.text
    wl_id = kickoff.json()["workload"]["id"]

    # Simulate live EvalTracker streaming per-benchmark metrics into eyvan-tracker
    now = time.time() - 5.0
    run = track.start(
        "frontier-live-check",
        run_id=wl_id,
        owner="alice",
        visibility="team",
        store=tracker_run_store,
        environment={"EYVAN_WORKLOAD_ID": wl_id},
        flush_interval_s=3600.0,
        spill_dir=tmp_path / "spill",
        clock=lambda: now,
    )
    run.log(
        {
            "eval/aime25/completed": 24,
            "eval/aime25/total": 30,
            "eval/aime25/avg_at_k": 0.833,
            "eval/aime25/maj_at_k": 0.867,
            "eval/aime25/pass_at_k": 0.933,
            "eval/aime25/pass_given_stop": 0.85,
            "eval/aime25/trunc_pct": 2.5,
            "eval/aime25/agg_tok_per_s": 1420.5,
            "eval/aime25/elapsed_s": 185.0,
            "eval/deep_swe_1_1/completed": 40,
            "eval/deep_swe_1_1/total": 113,
            "eval/deep_swe_1_1/pass_rate": 0.525,
            "eval/deep_swe_1_1/elapsed_s": 612.0,
        },
        step=24,
    )
    run.finish()
    index.scan(tracker_root_store)

    # Alice sees full live metrics + her private inference workflow name
    alice_resp = client.get(
        "/api/v1/evaluations",
        headers=_auth("alice"),
        params={"org_id": ORG, "project_id": PROJECT},
    )
    assert alice_resp.status_code == 200, alice_resp.text
    payload = alice_resp.json()
    assert payload["total"] == 1
    item = payload["items"][0]
    assert item["workload_id"] == wl_id
    assert item["name"] == "frontier-live-check"
    assert item["submitted_by"] == "alice"
    assert item["fleet"] == "main"
    assert item["shape"] == "v5p-16"
    assert item["pods"] == 1
    assert item["inference_workflow_id"] == inf_wf_id
    assert item["inference_workflow_name"] == "secret-frontier-serve"
    assert item["model"] == "Qwen/Qwen3-32B"
    assert item["benchmarks"] == ["aime25", "deep_swe_1_1"]
    assert item["tracker_run_id"] == wl_id
    assert item["tracker_run_status"] == "finished"

    aime = item["live_metrics"]["aime25"]
    assert aime["completed"] == 24
    assert aime["total"] == 30
    assert aime["score"] == pytest.approx(0.833)
    assert aime["avg_at_k"] == pytest.approx(0.833)
    assert aime["maj_at_k"] == pytest.approx(0.867)
    assert aime["pass_at_k"] == pytest.approx(0.933)
    assert aime["pass_given_stop"] == pytest.approx(0.85)
    assert aime["trunc_pct"] == pytest.approx(2.5)
    assert aime["tok_per_s"] == pytest.approx(1420.5)
    assert aime["elapsed_s"] == pytest.approx(185.0)

    deepswe = item["live_metrics"]["deep_swe_1_1"]
    assert deepswe["completed"] == 40
    assert deepswe["total"] == 113
    assert deepswe["score"] == pytest.approx(0.525)
    assert deepswe["pass_rate"] == pytest.approx(0.525)
    assert "eval/aime25/avg_at_k" in item["raw_metrics"]

    # Carol (viewer) sees the evaluation run & team tracker metrics, but private inference_workflow_name is redacted
    carol_resp = client.get(
        "/api/v1/evaluations",
        headers=_auth("carol"),
        params={"org_id": ORG, "project_id": PROJECT},
    )
    assert carol_resp.status_code == 200
    carol_item = carol_resp.json()["items"][0]
    assert carol_item["inference_workflow_name"] is None
    assert carol_item["model"] is None
    assert carol_item["live_metrics"]["aime25"]["score"] == pytest.approx(0.833)
