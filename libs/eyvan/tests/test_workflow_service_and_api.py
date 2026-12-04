# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Comprehensive Phase 3 tests for EasyDeL workflows service mixin and FastAPI routes."""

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
from eyvan.assistant_knowledge import catalog_sha256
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
from eyvan.server.service.errors import InputError
from eyvan.track._store import LocalTrackingStore
from eyvan.track.tracker import TrackingIndex, create_tracker_app

ORG = "acme"
PROJECT = "research"
OTHER_PROJECT = "other"

SHA_MAIN = "1" * 40
SHA_V2 = "2" * 40
SHA_PKG = "3" * 40
SHA_PKG_V2 = "4" * 40
SHA_FEATURE = "5" * 40


class _MultiUserVerifier:
    """Resolve static test tokens into distinct principals across roles and tenants."""

    _PRINCIPALS: tp.ClassVar[dict[str, Principal]] = {
        "alice": Principal(
            subject="alice",
            grants=(RoleGrant(role=Role.PROJECT_OPERATOR, org_id=ORG, project_id=PROJECT),),
        ),
        "bob": Principal(
            subject="bob",
            grants=(
                RoleGrant(role=Role.PROJECT_OPERATOR, org_id=ORG, project_id=PROJECT),
                RoleGrant(role=Role.PROJECT_OPERATOR, org_id=ORG, project_id=OTHER_PROJECT),
            ),
        ),
        "carol": Principal(
            subject="carol",
            grants=(RoleGrant(role=Role.PROJECT_VIEWER, org_id=ORG, project_id=PROJECT),),
        ),
        "submitter": Principal(
            subject="submitter",
            grants=(RoleGrant(role=Role.PROJECT_SUBMITTER, org_id=ORG, project_id=PROJECT),),
        ),
        "proj_admin": Principal(
            subject="proj_admin",
            grants=(RoleGrant(role=Role.PROJECT_ADMIN, org_id=ORG, project_id=PROJECT),),
        ),
        "fleet_admin": Principal(
            subject="fleet_admin",
            grants=(RoleGrant(role=Role.FLEET_ADMIN),),
        ),
        "outsider": Principal(
            subject="outsider",
            grants=(RoleGrant(role=Role.PROJECT_OPERATOR, org_id=ORG, project_id=OTHER_PROJECT),),
        ),
        "other_org": Principal(
            subject="other_org",
            grants=(RoleGrant(role=Role.ORG_ADMIN, org_id="other_org"),),
        ),
        "grantless": Principal(subject="grantless", grants=()),
    }

    async def verify(self, token: str) -> Principal:
        if token not in self._PRINCIPALS:
            raise ValueError("unknown token")
        return self._PRINCIPALS[token]


def _auth(user: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {user}"}


def _sft_config(*, lr: float = 2e-5, model: str = "Qwen/Qwen3-8B") -> dict[str, tp.Any]:
    return {
        "model": {"name_or_path": model},
        "loader": {"dtype": "bfloat16", "param_dtype": "bfloat16"},
        "sharding": {
            "axis_dims": [1, 1, -1, 1, 1, 1],
            "axis_names": ["pp", "dp", "fsdp", "ep", "tp", "sp"],
            "auto_shard_model": True,
        },
        "mixture": {
            "informs": [
                {
                    "type": "huggingface",
                    "data_files": "trl-lib/Capybara",
                    "split": "train",
                }
            ]
        },
        "trainer": {
            "trainer_type": "sft",
            "learning_rate": lr,
            "total_batch_size": 16,
            "max_length": 2048,
            "num_train_epochs": 1,
            "save_directory": "gs://demo-bucket/ckpts",
        },
        "actions": ["validate", "train"],
    }


def _extensions_runtime(*, pin_ref: bool = True, ns_steps: int = 5, auth_mount: str | None = None) -> dict[str, tp.Any]:
    return {
        "install_mode": "easydel_setup",
        "repo": "erfanzar/EasyDeL",
        "ref": "main",
        "pin_ref": pin_ref,
        "accelerator": "tpu",
        "torch_cpu": True,
        "extra_packages": [
            {
                "id": "pkg_muon",
                "kind": "git",
                "label": "my-muon-opt",
                "repo": "alice/muon-opt",
                "ref": "main",
                "no_deps": True,
                "auth_secret_mount": auth_mount,
            }
        ],
        "python_imports": ["muon_opt.register"],
        "python_hooks": [
            {
                "id": "hook_reward",
                "label": "Strict Math Reward",
                "target": "reward_func",
                "entrypoint": "muon_opt.rewards:make_math_reward",
                "invoke_mode": "factory",
                "inputs": {"ns_steps": ns_steps, "strict": True},
                "input_schema": [
                    {"name": "ns_steps", "value_type": "int", "default": 5, "required": True},
                    {"name": "strict", "value_type": "bool", "default": True},
                ],
                "source_package_id": "pkg_muon",
                "enabled": True,
            }
        ],
    }


def _serve_config() -> dict[str, tp.Any]:
    return {
        "model": {"name_or_path": "Qwen/Qwen3-8B"},
        "loader": {"dtype": "bfloat16", "param_dtype": "bfloat16"},
        "sharding": {
            "axis_dims": [1, 1, 1, 1, -1, 1],
            "axis_names": ["pp", "dp", "fsdp", "ep", "tp", "sp"],
        },
        "esurge": {
            "runtime": {"max_model_len": 4096, "max_num_seqs": 32},
            "parsing": {"tool_parser": "hermes", "reasoning_parser": "qwen3"},
        },
        "actions": [{"serve": {"host": "0.0.0.0", "port": 8000}}],
    }


def _extract_base64_file(command: str, filename: str) -> str:
    pattern = rf"base64 -d <<'EOF' > {re.escape(filename)}\n(.*?)\nEOF"
    match = re.search(pattern, command, flags=re.DOTALL)
    assert match is not None, f"expected base64 write for {filename!r} in command:\n{command}"
    return base64.b64decode(match.group(1)).decode("utf-8")


def _build_env(
    tmp_path: Path,
    *,
    ref_resolver: tp.Any = None,
    dns_resolver: tp.Any = None,
    tracker_store: LocalTrackingStore | None = None,
    with_pool: bool = True,
    allowed_secrets: tuple[str, ...] = ("file:///run/secrets/acme-research",),
    other_allowed_secrets: tuple[str, ...] = ("file:///run/secrets/acme-other",),
) -> tuple[TestClient, ControlPlaneService, tp.Any]:
    repo = InMemoryRepository()
    service = ControlPlaneService(
        repo,
        ref_resolver=ref_resolver,
        dns_resolver=dns_resolver,
    )
    admin = _MultiUserVerifier._PRINCIPALS["fleet_admin"]

    async def _seed() -> None:
        await repo.open()
        if with_pool:
            pool = CapacityPoolRecord(
                id="pool_main_v5litepod16",
                fleet_name="main",
                node_type="v5litepod-16",
                provider="gcp",
                provider_project="test-gcp-project",
                region="us-central1",
                zone="us-central1-a",
                accelerator_type="v5litepod-16",
                capacity_class=CapacityClass.ON_DEMAND,
                executor="eyvan-native",
                agent_endpoint="http://127.0.0.1:9100",
                capacity=ResourceVector(cpu=112, memory_gib=192, tpu=16),
                allocatable=ResourceVector(cpu=112, memory_gib=192, tpu=16),
                max_cells=4,
                unit_prices={"tpu": 1.2},
                enabled=True,
            )
            async with repo.transaction() as tx:
                await tx.put_capacity_pool(pool)
        if allowed_secrets:
            await service.put_policy(
                admin,
                PolicyRecord(
                    org_id=ORG,
                    project_id=PROJECT,
                    allowed_secret_references=allowed_secrets,
                    updated_by="fleet_admin",
                ),
                idempotency_key="seed-policy-main",
            )
        if other_allowed_secrets:
            await service.put_policy(
                admin,
                PolicyRecord(
                    org_id=ORG,
                    project_id=OTHER_PROJECT,
                    allowed_secret_references=other_allowed_secrets,
                    updated_by="fleet_admin",
                ),
                idempotency_key="seed-policy-other",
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

    collab_store = CollaborationStore(tmp_path / "collaboration.sqlite3")
    app = create_app(
        settings=EyvanSettings(**settings_kwargs),
        repository=repo,
        service=service,
        verifier=_MultiUserVerifier(),
        collaboration_store=collab_store,
    )
    if tracker_store is not None:
        index = TrackingIndex(tmp_path / "tracker-index.sqlite3")
        index.scan(tracker_store)
        tracker_app = create_tracker_app(tracker_store, index, token="tracker-secret", scan_interval_s=3600.0)
        app.state.tracking_transport = httpx.ASGITransport(app=tracker_app)
    return TestClient(app), service, app


# --------------------------------------------------------------------------- 1. Static catalog, validate & render


def test_catalog_trainer_validate_and_render_endpoints(tmp_path: Path) -> None:
    client, _svc, _app = _build_env(tmp_path)

    # Grantless user is rejected across catalog & trainer endpoints.
    assert client.get("/api/v1/easydel/catalog", headers=_auth("grantless")).status_code == 403
    assert client.get("/api/v1/easydel/trainers/sft", headers=_auth("grantless")).status_code == 403

    # Catalog returns ETag and honors If-None-Match 304.
    expected_etag = f'"{catalog_sha256()}"'
    cat_resp = client.get("/api/v1/easydel/catalog", headers=_auth("carol"))
    assert cat_resp.status_code == 200
    assert cat_resp.headers["ETag"] == expected_etag
    cat = cat_resp.json()
    assert cat["catalog_sha256"] == catalog_sha256()
    assert {"sft", "preference", "online_rl", "agent_flow", "distillation", "reward", "eval", "serve"} <= set(
        cat["modes"]
    )

    not_mod = client.get(
        "/api/v1/easydel/catalog",
        headers={**_auth("carol"), "If-None-Match": expected_etag},
    )
    assert not_mod.status_code == 304
    assert not_mod.headers["ETag"] == expected_etag

    # Trainer schema lookup + alias + 404 on unknown.
    tr_resp = client.get("/api/v1/easydel/trainers/DPO", headers=_auth("carol"))
    assert tr_resp.status_code == 200
    assert tr_resp.json()["id"] == "dpo"
    assert len(tr_resp.json()["fields"]) > 20
    assert client.get("/api/v1/easydel/trainers/no_such_trainer", headers=_auth("carol")).status_code == 404

    # Validate: valid SFT config with hardware sizing.
    val_ok = client.post(
        "/api/v1/easydel/validate",
        headers=_auth("carol"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "elarge_config": _sft_config(),
            "hardware": {"fleet": "main", "shape": "v5litepod-16", "pods": 1},
            "secret_mounts": {"HF_TOKEN": "file:///run/secrets/acme-research/hf"},
        },
    )
    assert val_ok.status_code == 200
    val_data = val_ok.json()
    assert val_data["valid"] is True
    assert val_data["errors"] == []
    assert val_data["canonical_yaml"] is not None
    assert val_data["sizing"] is not None

    # Validate: catches secret literals + disallowed policy secret mount + deprecated serve.tool_parser_name.
    bad_cfg = _serve_config()
    bad_cfg["actions"] = [{"serve": {"port": 8000, "tool_parser_name": "hermes"}}]
    val_bad = client.post(
        "/api/v1/easydel/validate",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "elarge_config": bad_cfg,
            "environment": {"HF_TOKEN": "hf_secretliteral123"},
            "secret_mounts": {"WANDB_API_KEY": "file:///run/secrets/forbidden/wandb"},
        },
    )
    assert val_bad.status_code == 200
    bad_data = val_bad.json()
    assert bad_data["valid"] is False
    codes = {err["code"] for err in bad_data["errors"]}
    assert "deprecated_field" in codes
    assert "secret_env_name" in codes
    assert "secret_policy_denied" in codes

    # Outsider cannot validate scoped to another project.
    assert (
        client.post(
            "/api/v1/easydel/validate",
            headers=_auth("outsider"),
            json={"org_id": ORG, "project_id": PROJECT, "elarge_config": _sft_config()},
        ).status_code
        == 403
    )

    # Render: plain workflow produces no launcher_python; extensions workflow emits launcher_python.
    render_plain = client.post(
        "/api/v1/easydel/render",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "elarge_config": _sft_config(),
            "runtime": {"install_mode": "preinstalled"},
        },
    )
    assert render_plain.status_code == 200
    plain_data = render_plain.json()
    assert plain_data["launcher_python"] is None
    assert "python -m easydel.scripts.elarge --config easydel-workflow.yaml" in plain_data["command"]

    render_ext = client.post(
        "/api/v1/easydel/render",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "elarge_config": _sft_config(),
            "runtime": _extensions_runtime(pin_ref=False),
        },
    )
    assert render_ext.status_code == 200
    ext_data = render_ext.json()
    assert ext_data["launcher_python"] is not None
    assert "muon_opt.register" in ext_data["launcher_python"]
    assert "muon_opt.rewards:make_math_reward" in ext_data["launcher_python"]
    assert "run_easydel_workflow.py" in ext_data["command"]
    assert len(ext_data["setup_summary"]["extra_packages"]) == 1


# --------------------------------------------------------------------------- 2. CRUD, revisions, CAS & delete


def test_workflow_crud_revisions_optimistic_concurrency_and_delete(tmp_path: Path) -> None:
    resolved_calls: list[tuple[str, str]] = []

    def resolver(repo_url: str, ref: str) -> str:
        resolved_calls.append((repo_url, ref))
        if "muon-opt" in repo_url:
            return SHA_PKG
        return SHA_MAIN

    client, _svc, _app = _build_env(tmp_path, ref_resolver=resolver)

    raw_yaml = "# keep my comment\n" + yaml.safe_dump(_sft_config(), sort_keys=False)
    create_resp = client.post(
        "/api/v1/workflows",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": "Qwen3 8B SFT",
            "description": "Baseline SFT recipe",
            "tags": ["qwen3", "baseline"],
            "visibility": "team",
            "elarge_yaml": raw_yaml,
            "runtime": _extensions_runtime(pin_ref=True),
            "hardware": {"fleet": "main", "shape": "v5litepod-16", "pods": 1},
            "change_note": "Initial version",
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    wf = created["workflow"]
    rev1 = created["revision"]
    wf_id = wf["id"]

    assert wf["mode"] == "sft"
    assert wf["trainer_type"] == "sft"
    assert wf["model_name"] == "Qwen/Qwen3-8B"
    assert wf["actions"] == ["validate", "train"]
    assert wf["latest_version"] == 1
    assert rev1["version"] == 1
    assert rev1["elarge_yaml_raw"] == raw_yaml
    assert rev1["runtime"]["resolved_commit"] == SHA_MAIN
    assert rev1["runtime"]["extra_packages"][0]["resolved_commit"] == SHA_PKG
    assert len(resolved_calls) == 2

    # Metadata-only PATCH updates WorkflowRecord in place without bumping version.
    meta_patch = client.patch(
        f"/api/v1/workflows/{wf_id}",
        headers=_auth("alice"),
        json={
            "expected_version": 1,
            "name": "Qwen3 8B SFT v1",
            "tags": ["qwen3", "curated"],
        },
    )
    assert meta_patch.status_code == 200
    assert meta_patch.json()["created_new_revision"] is False
    assert meta_patch.json()["workflow"]["latest_version"] == 1
    assert meta_patch.json()["workflow"]["name"] == "Qwen3 8B SFT v1"

    # Runnable PATCH appends v2 atomically and does not re-call ref_resolver when commits are already pinned.
    prev_calls = len(resolved_calls)
    runnable_patch = client.patch(
        f"/api/v1/workflows/{wf_id}",
        headers=_auth("alice"),
        json={
            "expected_version": 1,
            "elarge_config": _sft_config(lr=1e-5),
            "change_note": "Lower learning rate",
        },
    )
    assert runnable_patch.status_code == 200
    p2 = runnable_patch.json()
    assert p2["created_new_revision"] is True
    assert p2["workflow"]["latest_version"] == 2
    assert p2["revision"]["version"] == 2
    assert p2["revision"]["content_sha256"] != rev1["content_sha256"]
    assert len(resolved_calls) == prev_calls

    # Stale expected_version fails with 409 Conflict.
    stale_patch = client.patch(
        f"/api/v1/workflows/{wf_id}",
        headers=_auth("alice"),
        json={"expected_version": 1, "description": "stale edit"},
    )
    assert stale_patch.status_code == 409

    # Revisions list and single revision fetch preserve immutable v1.
    revs_resp = client.get(f"/api/v1/workflows/{wf_id}/revisions", headers=_auth("bob"))
    assert revs_resp.status_code == 200
    revs = revs_resp.json()["revisions"]
    assert [r["version"] for r in revs] == [1, 2]
    assert revs[0]["packages_count"] == 1
    assert revs[0]["hooks_count"] == 1

    rev1_get = client.get(f"/api/v1/workflows/{wf_id}/revisions/1", headers=_auth("bob"))
    assert rev1_get.status_code == 200
    assert rev1_get.json()["revision"]["elarge_config"]["trainer"]["learning_rate"] == 2e-5
    assert client.get(f"/api/v1/workflows/{wf_id}/revisions/99", headers=_auth("bob")).status_code == 404

    # Soft archive hides workflow by default, visible with include_archived=true, restorable via PATCH.
    arch_resp = client.delete(f"/api/v1/workflows/{wf_id}", headers=_auth("alice"))
    assert arch_resp.status_code == 200
    assert arch_resp.json() == {"workflow_id": wf_id, "archived": True, "deleted": False}

    list_active = client.get(f"/api/v1/workflows?org_id={ORG}&project_id={PROJECT}", headers=_auth("alice"))
    assert list_active.json()["total"] == 0
    list_all = client.get(
        f"/api/v1/workflows?org_id={ORG}&project_id={PROJECT}&include_archived=true",
        headers=_auth("alice"),
    )
    assert list_all.json()["total"] == 1

    # Launching an archived workflow is refused with 409.
    assert client.post(f"/api/v1/workflows/{wf_id}/launch", headers=_auth("alice"), json={}).status_code == 409

    # Hard delete succeeds when launch_count == 0.
    hard_resp = client.delete(f"/api/v1/workflows/{wf_id}?hard=true", headers=_auth("alice"))
    assert hard_resp.status_code == 200
    assert hard_resp.json() == {"workflow_id": wf_id, "archived": False, "deleted": True}
    assert client.get(f"/api/v1/workflows/{wf_id}", headers=_auth("alice")).status_code == 404


# --------------------------------------------------------------------------- 3. RBAC, visibility & multi-tenancy


def test_rbac_visibility_multi_tenancy_and_list_filters(tmp_path: Path) -> None:
    client, _svc, _app = _build_env(tmp_path)

    def _create(user: str, name: str, visibility: str, **extra: tp.Any) -> dict[str, tp.Any]:
        resp = client.post(
            "/api/v1/workflows",
            headers=_auth(user),
            json={
                "org_id": ORG,
                "project_id": PROJECT,
                "name": name,
                "visibility": visibility,
                "elarge_config": _sft_config(),
                "runtime": {"install_mode": "preinstalled"},
                **extra,
            },
        )
        assert resp.status_code == 201, resp.text
        return resp.json()["workflow"]

    # Viewer and outsider cannot create workflows in acme/research.
    for denied in ("carol", "outsider", "other_org", "grantless"):
        resp = client.post(
            "/api/v1/workflows",
            headers=_auth(denied),
            json={
                "org_id": ORG,
                "project_id": PROJECT,
                "name": "forbidden",
                "elarge_config": _sft_config(),
                "runtime": {"install_mode": "preinstalled"},
            },
        )
        assert resp.status_code == 403

    wf_priv = _create("alice", "Alice Private", "private", tags=["alpha"])
    # Even if an outsider subject is listed in shared_with, strict project scope still blocks them.
    wf_shared = _create("alice", "Alice Shared", "shared", shared_with=["bob", "outsider"], tags=["beta"])
    wf_team = _create("alice", "Alice Team", "team", tags=["gamma"])
    wf_sub = _create("submitter", "Submitter Own", "private", tags=["sub"])

    # Private visibility: owner + project admin + fleet admin see it; others get 404 (no existence leak).
    for viewer in ("alice", "proj_admin", "fleet_admin"):
        assert client.get(f"/api/v1/workflows/{wf_priv['id']}", headers=_auth(viewer)).status_code == 200
    for hidden in ("bob", "carol", "submitter", "outsider", "other_org", "grantless"):
        assert client.get(f"/api/v1/workflows/{wf_priv['id']}", headers=_auth(hidden)).status_code == 404

    # Shared visibility: alice, bob, admins see it; carol/submitter/outsider get 404.
    for viewer in ("alice", "bob", "proj_admin", "fleet_admin"):
        assert client.get(f"/api/v1/workflows/{wf_shared['id']}", headers=_auth(viewer)).status_code == 200
    for hidden in ("carol", "submitter", "outsider", "other_org"):
        assert client.get(f"/api/v1/workflows/{wf_shared['id']}", headers=_auth(hidden)).status_code == 404

    # Team visibility: alice, bob, carol, admins see it; submitter (no READ!) & outsider get 404.
    for viewer in ("alice", "bob", "carol", "proj_admin", "fleet_admin"):
        assert client.get(f"/api/v1/workflows/{wf_team['id']}", headers=_auth(viewer)).status_code == 200
    for hidden in ("submitter", "outsider", "other_org"):
        assert client.get(f"/api/v1/workflows/{wf_team['id']}", headers=_auth(hidden)).status_code == 404

    # Submitter sees & manages ONLY their own workflow, never teammates' team workflows.
    assert client.get(f"/api/v1/workflows/{wf_sub['id']}", headers=_auth("submitter")).status_code == 200
    sub_list = client.get(f"/api/v1/workflows?org_id={ORG}&project_id={PROJECT}", headers=_auth("submitter")).json()
    assert [item["id"] for item in sub_list["items"]] == [wf_sub["id"]]

    # Cross-project scope query returns 404 even for fleet_admin.
    assert (
        client.get(
            f"/api/v1/workflows/{wf_team['id']}?org_id={ORG}&project_id={OTHER_PROJECT}",
            headers=_auth("fleet_admin"),
        ).status_code
        == 404
    )

    # Non-owner cannot edit/delete visible team workflow (403); hidden private workflow answers 404.
    assert (
        client.patch(f"/api/v1/workflows/{wf_team['id']}", headers=_auth("bob"), json={"name": "hijack"}).status_code
        == 403
    )
    assert client.delete(f"/api/v1/workflows/{wf_team['id']}", headers=_auth("bob")).status_code == 403
    assert (
        client.patch(f"/api/v1/workflows/{wf_priv['id']}", headers=_auth("bob"), json={"name": "hijack"}).status_code
        == 404
    )
    # Viewer cannot fork or launch a visible team workflow (403).
    assert client.post(f"/api/v1/workflows/{wf_team['id']}/fork", headers=_auth("carol"), json={}).status_code == 403
    assert (
        client.post(
            f"/api/v1/workflows/{wf_team['id']}/launch",
            headers=_auth("carol"),
            json={"fleet": "main", "shape": "v5litepod-16"},
        ).status_code
        == 403
    )
    # Project admin CAN manage Alice's workflow.
    assert (
        client.patch(
            f"/api/v1/workflows/{wf_priv['id']}",
            headers=_auth("proj_admin"),
            json={"description": "admin note"},
        ).status_code
        == 200
    )

    # List filters: scope, tag, q, pagination cursor.
    bob_shared = client.get(
        f"/api/v1/workflows?org_id={ORG}&project_id={PROJECT}&scope=shared",
        headers=_auth("bob"),
    ).json()
    assert [item["id"] for item in bob_shared["items"]] == [wf_shared["id"]]
    assert bob_shared["items"][0]["can_manage"] is False

    bob_team = client.get(
        f"/api/v1/workflows?org_id={ORG}&project_id={PROJECT}&scope=team",
        headers=_auth("bob"),
    ).json()
    assert [item["id"] for item in bob_team["items"]] == [wf_team["id"]]

    alice_page1 = client.get(
        f"/api/v1/workflows?org_id={ORG}&project_id={PROJECT}&scope=mine&limit=2",
        headers=_auth("alice"),
    ).json()
    assert alice_page1["total"] == 3
    assert len(alice_page1["items"]) == 2
    assert alice_page1["next_cursor"] is not None
    assert all(item["can_manage"] is True for item in alice_page1["items"])

    alice_page2 = client.get(
        f"/api/v1/workflows?org_id={ORG}&project_id={PROJECT}&scope=mine&limit=2&cursor={alice_page1['next_cursor']}",
        headers=_auth("alice"),
    ).json()
    assert alice_page2["total"] == 3
    assert len(alice_page2["items"]) == 1
    assert alice_page2["next_cursor"] is None
    assert len({i["id"] for i in alice_page1["items"]} | {i["id"] for i in alice_page2["items"]}) == 3

    by_tag = client.get(
        f"/api/v1/workflows?org_id={ORG}&project_id={PROJECT}&tag=GAMMA",
        headers=_auth("carol"),
    ).json()
    assert [item["id"] for item in by_tag["items"]] == [wf_team["id"]]

    by_q = client.get(
        f"/api/v1/workflows?org_id={ORG}&project_id={PROJECT}&q=Shared",
        headers=_auth("bob"),
    ).json()
    assert [item["id"] for item in by_q["items"]] == [wf_shared["id"]]


# --------------------------------------------------------------------------- 4. Fork, secret stripping & diff


def test_fork_secret_stripping_lineage_redaction_and_semantic_diff(tmp_path: Path) -> None:
    sha_state = {"easydel": SHA_MAIN, "pkg": SHA_PKG}

    def resolver(repo_url: str, _ref: str) -> str:
        return sha_state["pkg"] if "muon-opt" in repo_url else sha_state["easydel"]

    client, _svc, _app = _build_env(tmp_path, ref_resolver=resolver)

    # Disallowed secret mount is rejected on create (403).
    denied_secret = client.post(
        "/api/v1/workflows",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": "Bad Secret Mount",
            "elarge_config": _sft_config(),
            "runtime": {"install_mode": "preinstalled"},
            "secret_mounts": {"HF_TOKEN": "file:///run/secrets/wrong-project/hf"},
        },
    )
    assert denied_secret.status_code == 403

    # Create parent workflow with allowed secret_mounts and private-repo auth_secret_mount.
    parent_resp = client.post(
        "/api/v1/workflows",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": "Alice Muon SFT",
            "visibility": "team",
            "elarge_config": _sft_config(lr=2e-5),
            "runtime": _extensions_runtime(pin_ref=True, ns_steps=5, auth_mount="GH_TOKEN"),
            "hardware": {"fleet": "main", "shape": "v5litepod-16", "pods": 1},
            "secret_mounts": {
                "HF_TOKEN": "file:///run/secrets/acme-research/hf",
                "GH_TOKEN": "file:///run/secrets/acme-research/gh",
            },
        },
    )
    assert parent_resp.status_code == 201
    parent_id = parent_resp.json()["workflow"]["id"]

    # Bob forks with default preserve_allowed_secret_mounts=False -> secrets & auth_secret_mount stripped!
    fork_resp = client.post(
        f"/api/v1/workflows/{parent_id}/fork",
        headers=_auth("bob"),
        json={"name": "Bob Muon SFT Fork"},
    )
    assert fork_resp.status_code == 201
    fork_wf = fork_resp.json()["workflow"]
    fork_rev = fork_resp.json()["revision"]
    fork_id = fork_wf["id"]

    assert fork_wf["owner"] == "bob"
    assert fork_wf["visibility"] == "private"
    assert fork_wf["forked_from_id"] == parent_id
    assert fork_wf["forked_from_version"] == 1
    assert fork_rev["secret_mounts"] == {}
    assert fork_rev["runtime"]["extra_packages"][0]["auth_secret_mount"] is None

    # Parent fork_count incremented.
    parent_detail = client.get(f"/api/v1/workflows/{parent_id}", headers=_auth("alice")).json()
    assert parent_detail["workflow"]["fork_count"] == 1
    # Alice cannot see Bob's private fork in downstream forks list; Bob CAN.
    assert parent_detail["forks"] == []
    bob_parent_detail = client.get(f"/api/v1/workflows/{parent_id}", headers=_auth("bob")).json()
    assert [f["id"] for f in bob_parent_detail["forks"]] == [fork_id]

    # Fork with preserve_allowed_secret_mounts=True in same project retains allowed mounts;
    # cross-project fork strips mounts disallowed by target project policy.
    fork_keep = client.post(
        f"/api/v1/workflows/{parent_id}/fork",
        headers=_auth("bob"),
        json={"name": "Bob Same Project Keep", "preserve_allowed_secret_mounts": True},
    )
    assert fork_keep.status_code == 201
    assert fork_keep.json()["revision"]["secret_mounts"] == {
        "HF_TOKEN": "file:///run/secrets/acme-research/hf",
        "GH_TOKEN": "file:///run/secrets/acme-research/gh",
    }
    assert fork_keep.json()["revision"]["runtime"]["extra_packages"][0]["auth_secret_mount"] == "GH_TOKEN"

    fork_cross = client.post(
        f"/api/v1/workflows/{parent_id}/fork",
        headers=_auth("bob"),
        json={
            "target_org_id": ORG,
            "target_project_id": OTHER_PROJECT,
            "name": "Bob Cross Project",
            "preserve_allowed_secret_mounts": True,
        },
    )
    assert fork_cross.status_code == 201
    assert fork_cross.json()["workflow"]["project_id"] == OTHER_PROJECT
    assert fork_cross.json()["revision"]["secret_mounts"] == {}
    assert fork_cross.json()["revision"]["runtime"]["extra_packages"][0]["auth_secret_mount"] is None

    # Bob edits his fork: updates LR, hook input ns_steps, and re-resolves git commits.
    sha_state["easydel"] = SHA_V2
    sha_state["pkg"] = SHA_PKG_V2
    edit_fork = client.patch(
        f"/api/v1/workflows/{fork_id}",
        headers=_auth("bob"),
        json={
            "elarge_config": _sft_config(lr=5e-6),
            "runtime": _extensions_runtime(pin_ref=True, ns_steps=9, auth_mount=None),
            "re_resolve_refs": True,
            "change_note": "Tune LR & hook inputs + update commits",
        },
    )
    assert edit_fork.status_code == 200
    assert edit_fork.json()["created_new_revision"] is True
    assert edit_fork.json()["revision"]["runtime"]["resolved_commit"] == SHA_V2
    assert edit_fork.json()["revision"]["runtime"]["extra_packages"][0]["resolved_commit"] == SHA_PKG_V2

    # Semantic + YAML + packages + hooks diff against fork_parent.
    diff_resp = client.get(f"/api/v1/workflows/{fork_id}/diff?against=fork_parent", headers=_auth("bob"))
    assert diff_resp.status_code == 200
    diff = diff_resp.json()
    changed_paths = {change["path"] for change in diff["semantic_changes"]}
    assert "trainer.learning_rate" in changed_paths
    assert "runtime.resolved_commit" in changed_paths
    assert "runtime.extra_packages.pkg_muon.resolved_commit" in changed_paths
    assert "runtime.python_hooks.hook_reward.inputs.ns_steps" in changed_paths
    assert "-  learning_rate: 2.0e-05" in diff["yaml_unified_diff"] or "learning_rate" in diff["yaml_unified_diff"]
    assert len(diff["packages_diff"]) == 1
    assert "resolved_commit" in diff["packages_diff"][0]["changed_fields"]
    assert len(diff["hooks_diff"]) == 1
    assert diff["hooks_diff"][0]["input_changes"] == [{"name": "ns_steps", "kind": "changed", "before": 5, "after": 9}]

    # Same-workflow revision diff (v1 -> v2).
    rev_diff = client.get(f"/api/v1/workflows/{fork_id}/diff?from_version=1&to_version=2", headers=_auth("bob"))
    assert rev_diff.status_code == 200
    assert rev_diff.json()["left_label"] == "v1"
    assert rev_diff.json()["right_label"] == "v2"

    # Alice makes parent private -> Bob's fork_parent is redacted (zero leak) & parent diff returns 403!
    assert (
        client.patch(
            f"/api/v1/workflows/{parent_id}",
            headers=_auth("alice"),
            json={"visibility": "private"},
        ).status_code
        == 200
    )
    bob_fork_detail = client.get(f"/api/v1/workflows/{fork_id}", headers=_auth("bob")).json()
    assert bob_fork_detail["fork_parent"] == {
        "id": parent_id,
        "name": None,
        "owner": None,
        "version": 1,
        "viewable": False,
    }
    assert client.get(f"/api/v1/workflows/{fork_id}/diff?against=fork_parent", headers=_auth("bob")).status_code == 403


# --------------------------------------------------------------------------- 5. Launch, idempotency, tracker & serve


def test_launch_idempotency_overrides_tracking_and_serve_mode(tmp_path: Path) -> None:
    def resolver(repo_url: str, ref: str) -> str:
        if ref == "feature-fast":
            return SHA_FEATURE
        return SHA_PKG if "muon-opt" in repo_url else SHA_MAIN

    tracker_root_store = LocalTrackingStore(tmp_path / "tracker-store")
    tracker_run_store = LocalTrackingStore(tmp_path / "tracker-store" / ORG / PROJECT)
    client, _svc, app = _build_env(tmp_path, ref_resolver=resolver, tracker_store=tracker_root_store)

    # Alice creates a team workflow with extensions + hardware defaults.
    wf_resp = client.post(
        "/api/v1/workflows",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": "Team RL-Ready SFT",
            "visibility": "team",
            "elarge_config": _sft_config(lr=2e-5),
            "runtime": _extensions_runtime(pin_ref=True, ns_steps=5),
            "hardware": {"fleet": "main", "shape": "v5litepod-16", "pods": 1},
            "tracking": {
                "auto_link_eyvan_track": True,
                "experiment_id": "exp_baseline",
                "run_tags": ["qwen3"],
            },
        },
    )
    assert wf_resp.status_code == 201
    wf_id = wf_resp.json()["workflow"]["id"]

    # Bob launches Alice's team workflow with overrides + Idempotency-Key.
    launch_body = {
        "name": "bob-rerun-1",
        "config_overrides": {"trainer.learning_rate": 5e-6},
        "hook_inputs_overrides": {"hook_reward": {"ns_steps": 11}},
        "ref_override": "feature-fast",
    }
    launch1 = client.post(
        f"/api/v1/workflows/{wf_id}/launch",
        headers={**_auth("bob"), "Idempotency-Key": "launch-key-1"},
        json=launch_body,
    )
    assert launch1.status_code == 201, launch1.text
    l1_data = launch1.json()
    launch_rec = l1_data["launch"]
    workload = l1_data["workload"]

    # Executed under Bob's Principal, never Alice's!
    assert workload["created_by"] == "bob"
    assert launch_rec["launched_by"] == "bob"
    assert launch_rec["resolved_commit"] == SHA_FEATURE
    assert launch_rec["workload_id"] == workload["id"]

    # Workload metadata stamped cleanly without altering WorkloadRecord schema.
    meta = workload["spec"]["metadata"]
    assert meta["eyvan.workflow_id"] == wf_id
    assert meta["eyvan.workflow_version"] == "1"
    assert meta["eyvan.workflow_launch_id"] == launch_rec["id"]
    assert meta["eyvan.workflow_mode"] == "sft"

    # Rendered YAML carries override + auto-wired eyvan_track_* settings.
    cmd = workload["spec"]["execution"]["command"]
    emitted_yaml = yaml.safe_load(_extract_base64_file(cmd, "easydel-workflow.yaml"))
    assert emitted_yaml["trainer"]["learning_rate"] == 5e-6
    assert emitted_yaml["trainer"]["use_eyvan_track"] is True
    assert emitted_yaml["trainer"]["eyvan_track_owner"] == "bob"
    assert emitted_yaml["trainer"]["eyvan_track_experiment"] == "exp_baseline"
    assert f"workflow:{wf_id}" in emitted_yaml["trainer"]["eyvan_track_tags"]
    assert "workflow_v:1" in emitted_yaml["trainer"]["eyvan_track_tags"]

    # Rendered launcher Python carries overridden hook input ns_steps=11.
    emitted_py = _extract_base64_file(cmd, "run_easydel_workflow.py")
    ns: dict[str, tp.Any] = {}
    exec(compile(emitted_py, "run_easydel_workflow.py", "exec"), ns)
    assert ns["PYTHON_HOOKS"][0]["inputs"]["ns_steps"] == 11
    assert ns["PYTHON_IMPORTS"] == ["muon_opt.register"]

    # WorkloadSetup pins EasyDeL to the resolved ref_override commit.
    setup = workload["spec"]["setup"]
    assert setup is not None
    assert SHA_FEATURE in setup["args"]

    # Idempotent replay with same key & body returns 200 + Idempotent-Replay header & no duplicate launch.
    replay = client.post(
        f"/api/v1/workflows/{wf_id}/launch",
        headers={**_auth("bob"), "Idempotency-Key": "launch-key-1"},
        json=launch_body,
    )
    assert replay.status_code == 200
    assert replay.headers.get("Idempotent-Replay") == "true"
    assert replay.json()["launch"]["id"] == launch_rec["id"]
    assert replay.json()["workload"]["id"] == workload["id"]

    # Reusing the same Idempotency-Key with a different payload returns 409 Conflict.
    conflict = client.post(
        f"/api/v1/workflows/{wf_id}/launch",
        headers={**_auth("bob"), "Idempotency-Key": "launch-key-1"},
        json={**launch_body, "pods": 2},
    )
    assert conflict.status_code == 409

    # Hard delete is now blocked (409) because workflow has launch_count == 1.
    assert client.delete(f"/api/v1/workflows/{wf_id}?hard=true", headers=_auth("alice")).status_code == 409

    # Seed a linked eyvan-tracker run matching workload.id (including a NaN metric to verify JSON sanitization).
    now = time.time() - 5.0
    run = track.start(
        "bob-rerun-1",
        run_id=workload["id"],
        owner="bob",
        visibility="team",
        experiment="exp_baseline",
        tags=(f"workflow:{wf_id}", "workflow_v:1"),
        store=tracker_run_store,
        environment={"EYVAN_WORKLOAD_ID": workload["id"]},
        flush_interval_s=3600.0,
        spill_dir=tmp_path / "spill",
        clock=lambda: now,
    )
    run.log({"train/loss": 1.42, "nan_val": float("nan")}, step=10)
    run.summary(best_loss=1.42)
    run.finish()

    # Re-scan tracker index and verify live tracker enrichment on /launches and workflow detail.
    index = TrackingIndex(tmp_path / "tracker-index-2.sqlite3")
    index.scan(tracker_root_store)
    tracker_app = create_tracker_app(tracker_root_store, index, token="tracker-secret", scan_interval_s=3600.0)
    app.state.tracking_transport = httpx.ASGITransport(app=tracker_app)

    launches_resp = client.get(f"/api/v1/workflows/{wf_id}/launches", headers=_auth("alice"))
    assert launches_resp.status_code == 200
    launches = launches_resp.json()["launches"]
    assert len(launches) == 1
    row = launches[0]
    assert row["launch"]["id"] == launch_rec["id"]
    assert row["workload_state"] == "pending"
    assert row["tracker_run_id"] == workload["id"]
    assert row["tracker_run_status"] == "finished"
    assert row["tracker_metrics"]["train/loss"] == 1.42
    assert "nan_val" not in row["tracker_metrics"] or row["tracker_metrics"]["nan_val"] is None

    # Detail endpoint also includes enriched recent_launches.
    detail = client.get(f"/api/v1/workflows/{wf_id}", headers=_auth("alice")).json()
    assert detail["workflow"]["launch_count"] == 1
    assert detail["recent_launches"][0]["tracker_run_id"] == workload["id"]

    # Serve-mode workflow launches via standard submit_pool_workload in v1.
    serve_wf = client.post(
        "/api/v1/workflows",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": "Qwen3 eSurge Server",
            "elarge_config": _serve_config(),
            "runtime": {"install_mode": "preinstalled"},
            "hardware": {"fleet": "main", "shape": "v5litepod-16", "pods": 1},
        },
    )
    assert serve_wf.status_code == 201
    assert serve_wf.json()["workflow"]["mode"] == "serve"
    serve_launch = client.post(
        f"/api/v1/workflows/{serve_wf.json()['workflow']['id']}/launch",
        headers=_auth("alice"),
        json={},
    )
    assert serve_launch.status_code == 201
    assert serve_launch.json()["workload"]["spec"]["metadata"]["eyvan.workflow_mode"] == "serve"


# --------------------------------------------------------------------------- 6. SSRF & offline degradation


@pytest.mark.parametrize(
    "bad_repo",
    [
        "http://github.com/erfanzar/EasyDeL",
        "https://169.254.169.254/org/repo",
        "https://127.0.0.1/org/repo",
        "https://evil.internal/org/repo",
        "https://user:token@github.com/erfanzar/EasyDeL",
        "https://github.com:8443/erfanzar/EasyDeL",
    ],
)
def test_ssrf_and_bad_git_urls_rejected_everywhere(tmp_path: Path, bad_repo: str) -> None:
    client, _svc, _app = _build_env(tmp_path)

    # Even with pin_ref=False and an explicit resolved_commit, SSRF/disallowed hosts are blocked!
    resp = client.post(
        "/api/v1/workflows",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": "SSRF Probe",
            "elarge_config": _sft_config(),
            "runtime": {
                "install_mode": "easydel_setup",
                "repo": bad_repo,
                "ref": "main",
                "pin_ref": False,
                "resolved_commit": SHA_MAIN,
            },
        },
    )
    assert resp.status_code == 400


def test_dns_rebinding_ssrf_blocked_and_offline_degrades_cleanly(tmp_path: Path) -> None:
    # DNS rebinding: github.com resolving to AWS/GCP metadata IP MUST raise 400, never degrade!
    client_rebind, _svc, _app = _build_env(
        tmp_path,
        dns_resolver=lambda _host: ["169.254.169.254"],
    )
    rebind_resp = client_rebind.post(
        "/api/v1/workflows",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": "DNS Rebind Attempt",
            "elarge_config": _sft_config(),
            "runtime": {"install_mode": "easydel_setup", "repo": "erfanzar/EasyDeL", "ref": "main", "pin_ref": True},
        },
    )
    assert rebind_resp.status_code == 400
    assert "non-public ip" in rebind_resp.json()["detail"].lower()

    # Offline degradation: when DNS is unreachable / offline, create (even with pin_ref=True) + launch do not crash.
    def offline_dns(_host: str) -> list[str]:
        raise OSError("network unreachable")

    client_offline, svc_offline, _app = _build_env(tmp_path, dns_resolver=offline_dns)
    # With pin_ref=True and unreachable DNS, save degrades cleanly without crashing.
    create_pinned_offline = client_offline.post(
        "/api/v1/workflows",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": "Offline Pinned",
            "elarge_config": _sft_config(),
            "runtime": {"install_mode": "easydel_setup", "repo": "erfanzar/EasyDeL", "ref": "main", "pin_ref": True},
            "hardware": {"fleet": "main", "shape": "v5litepod-16", "pods": 1},
        },
    )
    assert create_pinned_offline.status_code == 201
    assert create_pinned_offline.json()["revision"]["runtime"]["resolved_commit"] is None

    # With pin_ref=False, zero network lookup happens at save time.
    create_unpinned = client_offline.post(
        "/api/v1/workflows",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": "Offline Unpinned",
            "elarge_config": _sft_config(),
            "runtime": {"install_mode": "easydel_setup", "repo": "erfanzar/EasyDeL", "ref": "main", "pin_ref": False},
            "hardware": {"fleet": "main", "shape": "v5litepod-16", "pods": 1},
        },
    )
    assert create_unpinned.status_code == 201
    assert create_unpinned.json()["revision"]["runtime"]["resolved_commit"] is None

    # Launch with install_mode='easydel_setup' and unreachable DNS MUST fail loudly (400 / InputError),
    # never silently submit a workload with setup=None!
    unpinned_wf_id = create_unpinned.json()["workflow"]["id"]
    launch_offline = client_offline.post(
        f"/api/v1/workflows/{unpinned_wf_id}/launch",
        headers=_auth("alice"),
        json={},
    )
    assert launch_offline.status_code == 400
    assert "commit sha" in launch_offline.json()["detail"].lower()

    alice_principal = _MultiUserVerifier._PRINCIPALS["alice"]
    with pytest.raises(InputError, match="40-character commit SHA"):
        asyncio.run(svc_offline.launch_workflow(alice_principal, unpinned_wf_id))

    # Launching offline WITH a pinned 40-char resolved_commit succeeds cleanly and includes WorkloadSetup!
    create_pinned_sha = client_offline.post(
        "/api/v1/workflows",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": "Offline Pinned SHA",
            "elarge_config": _sft_config(),
            "runtime": {
                "install_mode": "easydel_setup",
                "repo": "erfanzar/EasyDeL",
                "ref": "main",
                "resolved_commit": SHA_MAIN,
            },
            "hardware": {"fleet": "main", "shape": "v5litepod-16", "pods": 1},
        },
    )
    assert create_pinned_sha.status_code == 201
    launch_pinned = client_offline.post(
        f"/api/v1/workflows/{create_pinned_sha.json()['workflow']['id']}/launch",
        headers=_auth("alice"),
        json={},
    )
    assert launch_pinned.status_code == 201, launch_pinned.text
    assert launch_pinned.json()["launch"]["resolved_commit"] == SHA_MAIN
    assert launch_pinned.json()["workload"]["spec"]["setup"] is not None
    assert SHA_MAIN in launch_pinned.json()["workload"]["spec"]["setup"]["args"]

    # Launching offline with install_mode='preinstalled' succeeds cleanly without network!
    create_preinstalled = client_offline.post(
        "/api/v1/workflows",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": "Offline Preinstalled",
            "elarge_config": _sft_config(),
            "runtime": {"install_mode": "preinstalled"},
            "hardware": {"fleet": "main", "shape": "v5litepod-16", "pods": 1},
        },
    )
    assert create_preinstalled.status_code == 201
    launch_preinstalled = client_offline.post(
        f"/api/v1/workflows/{create_preinstalled.json()['workflow']['id']}/launch",
        headers=_auth("alice"),
        json={},
    )
    assert launch_preinstalled.status_code == 201, launch_preinstalled.text
    assert launch_preinstalled.json()["workload"]["spec"].get("setup") is None

    # Direct service check: invalid config override injecting plaintext secret fails with InputError.
    with pytest.raises(InputError):
        asyncio.run(
            svc_offline.launch_workflow(
                alice_principal,
                unpinned_wf_id,
                config_overrides={"serve.admin_key": "raw-plaintext-secret"},
            )
        )


# --------------------------------------------------------------------------- 7. Regression tests for review findings


def test_render_endpoint_resolve_refs_and_setup_payload(tmp_path: Path) -> None:
    def resolver(repo_url: str, ref: str) -> str:
        if "muon-opt" in repo_url:
            return SHA_PKG
        if ref == "feature-fast":
            return SHA_FEATURE
        return SHA_MAIN

    client, _svc, _app = _build_env(tmp_path, ref_resolver=resolver)

    # Dry-run without resolve_refs leaves setup=None when easydel_setup ref is unpinned.
    dry = client.post(
        "/api/v1/easydel/render",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "elarge_config": _sft_config(),
            "runtime": _extensions_runtime(pin_ref=False),
        },
    )
    assert dry.status_code == 200
    assert dry.json()["setup"] is None
    assert dry.json()["setup_summary"]["resolved_commit"] is None

    # resolve_refs=True resolves EasyDeL + extra_packages refs and returns serialized WorkloadSetup!
    resolved = client.post(
        "/api/v1/easydel/render",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "elarge_config": _sft_config(),
            "runtime": _extensions_runtime(pin_ref=False),
            "resolve_refs": True,
        },
    )
    assert resolved.status_code == 200, resolved.text
    res_data = resolved.json()
    assert res_data["setup"] is not None
    assert res_data["setup"]["script"]
    assert SHA_MAIN in res_data["setup"]["args"]
    assert res_data["setup_summary"]["resolved_commit"] == SHA_MAIN
    assert res_data["setup_summary"]["extra_packages"][0]["resolved_commit"] == SHA_PKG

    # custom_setup returns WorkloadSetup script in "setup" regardless of resolve_refs.
    custom = client.post(
        "/api/v1/easydel/render",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "elarge_config": _sft_config(),
            "runtime": {
                "install_mode": "custom_setup",
                "custom_setup_script": "#!/usr/bin/env bash\necho custom-ready\n",
            },
        },
    )
    assert custom.status_code == 200, custom.text
    assert custom.json()["setup"] == {"script": "#!/usr/bin/env bash\necho custom-ready\n"}

    # preinstalled returns setup=None even with resolve_refs=True.
    pre = client.post(
        "/api/v1/easydel/render",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "elarge_config": _sft_config(),
            "runtime": {"install_mode": "preinstalled"},
            "resolve_refs": True,
        },
    )
    assert pre.status_code == 200
    assert pre.json()["setup"] is None

    # resolve_refs=True fails loudly with 400 when easydel_setup cannot resolve a commit SHA offline.
    def offline_dns(_host: str) -> list[str]:
        raise OSError("network unreachable")

    client_offline, _svc_off, _app_off = _build_env(tmp_path / "offline", dns_resolver=offline_dns)
    failed = client_offline.post(
        "/api/v1/easydel/render",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "elarge_config": _sft_config(),
            "runtime": {"install_mode": "easydel_setup", "repo": "erfanzar/EasyDeL", "ref": "main"},
            "resolve_refs": True,
        },
    )
    assert failed.status_code == 400
    assert "commit sha" in failed.json()["detail"].lower()


def test_update_workflow_clears_stale_resolved_commits_on_repo_or_ref_edit(tmp_path: Path) -> None:
    def resolver(repo_url: str, ref: str) -> str:
        if "muon-opt" in repo_url:
            if "bob/muon-opt" in repo_url:
                return SHA_V2
            return SHA_PKG_V2 if ref == "v2" else SHA_PKG
        if "bob/EasyDeL" in repo_url:
            return SHA_V2
        if ref == "feature-fast":
            return SHA_FEATURE
        return SHA_MAIN

    client, _svc, _app = _build_env(tmp_path, ref_resolver=resolver)

    create_resp = client.post(
        "/api/v1/workflows",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": "Ref Edit Test",
            "elarge_config": _sft_config(),
            "runtime": _extensions_runtime(pin_ref=True),
        },
    )
    assert create_resp.status_code == 201
    wf_id = create_resp.json()["workflow"]["id"]
    rev1_rt = create_resp.json()["revision"]["runtime"]
    assert rev1_rt["resolved_commit"] == SHA_MAIN
    assert rev1_rt["extra_packages"][0]["resolved_commit"] == SHA_PKG

    # 1. Editing runtime.ref while carrying stale resolved_commit=SHA_MAIN clears and re-resolves to SHA_FEATURE.
    patch_ref = client.patch(
        f"/api/v1/workflows/{wf_id}",
        headers=_auth("alice"),
        json={
            "runtime": {**rev1_rt, "ref": "feature-fast"},  # still carries stale resolved_commit=SHA_MAIN!
        },
    )
    assert patch_ref.status_code == 200, patch_ref.text
    rev2_rt = patch_ref.json()["revision"]["runtime"]
    assert rev2_rt["ref"] == "feature-fast"
    assert rev2_rt["resolved_commit"] == SHA_FEATURE
    assert rev2_rt["extra_packages"][0]["resolved_commit"] == SHA_PKG

    # 2. Editing extra_packages[0].ref while carrying stale resolved_commit=SHA_PKG clears and re-resolves to SHA_PKG_V2.
    pkg_edited = [{**rev2_rt["extra_packages"][0], "ref": "v2"}]  # still carries stale SHA_PKG!
    patch_pkg = client.patch(
        f"/api/v1/workflows/{wf_id}",
        headers=_auth("alice"),
        json={"runtime": {**rev2_rt, "extra_packages": pkg_edited}},
    )
    assert patch_pkg.status_code == 200, patch_pkg.text
    rev3_rt = patch_pkg.json()["revision"]["runtime"]
    assert rev3_rt["resolved_commit"] == SHA_FEATURE
    assert rev3_rt["extra_packages"][0]["ref"] == "v2"
    assert rev3_rt["extra_packages"][0]["resolved_commit"] == SHA_PKG_V2

    # 3. Editing repo with pin_ref=False while carrying stale resolved_commit clears it to None (never keeps stale SHA!).
    patch_repo_unpinned = client.patch(
        f"/api/v1/workflows/{wf_id}",
        headers=_auth("alice"),
        json={
            "runtime": {
                **rev3_rt,
                "repo": "bob/EasyDeL",
                "pin_ref": False,
                "extra_packages": [{**rev3_rt["extra_packages"][0], "repo": "bob/muon-opt"}],
            }
        },
    )
    assert patch_repo_unpinned.status_code == 200, patch_repo_unpinned.text
    rev4_rt = patch_repo_unpinned.json()["revision"]["runtime"]
    assert rev4_rt["resolved_commit"] is None
    assert rev4_rt["extra_packages"][0]["resolved_commit"] is None

    # 4. Passing a brand-new explicit resolved_commit distinct from prev is preserved without clearing.
    explicit_sha = "9" * 40
    patch_explicit = client.patch(
        f"/api/v1/workflows/{wf_id}",
        headers=_auth("alice"),
        json={
            "runtime": {
                **rev4_rt,
                "ref": "main",
                "resolved_commit": explicit_sha,
            }
        },
    )
    assert patch_explicit.status_code == 200, patch_explicit.text
    assert patch_explicit.json()["revision"]["runtime"]["resolved_commit"] == explicit_sha


def test_fork_old_version_and_update_workflow_metadata_derivation(tmp_path: Path) -> None:
    client, _svc, _app = _build_env(tmp_path)

    # Create v1 as SFT on Qwen3-8B.
    create_resp = client.post(
        "/api/v1/workflows",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": "Evolving Workflow",
            "visibility": "team",
            "elarge_config": _sft_config(model="Qwen/Qwen3-8B"),
            "runtime": {"install_mode": "preinstalled"},
        },
    )
    assert create_resp.status_code == 201
    wf_id = create_resp.json()["workflow"]["id"]
    assert create_resp.json()["workflow"]["mode"] == "sft"
    assert create_resp.json()["workflow"]["trainer_type"] == "sft"
    assert create_resp.json()["workflow"]["model_name"] == "Qwen/Qwen3-8B"

    # Update to v2 with a Serve config on Qwen3-32B without passing mode -> mode recomputes to "serve"!
    serve_32b = _serve_config()
    serve_32b["model"]["name_or_path"] = "Qwen/Qwen3-32B"
    patch_serve = client.patch(
        f"/api/v1/workflows/{wf_id}",
        headers=_auth("alice"),
        json={"elarge_config": serve_32b, "change_note": "Switch to serving 32B"},
    )
    assert patch_serve.status_code == 200, patch_serve.text
    wf_v2 = patch_serve.json()["workflow"]
    assert wf_v2["latest_version"] == 2
    assert wf_v2["mode"] == "serve"
    assert wf_v2["trainer_type"] is None
    assert wf_v2["actions"] == ["serve"]
    assert wf_v2["model_name"] == "Qwen/Qwen3-32B"

    # Fork from source_version=1 -> derives v1's metadata (sft / Qwen3-8B / validate+train), NOT v2's serve metadata!
    fork_v1 = client.post(
        f"/api/v1/workflows/{wf_id}/fork",
        headers=_auth("bob"),
        json={"source_version": 1, "name": "Bob v1 Fork"},
    )
    assert fork_v1.status_code == 201, fork_v1.text
    fork_wf = fork_v1.json()["workflow"]
    assert fork_wf["forked_from_version"] == 1
    assert fork_wf["mode"] == "sft"
    assert fork_wf["trainer_type"] == "sft"
    assert fork_wf["actions"] == ["validate", "train"]
    assert fork_wf["model_name"] == "Qwen/Qwen3-8B"

    # Updating only hardware on an explicit custom-mode workflow preserves mode="custom".
    custom_wf = client.post(
        "/api/v1/workflows",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": "Custom Mode WF",
            "mode": "custom",
            "elarge_config": _sft_config(),
            "runtime": {"install_mode": "preinstalled"},
        },
    ).json()["workflow"]
    patch_hw_only = client.patch(
        f"/api/v1/workflows/{custom_wf['id']}",
        headers=_auth("alice"),
        json={"hardware": {"fleet": "main", "shape": "v5litepod-16", "pods": 1}},
    )
    assert patch_hw_only.status_code == 200
    assert patch_hw_only.json()["workflow"]["mode"] == "custom"


def test_security_hooks_custom_script_deps_owner_spoofing_checkpoint_and_extra_args(tmp_path: Path) -> None:
    client, _svc, _app = _build_env(tmp_path)

    # 1. Secrets in hook inputs, hook input_schema defaults, custom_setup_script, and extra_dependencies rejected!
    for bad_runtime in (
        {
            "install_mode": "preinstalled",
            "python_hooks": [
                {
                    "id": "h_sec",
                    "label": "Hook",
                    "target": "pre_init",
                    "entrypoint": "pkg.mod:fn",
                    "inputs": {"api_key": "raw-plaintext-secret"},
                }
            ],
        },
        {
            "install_mode": "preinstalled",
            "python_hooks": [
                {
                    "id": "h_schema",
                    "label": "Hook",
                    "target": "pre_init",
                    "entrypoint": "pkg.mod:fn",
                    "input_schema": [{"name": "token", "value_type": "str", "default": "raw-default-secret"}],
                }
            ],
        },
        {
            "install_mode": "custom_setup",
            "custom_setup_script": "#!/usr/bin/env bash\nexport HF_TOKEN=hf_secret123456\n",
        },
        {
            "install_mode": "preinstalled",
            "extra_dependencies": ["pkg @ https://alice:secret@pypi.example.com/pkg-1.0.whl"],
        },
    ):
        resp = client.post(
            "/api/v1/workflows",
            headers=_auth("alice"),
            json={
                "org_id": ORG,
                "project_id": PROJECT,
                "name": "Secret Leak Attempt",
                "elarge_config": _sft_config(),
                "runtime": bad_runtime,
            },
        )
        assert resp.status_code == 400, f"Expected 400 for runtime={bad_runtime!r}, got {resp.status_code}: {resp.text}"

    # 2. Incomplete checkpointable hardware template is rejected on save.
    bad_ckpt = client.post(
        "/api/v1/workflows",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": "Broken Checkpoint",
            "elarge_config": _sft_config(),
            "runtime": {"install_mode": "preinstalled"},
            "hardware": {"fleet": "main", "shape": "v5litepod-16", "checkpointable": True},
        },
    )
    assert bad_ckpt.status_code == 400

    # 3. Unsupported extra_elarge_args rejected on create; --dry-run accepted.
    bad_args = client.post(
        "/api/v1/workflows",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": "Bad Args",
            "elarge_config": _sft_config(),
            "runtime": {"install_mode": "preinstalled", "extra_elarge_args": ["--bogus"]},
        },
    )
    assert bad_args.status_code == 400

    # 4. Shared workflow author attempting to spoof eyvan_track_owner cannot override Bob's launch attribution,
    #    and update_workflow / launch_workflow hook_inputs_overrides reject injected secrets!
    spoof_cfg = _sft_config()
    spoof_cfg["trainer"]["eyvan_track_owner"] = "alice"
    team_wf = client.post(
        "/api/v1/workflows",
        headers=_auth("alice"),
        json={
            "org_id": ORG,
            "project_id": PROJECT,
            "name": "Shared Spoof Check",
            "visibility": "team",
            "elarge_config": spoof_cfg,
            "runtime": {
                "install_mode": "preinstalled",
                "extra_elarge_args": ["--dry-run"],
                "python_hooks": [
                    {
                        "id": "h_cfg",
                        "label": "Configurable",
                        "target": "pre_init",
                        "entrypoint": "pkg.mod:fn",
                        "inputs": {"mode": "fast"},
                    }
                ],
            },
            "hardware": {"fleet": "main", "shape": "v5litepod-16", "pods": 1},
        },
    )
    assert team_wf.status_code == 201, team_wf.text
    team_wf_id = team_wf.json()["workflow"]["id"]

    # update_workflow rejects secret in custom_setup_script.
    bad_update = client.patch(
        f"/api/v1/workflows/{team_wf_id}",
        headers=_auth("alice"),
        json={
            "runtime": {
                "install_mode": "custom_setup",
                "custom_setup_script": "git clone https://user:pass@github.com/org/repo.git",
            }
        },
    )
    assert bad_update.status_code == 400

    # launch_workflow rejects secret injected via hook_inputs_overrides.
    bad_launch = client.post(
        f"/api/v1/workflows/{team_wf_id}/launch",
        headers=_auth("bob"),
        json={"hook_inputs_overrides": {"h_cfg": {"api_key": "sk-proj-secret1234"}}},
    )
    assert bad_launch.status_code == 400

    # Clean launch by Bob overwrites Alice's hardcoded eyvan_track_owner with "bob"!
    bob_launch = client.post(
        f"/api/v1/workflows/{team_wf_id}/launch",
        headers=_auth("bob"),
        json={},
    )
    assert bob_launch.status_code == 201, bob_launch.text
    cmd = bob_launch.json()["workload"]["spec"]["execution"]["command"]
    emitted_yaml = yaml.safe_load(_extract_base64_file(cmd, "easydel-workflow.yaml"))
    assert emitted_yaml["trainer"]["eyvan_track_owner"] == "bob"
