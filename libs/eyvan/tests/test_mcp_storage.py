# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Storage configuration REST API, SDK, and MCP tool tests."""

from __future__ import annotations

import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest
from starlette.testclient import TestClient
from test_mcp_server import ADMIN, ORIGIN, _bearer, _call, _rpc
from test_mcp_server import _isolated_home as _isolated_home

from eyvan.config import EyvanSettings
from eyvan.sdk.client.identity import ClientIdentity
from eyvan.sdk.client.sync import EyvanClient
from eyvan.server.api.app import create_app
from eyvan.storage import BucketLocation, StorageConfigStore, _gcp, clear_gcp_context_cache

pytestmark = pytest.mark.fast


@pytest.fixture(autouse=True)
def _offline_context(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_gcp, "_default_metadata_fetcher", lambda *_: None)
    monkeypatch.setattr(_gcp, "_default_gcloud_runner", lambda *_: (-1, ""))


def _storage_client(tmp_path: Path, *, tracking_store_uri: str | None = None) -> tuple[TestClient, Path]:
    clear_gcp_context_cache()
    cfg_path = tmp_path / ".eyvan" / "storage.json"
    app = create_app(
        settings=EyvanSettings(
            dev_auth_enabled=True,
            team_mode=True,
            controller_enabled=False,
            artifact_token_key="k" * 32,
            tracking_store_uri=tracking_store_uri,
        )
    )
    app.state.storage_config_path = cfg_path
    return TestClient(app, base_url=ORIGIN), cfg_path


def test_storage_config_rest_api_crud_rbac_and_tracking_sync(tmp_path: Path) -> None:
    http, cfg_path = _storage_client(tmp_path)
    operator = _bearer(http, "alice", role="project_operator")
    viewer = _bearer(http, "vera", role="project_viewer")

    # Unauthenticated and non-fleet-admin callers cannot mutate storage config.
    assert http.patch("/api/v1/storage/config", json={"project": "demo-tpus"}).status_code == 401
    for headers in (operator, viewer):
        denied = http.patch("/api/v1/storage/config", json={"project": "demo-tpus"}, headers=headers)
        assert denied.status_code == 403
    assert not cfg_path.exists()

    # Fleet admin sets default project, auto_create, monitoring, and regional buckets.
    created = http.patch(
        "/api/v1/storage/config",
        json={
            "project": "demo-tpus",
            "auto_create": True,
            "monitoring": {
                "bucket": "asianortheas1stuff",
                "location": "asia-northeast1",
                "prefix": "/eyvan-tracking",
            },
            "regional": {
                "europe-west4": "euwest4stuff",
                "us-central1": "uscentral1stuff",
            },
        },
        headers=ADMIN,
    )
    assert created.status_code == 200, created.text
    doc = created.json()
    assert doc["configured"] is True
    assert doc["project"] == "demo-tpus"
    assert doc["auto_create"] is True
    assert doc["context"]["project"] == "demo-tpus"
    assert doc["context"]["source"] == "storage-config"
    assert doc["monitoring"] == {
        "bucket": "asianortheas1stuff",
        "location": "asia-northeast1",
        "prefix": "eyvan-tracking",
        "uri": "gs://asianortheas1stuff/eyvan-tracking",
    }
    assert set(doc["regional"]) == {"europe-west4", "us-central1"}
    assert doc["regional"]["europe-west4"]["uri"] == "gs://euwest4stuff"
    assert stat.S_IMODE(cfg_path.stat().st_mode) == 0o600
    assert http.app.state.controller.settings.tracking_store_uri == "gs://asianortheas1stuff/eyvan-tracking"

    # Partial update: update monitoring prefix + remove one region + add another.
    patched = http.patch(
        "/api/v1/storage/config",
        json={
            "monitoring": {"prefix": "v2-tracking"},
            "regional": {"us-east5": "jaxtuner"},
            "remove_regions": ["us-central1"],
        },
        headers=ADMIN,
    )
    assert patched.status_code == 200, patched.text
    doc2 = patched.json()
    assert doc2["project"] == "demo-tpus"
    assert doc2["monitoring"]["uri"] == "gs://asianortheas1stuff/v2-tracking"
    assert set(doc2["regional"]) == {"europe-west4", "us-east5"}
    assert http.app.state.controller.settings.tracking_store_uri == "gs://asianortheas1stuff/v2-tracking"

    # Clear monitoring and clear project via explicit null / clear flags.
    cleared = http.patch(
        "/api/v1/storage/config",
        json={"project": None, "clear_monitoring": True, "auto_create": False},
        headers=ADMIN,
    )
    assert cleared.status_code == 200, cleared.text
    doc3 = cleared.json()
    assert doc3["project"] is None
    assert doc3["monitoring"] is None
    assert doc3["auto_create"] is False
    assert http.app.state.controller.settings.tracking_store_uri is None

    # Invalid inputs fail with 400/422 and do not corrupt stored config.
    for bad in (
        {},
        {"project": "BAD_PROJECT!"},
        {"monitoring": {"bucket": "gs://bad-bucket"}},
        {"monitoring": {"location": "us-central1"}},  # no monitoring configured yet -> bucket required
        {"regional": {"europe-west4-b": "euwest4stuff"}},  # zone instead of region
        {"regional": {"europe-west4": "euwest4stuff"}, "remove_regions": ["europe-west4"]},
        {"monitoring": {"bucket": "ok-bucket", "prefix": "/../escape"}},
    ):
        resp = http.patch("/api/v1/storage/config", json=bad, headers=ADMIN)
        assert resp.status_code in {400, 422}, (bad, resp.status_code, resp.text)
    assert set(StorageConfigStore(cfg_path).load().regional) == {"europe-west4", "us-east5"}


@pytest.mark.parametrize("transport", ["rest", "mcp"])
def test_oversized_storage_patch_preserves_disk_and_live_settings(tmp_path: Path, transport: str) -> None:
    http, path = _storage_client(tmp_path)
    url = "/api/v1/storage/config"
    assert http.patch(url, json={"monitoring": {"bucket": "demo-monitor"}}, headers=ADMIN).status_code == 200
    original = path.read_bytes()
    headers = _bearer(http, "boss", role="fleet_admin")
    for patch, reason in (
        ({"monitoring": {"prefix": "x" * 140_000}}, "prefix"),
        ({"monitoring": {"prefix": "é" * 513}}, "1024 UTF-8 bytes"),
        ({"regional": {"us-west" + "1" * 140_000: "demo-west"}}, "262144 bytes"),
    ):
        if transport == "rest":
            response = http.patch(url, json=patch, headers=headers)
            assert response.status_code == 400
            assert reason in response.text
        else:
            failed, error = _call(http, "configure_storage", patch, headers=headers)
            assert failed and error["status"] == 400
            assert reason in error["error"]
        assert path.read_bytes() == original
        monitoring = StorageConfigStore(path).load().monitoring
        assert monitoring is not None and monitoring.uri == "gs://demo-monitor/tracking"
        assert http.app.state.controller.settings.tracking_store_uri == monitoring.uri


def test_concurrent_rest_mcp_patches_reconcile_before_context_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    http, path = _storage_client(tmp_path)
    headers = _bearer(http, "boss", role="fleet_admin")
    url = "/api/v1/storage/config"
    assert http.patch(url, json={"monitoring": {"bucket": "demo-monitor"}}, headers=ADMIN).status_code == 200
    refreshing, resume = Event(), Event()

    def pause_first_refresh(_url: str, _timeout: float) -> None:
        if not refreshing.is_set():
            refreshing.set()
            assert resume.wait(5)

    # Finish the first response last. A slow metadata lookup must neither hold
    # the write lock nor apply stale settings after a newer write.
    monkeypatch.setattr(_gcp, "_default_metadata_fetcher", pause_first_refresh)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(http.patch, url, json={"monitoring": {"prefix": "first"}}, headers=ADMIN)
        try:
            assert refreshing.wait(5)
            failed, saved = _call(http, "configure_storage", {"monitoring": {"prefix": "second"}}, headers=headers)
            assert not failed, saved
        finally:
            resume.set()
        assert first.result().json()["monitoring"]["prefix"] == "first"
    monitoring = StorageConfigStore(path).load().monitoring
    assert monitoring is not None and monitoring.prefix == "second"
    assert http.app.state.controller.settings.tracking_store_uri == monitoring.uri


def test_storage_config_update_preserves_externally_pinned_tracking_store_uri(tmp_path: Path) -> None:
    http, _ = _storage_client(tmp_path, tracking_store_uri="gs://pinned-external/tracking")
    resp = http.patch(
        "/api/v1/storage/config",
        json={"monitoring": {"bucket": "new-mon-bucket", "location": "europe-west4", "prefix": "runs"}},
        headers=ADMIN,
    )
    assert resp.status_code == 200, resp.text
    assert http.app.state.controller.settings.tracking_store_uri == "gs://pinned-external/tracking"


def test_storage_config_sdk_client_roundtrip(tmp_path: Path) -> None:
    http, _ = _storage_client(tmp_path)
    identity = ClientIdentity(dev_user="root", dev_roles=("fleet_admin",))
    sdk = EyvanClient(base_url=ORIGIN, identity=identity, client=http)

    updated = sdk.update_storage_config(
        project="demo-tpus",
        auto_create=True,
        monitoring_bucket="euwest4stuff",
        monitoring_location="europe-west4",
        monitoring_prefix="tracking",
        regional={"europe-west4": "euwest4stuff"},
    )
    assert updated.project == "demo-tpus"
    assert updated.auto_create is True
    assert updated.monitoring is not None and updated.monitoring.uri == "gs://euwest4stuff/tracking"
    assert updated.regional["europe-west4"].bucket == "euwest4stuff"

    fetched = sdk.get_storage_status()
    assert fetched.project == "demo-tpus"
    assert fetched.regional["europe-west4"].uri == "gs://euwest4stuff"


def test_mcp_storage_tools_configure_inspect_check_and_enforce_rbac(tmp_path: Path) -> None:
    http, cfg_path = _storage_client(tmp_path)
    operator = _bearer(http, "alice", role="project_operator")
    fleet_admin = _bearer(http, "boss", role="fleet_admin")

    # Discovery: tools/list advertises the storage tools with accurate annotations.
    tools = {t["name"]: t for t in _rpc(http, "tools/list", {}, headers=operator).json()["result"]["tools"]}
    assert {"get_storage_status", "configure_storage", "check_storage_region"} <= set(tools)
    assert tools["get_storage_status"]["annotations"]["readOnlyHint"] is True
    assert tools["check_storage_region"]["annotations"]["readOnlyHint"] is True
    assert tools["configure_storage"]["annotations"]["readOnlyHint"] is False
    assert tools["configure_storage"]["annotations"]["destructiveHint"] is False
    assert tools["configure_storage"]["annotations"]["idempotentHint"] is True

    # get_context includes storage family; explain_access enforces manage_fleet on configure_storage.
    failed, ctx = _call(http, "get_context", {}, headers=operator)
    assert not failed and "storage" in ctx["enabled_families"]
    failed, acc_denied = _call(http, "explain_access", {"action": "configure_storage"}, headers=operator)
    assert not failed and acc_denied["decision"] == "denied" and acc_denied["missing_permission"] == "manage_fleet"
    failed, acc_allowed = _call(http, "explain_access", {"action": "configure_storage"}, headers=fleet_admin)
    assert not failed and acc_allowed["decision"] == "allowed"
    failed, acc_read = _call(http, "explain_access", {"action": "get_storage_status"}, headers=operator)
    assert not failed and acc_read["decision"] == "allowed"
    failed, acc_check = _call(http, "explain_access", {"action": "check_storage_region"}, headers=operator)
    assert not failed and acc_check["decision"] == "allowed"

    # Non-fleet-admin is refused on configure_storage (both curated tool and generic API bridge).
    failed, refused = _call(http, "configure_storage", {"project": "demo-tpus"}, headers=operator)
    assert failed and refused["status"] == 403
    failed, bridge_refused = _call(
        http,
        "eyvan_api_call",
        {"method": "PATCH", "path": "/api/v1/storage/config", "body": {"project": "demo-tpus"}},
        headers=operator,
    )
    assert failed and bridge_refused["status"] == 403
    assert not cfg_path.exists()

    # Fleet admin configures storage through curated MCP tool.
    failed, saved = _call(
        http,
        "configure_storage",
        {
            "project": "demo-tpus",
            "auto_create": True,
            "monitoring": {
                "bucket": "asianortheas1stuff",
                "location": "asia-northeast1",
                "prefix": "eyvan-tracking",
            },
            "regional": {"europe-west4": "euwest4stuff", "us-east5": "jaxtuner"},
        },
        headers=fleet_admin,
    )
    assert not failed, saved
    assert saved["project"] == "demo-tpus"
    assert saved["auto_create"] is True
    assert saved["monitoring"]["uri"] == "gs://asianortheas1stuff/eyvan-tracking"
    assert set(saved["regional"]) == {"europe-west4", "us-east5"}

    # Subsequent get_storage_status sees the persisted configuration.
    failed, status = _call(http, "get_storage_status", {"refresh_context": True}, headers=operator)
    assert not failed, status
    assert status["project"] == "demo-tpus"
    assert status["context"]["project"] == "demo-tpus"
    assert status["regional"]["europe-west4"]["bucket"] == "euwest4stuff"

    # Generic API bridge also catalogues and dispatches PATCH /api/v1/storage/config for fleet admins.
    failed, ops = _call(
        http,
        "eyvan_api_operations",
        {"method": "PATCH", "path": "/api/v1/storage/config", "section": "body"},
        headers=fleet_admin,
    )
    assert not failed and ops["total"] == 1
    failed, via_bridge = _call(
        http,
        "eyvan_api_call",
        {
            "method": "PATCH",
            "path": "/api/v1/storage/config",
            "body": {"remove_regions": ["us-east5"], "auto_create": False},
        },
        headers=fleet_admin,
    )
    assert not failed and via_bridge["status"] == 200
    assert via_bridge["body"]["auto_create"] is False
    assert list(via_bridge["body"]["regional"]) == ["europe-west4"]

    # check_storage_region evaluates same-region vs cross-region verdicts.
    locations = {
        "euwest4stuff": BucketLocation(bucket="euwest4stuff", location="europe-west4", location_type="region"),
        "asianortheas1stuff": BucketLocation(
            bucket="asianortheas1stuff", location="asia-northeast1", location_type="region"
        ),
    }
    http.app.state.storage_location_resolver = locations.get
    failed, ok_check = _call(
        http,
        "check_storage_region",
        {"uri": "gs://euwest4stuff/checkpoints", "region": "europe-west4"},
        headers=operator,
    )
    assert not failed and ok_check["allowed"] is True and ok_check["bucket"] == "euwest4stuff"

    failed, bad_check = _call(
        http,
        "check_storage_region",
        {"uri": "gs://asianortheas1stuff/checkpoints", "region": "europe-west4", "strict": True},
        headers=operator,
    )
    assert not failed and bad_check["allowed"] is False and bad_check["bucket_location"] == "asia-northeast1"

    # Corrupt storage config produces clean 503 MCP tool error rather than unhandled 500.
    cfg_path.write_text("{corrupt", encoding="utf-8")
    failed, corrupt = _call(http, "get_storage_status", {}, headers=operator)
    assert failed and corrupt["status"] == 503
