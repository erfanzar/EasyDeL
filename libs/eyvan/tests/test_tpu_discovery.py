# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only TPU discovery, unambiguous lazy attachment and node identity checks."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import threading

import pytest

from eyvan.capacity.providers.gcp.tpu_discovery import (
    DiscoveryIndex,
    DiscoverySnapshot,
    discover,
    refresh_in_background,
)
from eyvan.capacity.providers.gcp.tpu_nodes import (
    GcpProject,
    TpuApiError,
    TpuNodeApi,
    attach_fleet_name,
    parse_tpu_node,
)
from eyvan.sdk.client.transport import EyvanHTTPError


def _node(project: str, zone: str, name: str, *, spot: bool = False, kind: str = "v5p-8"):
    return parse_tpu_node(
        {
            "name": f"projects/{project}/locations/{zone}/nodes/{name}",
            "id": f"{abs(hash((project, zone, name))) % 10**9}",
            "acceleratorType": kind,
            "state": "READY",
            "schedulingConfig": {"spot": spot},
            "networkEndpoints": [{"ipAddress": "10.0.0.2", "accessConfig": {"externalIp": "34.0.0.2"}}],
        },
        project=project,
    )


class FakeApi:
    """Records every call; any method beyond the two listings would fail the test."""

    def __init__(self, nodes: dict[str, list], failures: dict[str, Exception] | None = None) -> None:
        self.nodes = nodes
        self.failures = failures or {}
        self.calls: list[tuple[str, str | None]] = []

    def list_projects(self):
        self.calls.append(("list_projects", None))
        return tuple(GcpProject(project, None, "ACTIVE") for project in sorted({*self.nodes, *self.failures}))

    def list_nodes(self, project, *, zone="-"):
        self.calls.append(("list_nodes", project))
        if project in self.failures:
            raise self.failures[project]
        return tuple(self.nodes[project]), ()

    def __getattr__(self, name):  # get_node, create, delete... are never expected
        raise AssertionError(f"discovery must only list; it called {name}")


def _account() -> FakeApi:
    return FakeApi(
        {
            "example-spot-project": [
                _node("example-spot-project", "us-east5-a", "spot-train", spot=True, kind="v6e-16")
            ],
            "example-research-project": [
                _node("example-research-project", "us-central1-a", "lab_spot_m"),
                _node("example-research-project", "us-central1-a", "v5p-trainer-1", kind="v5p-32"),
            ],
        },
        failures={"no-tpu-api": TpuApiError("Cloud TPU API has not been used in project", retryable=False, status=403)},
    )


def test_discovery_lists_every_projects_tpus_with_the_connect_fleet_name() -> None:
    api = _account()
    snapshot = discover(api, clock=lambda: 1000.0)

    names = {(tpu.project, tpu.name): tpu for tpu in snapshot.tpus}
    assert set(names) == {
        ("example-spot-project", "spot-train"),
        ("example-research-project", "lab_spot_m"),
        ("example-research-project", "v5p-trainer-1"),
    }
    # The very name `eyvan gcp connect` gives the fleet.
    spot = names[("example-spot-project", "spot-train")]
    assert spot.fleet == attach_fleet_name(project="example-spot-project", zone="us-east5-a", name="spot-train")
    assert spot.capacity_class == "spot" and spot.accelerator_type == "v6e-16"
    # Unreadable is unknown, not "no TPUs", and does not stop the rest.
    assert snapshot.skipped == {"no-tpu-api": "Cloud TPU API is not enabled"}
    assert {call for call, _ in api.calls} == {"list_projects", "list_nodes"}


def test_resolve_accepts_a_fleet_name_or_an_unambiguous_tpu_name() -> None:
    snapshot = discover(_account())
    tpu = snapshot.resolve("lab_spot_m")
    assert tpu is not None and tpu.project == "example-research-project"
    assert snapshot.resolve(tpu.fleet) == tpu
    assert snapshot.resolve("not-a-tpu") is None

    twins = FakeApi(
        {
            "a-project-1": [_node("a-project-1", "us-east5-a", "dev")],
            "b-project-1": [_node("b-project-1", "europe-west4-b", "dev")],
        }
    )
    doubled = discover(twins)
    assert doubled.resolve("dev") is None
    assert len(doubled.ambiguous("dev")) == 2


def test_the_index_is_owner_only_and_round_trips(tmp_path) -> None:
    index = DiscoveryIndex(tmp_path / "attached" / "discovered.json")
    assert index.load() is None
    saved = index.refresh(_account())

    mode = stat.S_IMODE(os.stat(index.path).st_mode)
    assert mode == 0o600
    assert index.load() == saved
    assert json.loads(index.path.read_text())["version"] == 1


def test_a_failed_refresh_keeps_the_previous_index(tmp_path) -> None:
    index = DiscoveryIndex(tmp_path / "discovered.json")
    saved = index.refresh(_account())

    class Down(FakeApi):
        def list_projects(self):
            raise TpuApiError("could not list GCP projects: HTTP 503", retryable=True, status=503)

    with pytest.raises(TpuApiError):
        index.refresh(Down({}))
    assert index.load() == saved


_WORK = "work@example.org"
_OTHER = "other@example.org"


@pytest.fixture
def logins(monkeypatch):
    names = [_OTHER, _WORK]
    minted = []

    def run(argv, *, env, **kwargs):
        if argv[:3] == ["gcloud", "auth", "list"]:
            rows = [{"account": name, "status": "ACTIVE" if name == _WORK else ""} for name in names]
            return subprocess.CompletedProcess(argv, 0, json.dumps(rows), "")
        assert argv == ["gcloud", "auth", "print-access-token"]
        account = env.get("CLOUDSDK_CORE_ACCOUNT")
        minted.append(account)
        return subprocess.CompletedProcess(argv, 0, f"secret:{account}", "")

    def projects(self):
        assert self._bearer() == f"secret:{self.account()}"
        return (GcpProject("shared-project", None, "ACTIVE"),)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(TpuNodeApi, "list_projects", projects)
    monkeypatch.setattr(TpuNodeApi, "list_nodes", lambda self, p: ((_node(p, "us-east5-a", "shared"),), ()))
    return names, minted


def test_default_refresh_uses_each_login_concurrently_and_merges_only_identical_nodes(tmp_path, monkeypatch, logins):
    names, minted = logins
    names += [_WORK, "--flag@example.org", "not an email"]
    concurrent = threading.Barrier(2, timeout=5)

    def nodes(self, p):
        concurrent.wait()
        zone = "us-east5-a" if self.account() == _WORK else "europe-west4-b"
        return (_node(p, "us-east5-a", "shared"), _node(p, zone, "twin")), ()

    monkeypatch.setattr(TpuNodeApi, "list_nodes", nodes)
    index = DiscoveryIndex(tmp_path / "discovered.json")
    snapshot = index.refresh()
    assert sorted(minted) == [_OTHER, _WORK]
    assert snapshot.account == _WORK and snapshot.projects == ("shared-project",)
    assert [(a.account, a.active) for a in snapshot.accounts] == [(_WORK, True), (_OTHER, False)]
    assert len(snapshot.tpus) == 3
    assert snapshot.resolve("shared").accounts == (_WORK, _OTHER)
    assert snapshot.resolve("twin") is None and len(snapshot.ambiguous("twin")) == 2
    assert index.load() == snapshot
    assert "secret:" not in index.path.read_text()


def test_account_failure_is_isolated_and_never_caches_provider_diagnostics(tmp_path, monkeypatch, logins):
    def projects(self):
        if self.account() == _OTHER:
            raise TpuApiError("secret:login expired", retryable=False, status=401)
        return (GcpProject("shared-project", None, "ACTIVE"),)

    monkeypatch.setattr(TpuNodeApi, "list_projects", projects)
    index = DiscoveryIndex(tmp_path / "discovered.json")
    saved = index.refresh()
    assert saved.resolve("shared").accounts == (_WORK,)
    assert saved.accounts[1].error and not saved.accounts[0].error
    assert "secret:" not in index.path.read_text()


def test_explicit_sync_keeps_the_login_usable_by_account_scoped_routes(tmp_path, logins):
    index = DiscoveryIndex(tmp_path / "discovered.json")
    snapshot = index.refresh(api=TpuNodeApi.for_account(_OTHER))
    assert index.load() == snapshot
    assert [(a.account, a.projects) for a in snapshot.accounts] == [(_OTHER, ("shared-project",))]
    assert snapshot.resolve("shared").accounts == (_OTHER,)


def test_repeated_dashboard_polls_share_one_background_scan(tmp_path):
    started, release = threading.Event(), threading.Event()

    class Slow(FakeApi):
        def list_projects(self):
            started.set()
            assert release.wait(5)
            return super().list_projects()

    api = Slow(_account().nodes)
    index = DiscoveryIndex(tmp_path / "discovered.json", api=api)
    worker = refresh_in_background(index)
    assert worker is not None
    try:
        assert started.wait(5)
        assert refresh_in_background(index) is None
    finally:
        release.set()
        worker.join(timeout=5)
    assert api.calls.count(("list_projects", None)) == 1
    assert index.load() is not None


def test_selection_survives_restart_filters_inflight_results_and_never_falls_back(tmp_path, logins):
    names, minted = logins
    index = DiscoveryIndex(tmp_path / "discovered.json")
    before = index.refresh()
    index.set_enabled_accounts([_OTHER])
    assert stat.S_IMODE(index.preferences_path.stat().st_mode) == 0o600
    index.save(before)  # a scan started before the settings changed
    restarted = DiscoveryIndex(index.path)
    assert restarted.load().resolve("shared").accounts == (_OTHER,)
    minted.clear()
    after = restarted.refresh()
    assert minted == [_OTHER]
    assert [(a.account, a.enabled) for a in after.accounts] == [(_WORK, False), (_OTHER, True)]
    with pytest.raises(ValueError):
        index.set_enabled_accounts(["unknown@example.org"])
    minted.clear()
    names.remove(_OTHER)
    assert not restarted.refresh().tpus and not minted
    index.set_enabled_accounts([])
    assert not restarted.refresh().tpus and not minted
    index.preferences_path.write_text("malformed")
    with pytest.raises(ValueError):
        restarted.refresh()
    assert not minted


def test_pre_multi_account_index_remains_readable(tmp_path):
    old = discover(_account()).as_document()
    old.pop("accounts", None)
    old["account"] = _WORK
    for tpu in old["tpus"]:
        tpu.pop("accounts", None)
    restored = DiscoverySnapshot.from_document(old)
    assert restored.account == _WORK and restored.resolve("spot-train") is not None
    assert restored.resolve("spot-train").accounts == (_WORK,)
    assert [(a.account, a.projects) for a in restored.accounts] == [(_WORK, restored.projects)]
    assert not restored.selected(frozenset()).tpus


def test_fresh_reuses_a_young_index_and_background_refresh_skips_it(tmp_path) -> None:
    index = DiscoveryIndex(tmp_path / "discovered.json")
    index.save(DiscoverySnapshot(discovered_at=__import__("time").time()))
    untouched = FakeApi({})
    assert index.fresh(api=untouched).tpus == ()
    assert untouched.calls == []
    assert refresh_in_background(index) is None


def test_a_stale_index_is_refreshed_in_the_background_and_sync_is_idempotent(tmp_path) -> None:
    api = _account()
    index = DiscoveryIndex(tmp_path / "discovered.json", api=api)
    index.save(DiscoverySnapshot(discovered_at=0.0))  # decades old

    thread = refresh_in_background(index)
    assert thread is not None
    thread.join(timeout=10)
    first = index.load()
    assert first is not None and len(first.tpus) == 3

    # A second pass over the same account yields the same inventory.
    second = index.refresh()
    assert second.tpus == first.tpus and second.skipped == first.skipped
    assert {call for call, _ in api.calls} == {"list_projects", "list_nodes"}


def test_periodic_discovery_refreshes_on_every_interval_and_survives_failures(tmp_path) -> None:
    import threading

    from eyvan.capacity.providers.gcp.tpu_discovery import PeriodicDiscovery

    calls = {"n": 0}
    third = threading.Event()

    class Flaky(FakeApi):
        def list_projects(self):
            calls["n"] += 1
            if calls["n"] >= 3:
                third.set()
            if calls["n"] == 2:
                raise TpuApiError("HTTP 503", retryable=True, status=503)
            return super().list_projects()

    errors: list[Exception] = []
    index = DiscoveryIndex(tmp_path / "discovered.json", api=Flaky(_account().nodes))
    periodic = PeriodicDiscovery(index, interval_s=0.05, on_error=errors.append)
    periodic.start()
    try:
        assert third.wait(10), "the refresher stopped after a failed pass"
    finally:
        periodic.stop(timeout=5)
    # First pass ran at once, the failure was reported and did not end the loop,
    # and the index still holds the last good listing.
    assert len(errors) >= 1
    snapshot = index.load()
    assert snapshot is not None and len(snapshot.tpus) == 3


def test_periodic_discovery_refuses_a_non_positive_interval() -> None:
    from eyvan.capacity.providers.gcp.tpu_discovery import PeriodicDiscovery

    with pytest.raises(ValueError):
        PeriodicDiscovery(interval_s=0)


def test_a_failed_background_refresh_never_raises_and_keeps_the_index(tmp_path) -> None:
    class Down(FakeApi):
        def list_projects(self):
            raise TpuApiError("HTTP 503", retryable=True, status=503)

    index = DiscoveryIndex(tmp_path / "discovered.json", api=Down({}))
    stale = DiscoverySnapshot(discovered_at=0.0)
    index.save(stale)
    thread = refresh_in_background(index)
    assert thread is not None
    thread.join(timeout=10)
    assert index.load() == stale


# ------------------------------------------------------------ lazy connect


class _Transport:
    def __init__(self, fleets: set[str]) -> None:
        self.fleets = fleets
        self.reads: list[str] = []

    def request_checked(self, method, path, **kwargs):
        import httpx

        assert method == "GET"
        name = path.removeprefix("/api/v1/fleets/")
        self.reads.append(name)
        if name not in self.fleets:
            raise EyvanHTTPError(httpx.Response(404, request=httpx.Request("GET", "http://plane" + path)), "not found")
        return httpx.Response(200, json={"pools": []})


class _Client:
    def __init__(self, fleets: set[str]) -> None:
        self._transport = _Transport(fleets)


def _lazy(tmp_path, fleet, *, connected=(), exit_code=0, api=None):
    from eyvan.sdk.execution import _connect_discovered_tpu

    # The same fake answers any refresh the lookup makes: no test reaches gcloud.
    index = DiscoveryIndex(tmp_path / "discovered.json", api=api or _account())
    index.refresh()
    connects: list[tuple[str, str, str, str]] = []
    notes: list[str] = []
    client = _Client(set(connected))

    def connect(url, project, zone, name):
        connects.append((url, project, zone, name))
        client._transport.fleets.add(attach_fleet_name(project=project, zone=zone, name=name))
        return exit_code

    result = _connect_discovered_tpu(
        client, fleet, "http://127.0.0.1:8080", index=index, connect=connect, note=notes.append
    )
    return result, connects, notes, client


def test_a_discovered_tpu_is_connected_on_first_use_by_tpu_name(tmp_path) -> None:
    fleet, connects, notes, _ = _lazy(tmp_path, "v5p-trainer-1")

    assert fleet == attach_fleet_name(project="example-research-project", zone="us-central1-a", name="v5p-trainer-1")
    assert connects == [("http://127.0.0.1:8080", "example-research-project", "us-central1-a", "v5p-trainer-1")]
    assert any("connecting it now" in note for note in notes)


def test_a_discovered_tpu_is_connected_on_first_use_by_fleet_name(tmp_path) -> None:
    name = attach_fleet_name(project="example-spot-project", zone="us-east5-a", name="spot-train")
    fleet, connects, _, _ = _lazy(tmp_path, name)
    assert fleet == name
    assert connects == [("http://127.0.0.1:8080", "example-spot-project", "us-east5-a", "spot-train")]


def test_a_connected_fleet_is_never_looked_up_or_reconnected(tmp_path) -> None:
    name = attach_fleet_name(project="example-research-project", zone="us-central1-a", name="lab_spot_m")
    fleet, connects, notes, client = _lazy(tmp_path, name, connected={name})
    assert fleet == name and connects == [] and notes == []
    assert client._transport.reads == [name]

    # Named by its TPU name: mapped to the existing fleet, still not reconnected.
    fleet, connects, notes, _ = _lazy(tmp_path, "lab_spot_m", connected={name})
    assert fleet == name and connects == []
    assert any("using its fleet" in note for note in notes)


def test_an_unknown_name_is_left_to_the_placement_error(tmp_path) -> None:
    api = _account()
    fleet, connects, _, _ = _lazy(tmp_path, "research-us-east5-a", api=api)
    assert fleet == "research-us-east5-a" and connects == []
    # One re-listing in case the TPU is new, and only listings.
    assert [call for call, _ in api.calls].count("list_projects") == 2


def test_an_ambiguous_tpu_name_is_refused_with_both_fleet_names(tmp_path) -> None:
    twins = FakeApi(
        {
            "a-project-1": [_node("a-project-1", "us-east5-a", "dev")],
            "b-project-1": [_node("b-project-1", "europe-west4-b", "dev")],
        }
    )
    with pytest.raises(ValueError, match="more than one place") as raised:
        _lazy(tmp_path, "dev", api=twins)
    assert attach_fleet_name(project="a-project-1", zone="us-east5-a", name="dev") in str(raised.value)


def test_a_failed_connect_names_the_retry_command(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="eyvan gcp connect --tpu v5p-trainer-1 --project example-research-project"):
        _lazy(tmp_path, "v5p-trainer-1", exit_code=1)


def _reserved_node(
    project: str, zone: str, name: str, *, kind: str = "v5p-128", node_id: str = "1001", state: str = "READY"
):
    return parse_tpu_node(
        {
            "name": f"projects/{project}/locations/{zone}/nodes/{name}",
            "id": node_id,
            "acceleratorType": kind,
            "state": state,
            "schedulingConfig": {"reserved": True},
            "networkEndpoints": [{"ipAddress": "10.164.2.74", "accessConfig": {"externalIp": "34.0.0.74"}}],
        },
        project=project,
    )


def test_readiness_does_not_disambiguate_a_name(tmp_path):
    api = FakeApi(
        {
            "demo-tpus": [_reserved_node("demo-tpus", "us-east5-a", "twin")],
            "other-proj": [_reserved_node("other-proj", "europe-west4-b", "twin", state="PREEMPTED")],
        }
    )
    snapshot = discover(api)
    assert snapshot.resolve("twin") is None
    assert len(snapshot.ambiguous("twin")) == 2
    assert snapshot.resolve("twin", zone="us-east5-a").project == "demo-tpus"
    with pytest.raises(ValueError, match="more than one place"):
        _lazy(tmp_path, "twin", api=api)


def test_discovery_snapshot_resolves_hashless_fleet_stem_sanitized_name_and_shape(tmp_path) -> None:
    api = FakeApi(
        {
            "demo-tpus": [
                _reserved_node("demo-tpus", "europe-west4-b", "demo-v5p-128_dev1", kind="v5p-128", node_id="101"),
                _reserved_node("demo-tpus", "europe-west4-b", "demo-v5p-128_dev2", kind="v5p-128", node_id="102"),
            ],
            "other-proj": [
                _reserved_node("other-proj", "us-central2-b", "other-v5p", kind="v5p-128", node_id="201"),
                _reserved_node(
                    "other-proj", "us-central2-b", "preempted-v5p", kind="v5p-128", node_id="202", state="PREEMPTED"
                ),
            ],
        }
    )
    index = DiscoveryIndex(tmp_path / "discovered.json", api=api)
    snap = index.refresh()
    expected_fleet = attach_fleet_name(project="demo-tpus", zone="europe-west4-b", name="demo-v5p-128_dev1")

    for query in (
        expected_fleet,
        "demo-v5p-128_dev1",
        "tpu-demo-v5p-128-dev1",
        "demo-v5p-128-dev1",
        "tpu-demo-v5p-128_dev1",
    ):
        resolved = snap.resolve(query)
        assert resolved is not None and resolved.fleet == expected_fleet, query

    assert snap.resolve("tpu-demo-v5p-128-dev1-deadbeef") is None

    by_shape = snap.resolve_by_shape("v5p-128", preferred_project="demo-tpus")
    assert [t.name for t in by_shape] == ["demo-v5p-128_dev1", "demo-v5p-128_dev2"]
    assert all(t.state == "READY" for t in by_shape)


def test_execute_tpu_config_auto_discovers_and_connects_by_fleet_stem_and_shape(tmp_path, monkeypatch) -> None:
    import httpx

    from eyvan.artifacts import LocalArtifactStore
    from eyvan.records import CapacityClass
    from eyvan.sdk.client.callables import EyvanCallableSubmitter
    from eyvan.sdk.client.jobs import CallableSubmission, TpuConfig
    from eyvan.sdk.execution import ExecutionContext, execute
    from eyvan.server.api.schemas import CapacityPoolResponse
    from eyvan.storage import StorageConfig, StorageConfigStore, clear_gcp_context_cache

    monkeypatch.setenv("HOME", str(tmp_path))
    clear_gcp_context_cache()
    StorageConfigStore(tmp_path / ".eyvan" / "storage.json").save(StorageConfig(project="demo-tpus"))

    expected_fleet = attach_fleet_name(project="demo-tpus", zone="europe-west4-b", name="demo-v5p-128_dev1")
    api = FakeApi(
        {
            "demo-tpus": [
                _reserved_node("demo-tpus", "europe-west4-b", "demo-v5p-128_dev1", kind="v5p-128", node_id="101"),
            ],
            "other-proj": [
                _reserved_node("other-proj", "us-central2-b", "other-v5p", kind="v5p-128", node_id="201"),
            ],
        }
    )
    index = DiscoveryIndex(tmp_path / "discovered.json", api=api)
    connected_pools: dict[str, CapacityPoolResponse] = {}
    fleet_docs: dict[str, dict] = {}
    connect_calls: list[tuple[str, str, str, str]] = []
    submitted: list[CallableSubmission] = []

    class FakeTransport:
        def request_checked(self, method, path, **kwargs):
            assert method == "GET"
            name = path.removeprefix("/api/v1/fleets/")
            if name not in fleet_docs:
                raise EyvanHTTPError(
                    httpx.Response(404, request=httpx.Request("GET", "http://127.0.0.1:8080" + path)),
                    "not found",
                )
            return httpx.Response(200, json=fleet_docs[name])

    class FakeClient:
        def __init__(self) -> None:
            self._transport = FakeTransport()

        def list_capacity(self, *, org_id, project_id, accelerator_type=None, capacity_class=None, legacy_only=False):
            del org_id, project_id, legacy_only
            out = list(connected_pools.values())
            if accelerator_type is not None:
                out = [p for p in out if p.accelerator_type == accelerator_type]
            if capacity_class is not None:
                out = [p for p in out if p.capacity_class == capacity_class]
            return out

    class RecordingSubmitter(EyvanCallableSubmitter):
        def __init__(self, fake_client, store) -> None:
            self.client = fake_client
            self.artifact_store = store

        def submit_callable(self, request: CallableSubmission):
            submitted.append(request)
            return request

    fake_client = FakeClient()
    store = LocalArtifactStore(tmp_path / "artifacts")
    submitter = RecordingSubmitter(fake_client, store)

    def fake_connect(url: str, project: str, zone: str, name: str, *, account: str | None = None) -> int:
        del account
        connect_calls.append((url, project, zone, name))
        fname = attach_fleet_name(project=project, zone=zone, name=name)
        node_id = "101" if len(connect_calls) == 1 else "999"
        fleet_docs[fname] = {
            "name": fname,
            "pools": [
                {
                    "enabled": True,
                    "capacity_backend": "gcp-attach",
                    "provider_options": {"tpu_node": name, "tpu_node_id": node_id},
                }
            ],
            "cells": [{"state": "ready"}],
        }
        connected_pools[fname] = CapacityPoolResponse(
            fleet=fname,
            pool="v5p-128",
            accelerator_type="v5p-128",
            capacity_class=CapacityClass.RESERVED,
            region="europe-west4",
            zone=zone,
            min_cells=1,
            max_cells=1,
            enabled=True,
        )
        return 0

    ctx = ExecutionContext(
        fleet="stale-old-fleet-00000000",
        org_id="default",
        project_id="default",
        artifact_store=store,
        submitter=submitter,
        base_url="http://127.0.0.1:8080",
        auto_connect_tpus=True,
        tpu_connector=fake_connect,
        tpu_discovery_index=index,
    )

    @execute(TpuConfig("tpu-demo-v5p-128-dev1"), context=ctx, workspace=False)
    def train() -> str:
        return "ok"

    train.submit()
    assert connect_calls == [("http://127.0.0.1:8080", "demo-tpus", "europe-west4-b", "demo-v5p-128_dev1")]
    assert len(submitted) == 1
    assert submitted[0].fleet == expected_fleet
    assert submitted[0].tpu.type == "v5p-128"
    assert submitted[0].tpu.capacity_class is CapacityClass.RESERVED

    train.submit()
    assert len(connect_calls) == 1
    assert len(submitted) == 2 and submitted[1].fleet == expected_fleet

    @execute("tpu-demo-v5p-128-dev1", context=ctx, workspace=False)
    def eval_job() -> str:
        return "eval"

    eval_job.submit()
    assert len(connect_calls) == 1
    assert submitted[2].fleet == expected_fleet and submitted[2].tpu.type == "v5p-128"

    fleet_docs[expected_fleet]["cells"] = [{"state": "deleted"}]
    api.nodes["demo-tpus"] = [
        _reserved_node("demo-tpus", "europe-west4-b", "demo-v5p-128_dev1", kind="v5p-128", node_id="999")
    ]
    with pytest.raises(RuntimeError, match=r"recreated.*--fleet"):
        train.submit()
    assert len(connect_calls) == 1 and len(submitted) == 3

    connected_pools.clear()
    fleet_docs.clear()
    ctx_no_fleet = ExecutionContext(
        fleet=None,
        org_id="default",
        project_id="default",
        artifact_store=store,
        submitter=submitter,
        base_url="http://127.0.0.1:8080",
        auto_connect_tpus=True,
        tpu_connector=fake_connect,
        tpu_discovery_index=index,
    )

    @execute(TpuConfig("v5p-128"), context=ctx_no_fleet, workspace=False)
    def shape_job() -> str:
        return "shape"

    shape_job.submit()
    assert len(connect_calls) == 2
    assert connect_calls[-1] == ("http://127.0.0.1:8080", "demo-tpus", "europe-west4-b", "demo-v5p-128_dev1")
    assert submitted[-1].fleet == expected_fleet
    assert submitted[-1].tpu.type == "v5p-128"
    assert submitted[-1].tpu.capacity_class is CapacityClass.RESERVED

    connected_pools.clear()
    fleet_docs.clear()

    @execute(TpuConfig("v5p-128"), fleet="tpu-demo-v5p-128-dev1", context=ctx_no_fleet, workspace=False)
    def explicit_fleet_job() -> str:
        return "explicit"

    explicit_fleet_job.submit()
    assert len(connect_calls) == 3
    assert submitted[-1].fleet == expected_fleet
    assert submitted[-1].tpu.type == "v5p-128"
