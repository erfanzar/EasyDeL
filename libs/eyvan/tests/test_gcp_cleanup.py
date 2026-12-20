# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Lost GCP create replies must not turn a transient 404 into a completed release."""

from __future__ import annotations

import json
from subprocess import CompletedProcess, TimeoutExpired

import pytest
from test_gcp_driver import FakeProvider, context, desired, make_driver

from eyvan.capacity.drivers.base import (
    CapacityProviderError,
    CapacityProviderFailureCode,
    CapacityStatus,
    StaleMutationError,
)
from eyvan.capacity.drivers.gcp import PROVIDER_OPERATION_KEY, GcpCapacityDriver
from eyvan.capacity.fleet_state import FleetStateStore, LocalBackend
from eyvan.capacity.providers.gcp import GcloudComputeProvider, GcloudTpuProvider, GcpQueuedResourceState, QueuedResource


def lose_reply(record):
    raise TimeoutError("reply lost")


@pytest.mark.parametrize("provider_type", [GcloudComputeProvider, GcloudTpuProvider])
@pytest.mark.parametrize("reply", ["absent", "failed", "timeout", "success"])
def test_provider_delete_acknowledges_only_successful_owned_delete(provider_type, reply):
    visible = reply != "absent"
    calls = []

    def run(args):
        nonlocal visible
        if "describe" in args:
            calls.append("describe")
            if not visible:
                return CompletedProcess(args, 1, "", "NOT_FOUND")
            data = {"name": "cell-r1", "labels": {"eyvan-uid": "owner"}, "state": "ACTIVE", "status": "RUNNING"}
            return CompletedProcess(args, 0, json.dumps(data), "")
        assert "delete" in args and visible
        calls.append("delete")
        visible = False
        if reply == "timeout":
            raise TimeoutExpired(args, 5)
        return CompletedProcess(args, int(reply == "failed"), "", "")

    provider = provider_type(runner=run, delete_wait_timeout_s=0)
    if reply == "timeout" and provider_type is GcloudComputeProvider:
        with pytest.raises(CapacityProviderError) as error:
            provider.delete("cell-r1", project="p", zone="z", management_uid="owner")
        assert isinstance(error.value.__cause__, TimeoutExpired)
        return
    acknowledged = provider.delete("cell-r1", project="p", zone="z", management_uid="owner")
    assert acknowledged is (reply == "success")
    assert calls == (["describe"] if reply == "absent" else ["describe", "delete", "describe"])


def test_provider_without_visibility_cannot_confirm_cleanup(tmp_path):
    state, provider, driver = make_driver(tmp_path, FakeProvider(on_ensure=lose_reply))
    with pytest.raises(TimeoutError):
        driver.apply_capacity("cell", desired(), context("launch"))
    with pytest.raises(CapacityProviderError) as error:
        driver.release("cell", context("release", 2))
    assert error.value.code is CapacityProviderFailureCode.PROVIDER_UNAVAILABLE
    assert error.value.retryable
    assert state.get("cell").state is CapacityStatus.DELETING
    assert not provider.deleted


def test_legacy_cleanup_requires_exact_replay_and_survives_absence(tmp_path):
    class LateProvider(FakeProvider):
        visible = False
        acknowledged = False

        def describe_qr(self, qr_id, *, project, zone):
            if not self.visible:
                return None
            return QueuedResource(qr_id, GcpQueuedResourceState.ACTIVE, (), None, {"labels": {"eyvan-uid": "owner"}})

        def delete(self, qr_id, *, project, zone, management_uid=None):
            if not self.acknowledged:
                return None  # An idempotent no-op is not evidence that a DELETE landed.
            super().delete(qr_id, project=project, zone=zone, management_uid=management_uid)
            return True

    state, provider, driver = make_driver(tmp_path, LateProvider())
    cleanup = {"project": "p", "zone": "z", "provider_generation": 7}
    metadata = {"management_uid": "owner", "capacity_kind": "tpu", "gcp_pending_create": cleanup}
    state.tombstone_record("cell", 2, "new", lambda _: True, metadata=metadata)
    release = context("release", 2, "new")
    with pytest.raises(CapacityProviderError) as error:
        driver.release("cell", release)
    assert error.value.retryable
    with pytest.raises(StaleMutationError):
        driver.release("cell", context("later", 3))
    with pytest.raises(StaleMutationError):
        driver.drain("cell", context("drain", 3))
    with pytest.raises(StaleMutationError):
        driver.apply_capacity("cell", desired(), context("replacement", 3))
    assert state.cell_tombstone("cell")["gcp_pending_create"] == cleanup
    provider.visible = True
    with pytest.raises(CapacityProviderError) as error:
        driver.release("cell", release)
    assert error.value.retryable
    assert state.cell_tombstone("cell")["gcp_pending_create"] == cleanup
    provider.acknowledged = True
    assert driver.release("cell", release).state is CapacityStatus.RELEASED
    assert driver.release("cell", release).state is CapacityStatus.RELEASED
    assert provider.deleted == [("cell-r7", "p", "z")]
    assert provider.deleted_ownership_uids == ["owner"]


def test_definitive_create_refusal_does_not_need_positive_lookup(tmp_path):
    def refused(record):
        raise CapacityProviderError("quota", code=CapacityProviderFailureCode.QUOTA_EXCEEDED)

    _, _, driver = make_driver(tmp_path, FakeProvider(on_ensure=refused))
    with pytest.raises(CapacityProviderError, match="quota"):
        driver.apply_capacity("cell", desired(), context("launch"))
    assert driver.release("cell", context("release", 2)).state is CapacityStatus.RELEASED


@pytest.mark.parametrize("lost_create", [False, True])
def test_foreign_tpu_node_preflight_never_creates_or_settles_a_pending_request(tmp_path, lost_create):
    state = FleetStateStore(LocalBackend(tmp_path / "fleet.json"))
    foreign = not lost_create
    creates = []

    def run(args):
        if "create" in args:
            assert not foreign and state.get("cell").metadata["gcp_pending_create"] is True
            creates.append(args)
            raise TimeoutExpired(args, 5)
        assert "describe" in args
        if "tpu-vm" in args and foreign:
            data = {"state": "READY", "labels": {"eyvan-uid": "foreign"}}
            return CompletedProcess(args, 0, json.dumps(data), "")
        return CompletedProcess(args, 1, "", "NOT_FOUND")

    driver = GcpCapacityDriver(state, tpu_provider=GcloudTpuProvider(runner=run), execution_backend="native-local")
    if lost_create:
        with pytest.raises(CapacityProviderError):
            driver.apply_capacity("cell", desired(), context("launch"))
        foreign = True
    with pytest.raises(CapacityProviderError, match="without its owned queued resource"):
        driver.apply_capacity("cell", desired(), context("launch"))
    assert len(creates) == int(lost_create)
    assert ("gcp_pending_create" in state.get("cell").metadata) is lost_create
    release = context("release", 2, "new")
    if lost_create:
        with pytest.raises(CapacityProviderError, match="unresolved") as pending:
            driver.release("cell", release)
        assert pending.value.retryable
        assert state.get("cell").metadata["gcp_pending_create"] is True
    else:
        assert driver.release("cell", release).state is CapacityStatus.RELEASED
        assert state.get("cell") is None


@pytest.mark.parametrize("kind", ["tpu", "compute"])
@pytest.mark.parametrize("timeout", ["describe", "create"])
def test_only_a_timeout_after_submission_blocks_release(tmp_path, kind, timeout):
    request = desired()
    if kind == "compute":
        request = {**request, "capacity_backend": "gcp-compute", "provider_options": {"machine_type": "n2-standard-8"}}
    describes = 0

    def run(args):
        nonlocal describes
        if "create" in args:
            assert timeout == "create" and state.get("cell").metadata["gcp_pending_create"] is True
            raise TimeoutExpired(args, 5)
        assert "describe" in args
        if "tpu-vm" not in args:
            describes += 1
            if describes == 2 and timeout == "describe":
                raise TimeoutExpired(args, 5)
        return CompletedProcess(args, 1, "", "NOT_FOUND")

    state = FleetStateStore(LocalBackend(tmp_path / "fleet.json"))
    driver = GcpCapacityDriver(
        state,
        tpu_provider=GcloudTpuProvider(runner=run),
        compute_provider=GcloudComputeProvider(runner=run),
        execution_backend="native-local",
    )
    with pytest.raises(CapacityProviderError) as error:
        driver.apply_capacity("cell", request, context("launch"))
    assert isinstance(error.value.__cause__, TimeoutExpired)
    if timeout == "create":
        with pytest.raises(CapacityProviderError, match="unresolved"):
            driver.release("cell", context("release", 2))
        assert state.get("cell").metadata["gcp_pending_create"] is True
    else:
        assert "gcp_pending_create" not in state.get("cell").metadata
        assert driver.release("cell", context("release", 2)).state is CapacityStatus.RELEASED


@pytest.mark.parametrize("kind", ["tpu", "compute"])
@pytest.mark.parametrize("legacy", [False, True])
def test_404_while_create_outstanding_is_retryable_until_owned_delete_confirmed(tmp_path, kind, legacy):
    request = desired()
    if kind == "compute":
        request = {**request, "capacity_backend": "gcp-compute", "provider_options": {"machine_type": "n2-standard-8"}}
    path = tmp_path / "fleet.json"
    state = FleetStateStore(LocalBackend(path))
    lost = FakeProvider(on_ensure=lose_reply)
    driver = GcpCapacityDriver(state, tpu_provider=lost, compute_provider=lost, execution_backend="native-local")
    with pytest.raises(TimeoutError):
        driver.apply_capacity("cell", request, context("launch"))
    original = state.get("cell")
    uid = original.metadata["management_uid"]
    visible_uid = None
    calls = []
    failure = None

    def run(args):
        nonlocal visible_uid
        assert ("instances" if kind == "compute" else "queued-resources") in args
        assert args[args.index("--project") + 1] == original.project
        assert args[args.index("--zone") + 1] == original.zone
        action = "describe" if "describe" in args else "delete"
        assert args[args.index(action) + 1] == original.qr_id
        calls.append(action)
        if action == "delete":
            assert visible_uid == uid
            visible_uid = None
            if failure == "delete":
                return CompletedProcess(args, 1, "", "NOT_FOUND: resource not found")
            if failure == "timeout":
                raise TimeoutExpired(args, 5)
            return CompletedProcess(args, 0, "", "")
        if visible_uid is None:
            return CompletedProcess(args, 1, "", "NOT_FOUND: resource not found")
        data = {"name": original.qr_id, "labels": {"eyvan-uid": visible_uid}, "state": "ACTIVE", "status": "RUNNING"}
        if failure == "describe":
            visible_uid = None
        return CompletedProcess(args, 0, json.dumps(data), "")

    def restart():
        return GcpCapacityDriver(
            FleetStateStore(LocalBackend(path)),
            tpu_provider=GcloudTpuProvider(runner=run),
            compute_provider=GcloudComputeProvider(runner=run),
            execution_backend="native-local",
        )

    first = context("release", 2, "new")
    takeover = context("later", 3, "newer")
    for release in (first, first, takeover):
        with pytest.raises(CapacityProviderError) as error:
            restart().release("cell", release)
        assert error.value.code is CapacityProviderFailureCode.PROVIDER_UNAVAILABLE
        assert error.value.retryable
        pending = state.get("cell")
        assert pending.state is CapacityStatus.DELETING and pending.desired_state == "down"
        assert pending.metadata["management_uid"] == uid
        assert pending.qr_id == original.qr_id and pending.provider_generation == original.provider_generation
        assert PROVIDER_OPERATION_KEY not in pending.metadata
        assert state.cell_tombstone("cell") is None
    assert calls == ["describe"] * 3
    with pytest.raises(CapacityProviderError):
        restart().apply_capacity("cell", {**request, "project": "different"}, context("replace", 4))
    with pytest.raises(StaleMutationError):
        restart().release("cell", first)
    with pytest.raises(StaleMutationError):
        restart().release("cell", context("wrong", 3, "other"))
    assert calls == ["describe"] * 3
    visible_uid = "another-owner"
    with pytest.raises(CapacityProviderError):
        restart().release("cell", takeover)
    assert "delete" not in calls
    if legacy:
        cleanup = {
            "project": original.project,
            "zone": original.zone,
            "provider_generation": original.provider_generation,
        }
        metadata = {"management_uid": uid, "capacity_kind": kind, "gcp_pending_create": cleanup}
        state.tombstone_record("cell", 3, "newer", lambda _: True, metadata=metadata)
        tomb = state.cell_tombstone("cell")
        assert tomb["gcp_pending_create"] == cleanup

    # Neither a transient pre-delete 404 nor a failed/timed-out DELETE
    # followed by absence is an acknowledged delete.
    calls.clear()
    for failure in ("describe", "delete", "timeout"):
        visible_uid = uid
        with pytest.raises(CapacityProviderError) as error:
            restart().release("cell", takeover)
        assert error.value.code is CapacityProviderFailureCode.PROVIDER_UNAVAILABLE
        assert error.value.retryable
        if failure == "describe":
            assert calls == ["describe", "describe"]
        else:
            assert calls.count("delete") == 1
        calls.clear()
        with pytest.raises(CapacityProviderError):
            restart().release("cell", takeover)
        assert calls == ["describe"]
        calls.clear()
        if legacy:
            assert state.cell_tombstone("cell") == tomb
        else:
            pending = state.get("cell")
            assert pending.state is CapacityStatus.DELETING
            assert pending.metadata["gcp_pending_create"] is True
            assert pending.metadata["management_uid"] == uid and pending.qr_id == original.qr_id
            assert PROVIDER_OPERATION_KEY not in pending.metadata
            assert state.cell_tombstone("cell") is None
    failure = None
    visible_uid = uid
    assert restart().release("cell", takeover).state is CapacityStatus.RELEASED
    assert restart().release("cell", takeover).state is CapacityStatus.RELEASED
    assert calls.count("delete") == 1 and visible_uid is None
    assert state.get("cell") is None
    driver.apply_capacity("cell", request, context("replace", 4))
    assert state.get("cell").metadata["management_uid"] != uid
    with pytest.raises(StaleMutationError):
        restart().release("cell", takeover)
    assert calls.count("delete") == 1
