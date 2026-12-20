# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Offline, transport-free allocation and fencing checks."""

from dataclasses import replace
from pathlib import Path

import pytest

from eyvan._internal.json_types import JsonObject
from eyvan.capacity import CapacityStatus as Status
from eyvan.capacity.drivers.base import (
    CapacityDriver,
    CapacityProviderError,
    CapacityProviderFailureCode,
    MutationContext,
    StaleMutationError,
)
from eyvan.capacity.drivers.registry import DEFAULT_CAPACITY_BACKENDS, CapacityBackendRegistry, validate_provider_plugin
from eyvan.capacity.drivers.slurm import SlurmJob, SlurmPlugin, SlurmProfile, SlurmRequest, SlurmState
from eyvan.capacity.fleet_state import FleetCellRecord, FleetStateStore, LocalBackend
from eyvan.config import EyvanSettings

OPTIONS: JsonObject = {
    "site": "lab",
    "profile": "worker-v1",
    "cluster": "test",
    "account": "research",
    "partition": "gpu",
    "qos": "normal",
    "node_count": 1,
    "gpu_count": 8,
    "time_limit_minutes": 60,
}
DESIRED: JsonObject = {
    "provider": "slurm",
    "capacity_backend": "slurm",
    "executor": "eyvan-native",
    "capacity_class": "on-demand",
    "accelerator_type": "a3-highgpu-8g",
    "provider_options": OPTIONS,
}
PROFILE = SlurmProfile.model_validate({**OPTIONS, "accelerator_type": DESIRED["accelerator_type"]})
APPLY = MutationContext("apply", 2, "f2")
POLL = MutationContext("poll", 2, "f2")
RELEASE = MutationContext("release", 3, "f3")
ENDPOINT = "https://worker.example:8000"


class Site:
    def __init__(self) -> None:
        self.submissions: list[SlurmRequest] = []
        self.cancellations: list[tuple[SlurmRequest, str]] = []
        self.job: SlurmJob | None = None

    def submit(self, request: SlurmRequest) -> SlurmJob:
        self.submissions.append(request)
        self.job = SlurmJob(request, "42", SlurmState.SCHEDULED)
        return self.job

    def lookup(self, request: SlurmRequest) -> SlurmJob | None:
        return self.job

    def cancel(self, request: SlurmRequest, job_id: str) -> SlurmJob | None:
        self.cancellations.append((request, job_id))
        if self.job and self.job.request == request and self.job.job_id == job_id:
            self.job = replace(self.job, state=SlurmState.CANCELLED)
            return self.job
        return None


def driver(path: Path, site: Site, profile: SlurmProfile = PROFILE) -> CapacityDriver:
    registry = CapacityBackendRegistry()
    registry.register("slurm", SlurmPlugin(profile, site).create)
    store = FleetStateStore(LocalBackend(path / "fleet.json"))
    return registry.create("slurm", state=store, settings=EyvanSettings())


def test_opt_in_schedule_worker_and_preemption(tmp_path: Path) -> None:
    assert "slurm" not in DEFAULT_CAPACITY_BACKENDS.names()
    site = Site()
    plugin = validate_provider_plugin(SlurmPlugin(PROFILE, site), name="test", value="lab:plugin")
    assert plugin.backend_names == ("slurm",)
    d = driver(tmp_path, site)
    assert d.capabilities().max_gang_replicas == 1
    assert d.observe("a").state is Status.ABSENT
    assert d.apply_capacity("a", DESIRED, APPLY).state is Status.WAITING
    assert site.job
    site.job = replace(site.job, state=SlurmState.RUNNING)
    assert d.reconcile("a", POLL).state is Status.EXECUTION_CONNECTING
    site.job = replace(site.job, verified_worker_endpoint=ENDPOINT)
    obs = d.reconcile("a", POLL)
    assert obs.state is Status.HEALTHY and obs.execution_endpoint == ENDPOINT
    site.job = replace(site.job, state=SlurmState.PREEMPTED)
    obs = driver(tmp_path, site).reconcile("a", POLL)
    assert obs.state is Status.NEEDS_RECREATE and obs.execution_endpoint is None
    assert obs.failure_code is CapacityProviderFailureCode.PREEMPTED
    assert d.release("a", RELEASE).state is Status.RELEASED
    assert not site.cancellations


@pytest.mark.parametrize("missing", list(OPTIONS))
def test_missing_options_rejected(tmp_path: Path, missing: str) -> None:
    site = Site()
    options = OPTIONS.copy()
    del options[missing]
    with pytest.raises(ValueError):
        driver(tmp_path, site).apply_capacity("a", {**DESIRED, "provider_options": options}, APPLY)
    assert not site.submissions


@pytest.mark.parametrize(
    "change",
    [
        {"site": "other"},
        {"profile": "worker-v2"},
        {"cluster": ""},
        {"account": "bad\nname"},
        {"partition": "gpu; extra"},
        {"qos": "-bad"},
        {"node_count": 2},
        {"node_count": True},
        {"gpu_count": 1},
        {"gpu_count": 8.0},
        {"gpu_type": "a2-highgpu-1g"},
        {"time_limit_minutes": 0},
        {"time_limit_minutes": 61},
        {"script": "inline"},
        {"worker_endpoint": ENDPOINT},
    ],
)
def test_bad_options_rejected(tmp_path: Path, change: JsonObject) -> None:
    site = Site()
    with pytest.raises(ValueError):
        driver(tmp_path, site).apply_capacity("a", {**DESIRED, "provider_options": {**OPTIONS, **change}}, APPLY)
    assert not site.submissions


@pytest.mark.parametrize(
    "change",
    [
        {"provider": "other"},
        {"capacity_backend": "other"},
        {"executor": "other"},
        {"capacity_class": "spot"},
        {"accelerator_type": "unknown"},
        {"accelerator_type": "cpu"},
        {"worker_count": 2},
        {"capacity": {"gpu": 1}},
        {"script": "inline"},
        {"provider_config": OPTIONS},
        {"gpu_count": 1},
    ],
)
def test_bad_desired_rejected(tmp_path: Path, change: JsonObject) -> None:
    site = Site()
    with pytest.raises(ValueError):
        driver(tmp_path, site).apply_capacity("a", {**DESIRED, **change}, APPLY)
    assert not site.submissions


def test_lost_submit_persists_intent_and_never_resubmits(tmp_path: Path) -> None:
    store = FleetStateStore(LocalBackend(tmp_path / "fleet.json"))

    class LostReply(Site):
        def submit(self, request: SlurmRequest) -> SlurmJob:
            record = store.get("a")
            assert record and record.metadata["slurm_request"] == request.model_dump()
            super().submit(request)
            raise TimeoutError

    site = LostReply()
    with pytest.raises(CapacityProviderError) as exc:
        driver(tmp_path, site).apply_capacity("a", DESIRED, APPLY)
    assert exc.value.retryable
    original = site.job
    assert original
    site.job = None
    d = driver(tmp_path, site)
    assert d.apply_capacity("a", DESIRED, APPLY).state is Status.UNAVAILABLE
    assert d.apply_capacity("a", DESIRED, replace(APPLY, idempotency_key="retry")).state is Status.UNAVAILABLE
    mismatch = original.request.model_copy(update={"ownership_id": "0" * 32})
    site.job = replace(original, request=mismatch, state=SlurmState.RUNNING, verified_worker_endpoint=ENDPOINT)
    assert d.observe("a").execution_endpoint is None
    assert d.release("a", RELEASE).state is Status.DELETING
    assert not site.cancellations
    site.job = original
    assert driver(tmp_path, site).reconcile("a", RELEASE).state is Status.RELEASED
    assert site.cancellations == [(original.request, original.job_id)]
    assert site.submissions == [original.request]


@pytest.mark.parametrize("fault", ["job_id", "owner", "profile", "missing", "invalid_id"])
def test_positive_evidence_required_on_restart(tmp_path: Path, fault: str) -> None:
    site = Site()
    driver(tmp_path, site).apply_capacity("a", DESIRED, APPLY)
    original = site.job
    assert original
    job = replace(original, state=SlurmState.RUNNING, verified_worker_endpoint=ENDPOINT)
    if fault == "profile":
        changed = PROFILE.model_copy(update={"cluster": "different"})
        job = replace(job, request=job.request.model_copy(update={"profile": changed}))
    elif fault == "owner":
        job = replace(job, request=job.request.model_copy(update={"ownership_id": "0" * 32}))
    elif fault in {"job_id", "invalid_id"}:
        job = replace(job, job_id="43" if fault == "job_id" else " ")
    site.job = None if fault == "missing" else job
    d = driver(tmp_path, site)
    obs = d.observe("a")
    assert obs.execution_endpoint is None and obs.metadata["slurm_job_id"] == "42"
    assert d.release("a", RELEASE).state is Status.DELETING
    assert driver(tmp_path, site).reconcile("a", RELEASE).state is Status.DELETING
    assert not site.cancellations
    assert len(site.submissions) == 1
    site.job = original
    assert d.release("a", RELEASE).state is Status.RELEASED


def test_drain_replay_fences_and_new_owner_after_release(tmp_path: Path) -> None:
    site = Site()
    d = driver(tmp_path, site)
    d.apply_capacity("a", DESIRED, APPLY)
    assert d.apply_capacity("a", DESIRED, APPLY).state is Status.WAITING
    for bad in (replace(APPLY, generation=1), replace(APPLY, fencing_token="foreign")):
        with pytest.raises(StaleMutationError):
            d.apply_capacity("a", DESIRED, bad)
        for action in (d.drain, d.release, d.reconcile):
            with pytest.raises(StaleMutationError):
                action("a", bad)
    with pytest.raises(StaleMutationError):
        d.apply_capacity("a", DESIRED, RELEASE)
    with pytest.raises(ValueError):
        d.apply_capacity("a", {**DESIRED, "provider_options": {**OPTIONS, "account": "other"}}, APPLY)
    with pytest.raises(StaleMutationError):
        driver(tmp_path, site, PROFILE.model_copy(update={"account": "other"})).release("a", RELEASE)
    assert d.drain("a", POLL).state is Status.DRAINING
    assert d.drain("a", POLL).state is Status.DRAINING
    assert d.observe("a").execution_endpoint is None
    assert not site.cancellations
    with pytest.raises(StaleMutationError):
        d.apply_capacity("a", DESIRED, APPLY)
    assert d.release("a", POLL).state is Status.RELEASED
    assert d.release("a", POLL).state is Status.RELEASED
    assert len(site.cancellations) == 1
    with pytest.raises(StaleMutationError):
        d.apply_capacity("a", DESIRED, APPLY)
    d.apply_capacity("a", DESIRED, RELEASE)
    first, second = site.submissions
    assert first.ownership_id != second.ownership_id
    with pytest.raises(StaleMutationError):
        d.release("a", POLL)


@pytest.mark.parametrize("fault", ["timeout", "pending", "mismatch", "reused_id"])
def test_uncertain_cancel_stays_deleting_until_confirmed(tmp_path: Path, fault: str) -> None:
    class DelayedSite(Site):
        def cancel(self, request: SlurmRequest, job_id: str) -> SlurmJob | None:
            record = FleetStateStore(LocalBackend(tmp_path / "fleet.json")).get("a")
            assert record and record.state is Status.DELETING and record.metadata["slurm_job_id"] == job_id
            assert self.job
            if fault == "timeout":
                raise TimeoutError
            if fault == "pending":
                return self.job
            if fault == "mismatch":
                return replace(self.job, state=SlurmState.CANCELLED, job_id="43")
            self.job = replace(self.job, request=request.model_copy(update={"ownership_id": "0" * 32}))
            return super().cancel(request, job_id)

    site = DelayedSite()
    d = driver(tmp_path, site)
    d.apply_capacity("a", DESIRED, APPLY)
    original = site.job
    assert original
    assert d.release("a", RELEASE).state is Status.DELETING
    assert site.job and site.job.state is SlurmState.SCHEDULED
    d = driver(tmp_path, site)
    assert d.observe("a").state is Status.DELETING
    with pytest.raises(StaleMutationError):
        d.drain("a", RELEASE)
    with pytest.raises(StaleMutationError):
        d.reconcile("a", POLL)
    site.job = replace(original, state=SlurmState.CANCELLED)
    assert d.reconcile("a", RELEASE).state is Status.RELEASED
    assert d.observe("a").state is Status.ABSENT


@pytest.mark.parametrize("fault", ["lease", "fence", "job_id"])
def test_revalidate_after_lookup_before_cancel(tmp_path: Path, fault: str, monkeypatch: pytest.MonkeyPatch) -> None:
    store = FleetStateStore(LocalBackend(tmp_path / "fleet.json"))

    class RacingSite(Site):
        def lookup(self, request: SlurmRequest) -> SlurmJob | None:
            def takeover(current: FleetCellRecord) -> None:
                if fault == "fence":
                    current.fencing_token = "replacement"
                else:
                    current.metadata["slurm_job_id"] = "43"

            if fault == "lease":
                monkeypatch.setattr(FleetStateStore, "lease_holder", lambda self: "other")
            else:
                store.mutate_record("a", takeover)
            return self.job

    site = RacingSite()
    d = driver(tmp_path, site)
    d.apply_capacity("a", DESIRED, APPLY)
    with pytest.raises(StaleMutationError):
        d.release("a", RELEASE)
    assert not site.cancellations
    record = store.get("a")
    assert record and record.state is Status.DELETING


def test_running_never_reuses_endpoint_after_timeout_or_bad_attestation(tmp_path: Path) -> None:
    class UnavailableSite(Site):
        def lookup(self, request: SlurmRequest) -> SlurmJob | None:
            raise TimeoutError

    site = Site()
    d = driver(tmp_path, site)
    d.apply_capacity("a", DESIRED, APPLY)
    assert site.job
    site.job = replace(site.job, state=SlurmState.RUNNING, verified_worker_endpoint=ENDPOINT)
    assert d.observe("a").execution_endpoint == ENDPOINT
    for invalid in (None, " ", "file:///worker", "https://user@worker:443", "http://worker:65536"):
        site.job = replace(site.job, verified_worker_endpoint=invalid)
        assert d.observe("a").execution_endpoint is None
    obs = driver(tmp_path, UnavailableSite()).observe("a")
    assert obs.failure_code is CapacityProviderFailureCode.PROVIDER_UNAVAILABLE and obs.execution_endpoint is None
    site.job = replace(site.job, state=SlurmState.TIMEOUT)
    obs = d.observe("a")
    assert obs.state is Status.NEEDS_RECREATE and "timeout" in obs.detail


def test_terminal_evidence_cannot_be_undone_by_an_old_running_report(tmp_path: Path) -> None:
    site = Site()
    d = driver(tmp_path, site)
    d.apply_capacity("a", DESIRED, APPLY)
    assert site.job
    site.job = replace(site.job, state=SlurmState.COMPLETED)
    assert d.observe("a").state is Status.NEEDS_RECREATE
    site.job = replace(site.job, state=SlurmState.RUNNING, verified_worker_endpoint=ENDPOINT)
    restarted = driver(tmp_path, site)
    assert restarted.observe("a").execution_endpoint is None
    assert restarted.release("a", RELEASE).state is Status.DELETING
    assert not site.cancellations


def test_missing_durable_job_binding_is_not_pending_submit(tmp_path: Path) -> None:
    site = Site()
    d = driver(tmp_path, site)
    d.apply_capacity("a", DESIRED, APPLY)

    def damage(record: FleetCellRecord) -> None:
        del record.metadata["slurm_job_id"]

    FleetStateStore(LocalBackend(tmp_path / "fleet.json")).mutate_record("a", damage)
    assert site.job
    site.job = replace(site.job, job_id="replacement")
    with pytest.raises(StaleMutationError):
        driver(tmp_path, site).release("a", RELEASE)
    assert not site.cancellations
