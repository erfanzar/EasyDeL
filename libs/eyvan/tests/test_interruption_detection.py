# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unit tests for worker metadata interruption watcher and GCP TPU maintenance parsing."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from eyvan.capacity.fleet_state import FleetCellRecord
from eyvan.capacity.providers.gcp.queued_resources import (
    GcloudTpuProvider,
    GcpQueuedResourceState,
    GcpTpuNodeState,
    NativeWorkerEndpointMode,
    QueuedResource,
)
from eyvan.worker.runtime.interruption_watcher import (
    CloudInterruptionWatcher,
    probe_aws_interruption,
    probe_azure_interruption,
    probe_gcp_interruption,
)

pytestmark = pytest.mark.fast

NOW = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)


def test_probe_gcp_preempted_and_upcoming_maintenance() -> None:
    def fetch_preempted(url: str, headers: dict[str, str], timeout_s: float, method: str) -> tuple[int, str]:
        assert headers.get("Metadata-Flavor") == "Google"
        if url.endswith("/instance/preempted"):
            return 200, "TRUE"
        return 404, ""

    spot_notice = probe_gcp_interruption(fetch=fetch_preempted, now=NOW)
    assert spot_notice is not None
    assert spot_notice.kind == "spot_preemption"
    assert spot_notice.source == "worker_metadata"
    assert spot_notice.notice_window_s == 30

    window_start = (NOW + timedelta(minutes=8)).isoformat().replace("+00:00", "Z")

    def fetch_upcoming(url: str, headers: dict[str, str], timeout_s: float, method: str) -> tuple[int, str]:
        if url.endswith("/instance/preempted"):
            return 200, "FALSE"
        if url.endswith("/instance/maintenance-event"):
            return 200, "NONE"
        if url.endswith("/instance/upcoming-maintenance"):
            return 200, f"maintenance-status PENDING\ntype SCHEDULED\nwindow-start-time {window_start}\n"
        return 404, ""

    maint_notice = probe_gcp_interruption(fetch=fetch_upcoming, now=NOW)
    assert maint_notice is not None
    assert maint_notice.kind == "scheduled_maintenance"
    assert maint_notice.notice_window_s == 480
    assert maint_notice.deadline_at is not None


def test_probe_aws_and_azure_interruptions() -> None:
    deadline_iso = (NOW + timedelta(seconds=120)).isoformat().replace("+00:00", "Z")

    def fetch_aws(url: str, headers: dict[str, str], timeout_s: float, method: str) -> tuple[int, str]:
        if url.endswith("/api/token") and method == "PUT":
            return 200, "imdsv2-tok"
        if url.endswith("/spot/instance-action"):
            assert headers.get("X-aws-ec2-metadata-token") == "imdsv2-tok"
            return 200, f'{{"action": "terminate", "time": "{deadline_iso}"}}'
        return 404, ""

    aws_notice = probe_aws_interruption(fetch=fetch_aws, now=NOW)
    assert aws_notice is not None
    assert aws_notice.kind == "spot_preemption"
    assert aws_notice.notice_window_s == 120

    def fetch_azure(url: str, headers: dict[str, str], timeout_s: float, method: str) -> tuple[int, str]:
        assert headers.get("Metadata") == "true"
        return 200, f'{{"Events": [{{"EventType": "Preempt", "NotBefore": "{deadline_iso}"}}]}}'

    azure_notice = probe_azure_interruption(fetch=fetch_azure, now=NOW)
    assert azure_notice is not None
    assert azure_notice.kind == "spot_preemption"
    assert azure_notice.notice_window_s == 120


def test_cloud_interruption_watcher_deduplicates_identical_notices(monkeypatch: pytest.MonkeyPatch) -> None:
    posted: list[dict[str, object]] = []

    def fake_post(**kwargs) -> bool:
        posted.append(kwargs["notice"].to_payload())
        return True

    monkeypatch.setattr("eyvan.worker.runtime.interruption_watcher.post_interruption_notice", fake_post)

    def fetch_preempted(url: str, headers: dict[str, str], timeout_s: float, method: str) -> tuple[int, str]:
        if url.endswith("/instance/preempted"):
            return 200, "TRUE"
        return 404, ""

    watcher = CloudInterruptionWatcher(
        control_plane_url="http://127.0.0.1:8080",
        workload_id="wl-rep-1",
        workload_token="tok-1",
        providers=("gcp",),
        fetch=fetch_preempted,
    )
    assert watcher.poll_once() is not None
    assert watcher.poll_once() is not None
    assert len(posted) == 1
    assert posted[0]["kind"] == "spot_preemption"


def test_gcp_tpu_provider_extracts_maintenance_and_health_interruption_notices() -> None:
    cell = FleetCellRecord(
        name="tpu-cell-1",
        project="demo-proj",
        zone="us-central2-b",
        accelerator_type="v6e-8",
        capacity_class="spot",
    )
    future_ts = (datetime.now(UTC) + timedelta(minutes=10)).isoformat().replace("+00:00", "Z")
    node_payload = {
        "state": "READY",
        "health": "HEALTHY",
        "networkEndpoints": [{"ipAddress": "10.0.0.5"}],
        "upcomingMaintenance": {
            "maintenanceStatus": "PENDING",
            "type": "SCHEDULED",
            "windowStartTime": future_ts,
        },
    }
    obs = GcloudTpuProvider._observe_node(
        "tpu-node-1",
        node_payload,
        cell,
        endpoint_mode=NativeWorkerEndpointMode.PRIVATE,
    )
    assert obs.state is GcpTpuNodeState.READY
    assert obs.health == "HEALTHY"
    assert obs.upcoming_maintenance is not None

    qr = QueuedResource(
        qr_id="qr-1",
        state=GcpQueuedResourceState.ACTIVE,
        node_ids=("tpu-node-1",),
        accelerator_type="v6e-8",
        raw={},
    )
    notice = GcloudTpuProvider._extract_interruption_notice(qr, [obs])
    assert notice is not None
    assert notice["kind"] == "scheduled_maintenance"
    assert notice["source"] == "provider_poll"
    assert isinstance(notice["notice_window_s"], int) and 500 <= notice["notice_window_s"] <= 660

    # UNHEALTHY_MAINTENANCE without upcomingMaintenance still triggers scheduled_maintenance.
    obs_unhealthy = GcloudTpuProvider._observe_node(
        "tpu-node-2",
        {"state": "READY", "health": "UNHEALTHY_MAINTENANCE", "networkEndpoints": [{"ipAddress": "10.0.0.6"}]},
        cell,
        endpoint_mode=NativeWorkerEndpointMode.PRIVATE,
    )
    notice_unhealthy = GcloudTpuProvider._extract_interruption_notice(qr, [obs_unhealthy])
    assert notice_unhealthy is not None
    assert notice_unhealthy["kind"] == "scheduled_maintenance"
    assert notice_unhealthy["notice_window_s"] == 300

    # Transient health=TIMEOUT on a READY TPU (common during large model loads / XLA compile)
    # must NOT emit an immediate interruption notice.
    obs_timeout = GcloudTpuProvider._observe_node(
        "tpu-node-3",
        {"state": "READY", "health": "TIMEOUT", "networkEndpoints": [{"ipAddress": "10.0.0.7"}]},
        cell,
        endpoint_mode=NativeWorkerEndpointMode.PRIVATE,
    )
    assert GcloudTpuProvider._extract_interruption_notice(qr, [obs_timeout]) is None

    # SUSPENDING queued resource triggers immediate spot_preemption notice.
    qr_suspending = QueuedResource(
        qr_id="qr-1",
        state=GcpQueuedResourceState.SUSPENDING,
        node_ids=("tpu-node-1",),
        accelerator_type="v6e-8",
        raw={},
    )
    notice_susp = GcloudTpuProvider._extract_interruption_notice(qr_suspending, [obs])
    assert notice_susp is not None
    assert notice_susp["kind"] == "spot_preemption"
    assert notice_susp["notice_window_s"] == 0
