# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for bounded provider diagnostics exposed to Eyvan users."""

from __future__ import annotations

import json
import logging

import pytest

from eyvan.capacity.audit import CapacityLifecycleEvent, CapacityLifecycleLogger
from eyvan.records import CellRecord, ResourceVector
from eyvan.server.service.provider_diagnostics import safe_provider_diagnostic


def test_safe_provider_diagnostic_extracts_gcloud_message_from_operation_transcript() -> None:
    raw = (
        "Create request issued for: [cell-r1]\\n"
        "Waiting for operation [projects/project-a/locations/us-east5-a/operations/operation-1] to complete...\\n"
        "................................................................................................................................failed.\\n"
        "ERROR: (gcloud.compute.tpus.queued-resources.create) {\\n"
        '  "code": 7,\\n'
        '  "message": "User does not have permission to submit requests into this queue for accelerator type '
        '\\"v6e-16\\" in location us-east5-a. [EID: 0x1]"\\n'
        "}\\n"
    )

    assert safe_provider_diagnostic(raw) == (
        'User does not have permission to submit requests into this queue for accelerator type "v6e-16" '
        "in location us-east5-a. [EID: 0x1]"
    )


def test_safe_provider_diagnostic_keeps_a_single_line_queue_admission_message() -> None:
    assert safe_provider_diagnostic("GCP queued-resource admission denied") == "GCP queued-resource admission denied"


@pytest.mark.parametrize("marker", ("error:", "Error:", "ERROR:"))
def test_safe_provider_diagnostic_matches_the_error_marker_case_insensitively(marker: str) -> None:
    diagnostic = f"{marker} (gcloud.tpus.queued-resources.create) capacity request was rejected by zone policy"
    raw = f"Create request issued for: [cell-r1]\n{diagnostic}"

    assert safe_provider_diagnostic(raw) == diagnostic


@pytest.mark.parametrize(
    "line",
    (
        "Compute instance creation failed: ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS The zone "
        "'projects/p/zones/us-central1-a' does not have enough resources available to fulfill the request.",
        "Quota exceeded for quota metric 'TPUV5sPreemptiblePodPerProjectPerRegionForTPUAPI'",
        "Compute instance was reclaimed by the provider (Spot preemption)",
    ),
)
def test_stockout_quota_and_preemption_causes_reach_the_user_verbatim(line: str) -> None:
    """Preserve Compute stockout, quota and preemption diagnostics rather than replace them with generic guidance."""

    assert safe_provider_diagnostic(f"some progress noise\n{line}\n") == line


def test_an_unreachable_agent_is_not_reported_as_a_provider_rejection() -> None:
    raw = "the cell agent could not be reached: [Errno 61] Connection refused"

    assert safe_provider_diagnostic(raw) == raw


def test_capacity_audit_redacts_reason_before_log_and_jsonl(tmp_path, caplog) -> None:
    sink = tmp_path / "capacity.jsonl"
    audit = CapacityLifecycleLogger(logging.getLogger("eyvan.test.audit"), sink_path=str(sink))
    cell = CellRecord(
        id="cell-a",
        provider="gcp",
        provider_project="gcp-project-a",
        region="us-central2",
        zone="us-central2-b",
        capacity=ResourceVector(tpu=8),
        allocatable=ResourceVector(tpu=8),
        accelerator_type="v5p-8",
    )
    reason = "eyvs1.synthetic.capability Authorization: Bearer synthetic-review-canary"
    try:
        audit.event(CapacityLifecycleEvent.UNHEALTHY, cell, reason=reason)
    finally:
        audit.close()
    record = json.loads(sink.read_text(encoding="utf-8"))
    assert record["reason"] == "<redacted secret> Authorization: Bearer <redacted>"
    for text in (record["message"], caplog.text):
        assert record["reason"] in text and "synthetic" not in text
