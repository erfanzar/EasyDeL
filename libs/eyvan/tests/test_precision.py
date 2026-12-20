# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import pytest
from pydantic import ValidationError

from eyvan.domain.precision import PrecisionEvidence, PrecisionMatrix, PrecisionTarget

pytestmark = pytest.mark.fast


@pytest.fixture
def target() -> PrecisionTarget:
    return PrecisionTarget(
        model="example/tiny",
        model_revision="v1.0",
        runtime_revision="build_1",
        trainer="sft",
        accelerator_type="v6e-8",
        backend="pallas",
        kernel="dot",
        weight_dtype="int8",
        activation_dtype="bf16",
        kv_dtype="none",
        mode="standard",
        parameters=1000,
        hidden_size=16,
        num_layers=2,
        sequence_length=32,
        global_batch_size=8,
    )


@pytest.fixture
def record(target: PrecisionTarget) -> PrecisionEvidence:
    return PrecisionEvidence(
        org_id="org",
        project_id="project",
        target=target,
        status="native_verified",
        evidence_sha256="a" * 64,
        selected_backend="pallas",
        selected_kernel="dot",
    )


def test_scoped_exact_lookup(record: PrecisionEvidence):
    other = record.model_copy(update={"project_id": "other", "evidence_sha256": "b" * 64})
    matrix = PrecisionMatrix(iter([record, other]))
    assert matrix.lookup("org", "project", record.target) == {
        "status": "native_verified",
        "evidence_sha256": "a" * 64,
        "selected_backend": "pallas",
        "selected_kernel": "dot",
    }
    assert matrix.lookup("org", "other", record.target)["evidence_sha256"] == "b" * 64
    assert matrix.lookup("other", "project", record.target) == {"status": "unverified"}
    assert matrix.lookup("org", "unknown", record.target) == {"status": "unverified"}
    assert PrecisionMatrix().lookup("org", "project", record.target) == {"status": "unverified"}
    with pytest.raises(ValueError, match="duplicate"):
        PrecisionMatrix([record, record.model_copy(update={"status": "fallback"})])


@pytest.mark.parametrize(
    "change",
    [
        {"model_revision": "v1.1"},
        {"runtime_revision": "build_2"},
        {"hidden_size": 32},
        {"parameters": 1001},
        {"num_layers": 3},
        {"global_batch_size": 16},
        {"sequence_length": 64},
        {"weight_dtype": "int4"},
        {"activation_dtype": "fp16"},
        {"kv_dtype": "int8"},
        {"accelerator_type": "v6e-4"},
        {"backend": "xla"},
        {"kernel": "Dot"},
        {"trainer": "inference"},
        {"mode": "qat"},
        {"model": "tiny"},
    ],
)
def test_no_partial_or_hardware_fallback(record: PrecisionEvidence, change):
    changed = record.target.model_copy(update=change)
    assert PrecisionMatrix([record]).lookup("org", "project", changed) == {"status": "unverified"}


@pytest.mark.parametrize(
    "change",
    [
        {"org_id": "spoof"},
        {"status": "native_verified"},
        {"selected_kernel": "spoof"},
        {"backend": "a/b"},
        {"kernel": ""},
        {"model": "a" * 129},
        {"runtime_revision": "\u03b1"},
        {"activation_dtype": "bf16\n"},
        {"parameters": True},
        {"parameters": 10**15 + 1},
        {"hidden_size": "16"},
        {"num_layers": 10**6 + 1},
        {"global_batch_size": 0},
        {"sequence_length": 10**7 + 1},
        {"trainer": "unknown"},
        {"mode": "simulated"},
    ],
)
def test_invalid_target(target: PrecisionTarget, change):
    with pytest.raises(ValidationError):
        PrecisionTarget.model_validate(target.model_dump() | change)


@pytest.mark.parametrize(
    "change",
    [
        {"selected_backend": "xla"},
        {"selected_kernel": "other"},
        {"evidence_sha256": "A" * 64},
        {"evidence_sha256": "a" * 63},
        {"status": "unverified"},
        {"reviewed": True},
        {"throughput": float("inf")},
        {"quality": float("nan")},
        {"peak_memory_bytes": -1},
    ],
)
def test_invalid_evidence(record: PrecisionEvidence, change):
    with pytest.raises(ValidationError):
        PrecisionEvidence.model_validate(record.model_dump() | change)


def test_no_validation_bypass(record: PrecisionEvidence):
    with pytest.raises(ValidationError):
        record.target.hidden_size = 1
    with pytest.raises(ValidationError):
        record.status = "fallback"
    with pytest.raises(ValidationError):
        PrecisionMatrix([record.model_copy(update={"selected_kernel": "other"})])
    with pytest.raises(ValidationError):
        PrecisionMatrix([record.model_copy(update={"target": record.target.model_copy(update={"parameters": True})})])


@pytest.mark.parametrize("status", ["unsupported", "fallback", "simulated"])
def test_measurements_never_promote_status(record: PrecisionEvidence, status):
    measurements = {"throughput": 23.5, "benchmark": "tiny", "quality": 0.0, "baseline": 0.7, "peak_memory_bytes": 45}
    entry = record.model_copy(update={"status": status, "selected_backend": "xla", **measurements})
    result = PrecisionMatrix([entry]).lookup("org", "project", record.target)
    assert result == {
        "status": status,
        "selected_backend": "xla",
        "selected_kernel": "dot",
        "evidence_sha256": record.evidence_sha256,
        **measurements,
    }


def test_qat_simulation_does_not_verify_inference(record: PrecisionEvidence):
    qat = record.target.model_copy(update={"mode": "qat"})
    with pytest.raises(ValidationError):
        PrecisionMatrix([record.model_copy(update={"target": qat})])
    matrix = PrecisionMatrix([record.model_copy(update={"target": qat, "status": "simulated"})])
    assert matrix.lookup("org", "project", qat)["status"] == "simulated"
    inference = record.target.model_copy(update={"trainer": "inference"})
    assert matrix.lookup("org", "project", inference) == {"status": "unverified"}
