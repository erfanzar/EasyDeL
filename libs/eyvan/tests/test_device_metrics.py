# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Host-only tests. All platform reads are replaced, including on failure paths."""

import subprocess
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from eyvan.worker import device_metrics as dm

NOW = datetime(2026, 1, 1, tzinfo=UTC)
GPU = dm.DeviceScope(
    cell_id="cell", host_id="h0", platform="gpu", device_id="0", lease_id="l", workload_id="w", workload_generation=1
)
TPU = GPU.model_copy(update={"platform": "tpu"})
CPU = dm.DeviceScope(
    cell_id="cell",
    host_id="h0",
    platform="cpu",
    device_id="0",
    lease_id=None,
    workload_id=None,
    workload_generation=None,
)


@pytest.fixture(autouse=True)
def fake_sources(monkeypatch):
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        assert 0 < kwargs["timeout"] <= 2
        assert argv[0] == "nvidia-smi"
        return subprocess.CompletedProcess(
            argv, 0, stdout="1, N/A, 4096, 0, N/A, 37, 0x0, N/A\n0, 3, 10, 52, 4.5, 65, 0x4, 2\n"
        )

    monkeypatch.setattr(dm.subprocess, "run", run)
    monkeypatch.setattr(dm, "_cpu_times", lambda: {"0": (30, 100)})
    monkeypatch.setattr(dm, "_now", lambda: NOW)
    monkeypatch.setattr(dm.time, "monotonic", lambda: 10.0)
    return calls


def test_mixed_devices_query_once_and_round_trip(fake_sources):
    second = GPU.model_copy(update={"device_id": "1"})
    snapshot = dm.TpuSnapshot(scope=TPU, sampled_at=NOW, bytes_in_use=0, bytes_limit=8192, duty_cycle_percent=31.5)
    gpu, cpu, tpu, other = dm.DeviceSampler().collect([GPU, CPU, TPU, second], tpu_snapshots=[snapshot])
    assert len(fake_sources) == 1
    assert gpu.available and gpu.source == "nvidia-smi" and gpu.sampled_at == NOW
    assert (gpu.hbm_used_bytes, gpu.hbm_total_bytes) == (3 << 20, 10 << 20)
    assert (gpu.duty_cycle_percent, gpu.power_watts, gpu.temperature_celsius) == (52, 4.5, 65)
    assert gpu.throttled and gpu.errors == 2 and not gpu.reasons
    assert other.hbm_used_bytes is None and other.reasons["hbm_used_bytes"] == "unsupported"
    assert other.duty_cycle_percent == 0 and other.throttled is False
    assert tpu.hbm_used_bytes == 0 and tpu.duty_cycle_percent == 31.5
    assert tpu.temperature_celsius is None and tpu.reasons["temperature_celsius"] == "unsupported"
    assert cpu.available and cpu.duty_cycle_percent is None and cpu.lease_id is None
    for sample in (gpu, cpu, tpu, other):
        assert dm.DeviceSample.model_validate_json(sample.model_dump_json()) == sample
        assert sample.units["hbm_total_bytes"] == "bytes"
        assert "occupancy" not in sample.model_dump()


def test_invalid_counter_does_not_hide_unsupported_or_idle(monkeypatch):
    monkeypatch.setattr(dm, "_gpu_rows", lambda: {"0": ["20", "10", "nan", "N/A", "30", "0x1", "0"]})
    sample = dm.DeviceSampler().collect([GPU])[0]
    assert sample.reasons == {"hbm_used_bytes": "invalid", "duty_cycle_percent": "invalid", "power_watts": "unsupported"}
    assert sample.throttled is False


@pytest.mark.parametrize("delta", [-60, 1])
def test_expired_or_future_tpu_counters_not_retimestamped(delta):
    old = dm.TpuSnapshot(scope=TPU, sampled_at=NOW + timedelta(seconds=delta), bytes_in_use=20)
    (sample,) = dm.DeviceSampler().collect([TPU], tpu_snapshots=[old])
    assert sample.hbm_used_bytes is None and sample.available is None
    assert set(sample.reasons.values()) == {"stale"}


@pytest.mark.parametrize("change", [{"lease_id": "next"}, {"workload_generation": 2}, {"host_id": "other"}])
def test_no_cross_scope_replay(change):
    previous = dm.TpuSnapshot(scope=TPU, sampled_at=NOW, bytes_in_use=20)
    (sample,) = dm.DeviceSampler().collect([TPU.model_copy(update=change)], tpu_snapshots=[previous])
    assert sample.hbm_used_bytes is None and sample.reasons["available"] == "no_snapshot"


def test_rate_limit_restart_and_turnover(monkeypatch, fake_sources):
    sampler = dm.DeviceSampler()
    sampler.collect([CPU, GPU])
    assert not sampler.collect([CPU, GPU]) and len(fake_sources) == 1
    monkeypatch.setattr(dm, "_cpu_times", lambda: {"0": (40, 140)})
    monkeypatch.setattr(dm.time, "monotonic", lambda: 20.0)
    assert sampler.collect([CPU])[0].duty_cycle_percent == 25
    assert dm.DeviceSampler().collect([CPU])[0].duty_cycle_percent is None
    monkeypatch.setattr(dm.time, "monotonic", lambda: 30.0)
    monkeypatch.setattr(dm, "_cpu_times", lambda: {"0": (45, 150)})
    leased = GPU.model_copy(update={"platform": "cpu"})
    assert sampler.collect([leased])[0].duty_cycle_percent is None
    with pytest.raises(ValueError):
        sampler.collect([GPU] * 10000)


@pytest.mark.parametrize("interval", [60, 600, 605])
def test_cpu_delta_survives_slow_polling_without_extending_tpu_freshness(monkeypatch, interval):
    sampler = dm.DeviceSampler()
    cpu = GPU.model_copy(update={"platform": "cpu"})
    snapshot = dm.TpuSnapshot(scope=TPU, sampled_at=NOW, bytes_in_use=20)
    assert sampler.collect([cpu, TPU], tpu_snapshots=[snapshot])[0].duty_cycle_percent is None
    later = NOW + timedelta(seconds=interval)
    monkeypatch.setattr(dm.time, "monotonic", lambda: 10.0 + interval)
    monkeypatch.setattr(dm, "_now", lambda: later)
    monkeypatch.setattr(dm, "_cpu_times", lambda: {"0": (40, 140)})
    duty, tpu = sampler.collect([cpu, TPU], tpu_snapshots=[snapshot])
    assert duty.sampled_at == later and duty.duty_cycle_percent == 25
    assert tpu.hbm_used_bytes is None and tpu.reasons["available"] == "stale"

    monkeypatch.setattr(dm.time, "monotonic", lambda: 10.0 + interval + 3600)
    monkeypatch.setattr(dm, "_cpu_times", lambda: {"0": (50, 180)})
    assert sampler.collect([cpu])[0].reasons["duty_cycle_percent"] == "baseline"


def test_timeout_does_not_invent_zero_or_leak_details(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("secret", 1)

    monkeypatch.setattr(dm.subprocess, "run", timeout)
    gpu, cpu = dm.DeviceSampler().collect([GPU, CPU])
    assert gpu.available is None and gpu.duty_cycle_percent is None
    assert set(gpu.reasons.values()) == {"timeout"} and cpu.available


@pytest.mark.parametrize("bad", [{"workload_generation": "1"}, {"lease_id": None}, {"unknown": 1}, {"host_id": " "}])
def test_scope_strict(bad):
    with pytest.raises(ValidationError):
        dm.DeviceScope.model_validate(GPU.model_dump() | bad)


@pytest.mark.parametrize(
    "bad",
    [
        {"errors": True},
        {"duty_cycle_percent": 101},
        {"power_watts": float("nan")},
        {"hbm_used_bytes": None},
        {"sampled_at": datetime(2026, 1, 1)},
        {"occupancy": 1},
    ],
)
def test_sample_strict(bad):
    sample = dm.DeviceSampler().collect([GPU])[0]
    with pytest.raises(ValidationError):
        dm.DeviceSample.model_validate(sample.model_dump() | bad)
