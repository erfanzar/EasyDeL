# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only, host-local measurements, never scheduling occupancy.

Keep one DeviceSampler per worker. On a serial background tick pass collect()
the complete current inventory (host-local decimal indices) and optionally
fresh TpuSnapshots from the already running workload. Publish returned
DeviceSample.model_dump(mode='json') records only if their full scope still
matches the assignment. Empty batches mean no update; expire old samples
using sampled_at. No discovery, runtime initialization, persistence or threads.

Available means observed by the source, not healthy, allocatable or idle.
GPU memory is framebuffer usage; errors are volatile uncorrected ECC totals
(not per-job deltas), throttled means power/thermal or hardware slowdown. CPU
duty is non-idle time excluding iowait. TPU memory is the workload allocator's
view, not necessarily whole-chip usage. Never assign host aggregates to chips.
"""

from __future__ import annotations

import math
import subprocess
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

_MAX_DEVICES = 1024
_INTERVAL = 5.0
_TPU_SNAPSHOT_MAX_AGE = timedelta(seconds=30)
# CPU counters measure a delta, not a cached observation. Allow two maximum (600 s) poll intervals.
_CPU_BASELINE_MAX_AGE_S = 1200.0
_Id = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^\S+$")]
_Count = Annotated[int, Field(ge=0, le=2**63 - 1)]
_Percent = Annotated[float, Field(ge=0, le=100)]
_Reason = Literal["unsupported", "no_snapshot", "stale", "timeout", "read_failed", "baseline", "invalid"]
_SOURCES = {"cpu": "proc-stat", "gpu": "nvidia-smi", "tpu": "tpu-runtime"}
_UNITS = {
    "available": "boolean",
    "hbm_used_bytes": "bytes",
    "hbm_total_bytes": "bytes",
    "duty_cycle_percent": "percent",
    "power_watts": "watts",
    "temperature_celsius": "celsius",
    "throttled": "boolean",
    "errors": "count",
}


class DeviceScope(BaseModel):
    """Use explicit nulls for all three assignment fields on unleased devices."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", allow_inf_nan=False)
    cell_id: _Id
    host_id: _Id
    device_id: str = Field(pattern=r"^(0|[1-9][0-9]{0,5})$")
    platform: Literal["cpu", "gpu", "tpu"]
    lease_id: _Id | None
    workload_id: _Id | None
    workload_generation: Annotated[int, Field(ge=1, le=2**63 - 1)] | None

    @model_validator(mode="after")
    def _assignment(self) -> Self:
        if (self.lease_id, self.workload_id, self.workload_generation).count(None) not in (0, 3):
            raise ValueError("incomplete lease identity")
        return self


class TpuSnapshot(BaseModel):
    """Copy memory_stats() counters and per-chip monitoring duty from the owner.

    Only supply a snapshot for an observed chip. Never create a client to get it.
    """

    model_config = DeviceScope.model_config
    scope: DeviceScope
    sampled_at: AwareDatetime
    bytes_in_use: _Count | None = None
    bytes_limit: _Count | None = None
    duty_cycle_percent: _Percent | None = None

    @model_validator(mode="after")
    def _check_chip(self) -> Self:
        if self.scope.platform != "tpu":
            raise ValueError("expected a TPU scope")
        if self.bytes_in_use is not None and self.bytes_limit is not None and self.bytes_in_use > self.bytes_limit:
            raise ValueError("allocator usage exceeds limit")
        return self


class DeviceSample(DeviceScope):
    """Strict wire record. Every null metric has exactly one non-sensitive reason."""

    sampled_at: AwareDatetime
    source: Literal["proc-stat", "nvidia-smi", "tpu-runtime"]
    available: bool | None = None
    hbm_used_bytes: _Count | None = None
    hbm_total_bytes: _Count | None = None
    duty_cycle_percent: _Percent | None = None
    power_watts: Annotated[float, Field(ge=0)] | None = None
    temperature_celsius: Annotated[float, Field(ge=-273.15)] | None = None
    throttled: bool | None = None
    errors: _Count | None = None
    units: dict[str, str] = Field(default_factory=_UNITS.copy)
    reasons: dict[str, _Reason]

    @model_validator(mode="after")
    def _check_metrics(self) -> Self:
        if self.units != _UNITS or self.source != _SOURCES[self.platform]:
            raise ValueError("incorrect units or source")
        if self.reasons.keys() != {name for name in _UNITS if getattr(self, name) is None}:
            raise ValueError("reasons must cover exactly the missing metrics")
        if (
            self.hbm_used_bytes is not None
            and self.hbm_total_bytes is not None
            and self.hbm_used_bytes > self.hbm_total_bytes
        ):
            raise ValueError("memory usage exceeds capacity")
        return self


def _now() -> datetime:
    return datetime.now(UTC)


def _sample(
    scope: DeviceScope,
    at: datetime,
    reason: _Reason = "unsupported",
    *,
    invalid: set[str] | None = None,
    **metrics: int | float | None,
) -> DeviceSample:
    reasons: dict[str, _Reason] = {name: reason for name in _UNITS if metrics.get(name) is None}
    for name in invalid or ():
        reasons[name] = "invalid"
    if scope.platform == "cpu" and metrics.get("available") and metrics.get("duty_cycle_percent") is None:
        reasons["duty_cycle_percent"] = "baseline"
    return DeviceSample.model_validate(
        scope.model_dump() | metrics | {"sampled_at": at, "source": _SOURCES[scope.platform], "reasons": reasons}
    )


def _cpu_times() -> dict[str, tuple[int, int]]:
    """Read at most the first MiB. Guest ticks are included in user/nice."""
    with open("/proc/stat", "rb") as stream:
        lines = stream.read(1 << 20).split(b"\n")
    times = {}
    for line in lines[1:-1]:
        if not line.startswith(b"cpu"):
            break
        label, *fields = line.split()
        ticks = list(map(int, fields[:8]))
        if len(ticks) >= 5 and min(ticks) >= 0:
            total = sum(ticks)
            times[label[3:].decode("ascii")] = total - ticks[3] - ticks[4], total
    return times


_GPU_FIELDS = {
    "hbm_used_bytes": "memory.used",
    "hbm_total_bytes": "memory.total",
    "duty_cycle_percent": "utilization.gpu",
    "power_watts": "power.draw",
    "temperature_celsius": "temperature.gpu",
    "throttled": "clocks_event_reasons.active",
    "errors": "ecc.errors.uncorrected.volatile.total",
}


def _gpu_rows() -> dict[str, list[str]]:
    fields = "index," + ",".join(_GPU_FIELDS.values())
    result = subprocess.run(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=2,
        check=True,
    )
    rows = {}
    for line in result.stdout.splitlines():
        index, *values = (field.strip() for field in line.split(","))
        if index.isdecimal() and len(values) == len(_GPU_FIELDS):
            rows[index] = values
    return rows


def _gpu_sample(scope: DeviceScope, at: datetime, values: list[str]) -> DeviceSample:
    metrics: dict[str, int | float | None] = {"available": True}
    invalid = set()
    for name, value in zip(_GPU_FIELDS, values, strict=True):
        if value in {"N/A", "[N/A]", "[Not Supported]", "Not Supported", ""}:
            continue
        try:
            if name == "throttled":
                # NVML SW power cap, HW slowdown, SW/HW thermal, HW power brake.
                # Idle, application clocks, sync boost and display clocks are not throttling.
                mask = int(value, 0)
                if mask < 0:
                    raise ValueError
                metrics[name] = bool(mask & (0x04 | 0x08 | 0x20 | 0x40 | 0x80))
            elif name in {"hbm_used_bytes", "hbm_total_bytes", "errors"}:
                count = int(value) * (1 if name == "errors" else 1 << 20)
                if not 0 <= count < 2**63:
                    raise ValueError
                metrics[name] = count
            else:
                number = float(value)
                if not math.isfinite(number) or number < (-273.15 if name == "temperature_celsius" else 0):
                    raise ValueError
                if name == "duty_cycle_percent" and number > 100:
                    raise ValueError
                metrics[name] = number
        except ValueError:
            invalid.add(name)
    used, total = metrics.get("hbm_used_bytes"), metrics.get("hbm_total_bytes")
    if used is not None and total is not None and used > total:
        del metrics["hbm_used_bytes"]
        invalid.add("hbm_used_bytes")
    return _sample(scope, at, invalid=invalid, **metrics)


class DeviceSampler:
    """Serial collector. One host batch per five seconds; only previous CPU ticks retained."""

    def __init__(self) -> None:
        self._previous: dict[DeviceScope, tuple[int, int]] = {}
        self._last = -math.inf

    def collect(self, scopes: Sequence[DeviceScope], *, tpu_snapshots: Sequence[TpuSnapshot] = ()) -> list[DeviceSample]:
        if max(len(scopes), len(tpu_snapshots)) > _MAX_DEVICES:
            raise ValueError("device batch too large")
        if len({(s.cell_id, s.host_id) for s in scopes}) > 1 or len({(s.platform, s.device_id) for s in scopes}) != len(
            scopes
        ):
            raise ValueError("expected unique devices on one host")
        snapshots = {item.scope: item for item in tpu_snapshots}
        if len(snapshots) != len(tpu_snapshots):
            raise ValueError("duplicate TPU snapshot")
        tick = time.monotonic()
        if tick - self._last < _INTERVAL:
            return []
        previous = self._previous if tick - self._last <= _CPU_BASELINE_MAX_AGE_S else {}
        self._previous = {}
        self._last = tick
        platforms = {s.platform for s in scopes}
        cpu = {}
        gpu = {}
        failure: _Reason = "read_failed"
        if "cpu" in platforms:
            try:
                cpu = _cpu_times()
            except (OSError, ValueError):
                cpu = {}
        if "gpu" in platforms:
            try:
                gpu = _gpu_rows()
            except subprocess.TimeoutExpired:
                failure = "timeout"
            except (OSError, subprocess.CalledProcessError, UnicodeError):
                failure = "read_failed"
        at = _now()
        samples = []
        for scope in scopes:
            key = scope.device_id
            if scope.platform == "gpu":
                sample = _gpu_sample(scope, at, gpu[key]) if key in gpu else _sample(scope, at, failure)
            elif scope.platform == "cpu":
                if key not in cpu:
                    sample = _sample(scope, at, "read_failed")
                else:
                    busy, total = self._previous[scope] = cpu[key]
                    old_busy, old_total = previous.get(scope, cpu[key])
                    elapsed = total - old_total
                    duty = 100 * (busy - old_busy) / elapsed if elapsed > 0 and 0 <= busy - old_busy <= elapsed else None
                    sample = _sample(scope, at, available=True, duty_cycle_percent=duty)
            elif (item := snapshots.get(scope)) is None:
                sample = _sample(scope, at, "no_snapshot")
            elif not timedelta() <= at - item.sampled_at <= _TPU_SNAPSHOT_MAX_AGE:
                sample = _sample(scope, at, "stale")
            else:
                sample = _sample(
                    scope,
                    item.sampled_at,
                    available=True,
                    hbm_used_bytes=item.bytes_in_use,
                    hbm_total_bytes=item.bytes_limit,
                    duty_cycle_percent=item.duty_cycle_percent,
                )
            samples.append(sample)
        return samples
