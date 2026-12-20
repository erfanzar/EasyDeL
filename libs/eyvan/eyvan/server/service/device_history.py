# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read immutable, scoped device frames through the managed log lifecycle."""

from __future__ import annotations

import hashlib
import typing as tp
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from statistics import fmean

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from eyvan import records as rec
from eyvan.server.service.errors import EyvanServiceError, InputError
from eyvan.worker.device_metrics import DeviceSample, DeviceScope

if tp.TYPE_CHECKING:
    from eyvan.server.service import ControlPlaneService

MAX_DEVICES = 64
MAX_FRAME_BYTES = 96 * 1024
_SLOT_SECONDS = 15
_PAGE = 5
_Device = tuple[str, str, str, str]


class DeviceFrame(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    attempt: int = Field(ge=1)
    observed_at: AwareDatetime
    topology_digest: str
    expected: int = Field(ge=1, le=MAX_DEVICES)
    samples: list[DeviceSample] = Field(min_length=1, max_length=MAX_DEVICES)


def frame_uri(workload_id: str, attempt: int, at: datetime) -> str:
    # Distinct from a log rank, incremental chunk or manifest, including for 96-byte IDs.
    key = hashlib.sha256(f"{workload_id}:{attempt}".encode()).hexdigest()
    return f"eyvan://logs/devices-{key}-{int(at.timestamp()) // _SLOT_SECONDS:012d}"


def _key(row: DeviceSample) -> _Device:
    return row.cell_id, row.host_id, row.platform, row.device_id


def scope_hash(scope: DeviceScope) -> str:
    """Commit the entire launch identity, not the untrusted readings that accompany it."""
    raw = scope.model_dump_json(include=set(DeviceScope.model_fields))
    return hashlib.sha256(raw.encode()).hexdigest()


def _valid_frame(frame: DeviceFrame, topology: rec.WorkloadAttemptTopology) -> bool:
    if frame.attempt != topology.attempt or frame.topology_digest != topology.digest:
        return False
    if len(frame.samples) > frame.expected or len({_key(r) for r in frame.samples}) != len(frame.samples):
        return False
    inventory = set(topology.device_scope_hashes)
    if frame.expected != len(inventory):
        return False
    for row in frame.samples:
        if (
            scope_hash(row) not in inventory
            or row.sampled_at < topology.frozen_at
            or not timedelta() <= frame.observed_at - row.sampled_at <= timedelta(seconds=30)
        ):
            return False
    return True


def _series(rows: list[DeviceSample], start: datetime, bucket_s: float, points: int, now: datetime) -> dict[str, object]:
    latest = max(rows, key=lambda row: row.sampled_at)
    measured = len(latest.reasons) < len(latest.units)
    bins: list[list[DeviceSample]] = [[] for _ in range(points)]
    for row in rows:
        if len(row.reasons) == len(row.units):
            continue
        index = min(int((row.sampled_at - start).total_seconds() / bucket_s), points - 1)
        bins[index].append(row)
    values = []
    for group in bins:
        if not group:
            values.append(None)
            continue
        duty = [r.duty_cycle_percent for r in group if r.duty_cycle_percent is not None]
        memory = [r.hbm_used_bytes for r in group if r.hbm_used_bytes is not None]
        values.append(
            {
                "samples": len(group),
                "duty_cycle_percent": fmean(duty) if duty else None,
                "hbm_used_bytes": max(memory, default=None),
            }
        )
    return {
        **latest.model_dump(mode="json", include={"cell_id", "host_id", "device_id", "platform", "source", "reasons"}),
        "latest_at": latest.sampled_at.isoformat() if measured else None,
        "stale": (now - latest.sampled_at).total_seconds() > 30,
        "latest": latest.model_dump(mode="json", include=set(latest.units)),
        "series": values,
    }


def _as_of(raw: str | None, now: datetime) -> datetime:
    if raw is None:
        return now
    try:
        end = datetime.fromisoformat(raw)
        if end.tzinfo is not None and datetime(1970, 1, 2, tzinfo=UTC) <= end <= now:
            return end.astimezone(UTC)
    except (ValueError, OverflowError):
        pass
    raise InputError("end_at must be an ISO-8601 timestamp with timezone, not in the future")


async def device_window(
    service: ControlPlaneService,
    workload: rec.WorkloadRecord,
    *,
    attempt: int,
    window_s: int,
    points: int,
    offset: int,
    end_at: str | None,
) -> dict[str, object]:
    """The caller supplies a READ-authorized workload. Never fetch live worker state on a read."""
    if not (1 <= attempt <= 2**31 - 1 and 60 <= window_s <= 600 and 1 <= points <= 10 and 0 <= offset <= MAX_DEVICES):
        raise InputError("invalid attempt, time window, resolution or device offset")
    now = rec.utcnow()
    end = _as_of(end_at, now)
    start = end - timedelta(seconds=window_s)
    wid = workload.id
    scope = {"org_id": workload.org_id, "project_id": workload.project_id}
    after = frame_uri(wid, attempt, start - timedelta(seconds=45))
    through = frame_uri(wid, attempt, end)
    async with service._read_session() as tx:
        topology = await tx.get_workload_topology(wid, attempt)
        frames = await tx.list_managed_artifacts_page(**scope, after_uri=after, limit=45) if topology else []
    devices: dict[_Device, list[DeviceSample]] = defaultdict(list)
    diagnostics: set[str] = set()
    incomplete = False
    latest = None
    if topology is not None:
        for record in frames:
            if record.uri > through:
                break
            if record.state != rec.ManagedArtifactState.ACTIVE or record.size_bytes > MAX_FRAME_BYTES:
                incomplete = True
                continue
            try:
                raw = await service.read_managed_artifact(**scope, uri=record.uri, preview=True)
                frame = DeviceFrame.model_validate_json(raw)
            except (EyvanServiceError, ValueError, OSError):
                incomplete = True
                continue
            if not _valid_frame(frame, topology):
                incomplete = True
                continue
            if frame.observed_at > end:
                continue
            incomplete |= len(frame.samples) != frame.expected
            for row in frame.samples:
                if start <= row.sampled_at <= end:
                    # Preserve the identity of unavailable chips beside healthy ones. A failed
                    # poll must not advance the measurement clock or fill a history bucket.
                    devices[_key(row)].append(row)
                    if len(row.reasons) == len(row.units):
                        diagnostics.update(row.reasons.values())
                        continue
                    latest = max(latest or row.sampled_at, row.sampled_at)
    if len(devices) > MAX_DEVICES:
        raise InputError("inconsistent inventory for this attempt")
    keys = sorted(devices, key=lambda k: (k[0], int(k[1][5:]), k[2], int(k[3])))
    bucket_s = window_s / points
    rows = [_series(devices[key], start, bucket_s, points, now) for key in keys] if latest else []
    incomplete |= any(row["stale"] or row["reasons"] or None in row["series"] for row in rows)
    reason = None
    if not rows:
        reason = "missing_attempt_topology" if topology is None else "unreadable_frames" if incomplete else "no_samples"
        if topology is not None and not topology.device_scope_hashes:
            reason = "no_verified_device_assignment"
        if diagnostics and not incomplete:
            reason = next(iter(diagnostics)) if len(diagnostics) == 1 else "probe_unavailable"
    elif incomplete or diagnostics:
        reason = "gaps_stale_or_missing_counters"
    return {
        "workload_id": wid,
        "attempt": attempt,
        "as_of": end.isoformat(),
        "window_s": window_s,
        "bucket_s": bucket_s,
        "latest_at": latest.isoformat() if latest else None,
        "state": "unavailable" if not rows else "partial" if reason else "available",
        "reason": reason,
        "units": next(iter(devices.values()))[0].units if devices else {},
        "aggregation": "Mean observed duty and peak used memory per bucket, oldest first. Null is not zero.",
        "devices": rows[offset : offset + _PAGE],
        "device_count": len(rows),
        "next_offset": offset + _PAGE if offset + _PAGE < len(rows) else None,
    }
