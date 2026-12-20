# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Bounded, lease-scoped device reads. Only the execution host owns a sampler."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from eyvan._internal.json_types import JsonObject, JsonValue
from eyvan.capacity.drivers.base import ExecutionDriver, ExecutionWorkloadStatus
from eyvan.worker.device_metrics import DeviceSample, DeviceSampler, DeviceScope, TpuSnapshot

_MAX_SCOPES = 64
DEVICE_SCOPES_KEY = "_eyvan_device_scopes"
_SCOPE_FIELDS = set(DeviceScope.model_fields)
_PATH_ID = re.compile(r"[A-Za-z0-9_~-][A-Za-z0-9._~-]*")


class DeviceProbeRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    scopes: list[DeviceScope] = Field(min_length=1, max_length=_MAX_SCOPES)

    @classmethod
    def for_target(cls, remote_id: str, scopes: list[DeviceScope], *, cell_id: str | None = None) -> Self:
        # Revalidate even frozen models: model_copy(update=...) bypasses field checks.
        if not isinstance(scopes, list) or len(scopes) > _MAX_SCOPES or any(type(s) is not DeviceScope for s in scopes):
            raise ValueError("expected a bounded list of device scopes")
        request = cls.model_validate({"scopes": [s.model_dump() for s in scopes]})
        request.check_target(remote_id, cell_id=cell_id)
        return request

    @model_validator(mode="after")
    def _assignment(self) -> Self:
        first = self.scopes[0]
        if not first.workload_id or not _PATH_ID.fullmatch(first.workload_id) or not _PATH_ID.fullmatch(first.cell_id):
            raise ValueError("device probe requires a leased workload and safe cell and workload IDs")
        if len(set(self.scopes)) != len(self.scopes):
            raise ValueError("duplicate device scope")
        for scope in self.scopes:
            if (
                scope.cell_id != first.cell_id
                or scope.lease_id != first.lease_id
                or scope.workload_id != first.workload_id
                or scope.workload_generation != first.workload_generation
                or not re.fullmatch(r"rank:(0|[1-9][0-9]*)", scope.host_id)
            ):
                raise ValueError("expected one assignment with cell-local rank IDs")
        return self

    def check_target(self, remote_id: str, *, cell_id: str | None = None) -> None:
        first = self.scopes[0]
        if cell_id is not None and first.cell_id != cell_id:
            raise ValueError("device probe cell mismatch")
        pattern = rf"{re.escape(str(first.workload_id))}-a[1-9][0-9]*-g{first.workload_generation}"
        if not re.fullmatch(pattern, remote_id):
            raise ValueError("device probe remote mismatch")


class NativeDeviceProbeRequest(DeviceProbeRequest):
    # Supplied by the agent from its fleet fence, never by the controller's read request.
    fencing_token: str = Field(min_length=1, max_length=512, pattern=r"\S")


def restrict_device_scopes(spec: JsonObject, *, cell_id: str | None = None, rank: int | None = None) -> None:
    """Narrow a dispatch copy to the actual fanout target, independent of job environment."""
    cells = spec.pop(DEVICE_SCOPES_KEY, None)
    if not isinstance(cells, dict) or not cells:
        return
    if cell_id is None:
        if len(cells) != 1:
            return
        cell_id = next(iter(cells))
    scopes = cells.get(cell_id)
    if not isinstance(scopes, list) or not all(isinstance(s, dict) and s.get("cell_id") == cell_id for s in scopes):
        return
    if rank is not None:
        scopes = [s for s in scopes if isinstance(s, dict) and s.get("host_id") == f"rank:{rank}"]
    if scopes:
        spec[DEVICE_SCOPES_KEY] = {cell_id: scopes}


def device_launch_fields(
    spec: Mapping[str, JsonValue], remote_id: str, workload_id: str | None, generation: int
) -> JsonObject:
    """Only a single host's validated inventory goes into the initial execution record."""
    cells = spec.get(DEVICE_SCOPES_KEY)
    if not isinstance(cells, dict) or len(cells) != 1:
        return {}
    cell, scopes = next(iter(cells.items()))
    try:
        batch = DeviceProbeRequest.model_validate({"scopes": scopes})
        batch.check_target(remote_id, cell_id=cell)
    except ValueError:
        return {}
    first = batch.scopes[0]
    if first.workload_id != workload_id or first.workload_generation != generation:
        return {}
    if any(s.host_id != first.host_id for s in batch.scopes):
        return {}
    return {DEVICE_SCOPES_KEY: scopes}


@dataclass(frozen=True, slots=True)
class DeviceLaunch:
    scopes: frozenset[DeviceScope]
    fencing_token: str
    created_at: str
    incarnation: int = 0

    @classmethod
    def from_record(cls, remote_id: str, record: JsonObject | None, fence: JsonObject | None) -> Self | None:
        if not record or not fence or record.get("retired") or record.get("stop_requested"):
            return None
        token = record.get("fencing_token")
        created = record.get("created_at")
        metadata = record.get("metadata")
        incarnation = record.get("incarnation", 0)
        if type(incarnation) is not int or incarnation < 0:
            return None
        if not isinstance(token, str) or not token or not isinstance(created, str) or not created:
            return None
        if not isinstance(metadata, dict) or record.get("remote_id") != remote_id or fence.get("remote_id") != remote_id:
            return None
        if token != fence.get("fencing_token") or DEVICE_SCOPES_KEY not in record:
            return None
        batch = DeviceProbeRequest.model_validate({"scopes": record[DEVICE_SCOPES_KEY]})
        batch.check_target(remote_id)
        first = batch.scopes[0]
        if any(s.host_id != first.host_id for s in batch.scopes):
            return None
        if first.workload_id != metadata.get("eyvan_workload_id") or first.workload_id != fence.get("workload_id"):
            return None
        for doc in (record, fence):
            if type(doc.get("generation")) is not int or doc["generation"] != first.workload_generation:
                return None
        return cls(frozenset(batch.scopes), token, created, incarnation)


def matching_samples(scopes: list[DeviceScope], samples: list[DeviceSample]) -> list[DeviceSample]:
    """Never promote another rank's reply, or choose between conflicting observations."""
    if not isinstance(samples, list) or len(samples) > _MAX_SCOPES:
        return []
    by_scope: dict[DeviceScope, DeviceSample | None] = {}
    for sample in samples:
        if isinstance(sample, DeviceSample):
            key = DeviceScope.model_validate(sample.model_dump(include=_SCOPE_FIELDS))
            by_scope[key] = None if key in by_scope else sample
    return [sample for scope in scopes if (sample := by_scope.get(scope)) is not None]


def decode_samples(scopes: list[DeviceScope], content: bytes) -> list[DeviceSample]:
    try:
        records = json.loads(content)
        if not isinstance(records, list) or len(records) > _MAX_SCOPES:
            return []
        samples = [DeviceSample.model_validate_json(json.dumps(item, allow_nan=False)) for item in records]
    except (ValueError, RecursionError):
        return []
    return matching_samples(scopes, samples)


class HostDeviceProbe:
    """Serialize host reads without queueing behind a slow device or replaying a previous batch."""

    def __init__(self, tpu_snapshots: Callable[[], Sequence[TpuSnapshot]] | None = None) -> None:
        self._sampler = DeviceSampler()
        self._lock = Lock()
        self._snapshots = tpu_snapshots

    def collect(
        self, executor: ExecutionDriver, remote_id: str, request: DeviceProbeRequest, *, fencing_token: str
    ) -> list[DeviceSample]:
        request.check_target(remote_id)
        read_launch = getattr(executor, "device_launch", None)
        workload_id = request.scopes[0].workload_id
        if not callable(read_launch) or not workload_id:
            return []

        def running() -> bool:
            report = executor.status(remote_id)
            return (
                isinstance(report, Mapping)
                and report.get("remote_id") == remote_id
                and report.get("status") is ExecutionWorkloadStatus.RUNNING
            )

        if not self._lock.acquire(blocking=False):
            return []
        try:
            launch = read_launch(remote_id, workload_id)
            if not isinstance(launch, DeviceLaunch) or not launch.scopes.issuperset(request.scopes):
                return []
            if not fencing_token or fencing_token != launch.fencing_token:
                return []
            if not running():
                return []
            snapshots = self._snapshots() if self._snapshots and any(s.platform == "tpu" for s in request.scopes) else ()
            samples = self._sampler.collect(request.scopes, tpu_snapshots=snapshots)
            if not samples or not running() or read_launch(remote_id, workload_id) != launch:
                return []
            return matching_samples(request.scopes, samples)
        except (OSError, RuntimeError, ValueError):
            return []
        finally:
            self._lock.release()
